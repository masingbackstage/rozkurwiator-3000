//! `rk3k bench`: throughput of the engine and of individual stages, in x real time.
//!
//! Build with `--release`; debug numbers are meaningless.

use std::hint::black_box;
use std::time::Instant;

use rozkurwiator_dsp::clipper::{ClipperParams, DetailClipper};
use rozkurwiator_dsp::limiter::{Limiter, LimiterParams};
use rozkurwiator_dsp::loudness::LoudnessMeter;
use rozkurwiator_dsp::oversampling::{DryEquivalent, MAX_FACTOR_LOG2, Oversampler, RateFamily};
use rozkurwiator_dsp::saturation::{Saturation, SaturationParams};
use rozkurwiator_dsp::true_peak::TruePeakDetector;
use rozkurwiator_dsp::{Engine, EngineParams, Oversampling};

use crate::corpus;

/// Push used by [`stages`]: about what Learn picks for −4 LUFS on the drum-and-bass loop.
pub const STAGE_PUSH_DB: f32 = 13.0;

/// Real-time factors of each stage and of the whole engine on the corpus drum-and-bass loop
/// (default parameters, Push [`STAGE_PUSH_DB`]) at 1x–16x, stereo. Each stage is timed on
/// the output of the stages before it, so it sees the levels it sees in the chain.
pub fn stages(sample_rate: u32, seconds: f64, block: usize) {
    let signals = corpus::corpus(sample_rate, seconds);
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .expect("corpus has a drum-and-bass loop");
    let sr = sample_rate as f32;
    let base = EngineParams {
        push_db: STAGE_PUSH_DB,
        ..EngineParams::default()
    };
    let gain = 10f32.powf(STAGE_PUSH_DB / 20.0);
    let input: [Vec<f32>; 2] = [
        dnb.left.iter().map(|v| v * gain).collect(),
        dnb.right.iter().map(|v| v * gain).collect(),
    ];
    println!(
        "stages: drum-and-bass loop, {seconds} s at {sample_rate} Hz, push {STAGE_PUSH_DB} dB, \
         {block}-frame blocks, x real time (stereo){}",
        if cfg!(debug_assertions) {
            " (DEBUG BUILD: use --release)"
        } else {
            ""
        }
    );
    println!(
        "{:>4} {:>10} {:>10} {:>10} {:>10} {:>10}",
        "OS", "saturation", "clipper", "limiters", "sum", "engine"
    );
    let time = |buf: &mut [Vec<f32>; 2], f: &mut dyn FnMut(&mut [f32], &mut [f32])| {
        let [l, r] = buf;
        let t = Instant::now();
        for (cl, cr) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
            f(cl, cr);
        }
        black_box(&buf);
        t.elapsed().as_secs_f64()
    };
    for factor in [1u32, 2, 4, 8, 16] {
        let mut buf = input.clone();
        let mut sat = Saturation::new(sr, block);
        sat.set_params(&SaturationParams {
            ceiling_db: 0.0,
            ..SaturationParams::from_engine(&base)
        });
        sat.set_oversampling(factor);
        let t_sat = time(&mut buf, &mut |l, r| sat.process(l, r));

        let mut clip = DetailClipper::new(sr, block);
        clip.set_params(&ClipperParams {
            ceiling_db: 0.0,
            ..ClipperParams::from_engine(&base)
        });
        clip.set_oversampling(factor);
        let t_clip = time(&mut buf, &mut |l, r| clip.process(l, r));

        let lim_params = LimiterParams {
            ceiling_db: 0.0,
            ..LimiterParams::from_engine(&base, sr)
        };
        let mut lim = Limiter::new(sr, block);
        let mut safety = Limiter::tp_safety(sr, block);
        lim.set_params(&lim_params);
        safety.set_params(&lim_params);
        let t_lim = time(&mut buf, &mut |l, r| {
            lim.process(l, r);
            safety.process(l, r);
        });

        let mut engine = Engine::new();
        engine.prepare(sr, block, factor == 16);
        let params = EngineParams {
            oversampling: match factor {
                1 => Oversampling::X1,
                2 => Oversampling::X2,
                4 => Oversampling::X4,
                _ => Oversampling::X8,
            },
            offline16: factor == 16,
            ..base
        };
        let mut buf = [dnb.left.clone(), dnb.right.clone()];
        let t_eng = time(&mut buf, &mut |l, r| engine.process(l, r, &params));
        let rt = |t: f64| seconds / t;
        println!(
            "{:>3}x {:>10.1} {:>10.1} {:>10.1} {:>10.1} {:>10.1}",
            factor,
            rt(t_sat),
            rt(t_clip),
            rt(t_lim),
            rt(t_sat + t_clip + t_lim),
            rt(t_eng)
        );
    }
}

/// Runs every benchmark on `seconds` of stereo noise at `sample_rate` in `block`-frame blocks.
pub fn run(sample_rate: u32, seconds: f64, block: usize) {
    let frames = (f64::from(sample_rate) * seconds) as usize;
    let mut state = 0x1234_5678_u32;
    let noise: Vec<f32> = (0..frames)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state as f32 / u32::MAX as f32 - 0.5) * 0.8
        })
        .collect();
    let audio_s = seconds;
    println!(
        "{seconds} s of stereo noise at {sample_rate} Hz, {block}-frame blocks{}",
        if cfg!(debug_assertions) {
            " (DEBUG BUILD: use --release)"
        } else {
            ""
        }
    );
    println!("{:<44} {:>10} {:>12}", "stage (stereo)", "ms", "x realtime");
    let report = |name: &str, elapsed: f64| {
        println!(
            "{name:<44} {:>10.1} {:>12.0}",
            elapsed * 1e3,
            audio_s / elapsed
        );
    };

    // Whole chain at each oversampling factor (default settings at Push +14 dB, heavy limiting
    // on this noise).
    for os in [
        Oversampling::X1,
        Oversampling::X2,
        Oversampling::X4,
        Oversampling::X8,
    ] {
        let mut engine = Engine::new();
        engine.prepare(sample_rate as f32, block, false);
        let params = EngineParams {
            oversampling: os,
            push_db: rozkurwiator_dsp::params::LEGACY_DEFAULT_PUSH_DB,
            ..EngineParams::default()
        };
        let (mut l, mut r) = (noise.clone(), noise.clone());
        let t = Instant::now();
        for (cl, cr) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
            engine.process(cl, cr, &params);
        }
        black_box((&l, &r));
        report(
            &format!(
                "Engine::process, default params, OS {}x",
                engine.effective_oversampling(&params)
            ),
            t.elapsed().as_secs_f64(),
        );
    }

    let family = RateFamily::from_sample_rate(sample_rate as f32);
    for factor in [1u32, 2, 4, 8, 16] {
        let mut os = [
            Oversampler::new(family, MAX_FACTOR_LOG2, block),
            Oversampler::new(family, MAX_FACTOR_LOG2, block),
        ];
        let mut buf = [noise.clone(), noise.clone()];
        let t = Instant::now();
        for (o, ch) in os.iter_mut().zip(&mut buf) {
            for chunk in ch.chunks_mut(block) {
                o.process(chunk, factor, |b| {
                    black_box(b);
                });
            }
        }
        black_box(&buf);
        report(
            &format!("oversampling up+down {factor:>2}x"),
            t.elapsed().as_secs_f64(),
        );

        let t = Instant::now();
        for (o, ch) in os.iter_mut().zip(&mut buf) {
            for chunk in ch.chunks_mut(block) {
                o.process_residual(chunk, factor, |b| {
                    black_box(b);
                });
            }
        }
        black_box(&buf);
        report(
            &format!("oversampling residual {factor:>2}x"),
            t.elapsed().as_secs_f64(),
        );

        let mut dry = [
            DryEquivalent::new(family, block),
            DryEquivalent::new(family, block),
        ];
        let t = Instant::now();
        for (d, ch) in dry.iter_mut().zip(&mut buf) {
            d.set_factor(factor);
            d.process(ch);
        }
        black_box(&buf);
        report(
            &format!("dry equivalent {factor:>2}x"),
            t.elapsed().as_secs_f64(),
        );
    }

    {
        let mut meter = LoudnessMeter::new(sample_rate as f32, 2);
        let t = Instant::now();
        for chunk in noise.chunks(block) {
            meter.process(&[chunk, chunk]);
        }
        black_box(meter.integrated());
        report("loudness meter", t.elapsed().as_secs_f64());
    }
    for (name, mut det) in [
        ("true peak BS.1770 4x", TruePeakDetector::bs1770()),
        (
            "true peak 8x, 48 taps/phase",
            TruePeakDetector::oversampled(8, 48),
        ),
    ] {
        let mut det2 = det.clone();
        let t = Instant::now();
        let mut peak = 0.0f32;
        for chunk in noise.chunks(block) {
            peak = peak.max(det.process_block(chunk));
            peak = peak.max(det2.process_block(chunk));
        }
        black_box(peak);
        report(name, t.elapsed().as_secs_f64());
    }
}
