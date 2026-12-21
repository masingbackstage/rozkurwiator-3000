//! `rk3k bench`: throughput of the engine and of individual stages, in x real time.
//!
//! Build with `--release`; debug numbers are meaningless.

use std::hint::black_box;
use std::time::Instant;

use rozkurwiator_dsp::loudness::LoudnessMeter;
use rozkurwiator_dsp::oversampling::{DryEquivalent, MAX_FACTOR_LOG2, Oversampler, RateFamily};
use rozkurwiator_dsp::true_peak::TruePeakDetector;
use rozkurwiator_dsp::{Engine, EngineParams, Oversampling};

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

    // Whole chain at each oversampling factor (default settings, heavy limiting on this
    // noise).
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
