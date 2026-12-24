//! Linear analysis of the clipper (#57): an impulse far over the threshold leaves as a scaled
//! impulse, so an analyser that sends one sample at 0 dBFS (PluginDoctor's LinearAnalysis)
//! reads a flat response. Before the needle stage the plain clipper read −3 dB in the lows
//! and +2 dB at 20 kHz at +12 dB, at every oversampling factor; the whole chain at the
//! defaults with Push +12 dB −3.0 to +2.1 dB, and −10.8 dB around 1 kHz at 1x.

use rozkurwiator_dsp::clipper::{ClipperParams, DetailClipper};
use rozkurwiator_dsp::{ClipMode, Engine, EngineParams, Oversampling};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const FS: f32 = 48_000.0;
/// Analysis window around the impulse, samples.
const WINDOW: usize = 4_096;

/// Lowest and highest magnitude (dB) from 20 Hz to 20 kHz of `y[at − W/2 .. at + W/2]`.
fn response_db(y: &[f32], at: usize, fs: f32) -> (f64, f64) {
    let seg = &y[at - WINDOW / 2..at + WINDOW / 2];
    let mut buf: Vec<Complex<f64>> = seg
        .iter()
        .map(|&v| Complex::new(f64::from(v), 0.0))
        .collect();
    FftPlanner::new().plan_fft_forward(WINDOW).process(&mut buf);
    let bin = f64::from(fs) / WINDOW as f64;
    buf.iter()
        .enumerate()
        .take(WINDOW / 2)
        .filter(|(k, _)| (20.0..=20_000.0).contains(&(*k as f64 * bin)))
        .map(|(_, c)| 20.0 * c.norm().log10())
        .fold((f64::MAX, f64::MIN), |(lo, hi), d| (lo.min(d), hi.max(d)))
}

/// The largest sample of `y`, with its sign.
fn extreme(y: &[f32]) -> f32 {
    y.iter()
        .copied()
        .fold(0.0, |m, v| if v.abs() > m.abs() { v } else { m })
}

/// The clipper alone, trim on, impulse 12 dB (and 24 dB) over the threshold: flat within
/// ±0.5 dB from 20 Hz to 20 kHz for every factor, SHAPE, DETAIL and polarity, at most 1 dB
/// under the threshold, and the impulse keeps its sign. Measured: hard clip 0.00 dB at every
/// factor; SHAPE 75% DETAIL 50% −0.32..−0.02 dB at 1x, −0.34..−0.29 dB at 8x; SHAPE 0% (the
/// curve rounds the needle at the threshold too) −0.85..−0.03 dB at 1x, −0.89..−0.69 dB at 8x.
/// Before #57, hard clip at 8x: −3.7..+2.3 dB.
#[test]
fn clipped_impulse_is_flat() {
    let len = 16_384;
    let at = 8_000;
    for factor in [1, 2, 8, 16] {
        for (shape, detail) in [(100.0, 0.0), (75.0, 50.0), (100.0, 100.0), (0.0, 100.0)] {
            for amp in [4.0f32, -4.0, 16.0] {
                let p = ClipperParams {
                    on: true,
                    ceiling_db: 0.0,
                    shape,
                    detail,
                    symmetry: 0.0,
                };
                let mut c = DetailClipper::new(FS, 512);
                c.set_params(&p);
                c.set_oversampling(factor);
                let mut l = vec![0.0f32; len];
                l[at] = amp;
                let mut r = l.clone();
                for (lc, rc) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
                    c.process(lc, rc);
                }
                let out = at + c.latency_samples();
                let (lo, hi) = response_db(&l, out, FS);
                println!(
                    "{factor}x SHAPE {shape} DETAIL {detail} impulse {amp}: {lo:+.2} .. {hi:+.2} dB"
                );
                let case = format!("{factor}x, SHAPE {shape}, DETAIL {detail}, {amp}");
                assert!(hi - lo < 1.0, "{case}: {lo:+.2} .. {hi:+.2} dB");
                assert!(lo > -1.0 && hi < 0.1, "{case}: {lo:+.2} .. {hi:+.2} dB");
                assert!(extreme(&l) * amp > 0.0, "{case}: polarity");
            }
        }
    }
}

/// The whole chain at the defaults, Push +12 dB, one sample at 0 dBFS (the tester's setup):
/// within ±0.5 dB of the ceiling from 20 Hz to 20 kHz, at every oversampling setting and with
/// the hard clip at DETAIL 100% (measured -0.20 .. -0.07 dBFS at the default 8x, ceiling
/// -0.1 dBFS).
#[test]
fn default_chain_reads_flat_at_push_12() {
    let base = EngineParams {
        push_db: 12.0,
        ..EngineParams::default()
    };
    let cases = [
        ("defaults", base),
        (
            "1x",
            EngineParams {
                oversampling: Oversampling::X1,
                ..base
            },
        ),
        (
            "2x",
            EngineParams {
                oversampling: Oversampling::X2,
                ..base
            },
        ),
        (
            "SHAPE 100 DETAIL 100",
            EngineParams {
                clip_shape: 100.0,
                clip_detail: 100.0,
                ..base
            },
        ),
        (
            "TRANSPARENT CLIP",
            EngineParams {
                clip_mode: ClipMode::Transparent,
                ..base
            },
        ),
        (
            "clipper only",
            EngineParams {
                sat_on: false,
                lim_on: false,
                true_peak: false,
                clip_shape: 100.0,
                clip_detail: 0.0,
                ..base
            },
        ),
    ];
    for (name, p) in cases {
        let mut e = Engine::new();
        e.prepare(FS, 1024, false);
        let len = 48_000;
        let at = 24_000;
        let mut l = vec![0.0f32; len];
        l[at] = 1.0;
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(1024).zip(r.chunks_mut(1024)) {
            e.process(lc, rc, &p);
        }
        let out = at + e.latency_samples() as usize;
        let (lo, hi) = response_db(&l, out, FS);
        let ceiling = f64::from(p.ceiling_db);
        println!("{name}: {lo:+.2} .. {hi:+.2} dBFS");
        assert!(
            lo > ceiling - 0.5 && hi < ceiling + 0.5,
            "{name}: {lo:+.2} .. {hi:+.2} dBFS"
        );
        assert!(extreme(&l) > 0.0, "{name}: polarity");
    }
}
