//! The limiter, the TP safety stage, dither and the refined detector must not allocate in
//! `process`, `set_params`/`set_mode` or `reset` (PLAN.md "Tests": No allocation).

use assert_no_alloc::{AllocDisabler, assert_no_alloc, reset_violation_count, violation_count};
use rozkurwiator_dsp::DitherMode;
use rozkurwiator_dsp::dither::Dither;
use rozkurwiator_dsp::limiter::{Limiter, LimiterParams};
use rozkurwiator_dsp::true_peak::TruePeakDetector;

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[test]
fn limiter_and_dither_do_not_allocate() {
    let sr = 48_000.0;
    let mut lim = Limiter::new(sr, 512);
    let mut safety = Limiter::tp_safety(sr, 512);
    let mut dither = Dither::new(sr);
    let mut det = TruePeakDetector::refined8x();
    let mut l: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.05).sin() * 2.0).collect();
    let mut r: Vec<f32> = (0..4096).map(|i| (i as f32 * 0.031).cos() * 1.5).collect();
    let base = LimiterParams::default();
    let variants = [
        base,
        LimiterParams {
            lookahead_ms: 5.0,
            ..base
        },
        LimiterParams {
            lookahead_ms: 0.5,
            auto_release: false,
            true_peak: false,
            link: 40.0,
            ..base
        },
        LimiterParams {
            enabled: false,
            ceiling_db: -1.0,
            ..base
        },
        LimiterParams {
            lookahead_ms: 2.7,
            lf_hold: false,
            ..base
        },
    ];

    reset_violation_count();
    assert_no_alloc(|| {
        for (i, p) in variants.iter().enumerate() {
            // Lookahead changes start a crossfade with a lane pre-roll mid-stream.
            lim.set_params(p);
            safety.set_params(p);
            dither.set_mode(
                [
                    DitherMode::Off,
                    DitherMode::Tpdf24,
                    DitherMode::Tpdf16,
                    DitherMode::Shaped16,
                ][i % 4],
            );
            for (a, b) in l.chunks_mut(300).zip(r.chunks_mut(300)) {
                lim.process(a, b);
                safety.process(a, b);
                dither.process(a, b);
            }
            let _ = (lim.gain_reduction_db(), safety.clamp_count());
        }
        lim.reset();
        safety.reset();
        dither.reset();
        let mut peak = det.process_block(&l);
        for &x in &r {
            let (s, t) = det.process_sample_split(x);
            peak = peak.max(s).max(t).max(det.process_sample_peak_only(x));
        }
        det.reset();
        std::hint::black_box(peak);
    });
    assert_eq!(
        violation_count(),
        0,
        "allocation in limiter/dither processing"
    );
}
