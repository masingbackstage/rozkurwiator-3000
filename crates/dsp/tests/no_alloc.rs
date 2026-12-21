//! `Engine::process`, `Engine::reset` and the processing of every stage must not allocate.

use assert_no_alloc::{AllocDisabler, assert_no_alloc, reset_violation_count, violation_count};
use rozkurwiator_dsp::loudness::LoudnessMeter;
use rozkurwiator_dsp::oversampling::{DryEquivalent, MAX_FACTOR_LOG2, Oversampler, RateFamily};
use rozkurwiator_dsp::true_peak::TruePeakDetector;
use rozkurwiator_dsp::{Engine, EngineParams};

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[test]
fn process_and_reset_do_not_allocate() {
    let mut engine = Engine::new();
    engine.prepare(48_000.0, 256, false);

    let mut left: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).sin()).collect();
    let mut right = left.clone();
    let param_sets = [
        EngineParams::default(),
        EngineParams {
            delta: true,
            ..EngineParams::default()
        },
        EngineParams {
            matched_bypass: true,
            ..EngineParams::default()
        },
        EngineParams {
            bypass: true,
            ..EngineParams::default()
        },
    ];

    reset_violation_count();
    assert_no_alloc(|| {
        for p in &param_sets {
            // Longer than max_block, so the internal split runs too.
            engine.process(&mut left, &mut right, p);
            engine.process(&mut left[..7], &mut right[..7], p);
            let _ = engine.meter();
        }
        engine.reset();
    });
    assert_eq!(violation_count(), 0, "allocation inside process/reset");
}

#[test]
fn stages_do_not_allocate() {
    let family = RateFamily::Hz44k1;
    let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 256);
    let mut dry = DryEquivalent::new(family, 256);
    let mut meter = LoudnessMeter::new(44_100.0, 2);
    let mut tp4 = TruePeakDetector::bs1770();
    let mut tp8 = TruePeakDetector::oversampled(8, 48);
    let mut x: Vec<f32> = (0..10_000).map(|i| (i as f32 * 0.37).sin() * 0.5).collect();
    let mut out = vec![0.0f32; 256];

    reset_violation_count();
    assert_no_alloc(|| {
        // Every factor, switching back and forth, through each entry point.
        for factor in [1u32, 16, 2, 8, 4, 1, 16] {
            os.process(&mut x, factor, |b| b.iter_mut().for_each(|s| *s = s.tanh()));
            os.process_residual(&mut x[..300], factor, |b| {
                b.iter_mut().for_each(|s| *s = s.clamp(-0.4, 0.4))
            });
            let up = os.process_up(&x[..256], factor);
            up[0] = 0.0;
            os.process_down(&mut out);
            dry.set_factor(factor);
            dry.process(&mut x);
        }
        os.reset();
        dry.reset();
        // 3.6 s of audio: 100 ms boundaries fall inside blocks; gating and LRA blocks run.
        for _ in 0..16 {
            for chunk in x.chunks(333) {
                meter.process(&[chunk, chunk]);
            }
        }
        let _ = (
            meter.integrated(),
            meter.loudness_range(),
            meter.short_term(),
        );
        meter.reset();
        let _ = tp4.process_block(&x) + tp8.process_block(&x);
        tp4.reset();
    });
    assert_eq!(violation_count(), 0, "allocation inside stage processing");
}

#[test]
fn detector_catches_allocations() {
    // Guards against the test above passing because the detector is inactive.
    reset_violation_count();
    assert_no_alloc(|| {
        let v = std::hint::black_box(vec![1u8; 16]);
        drop(v);
    });
    assert!(violation_count() > 0);
}
