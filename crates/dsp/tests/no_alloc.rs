//! `Engine::process` and `Engine::reset` must not allocate.

use assert_no_alloc::{AllocDisabler, assert_no_alloc, reset_violation_count, violation_count};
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
fn detector_catches_allocations() {
    // Guards against the test above passing because the detector is inactive.
    reset_violation_count();
    assert_no_alloc(|| {
        let v = std::hint::black_box(vec![1u8; 16]);
        drop(v);
    });
    assert!(violation_count() > 0);
}
