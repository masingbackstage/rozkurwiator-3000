//! `Saturation::set_params`, `set_oversampling`, `process` and `reset` must not allocate.

use assert_no_alloc::{AllocDisabler, assert_no_alloc, reset_violation_count, violation_count};
use rozkurwiator_dsp::saturation::{Saturation, SaturationParams};

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[test]
fn saturation_does_not_allocate() {
    let mut sat = Saturation::new(44_100.0, 256);
    let mut left: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.03).sin() * 1.8).collect();
    let mut right: Vec<f32> = left.iter().map(|v| v * -0.3).collect();
    let base = SaturationParams::default();
    let sets = [
        base,
        SaturationParams {
            drive: 100.0,
            even_odd: 100.0,
            ..base
        },
        SaturationParams {
            freq_hz: 200.0,
            ..base
        },
        SaturationParams {
            freq_hz: 1500.0,
            drive: 60.0,
            even_odd: 0.0,
            ..base
        },
        SaturationParams { on: false, ..base },
        SaturationParams { mix: 0.0, ..base },
        SaturationParams {
            drive: 0.0,
            ceiling_db: -3.0,
            ..base
        },
    ];

    reset_violation_count();
    assert_no_alloc(|| {
        for factor in [8u32, 1, 16, 2, 4, 8] {
            sat.set_oversampling(factor);
            for p in &sets {
                sat.set_params(p);
                // Longer than max_block, odd lengths and sub-block remainders.
                sat.process(&mut left, &mut right);
                sat.process(&mut left[..7], &mut right[..7]);
                sat.process(&mut left[..33], &mut right[..33]);
            }
        }
        sat.reset();
        sat.process(&mut left, &mut right);
    });
    assert_eq!(violation_count(), 0, "allocation inside saturation");
    assert!(left.iter().chain(&right).all(|v| v.is_finite()));
}
