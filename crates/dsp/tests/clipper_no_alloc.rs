//! The detail clipper and trim must not allocate on the audio thread: `process`,
//! `set_params` (including SHAPE changes, which rebuild the idle table in place),
//! `set_oversampling`, `reset` and installing pre-built shape tables.

use assert_no_alloc::{AllocDisabler, assert_no_alloc, reset_violation_count, violation_count};
use rozkurwiator_dsp::clipper::{ClipperParams, DetailClipper, ShapeTables, Trim};

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[test]
fn clipper_does_not_allocate() {
    let mut c = DetailClipper::new(44_100.0, 256);
    let mut left: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.05).sin() * 2.0).collect();
    let mut right: Vec<f32> = left.iter().map(|v| -0.7 * v).collect();
    let prebuilt = ShapeTables::for_shape(33.0);
    let mut trim = Trim::new(44_100.0);

    reset_violation_count();
    let old = assert_no_alloc(|| {
        for (i, factor) in [1, 2, 4, 8, 16, 8].into_iter().enumerate() {
            c.set_oversampling(factor);
            for shape in [0.0, 37.5, 75.0, 100.0] {
                let p = ClipperParams {
                    on: i != 2,
                    ceiling_db: -0.1 - i as f32,
                    shape,
                    detail: 25.0 * i as f32,
                    symmetry: 40.0 * i as f32 - 100.0,
                };
                c.set_params(&p);
                // Longer than max_block, so the internal split runs too.
                c.process(&mut left, &mut right);
                c.process(&mut left[..7], &mut right[..7]);
                let _ = c.gain_reduction_db();
            }
        }
        c.set_trim_enabled(false);
        c.process(&mut left, &mut right);
        c.set_trim_enabled(true);
        c.reset();
        c.process(&mut left, &mut right);
        for &v in &left {
            let _ = trim.process_sample(v, 0.5, true);
        }
        trim.reset();
        c.install_shape_tables(prebuilt)
    });
    assert_eq!(violation_count(), 0, "allocation on the audio thread");
    drop(old);
}

/// The needle stage (#57) in its active path, at every factor, through a reset and through
/// switches between 1x and higher factors: impulses every 300 samples far over the threshold,
/// in silence.
#[test]
fn needles_do_not_allocate() {
    let mut c = DetailClipper::new(48_000.0, 256);
    let impulses: Vec<f32> = (0..2048)
        .map(|i| if i % 300 == 17 { 4.0 } else { 0.0 })
        .collect();
    let (mut left, mut right) = (impulses.clone(), impulses.clone());
    let mut first = None;
    reset_violation_count();
    assert_no_alloc(|| {
        for factor in [1, 2, 4, 8, 16] {
            c.set_oversampling(factor);
            for detail in [0.0, 100.0] {
                c.set_params(&ClipperParams {
                    on: true,
                    ceiling_db: 0.0,
                    shape: 100.0,
                    detail,
                    symmetry: 0.0,
                });
                for _ in 0..3 {
                    left.copy_from_slice(&impulses);
                    right.copy_from_slice(&impulses);
                    c.process(&mut left, &mut right);
                    c.process(&mut left[..7], &mut right[..7]);
                }
                if factor == 2 {
                    let at = 17 + c.latency_samples();
                    first.get_or_insert([left[at - 1], left[at], left[at + 1]]);
                }
            }
            c.reset();
        }
        // Switches between 1x and higher factors with needles in warm-up and crossfade,
        // where the needle stage runs for the whole switch and the trim blends its readings.
        for factor in [1, 2, 1, 8, 4, 1] {
            c.set_oversampling(factor);
            for _ in 0..2 {
                left.copy_from_slice(&impulses);
                right.copy_from_slice(&impulses);
                c.process(&mut left, &mut right);
            }
        }
    });
    assert_eq!(violation_count(), 0, "allocation with needles");
    // At 2x the needle left as a scaled impulse at the threshold: the stage really ran
    // (without it, the decimation filter spreads the clip error to the neighbours; at 1x the
    // stage is off and the memoryless clip does the same by itself).
    let [before, at, after] = first.unwrap();
    assert!((at - 1.0).abs() < 0.01, "{at}");
    assert!(
        before.abs() < 1e-3 && after.abs() < 1e-3,
        "{before} {after}"
    );
}
