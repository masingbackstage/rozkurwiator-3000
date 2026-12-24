//! `Engine::process`, `Engine::reset` and the processing of every stage must not allocate.

use assert_no_alloc::{AllocDisabler, assert_no_alloc, reset_violation_count, violation_count};
use rozkurwiator_dsp::clipper::ShapeTables;
use rozkurwiator_dsp::loudness::LoudnessMeter;
use rozkurwiator_dsp::oversampling::{DryEquivalent, MAX_FACTOR_LOG2, Oversampler, RateFamily};
use rozkurwiator_dsp::true_peak::TruePeakDetector;
use rozkurwiator_dsp::{
    ClipMode, Compare, DeltaSolo, DitherMode, Engine, EngineParams, Oversampling,
};

#[global_allocator]
static ALLOC: AllocDisabler = AllocDisabler;

#[test]
fn process_and_reset_do_not_allocate() {
    let mut engine = Engine::new();
    engine.prepare(48_000.0, 256, false);
    engine.set_external_shape_tables(true);
    // Built off the "audio thread" (outside the no-alloc section), installed inside it.
    let mut spare = vec![
        ShapeTables::for_shape(20.0),
        ShapeTables::for_shape(100.0),
        ShapeTables::for_shape(50.0),
    ];
    let mut retired = Vec::with_capacity(spare.len());

    let mut left: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.01).sin()).collect();
    let mut right = left.clone();
    // Push +14 dB so every stage works on the sine.
    let base = EngineParams {
        push_db: 14.0,
        ..EngineParams::default()
    };
    let param_sets = [
        base,
        EngineParams {
            delta: true,
            ..base
        },
        EngineParams {
            delta: true,
            delta_solo: DeltaSolo::Clip,
            ..base
        },
        EngineParams {
            compare: Compare::Wet,
            ..base
        },
        EngineParams {
            compare: Compare::Dry,
            ..base
        },
        EngineParams {
            attack: 60.0,
            ..base
        },
        EngineParams { ..base },
        EngineParams {
            bypass: true,
            ..base
        },
        EngineParams {
            oversampling: Oversampling::X1,
            push_db: 24.0,
            ceiling_db: -3.0,
            out_trim_db: -6.0,
            ..base
        },
        EngineParams {
            oversampling: Oversampling::X4,
            sat_on: false,
            clip_shape: 20.0,
            lim_lookahead_ms: 5.0,
            dither: DitherMode::Shaped16,
            ..base
        },
        EngineParams {
            oversampling: Oversampling::X2,
            lim_on: false,
            clip_mode: rozkurwiator_dsp::ClipMode::Transparent,
            true_peak: false,
            ..base
        },
        EngineParams {
            oversampling: Oversampling::X8,
            clip_shape: 100.0,
            auto_release: false,
            ..base
        },
        // Module bypasses (#61): the clipper off, then everything off.
        EngineParams {
            clip_on: false,
            ..base
        },
        EngineParams {
            oversampling: Oversampling::X8,
            sat_on: false,
            clip_on: false,
            lim_on: false,
            ..base
        },
        base,
    ];

    reset_violation_count();
    assert_no_alloc(|| {
        for (i, p) in param_sets.iter().enumerate() {
            // Longer than max_block, so the internal split runs too.
            engine.process(&mut left, &mut right, p);
            engine.process(&mut left[..7], &mut right[..7], p);
            let _ = engine.meter();
            let _ = engine.shape_request();
            if let Some(tables) = spare.pop() {
                retired.push(engine.install_shape_tables(tables));
            }
            if i == 3 {
                engine.reset_meters();
            }
        }
        engine.reset();
    });
    assert_eq!(violation_count(), 0, "allocation inside process/reset");
    assert_eq!(retired.len(), 3);
}

/// The needle stage (#57) in its active path: impulses every 300 samples far over the
/// threshold, in silence, at every factor (16x through the offline render), in both clipper
/// modes, with a reset in between.
#[test]
fn needles_do_not_allocate() {
    let impulses = |len: usize| -> Vec<f32> {
        (0..len)
            .map(|i| match i % 300 {
                17 => 1.0,
                167 => -0.8,
                _ => 0.0,
            })
            .collect()
    };
    for offline in [false, true] {
        let mut engine = Engine::new();
        engine.prepare(48_000.0, 256, offline);
        let mut left = impulses(2048);
        let mut right = impulses(2048);
        let factors: &[Oversampling] = if offline {
            &[Oversampling::X8]
        } else {
            &[
                Oversampling::X1,
                Oversampling::X2,
                Oversampling::X4,
                Oversampling::X8,
            ]
        };
        reset_violation_count();
        assert_no_alloc(|| {
            for &oversampling in factors {
                for clip_mode in [ClipMode::Clip, ClipMode::Transparent] {
                    let p = EngineParams {
                        push_db: 12.0,
                        oversampling,
                        clip_mode,
                        clip_detail: 100.0,
                        ..EngineParams::default()
                    };
                    for _ in 0..3 {
                        engine.process(&mut left, &mut right, &p);
                        engine.process(&mut left[..7], &mut right[..7], &p);
                    }
                    engine.reset();
                }
            }
        });
        assert_eq!(
            violation_count(),
            0,
            "allocation with needles, offline {offline}"
        );
    }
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
