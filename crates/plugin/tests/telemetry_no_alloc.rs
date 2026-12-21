//! The audio side of the editor telemetry must not allocate.
//!
//! nice-plug installs its allocation checker as the global allocator in debug builds, so this
//! uses the same crate. An allocation inside `assert_no_alloc` aborts the test binary.

use std::sync::Arc;

use nice_assert_no_alloc::assert_no_alloc;
use rozkurwiator::RkParams;
use rozkurwiator::telemetry::{self, FRAME_SAMPLES};
use rozkurwiator_dsp::MeterFrame;
use rozkurwiator_ui::{LearnStatus, TelemetrySource};

#[test]
fn publish_does_not_allocate() {
    let (mut audio, mut gui) = telemetry::channel(Arc::new(RkParams::default()));
    audio.prepare(48_000.0, 100);
    // A Learn capture runs on the audio thread during the test.
    gui.request_learn(-9.0);
    let signal: Vec<f32> = (0..FRAME_SAMPLES)
        .map(|i| if i % 64 == 0 { 0.9 } else { 0.01 })
        .collect();
    let meter = MeterFrame {
        in_peak: [0.5, 0.4],
        out_peak: [0.8, 0.7],
        clip_gr_db: 1.0,
        lim_gr_db: 2.0,
        ..MeterFrame::default()
    };

    assert_no_alloc(|| {
        // Two seconds with the editor open: history frames, scope captures, ring overflow.
        for _ in 0..(2 * 48_000 / FRAME_SAMPLES) {
            audio.capture_input(&signal, &signal);
            audio.publish(&signal, &signal, &signal, &meter, true);
            audio.publish(&signal[..7], &signal[..7], &signal[..7], &meter, true);
        }
        let _ = audio.take_reset_request();
        audio.reset_meters();
        audio.reset();
    });
    assert!(
        matches!(gui.learn_status(), LearnStatus::Listening(f) if f > 0.3),
        "the capture ran"
    );
    gui.request_learn(-9.0); // cancel

    let mut frames = 0;
    gui.drain_history(&mut |_| frames += 1);
    assert!(frames > 0);
    assert!(gui.new_scope().is_some());
}
