//! Meter data from the audio thread to the editor (PLAN.md §6).
//!
//! - Peaks and gain reduction: [`AtomicF32`]s holding the maximum since the GUI last read them
//!   (`fetch_max` on the audio thread, `swap` on the GUI thread).
//! - HISTORY: one [`HistoryFrame`] about every [`FRAME_SAMPLES`] samples through an `rtrb` ring.
//! - SCOPE: 25 ms of input (after Push) and output starting at a transient, published as a
//!   whole through a `triple_buffer`.
//!
//! - Loudness (output, momentary / short-term / integrated), true peak and safety-clamp count
//!   since the last RESET, matched-bypass state: latest values in atomics. Loudness and true
//!   peak measure the processed signal whatever is monitored (delta, bypass, matched
//!   comparison), so PLR and integrated survive auditioning; the OUT peak bar, history and
//!   scope show what is heard.
//! - Learn: [`crate::learn`], wired through the same pair of ends.
//!
//! The audio side ([`AudioTelemetry`]) never locks or allocates in [`AudioTelemetry::publish`]
//! or [`AudioTelemetry::capture_input`]; its buffers are sized in [`AudioTelemetry::prepare`],
//! which runs in `activate`. History and scope are only produced while the editor is open.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

use nice_plug::prelude::AtomicF32;
use rozkurwiator_dsp::MeterFrame;
use rozkurwiator_ui::{
    HistoryFrame, LearnStatus, MeterReadout, NO_VALUE, SCOPE_CAPACITY, ScopeSnapshot,
    TelemetrySource,
};

use crate::learn::{self, LearnCapture, LearnRunner};
use crate::params::RkParams;

/// Samples per history frame and per engine call in `process`.
pub const FRAME_SAMPLES: usize = 256;

/// History frames buffered between GUI frames: about 5 s at 48 kHz.
const HISTORY_RING: usize = 1024;

/// Scope window, seconds.
const SCOPE_SECONDS: f32 = 0.025;

/// Minimum time between scope captures, seconds.
const SCOPE_MIN_GAP: f32 = 0.1;

/// The scope free-runs when no transient arrives for this long, seconds.
const SCOPE_MAX_GAP: f32 = 1.0;

/// Sentinel for "not activated yet" in [`Shared::latency`].
const NO_LATENCY: u32 = u32::MAX;

/// Values shared between both sides.
struct Shared {
    /// Input sample peak, linear, max since last read.
    in_peak: AtomicF32,
    /// Output sample peak, linear, max since last read.
    out_peak: AtomicF32,
    /// Clipper gain reduction, dB, max since last read.
    clip_gr: AtomicF32,
    /// Limiter gain reduction, dB, max since last read.
    lim_gr: AtomicF32,
    /// Output loudness, LUFS, latest value; NaN when silent.
    momentary: AtomicF32,
    short_term: AtomicF32,
    integrated: AtomicF32,
    /// Output true peak since the last reset, dBTP; NaN when silent.
    true_peak: AtomicF32,
    /// Safety clamp hits since the last reset.
    clamp_count: AtomicU32,
    /// Matched-bypass attenuation, dB, and whether a comparison runs.
    match_gain_db: AtomicF32,
    comparing: AtomicBool,
    /// Sample rate, Hz; 0 before activation.
    sample_rate: AtomicF32,
    /// Reported latency, samples; [`NO_LATENCY`] before activation.
    latency: AtomicU32,
    /// Set by the GUI, cleared by the audio thread.
    reset_integrated: AtomicBool,
}

/// Creates both ends of the bridge. `params` give Learn the settings to search with.
pub fn channel(params: Arc<RkParams>) -> (AudioTelemetry, GuiTelemetry) {
    let shared = Arc::new(Shared {
        in_peak: AtomicF32::new(0.0),
        out_peak: AtomicF32::new(0.0),
        clip_gr: AtomicF32::new(0.0),
        lim_gr: AtomicF32::new(0.0),
        momentary: AtomicF32::new(NO_VALUE),
        short_term: AtomicF32::new(NO_VALUE),
        integrated: AtomicF32::new(NO_VALUE),
        true_peak: AtomicF32::new(NO_VALUE),
        clamp_count: AtomicU32::new(0),
        match_gain_db: AtomicF32::new(0.0),
        comparing: AtomicBool::new(false),
        sample_rate: AtomicF32::new(0.0),
        latency: AtomicU32::new(NO_LATENCY),
        reset_integrated: AtomicBool::new(false),
    });
    let (history_tx, history_rx) = rtrb::RingBuffer::new(HISTORY_RING);
    let (scope_tx, scope_rx) = triple_buffer::triple_buffer(&ScopeSnapshot::default());
    let (capture, runner) = learn::channel(params);
    (
        AudioTelemetry {
            shared: shared.clone(),
            history: history_tx,
            scope: scope_tx,
            delay: Vec::new(),
            delay_pos: 0,
            frame: FrameAccumulator::default(),
            trigger: ScopeTrigger::default(),
            true_peak: 0.0,
            clamps: 0,
            capture,
        },
        GuiTelemetry {
            shared,
            history: history_rx,
            scope: scope_rx,
            learn: runner,
        },
    )
}

fn lin_to_db(lin: f32) -> f32 {
    if lin > 0.0 {
        20.0 * lin.log10()
    } else {
        -120.0
    }
}

/// `-inf` (silence) and other non-finite readings become [`NO_VALUE`].
fn finite_or_none(v: f32) -> f32 {
    if v.is_finite() { v } else { NO_VALUE }
}

/// Running maxima of the history frame being built.
#[derive(Default)]
struct FrameAccumulator {
    samples: u32,
    pushed_peak: f32,
    out_peak: f32,
    clip_gr_db: f32,
    lim_gr_db: f32,
}

/// Transient detector and capture position for the scope.
#[derive(Default)]
struct ScopeTrigger {
    /// Peak follower of the input, fast release.
    fast: f32,
    /// Average of the input level, slow.
    slow: f32,
    fast_release: f32,
    slow_coeff: f32,
    /// Samples since the last capture started.
    since: u32,
    min_gap: u32,
    max_gap: u32,
    /// Capture length, samples.
    window: usize,
    /// Write position while capturing.
    capture: Option<usize>,
}

impl ScopeTrigger {
    fn prepare(&mut self, sample_rate: f32) {
        self.fast_release = (-1.0 / (0.005 * sample_rate)).exp();
        self.slow_coeff = 1.0 - (-1.0 / (0.15 * sample_rate)).exp();
        self.min_gap = (SCOPE_MIN_GAP * sample_rate) as u32;
        self.max_gap = (SCOPE_MAX_GAP * sample_rate) as u32;
        self.window = ((SCOPE_SECONDS * sample_rate) as usize).clamp(1, SCOPE_CAPACITY);
        self.fast = 0.0;
        self.slow = 0.0;
        self.since = 0;
        self.capture = None;
    }

    /// Feeds one input sample; returns `true` when a capture should start here.
    fn detect(&mut self, input: f32) -> bool {
        let a = input.abs();
        self.fast = a.max(self.fast * self.fast_release);
        self.slow += self.slow_coeff * (a - self.slow);
        self.since = self.since.saturating_add(1);
        if self.capture.is_some() || self.since < self.min_gap {
            return false;
        }
        let transient = self.fast > 2.0 * self.slow && a > 0.01;
        transient || self.since >= self.max_gap
    }
}

/// Audio-thread end of the bridge. Owned by the plugin.
pub struct AudioTelemetry {
    shared: Arc<Shared>,
    history: rtrb::Producer<HistoryFrame>,
    scope: triple_buffer::Input<ScopeSnapshot>,
    /// Delay line that aligns the pushed input with the output (engine latency).
    delay: Vec<f32>,
    delay_pos: usize,
    frame: FrameAccumulator,
    trigger: ScopeTrigger,
    /// Output true peak since the last reset, linear.
    true_peak: f32,
    /// Safety clamp hits since the last reset.
    clamps: u32,
    capture: LearnCapture,
}

impl AudioTelemetry {
    /// Sizes the buffers for `sample_rate` and the engine latency. Called from `activate`
    /// (may allocate).
    pub fn prepare(&mut self, sample_rate: f32, latency_samples: u32) {
        self.delay.clear();
        self.delay.resize(latency_samples as usize + 1, 0.0);
        self.delay_pos = 0;
        self.frame = FrameAccumulator::default();
        self.trigger.prepare(sample_rate);
        self.capture.prepare(sample_rate);
        self.reset_meters();
        self.shared
            .sample_rate
            .store(sample_rate, Ordering::Relaxed);
        self.shared
            .latency
            .store(latency_samples, Ordering::Relaxed);
    }

    /// Clears the delay line and the frame being built. Real-time safe.
    pub fn reset(&mut self) {
        self.delay.fill(0.0);
        self.frame = FrameAccumulator::default();
        self.trigger.capture = None;
    }

    /// Whether the GUI asked to reset integrated loudness and true peak. Clears the request.
    pub fn take_reset_request(&self) -> bool {
        self.shared.reset_integrated.swap(false, Ordering::Relaxed)
    }

    /// Clears the true-peak maximum and the clamp count (the engine's loudness meters are
    /// reset by the caller). Real-time safe.
    pub fn reset_meters(&mut self) {
        self.true_peak = 0.0;
        self.clamps = 0;
        let s = &self.shared;
        s.true_peak.store(NO_VALUE, Ordering::Relaxed);
        s.clamp_count.store(0, Ordering::Relaxed);
        s.integrated.store(NO_VALUE, Ordering::Relaxed);
    }

    /// Feeds the input before Push to Learn's capture (a no-op unless a capture runs).
    /// Real-time safe.
    pub fn capture_input(&mut self, left: &[f32], right: &[f32]) {
        self.capture.process(left, right);
    }

    /// Publishes one engine call of at most [`FRAME_SAMPLES`] samples.
    ///
    /// `pushed` is the mono input after Push (before processing; non-finite samples count as
    /// 0), `out_l` / `out_r` the output as heard, `meter` the engine's meter for this call.
    /// Peaks, history and scope show what is heard; loudness and true peak come from `meter`
    /// and measure the processed signal whatever the monitoring route (see the engine docs). With `editor_open == false`
    /// only the atomics are updated.
    pub fn publish(
        &mut self,
        pushed: &[f32],
        out_l: &[f32],
        out_r: &[f32],
        meter: &MeterFrame,
        editor_open: bool,
    ) {
        let s = &self.shared;
        s.in_peak
            .fetch_max(meter.in_peak[0].max(meter.in_peak[1]), Ordering::Relaxed);
        s.out_peak
            .fetch_max(meter.out_peak[0].max(meter.out_peak[1]), Ordering::Relaxed);
        s.clip_gr.fetch_max(meter.clip_gr_db, Ordering::Relaxed);
        s.lim_gr.fetch_max(meter.lim_gr_db, Ordering::Relaxed);
        let loud = &meter.out_loudness;
        s.momentary
            .store(finite_or_none(loud.momentary), Ordering::Relaxed);
        s.short_term
            .store(finite_or_none(loud.short_term), Ordering::Relaxed);
        s.integrated
            .store(finite_or_none(loud.integrated), Ordering::Relaxed);
        self.true_peak = self
            .true_peak
            .max(meter.out_true_peak[0].max(meter.out_true_peak[1]));
        if self.true_peak > 0.0 {
            s.true_peak
                .store(lin_to_db(self.true_peak), Ordering::Relaxed);
        }
        self.clamps = self.clamps.saturating_add(meter.clamp_count);
        s.clamp_count.store(self.clamps, Ordering::Relaxed);
        s.match_gain_db
            .store(meter.match_gain_db, Ordering::Relaxed);
        s.comparing.store(meter.comparing, Ordering::Relaxed);

        if !editor_open || self.delay.is_empty() {
            return;
        }
        let len = pushed.len().min(out_l.len()).min(out_r.len());
        for i in 0..len {
            // Input delayed by the engine latency, so it lines up with the output. `pushed`
            // comes straight from the host: a NaN would stick in the trigger's slow average
            // (and the engine reads non-finite input as 0 too).
            let x = pushed[i];
            self.delay[self.delay_pos] = if x.is_finite() { x } else { 0.0 };
            self.delay_pos = (self.delay_pos + 1) % self.delay.len();
            let delayed = self.delay[self.delay_pos];
            let out = 0.5 * (out_l[i] + out_r[i]);

            if self.trigger.detect(delayed) {
                self.trigger.capture = Some(0);
                self.trigger.since = 0;
            }
            if let Some(pos) = self.trigger.capture {
                let window = self.trigger.window;
                let buf = self.scope.input_buffer_mut();
                buf.input[pos] = delayed;
                buf.output[pos] = out;
                if pos + 1 >= window {
                    buf.len = window;
                    self.scope.publish();
                    self.trigger.capture = None;
                } else {
                    self.trigger.capture = Some(pos + 1);
                }
            }

            let f = &mut self.frame;
            f.pushed_peak = f.pushed_peak.max(delayed.abs());
            f.out_peak = f.out_peak.max(out_l[i].abs().max(out_r[i].abs()));
        }
        let f = &mut self.frame;
        f.samples += len as u32;
        f.clip_gr_db = f.clip_gr_db.max(meter.clip_gr_db);
        f.lim_gr_db = f.lim_gr_db.max(meter.lim_gr_db);
        if f.samples as usize >= FRAME_SAMPLES {
            let frame = HistoryFrame {
                samples: f.samples,
                pushed_peak_db: lin_to_db(f.pushed_peak),
                out_peak_db: lin_to_db(f.out_peak),
                clip_gr_db: f.clip_gr_db,
                lim_gr_db: f.lim_gr_db,
                short_term_lufs: finite_or_none(meter.out_loudness.short_term),
            };
            // A full ring means the GUI stalled; dropping frames is fine.
            let _ = self.history.push(frame);
            self.frame = FrameAccumulator::default();
        }
    }
}

/// GUI end of the bridge. Moved into the editor.
pub struct GuiTelemetry {
    shared: Arc<Shared>,
    history: rtrb::Consumer<HistoryFrame>,
    scope: triple_buffer::Output<ScopeSnapshot>,
    learn: LearnRunner,
}

impl TelemetrySource for GuiTelemetry {
    fn read_meters(&mut self) -> MeterReadout {
        let s = &self.shared;
        let peak = |a: &AtomicF32| {
            let v = a.swap(0.0, Ordering::Relaxed);
            if v > 0.0 { lin_to_db(v) } else { NO_VALUE }
        };
        MeterReadout {
            in_peak_db: peak(&s.in_peak),
            out_peak_db: peak(&s.out_peak),
            clip_gr_db: s.clip_gr.swap(0.0, Ordering::Relaxed),
            lim_gr_db: s.lim_gr.swap(0.0, Ordering::Relaxed),
            momentary_lufs: s.momentary.load(Ordering::Relaxed),
            short_term_lufs: s.short_term.load(Ordering::Relaxed),
            integrated_lufs: s.integrated.load(Ordering::Relaxed),
            true_peak_db: s.true_peak.load(Ordering::Relaxed),
            clamp_count: s.clamp_count.load(Ordering::Relaxed),
            match_gain_db: s.match_gain_db.load(Ordering::Relaxed),
            comparing: s.comparing.load(Ordering::Relaxed),
        }
    }

    fn drain_history(&mut self, sink: &mut dyn FnMut(HistoryFrame)) {
        while let Ok(frame) = self.history.pop() {
            sink(frame);
        }
    }

    fn new_scope(&mut self) -> Option<&ScopeSnapshot> {
        if self.scope.update() {
            Some(self.scope.output_buffer())
        } else {
            None
        }
    }

    fn sample_rate(&self) -> Option<f32> {
        let sr = self.shared.sample_rate.load(Ordering::Relaxed);
        (sr > 0.0).then_some(sr)
    }

    fn latency_samples(&self) -> Option<u32> {
        let latency = self.shared.latency.load(Ordering::Relaxed);
        (latency != NO_LATENCY).then_some(latency)
    }

    fn request_reset_integrated(&mut self) {
        self.shared.reset_integrated.store(true, Ordering::Relaxed);
    }

    fn learn_available(&self) -> bool {
        self.learn.available()
    }

    fn request_learn(&mut self, target_lufs: f32) {
        self.learn.request(target_lufs);
    }

    fn learn_status(&mut self) -> LearnStatus {
        self.learn.status()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meter(in_peak: f32, out_peak: f32, clip: f32, lim: f32) -> MeterFrame {
        MeterFrame {
            in_peak: [in_peak, 0.0],
            out_peak: [0.0, out_peak],
            clip_gr_db: clip,
            lim_gr_db: lim,
            ..MeterFrame::default()
        }
    }

    #[test]
    fn meters_hold_the_max_since_last_read() {
        let (mut audio, mut gui) = channel(Arc::new(RkParams::default()));
        audio.prepare(48000.0, 64);
        let silence = [0.0; 16];
        audio.publish(
            &silence,
            &silence,
            &silence,
            &meter(0.5, 0.25, 1.0, 2.0),
            false,
        );
        audio.publish(
            &silence,
            &silence,
            &silence,
            &meter(0.1, 0.5, 3.0, 0.5),
            false,
        );
        let r = gui.read_meters();
        assert!((r.in_peak_db - lin_to_db(0.5)).abs() < 1e-4);
        assert!((r.out_peak_db - lin_to_db(0.5)).abs() < 1e-4);
        assert_eq!(r.clip_gr_db, 3.0);
        assert_eq!(r.lim_gr_db, 2.0);
        assert!(r.integrated_lufs.is_nan(), "silence has no loudness");
        assert!(r.true_peak_db.is_nan());
        // Reset after reading.
        let r = gui.read_meters();
        assert!(r.in_peak_db.is_nan());
        assert_eq!(r.clip_gr_db, 0.0);
        assert_eq!(gui.latency_samples(), Some(64));
        assert_eq!(gui.sample_rate(), Some(48000.0));
    }

    #[test]
    fn history_and_scope_only_while_open() {
        let (mut audio, mut gui) = channel(Arc::new(RkParams::default()));
        audio.prepare(48000.0, 0);
        let input = [0.5; FRAME_SAMPLES];
        let m = meter(0.5, 0.5, 0.0, 0.0);
        audio.publish(&input, &input, &input, &m, false);
        let mut count = 0;
        gui.drain_history(&mut |_| count += 1);
        assert_eq!(count, 0);

        // A step from silence is a transient: the scope captures the next 25 ms.
        let silence = [0.0; FRAME_SAMPLES];
        for _ in 0..40 {
            audio.publish(&silence, &silence, &silence, &m, true);
        }
        assert!(gui.new_scope().is_none());
        for _ in 0..10 {
            audio.publish(&input, &input, &input, &m, true);
        }
        let mut frames = Vec::new();
        gui.drain_history(&mut |f| frames.push(f));
        assert_eq!(frames.len(), 50);
        assert_eq!(frames[0].samples, FRAME_SAMPLES as u32);
        assert!((frames[49].pushed_peak_db - lin_to_db(0.5)).abs() < 1e-4);
        let scope = gui.new_scope().expect("scope captured");
        assert_eq!(scope.len, 1200);
        assert_eq!(scope.input()[0], 0.5);
        assert!(gui.new_scope().is_none(), "each snapshot is delivered once");
    }

    /// A NaN from the host must not disable the scope's transient trigger.
    #[test]
    fn non_finite_input_does_not_stop_the_scope_trigger() {
        let (mut audio, mut gui) = channel(Arc::new(RkParams::default()));
        audio.prepare(48000.0, 0);
        let m = meter(0.5, 0.5, 0.0, 0.0);
        let input = [0.5; FRAME_SAMPLES];
        let silence = [0.0; FRAME_SAMPLES];
        let mut bad = silence;
        bad[10] = f32::NAN;
        audio.publish(&bad, &silence, &silence, &m, true);
        for _ in 0..40 {
            audio.publish(&silence, &silence, &silence, &m, true);
        }
        assert!(gui.new_scope().is_none());
        for _ in 0..10 {
            audio.publish(&input, &input, &input, &m, true);
        }
        let scope = gui.new_scope().expect("transient still triggers");
        assert_eq!(scope.input()[0], 0.5);
        assert!(scope.input().iter().all(|v| v.is_finite()));
    }

    #[test]
    fn reset_request_is_taken_once() {
        let (audio, mut gui) = channel(Arc::new(RkParams::default()));
        assert!(!audio.take_reset_request());
        gui.request_reset_integrated();
        assert!(audio.take_reset_request());
        assert!(!audio.take_reset_request());
    }

    #[test]
    fn loudness_true_peak_and_clamps_until_reset() {
        let (mut audio, mut gui) = channel(Arc::new(RkParams::default()));
        audio.prepare(48000.0, 0);
        let mut m = meter(0.5, 0.5, 0.0, 0.0);
        m.out_true_peak = [0.5, 0.25];
        m.out_loudness.integrated = -9.0;
        m.clamp_count = 2;
        let x = [0.0; 4];
        audio.publish(&x, &x, &x, &m, false);
        m.out_true_peak = [0.1, 0.1];
        audio.publish(&x, &x, &x, &m, false);
        let r = gui.read_meters();
        assert!(
            (r.true_peak_db - lin_to_db(0.5)).abs() < 1e-4,
            "max is held"
        );
        assert_eq!(r.integrated_lufs, -9.0);
        assert_eq!(r.clamp_count, 4);
        audio.reset_meters();
        let r = gui.read_meters();
        assert!(r.true_peak_db.is_nan());
        assert_eq!(r.clamp_count, 0);
    }
}
