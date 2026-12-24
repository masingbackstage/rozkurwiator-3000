//! Meter data from the audio thread to the editor (PLAN.md §6).
//!
//! - Peaks and gain reduction: [`AtomicF32`]s holding the maximum since the GUI last read them
//!   (`fetch_max` on the audio thread, `swap` on the GUI thread).
//! - WAVEFORM: one [`HistoryFrame`] about every [`FRAME_SAMPLES`] samples through an `rtrb` ring.
//! - SCOPE: 100 ms of input (after Push) and output around a trigger (20 ms before it),
//!   published as a whole through a `triple_buffer`. The trigger is a transient or, when the
//!   editor asks for it, the input crossing the ceiling ([`ScopeTriggerMode`]). A ring of the
//!   last 100 ms provides the part before the trigger.
//!
//! - Loudness (output, momentary / short-term / integrated), true peak and safety-clamp count
//!   since the last RESET, TP safety gain reduction since the last RESET, matched-bypass state: latest values in atomics. Loudness and true
//!   peak measure the processed signal whatever is monitored (delta, bypass, matched
//!   comparison), so PLR and integrated survive auditioning; the OUT peak bar, history and
//!   scope show what is heard.
//! - Learn: [`crate::learn`], wired through the same pair of ends.
//!
//! The audio side ([`AudioTelemetry`]) never locks or allocates in [`AudioTelemetry::publish`]
//! or [`AudioTelemetry::capture_input`]; its buffers are sized in [`AudioTelemetry::prepare`],
//! which runs in `activate`. History and scope are only produced while the editor is open.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, Ordering};

use nice_plug::prelude::AtomicF32;
use rozkurwiator_dsp::MeterFrame;
use rozkurwiator_ui::{
    HistoryFrame, LearnStatus, MeterReadout, NO_VALUE, SCOPE_CAPACITY, SCOPE_PRE_SECONDS,
    SCOPE_SECONDS, ScopeSnapshot, ScopeTriggerMode, TelemetrySource,
};

use crate::learn::{self, LearnCapture, LearnRunner};
use crate::params::{CompareChoice, RkParams};

/// Samples per history frame and per engine call in `process`.
pub const FRAME_SAMPLES: usize = 256;

/// History frames buffered between GUI frames: about 5 s at 48 kHz.
const HISTORY_RING: usize = 1024;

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
    /// TP safety gain reduction since the last reset, dB.
    safety_gr: AtomicF32,
    /// TP safety gain reduction, dB, max since last read.
    safety_now: AtomicF32,
    /// Matched-bypass attenuation, dB, and whether a comparison runs.
    match_gain_db: AtomicF32,
    comparing: AtomicBool,
    /// Clipper threshold above the ceiling (BALANCE), dB, latest value.
    clip_offset_db: AtomicF32,
    /// Sample rate, Hz; 0 before activation.
    sample_rate: AtomicF32,
    /// Reported latency, samples; [`NO_LATENCY`] before activation.
    latency: AtomicU32,
    /// Set by the GUI, cleared by the audio thread.
    reset_integrated: AtomicBool,
    /// Scope trigger mode, set by the GUI ([`trigger_mode_to_u8`]).
    scope_trigger: AtomicU8,
}

fn trigger_mode_to_u8(mode: ScopeTriggerMode) -> u8 {
    match mode {
        ScopeTriggerMode::Transient => 0,
        ScopeTriggerMode::OverCeiling => 1,
    }
}

fn trigger_mode_from_u8(v: u8) -> ScopeTriggerMode {
    match v {
        1 => ScopeTriggerMode::OverCeiling,
        _ => ScopeTriggerMode::Transient,
    }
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
        safety_gr: AtomicF32::new(0.0),
        safety_now: AtomicF32::new(0.0),
        match_gain_db: AtomicF32::new(0.0),
        comparing: AtomicBool::new(false),
        clip_offset_db: AtomicF32::new(0.0),
        sample_rate: AtomicF32::new(0.0),
        latency: AtomicU32::new(NO_LATENCY),
        reset_integrated: AtomicBool::new(false),
        scope_trigger: AtomicU8::new(0),
    });
    let (history_tx, history_rx) = rtrb::RingBuffer::new(HISTORY_RING);
    let (scope_tx, scope_rx) = triple_buffer::triple_buffer(&ScopeSnapshot::default());
    let (capture, runner) = learn::channel(params.clone());
    (
        AudioTelemetry {
            shared: shared.clone(),
            params,
            history: history_tx,
            scope: scope_tx,
            delay: Vec::new(),
            delay_pos: 0,
            frame: FrameAccumulator::default(),
            trigger: ScopeTrigger::default(),
            was_open: false,
            true_peak: 0.0,
            clamps: 0,
            safety_gr: 0.0,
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

/// Trigger detector, pre-trigger ring and capture state for the scope.
#[derive(Default)]
struct ScopeTrigger {
    /// Peak follower of the input, fast release.
    fast: f32,
    /// Average of the input level, slow.
    slow: f32,
    fast_release: f32,
    slow_coeff: f32,
    /// The previous input sample of each channel was above the ceiling.
    was_over: [bool; 2],
    /// The channel whose crossing started the current over-ceiling capture.
    over_ch: usize,
    /// Samples since the last capture started.
    since: u32,
    min_gap: u32,
    max_gap: u32,
    /// Capture length, samples (also the ring length).
    window: usize,
    /// Samples of the capture before the trigger.
    pre: usize,
    /// The last `window` input and output samples per channel (`[left, right]`); `pos` is
    /// the oldest.
    ring_in: Vec<[f32; 2]>,
    ring_out: Vec<[f32; 2]>,
    pos: usize,
    /// While capturing: samples still to record after the trigger, and whether the
    /// capture was triggered by the ceiling.
    capture: Option<(usize, bool)>,
}

impl ScopeTrigger {
    /// Sizes the ring for `sample_rate` (allocates).
    fn prepare(&mut self, sample_rate: f32) {
        self.fast_release = (-1.0 / (0.005 * sample_rate)).exp();
        self.slow_coeff = 1.0 - (-1.0 / (0.15 * sample_rate)).exp();
        self.min_gap = (SCOPE_MIN_GAP * sample_rate) as u32;
        self.max_gap = (SCOPE_MAX_GAP * sample_rate) as u32;
        self.window = ((SCOPE_SECONDS * sample_rate) as usize).clamp(2, SCOPE_CAPACITY);
        self.pre = ((SCOPE_PRE_SECONDS * sample_rate) as usize).min(self.window - 1);
        self.ring_in.clear();
        self.ring_in.resize(self.window, [0.0; 2]);
        self.ring_out.clear();
        self.ring_out.resize(self.window, [0.0; 2]);
        self.reset();
    }

    /// Forgets the signal history and any capture in progress. Real-time safe.
    fn reset(&mut self) {
        self.fast = 0.0;
        self.slow = 0.0;
        self.was_over = [false; 2];
        self.since = 0;
        self.ring_in.fill([0.0; 2]);
        self.ring_out.fill([0.0; 2]);
        self.pos = 0;
        self.capture = None;
    }

    /// Feeds one input sample (`[left, right]`); returns `Some(over_ceiling)` when a capture
    /// should start here. The ceiling crossing is detected per channel, since the clipper
    /// works on each channel; the transient follower uses the larger magnitude. `ceiling` is
    /// linear and always tracked, so switching to the ceiling trigger while the signal is
    /// already over does not count as a crossing; `over_mode` selects the ceiling trigger.
    fn detect(&mut self, input: [f32; 2], ceiling: f32, over_mode: bool) -> Option<bool> {
        let a = input[0].abs().max(input[1].abs());
        self.fast = a.max(self.fast * self.fast_release);
        self.slow += self.slow_coeff * (a - self.slow);
        self.since = self.since.saturating_add(1);
        // The channel that rose over the ceiling at this sample, if any.
        let crossed = {
            let c = ceiling;
            let mut rising = None;
            for (ch, (x, was)) in input.iter().zip(&mut self.was_over).enumerate() {
                let over = x.abs() > c;
                if over && !*was {
                    // Both rising: show the louder one.
                    if rising.is_none_or(|r: usize| x.abs() > input[r].abs()) {
                        rising = Some(ch);
                    }
                }
                *was = over;
            }
            rising
        };
        if self.capture.is_some() || self.since < self.min_gap {
            return None;
        }
        if over_mode {
            crossed.map(|ch| {
                self.over_ch = ch;
                true
            })
        } else {
            let transient = self.fast > 2.0 * self.slow && a > 0.01;
            (transient || self.since >= self.max_gap).then_some(false)
        }
    }

    /// Writes one aligned input / output pair into the ring. Returns `true` when a capture
    /// just finished (copy it out with [`Self::copy_to`]).
    fn record(&mut self, input: [f32; 2], output: [f32; 2], trigger: Option<bool>) -> bool {
        if self.ring_in.is_empty() {
            return false;
        }
        self.ring_in[self.pos] = input;
        self.ring_out[self.pos] = output;
        self.pos = (self.pos + 1) % self.ring_in.len();
        if let Some(over) = trigger {
            self.since = 0;
            self.capture = Some((self.window - self.pre - 1, over));
        }
        match &mut self.capture {
            Some((0, _)) => true,
            Some((left, _)) => {
                *left -= 1;
                false
            }
            None => false,
        }
    }

    /// Copies the finished capture (the whole ring, oldest first) into `snap` and ends the
    /// capture. No allocation.
    /// Shows one channel's input and output, so a peak that only one channel takes over the
    /// ceiling is shown as the clipper sees it: for an over-ceiling capture the channel that
    /// crossed the ceiling at the trigger, otherwise the one whose input went highest.
    fn copy_to(&mut self, snap: &mut ScopeSnapshot, sample_rate: f32) {
        let n = self.ring_in.len();
        let over = self.capture.is_some_and(|(_, over)| over);
        let ch = if over {
            self.over_ch
        } else {
            let peak = |c: usize| self.ring_in.iter().fold(0.0_f32, |m, s| m.max(s[c].abs()));
            usize::from(peak(1) > peak(0))
        };
        let ordered = (self.pos..n).chain(0..self.pos);
        for (k, i) in ordered.enumerate() {
            snap.input[k] = self.ring_in[i][ch];
            snap.output[k] = self.ring_out[i][ch];
        }
        snap.len = n;
        snap.trigger = self.pre;
        snap.over_ceiling = over;
        snap.sample_rate = sample_rate;
        self.capture = None;
    }
}

/// Audio-thread end of the bridge. Owned by the plugin.
pub struct AudioTelemetry {
    shared: Arc<Shared>,
    /// The ceiling for the scope's over-ceiling trigger.
    params: Arc<RkParams>,
    history: rtrb::Producer<HistoryFrame>,
    scope: triple_buffer::Input<ScopeSnapshot>,
    /// Delay line that aligns the pushed input (`[left, right]`) with the output (engine
    /// latency).
    delay: Vec<[f32; 2]>,
    delay_pos: usize,
    frame: FrameAccumulator,
    trigger: ScopeTrigger,
    /// The editor was open during the previous call.
    was_open: bool,
    /// Output true peak since the last reset, linear.
    true_peak: f32,
    /// Safety clamp hits since the last reset.
    clamps: u32,
    /// TP safety gain reduction since the last reset, dB.
    safety_gr: f32,
    capture: LearnCapture,
}

impl AudioTelemetry {
    /// Sizes the buffers for `sample_rate` and the engine latency. Called from `activate`
    /// (may allocate).
    pub fn prepare(&mut self, sample_rate: f32, latency_samples: u32) {
        self.delay.clear();
        self.delay.resize(latency_samples as usize + 1, [0.0; 2]);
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
        self.delay.fill([0.0; 2]);
        self.frame = FrameAccumulator::default();
        self.trigger.reset();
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
        self.safety_gr = 0.0;
        let s = &self.shared;
        s.true_peak.store(NO_VALUE, Ordering::Relaxed);
        s.clamp_count.store(0, Ordering::Relaxed);
        s.safety_gr.store(0.0, Ordering::Relaxed);
        s.integrated.store(NO_VALUE, Ordering::Relaxed);
    }

    /// Feeds the input before Push to Learn's capture (a no-op unless a capture runs).
    /// Real-time safe.
    pub fn capture_input(&mut self, left: &[f32], right: &[f32]) {
        self.capture.process(left, right);
    }

    /// Publishes one engine call of at most [`FRAME_SAMPLES`] samples.
    ///
    /// `pushed_l` / `pushed_r` are the input after Push (before processing; non-finite samples
    /// count as 0), `out_l` / `out_r` the output as heard, `meter` the engine's meter for this call.
    /// Peaks, history and scope show what is heard; loudness and true peak come from `meter`
    /// and measure the processed signal whatever the monitoring route (see the engine docs). With `editor_open == false`
    /// only the atomics are updated.
    pub fn publish(
        &mut self,
        pushed_l: &[f32],
        pushed_r: &[f32],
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
        self.safety_gr = self.safety_gr.max(meter.safety_gr_db);
        s.safety_gr.store(self.safety_gr, Ordering::Relaxed);
        s.safety_now
            .fetch_max(meter.safety_gr_db, Ordering::Relaxed);
        s.match_gain_db
            .store(meter.match_gain_db, Ordering::Relaxed);
        s.comparing.store(meter.comparing, Ordering::Relaxed);
        s.clip_offset_db
            .store(meter.clip_offset_db, Ordering::Relaxed);

        if !editor_open || self.delay.is_empty() {
            self.was_open = false;
            return;
        }
        if !self.was_open {
            // Restart: no capture until the ring holds a window of new audio, so audio from
            // before the editor closed never shows as the part before a trigger.
            self.was_open = true;
            self.trigger.reset();
        }
        let len = pushed_l
            .len()
            .min(pushed_r.len())
            .min(out_l.len())
            .min(out_r.len());
        let over_mode = trigger_mode_from_u8(s.scope_trigger.load(Ordering::Relaxed))
            == ScopeTriggerMode::OverCeiling;
        // The plain value (an atomic read): the ceiling the engine works towards.
        let ceiling = 10f32.powf(self.params.ceiling.value() / 20.0);
        let sample_rate = s.sample_rate.load(Ordering::Relaxed);
        for i in 0..len {
            // Input delayed by the engine latency, so it lines up with the output. `pushed`
            // comes straight from the host: a NaN would stick in the trigger's slow average
            // (and the engine reads non-finite input as 0 too).
            let finite = |x: f32| if x.is_finite() { x } else { 0.0 };
            self.delay[self.delay_pos] = [finite(pushed_l[i]), finite(pushed_r[i])];
            self.delay_pos = (self.delay_pos + 1) % self.delay.len();
            let delayed = self.delay[self.delay_pos];
            let peak = delayed[0].abs().max(delayed[1].abs());

            let trigger = self.trigger.detect(delayed, ceiling, over_mode);
            if self.trigger.record(delayed, [out_l[i], out_r[i]], trigger) {
                let snap = self.scope.input_buffer_mut();
                self.trigger.copy_to(snap, sample_rate);
                snap.delta =
                    self.params.delta.value() && self.params.compare.value() != CompareChoice::Dry;
                snap.ceiling = ceiling;
                self.scope.publish();
            }

            let f = &mut self.frame;
            f.pushed_peak = f.pushed_peak.max(peak);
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
            safety_gr_db: s.safety_gr.load(Ordering::Relaxed),
            safety_now_db: s.safety_now.swap(0.0, Ordering::Relaxed),
            match_gain_db: s.match_gain_db.load(Ordering::Relaxed),
            comparing: s.comparing.load(Ordering::Relaxed),
            clip_offset_db: s.clip_offset_db.load(Ordering::Relaxed),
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

    fn set_scope_trigger(&mut self, mode: ScopeTriggerMode) {
        self.shared
            .scope_trigger
            .store(trigger_mode_to_u8(mode), Ordering::Relaxed);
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
            &silence,
            &meter(0.5, 0.25, 1.0, 2.0),
            false,
        );
        audio.publish(
            &silence,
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
        audio.publish(&input, &input, &input, &input, &m, false);
        let mut count = 0;
        gui.drain_history(&mut |_| count += 1);
        assert_eq!(count, 0);

        // A step from silence is a transient: the scope captures 20 ms before it and 80 ms
        // after it.
        let silence = [0.0; FRAME_SAMPLES];
        for _ in 0..40 {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        assert!(gui.new_scope().is_none());
        for _ in 0..14 {
            audio.publish(&input, &input, &input, &input, &m, true);
        }
        assert!(
            gui.new_scope().is_none(),
            "80 ms after the trigger not recorded yet"
        );
        audio.publish(&input, &input, &input, &input, &m, true);
        let mut frames = Vec::new();
        gui.drain_history(&mut |f| frames.push(f));
        assert_eq!(frames.len(), 55);
        assert_eq!(frames[0].samples, FRAME_SAMPLES as u32);
        assert!((frames[54].pushed_peak_db - lin_to_db(0.5)).abs() < 1e-4);
        let scope = gui.new_scope().expect("scope captured");
        assert_eq!(scope.len, 4800);
        assert_eq!(scope.trigger, 960);
        assert_eq!(scope.sample_rate, 48000.0);
        assert!(!scope.over_ceiling);
        assert_eq!(scope.input()[959], 0.0);
        assert_eq!(scope.input()[960], 0.5);
        assert_eq!(scope.output()[4799], 0.5);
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
        audio.publish(&bad, &bad, &silence, &silence, &m, true);
        for _ in 0..40 {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        assert!(gui.new_scope().is_none());
        for _ in 0..15 {
            audio.publish(&input, &input, &input, &input, &m, true);
        }
        let scope = gui.new_scope().expect("transient still triggers");
        assert_eq!(scope.input()[scope.trigger], 0.5);
        assert!(scope.input().iter().all(|v| v.is_finite()));
    }

    /// OVER CEILING: captures start where the input after Push crosses the ceiling, never
    /// free-running (#12).
    #[test]
    fn scope_triggers_when_the_channels_take_turns_over() {
        // 100 Hz sine / cosine at 1.6 × the ceiling: the larger of the two never drops below
        // the ceiling, but each channel crosses it on its own every half period.
        let params = Arc::new(RkParams::default());
        let ceiling = 10f32.powf(params.ceiling.value() / 20.0);
        let (mut audio, mut gui) = channel(params);
        audio.prepare(48000.0, 32);
        gui.set_scope_trigger(ScopeTriggerMode::OverCeiling);
        let m = meter(0.5, 0.5, 0.0, 0.0);
        let w = std::f32::consts::TAU * 100.0 / 48000.0;
        let mut t = 0usize;
        let mut captured = None;
        for _ in 0..(2 * 48000 / FRAME_SAMPLES) {
            let l: Vec<f32> = (t..t + FRAME_SAMPLES)
                .map(|i| 1.6 * ceiling * (w * i as f32).sin())
                .collect();
            let r: Vec<f32> = (t..t + FRAME_SAMPLES)
                .map(|i| 1.6 * ceiling * (w * i as f32).cos())
                .collect();
            t += FRAME_SAMPLES;
            audio.publish(&l, &r, &l, &r, &m, true);
            if let Some(scope) = gui.new_scope() {
                captured = Some((scope.over_ceiling, scope.input()[scope.trigger]));
                break;
            }
        }
        let (over, at_trigger) = captured.expect("per-channel crossings must capture");
        assert!(over);
        assert!(at_trigger.abs() > ceiling);
    }

    #[test]
    fn switching_to_the_ceiling_trigger_while_over_is_not_a_crossing() {
        let params = Arc::new(RkParams::default());
        let ceiling = 10f32.powf(params.ceiling.value() / 20.0);
        let (mut audio, mut gui) = channel(params);
        audio.prepare(48000.0, 32);
        let m = meter(0.5, 0.5, 0.0, 0.0);
        // A steady level over the ceiling in transient mode (free-running captures).
        let over = [1.5 * ceiling; FRAME_SAMPLES];
        for _ in 0..(2 * 48000 / FRAME_SAMPLES) {
            audio.publish(&over, &over, &over, &over, &m, true);
        }
        while gui.new_scope().is_some() {}
        gui.set_scope_trigger(ScopeTriggerMode::OverCeiling);
        for _ in 0..(48000 / FRAME_SAMPLES) {
            audio.publish(&over, &over, &over, &over, &m, true);
        }
        assert!(gui.new_scope().is_none(), "no rising edge, no capture");
    }

    #[test]
    fn scope_triggers_on_a_one_sided_over() {
        // A hard-panned over must trigger even though the mono sum stays below the ceiling,
        // and the snapshot must show the channel that went over.
        let params = Arc::new(RkParams::default());
        let ceiling = 10f32.powf(params.ceiling.value() / 20.0);
        let (mut audio, mut gui) = channel(params);
        audio.prepare(48000.0, 32);
        gui.set_scope_trigger(ScopeTriggerMode::OverCeiling);
        let m = meter(0.5, 0.5, 0.0, 0.0);
        let silence = [0.0; FRAME_SAMPLES];
        let mut left = [0.0; FRAME_SAMPLES];
        let mut right = [0.0; FRAME_SAMPLES];
        left[100] = 1.5 * ceiling;
        right[100] = 0.1 * ceiling;
        assert!(0.5 * (left[100] + right[100]) < ceiling);
        // Past the minimum gap since the last capture.
        for _ in 0..(48000 / FRAME_SAMPLES) {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        audio.publish(&left, &right, &left, &right, &m, true);
        // A bigger peak on the other channel later in the window must not hide the trigger.
        let mut later = [0.0; FRAME_SAMPLES];
        later[0] = 2.0 * ceiling;
        audio.publish(&silence, &silence, &silence, &silence, &m, true);
        audio.publish(&silence, &later, &silence, &later, &m, true);
        for _ in 0..20 {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        let scope = gui.new_scope().expect("one-sided over must capture");
        assert!(scope.over_ceiling);
        assert!((scope.input()[scope.trigger] - 1.5 * ceiling).abs() < 1e-6);
    }

    #[test]
    fn scope_triggers_on_the_ceiling() {
        let params = Arc::new(RkParams::default());
        let ceiling = 10f32.powf(params.ceiling.value() / 20.0);
        let (mut audio, mut gui) = channel(params);
        audio.prepare(48000.0, 32);
        gui.set_scope_trigger(ScopeTriggerMode::OverCeiling);
        let m = meter(0.5, 0.5, 0.0, 0.0);
        // Loud transients below the ceiling: no capture, even after the free-run time.
        let mut below = [0.0; FRAME_SAMPLES];
        below[0] = 0.95 * ceiling;
        for _ in 0..(2 * 48000 / FRAME_SAMPLES) {
            audio.publish(&below, &below, &below, &below, &m, true);
        }
        assert!(gui.new_scope().is_none());

        // A ramp through the ceiling: the trigger is the first sample above it.
        let ramp: Vec<f32> = (0..FRAME_SAMPLES)
            .map(|i| -(i as f32 / 100.0)) // negative polarity counts too
            .collect();
        audio.publish(&ramp, &ramp, &ramp, &ramp, &m, true);
        let silence = [0.0; FRAME_SAMPLES];
        for _ in 0..20 {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        let scope = gui.new_scope().expect("over-ceiling capture");
        assert!(scope.over_ceiling);
        assert_eq!(scope.trigger, 960);
        assert!(scope.input()[scope.trigger].abs() > ceiling);
        assert!(scope.input()[scope.trigger - 1].abs() <= ceiling);
        // The output is aligned with the delayed input (here the "output" is the raw ramp,
        // 32 samples earlier).
        assert!(scope.output()[scope.trigger - 32].abs() > ceiling);

        // Back to the transient trigger: captures are not flagged.
        gui.set_scope_trigger(ScopeTriggerMode::Transient);
        for _ in 0..(2 * 48000 / FRAME_SAMPLES) {
            audio.publish(&below, &below, &below, &below, &m, true);
        }
        let scope = gui.new_scope().expect("transient capture");
        assert!(!scope.over_ceiling);
    }

    /// After reopening the editor, no capture starts before the ring holds a full window of
    /// new audio, so audio from before the editor closed never shows as the pre-trigger part.
    #[test]
    fn reopening_the_editor_restarts_the_scope() {
        let (mut audio, mut gui) = channel(Arc::new(RkParams::default()));
        audio.prepare(48000.0, 0);
        gui.set_scope_trigger(ScopeTriggerMode::OverCeiling);
        let m = meter(0.5, 0.5, 0.0, 0.0);
        let loud = [0.7; FRAME_SAMPLES];
        let silence = [0.0; FRAME_SAMPLES];
        let mut step = silence;
        step[0] = 1.5;
        for _ in 0..30 {
            audio.publish(&loud, &loud, &loud, &loud, &m, true);
        }
        audio.publish(&silence, &silence, &silence, &silence, &m, false);
        // Reopened: a peak right away is ignored.
        audio.publish(&step, &step, &step, &step, &m, true);
        for _ in 0..20 {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        assert!(gui.new_scope().is_none());
        // Later peaks capture, with only new audio before the trigger.
        audio.publish(&step, &step, &step, &step, &m, true);
        for _ in 0..20 {
            audio.publish(&silence, &silence, &silence, &silence, &m, true);
        }
        let scope = gui.new_scope().expect("capture");
        assert!(scope.input()[..scope.trigger].iter().all(|&v| v == 0.0));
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
        m.safety_gr_db = 0.5;
        let x = [0.0; 4];
        audio.publish(&x, &x, &x, &x, &m, false);
        m.out_true_peak = [0.1, 0.1];
        m.safety_gr_db = 0.1;
        audio.publish(&x, &x, &x, &x, &m, false);
        let r = gui.read_meters();
        assert!(
            (r.true_peak_db - lin_to_db(0.5)).abs() < 1e-4,
            "max is held"
        );
        assert_eq!(r.integrated_lufs, -9.0);
        assert_eq!(r.clamp_count, 4);
        assert_eq!(r.safety_gr_db, 0.5, "max since reset");
        assert_eq!(r.safety_now_db, 0.5, "max since the last read");
        assert_eq!(gui.read_meters().safety_now_db, 0.0, "cleared by the read");
        audio.reset_meters();
        let r = gui.read_meters();
        assert!(r.true_peak_db.is_nan());
        assert_eq!(r.clamp_count, 0);
        assert_eq!(r.safety_gr_db, 0.0);
    }
}
