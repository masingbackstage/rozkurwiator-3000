//! What the editor needs from the plugin: parameter access and meter data.
//!
//! The plugin crate implements both traits on top of nice-plug (`ParamSetter` gestures,
//! persisted fields, and the telemetry bridge). The snapshot example implements them with plain
//! structs, so the editor can be rendered without a host.

use crate::spec::ParamId;
use crate::state::AbState;

/// Parameter and persisted-state access from the GUI thread.
///
/// Values are normalized (0..1). Every change made through [`ParamHost::set_normalized`] is
/// wrapped in [`ParamHost::begin_edit`] / [`ParamHost::end_edit`] so hosts record automation.
pub trait ParamHost {
    /// Current (unmodulated) normalized value.
    fn normalized(&self, id: ParamId) -> f32;
    /// Starts a gesture.
    fn begin_edit(&mut self, id: ParamId);
    /// Sets a value inside a gesture.
    fn set_normalized(&mut self, id: ParamId, normalized: f32);
    /// Ends a gesture.
    fn end_edit(&mut self, id: ParamId);

    /// Target loudness, LUFS (persisted, not a host parameter).
    fn target_lufs(&self) -> f32;
    /// Sets the target loudness.
    fn set_target_lufs(&mut self, lufs: f32);
    /// A/B slots (persisted).
    fn ab_state(&self) -> AbState;
    /// Stores the A/B slots.
    fn set_ab_state(&mut self, state: AbState);
    /// Name of the last loaded or saved preset (persisted).
    fn last_preset(&self) -> String;
    /// Stores the last preset name.
    fn set_last_preset(&mut self, name: &str);
    /// Editor zoom factor (persisted).
    fn zoom(&self) -> f32;
    /// Stores the zoom factor and the resulting window size in logical pixels.
    fn set_zoom(&mut self, zoom: f32, width: u32, height: u32);

    /// Sets one parameter as a complete gesture.
    fn set_with_gesture(&mut self, id: ParamId, normalized: f32) {
        self.begin_edit(id);
        self.set_normalized(id, normalized);
        self.end_edit(id);
    }
}

/// Sentinel for "no value yet" in meter readouts. Shown as `-`.
pub const NO_VALUE: f32 = f32::NAN;

/// Meter values read once per GUI frame.
///
/// Peaks and gain reduction are the maximum since the previous read. Loudness values are the
/// latest value. Anything not available is [`NO_VALUE`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeterReadout {
    /// Input sample peak before Push, dBFS.
    pub in_peak_db: f32,
    /// Output sample peak, dBFS.
    pub out_peak_db: f32,
    /// Clipper gain reduction, dB, positive.
    pub clip_gr_db: f32,
    /// Limiter gain reduction, dB, positive.
    pub lim_gr_db: f32,
    /// Momentary loudness (400 ms), LUFS.
    pub momentary_lufs: f32,
    /// Short-term loudness (3 s), LUFS.
    pub short_term_lufs: f32,
    /// Integrated loudness since the last reset, LUFS.
    pub integrated_lufs: f32,
    /// Maximum output true peak since the last reset, dBTP.
    pub true_peak_db: f32,
    /// Samples the safety clamp changed since the last reset (should stay 0).
    pub clamp_count: u32,
    /// Attenuation of the wet signal for the matched bypass, dB (`≤ 0`).
    pub match_gain_db: f32,
    /// A matched-bypass comparison is running: the wet signal is heard at the dry loudness.
    pub comparing: bool,
}

impl Default for MeterReadout {
    fn default() -> Self {
        Self {
            in_peak_db: NO_VALUE,
            out_peak_db: NO_VALUE,
            clip_gr_db: 0.0,
            lim_gr_db: 0.0,
            momentary_lufs: NO_VALUE,
            short_term_lufs: NO_VALUE,
            integrated_lufs: NO_VALUE,
            true_peak_db: NO_VALUE,
            clamp_count: 0,
            match_gain_db: 0.0,
            comparing: false,
        }
    }
}

/// Where Learn is, polled once per GUI frame with [`TelemetrySource::learn_status`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LearnStatus {
    /// Not running.
    Idle,
    /// Capturing input; the fraction of the capture window filled so far.
    Listening(f32),
    /// Searching for Push; the number of chain evaluations so far.
    Searching(u32),
    /// Done: the editor sets Push to `push_db` (as an undoable edit). Reported once.
    Finished {
        /// Push that reaches the target, dB.
        push_db: f32,
        /// Integrated loudness of the captured passage at that Push, LUFS.
        output_lufs: f32,
        /// Whether the target was reached within 0.1 LU (else Push is at the end of its range).
        reached: bool,
    },
    /// Learn could not run. Reported once.
    Failed(&'static str),
}

/// One column of the HISTORY display, produced by the audio thread about every 256 samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistoryFrame {
    /// Number of samples this frame covers.
    pub samples: u32,
    /// Peak of the input after Push, dBFS.
    pub pushed_peak_db: f32,
    /// Output peak, dBFS.
    pub out_peak_db: f32,
    /// Maximum clipper gain reduction, dB.
    pub clip_gr_db: f32,
    /// Maximum limiter gain reduction, dB.
    pub lim_gr_db: f32,
    /// Short-term loudness at the end of the frame, LUFS, or [`NO_VALUE`].
    pub short_term_lufs: f32,
}

impl Default for HistoryFrame {
    fn default() -> Self {
        Self {
            samples: 0,
            pushed_peak_db: -120.0,
            out_peak_db: -120.0,
            clip_gr_db: 0.0,
            lim_gr_db: 0.0,
            short_term_lufs: NO_VALUE,
        }
    }
}

/// Largest scope window in samples: 25 ms at 192 kHz.
pub const SCOPE_CAPACITY: usize = 4800;

/// A waveform snapshot for the SCOPE display: 25 ms around a transient, mono.
#[derive(Debug, Clone, PartialEq)]
pub struct ScopeSnapshot {
    /// Number of valid samples in `input` and `output`.
    pub len: usize,
    /// Input after Push, aligned with the output (latency removed).
    pub input: Box<[f32; SCOPE_CAPACITY]>,
    /// Output.
    pub output: Box<[f32; SCOPE_CAPACITY]>,
}

impl Default for ScopeSnapshot {
    fn default() -> Self {
        Self {
            len: 0,
            input: Box::new([0.0; SCOPE_CAPACITY]),
            output: Box::new([0.0; SCOPE_CAPACITY]),
        }
    }
}

impl ScopeSnapshot {
    /// Valid input samples.
    pub fn input(&self) -> &[f32] {
        &self.input[..self.len.min(SCOPE_CAPACITY)]
    }

    /// Valid output samples.
    pub fn output(&self) -> &[f32] {
        &self.output[..self.len.min(SCOPE_CAPACITY)]
    }
}

/// Meter data from the audio thread. All methods are called on the GUI thread and must not
/// block the audio thread.
pub trait TelemetrySource {
    /// Reads the meters, resetting the max-since-last-read values.
    fn read_meters(&mut self) -> MeterReadout;
    /// Passes every history frame produced since the last call to `sink`, oldest first.
    fn drain_history(&mut self, sink: &mut dyn FnMut(HistoryFrame));
    /// Returns the newest scope snapshot if one arrived since the last call.
    fn new_scope(&mut self) -> Option<&ScopeSnapshot>;
    /// Sample rate of the audio thread, Hz. `None` before the plugin is activated.
    fn sample_rate(&self) -> Option<f32>;
    /// Latency reported to the host, samples. `None` before the plugin is activated.
    fn latency_samples(&self) -> Option<u32>;
    /// Asks the audio thread to reset integrated loudness and true peak.
    fn request_reset_integrated(&mut self);
    /// Whether Learn is available. The button is disabled while this is `false`.
    fn learn_available(&self) -> bool;
    /// Starts Learn towards `target_lufs`: capture a few seconds of input, then search for
    /// Push in the background. A second call while it runs cancels it.
    fn request_learn(&mut self, target_lufs: f32);
    /// Progress of Learn. `Finished` and `Failed` are reported once, then `Idle`.
    fn learn_status(&mut self) -> LearnStatus;
}
