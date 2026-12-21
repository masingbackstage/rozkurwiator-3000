//! Host parameters and persisted editor state.
//!
//! Parameter IDs are stable forever: renaming one breaks every saved project and automation
//! lane. Add new parameters with new IDs; never reuse or change existing ones.
//!
//! Ranges, defaults and units follow `design/ui-mockup.html`.

use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

use nice_plug::prelude::*;
use rozkurwiator_dsp::{DitherMode, EngineParams, Oversampling};
use serde::{Deserialize, Serialize};

use crate::format::{s2v, v2s};

/// Default target loudness for the meters and Learn, LUFS.
pub const DEFAULT_TARGET_LUFS: f32 = -4.0;

/// Oversampling choice shown to the user. Relative to 48 kHz, see
/// [`Oversampling::effective_factor`].
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum OversamplingChoice {
    /// 1x
    #[id = "1x"]
    #[name = "1x"]
    X1,
    /// 2x
    #[id = "2x"]
    #[name = "2x"]
    X2,
    /// 4x
    #[id = "4x"]
    #[name = "4x"]
    X4,
    /// 8x
    #[id = "8x"]
    #[name = "8x"]
    X8,
}

impl From<OversamplingChoice> for Oversampling {
    fn from(value: OversamplingChoice) -> Self {
        match value {
            OversamplingChoice::X1 => Oversampling::X1,
            OversamplingChoice::X2 => Oversampling::X2,
            OversamplingChoice::X4 => Oversampling::X4,
            OversamplingChoice::X8 => Oversampling::X8,
        }
    }
}

/// Dither choice shown to the user.
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum DitherChoice {
    /// No dither.
    #[id = "off"]
    #[name = "Off"]
    Off,
    /// 24-bit TPDF.
    #[id = "24"]
    #[name = "24-bit"]
    Tpdf24,
    /// 16-bit TPDF.
    #[id = "16t"]
    #[name = "16-bit TPDF"]
    Tpdf16,
    /// 16-bit noise-shaped.
    #[id = "16s"]
    #[name = "16-bit shaped"]
    Shaped16,
}

impl From<DitherChoice> for DitherMode {
    fn from(value: DitherChoice) -> Self {
        match value {
            DitherChoice::Off => DitherMode::Off,
            DitherChoice::Tpdf24 => DitherMode::Tpdf24,
            DitherChoice::Tpdf16 => DitherMode::Tpdf16,
            DitherChoice::Shaped16 => DitherMode::Shaped16,
        }
    }
}

/// Which A/B slot is active.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AbSlot {
    /// Slot A.
    #[default]
    A,
    /// Slot B.
    B,
}

/// Parameter values of one A/B slot: parameter ID → normalized value.
pub type ParamSnapshot = BTreeMap<String, f32>;

/// A/B comparison state. Slots are empty until the user switches or copies (M5).
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct AbState {
    /// The slot the live parameters belong to.
    pub active: AbSlot,
    /// Stored snapshot for slot A.
    pub a: Option<ParamSnapshot>,
    /// Stored snapshot for slot B.
    pub b: Option<ParamSnapshot>,
}

/// Editor window size in logical pixels.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditorSize {
    /// Width in logical pixels.
    pub width: u32,
    /// Height in logical pixels.
    pub height: u32,
}

/// All host parameters plus persisted non-parameter state.
///
/// The persisted fields are only touched by the GUI and by state save/load; the audio thread
/// never locks them.
#[derive(Params)]
pub struct RkParams {
    // Main
    /// Input gain into the chain.
    #[id = "push"]
    pub push: FloatParam,
    /// Output ceiling.
    #[id = "ceiling"]
    pub ceiling: FloatParam,
    /// Output trim after the limiter.
    #[id = "out_trim"]
    pub out_trim: FloatParam,

    // Saturation
    /// Saturation on/off.
    #[id = "sat_on"]
    pub sat_on: BoolParam,
    /// Saturation drive.
    #[id = "sat_amt"]
    pub sat_amt: FloatParam,
    /// Saturation tilt.
    #[id = "sat_tilt"]
    pub sat_tilt: FloatParam,
    /// Even/odd balance.
    #[id = "sat_char"]
    pub sat_char: FloatParam,
    /// Saturation mix.
    #[id = "sat_mix"]
    pub sat_mix: FloatParam,
    /// Side drive in M/S mode.
    #[id = "sat_side"]
    pub sat_side: FloatParam,
    /// M/S saturation.
    #[id = "ms"]
    pub ms: BoolParam,

    // Detail clipper
    /// Clipper on/off.
    #[id = "clip_on"]
    pub clip_on: BoolParam,
    /// Clip shape.
    #[id = "clip_shape"]
    pub clip_shape: FloatParam,
    /// Detail preservation.
    #[id = "clip_detail"]
    pub clip_detail: FloatParam,
    /// Clip symmetry.
    #[id = "clip_sym"]
    pub clip_sym: FloatParam,

    // Limiter
    /// Limiter on/off.
    #[id = "lim_on"]
    pub lim_on: BoolParam,
    /// Limiter lookahead.
    #[id = "lim_look"]
    pub lim_look: FloatParam,
    /// Limiter release.
    #[id = "lim_rel"]
    pub lim_rel: FloatParam,
    /// Auto release.
    #[id = "auto_rel"]
    pub auto_rel: BoolParam,
    /// Stereo link.
    #[id = "lim_link"]
    pub lim_link: FloatParam,
    /// True-peak detection.
    #[id = "true_peak"]
    pub true_peak: BoolParam,

    // Global
    /// Oversampling factor. Not automatable.
    #[id = "oversampling"]
    pub oversampling: EnumParam<OversamplingChoice>,
    /// 16x oversampling for offline renders.
    #[id = "offline16"]
    pub offline16: BoolParam,
    /// Output dither.
    #[id = "dither"]
    pub dither: EnumParam<DitherChoice>,
    /// Delta listening.
    #[id = "delta"]
    pub delta: BoolParam,
    /// Loudness-matched bypass.
    #[id = "matched_bypass"]
    pub matched_bypass: BoolParam,
    /// Host bypass.
    #[id = "bypass"]
    pub bypass: BoolParam,

    // Persisted state
    /// Target loudness for the meters and Learn, LUFS.
    #[persist = "target_lufs"]
    pub target_lufs: Arc<AtomicF32>,
    /// A/B slots.
    #[persist = "ab"]
    pub ab: Arc<RwLock<AbState>>,
    /// Editor zoom factor, 1.0 = 100%.
    #[persist = "zoom"]
    pub zoom: Arc<AtomicF32>,
    /// Last editor window size; `None` uses the default size.
    #[persist = "editor_size"]
    pub editor_size: Arc<RwLock<Option<EditorSize>>>,
    /// Name of the last loaded or saved preset.
    #[persist = "last_preset"]
    pub last_preset: Arc<RwLock<String>>,
}

/// Linear float parameter with a unit, mockup-style formatting and lenient parsing.
fn float(
    name: &str,
    default: f32,
    range: FloatRange,
    unit: &'static str,
    decimals: usize,
    signed: bool,
) -> FloatParam {
    FloatParam::new(name, default, range)
        .with_unit(unit)
        .with_value_to_string(v2s(decimals, signed))
        .with_string_to_value(s2v(unit))
}

fn linear(min: f32, max: f32) -> FloatRange {
    FloatRange::Linear { min, max }
}

/// Release range, 10–500 ms, skewed so the geometric midpoint (~71 ms) sits at the centre of
/// the knob. This approximates the mockup's logarithmic mapping.
fn release_range() -> FloatRange {
    let (min, max) = (10.0_f32, 500.0_f32);
    let geometric_mid = (min * max).sqrt();
    let factor = 0.5_f32.ln() / ((geometric_mid - min) / (max - min)).ln();
    FloatRange::Skewed { min, max, factor }
}

impl Default for RkParams {
    fn default() -> Self {
        const DB: &str = " dB";
        const PCT: &str = "%";
        const MS: &str = " ms";
        Self {
            push: float("Push", 14.0, linear(0.0, 24.0), DB, 1, true),
            ceiling: float("Ceiling", -0.1, linear(-3.0, 0.0), DB, 1, false),
            out_trim: float("Out Trim", 0.0, linear(-12.0, 0.0), DB, 1, false),

            sat_on: BoolParam::new("Saturation", true),
            sat_amt: float("Sat Drive", 30.0, linear(0.0, 100.0), PCT, 0, false),
            sat_tilt: float("Sat Tilt", 2.0, linear(0.0, 6.0), DB, 1, false),
            sat_char: float("Sat Even/Odd", 20.0, linear(0.0, 100.0), PCT, 0, false),
            sat_mix: float("Sat Mix", 100.0, linear(0.0, 100.0), PCT, 0, false),
            sat_side: float("Sat Side Drive", 0.0, linear(-12.0, 12.0), DB, 1, true),
            ms: BoolParam::new("Sat M/S", false),

            clip_on: BoolParam::new("Clipper", true),
            clip_shape: float("Clip Shape", 75.0, linear(0.0, 100.0), PCT, 0, false),
            clip_detail: float("Clip Detail", 100.0, linear(0.0, 100.0), PCT, 0, false),
            clip_sym: float("Clip Symmetry", 0.0, linear(-100.0, 100.0), PCT, 0, true),

            lim_on: BoolParam::new("Limiter", true),
            lim_look: float("Lim Lookahead", 1.5, linear(0.5, 5.0), MS, 1, false),
            lim_rel: float("Lim Release", 80.0, release_range(), MS, 0, false),
            auto_rel: BoolParam::new("Lim Auto Release", true),
            lim_link: float("Lim Link", 100.0, linear(0.0, 100.0), PCT, 0, false),
            true_peak: BoolParam::new("True Peak", true),

            oversampling: EnumParam::new("Oversampling", OversamplingChoice::X8).non_automatable(),
            offline16: BoolParam::new("16x Render", true),
            dither: EnumParam::new("Dither", DitherChoice::Off),
            delta: BoolParam::new("Delta", false),
            matched_bypass: BoolParam::new("Matched Bypass", false),
            bypass: BoolParam::new("Bypass", false).make_bypass(),

            target_lufs: Arc::new(AtomicF32::new(DEFAULT_TARGET_LUFS)),
            ab: Arc::new(RwLock::new(AbState::default())),
            zoom: Arc::new(AtomicF32::new(1.0)),
            editor_size: Arc::new(RwLock::new(None)),
            last_preset: Arc::new(RwLock::new(String::new())),
        }
    }
}

impl RkParams {
    /// Current parameter values in the engine's plain units. Called once per block on the
    /// audio thread; reads atomics only.
    pub fn engine_params(&self) -> EngineParams {
        EngineParams {
            push_db: self.push.value(),
            ceiling_db: self.ceiling.value(),
            out_trim_db: self.out_trim.value(),
            sat_on: self.sat_on.value(),
            sat_amount: self.sat_amt.value(),
            sat_tilt_db: self.sat_tilt.value(),
            sat_character: self.sat_char.value(),
            sat_mix: self.sat_mix.value(),
            sat_side_db: self.sat_side.value(),
            mid_side: self.ms.value(),
            clip_on: self.clip_on.value(),
            clip_shape: self.clip_shape.value(),
            clip_detail: self.clip_detail.value(),
            clip_symmetry: self.clip_sym.value(),
            lim_on: self.lim_on.value(),
            lim_lookahead_ms: self.lim_look.value(),
            lim_release_ms: self.lim_rel.value(),
            auto_release: self.auto_rel.value(),
            lim_link: self.lim_link.value(),
            true_peak: self.true_peak.value(),
            oversampling: self.oversampling.value().into(),
            offline16: self.offline16.value(),
            dither: self.dither.value().into(),
            delta: self.delta.value(),
            matched_bypass: self.matched_bypass.value(),
            bypass: self.bypass.value(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every parameter ID. Changing this list is a breaking change for saved projects.
    const IDS: &[&str] = &[
        "push",
        "ceiling",
        "out_trim",
        "sat_on",
        "sat_amt",
        "sat_tilt",
        "sat_char",
        "sat_mix",
        "sat_side",
        "ms",
        "clip_on",
        "clip_shape",
        "clip_detail",
        "clip_sym",
        "lim_on",
        "lim_look",
        "lim_rel",
        "auto_rel",
        "lim_link",
        "true_peak",
        "oversampling",
        "offline16",
        "dither",
        "delta",
        "matched_bypass",
        "bypass",
    ];

    #[test]
    fn parameter_ids_are_stable() {
        let params = RkParams::default();
        let ids: Vec<String> = params
            .param_map()
            .into_iter()
            .map(|(id, _, _)| id)
            .collect();
        assert_eq!(ids, IDS);
    }

    #[test]
    fn defaults_match_engine_defaults() {
        assert_eq!(RkParams::default().engine_params(), EngineParams::default());
    }

    #[test]
    fn release_knob_centre_is_geometric_mean() {
        let range = release_range();
        assert!((range.unnormalize(0.5) - (10.0_f32 * 500.0).sqrt()).abs() < 0.01);
        assert_eq!(range.unnormalize(0.0), 10.0);
        assert!((range.unnormalize(1.0) - 500.0).abs() < 1e-3);
    }

    #[test]
    fn display_strings() {
        let p = RkParams::default();
        let s = |param: &FloatParam| {
            param.normalized_value_to_string(param.unmodulated_normalized_value(), true)
        };
        assert_eq!(s(&p.push), "+14.0 dB");
        assert_eq!(s(&p.ceiling), "-0.1 dB");
        assert_eq!(s(&p.lim_rel), "80 ms");
        assert_eq!(s(&p.sat_amt), "30%");
        assert_eq!(p.push.string_to_normalized_value("+12 dB"), Some(0.5));
    }

    #[test]
    fn persisted_state_roundtrips() {
        let p = RkParams::default();
        *p.last_preset.write().unwrap() = "Club smash -3".into();
        p.target_lufs
            .store(-6.0, std::sync::atomic::Ordering::Relaxed);
        p.ab.write().unwrap().b = Some(ParamSnapshot::from([("push".into(), 0.5)]));
        let saved = p.serialize_fields();
        for key in ["target_lufs", "ab", "zoom", "editor_size", "last_preset"] {
            assert!(saved.contains_key(key), "{key} not persisted");
        }

        let q = RkParams::default();
        q.deserialize_fields(&saved);
        assert_eq!(*q.last_preset.read().unwrap(), "Club smash -3");
        assert_eq!(
            q.target_lufs.load(std::sync::atomic::Ordering::Relaxed),
            -6.0
        );
        assert_eq!(*q.ab.read().unwrap(), *p.ab.read().unwrap());
    }
}
