//! Host parameters and persisted editor state.
//!
//! Parameter IDs are stable forever: renaming one breaks every saved project and automation
//! lane. Add new parameters with new IDs; never reuse or change existing ones. Retired IDs are
//! listed in [`RETIRED_IDS`] and dropped from saved state before it loads.
//!
//! Ranges, defaults and units follow `design/ui-mockup.html`.

use std::sync::{Arc, RwLock};

use nice_plug::prelude::*;
use std::collections::BTreeMap;

use nice_plug::plugin::ParamValue;
use rozkurwiator_dsp::params::{
    DEFAULT_CLIP_SPEED, DEFAULT_DETAIL, DEFAULT_EVEN_ODD, DEFAULT_PUSH_DB, LEGACY_DEFAULT_DETAIL,
    SAT_FREQ_OCTAVES, format_sat_freq, legacy_balance, legacy_drive, legacy_even_odd,
    parse_sat_freq, sat_freq_from_octaves, sat_freq_to_octaves,
};
use rozkurwiator_dsp::{
    ClipMode, Compare, DEFAULT_BALANCE, DeltaSolo, DitherMode, EngineParams, LEGACY_BALANCE,
    Oversampling,
};
use serde::{Deserialize, Serialize};

use crate::format::{s2v, s2v_or_off, v2s, v2s_or_off};

/// Default target loudness for the meters and Learn, LUFS.
pub use rozkurwiator_ui::state::DEFAULT_TARGET_LUFS;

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

/// COMPARE choice shown to the user (#11).
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompareChoice {
    /// Full wet signal.
    #[id = "off"]
    #[name = "Off"]
    Off,
    /// Wet signal at the dry loudness.
    #[id = "wet"]
    #[name = "Wet"]
    Wet,
    /// Dry input at unity.
    #[id = "dry"]
    #[name = "Dry"]
    Dry,
}

impl From<CompareChoice> for Compare {
    fn from(value: CompareChoice) -> Self {
        match value {
            CompareChoice::Off => Compare::Off,
            CompareChoice::Wet => Compare::Wet,
            CompareChoice::Dry => Compare::Dry,
        }
    }
}

/// Clipper mode shown to the user (#27).
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClipModeChoice {
    /// The detail clipper.
    #[id = "clip"]
    #[name = "Clip"]
    Clip,
    /// The transparent clip (experimental).
    #[id = "transparent"]
    #[name = "Transparent Clip"]
    Transparent,
}

impl From<ClipModeChoice> for ClipMode {
    fn from(value: ClipModeChoice) -> Self {
        match value {
            ClipModeChoice::Clip => ClipMode::Clip,
            ClipModeChoice::Transparent => ClipMode::Transparent,
        }
    }
}

/// DELTA SOLO choice shown to the user (#13).
#[derive(Enum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum DeltaSoloChoice {
    /// Everything the modules do.
    #[id = "all"]
    #[name = "All"]
    All,
    /// Saturation only.
    #[id = "sat"]
    #[name = "Sat"]
    Sat,
    /// Clipper only.
    #[id = "clip"]
    #[name = "Clip"]
    Clip,
    /// Limiter only.
    #[id = "lim"]
    #[name = "Lim"]
    Lim,
}

impl From<DeltaSoloChoice> for DeltaSolo {
    fn from(value: DeltaSoloChoice) -> Self {
        match value {
            DeltaSoloChoice::All => DeltaSolo::All,
            DeltaSoloChoice::Sat => DeltaSolo::Sat,
            DeltaSoloChoice::Clip => DeltaSolo::Clip,
            DeltaSoloChoice::Lim => DeltaSolo::Lim,
        }
    }
}

// A/B slots are edited by the editor, so their types live in the ui crate.
pub use rozkurwiator_ui::{AbSlot, AbState, ParamSnapshot};

/// Editor window size in logical pixels.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
pub struct EditorSize {
    /// Width in logical pixels.
    pub width: u32,
    /// Height in logical pixels.
    pub height: u32,
}

/// Parameter IDs of earlier versions that no longer exist. Never reuse them.
///
/// - `sat_on`, `clip_on`, `lim_on`: module switches, removed in #9. The module bypasses of #61
///   have new IDs (`sat_bypass`, `clip_bypass`, `lim_bypass`): an alpha state's `sat_on` =
///   false keeps meaning drive 0, as it has since #9.
/// - `matched_bypass`: replaced by the three-way `compare` in #11.
/// - `sat_tilt`, `sat_side`, `ms`: TILT, SIDE DRIVE and M/S, removed in #33.
///
/// nice-plug skips unknown IDs in saved state anyway (with a warning in debug builds);
/// `Plugin::filter_state` removes these first so old alpha projects load silently.
pub const RETIRED_IDS: &[&str] = &[
    "sat_on",
    "clip_on",
    "lim_on",
    "matched_bypass",
    "sat_tilt",
    "sat_side",
    "ms",
];

/// The module bypasses (#61), in chain order.
pub const BYPASS_IDS: [&str; 3] = ["sat_bypass", "clip_bypass", "lim_bypass"];

/// Brings saved parameter values from earlier versions up to date, before nice-plug loads
/// them.
///
/// nice-plug saves every parameter and, on load, sets only the ones present: a missing one
/// keeps whatever value the instance had. So a missing ID means the state predates it, and it
/// gets the value that reproduces the old behaviour, not the current value:
///
/// - `balance` (#15): [`LEGACY_BALANCE`] (the clipper sat at the ceiling).
/// - `compare` (#11) and `delta_solo` (#13): OFF and ALL.
/// - `sat_on = false` (#9): `sat_amt = 0`, which makes saturation exactly transparent.
///   `clip_on` and `lim_on` are dropped: the clipper and limiter always run now.
///
/// - `clip_mode` (#27): the detail clipper. States without it also predate the larger DRIVE
///   range (#30), so `sat_amt` is rescaled ([`legacy_drive`]) to sound as it did.
///
/// - `sat_freq` (#34): OFF, the whole band is saturated. States without it also predate the
///   BALANCE scale of #29, so `balance` is converted to the same clipper offset at the saved
///   `push` ([`legacy_balance`]), and the EVEN/ODD scale of #32, so `sat_char` is converted to
///   the same curve at the saved drive ([`legacy_even_odd`]).
///
/// - `clip_detail`: every version saved it, so a new default (#28) changes no saved project. A
///   damaged state without it gets [`LEGACY_DEFAULT_DETAIL`].
///
/// - `attack` (#45): OFF, there was no gain ride in front of the clipper.
///
/// - `sat_bypass`, `clip_bypass`, `lim_bypass` (#61): off, every module ran.
///
/// Every rule adds the ID it looks for, so migrating twice changes nothing.
///
/// Retired IDs ([`RETIRED_IDS`]) are removed. The missing-ID rule applies only to a state
/// that holds parameters at all (`push` exists in every version).
pub fn migrate_state(params: &mut BTreeMap<String, ParamValue>) {
    if params.contains_key("push") {
        params
            .entry("balance".to_owned())
            .or_insert(ParamValue::F32(LEGACY_BALANCE));
        params
            .entry("clip_detail".to_owned())
            .or_insert(ParamValue::F32(LEGACY_DEFAULT_DETAIL));
        params
            .entry("compare".to_owned())
            .or_insert(ParamValue::String("off".to_owned()));
        params
            .entry("delta_solo".to_owned())
            .or_insert(ParamValue::String("all".to_owned()));
        params
            .entry("attack".to_owned())
            .or_insert(ParamValue::F32(0.0));
        for id in BYPASS_IDS {
            params
                .entry(id.to_owned())
                .or_insert(ParamValue::Bool(false));
        }
        if !params.contains_key("clip_mode") {
            params.insert(
                "clip_mode".to_owned(),
                ParamValue::String("clip".to_owned()),
            );
            params.insert("clip_speed".to_owned(), ParamValue::F32(DEFAULT_CLIP_SPEED));
            if let Some(ParamValue::F32(drive)) = params.get_mut("sat_amt") {
                *drive = legacy_drive(*drive);
            }
        }
        if !params.contains_key("sat_freq") {
            // After the DRIVE conversion above, which it builds on, and before `sat_on` below.
            if let Some(&ParamValue::F32(drive)) = params.get("sat_amt")
                && let Some(ParamValue::F32(even_odd)) = params.get_mut("sat_char")
            {
                *even_odd = legacy_even_odd(drive, *even_odd);
            }
            params.insert("sat_freq".to_owned(), ParamValue::F32(0.0));
            if let Some(&ParamValue::F32(push)) = params.get("push")
                && let Some(ParamValue::F32(balance)) = params.get_mut("balance")
            {
                *balance = legacy_balance(push, *balance);
            }
        }
    }
    if matches!(params.get("sat_on"), Some(ParamValue::Bool(false))) {
        params.insert("sat_amt".to_owned(), ParamValue::F32(0.0));
    }
    params.retain(|id, _| !RETIRED_IDS.contains(&id.as_str()));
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
    /// BALANCE: how gain reduction is shared between the limiter (0%) and the clipper (100%).
    #[id = "balance"]
    pub balance: FloatParam,

    // Saturation
    /// Saturation drive.
    #[id = "sat_amt"]
    pub sat_amt: FloatParam,
    /// ODD/EVEN (ID `sat_char`, titled EVEN/ODD before #59): odd harmonics only at 0%, even
    /// only at 100%; at 50% the 2nd and 3rd are equal on peaks 12 dB over the ceiling.
    #[id = "sat_char"]
    pub sat_char: FloatParam,
    /// Saturation mix.
    #[id = "sat_mix"]
    pub sat_mix: FloatParam,
    /// FREQ (#34): the saturation works only above it. The host value is in octaves above
    /// 20 Hz, so that every generic host control is logarithmic too; 0 is OFF. Shown and
    /// typed in Hz.
    #[id = "sat_freq"]
    pub sat_freq: FloatParam,

    // Clipper
    /// Detail clipper or transparent clip.
    #[id = "clip_mode"]
    pub clip_mode: EnumParam<ClipModeChoice>,
    /// Clip shape.
    #[id = "clip_shape"]
    pub clip_shape: FloatParam,
    /// Detail preservation.
    #[id = "clip_detail"]
    pub clip_detail: FloatParam,
    /// Clip symmetry.
    #[id = "clip_sym"]
    pub clip_sym: FloatParam,
    /// Speed of the transparent clip.
    #[id = "clip_speed"]
    pub clip_speed: FloatParam,
    /// ATTACK (#45): the gain ride in front of the clipper. 0% is OFF.
    #[id = "attack"]
    pub attack: FloatParam,

    // Limiter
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
    /// Which module delta plays.
    #[id = "delta_solo"]
    pub delta_solo: EnumParam<DeltaSoloChoice>,
    /// COMPARE: off, wet at the dry loudness, or dry.
    #[id = "compare"]
    pub compare: EnumParam<CompareChoice>,
    /// Host bypass.
    #[id = "bypass"]
    pub bypass: BoolParam,

    // Module bypasses (#61). Each fades, keeps the latency, and leaves HARD LIMIT (the TP
    // safety stage) running.
    /// SATURATION bypassed.
    #[id = "sat_bypass"]
    pub sat_bypass: BoolParam,
    /// CLIPPER bypassed (both modes and ATTACK).
    #[id = "clip_bypass"]
    pub clip_bypass: BoolParam,
    /// LIMITER bypassed.
    #[id = "lim_bypass"]
    pub lim_bypass: BoolParam,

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
    /// Display mode last picked in the editor (`Tab::key`: "waveform" or "scope").
    #[persist = "display_mode"]
    pub display_mode: Arc<RwLock<String>>,
    /// What the editor's big loudness readout last showed (`Readout::key`).
    #[persist = "readout_mode"]
    pub readout_mode: Arc<RwLock<String>>,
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
            push: float("Push", DEFAULT_PUSH_DB, linear(0.0, 24.0), DB, 1, true),
            ceiling: float("Ceiling", -0.1, linear(-3.0, 0.0), DB, 1, false),
            out_trim: float("Output Trim", 0.0, linear(-12.0, 0.0), DB, 1, false),
            balance: float(
                "Balance",
                DEFAULT_BALANCE,
                linear(0.0, 100.0),
                PCT,
                0,
                false,
            ),

            sat_amt: float("Sat Drive", 30.0, linear(0.0, 100.0), PCT, 0, false),
            sat_char: float(
                "Sat Odd/Even",
                DEFAULT_EVEN_ODD,
                linear(0.0, 100.0),
                PCT,
                0,
                false,
            ),
            sat_mix: float("Sat Mix", 100.0, linear(0.0, 100.0), PCT, 0, false),
            sat_freq: FloatParam::new("Sat X-Over", 0.0, linear(0.0, SAT_FREQ_OCTAVES))
                .with_value_to_string(Arc::new(|octaves| {
                    format_sat_freq(sat_freq_from_octaves(octaves))
                }))
                .with_string_to_value(Arc::new(|text| {
                    parse_sat_freq(text).map(sat_freq_to_octaves)
                })),

            clip_mode: EnumParam::new("Clip Mode", ClipModeChoice::Clip),
            clip_shape: float("Clip Shape", 75.0, linear(0.0, 100.0), PCT, 0, false),
            clip_detail: float(
                "Clip Detail",
                DEFAULT_DETAIL,
                linear(0.0, 100.0),
                PCT,
                0,
                false,
            ),
            clip_sym: float("Clip Symmetry", 0.0, linear(-100.0, 100.0), PCT, 0, true),
            clip_speed: float(
                "Clip Speed",
                DEFAULT_CLIP_SPEED,
                linear(0.0, 100.0),
                PCT,
                0,
                false,
            ),
            attack: FloatParam::new("Clip Attack", 0.0, linear(0.0, 100.0))
                .with_value_to_string(v2s_or_off("%"))
                .with_string_to_value(s2v_or_off("%")),

            lim_look: float("Lim Lookahead", 1.5, linear(0.5, 5.0), MS, 1, false),
            lim_rel: float("Lim Release", 80.0, release_range(), MS, 0, false),
            auto_rel: BoolParam::new("Lim Auto Release", true),
            lim_link: float("Lim Link", 100.0, linear(0.0, 100.0), PCT, 0, false),
            true_peak: BoolParam::new("True Peak", true),

            oversampling: EnumParam::new("Oversampling", OversamplingChoice::X8).non_automatable(),
            offline16: BoolParam::new("16x Render", true),
            dither: EnumParam::new("Dither", DitherChoice::Off),
            delta: BoolParam::new("Delta", false),
            delta_solo: EnumParam::new("Delta Solo", DeltaSoloChoice::All),
            compare: EnumParam::new("Compare", CompareChoice::Off),
            bypass: BoolParam::new("Bypass", false).make_bypass(),
            sat_bypass: BoolParam::new("Sat Bypass", false),
            clip_bypass: BoolParam::new("Clip Bypass", false),
            lim_bypass: BoolParam::new("Lim Bypass", false),

            target_lufs: Arc::new(AtomicF32::new(DEFAULT_TARGET_LUFS)),
            ab: Arc::new(RwLock::new(AbState::default())),
            zoom: Arc::new(AtomicF32::new(1.0)),
            editor_size: Arc::new(RwLock::new(None)),
            // Empty: the editor's defaults (WAVEFORM, SHORT-TERM); old states load as empty.
            display_mode: Arc::new(RwLock::new(String::new())),
            readout_mode: Arc::new(RwLock::new(String::new())),
            // Stored, so that a session without a name is one from before #55 (it started
            // from what is now "Loud -4 LUFS", `presets::UNNAMED_SESSION`).
            last_preset: Arc::new(RwLock::new(
                rozkurwiator_dsp::presets::FACTORY[0].name.to_owned(),
            )),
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
            balance: self.balance.value(),
            sat_amount: self.sat_amt.value(),
            sat_character: self.sat_char.value(),
            sat_mix: self.sat_mix.value(),
            sat_freq_hz: sat_freq_from_octaves(self.sat_freq.value()),
            sat_on: !self.sat_bypass.value(),
            clip_shape: self.clip_shape.value(),
            clip_detail: self.clip_detail.value(),
            clip_symmetry: self.clip_sym.value(),
            clip_mode: self.clip_mode.value().into(),
            clip_speed: self.clip_speed.value(),
            attack: self.attack.value(),
            clip_on: !self.clip_bypass.value(),
            lim_lookahead_ms: self.lim_look.value(),
            lim_release_ms: self.lim_rel.value(),
            auto_release: self.auto_rel.value(),
            lim_link: self.lim_link.value(),
            true_peak: self.true_peak.value(),
            lim_on: !self.lim_bypass.value(),
            oversampling: self.oversampling.value().into(),
            offline16: self.offline16.value(),
            dither: self.dither.value().into(),
            delta: self.delta.value(),
            delta_solo: self.delta_solo.value().into(),
            compare: self.compare.value().into(),
            bypass: self.bypass.value(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nice_plug::params::InternalParamMut;

    /// Every parameter ID. Changing this list is a breaking change for saved projects.
    const IDS: &[&str] = &[
        "push",
        "ceiling",
        "out_trim",
        "balance",
        "sat_amt",
        "sat_char",
        "sat_mix",
        "sat_freq",
        "clip_mode",
        "clip_shape",
        "clip_detail",
        "clip_sym",
        "clip_speed",
        "attack",
        "lim_look",
        "lim_rel",
        "auto_rel",
        "lim_link",
        "true_peak",
        "oversampling",
        "offline16",
        "dither",
        "delta",
        "delta_solo",
        "compare",
        "bypass",
        "sat_bypass",
        "clip_bypass",
        "lim_bypass",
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
    fn module_bypasses_reach_the_engine() {
        let p = RkParams::default();
        let e = p.engine_params();
        assert!(e.sat_on && e.clip_on && e.lim_on);
        for (param, id) in [&p.sat_bypass, &p.clip_bypass, &p.lim_bypass]
            .into_iter()
            .zip(BYPASS_IDS)
        {
            // SAFETY: nothing else reads or writes the parameter.
            unsafe { param._internal_set_plain_value(true) };
            let e = p.engine_params();
            let on = [e.sat_on, e.clip_on, e.lim_on];
            let want = BYPASS_IDS.map(|other| other != id);
            assert_eq!(on, want, "{id}");
            // SAFETY: as above.
            unsafe { param._internal_set_plain_value(false) };
        }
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
        assert_eq!(s(&p.push), "0.0 dB");
        assert_eq!(
            p.push.normalized_value_to_string(14.0 / 24.0, true),
            "+14.0 dB"
        );
        assert_eq!(s(&p.ceiling), "-0.1 dB");
        assert_eq!(s(&p.lim_rel), "80 ms");
        assert_eq!(s(&p.sat_amt), "30%");
        assert_eq!(p.push.string_to_normalized_value("+12 dB"), Some(0.5));
        assert_eq!(s(&p.sat_freq), "OFF");
        assert_eq!(p.sat_freq.normalized_value_to_string(0.5, true), "200 Hz");
        let half = p.sat_freq.string_to_normalized_value("200 Hz").unwrap();
        assert!((half - 0.5).abs() < 1e-5, "{half}");
        assert_eq!(p.sat_freq.string_to_normalized_value("off"), Some(0.0));
    }

    #[test]
    fn attack_text() {
        let p = RkParams::default().attack;
        let text = |n: f32| p.normalized_value_to_string(n, true);
        assert_eq!(text(0.0), "OFF");
        assert_eq!(text(0.004), "OFF");
        assert_eq!(text(0.5), "50%");
        for (t, n) in [("off", 0.0), ("50 %", 0.5), ("100", 1.0)] {
            assert_eq!(p.string_to_normalized_value(t), Some(n), "{t}");
        }
        assert_eq!(p.string_to_normalized_value("inf"), None);
        assert_eq!(p.string_to_normalized_value("fast"), None);
    }

    #[test]
    fn persisted_state_roundtrips() {
        let p = RkParams::default();
        *p.last_preset.write().unwrap() = "Club smash -3".into();
        p.target_lufs
            .store(-6.0, std::sync::atomic::Ordering::Relaxed);
        p.ab.write().unwrap().b = Some(ParamSnapshot::from([("push".into(), 0.5)]));
        *p.display_mode.write().unwrap() = "scope".into();
        *p.readout_mode.write().unwrap() = "integrated".into();
        let saved = p.serialize_fields();
        for key in [
            "target_lufs",
            "ab",
            "zoom",
            "editor_size",
            "display_mode",
            "readout_mode",
            "last_preset",
        ] {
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
        assert_eq!(*q.display_mode.read().unwrap(), "scope");
        assert_eq!(*q.readout_mode.read().unwrap(), "integrated");
        // A state from before the modes were stored opens on the defaults.
        let mut old = saved.clone();
        old.remove("display_mode");
        old.remove("readout_mode");
        let r = RkParams::default();
        r.deserialize_fields(&old);
        assert_eq!(*r.display_mode.read().unwrap(), "");
        assert_eq!(*r.readout_mode.read().unwrap(), "");
    }
}
