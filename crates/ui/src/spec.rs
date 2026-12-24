//! The parameter table the editor works with.
//!
//! [`ParamId`] mirrors the plugin's parameter IDs one to one. Ranges, defaults and mappings must
//! match `crates/plugin/src/params.rs`; the plugin crate has a test that compares every entry, so
//! the two cannot drift apart silently. The editor talks to the host only in normalized values
//! (see [`ParamHost`](crate::ParamHost)) and uses this table to format values, reset to defaults
//! and convert preset values.

use egui::Color32;
use rozkurwiator_dsp::params::{
    SAT_FREQ_MAX_HZ, SAT_FREQ_OCTAVES, SAT_FREQ_OFF, format_sat_freq, sat_freq_from_octaves,
    sat_freq_to_octaves,
};

use crate::theme;

/// Every host parameter, in the plugin's declaration order.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
#[allow(missing_docs)]
pub enum ParamId {
    Push,
    Ceiling,
    OutTrim,
    Balance,
    SatAmt,
    SatChar,
    SatMix,
    SatFreq,
    ClipMode,
    ClipShape,
    ClipDetail,
    ClipSym,
    ClipSpeed,
    Attack,
    LimLook,
    LimRel,
    AutoRel,
    LimLink,
    TruePeak,
    Oversampling,
    Offline16,
    Dither,
    Delta,
    DeltaSolo,
    Compare,
    Bypass,
    SatBypass,
    ClipBypass,
    LimBypass,
}

/// Number of parameters.
pub const PARAM_COUNT: usize = 29;

/// How a normalized value maps to the plain value of a float parameter.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Mapping {
    /// Linear between min and max.
    Linear,
    /// nice-plug's `FloatRange::Skewed`, with the factor chosen so that `center` sits at 0.5.
    SkewedCenter(f32),
    /// The saturation's FREQ (#34): logarithmic in Hz, with OFF (plain value 0) at the bottom.
    SatFreq,
}

/// The kind of control a parameter gets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Kind {
    /// A knob.
    Float {
        /// Minimum plain value.
        min: f32,
        /// Maximum plain value.
        max: f32,
        /// Normalized-to-plain mapping.
        mapping: Mapping,
        /// Unit shown after the value, e.g. `dB`.
        unit: &'static str,
        /// Digits after the decimal point.
        decimals: usize,
        /// Show a `+` for positive values.
        signed: bool,
        /// Arc grows from the centre of the knob instead of the left end.
        bipolar: bool,
    },
    /// An on/off button.
    Toggle,
    /// A choice from a list; plain value is the index.
    Choice(&'static [&'static str]),
}

/// Static description of one parameter.
#[derive(Debug, Clone, Copy)]
pub struct ParamSpec {
    /// Stable parameter ID, identical to the plugin's `#[id = "..."]`.
    pub key: &'static str,
    /// Label on the knob or button, upper case as in the mockup.
    pub label: &'static str,
    /// Control kind and range.
    pub kind: Kind,
    /// Default as a plain value (bools 0/1, choices the index).
    pub default: f32,
    /// Accent colour of the knob arc or lit button.
    pub color: Color32,
    /// Help text for the hint line.
    pub hint: &'static str,
}

const fn float(
    min: f32,
    max: f32,
    unit: &'static str,
    decimals: usize,
    signed: bool,
    bipolar: bool,
) -> Kind {
    Kind::Float {
        min,
        max,
        mapping: Mapping::Linear,
        unit,
        decimals,
        signed,
        bipolar,
    }
}

/// Oversampling choices.
pub const OVERSAMPLING_CHOICES: &[&str] = &["1x", "2x", "4x", "8x"];
/// COMPARE choices.
pub const COMPARE_CHOICES: &[&str] = &["OFF", "WET", "DRY"];

/// DELTA SOLO choices (#13), in parameter order.
pub const DELTA_SOLO_CHOICES: &[&str] = &["ALL", "SAT", "CLIP", "LIM"];
/// Clipper modes (#27).
pub const CLIP_MODE_CHOICES: &[&str] = &["CLIP", "TRANSPARENT CLIP"];
/// Dither choices.
pub const DITHER_CHOICES: &[&str] = &["Off", "24-bit", "16-bit TPDF", "16-bit shaped"];

static SPECS: [ParamSpec; PARAM_COUNT] = [
    ParamSpec {
        key: "push",
        label: "PUSH",
        kind: float(0.0, 24.0, "dB", 1, true, false),
        default: rozkurwiator_dsp::params::DEFAULT_PUSH_DB,
        color: theme::CLIP,
        hint: "Input gain into the whole chain. Saturation, clipper and limiter share the work.",
    },
    ParamSpec {
        key: "ceiling",
        label: "CEILING",
        kind: float(-3.0, 0.0, "dB", 1, false, false),
        default: -0.1,
        color: theme::LIM,
        hint: "Maximum output level in dBTP. The clipper threshold sits up to 6 dB above it (BALANCE); the limiter brings the rest down.",
    },
    ParamSpec {
        key: "out_trim",
        label: "OUTPUT TRIM",
        kind: float(-12.0, 0.0, "dB", 1, false, false),
        default: 0.0,
        color: theme::NEUTRAL,
        hint: "Output level after the limiter.",
    },
    ParamSpec {
        key: "balance",
        label: "BALANCE",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: rozkurwiator_dsp::params::DEFAULT_BALANCE,
        color: theme::CLIP,
        hint: "How gain reduction is shared: the clipper takes more towards CLIP (denser, edgier), the limiter towards LIM (cleaner, may pump). 50% is about even. Works only while the clipper and the limiter are both on.",
    },
    ParamSpec {
        key: "sat_amt",
        label: "DRIVE",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: 30.0,
        color: theme::SAT,
        hint: "Tape saturation amount. Below the redline it warms; in the red it strongly colours the sound, up to about 10% distortion on hot peaks. 0% leaves the signal untouched.",
    },
    ParamSpec {
        key: "sat_char",
        label: "ODD/EVEN",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: rozkurwiator_dsp::params::DEFAULT_EVEN_ODD,
        color: theme::SAT,
        hint: "ODD: odd harmonics only, EVEN: even only. 50%: 2nd and 3rd equal on peaks 12 dB over the ceiling, more 2nd below. The clipper adds odd ones; DELTA SOLO SAT plays only this.",
    },
    ParamSpec {
        key: "sat_mix",
        label: "MIX",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: 100.0,
        color: theme::SAT,
        hint: "Dry/wet mix of the saturation.",
    },
    ParamSpec {
        key: "sat_freq",
        label: "X-OVER",
        kind: Kind::Float {
            min: SAT_FREQ_OFF,
            max: SAT_FREQ_MAX_HZ,
            mapping: Mapping::SatFreq,
            unit: "Hz",
            decimals: 0,
            signed: false,
            bipolar: false,
        },
        default: SAT_FREQ_OFF,
        color: theme::SAT,
        hint: "Saturates only what lies above this frequency, so kick and bass stay clean. The dry sound is never filtered. OFF saturates the whole band.",
    },
    ParamSpec {
        key: "clip_mode",
        label: "CLIP MODE",
        kind: Kind::Choice(CLIP_MODE_CHOICES),
        default: 0.0,
        color: theme::CLIP,
        hint: "CLIP cuts the peaks. TRANSPARENT CLIP (experimental) turns them down very fast instead and keeps the shape of the wave: fewer added highs, a bit less loudness.",
    },
    ParamSpec {
        key: "clip_shape",
        label: "SHAPE",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: 75.0,
        color: theme::CLIP,
        hint: "Clipper curve, from the smoothest curve (0%) to a hard clip (100%).",
    },
    ParamSpec {
        key: "clip_detail",
        label: "DETAIL",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: rozkurwiator_dsp::params::DEFAULT_DETAIL,
        color: theme::CLIP,
        hint: "How much quiet detail passes through clipped peaks. 0% is a standard clipper, high settings sound brighter.",
    },
    ParamSpec {
        key: "clip_sym",
        label: "SYMMETRY",
        kind: float(-100.0, 100.0, "%", 0, true, true),
        default: 0.0,
        color: theme::CLIP,
        hint: "Asymmetric clipping adds even harmonics. 0% is symmetric.",
    },
    ParamSpec {
        key: "clip_speed",
        label: "SPEED",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: rozkurwiator_dsp::params::DEFAULT_CLIP_SPEED,
        color: theme::CLIP,
        hint: "How fast the transparent clip's gain follows the wave. 0% keeps bass cleanest but lets the mix move a little with each hit; 100% moves it least but distorts bass most, close to a clipper with rounded tops.",
    },
    ParamSpec {
        key: "attack",
        label: "ATTACK",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: 0.0,
        color: theme::CLIP,
        hint: "More = hits keep more punch in loud masters: what follows a clipped hit sinks for a moment. 50% is a good start. Loud toms get a bit dirtier.",
    },
    ParamSpec {
        key: "lim_look",
        label: "LOOKAHEAD",
        kind: float(0.5, 5.0, "ms", 1, false, false),
        default: 1.5,
        color: theme::LIM,
        hint: "Longer is smoother. Shorter keeps more transient attack.",
    },
    ParamSpec {
        key: "lim_rel",
        label: "RELEASE",
        kind: Kind::Float {
            min: 10.0,
            max: 500.0,
            // Geometric mean of the range at the centre, like the plugin's release_range().
            mapping: Mapping::SkewedCenter(70.710_68),
            unit: "ms",
            decimals: 0,
            signed: false,
            bipolar: false,
        },
        default: 80.0,
        color: theme::LIM,
        hint: "Limiter release time. Works with AUTO REL off.",
    },
    ParamSpec {
        key: "auto_rel",
        label: "AUTO REL",
        kind: Kind::Toggle,
        default: 1.0,
        color: theme::LIM,
        hint: "Sets the release by itself: 30 ms after hits and in light limiting, up to 600 ms in deep steady limiting. Locks RELEASE.",
    },
    ParamSpec {
        key: "lim_link",
        label: "LINK",
        kind: float(0.0, 100.0, "%", 0, false, false),
        default: 100.0,
        color: theme::LIM,
        hint: "Stereo link. 100% keeps the stereo image stable.",
    },
    ParamSpec {
        key: "true_peak",
        label: "TRUE PEAK",
        kind: Kind::Toggle,
        default: 1.0,
        color: theme::LIM,
        hint: "Detects inter-sample peaks, so the output stays under the ceiling after MP3/AAC encoding.",
    },
    ParamSpec {
        key: "oversampling",
        label: "OS",
        kind: Kind::Choice(OVERSAMPLING_CHOICES),
        default: 3.0,
        color: theme::NEUTRAL,
        hint: "Oversampling. 1x: plain clipper, no anti-aliasing (saturation keeps its ADAA). Factors count from 48 kHz: 2x at 88.2/96k, 2x and 4x at 176.4/192k also run as 1x. Higher: less aliasing, more CPU, same latency.",
    },
    ParamSpec {
        key: "offline16",
        label: "16x RENDER",
        kind: Kind::Toggle,
        default: 1.0,
        color: theme::NEUTRAL,
        hint: "Uses 16x oversampling when the host renders offline.",
    },
    ParamSpec {
        key: "dither",
        label: "DITHER",
        kind: Kind::Choice(DITHER_CHOICES),
        default: 0.0,
        color: theme::NEUTRAL,
        hint: "Dither for the final export. Shaped moves the noise to less audible frequencies.",
    },
    ParamSpec {
        key: "delta",
        label: "DELTA",
        kind: Kind::Toggle,
        default: 0.0,
        color: theme::DELTA,
        hint: "Plays only the difference between input and output. With COMPARE on WET it plays at the comparison level; DRY always plays the input.",
    },
    ParamSpec {
        key: "delta_solo",
        label: "SOLO",
        kind: Kind::Choice(DELTA_SOLO_CHOICES),
        default: 0.0,
        color: theme::DELTA,
        hint: "Which module DELTA plays: ALL, or only what saturation, the clipper or the limiter adds. The three add up to ALL. A module switched off plays silence. HARD LIMIT is never in delta.",
    },
    ParamSpec {
        key: "compare",
        label: "COMPARE",
        kind: Kind::Choice(COMPARE_CHOICES),
        default: 0.0,
        color: theme::NEUTRAL,
        hint: "Loudness-fair A/B. WET plays the processed signal turned down to the dry loudness, DRY the input at unity, OFF the full processed signal. The match is frozen while you compare.",
    },
    ParamSpec {
        key: "bypass",
        label: "BYPASS",
        kind: Kind::Toggle,
        default: 0.0,
        color: theme::NEUTRAL,
        hint: "Host bypass.",
    },
    ParamSpec {
        key: "sat_bypass",
        label: "SATURATION",
        kind: Kind::Toggle,
        default: 0.0,
        color: theme::SAT,
        hint: BYPASS_HINT,
    },
    ParamSpec {
        key: "clip_bypass",
        label: "CLIPPER",
        kind: Kind::Toggle,
        default: 0.0,
        color: theme::CLIP,
        hint: BYPASS_HINT,
    },
    ParamSpec {
        key: "lim_bypass",
        label: "LIMITER",
        kind: Kind::Toggle,
        default: 0.0,
        color: theme::LIM,
        hint: BYPASS_HINT,
    },
];

/// Hint of the module power switches (#61).
const BYPASS_HINT: &str = "Switches the module on (lit) or off. Off, it passes the sound through untouched; the latency stays the same. HARD LIMIT still holds the ceiling.";

impl ParamId {
    /// All parameters in declaration order.
    pub const ALL: [ParamId; PARAM_COUNT] = [
        ParamId::Push,
        ParamId::Ceiling,
        ParamId::OutTrim,
        ParamId::Balance,
        ParamId::SatAmt,
        ParamId::SatChar,
        ParamId::SatMix,
        ParamId::SatFreq,
        ParamId::ClipMode,
        ParamId::ClipShape,
        ParamId::ClipDetail,
        ParamId::ClipSym,
        ParamId::ClipSpeed,
        ParamId::Attack,
        ParamId::LimLook,
        ParamId::LimRel,
        ParamId::AutoRel,
        ParamId::LimLink,
        ParamId::TruePeak,
        ParamId::Oversampling,
        ParamId::Offline16,
        ParamId::Dither,
        ParamId::Delta,
        ParamId::DeltaSolo,
        ParamId::Compare,
        ParamId::Bypass,
        ParamId::SatBypass,
        ParamId::ClipBypass,
        ParamId::LimBypass,
    ];

    /// Position in [`ParamId::ALL`].
    pub fn index(self) -> usize {
        self as usize
    }

    /// The static description.
    pub fn spec(self) -> &'static ParamSpec {
        &SPECS[self.index()]
    }

    /// Stable parameter ID string.
    pub fn key(self) -> &'static str {
        self.spec().key
    }

    /// Looks a parameter up by its stable ID string.
    pub fn from_key(key: &str) -> Option<ParamId> {
        ParamId::ALL.into_iter().find(|id| id.key() == key)
    }

    /// Whether presets, A/B slots and snapshot undo include this parameter. Monitoring switches
    /// (delta, delta solo, compare, host bypass) are left alone so loading a preset never changes
    /// what the user is listening to.
    pub fn in_snapshot(self) -> bool {
        !matches!(
            self,
            ParamId::Delta | ParamId::DeltaSolo | ParamId::Compare | ParamId::Bypass
        )
    }

    /// The module power switches (#61), in chain order. The parameters are bypasses: on means
    /// the module is off.
    pub const MODULE_BYPASSES: [ParamId; 3] =
        [ParamId::SatBypass, ParamId::ClipBypass, ParamId::LimBypass];

    /// Normalized value from which the knob is in the red: DRIVE past 3% nominal THD (#31),
    /// PUSH from where it burns (#60).
    pub fn redline(self) -> Option<f32> {
        match self {
            ParamId::SatAmt => Some(self.normalize(rozkurwiator_dsp::params::REDLINE_DRIVE)),
            ParamId::Push => Some(self.normalize(crate::fire::BURN_FROM_DB)),
            _ => None,
        }
    }

    /// Whether changing this parameter from the editor creates an undo step. As in the mockup,
    /// delta, delta solo and compare are monitoring switches and are not undoable.
    pub fn undoable(self) -> bool {
        self.in_snapshot()
    }

    /// Default value, normalized.
    pub fn default_normalized(self) -> f32 {
        self.normalize(self.spec().default)
    }

    /// Plain value to normalized, clamped to the range.
    pub fn normalize(self, plain: f32) -> f32 {
        match self.spec().kind {
            Kind::Float {
                min, max, mapping, ..
            } => {
                let t = ((plain.clamp(min, max) - min) / (max - min)).clamp(0.0, 1.0);
                match mapping {
                    Mapping::Linear => t,
                    Mapping::SkewedCenter(center) => t.powf(skew_factor(min, max, center)),
                    Mapping::SatFreq => sat_freq_to_octaves(plain) / SAT_FREQ_OCTAVES,
                }
            }
            Kind::Toggle => {
                if plain >= 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Kind::Choice(options) => {
                let last = (options.len() - 1) as f32;
                (plain.round().clamp(0.0, last)) / last
            }
        }
    }

    /// Normalized value to plain, clamping the input to 0..1. Choices return the index.
    pub fn unnormalize(self, normalized: f32) -> f32 {
        let n = if normalized.is_finite() {
            normalized.clamp(0.0, 1.0)
        } else {
            0.0
        };
        match self.spec().kind {
            Kind::Float {
                min, max, mapping, ..
            } => {
                let t = match mapping {
                    Mapping::SatFreq => return sat_freq_from_octaves(n * SAT_FREQ_OCTAVES),
                    Mapping::Linear => n,
                    Mapping::SkewedCenter(center) => n.powf(skew_factor(min, max, center).recip()),
                };
                min + t * (max - min)
            }
            // Same rule as nice-plug's `BoolParam`: exactly 0.5 is off.
            Kind::Toggle => {
                if n > 0.5 {
                    1.0
                } else {
                    0.0
                }
            }
            Kind::Choice(options) => (n * (options.len() - 1) as f32).round(),
        }
    }

    /// Display string for a normalized value, formatted like the mockup: `+14.0 dB`, `80 ms`,
    /// `30 %`. Never prints `-0`.
    pub fn format(self, normalized: f32) -> String {
        let plain = self.unnormalize(normalized);
        match self.spec().kind {
            Kind::Float {
                mapping: Mapping::SatFreq,
                ..
            } => format_sat_freq(plain),
            // As the plugin shows it: OFF for everything that rounds to 0%.
            Kind::Float { .. } if self == ParamId::Attack && plain < 0.5 => "OFF".to_owned(),
            Kind::Float {
                unit,
                decimals,
                signed,
                ..
            } => format!("{} {unit}", format_number(plain, decimals, signed)),
            Kind::Toggle => if plain >= 0.5 { "On" } else { "Off" }.to_owned(),
            Kind::Choice(options) => options[plain as usize].to_owned(),
        }
    }

    /// Whether the value is "on" (toggles) given a normalized value.
    pub fn is_on(normalized: f32) -> bool {
        normalized > 0.5
    }
}

/// nice-plug skew factor that puts `center` at normalized 0.5.
fn skew_factor(min: f32, max: f32, center: f32) -> f32 {
    0.5_f32.ln() / ((center - min) / (max - min)).ln()
}

/// Formats `value` with `decimals` digits; `signed` adds `+` to positive values.
pub fn format_number(value: f32, decimals: usize, signed: bool) -> String {
    let scale = 10f32.powi(decimals as i32);
    let mut rounded = (value * scale).round() / scale;
    if rounded == 0.0 {
        rounded = 0.0; // drop the sign of -0.0
    }
    if signed && rounded > 0.0 {
        format!("+{rounded:.decimals$}")
    } else {
        format!("{rounded:.decimals$}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn table_is_in_declaration_order() {
        for (i, id) in ParamId::ALL.into_iter().enumerate() {
            assert_eq!(id.index(), i);
            assert_eq!(ParamId::from_key(id.key()), Some(id));
        }
        assert_eq!(ParamId::from_key("nope"), None);
    }

    #[test]
    fn linear_mapping_round_trips() {
        let p = ParamId::Push;
        assert_eq!(p.normalize(12.0), 0.5);
        assert_eq!(p.unnormalize(0.5), 12.0);
        assert_eq!(p.normalize(-5.0), 0.0);
        assert_eq!(p.normalize(99.0), 1.0);
        assert_eq!(p.unnormalize(f32::NAN), 0.0);
        let c = ParamId::Ceiling;
        assert!((c.unnormalize(c.normalize(-0.1)) + 0.1).abs() < 1e-6);
    }

    #[test]
    fn release_centre_is_geometric_mean() {
        let r = ParamId::LimRel;
        assert!((r.unnormalize(0.5) - (10.0_f32 * 500.0).sqrt()).abs() < 0.01);
        assert!((r.unnormalize(r.normalize(80.0)) - 80.0).abs() < 1e-3);
        assert_eq!(r.unnormalize(0.0), 10.0);
    }

    #[test]
    fn sat_freq_is_logarithmic_with_off_at_the_bottom() {
        let f = ParamId::SatFreq;
        assert_eq!(f.default_normalized(), 0.0);
        assert_eq!(f.unnormalize(0.0), SAT_FREQ_OFF);
        assert_eq!(f.format(0.0), "OFF");
        assert_eq!(f.format(0.5), "200 Hz");
        assert_eq!(f.format(1.0), "2.00 kHz");
        for i in 1..=20 {
            let n = i as f32 / 20.0;
            assert!((f.normalize(f.unnormalize(n)) - n).abs() < 1e-5, "{n}");
        }
    }

    #[test]
    fn choices_and_toggles() {
        let os = ParamId::Oversampling;
        assert_eq!(os.default_normalized(), 1.0);
        assert_eq!(os.normalize(1.0), 1.0 / 3.0);
        assert_eq!(os.unnormalize(0.34), 1.0);
        assert_eq!(os.format(2.0 / 3.0), "4x");
        assert_eq!(ParamId::Delta.default_normalized(), 0.0);
        assert_eq!(ParamId::TruePeak.default_normalized(), 1.0);
    }

    #[test]
    fn push_is_in_the_red_where_it_burns() {
        assert_eq!(ParamId::Push.redline(), Some(0.75));
        assert!(ParamId::SatAmt.redline().is_some());
        assert_eq!(ParamId::ClipShape.redline(), None);
    }

    #[test]
    fn formats_like_the_mockup() {
        let f = |id: ParamId, plain: f32| id.format(id.normalize(plain));
        assert_eq!(f(ParamId::Push, 14.0), "+14.0 dB");
        assert_eq!(f(ParamId::Push, 0.0), "0.0 dB");
        assert_eq!(f(ParamId::Ceiling, -0.1), "-0.1 dB");
        assert_eq!(f(ParamId::SatAmt, 30.0), "30 %");
        assert_eq!(f(ParamId::LimRel, 80.0), "80 ms");
        assert_eq!(f(ParamId::Attack, 0.0), "OFF");
        assert_eq!(f(ParamId::Attack, 50.0), "50 %");
        assert_eq!(f(ParamId::ClipSym, 0.0), "0 %");
        assert_eq!(f(ParamId::ClipSym, -35.0), "-35 %");
        assert_eq!(format_number(-0.04, 1, false), "0.0");
    }

    #[test]
    fn monitoring_switches_are_not_in_snapshots() {
        assert!(!ParamId::Delta.in_snapshot());
        assert!(!ParamId::Compare.in_snapshot());
        assert!(!ParamId::DeltaSolo.in_snapshot());
        assert!(!ParamId::Bypass.in_snapshot());
        assert!(ParamId::Oversampling.in_snapshot());
        assert!(ParamId::Push.undoable());
        // Module bypasses are part of the sound: presets, A/B and undo keep them (#61).
        for id in ParamId::MODULE_BYPASSES {
            assert!(id.in_snapshot() && id.undoable());
            assert_eq!(id.default_normalized(), 0.0);
        }
    }
}
