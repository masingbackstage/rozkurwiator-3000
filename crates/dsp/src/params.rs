//! Plain-unit parameter values passed to [`Engine::process`](crate::Engine::process).
//!
//! The plugin maps its host parameters to an [`EngineParams`] once per block; the CLI builds
//! one from command-line flags. Values are in the units shown in the UI: dB, percent
//! (`0.0..=100.0`, or `-100.0..=100.0` for bipolar controls) and milliseconds. The engine
//! clamps nothing beyond what it needs for safety, so callers should stay inside the
//! documented ranges.

/// Oversampling factor chosen by the user for saturation and the clipper.
///
/// The factor is relative to 48 kHz (decision 3 in `docs/PLAN.md`): at 88.2/96 kHz the
/// effective factor is halved and at 176.4/192 kHz it is quartered, never below 1x. See
/// [`Oversampling::effective_factor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Oversampling {
    /// No oversampling.
    X1,
    /// 2x.
    X2,
    /// 4x.
    X4,
    /// 8x, the default for real-time use.
    #[default]
    X8,
}

impl Oversampling {
    /// The nominal factor (1, 2, 4 or 8).
    pub const fn factor(self) -> u32 {
        match self {
            Oversampling::X1 => 1,
            Oversampling::X2 => 2,
            Oversampling::X4 => 4,
            Oversampling::X8 => 8,
        }
    }

    /// The factor actually run at `sample_rate`.
    ///
    /// `render16` selects 16x (the "16x RENDER" option during an offline render). The nominal
    /// factor is relative to 48 kHz: it is halved for each doubling of the sample-rate family
    /// above 48 kHz (88.2/96 kHz → ÷2, 176.4/192 kHz → ÷4, 352.8/384 kHz → ÷8), with a
    /// minimum of 1.
    pub fn effective_factor(self, sample_rate: f32, render16: bool) -> u32 {
        let nominal = if render16 { 16 } else { self.factor() };
        nominal / rate_family_multiple(sample_rate).min(nominal)
    }
}

/// How many times faster than the 44.1/48 kHz family `sample_rate` is: 1, 2, 4 or 8.
///
/// Rates up to about 64 kHz count as the base family.
pub fn rate_family_multiple(sample_rate: f32) -> u32 {
    let mut multiple = 1;
    // Thresholds sit between families (e.g. between 48k and 88.2k) so odd rates round sensibly.
    let mut threshold = 66_000.0;
    while sample_rate > threshold && multiple < 8 {
        multiple *= 2;
        threshold *= 2.0;
    }
    multiple
}

/// Output dither mode. Dither is never applied in bypass or delta.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DitherMode {
    /// No dither.
    #[default]
    Off,
    /// TPDF dither at 24-bit.
    Tpdf24,
    /// TPDF dither at 16-bit.
    Tpdf16,
    /// 16-bit with noise shaping (TPDF only at 88.2 kHz and above).
    Shaped16,
}

/// COMPARE (#11): a loudness-fair A/B against the dry input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Compare {
    /// Normal operation: the full wet signal.
    #[default]
    Off,
    /// The wet signal turned down to the dry loudness (never boosted). The match gain is
    /// frozen when the comparison starts.
    Wet,
    /// The latency-aligned dry input at unity.
    Dry,
}

impl Compare {
    /// From a choice index (0 Off, 1 Wet, 2 Dry); anything else is Off.
    pub fn from_index(index: usize) -> Self {
        match index {
            1 => Compare::Wet,
            2 => Compare::Dry,
            _ => Compare::Off,
        }
    }
}

/// DELTA SOLO (#13): which module's work delta plays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeltaSolo {
    /// Everything the modules do (saturation, clipper and limiter together).
    #[default]
    All,
    /// Saturation only: its output minus its time-aligned input.
    Sat,
    /// The detail clipper (with its trim) only.
    Clip,
    /// The limiter only.
    Lim,
}

impl DeltaSolo {
    /// From a choice index (0 All, 1 Sat, 2 Clip, 3 Lim); anything else is All.
    pub fn from_index(index: usize) -> Self {
        match index {
            1 => DeltaSolo::Sat,
            2 => DeltaSolo::Clip,
            3 => DeltaSolo::Lim,
            _ => DeltaSolo::All,
        }
    }
}

/// The clipper's mode (#27).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ClipMode {
    /// The detail clipper: SHAPE, DETAIL, SYMMETRY.
    #[default]
    Clip,
    /// The transparent clip, experimental: a fast gain ride that keeps the shape of the wave,
    /// set by SPEED ([`crate::clipper::transparent`]).
    Transparent,
}

impl ClipMode {
    /// From a choice index (0 Clip, 1 Transparent); anything else is Clip.
    pub fn from_index(index: usize) -> Self {
        match index {
            1 => ClipMode::Transparent,
            _ => ClipMode::Clip,
        }
    }
}

/// DETAIL's default, percent (#28): the highs rise less against the body than at the old
/// default, and hits lose less.
pub const DEFAULT_DETAIL: f32 = 50.0;
/// DETAIL's default before #28: what a value missing from an older preset or state meant.
pub const LEGACY_DEFAULT_DETAIL: f32 = 100.0;

/// Default SPEED of the transparent clip, percent.
pub const DEFAULT_CLIP_SPEED: f32 = 50.0;

/// Largest clipper threshold offset above the ceiling that BALANCE can set, dB.
pub const MAX_CLIP_OFFSET_DB: f32 = 6.0;

/// Default EVEN/ODD, percent: the 2nd harmonic leads the 3rd by about 26 dB. At the default
/// Drive it is the curve of the 50% of before #32 ([`legacy_even_odd`]).
pub const DEFAULT_EVEN_ODD: f32 = 96.862;

/// The default EVEN/ODD before #32, on the scale of that time.
pub const LEGACY_DEFAULT_EVEN_ODD: f32 = 50.0;

/// The default DRIVE, percent.
pub const DEFAULT_DRIVE: f32 = 30.0;

/// Converts an EVEN/ODD saved before #32, when it set the curve's bias `t = 0.577 · EO`, to
/// the one that gives the same curve at the saved Drive (percent, on today's scale). At Drive 0
/// there is no curve to match; it uses the default Drive.
pub fn legacy_even_odd(drive: f32, even_odd: f32) -> f32 {
    use crate::saturation::curve::{drive_thd, even_odd_for_bias};
    if !even_odd.is_finite() {
        return even_odd;
    }
    let drive = if drive > 0.0 { drive } else { DEFAULT_DRIVE };
    let t = 0.577 * f64::from((even_odd / 100.0).clamp(0.0, 1.0));
    (100.0 * even_odd_for_bias(drive_thd(f64::from(drive)), t)) as f32
}

/// The clipper threshold's offset above the ceiling, dB, for a Push and BALANCE (#15, #29).
///
/// `o = (1 − balance) · min(Push, MAX_CLIP_OFFSET_DB)`: at 100% the clipper sits at the
/// ceiling and does all the work; lower, it sits higher and the limiter brings the rest down.
/// The whole travel is live at every Push, and 50% is about an even split of the gain
/// reduction. Both work harder as Push rises.
pub fn clip_offset_db(push_db: f32, balance: f32) -> f32 {
    let share = 1.0 - (balance / 100.0).clamp(0.0, 1.0);
    let push = if push_db.is_finite() {
        push_db.max(0.0)
    } else {
        0.0
    };
    share * push.min(MAX_CLIP_OFFSET_DB)
}

/// Default Push, dB (#55): a new instance adds no gain, so inserting it never blasts a
/// clipped signal. The signal changes only where it already passes the ceiling.
pub const DEFAULT_PUSH_DB: f32 = 0.0;

/// The default Push before #55, dB. The factory preset "Loud -4 LUFS" keeps it.
pub const LEGACY_DEFAULT_PUSH_DB: f32 = 14.0;

/// Learn target of a new instance and of the Default and Init presets, LUFS: the quietest
/// TARGET choice (#55). Before #55 it was −4 LUFS, which the "Loud -4 LUFS" preset keeps.
pub const DEFAULT_TARGET_LUFS: f32 = -14.0;

/// Default BALANCE, percent: a clipper offset of 0.98 dB. With Push learned to −4 LUFS the
/// limiter averages about 1–2 dB of gain reduction on dense material while the clipper does
/// the rest. It is the 93% of before #29 at the Push of 14 dB that was the default then
/// ([`legacy_balance`]).
pub const DEFAULT_BALANCE: f32 = 83.67;

/// The default BALANCE before #29, on the scale of that time.
pub const LEGACY_DEFAULT_BALANCE: f32 = 93.0;

/// Converts a BALANCE saved before #29, when the offset was
/// `min((1 − balance) · Push, MAX_CLIP_OFFSET_DB)`, to the one that gives the same offset at
/// the saved Push. Up to 6 dB of Push (0 included) the two scales are the same.
pub fn legacy_balance(push_db: f32, balance: f32) -> f32 {
    if !(push_db > MAX_CLIP_OFFSET_DB && balance.is_finite()) {
        return balance;
    }
    let share = 1.0 - (balance / 100.0).clamp(0.0, 1.0);
    100.0 * (1.0 - (share * push_db / MAX_CLIP_OFFSET_DB).min(1.0))
}

/// BALANCE for settings saved before BALANCE existed (host state, A/B slots, user presets):
/// the clipper sat at the ceiling, which is BALANCE 100 %.
pub const LEGACY_BALANCE: f32 = 100.0;

/// Factor for a DRIVE saved before its range grew from 3% to 10% THD (#30), so old settings
/// keep their sound: `(3 / 10)^(1 / 1.5)`. The old 100% is today's redline.
pub fn legacy_drive(drive: f32) -> f32 {
    drive * REDLINE_DRIVE / 100.0
}

/// Bottom of the saturation's FREQ knob, Hz. At and below it the filter is OFF: the whole band
/// is saturated.
pub const SAT_FREQ_MIN_HZ: f32 = 20.0;

/// Top of the saturation's FREQ knob, Hz.
pub const SAT_FREQ_MAX_HZ: f32 = 2_000.0;

/// FREQ switched off.
pub const SAT_FREQ_OFF: f32 = 0.0;

/// Travel of the FREQ knob in octaves above [`SAT_FREQ_MIN_HZ`]: `log2(2000 / 20)`.
pub const SAT_FREQ_OCTAVES: f32 = 6.643_856;

/// FREQ in Hz ([`SAT_FREQ_OFF`] at the bottom) for a knob `octaves` above [`SAT_FREQ_MIN_HZ`].
pub fn sat_freq_from_octaves(octaves: f32) -> f32 {
    if octaves >= SAT_FREQ_OCTAVES {
        SAT_FREQ_MAX_HZ
    } else if octaves > 0.0 {
        SAT_FREQ_MIN_HZ * octaves.exp2()
    } else {
        SAT_FREQ_OFF
    }
}

/// The inverse of [`sat_freq_from_octaves`]: 0 for OFF and everything up to
/// [`SAT_FREQ_MIN_HZ`].
pub fn sat_freq_to_octaves(hz: f32) -> f32 {
    if hz > SAT_FREQ_MIN_HZ {
        (hz / SAT_FREQ_MIN_HZ).log2().min(SAT_FREQ_OCTAVES)
    } else {
        0.0
    }
}

/// FREQ as shown to the user: `OFF`, `200 Hz`, `1.25 kHz`.
pub fn format_sat_freq(hz: f32) -> String {
    if hz > SAT_FREQ_MIN_HZ {
        if hz < 999.5 {
            format!("{hz:.0} Hz")
        } else {
            format!("{:.2} kHz", hz / 1000.0)
        }
    } else {
        "OFF".to_owned()
    }
}

/// Parses what [`format_sat_freq`] writes, and plain numbers in Hz.
pub fn parse_sat_freq(text: &str) -> Option<f32> {
    let s = text.trim().to_ascii_lowercase();
    if s == "off" {
        return Some(SAT_FREQ_OFF);
    }
    let s = s.strip_suffix("hz").unwrap_or(&s).trim_end();
    let (s, scale) = match s.strip_suffix('k') {
        Some(s) => (s, 1000.0),
        None => (s, 1.0),
    };
    let hz: f32 = s.trim().parse().ok()?;
    hz.is_finite().then_some(hz * scale)
}

/// DRIVE above this, percent, is past the redline: more than 3% nominal THD, the distortion
/// that defines a tape's maximum output level. Up to here saturation colours, from here it
/// distorts ([`crate::saturation::curve::drive_thd`]).
pub const REDLINE_DRIVE: f32 = 44.814_05;

/// Every audio-relevant parameter, in plain units.
///
/// `Default` matches the defaults in `design/ui-mockup.html`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EngineParams {
    /// Input gain into the chain, dB, `0..=24`.
    pub push_db: f32,
    /// Output ceiling, dBFS (dBTP with `true_peak`), `-3..=0`. The clipper threshold sits
    /// [`clip_offset_db`] above it.
    pub ceiling_db: f32,
    /// Output trim after the limiter, dB, `-12..=0`.
    pub out_trim_db: f32,

    /// Saturation module on: the plugin's SAT bypass (`sat_bypass`, #61) inverted, CLI `--sat`.
    /// Switching fades; off, the stage still delays by its latency, so latency never changes.
    pub sat_on: bool,
    /// Saturation drive, percent, `0..=100`.
    pub sat_amount: f32,
    /// Even/odd balance, percent, `0..=100`.
    pub sat_character: f32,
    /// Saturation dry/wet, percent, `0..=100`.
    pub sat_mix: f32,
    /// FREQ (#34), Hz: only what lies above it is saturated. [`SAT_FREQ_MIN_HZ`] and below is
    /// OFF (the whole band), up to [`SAT_FREQ_MAX_HZ`].
    pub sat_freq_hz: f32,

    /// Clipper module on (both modes and ATTACK): the plugin's CLIP bypass inverted, like
    /// [`EngineParams::sat_on`].
    pub clip_on: bool,
    /// Which clipper runs (see [`ClipMode`]).
    pub clip_mode: ClipMode,
    /// Clip curve, percent, `0` smoothest to `100` hard clip.
    pub clip_shape: f32,
    /// Detail preservation, percent, `0` is an ordinary clipper.
    pub clip_detail: f32,
    /// Clip symmetry, percent, `-100..=100`, `0` is symmetric.
    pub clip_symmetry: f32,
    /// SPEED of the transparent clip, percent: 0 keeps the wave's shape, 100 is closest to a
    /// clipper ([`crate::clipper::transparent::release_ms`]).
    pub clip_speed: f32,
    /// ATTACK (#45), percent, `0..=100`: how much the sound behind clipped hits is turned down
    /// before the clipper ([`crate::attack`]). 0 is OFF. Part of the clipper: `clip_on` off disables it.
    pub attack: f32,
    /// BALANCE (LIM ↔ CLIP), percent, `0..=100`: how the gain reduction is shared. See
    /// [`clip_offset_db`]. Only applies while both the clipper and the limiter run
    /// ([`applied_clip_offset_db`]).
    pub balance: f32,

    /// Limiter module on: the plugin's LIM bypass inverted, like [`EngineParams::sat_on`]. The
    /// TP safety stage (HARD LIMIT in the editor) holds the ceiling either way; it cannot be
    /// switched off.
    pub lim_on: bool,
    /// Limiter lookahead, ms, `0.5..=5`.
    pub lim_lookahead_ms: f32,
    /// Limiter release, ms, `10..=500`.
    pub lim_release_ms: f32,
    /// Program-dependent release.
    pub auto_release: bool,
    /// Stereo link, percent, `0..=100`.
    pub lim_link: f32,
    /// True-peak detection (BS.1770) instead of sample peak.
    pub true_peak: bool,

    /// Oversampling for saturation and the clipper.
    pub oversampling: Oversampling,
    /// Use 16x oversampling when the engine was prepared for offline rendering.
    pub offline16: bool,
    /// Output dither.
    pub dither: DitherMode,

    /// Output only the difference the processing makes.
    pub delta: bool,
    /// Which module delta plays (see [`DeltaSolo`]).
    pub delta_solo: DeltaSolo,
    /// COMPARE: off, wet at the dry loudness, or dry (see [`Compare`]).
    pub compare: Compare,
    /// Host bypass: output the dry signal, delayed by the reported latency.
    pub bypass: bool,
}

/// Where the clipper's threshold sits while it runs without the limiter (#61), dB re the
/// ceiling: [`TRIM_HEADROOM_DB`](crate::clipper::TRIM_HEADROOM_DB) under HARD LIMIT's target,
/// which with `true_peak` is a further
/// [`TP_SAFETY_ALONE_MARGIN_DB`](crate::limiter::TP_SAFETY_ALONE_MARGIN_DB) under the ceiling
/// (-0.2 dB; -0.1 dB without). The trim leaves overshoot up to that headroom to the limiter
/// (#56); with the limiter bypassed its target is then HARD LIMIT's, which has only
/// inter-sample peaks left to catch. Higher, HARD LIMIT would ride the hard clip's
/// cycle-to-cycle overshoot and add inharmonic lines (-78 dB on a bass tone,
/// `tests/chain_aliasing.rs`).
pub fn clip_alone_offset_db(true_peak: bool) -> f32 {
    let target = if true_peak {
        crate::limiter::TP_SAFETY_ALONE_MARGIN_DB
    } else {
        0.0
    };
    -(crate::clipper::TRIM_HEADROOM_DB + target)
}

/// The clipper's threshold above the ceiling that the engine applies, dB (#61). BALANCE shares
/// the work between the clipper and the limiter, so it applies only while both run
/// ([`clip_offset_db`]); the editor greys it out otherwise. A clipper alone clips just under
/// the ceiling ([`clip_alone_offset_db`]); with the clipper bypassed the offset does not
/// matter and is 0.
pub fn applied_clip_offset_db(
    push_db: f32,
    balance: f32,
    clip_on: bool,
    lim_on: bool,
    true_peak: bool,
) -> f32 {
    match (clip_on, lim_on) {
        (true, true) => clip_offset_db(push_db, balance),
        (true, false) => clip_alone_offset_db(true_peak),
        (false, _) => 0.0,
    }
}

impl EngineParams {
    /// [`applied_clip_offset_db`] for these settings.
    pub fn applied_clip_offset_db(&self) -> f32 {
        applied_clip_offset_db(
            self.push_db,
            self.balance,
            self.clip_on,
            self.lim_on,
            self.true_peak,
        )
    }
}

impl Default for EngineParams {
    fn default() -> Self {
        Self {
            push_db: DEFAULT_PUSH_DB,
            ceiling_db: -0.1,
            out_trim_db: 0.0,
            sat_on: true,
            sat_amount: DEFAULT_DRIVE,
            sat_character: DEFAULT_EVEN_ODD,
            sat_mix: 100.0,
            sat_freq_hz: SAT_FREQ_OFF,
            clip_on: true,
            clip_mode: ClipMode::Clip,
            clip_shape: 75.0,
            clip_detail: DEFAULT_DETAIL,
            clip_symmetry: 0.0,
            clip_speed: DEFAULT_CLIP_SPEED,
            attack: 0.0,
            balance: DEFAULT_BALANCE,
            lim_on: true,
            lim_lookahead_ms: 1.5,
            lim_release_ms: 80.0,
            auto_release: true,
            lim_link: 100.0,
            true_peak: true,
            oversampling: Oversampling::X8,
            offline16: true,
            dither: DitherMode::Off,
            delta: false,
            delta_solo: DeltaSolo::All,
            compare: Compare::Off,
            bypass: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_factor_is_relative_to_48k() {
        use Oversampling::*;
        assert_eq!(X8.effective_factor(44_100.0, false), 8);
        assert_eq!(X8.effective_factor(48_000.0, false), 8);
        assert_eq!(X8.effective_factor(88_200.0, false), 4);
        assert_eq!(X8.effective_factor(96_000.0, false), 4);
        assert_eq!(X8.effective_factor(176_400.0, false), 2);
        assert_eq!(X8.effective_factor(192_000.0, false), 2);
        assert_eq!(X2.effective_factor(192_000.0, false), 1);
        assert_eq!(X1.effective_factor(96_000.0, false), 1);
        assert_eq!(X1.effective_factor(48_000.0, true), 16);
        assert_eq!(X4.effective_factor(96_000.0, true), 8);
        assert_eq!(X8.effective_factor(384_000.0, false), 1);
    }

    #[test]
    fn sat_freq_scale_and_text() {
        assert_eq!(sat_freq_from_octaves(0.0), SAT_FREQ_OFF);
        assert_eq!(sat_freq_to_octaves(SAT_FREQ_OFF), 0.0);
        assert_eq!(sat_freq_to_octaves(20.0), 0.0);
        assert_eq!(sat_freq_from_octaves(SAT_FREQ_OCTAVES), SAT_FREQ_MAX_HZ);
        // Logarithmic: the middle of the travel is the geometric mean.
        assert!((sat_freq_from_octaves(0.5 * SAT_FREQ_OCTAVES) - 200.0).abs() < 0.01);
        for hz in [25.0, 80.0, 200.0, 999.0, 1500.0] {
            let back = sat_freq_from_octaves(sat_freq_to_octaves(hz));
            assert!((back / hz - 1.0).abs() < 1e-5, "{hz}: {back}");
        }
        for (hz, text) in [
            (SAT_FREQ_OFF, "OFF"),
            (200.0, "200 Hz"),
            (999.7, "1.00 kHz"),
            (1250.0, "1.25 kHz"),
        ] {
            assert_eq!(format_sat_freq(hz), text);
            let back = parse_sat_freq(text).unwrap();
            assert!((back - hz).abs() < 0.5, "{text}: {back}");
        }
        assert_eq!(parse_sat_freq("300"), Some(300.0));
        assert_eq!(parse_sat_freq(" 1.5k "), Some(1500.0));
        assert_eq!(parse_sat_freq("loud"), None);
        assert_eq!(parse_sat_freq("inf"), None);
    }

    #[test]
    fn clip_offset_follows_push_and_balance() {
        assert_eq!(clip_offset_db(14.0, 100.0), 0.0);
        assert!((clip_offset_db(14.0, 50.0) - 3.0).abs() < 1e-5);
        assert!((clip_offset_db(4.0, 50.0) - 2.0).abs() < 1e-5);
        assert_eq!(clip_offset_db(30.0, 0.0), MAX_CLIP_OFFSET_DB);
        assert_eq!(clip_offset_db(0.0, 0.0), 0.0);
        assert_eq!(clip_offset_db(-3.0, 50.0), 0.0);
        assert_eq!(clip_offset_db(f32::NAN, 50.0), 0.0);
        assert_eq!(clip_offset_db(10.0, 150.0), 0.0);
    }

    /// An old EVEN/ODD loads with the curve it had, at every Drive.
    #[test]
    fn legacy_even_odd_keeps_the_curve() {
        use crate::saturation::curve::{Curve, drive_thd, g_for_thd};
        for drive in [0.5_f32, 7.0, 9.0, 13.444, 30.0, 45.0, 60.0, 100.0] {
            for eo in (0..=100).step_by(5) {
                let t = 0.577 * f64::from(eo) / 100.0;
                let old = Curve::new(g_for_thd(drive_thd(f64::from(drive)), t), t);
                let new = legacy_even_odd(drive, eo as f32);
                assert!((0.0..=100.0).contains(&new), "{drive} {eo}: {new}");
                let new = Curve::from_settings(f64::from(drive), f64::from(new));
                let (mut err, mut peak) = (0.0_f64, 0.0_f64);
                for i in -50..=50 {
                    let u = f64::from(i) * 0.1;
                    err = err.max((new.h(u) - old.h(u)).abs());
                    peak = peak.max(old.h(u).abs());
                }
                // Below 0.01 dB of what the saturation adds.
                assert!(err < 1e-3 * peak, "{drive}% {eo}%: {err:e} of {peak:e}");
            }
        }
        let default = legacy_even_odd(DEFAULT_DRIVE, LEGACY_DEFAULT_EVEN_ODD);
        assert!((default - DEFAULT_EVEN_ODD).abs() < 1e-3, "{default}");
        assert_eq!(legacy_even_odd(0.0, 50.0), default);
        assert!(legacy_even_odd(f32::NAN, 50.0).is_finite());
    }

    /// The offset before #29.
    fn old_offset(push_db: f32, balance: f32) -> f32 {
        ((1.0 - balance / 100.0) * push_db).min(MAX_CLIP_OFFSET_DB)
    }

    /// No dead zone (#29): at Push 6, 14 and 24 dB every step of BALANCE moves the threshold
    /// by the same amount, over the full 6 dB.
    #[test]
    fn balance_has_no_dead_zone() {
        for push in [6.0, 14.0, 24.0] {
            assert_eq!(clip_offset_db(push, 0.0), MAX_CLIP_OFFSET_DB);
            for b in (0..100).step_by(5) {
                let b = b as f32;
                let step = clip_offset_db(push, b) - clip_offset_db(push, b + 5.0);
                assert!((step - 0.3).abs() < 1e-4, "Push {push}, {b}%: {step} dB");
            }
        }
    }

    #[test]
    fn balance_applies_only_with_clipper_and_limiter() {
        let p = EngineParams {
            push_db: 14.0,
            balance: 40.0,
            ..EngineParams::default()
        };
        assert_eq!(p.applied_clip_offset_db(), clip_offset_db(14.0, 40.0));
        assert!(p.applied_clip_offset_db() > 3.0);
        for (clip_on, lim_on, want) in [
            (true, false, clip_alone_offset_db(p.true_peak)),
            (false, true, 0.0),
            (false, false, 0.0),
        ] {
            for balance in [0.0, 40.0, 100.0] {
                let q = EngineParams {
                    clip_on,
                    lim_on,
                    balance,
                    ..p
                };
                assert_eq!(q.applied_clip_offset_db(), want, "{clip_on} {lim_on}");
            }
        }
        assert!(p.true_peak);
        assert!((clip_alone_offset_db(true) + 0.2).abs() < 1e-6);
        assert!((clip_alone_offset_db(false) + 0.1).abs() < 1e-6);
        // Saturation has nothing to do with it.
        let q = EngineParams { sat_on: false, ..p };
        assert_eq!(q.applied_clip_offset_db(), p.applied_clip_offset_db());
    }

    #[test]
    fn legacy_balance_keeps_the_offset() {
        for push in [0.0, 0.1, 3.0, 6.0, 6.1, 10.0, 14.0, 20.0, 24.0] {
            for b in 0..=100 {
                let old = b as f32;
                let new = legacy_balance(push, old);
                assert!((0.0..=100.0).contains(&new), "Push {push}, {old}%: {new}");
                let (was, is) = (old_offset(push, old), clip_offset_db(push, new));
                assert!((was - is).abs() < 1e-4, "Push {push}, {old}%: {was} {is}");
            }
        }
        // The defaults and factory presets keep their offsets.
        let old = legacy_balance(14.0, LEGACY_DEFAULT_BALANCE);
        assert!((old - DEFAULT_BALANCE).abs() < 0.01, "{old}");
    }
}
