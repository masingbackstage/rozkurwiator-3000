//! Factory presets and plain-value access to [`EngineParams`] by parameter ID.
//!
//! The editor (`crates/ui`) and the CLI share this table. Values are plain, keyed by the stable
//! parameter IDs of the plugin (`push`, `sat_amt`, ...): dB, %, ms, toggles 0/1, choices by
//! index, `sat_freq` in Hz with 0 for OFF (oversampling 1x/2x/4x/8x, dither Off/24-bit/16-bit TPDF/16-bit shaped). Parameters a
//! preset does not list load at their defaults.

use crate::params::{
    ClipMode, Compare, DeltaSolo, DitherMode, EngineParams, LEGACY_DEFAULT_PUSH_DB, Oversampling,
};

/// A compiled-in preset.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FactoryPreset {
    /// Display name.
    pub name: &'static str,
    /// Target loudness for Learn, LUFS.
    pub target_lufs: f32,
    /// Plain values by parameter ID.
    pub values: &'static [(&'static str, f32)],
}

impl FactoryPreset {
    /// Default parameters with this preset's values applied.
    pub fn params(&self) -> EngineParams {
        let mut p = EngineParams::default();
        for &(key, value) in self.values {
            p.set_plain(key, value);
        }
        p
    }
}

/// The factory presets from the mockup, in display order. DETAIL is at its default
/// where 100% would make a master brighter (#28); Transparent and Streaming clip so little that
/// they are flattest at 100%, and Init (0%) is an ordinary clipper.
///
/// Default is a new instance: Push 0 dB, no added gain (#55). Loud -4 LUFS is the starting
/// point that was the default before, Push +14 dB.
pub const FACTORY: &[FactoryPreset] = &[
    FactoryPreset {
        name: "Default",
        target_lufs: -4.0,
        values: &[],
    },
    FactoryPreset {
        name: "Loud -4 LUFS",
        target_lufs: -4.0,
        values: &[("push", LEGACY_DEFAULT_PUSH_DB)],
    },
    FactoryPreset {
        name: "Club smash -3",
        target_lufs: -3.0,
        values: &[
            ("push", 17.0),
            ("balance", 100.0),
            ("sat_amt", 45.0),
            ("sat_char", 90.092),
            ("clip_shape", 90.0),
            ("lim_rel", 60.0),
        ],
    },
    FactoryPreset {
        name: "Transparent -6",
        target_lufs: -6.0,
        values: &[
            ("push", 10.0),
            ("balance", 66.67),
            ("sat_amt", 7.0),
            ("sat_char", 99.79),
            ("clip_shape", 55.0),
            ("clip_detail", 100.0),
            ("lim_rel", 120.0),
        ],
    },
    FactoryPreset {
        name: "Warm tape -5",
        target_lufs: -5.0,
        values: &[
            ("push", 12.0),
            ("balance", 86.0),
            ("sat_amt", 60.0),
            ("sat_char", 98.306),
            ("clip_shape", 50.0),
            ("clip_sym", 30.0),
            ("lim_rel", 100.0),
        ],
    },
    FactoryPreset {
        name: "Streaming -9",
        target_lufs: -9.0,
        values: &[
            ("push", 6.0),
            ("balance", 85.0),
            ("sat_amt", 9.0),
            ("sat_char", 99.484),
            ("clip_shape", 40.0),
            ("clip_detail", 100.0),
            ("lim_rel", 150.0),
            ("ceiling", -1.0),
        ],
    },
    FactoryPreset {
        name: "Init",
        target_lufs: -4.0,
        values: &[
            ("push", 0.0),
            ("sat_amt", 0.0),
            ("clip_shape", 100.0),
            ("clip_detail", 0.0),
        ],
    },
];

/// Factory presets that were renamed, old name first. Sessions and scripts may still hold the
/// old name.
pub const RENAMED: &[(&str, &str)] = &[
    // #55: the default no longer pushes; its old setting has a name of its own.
    ("Default -4 LUFS", "Loud -4 LUFS"),
];

/// The current name of a factory preset that was renamed ([`RENAMED`]), else `name`.
pub fn current_name(name: &str) -> &str {
    RENAMED
        .iter()
        .find(|(old, _)| *old == name)
        .map_or(name, |&(_, new)| new)
}

/// Finds a factory preset by name: exact match first (old names of renamed presets count),
/// then case-insensitive prefix.
pub fn find(name: &str) -> Option<&'static FactoryPreset> {
    let name = current_name(name);
    let lower = name.to_lowercase();
    FACTORY.iter().find(|p| p.name == name).or_else(|| {
        FACTORY
            .iter()
            .find(|p| p.name.to_lowercase().starts_with(&lower))
    })
}

impl EngineParams {
    /// Sets one parameter from its plain value. Returns `false` for an unknown key (including
    /// the retired module switches `sat_on`, `clip_on` and `lim_on`). Toggles are on at
    /// `≥ 0.5`; choices take the index.
    pub fn set_plain(&mut self, key: &str, value: f32) -> bool {
        let on = value >= 0.5;
        let index = value.round().max(0.0) as usize;
        match key {
            "push" => self.push_db = value,
            "ceiling" => self.ceiling_db = value,
            "out_trim" => self.out_trim_db = value,
            "sat_amt" => self.sat_amount = value,
            "sat_char" => self.sat_character = value,
            "sat_mix" => self.sat_mix = value,
            "sat_freq" => self.sat_freq_hz = value,
            "clip_shape" => self.clip_shape = value,
            "clip_detail" => self.clip_detail = value,
            "clip_sym" => self.clip_symmetry = value,
            "clip_mode" => self.clip_mode = ClipMode::from_index(index),
            "clip_speed" => self.clip_speed = value,
            "attack" => self.attack = value,
            "balance" => self.balance = value,
            "lim_look" => self.lim_lookahead_ms = value,
            "lim_rel" => self.lim_release_ms = value,
            "auto_rel" => self.auto_release = on,
            "lim_link" => self.lim_link = value,
            "true_peak" => self.true_peak = on,
            "oversampling" => {
                self.oversampling = [
                    Oversampling::X1,
                    Oversampling::X2,
                    Oversampling::X4,
                    Oversampling::X8,
                ][index.min(3)]
            }
            "offline16" => self.offline16 = on,
            "dither" => {
                self.dither = [
                    DitherMode::Off,
                    DitherMode::Tpdf24,
                    DitherMode::Tpdf16,
                    DitherMode::Shaped16,
                ][index.min(3)]
            }
            "delta" => self.delta = on,
            "delta_solo" => self.delta_solo = DeltaSolo::from_index(index),
            "compare" => self.compare = Compare::from_index(index),
            "bypass" => self.bypass = on,
            _ => return false,
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every factory preset keeps the clipper offset it had before #29. Default has Push 0 dB
    /// since #55, so its clipper sits at the ceiling; Loud -4 LUFS keeps the old 0.98 dB.
    #[test]
    fn presets_keep_their_clipper_offset() {
        let offsets = [0.0, 0.98, 0.0, 2.0, 0.84, 0.9, 0.0];
        assert_eq!(offsets.len(), FACTORY.len());
        for (preset, want) in FACTORY.iter().zip(offsets) {
            let p = preset.params();
            let offset = crate::params::clip_offset_db(p.push_db, p.balance);
            assert!((offset - want).abs() < 1e-3, "{}: {offset}", preset.name);
        }
    }

    /// Every factory preset keeps the saturation curve it had before #32.
    #[test]
    fn presets_keep_their_saturation() {
        use crate::params::legacy_even_odd;
        use crate::saturation::SaturationParams;
        let old = [50.0, 50.0, 40.0, 60.0, 80.0, 50.0, 50.0];
        assert_eq!(old.len(), FACTORY.len());
        for (preset, old) in FACTORY.iter().zip(old) {
            let p = SaturationParams::from(&preset.params());
            let want = SaturationParams {
                even_odd: legacy_even_odd(p.drive, old),
                ..p
            };
            let (is, was) = (p.curve(), want.curve());
            let mut peak = 0.0_f64;
            let mut err = 0.0_f64;
            for i in -50..=50 {
                let u = f64::from(i) * 0.1;
                peak = peak.max(was.h(u).abs());
                err = err.max((is.h(u) - was.h(u)).abs());
            }
            // Below 0.1 dB of what the saturation adds.
            assert!(err <= 0.01 * peak, "{}: {err} of {peak}", preset.name);
        }
    }

    #[test]
    fn presets_apply() {
        let p = find("club").unwrap().params();
        assert_eq!(p.push_db, 17.0);
        assert_eq!(p.clip_shape, 90.0);
        assert_eq!(find("Default").unwrap().params(), EngineParams::default());
        assert_eq!(EngineParams::default().push_db, 0.0);
        // The old default (#55) keeps its sound under a new name, and the old name finds it.
        let loud = find("Loud -4 LUFS").unwrap();
        assert_eq!(
            loud.params(),
            EngineParams {
                push_db: 14.0,
                ..EngineParams::default()
            }
        );
        assert_eq!(find("Default -4 LUFS"), Some(loud));
        assert_eq!(find("loud"), Some(loud));
        let mut q = EngineParams::default();
        assert!(q.set_plain("oversampling", 1.0));
        assert_eq!(q.oversampling, Oversampling::X2);
        assert!(q.set_plain("dither", 3.0));
        assert_eq!(q.dither, DitherMode::Shaped16);
        assert!(!q.set_plain("nope", 1.0));
        // Retired module switches (#9) are unknown keys: the chain always runs.
        assert!(!q.set_plain("lim_on", 0.0));
        assert!(q.lim_on);
    }
}
