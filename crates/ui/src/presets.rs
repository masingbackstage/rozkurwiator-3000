//! Factory presets (compiled in) and user presets (JSON files in the user data directory).
//!
//! Preset files store plain values (dB, %, ms; toggles 0/1, choices by index) keyed by the
//! stable parameter IDs, so they stay readable and survive range changes. Parameters missing
//! from a file load at their defaults; older files are brought up to date (see
//! [`PRESET_FORMAT`]). File IO happens only on the GUI thread.

use std::collections::BTreeMap;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use rozkurwiator_dsp::params::{LEGACY_DEFAULT_BALANCE, LEGACY_DEFAULT_EVEN_ODD};
use serde::{Deserialize, Serialize};

use crate::spec::ParamId;
use crate::state::{DEFAULT_TARGET_LUFS, Legacy, Snapshot};

/// Version written into preset files. 2 added BALANCE (#15) and dropped the module switches
/// (#9). 3 has the larger DRIVE range (#30) and the clip mode (#27). 4 added FREQ (#34)
/// and has the BALANCE scale of #29 and the EVEN/ODD scale of #32.
/// Older files are brought up to date when they load.
pub const PRESET_FORMAT: u32 = 4;

/// A preset: a name, a target loudness and plain parameter values.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Preset {
    /// Display name.
    pub name: String,
    /// File format version.
    #[serde(default = "format_version")]
    pub format: u32,
    /// Target loudness, LUFS.
    #[serde(default = "default_target")]
    pub target_lufs: f32,
    /// Plain values by parameter ID. Missing parameters use their defaults.
    #[serde(default)]
    pub params: BTreeMap<String, f32>,
    /// True for presets loaded from the user directory. Not stored in the file.
    #[serde(skip)]
    pub user: bool,
}

fn format_version() -> u32 {
    PRESET_FORMAT
}

fn default_target() -> f32 {
    DEFAULT_TARGET_LUFS
}

impl Preset {
    fn factory(preset: &rozkurwiator_dsp::presets::FactoryPreset) -> Self {
        Self {
            name: preset.name.to_owned(),
            format: PRESET_FORMAT,
            target_lufs: preset.target_lufs,
            params: preset
                .values
                .iter()
                .map(|&(key, plain)| (key.to_owned(), plain))
                .collect(),
            user: false,
        }
    }

    /// Builds a preset holding every snapshot parameter of `snapshot`.
    pub fn from_snapshot(name: &str, snapshot: &Snapshot) -> Self {
        Self {
            name: name.to_owned(),
            format: PRESET_FORMAT,
            target_lufs: snapshot.target_lufs,
            params: ParamId::ALL
                .into_iter()
                .filter(|id| id.in_snapshot())
                .map(|id| (id.key().to_owned(), id.unnormalize(snapshot.get(id))))
                .collect(),
            user: true,
        }
    }

    /// The full setting this preset loads: defaults, then the preset's values. `base` supplies
    /// the parameters outside snapshots (monitoring switches), which presets never change.
    pub fn snapshot(&self, base: &Snapshot) -> Snapshot {
        let mut snapshot = *base;
        let defaults = Snapshot::default();
        for id in ParamId::ALL.into_iter().filter(|id| id.in_snapshot()) {
            snapshot.set(id, defaults.get(id));
        }
        if self.format < 4 {
            // A value missing from an old file meant the default of its time (EVEN/ODD was 20%
            // before format 2).
            let even_odd = if self.format < 2 {
                20.0
            } else {
                LEGACY_DEFAULT_EVEN_ODD
            };
            for (id, old) in [
                (ParamId::Balance, LEGACY_DEFAULT_BALANCE),
                (ParamId::SatChar, even_odd),
            ] {
                snapshot.set(id, id.normalize(old));
            }
        }
        for (key, &plain) in &self.params {
            if let Some(id) = ParamId::from_key(key).filter(|id| id.in_snapshot())
                && plain.is_finite()
            {
                snapshot.set(id, id.normalize(plain));
            }
        }
        // A DRIVE missing from a file before format 3 meant the old default, 30%: rescaled too.
        snapshot.apply_legacy(Legacy {
            before_balance: self.format < 2 && !self.params.contains_key(ParamId::Balance.key()),
            sat_off: self.format < 2 && self.params.get("sat_on") == Some(&0.0),
            old_drive: self.format < 3,
            old_balance: self.format < 4,
            old_even_odd: self.format < 4,
        });
        snapshot.target_lufs = if self.target_lufs.is_finite() {
            self.target_lufs
        } else {
            DEFAULT_TARGET_LUFS
        };
        snapshot
    }

    /// Pretty-printed JSON.
    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).expect("a preset always serializes")
    }

    /// Parses a preset file.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// The factory presets from the mockup, in display order. The table lives in
/// [`rozkurwiator_dsp::presets::FACTORY`] so the CLI renders with the same settings.
pub fn factory_presets() -> Vec<Preset> {
    rozkurwiator_dsp::presets::FACTORY
        .iter()
        .map(Preset::factory)
        .collect()
}

/// Default user preset directory: `<data dir>/Rozkurwiator 3000/presets`, e.g.
/// `~/.local/share/rozkurwiator3000/presets` on Linux and
/// `%APPDATA%\masingbackstage\Rozkurwiator 3000\data\presets` on Windows.
pub fn default_user_dir() -> Option<PathBuf> {
    directories::ProjectDirs::from("com.github", "masingbackstage", "Rozkurwiator 3000")
        .map(|dirs| dirs.data_dir().join("presets"))
}

/// Factory presets followed by the user presets found on disk.
#[derive(Debug, Clone)]
pub struct PresetStore {
    dir: Option<PathBuf>,
    presets: Vec<Preset>,
}

impl PresetStore {
    /// Factory presets plus the user presets in `dir` (if any). Unreadable files are skipped.
    pub fn new(dir: Option<PathBuf>) -> Self {
        let mut store = Self {
            dir,
            presets: Vec::new(),
        };
        store.reload();
        store
    }

    /// Rescans the user directory.
    pub fn reload(&mut self) {
        self.presets = factory_presets();
        let Some(dir) = &self.dir else { return };
        let Ok(entries) = fs::read_dir(dir) else {
            return;
        };
        let mut user: Vec<Preset> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "json"))
            .filter_map(|p| fs::read_to_string(p).ok())
            .filter_map(|json| Preset::from_json(&json).ok())
            .map(|mut p| {
                p.user = true;
                p
            })
            .collect();
        user.sort_by_key(|a| natural_key(&a.name));
        self.presets.extend(user);
    }

    /// All presets, factory first.
    pub fn presets(&self) -> &[Preset] {
        &self.presets
    }

    /// Index of the preset called `name`.
    pub fn position(&self, name: &str) -> Option<usize> {
        self.presets.iter().position(|p| p.name == name)
    }

    /// The user preset directory.
    pub fn dir(&self) -> Option<&Path> {
        self.dir.as_deref()
    }

    /// First free `User N` name, as in the mockup.
    pub fn next_user_name(&self) -> String {
        (1..)
            .map(|n| format!("User {n}"))
            .find(|name| self.position(name).is_none())
            .expect("unbounded range")
    }

    /// Saves `snapshot` as a new user preset and returns its name.
    pub fn save_user(&mut self, snapshot: &Snapshot) -> io::Result<String> {
        let dir = self
            .dir
            .clone()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no user data directory"))?;
        fs::create_dir_all(&dir)?;
        let name = self.next_user_name();
        let preset = Preset::from_snapshot(&name, snapshot);
        fs::write(dir.join(file_name(&name)), preset.to_json())?;
        self.reload();
        Ok(name)
    }
}

/// File name for a preset name: ASCII letters, digits, `-` and `_`, spaces become `_`.
pub fn file_name(name: &str) -> String {
    let stem: String = name
        .chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' => c,
            _ => '_',
        })
        .collect();
    format!("{stem}.json")
}

/// Sort key that orders `User 2` before `User 10`.
fn natural_key(name: &str) -> (String, u64) {
    let digits: String = name
        .chars()
        .rev()
        .take_while(char::is_ascii_digit)
        .collect();
    let stem = name[..name.len() - digits.len()].to_owned();
    let number = digits
        .chars()
        .rev()
        .collect::<String>()
        .parse()
        .unwrap_or(0);
    (stem, number)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "rk3k-presets-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = fs::remove_dir_all(&dir);
        dir
    }

    #[test]
    fn factory_presets_match_the_mockup() {
        let presets = factory_presets();
        let names: Vec<&str> = presets.iter().map(|p| p.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "Default -4 LUFS",
                "Club smash -3",
                "Transparent -6",
                "Warm tape -5",
                "Streaming -9",
                "Init"
            ]
        );
        let base = Snapshot::default();
        assert!(presets[0].snapshot(&base).same_setting(&base));

        let club = presets[1].snapshot(&base);
        assert_eq!(ParamId::Push.unnormalize(club.get(ParamId::Push)), 17.0);
        assert!((ParamId::LimRel.unnormalize(club.get(ParamId::LimRel)) - 60.0).abs() < 1e-3);
        assert_eq!(club.target_lufs, -3.0);
        // Untouched parameters are at their defaults.
        assert_eq!(
            club.get(ParamId::SatMix),
            ParamId::SatMix.default_normalized()
        );

        let streaming = presets[4].snapshot(&base);
        assert_eq!(
            ParamId::Ceiling.unnormalize(streaming.get(ParamId::Ceiling)),
            -1.0
        );
    }

    #[test]
    fn loading_resets_to_defaults_but_keeps_monitoring() {
        let mut live = Snapshot::default();
        live.set(ParamId::SatMix, 0.1);
        live.set(ParamId::Delta, 1.0);
        let loaded = factory_presets()[0].snapshot(&live);
        assert_eq!(loaded.get(ParamId::SatMix), 1.0);
        assert_eq!(loaded.get(ParamId::Delta), 1.0);
    }

    #[test]
    fn json_round_trip() {
        let mut s = Snapshot::default();
        s.set(ParamId::Push, ParamId::Push.normalize(9.5));
        s.set(ParamId::Dither, ParamId::Dither.normalize(3.0));
        s.set(ParamId::LimRel, ParamId::LimRel.normalize(200.0));
        s.target_lufs = -11.0;
        let preset = Preset::from_snapshot("User 1", &s);
        let json = preset.to_json();
        assert!(json.contains("\"push\": 9.5"), "{json}");
        assert!(!json.contains("delta"));
        let back = Preset::from_json(&json).unwrap();
        assert_eq!(back.name, "User 1");
        let t = back.snapshot(&Snapshot::default());
        for id in ParamId::ALL {
            assert!((t.get(id) - s.get(id)).abs() < 1e-5, "{id:?}");
        }
        assert_eq!(t.target_lufs, -11.0);
    }

    /// A version 1 user preset (before BALANCE, with the module switches) loads as it
    /// sounded: BALANCE 100 % and, with saturation off, drive 0. A current file missing
    /// BALANCE gets the default.
    #[test]
    fn old_user_preset_loads_with_balance_100() {
        let mut live = Snapshot::default();
        live.set(ParamId::Balance, ParamId::Balance.normalize(40.0));
        let old = Preset::from_json(
            r#"{"name":"old","format":1,"params":{"push":12,"sat_on":0,"sat_amt":30,"clip_on":1}}"#,
        )
        .unwrap();
        let s = old.snapshot(&live);
        assert_eq!(ParamId::Balance.unnormalize(s.get(ParamId::Balance)), 100.0);
        assert_eq!(ParamId::SatAmt.unnormalize(s.get(ParamId::SatAmt)), 0.0);

        let new = Preset::from_json(r#"{"name":"new","format":2,"params":{"push":12}}"#).unwrap();
        let s = new.snapshot(&live);
        // 0.84 dB, the offset of the old default 93% at Push 12.
        let balance = ParamId::Balance.unnormalize(s.get(ParamId::Balance));
        assert!((balance - 86.0).abs() < 1e-3, "{balance}");
        assert!((ParamId::SatAmt.unnormalize(s.get(ParamId::SatAmt)) - 13.444).abs() < 1e-2);

        let new =
            Preset::from_json(r#"{"name":"new","format":3,"params":{"sat_amt":30}}"#).unwrap();
        let s = new.snapshot(&live);
        assert!((ParamId::SatAmt.unnormalize(s.get(ParamId::SatAmt)) - 30.0).abs() < 1e-3);
    }

    /// A user preset saved before #29 keeps the clipper offset it had at its Push; saved
    /// again, it is a current preset.
    #[test]
    fn old_user_preset_keeps_its_clipper_offset() {
        for format in [1, 2, 3] {
            for (params, new) in [
                (r#""push":0,"balance":40"#, 40.0),
                (r#""push":14,"balance":93"#, 83.67),
                (r#""push":10,"balance":80"#, 66.67),
                (r#""push":24,"balance":50"#, 0.0),
                (r#""push":24"#, if format == 1 { 100.0 } else { 72.0 }),
                (r#""push":0"#, if format == 1 { 100.0 } else { 93.0 }),
                ("", if format == 1 { 100.0 } else { 83.67 }),
            ] {
                let json = format!(r#"{{"name":"x","format":{format},"params":{{{params}}}}}"#);
                let s = Preset::from_json(&json)
                    .unwrap()
                    .snapshot(&Snapshot::default());
                let got = ParamId::Balance.unnormalize(s.get(ParamId::Balance));
                assert!((got - new).abs() < 0.01, "{json}: {got}%");
                let again = Preset::from_snapshot("y", &s).snapshot(&Snapshot::default());
                assert!((again.get(ParamId::Balance) - s.get(ParamId::Balance)).abs() < 1e-6);
            }
        }
    }

    /// A user preset saved before #32 keeps its saturation curve; missing values mean the
    /// defaults of its time (DRIVE 30%, EVEN/ODD 20% in format 1 and 50% later).
    #[test]
    fn old_user_preset_keeps_its_even_odd() {
        use rozkurwiator_dsp::params::{legacy_drive, legacy_even_odd};
        for format in [1, 2, 3] {
            let default = if format == 1 { 20.0 } else { 50.0 };
            for (params, drive, old) in [
                (r#""sat_amt":60,"sat_char":80"#, 60.0, 80.0),
                (r#""sat_amt":60"#, 60.0, default),
                (r#""sat_char":20"#, 30.0, 20.0),
                ("", 30.0, default),
                (r#""sat_amt":0,"sat_char":20"#, 0.0, 20.0),
            ] {
                let json = format!(r#"{{"name":"x","format":{format},"params":{{{params}}}}}"#);
                let s = Preset::from_json(&json)
                    .unwrap()
                    .snapshot(&Snapshot::default());
                let drive = if format < 3 {
                    legacy_drive(drive)
                } else {
                    drive
                };
                let want = legacy_even_odd(drive, old);
                let got = ParamId::SatChar.unnormalize(s.get(ParamId::SatChar));
                assert!((got - want).abs() < 1e-3, "{json}: {got}% {want}%");
                let again = Preset::from_snapshot("y", &s).snapshot(&Snapshot::default());
                assert!((again.get(ParamId::SatChar) - s.get(ParamId::SatChar)).abs() < 1e-6);
            }
        }
        let new =
            Preset::from_json(r#"{"name":"x","format":4,"params":{"sat_char":50,"balance":50}}"#)
                .unwrap()
                .snapshot(&Snapshot::default());
        assert_eq!(
            ParamId::SatChar.unnormalize(new.get(ParamId::SatChar)),
            50.0
        );
        assert_eq!(
            ParamId::Balance.unnormalize(new.get(ParamId::Balance)),
            50.0
        );
    }

    #[test]
    fn json_tolerates_missing_and_unknown_fields() {
        let p = Preset::from_json(r#"{"name":"x","params":{"push":30,"what":1}}"#).unwrap();
        assert_eq!(p.target_lufs, DEFAULT_TARGET_LUFS);
        let s = p.snapshot(&Snapshot::default());
        assert_eq!(s.get(ParamId::Push), 1.0); // clamped to the range
        assert!(Preset::from_json("not json").is_err());
    }

    #[test]
    fn user_presets_save_and_reload() {
        let dir = temp_dir("save");
        let mut store = PresetStore::new(Some(dir.clone()));
        assert_eq!(store.presets().len(), 6);
        assert_eq!(store.next_user_name(), "User 1");

        let mut s = Snapshot::default();
        s.set(ParamId::SatAmt, 0.9);
        assert_eq!(store.save_user(&s).unwrap(), "User 1");
        assert_eq!(store.save_user(&s).unwrap(), "User 2");
        fs::write(dir.join("broken.json"), "{").unwrap();

        let reloaded = PresetStore::new(Some(dir.clone()));
        let names: Vec<&str> = reloaded.presets()[6..]
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(names, ["User 1", "User 2"]);
        assert!(reloaded.presets()[6].user);
        let loaded = reloaded.presets()[6].snapshot(&Snapshot::default());
        assert!((loaded.get(ParamId::SatAmt) - 0.9).abs() < 1e-6);
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn saving_without_directory_fails_cleanly() {
        let mut store = PresetStore::new(None);
        assert!(store.save_user(&Snapshot::default()).is_err());
        assert_eq!(store.presets().len(), 6);
    }

    #[test]
    fn file_names_and_sorting() {
        assert_eq!(file_name("User 1"), "User_1.json");
        assert_eq!(file_name("../evil"), "___evil.json");
        assert!(natural_key("User 2") < natural_key("User 10"));
    }
}
