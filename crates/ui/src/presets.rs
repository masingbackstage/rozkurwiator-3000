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

use rozkurwiator_dsp::params::{
    LEGACY_DEFAULT_BALANCE, LEGACY_DEFAULT_DETAIL, LEGACY_DEFAULT_EVEN_ODD, LEGACY_DEFAULT_PUSH_DB,
};
use serde::{Deserialize, Serialize};

use crate::spec::ParamId;
use crate::state::{DEFAULT_TARGET_LUFS, Legacy, Snapshot};

/// Version written into preset files. 2 added BALANCE (#15) and dropped the module switches
/// (#9). 3 has the larger DRIVE range (#30) and the clip mode (#27). 4 added FREQ (#34)
/// and has the BALANCE scale of #29 and the EVEN/ODD scale of #32. 5 has the lower default DETAIL (#28).
/// 6 has the default Push of 0 dB (#55). Older files are brought up to date when they load.
pub const PRESET_FORMAT: u32 = 6;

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
    /// The file a user preset was loaded from.
    #[serde(skip)]
    path: Option<PathBuf>,
}

/// Longest name a user can give a preset, characters (the header has room for it).
pub const MAX_NAME_LEN: usize = 24;

/// Reduces typed text to what a preset name can hold: the characters of the pixel font that
/// are safe everywhere (printable ASCII; accented Polish letters lose the accent), at most
/// [`MAX_NAME_LEN`] of them, no leading spaces.
pub fn clean_name(text: &str) -> String {
    text.chars()
        .filter_map(|c| {
            Some(match c {
                ' '..='~' => c,
                'ą' => 'a',
                'ć' => 'c',
                'ę' => 'e',
                'ł' => 'l',
                'ń' => 'n',
                'ó' => 'o',
                'ś' => 's',
                'ź' | 'ż' => 'z',
                'Ą' => 'A',
                'Ć' => 'C',
                'Ę' => 'E',
                'Ł' => 'L',
                'Ń' => 'N',
                'Ó' => 'O',
                'Ś' => 'S',
                'Ź' | 'Ż' => 'Z',
                _ => return None,
            })
        })
        .skip_while(|c| *c == ' ')
        .take(MAX_NAME_LEN)
        .collect()
}

/// What saving under a name would do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NameCheck {
    /// Nothing typed.
    Empty,
    /// A factory preset has this name.
    Factory,
    /// The user preset at this index has this name (upper and lower case count as equal,
    /// because the pixel font shows them alike).
    User(usize),
    /// The name is free.
    Free,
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
            path: None,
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
            path: None,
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
        if self.format < 6 {
            // Push was always saved; a file without it meant the default of its time.
            snapshot.set(
                ParamId::Push,
                ParamId::Push.normalize(LEGACY_DEFAULT_PUSH_DB),
            );
        }
        if self.format < 5 {
            let detail = ParamId::ClipDetail.normalize(LEGACY_DEFAULT_DETAIL);
            snapshot.set(ParamId::ClipDetail, detail);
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
            .filter_map(|path| {
                let mut p = Preset::from_json(&fs::read_to_string(&path).ok()?).ok()?;
                p.user = true;
                p.path = Some(path);
                Some(p)
            })
            .collect();
        user.sort_by_key(|a| natural_key(&a.name));
        self.presets.extend(user);
    }

    /// All presets, factory first.
    pub fn presets(&self) -> &[Preset] {
        &self.presets
    }

    /// Index of the preset called `name`. A session may hold the old name of a renamed factory
    /// preset; an exact name wins over that.
    pub fn position(&self, name: &str) -> Option<usize> {
        let exact = |name: &str| self.presets.iter().position(|p| p.name == name);
        exact(name).or_else(|| exact(rozkurwiator_dsp::presets::current_name(name)))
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

    /// Whether `name` (surrounding spaces do not count) can be saved.
    pub fn check_name(&self, name: &str) -> NameCheck {
        let name = clean_name(name);
        let name = name.trim();
        if name.is_empty() {
            return NameCheck::Empty;
        }
        // An old factory name stays reserved: sessions still use it for the factory preset.
        if rozkurwiator_dsp::presets::RENAMED
            .iter()
            .any(|(old, _)| old.eq_ignore_ascii_case(name))
        {
            return NameCheck::Factory;
        }
        match self
            .presets
            .iter()
            .position(|p| p.name.eq_ignore_ascii_case(name))
        {
            Some(i) if self.presets[i].user => NameCheck::User(i),
            Some(_) => NameCheck::Factory,
            None => NameCheck::Free,
        }
    }

    /// Saves `snapshot` as the user preset `name` and returns the name. A user preset of that
    /// name is replaced only if `replace` is set, else the error is
    /// [`io::ErrorKind::AlreadyExists`]: another plugin window may have saved it meanwhile.
    pub fn save_user(
        &mut self,
        name: &str,
        snapshot: &Snapshot,
        replace: bool,
    ) -> io::Result<String> {
        self.reload();
        let name = clean_name(name).trim().to_owned();
        let path = match self.check_name(&name) {
            NameCheck::Empty => return Err(invalid("the name is empty")),
            NameCheck::Factory => return Err(invalid("a factory preset has this name")),
            NameCheck::User(_) if !replace => return Err(taken()),
            NameCheck::User(i) => self.presets[i].path.clone(),
            NameCheck::Free => None,
        };
        let path = match path {
            Some(path) => path,
            None => self.free_path(&name)?,
        };
        write_file(&path, &Preset::from_snapshot(&name, snapshot).to_json())?;
        self.reload();
        Ok(name)
    }

    /// Renames the user preset `from` and returns its new name. Its settings do not change.
    pub fn rename_user(&mut self, from: &str, to: &str) -> io::Result<String> {
        self.reload();
        let to = clean_name(to).trim().to_owned();
        let index = self
            .position(from)
            .filter(|&i| self.presets[i].user)
            .ok_or_else(|| invalid("not a user preset"))?;
        match self.check_name(&to) {
            NameCheck::Empty => return Err(invalid("the name is empty")),
            NameCheck::Factory => return Err(invalid("a factory preset has this name")),
            NameCheck::User(i) if i != index => {
                return Err(taken());
            }
            NameCheck::User(_) | NameCheck::Free => {}
        }
        let mut preset = self.presets[index].clone();
        let old = preset
            .path
            .clone()
            .ok_or_else(|| invalid("the preset has no file"))?;
        preset.name.clone_from(&to);
        // The file name follows, unless it would stay the same. Write first, delete after:
        // a failure in between leaves a copy, never nothing.
        let new = if old.file_name() == Some(file_name(&to).as_ref()) {
            old.clone()
        } else {
            self.free_path(&to)?
        };
        write_file(&new, &preset.to_json())?;
        let removed = if new == old {
            Ok(())
        } else {
            fs::remove_file(&old)
        };
        self.reload();
        removed.map(|()| to)
    }

    /// A path in the user directory (created if needed) for a preset called `name` that no
    /// file has yet: different names can map to the same file name.
    fn free_path(&self, name: &str) -> io::Result<PathBuf> {
        let dir = self
            .dir
            .as_ref()
            .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no user data directory"))?;
        fs::create_dir_all(dir)?;
        let first = dir.join(file_name(name));
        if !first.exists() {
            return Ok(first);
        }
        Ok((2..)
            .map(|n| dir.join(file_name(&format!("{name}-{n}"))))
            .find(|p| !p.exists())
            .expect("unbounded range"))
    }
}

/// Error for a name another user preset has.
fn taken() -> io::Error {
    io::Error::new(io::ErrorKind::AlreadyExists, "another preset has this name")
}

fn invalid(why: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, why)
}

/// Replaces `path` in one step, so a full disk or a crash cannot leave half a preset.
fn write_file(path: &Path, text: &str) -> io::Result<()> {
    let tmp = path.with_extension("tmp");
    fs::write(&tmp, text)
        .and_then(|()| fs::rename(&tmp, path))
        .inspect_err(|_| {
            let _ = fs::remove_file(&tmp);
        })
}

/// File name for a preset name: ASCII letters, digits, `-` and `_`, everything else becomes
/// `_`. Names Windows reserves for devices (`CON`, `COM1`) get a `_` in front.
pub fn file_name(name: &str) -> String {
    let stem: String = name
        .chars()
        .map(|c| match c {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' => c,
            _ => '_',
        })
        .collect();
    let upper = stem.to_ascii_uppercase();
    let reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.ends_with(|c: char| c.is_ascii_digit()));
    format!("{}{stem}.json", if reserved { "_" } else { "" })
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
                "Default",
                "Loud -4 LUFS",
                "Club smash -3",
                "Transparent -6",
                "Warm tape -5",
                "Streaming -9",
                "Init"
            ]
        );
        let base = Snapshot::default();
        assert!(presets[0].snapshot(&base).same_setting(&base));
        // A new instance and Default add no gain (#55); Loud keeps the old start.
        assert_eq!(ParamId::Push.unnormalize(base.get(ParamId::Push)), 0.0);
        let loud = presets[1].snapshot(&base);
        assert_eq!(ParamId::Push.unnormalize(loud.get(ParamId::Push)), 14.0);
        assert_eq!(loud.target_lufs, -4.0);
        // Default and a new instance do not Learn towards a loud master either.
        assert_eq!(presets[0].target_lufs, DEFAULT_TARGET_LUFS);
        assert_eq!(base.target_lufs, DEFAULT_TARGET_LUFS);
        assert_eq!(DEFAULT_TARGET_LUFS, -14.0);
        // A session without a preset name (before #55) and the old name mean Loud.
        let store = PresetStore::new(None);
        for name in ["", "Default -4 LUFS"] {
            assert_eq!(store.position(name), Some(1), "{name:?}");
        }
        assert_eq!(store.position("Default"), Some(0));

        let club = presets[2].snapshot(&base);
        assert_eq!(ParamId::Push.unnormalize(club.get(ParamId::Push)), 17.0);
        assert!((ParamId::LimRel.unnormalize(club.get(ParamId::LimRel)) - 60.0).abs() < 1e-3);
        assert_eq!(club.target_lufs, -3.0);
        // Untouched parameters are at their defaults.
        assert_eq!(
            club.get(ParamId::SatMix),
            ParamId::SatMix.default_normalized()
        );

        let streaming = presets[5].snapshot(&base);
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

    /// A preset without ATTACK (#45) loads with it OFF, whatever is live; one with it keeps it.
    #[test]
    fn preset_without_attack_is_off() {
        let mut live = Snapshot::default();
        live.set(ParamId::Attack, 0.5);
        let old = Preset::from_json(r#"{"name":"x","format":4,"params":{"push":10}}"#).unwrap();
        assert_eq!(old.snapshot(&live).get(ParamId::Attack), 0.0);
        let new = Preset::from_snapshot("y", &live);
        assert_eq!(new.snapshot(&Snapshot::default()).get(ParamId::Attack), 0.5);
        for p in factory_presets() {
            assert_eq!(p.snapshot(&live).get(ParamId::Attack), 0.0, "{}", p.name);
        }
    }

    /// Module bypasses (#61) are part of a preset. A file without them (every format up to 6,
    /// and the factory presets) runs every module, whatever is live, and the retired alpha
    /// switches (`clip_on` = 0) are not bypasses.
    #[test]
    fn presets_carry_the_module_bypasses() {
        let mut live = Snapshot::default();
        for id in ParamId::MODULE_BYPASSES {
            live.set(id, 1.0);
        }
        for json in [
            r#"{"name":"x","format":6,"params":{"push":10}}"#,
            r#"{"name":"x","format":1,"params":{"push":10,"clip_on":0,"lim_on":0}}"#,
        ] {
            let s = Preset::from_json(json).unwrap().snapshot(&live);
            for id in ParamId::MODULE_BYPASSES {
                assert_eq!(s.get(id), 0.0, "{json}: {id:?}");
            }
        }
        for p in factory_presets() {
            let s = p.snapshot(&live);
            assert!(ParamId::MODULE_BYPASSES.iter().all(|&id| s.get(id) == 0.0));
        }
        let mut one = Snapshot::default();
        one.set(ParamId::ClipBypass, 1.0);
        let json = Preset::from_snapshot("y", &one).to_json();
        assert!(json.contains("\"clip_bypass\": 1.0"), "{json}");
        let back = Preset::from_json(&json).unwrap().snapshot(&live);
        let on: Vec<f32> = ParamId::MODULE_BYPASSES.map(|id| back.get(id)).into();
        assert_eq!(on, [0.0, 1.0, 0.0]);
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

    /// DETAIL in a user preset from before #28 stays: a stored value, and a missing one,
    /// which meant 100%. A current preset without it gets the new default.
    #[test]
    fn old_user_preset_keeps_its_detail() {
        use rozkurwiator_dsp::params::DEFAULT_DETAIL;
        let detail = |format: u32, params: &str| {
            let json = format!(r#"{{"name":"x","format":{format},"params":{{{params}}}}}"#);
            let s = Preset::from_json(&json)
                .unwrap()
                .snapshot(&Snapshot::default());
            let again = Preset::from_snapshot("y", &s).snapshot(&Snapshot::default());
            assert!((again.get(ParamId::ClipDetail) - s.get(ParamId::ClipDetail)).abs() < 1e-6);
            ParamId::ClipDetail.unnormalize(s.get(ParamId::ClipDetail))
        };
        for format in 1..5 {
            assert_eq!(detail(format, r#""push":12"#), 100.0, "format {format}");
            assert_eq!(detail(format, r#""clip_detail":100"#), 100.0);
            assert!((detail(format, r#""clip_detail":60"#) - 60.0).abs() < 1e-4);
        }
        assert_eq!(detail(PRESET_FORMAT, r#""push":12"#), DEFAULT_DETAIL);
        assert_eq!(detail(PRESET_FORMAT, r#""clip_detail":100"#), 100.0);
    }

    /// Push in a user preset keeps its value (#55); one missing from a file before format 6
    /// meant the old default, +14 dB, and a current file without it gets 0 dB.
    #[test]
    fn user_preset_keeps_its_push() {
        let push = |format: u32, params: &str| {
            let json = format!(r#"{{"name":"x","format":{format},"params":{{{params}}}}}"#);
            let s = Preset::from_json(&json)
                .unwrap()
                .snapshot(&Snapshot::default());
            ParamId::Push.unnormalize(s.get(ParamId::Push))
        };
        for format in 1..PRESET_FORMAT {
            assert_eq!(push(format, r#""push":9.5"#), 9.5, "format {format}");
            assert_eq!(push(format, r#""sat_amt":30"#), 14.0, "format {format}");
        }
        assert_eq!(push(PRESET_FORMAT, r#""push":14"#), 14.0);
        assert_eq!(push(PRESET_FORMAT, r#""sat_amt":30"#), 0.0);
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
        assert_eq!(store.presets().len(), factory_presets().len());
        assert_eq!(store.next_user_name(), "User 1");

        let mut s = Snapshot::default();
        s.set(ParamId::SatAmt, 0.9);
        assert_eq!(store.save_user("User 1", &s, true).unwrap(), "User 1");
        assert_eq!(store.next_user_name(), "User 2");
        assert_eq!(store.save_user("User 2", &s, true).unwrap(), "User 2");
        fs::write(dir.join("broken.json"), "{").unwrap();

        let reloaded = PresetStore::new(Some(dir.clone()));
        let first_user = factory_presets().len();
        let names: Vec<&str> = reloaded.presets()[first_user..]
            .iter()
            .map(|p| p.name.as_str())
            .collect();
        assert_eq!(names, ["User 1", "User 2"]);
        assert!(reloaded.presets()[first_user].user);
        let loaded = reloaded.presets()[first_user].snapshot(&Snapshot::default());
        assert!((loaded.get(ParamId::SatAmt) - 0.9).abs() < 1e-6);
        fs::remove_dir_all(dir).unwrap();
    }

    /// Names the user typed (#49): saving, replacing, renaming, and names that map to the
    /// same file.
    #[test]
    fn user_presets_have_names() {
        let dir = temp_dir("names");
        let mut store = PresetStore::new(Some(dir.clone()));
        let with_drive = |v: f32| {
            let mut s = Snapshot::default();
            s.set(ParamId::SatAmt, v);
            s
        };
        let saved = |store: &PresetStore, name: &str| {
            let p = &store.presets()[store.position(name).unwrap()];
            p.snapshot(&Snapshot::default()).get(ParamId::SatAmt)
        };
        let files = || fs::read_dir(&dir).unwrap().count();
        let near = |a: f32, b: f32| (a - b).abs() < 1e-6;

        // Different names, same file name: both survive.
        store.save_user("Mix+1", &with_drive(0.1), true).unwrap();
        store.save_user("Mix/1", &with_drive(0.2), true).unwrap();
        assert!(near(saved(&store, "Mix+1"), 0.1) && near(saved(&store, "Mix/1"), 0.2));
        assert_eq!(files(), 2);

        // The same name replaces, in any case.
        assert!(matches!(store.check_name(" mix+1 "), NameCheck::User(_)));
        assert_eq!(
            store.save_user("MIX+1", &with_drive(0.3), true).unwrap(),
            "MIX+1"
        );
        assert!(near(saved(&store, "MIX+1"), 0.3));
        assert_eq!(files(), 2);

        // Renaming keeps the settings and leaves no old file.
        assert_eq!(store.rename_user("MIX+1", " Bęben ").unwrap(), "Beben");
        assert!(store.position("MIX+1").is_none());
        assert!(near(saved(&store, "Beben"), 0.3));
        assert_eq!(files(), 2);
        assert!(dir.join("Beben.json").exists());
        assert_eq!(store.rename_user("Beben", "BEBEN").unwrap(), "BEBEN");
        assert_eq!(files(), 2);

        // Refused: taken, factory, empty, not a user preset. Nothing changes on disk.
        let factory = store.presets()[0].name.clone();
        assert!(store.rename_user("BEBEN", "Mix/1").is_err());
        assert!(store.rename_user("BEBEN", &factory).is_err());
        assert!(store.rename_user(&factory, "Mine").is_err());
        assert!(store.save_user(&factory, &with_drive(0.5), true).is_err());
        assert!(store.save_user("  ", &with_drive(0.5), true).is_err());
        // Old names of renamed factory presets are reserved too (#55).
        for (old, _) in rozkurwiator_dsp::presets::RENAMED {
            assert!(matches!(store.check_name(old), NameCheck::Factory));
            assert!(
                store
                    .save_user(&old.to_lowercase(), &with_drive(0.5), true)
                    .is_err()
            );
            assert!(store.rename_user("BEBEN", old).is_err());
        }
        assert_eq!(files(), 2);
        fs::remove_dir_all(dir).unwrap();
    }

    /// Two plugin windows share the folder: each acts on what is on disk, not on its old list.
    #[test]
    fn two_windows_do_not_lose_presets() {
        let dir = std::env::temp_dir().join(format!("rk-presets-two-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let mix = |v: f32| {
            let mut s = Snapshot::default();
            s.set(ParamId::SatMix, v);
            s
        };
        let saved = |store: &PresetStore, name: &str| {
            let i = store.position(name).expect(name);
            store.presets()[i]
                .snapshot(&Snapshot::default())
                .get(ParamId::SatMix)
        };
        let mut a = PresetStore::new(Some(dir.clone()));
        a.save_user("Mix", &mix(0.1), false).unwrap();
        let mut b = PresetStore::new(Some(dir.clone()));
        // Newer settings survive a rename in the other window.
        a.save_user("Mix", &mix(0.4), true).unwrap();
        b.rename_user("Mix", "Club").unwrap();
        assert!((saved(&b, "Club") - 0.4).abs() < 1e-3);
        // A name taken meanwhile is not doubled or replaced unasked.
        let err = a.save_user("Club", &mix(0.9), false).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::AlreadyExists);
        assert!((saved(&a, "Club") - 0.4).abs() < 1e-3);
        // A preset renamed elsewhere is gone under its old name.
        assert!(a.rename_user("Mix", "Other").is_err());
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn names_are_cleaned() {
        assert_eq!(clean_name("  Zażółć gęślą JAŹŃ"), "Zazolc gesla JAZN");
        assert_eq!(clean_name("a\n\tb 日本"), "ab ");
        assert_eq!(clean_name(&"x".repeat(99)).len(), MAX_NAME_LEN);
    }

    #[test]
    fn saving_without_directory_fails_cleanly() {
        let mut store = PresetStore::new(None);
        assert!(store.save_user("X", &Snapshot::default(), true).is_err());
        assert_eq!(store.presets().len(), factory_presets().len());
    }

    #[test]
    fn file_names_and_sorting() {
        assert_eq!(file_name("User 1"), "User_1.json");
        assert_eq!(file_name("../evil"), "___evil.json");
        assert_eq!(file_name("con"), "_con.json");
        assert_eq!(file_name("LPT1"), "_LPT1.json");
        assert!(natural_key("User 2") < natural_key("User 10"));
    }
}
