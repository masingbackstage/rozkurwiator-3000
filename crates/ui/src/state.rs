//! Snapshots of the whole setting, and the A/B slots built from them.

use std::collections::BTreeMap;

use rozkurwiator_dsp::LEGACY_BALANCE;
use rozkurwiator_dsp::params::{legacy_balance, legacy_drive, legacy_even_odd};
use serde::{Deserialize, Serialize};

use crate::host::ParamHost;
use crate::spec::{PARAM_COUNT, ParamId};

/// Default target loudness, LUFS.
pub use rozkurwiator_dsp::params::DEFAULT_TARGET_LUFS;

/// Choices in the TARGET dropdown, LUFS.
pub const TARGET_CHOICES: [f32; 9] = [-3.0, -4.0, -5.0, -6.0, -7.0, -8.0, -9.0, -11.0, -14.0];

/// Parameter values of one A/B slot: parameter ID → normalized value.
pub type ParamSnapshot = BTreeMap<String, f32>;

/// Which A/B slot is active.
#[derive(Serialize, Deserialize, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AbSlot {
    /// Slot A.
    #[default]
    A,
    /// Slot B.
    B,
}

impl AbSlot {
    /// The other slot.
    pub fn other(self) -> AbSlot {
        match self {
            AbSlot::A => AbSlot::B,
            AbSlot::B => AbSlot::A,
        }
    }
}

/// A/B comparison state, persisted by the plugin.
///
/// The live parameters always belong to `active`. The stored snapshot of the active slot is
/// stale while the user edits; it is refreshed when switching away.
#[derive(Serialize, Deserialize, Debug, Clone, PartialEq, Default)]
pub struct AbState {
    /// The slot the live parameters belong to.
    pub active: AbSlot,
    /// Stored snapshot for slot A.
    pub a: Option<ParamSnapshot>,
    /// Stored snapshot for slot B.
    pub b: Option<ParamSnapshot>,
}

impl AbState {
    fn slot_mut(&mut self, slot: AbSlot) -> &mut Option<ParamSnapshot> {
        match slot {
            AbSlot::A => &mut self.a,
            AbSlot::B => &mut self.b,
        }
    }

    /// Stored snapshot of `slot`.
    pub fn slot(&self, slot: AbSlot) -> Option<&ParamSnapshot> {
        match slot {
            AbSlot::A => self.a.as_ref(),
            AbSlot::B => self.b.as_ref(),
        }
    }

    /// Switches to `to`. Stores `current` in the slot being left and returns the values to load,
    /// or `None` if nothing changes (same slot, or the new slot is still empty, in which case
    /// it starts as a copy of the current values).
    pub fn switch_to(&mut self, to: AbSlot, current: ParamSnapshot) -> Option<ParamSnapshot> {
        if to == self.active {
            return None;
        }
        let from = self.active;
        *self.slot_mut(from) = Some(current);
        self.active = to;
        self.slot(to).cloned()
    }

    /// Copies `current` (the live values of the active slot) into the other slot.
    pub fn copy_to_other(&mut self, current: ParamSnapshot) {
        let other = self.active.other();
        *self.slot_mut(other) = Some(current);
    }
}

/// Every snapshot parameter (see [`ParamId::in_snapshot`]) plus the target loudness.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Snapshot {
    /// Normalized values indexed by [`ParamId::index`]. Entries of parameters outside the
    /// snapshot are ignored.
    pub values: [f32; PARAM_COUNT],
    /// Target loudness, LUFS.
    pub target_lufs: f32,
}

impl Default for Snapshot {
    /// Factory defaults.
    fn default() -> Self {
        let mut values = [0.0; PARAM_COUNT];
        for id in ParamId::ALL {
            values[id.index()] = id.default_normalized();
        }
        Self {
            values,
            target_lufs: DEFAULT_TARGET_LUFS,
        }
    }
}

impl Snapshot {
    /// Reads the current values from the host.
    pub fn capture(host: &dyn ParamHost) -> Self {
        let mut values = [0.0; PARAM_COUNT];
        for id in ParamId::ALL {
            values[id.index()] = host.normalized(id);
        }
        Self {
            values,
            target_lufs: host.target_lufs(),
        }
    }

    /// Normalized value of `id`.
    pub fn get(&self, id: ParamId) -> f32 {
        self.values[id.index()]
    }

    /// Sets the normalized value of `id`.
    pub fn set(&mut self, id: ParamId, normalized: f32) {
        self.values[id.index()] = normalized;
    }

    /// Writes every snapshot parameter that differs from the host's value, each as its own
    /// gesture, and the target loudness.
    pub fn apply(&self, host: &mut dyn ParamHost) {
        for id in ParamId::ALL.into_iter().filter(|id| id.in_snapshot()) {
            let value = self.get(id);
            if host.normalized(id) != value {
                host.set_with_gesture(id, value);
            }
        }
        if host.target_lufs() != self.target_lufs {
            host.set_target_lufs(self.target_lufs);
        }
    }

    /// Whether the snapshot parameters and target equal `other`'s.
    pub fn same_setting(&self, other: &Snapshot) -> bool {
        self.target_lufs == other.target_lufs
            && ParamId::ALL
                .into_iter()
                .filter(|id| id.in_snapshot())
                .all(|id| self.get(id) == other.get(id))
    }

    /// The snapshot parameters as an A/B map (parameter ID → normalized).
    pub fn to_param_map(&self) -> ParamSnapshot {
        ParamId::ALL
            .into_iter()
            .filter(|id| id.in_snapshot())
            .map(|id| (id.key().to_owned(), self.get(id)))
            .collect()
    }

    /// Overwrites the values present in `map`. Unknown keys and non-snapshot parameters are
    /// ignored, values are clamped to 0..1.
    ///
    /// Slots always hold every snapshot parameter, so one saved before a parameter existed
    /// is brought up to date ([`Snapshot::apply_legacy`]): a slot without `balance` gets
    /// BALANCE 100 % instead of keeping the current value, and one without `clip_mode` gets
    /// the detail clipper, one without `attack` gets OFF, and one without the module bypasses
    /// (#61) gets every module on.
    pub fn apply_param_map(&mut self, map: &ParamSnapshot) {
        for (key, &value) in map {
            if let Some(id) = ParamId::from_key(key).filter(|id| id.in_snapshot())
                && value.is_finite()
            {
                self.set(id, value.clamp(0.0, 1.0));
            }
        }
        if !map.contains_key(ParamId::ClipMode.key()) {
            for id in [ParamId::ClipMode, ParamId::ClipSpeed] {
                self.set(id, id.default_normalized());
            }
        }
        // Before the module bypasses (#61) every module ran.
        for id in [ParamId::Attack]
            .into_iter()
            .chain(ParamId::MODULE_BYPASSES)
            .filter(|id| !map.contains_key(id.key()))
        {
            self.set(id, id.default_normalized());
        }
        let before_freq = !map.contains_key(ParamId::SatFreq.key());
        if before_freq {
            // The whole band was saturated.
            self.set(ParamId::SatFreq, ParamId::SatFreq.default_normalized());
        }
        self.apply_legacy(Legacy {
            before_balance: !map.contains_key(ParamId::Balance.key()),
            sat_off: map.get("sat_on").is_some_and(|&on| on < 0.5),
            old_drive: !map.contains_key(ParamId::ClipMode.key())
                && map.contains_key(ParamId::SatAmt.key()),
            // Only values the slot holds are on the old scales; the others are the live ones.
            old_balance: before_freq
                && map.contains_key(ParamId::Balance.key())
                && map.contains_key(ParamId::Push.key()),
            old_even_odd: before_freq && map.contains_key(ParamId::SatChar.key()),
        });
    }

    /// Brings settings saved by an earlier version up to date, with the same rules as the
    /// plugin's saved state (`rozkurwiator::params::migrate_state`), so they sound the same.
    pub fn apply_legacy(&mut self, legacy: Legacy) {
        let plain = |s: &Self, id: ParamId| id.unnormalize(s.get(id));
        let set = |s: &mut Self, id: ParamId, value: f32| s.set(id, id.normalize(value));
        if legacy.before_balance {
            set(self, ParamId::Balance, LEGACY_BALANCE);
        }
        if legacy.old_drive {
            let drive = legacy_drive(plain(self, ParamId::SatAmt));
            set(self, ParamId::SatAmt, drive);
        }
        if legacy.old_balance {
            let balance = legacy_balance(plain(self, ParamId::Push), plain(self, ParamId::Balance));
            set(self, ParamId::Balance, balance);
        }
        if legacy.old_even_odd {
            let even_odd =
                legacy_even_odd(plain(self, ParamId::SatAmt), plain(self, ParamId::SatChar));
            set(self, ParamId::SatChar, even_odd);
        }
        if legacy.sat_off {
            set(self, ParamId::SatAmt, 0.0);
        }
    }
}

/// What an old A/B slot or user preset needs to load as it sounded
/// ([`Snapshot::apply_legacy`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Legacy {
    /// Saved before BALANCE (#15): the clipper sat at the ceiling ([`LEGACY_BALANCE`]).
    pub before_balance: bool,
    /// Saturation was switched off (#9): drive 0, which is exactly transparent.
    pub sat_off: bool,
    /// DRIVE was saved in the smaller range before #30.
    pub old_drive: bool,
    /// BALANCE was saved on the scale before #29 (every setting from before FREQ, #34).
    pub old_balance: bool,
    /// EVEN/ODD was saved on the scale before #32 (every setting from before FREQ, #34).
    pub old_even_odd: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snap(push: f32) -> ParamSnapshot {
        let mut s = Snapshot::default();
        s.set(ParamId::Push, push);
        s.to_param_map()
    }

    #[test]
    fn first_switch_keeps_values_and_stores_a() {
        let mut ab = AbState::default();
        assert_eq!(ab.switch_to(AbSlot::A, snap(0.1)), None);
        // B is empty, so it starts as a copy of A: nothing to load.
        assert_eq!(ab.switch_to(AbSlot::B, snap(0.2)), None);
        assert_eq!(ab.active, AbSlot::B);
        assert_eq!(ab.a, Some(snap(0.2)));
        assert_eq!(ab.b, None);
    }

    #[test]
    fn switching_back_and_forth_restores_each_slot() {
        let mut ab = AbState::default();
        ab.switch_to(AbSlot::B, snap(0.2));
        // Edit B to 0.7, then go back to A.
        assert_eq!(ab.switch_to(AbSlot::A, snap(0.7)), Some(snap(0.2)));
        assert_eq!(ab.b, Some(snap(0.7)));
        assert_eq!(ab.switch_to(AbSlot::B, snap(0.2)), Some(snap(0.7)));
    }

    #[test]
    fn copy_overwrites_the_other_slot() {
        let mut ab = AbState::default();
        ab.copy_to_other(snap(0.4));
        assert_eq!(ab.b, Some(snap(0.4)));
        assert_eq!(ab.active, AbSlot::A);
        assert_eq!(ab.switch_to(AbSlot::B, snap(0.9)), Some(snap(0.4)));
        ab.copy_to_other(snap(0.5));
        assert_eq!(ab.a, Some(snap(0.5)));
    }

    #[test]
    fn param_map_round_trip_skips_monitoring_and_junk() {
        let mut s = Snapshot::default();
        s.set(ParamId::Push, 0.25);
        s.set(ParamId::Delta, 1.0);
        let map = s.to_param_map();
        assert!(!map.contains_key("delta"));
        assert!(!map.contains_key("bypass"));

        let mut t = Snapshot::default();
        let mut junk = map.clone();
        junk.insert("unknown".into(), 0.3);
        junk.insert("delta".into(), 1.0);
        junk.insert("sat_amt".into(), f32::NAN);
        t.apply_param_map(&junk);
        assert_eq!(t.get(ParamId::Push), 0.25);
        assert_eq!(t.get(ParamId::Delta), 0.0);
        assert_eq!(t.get(ParamId::SatAmt), ParamId::SatAmt.default_normalized());
    }

    /// A slot saved before BALANCE and with saturation switched off loads as it sounded:
    /// BALANCE 100 % (not the current value) and drive 0.
    #[test]
    fn old_ab_slot_loads_with_balance_100() {
        let mut live = Snapshot::default();
        live.set(ParamId::Balance, ParamId::Balance.normalize(40.0));
        live.set(ParamId::SatAmt, ParamId::SatAmt.normalize(55.0));
        let mut old = Snapshot::default().to_param_map();
        old.remove("balance");
        old.insert("sat_on".into(), 0.0);
        old.insert("clip_on".into(), 1.0);
        let mut t = live;
        t.apply_param_map(&old);
        assert_eq!(ParamId::Balance.unnormalize(t.get(ParamId::Balance)), 100.0);
        assert_eq!(ParamId::SatAmt.unnormalize(t.get(ParamId::SatAmt)), 0.0);

        // A current slot keeps its own values.
        let mut t = live;
        t.apply_param_map(&live.to_param_map());
        assert_eq!(ParamId::Balance.unnormalize(t.get(ParamId::Balance)), 40.0);
        assert_eq!(ParamId::SatAmt.unnormalize(t.get(ParamId::SatAmt)), 55.0);
    }

    /// A slot stores DETAIL, so one saved at the old default (#28) keeps 100%, whatever the
    /// live value and however old the slot is.
    #[test]
    fn old_ab_slot_keeps_its_detail() {
        let mut old = Snapshot::default();
        old.set(ParamId::ClipDetail, 1.0);
        for missing in [
            &[][..],
            &["sat_freq"],
            &["sat_freq", "clip_mode", "balance"],
        ] {
            let mut map = old.to_param_map();
            for key in missing {
                map.remove(*key).unwrap();
            }
            let mut s = Snapshot::default();
            assert!(s.get(ParamId::ClipDetail) < 1.0);
            s.apply_param_map(&map);
            assert_eq!(s.get(ParamId::ClipDetail), 1.0, "without {missing:?}");
        }
    }

    /// A slot saved before #29 keeps the clipper offset it had at its Push.
    #[test]
    fn old_ab_slot_keeps_its_clipper_offset() {
        for clip_mode in [false, true] {
            for (push, old, new) in [
                (0.0, 40.0, 40.0),
                (6.0, 40.0, 40.0),
                (14.0, 93.0, 83.67),
                (14.0, 20.0, 0.0),
                (24.0, 100.0, 100.0),
            ] {
                let mut s = Snapshot::default();
                s.set(ParamId::Push, ParamId::Push.normalize(push));
                s.set(ParamId::Balance, ParamId::Balance.normalize(old));
                let mut map = s.to_param_map();
                map.remove("sat_freq");
                if !clip_mode {
                    map.remove("clip_mode");
                }
                let mut t = Snapshot::default();
                t.apply_param_map(&map);
                let got = ParamId::Balance.unnormalize(t.get(ParamId::Balance));
                assert!((got - new).abs() < 0.01, "Push {push}, {old}%: {got}%");
                // Saved again, it is a current slot.
                let mut again = Snapshot::default();
                again.apply_param_map(&t.to_param_map());
                assert_eq!(again.get(ParamId::Balance), t.get(ParamId::Balance));
            }
        }
    }

    /// A slot saved before #45 has no ATTACK: OFF, not what is live. Nothing else changes.
    #[test]
    fn old_ab_slot_has_no_attack() {
        let mut live = Snapshot::default();
        live.set(ParamId::Attack, 0.5);
        let mut map = live.to_param_map();
        assert_eq!(map.remove("attack"), Some(0.5));
        live.apply_param_map(&map);
        assert_eq!(live.get(ParamId::Attack), 0.0);
        assert_eq!(live.to_param_map(), Snapshot::default().to_param_map());
    }

    /// A slot saved before #61 has no module bypasses: every module runs, whatever is live. A
    /// current slot keeps its bypasses, and the retired alpha switches (`lim_on` = 0) are not
    /// bypasses.
    #[test]
    fn old_ab_slot_runs_every_module() {
        let mut live = Snapshot::default();
        for id in ParamId::MODULE_BYPASSES {
            live.set(id, 1.0);
        }
        let mut map = live.to_param_map();
        for id in ParamId::MODULE_BYPASSES {
            assert_eq!(map.remove(id.key()), Some(1.0));
        }
        map.insert("lim_on".into(), 0.0);
        let mut s = live;
        s.apply_param_map(&map);
        for id in ParamId::MODULE_BYPASSES {
            assert_eq!(s.get(id), 0.0, "{id:?}");
        }
        let mut s = Snapshot::default();
        s.apply_param_map(&live.to_param_map());
        for id in ParamId::MODULE_BYPASSES {
            assert_eq!(s.get(id), 1.0, "{id:?}");
        }
    }

    /// A slot that lacks values (damaged or edited by hand) keeps the live ones: they are
    /// already on the new scales and must not be converted.
    #[test]
    fn incomplete_ab_slot_does_not_convert_live_values() {
        let live = Snapshot::default();
        for missing in [
            &["sat_freq", "sat_char"][..],
            &["sat_freq", "push"],
            &["sat_freq", "sat_char", "push"],
        ] {
            let mut map = live.to_param_map();
            for key in missing {
                map.remove(*key).unwrap();
            }
            let mut s = live;
            s.apply_param_map(&map);
            if missing.contains(&"sat_char") {
                assert_eq!(s.get(ParamId::SatChar), live.get(ParamId::SatChar));
            }
            if missing.contains(&"push") {
                assert_eq!(s.get(ParamId::Balance), live.get(ParamId::Balance));
            }
        }
    }

    /// A slot saved before #32 keeps its saturation curve; the older generation's DRIVE is
    /// rescaled first, and saturation switched off does not change the conversion.
    #[test]
    fn old_ab_slot_keeps_its_even_odd() {
        for clip_mode in [false, true] {
            for sat_on in [1.0, 0.0] {
                let mut s = Snapshot::default();
                s.set(ParamId::SatAmt, ParamId::SatAmt.normalize(60.0));
                s.set(ParamId::SatChar, ParamId::SatChar.normalize(50.0));
                let mut map = s.to_param_map();
                map.remove("sat_freq");
                map.insert("sat_on".into(), sat_on);
                let mut drive = 60.0;
                if !clip_mode {
                    map.remove("clip_mode");
                    drive = legacy_drive(drive);
                }
                let mut t = Snapshot::default();
                t.apply_param_map(&map);
                let got = ParamId::SatChar.unnormalize(t.get(ParamId::SatChar));
                let want = legacy_even_odd(drive, 50.0);
                assert!((got - want).abs() < 1e-3, "{got} {want}");
                let mut again = Snapshot::default();
                again.apply_param_map(&t.to_param_map());
                assert_eq!(again.get(ParamId::SatChar), t.get(ParamId::SatChar));
            }
        }
    }
}
