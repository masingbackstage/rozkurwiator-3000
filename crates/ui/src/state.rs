//! Snapshots of the whole setting, and the A/B slots built from them.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::host::ParamHost;
use crate::spec::{PARAM_COUNT, ParamId};

/// Default target loudness, LUFS.
pub const DEFAULT_TARGET_LUFS: f32 = -4.0;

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
    pub fn apply_param_map(&mut self, map: &ParamSnapshot) {
        for (key, &value) in map {
            if let Some(id) = ParamId::from_key(key).filter(|id| id.in_snapshot())
                && value.is_finite()
            {
                self.set(id, value.clamp(0.0, 1.0));
            }
        }
    }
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
}
