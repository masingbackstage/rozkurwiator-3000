//! Undo/redo for editor changes (PLAN.md §7).
//!
//! A knob drag, toggle click or wheel notch is a gesture: [`UndoHistory::begin`] stores the value
//! before it and [`UndoHistory::end`] records `{id, before, after}`. Consecutive gestures on the
//! same parameter within [`MERGE_WINDOW`] seconds merge into one step, so a burst of wheel
//! notches undoes in one go. Preset loads and A/B switches record one [`Snapshot`] step.
//! Changes made by the host (automation, state restore) are not recorded.

use crate::spec::{PARAM_COUNT, ParamId};
use crate::state::Snapshot;

/// Gestures on the same parameter closer together than this merge into one undo step, seconds.
pub const MERGE_WINDOW: f64 = 0.6;

/// Maximum number of undo steps kept.
pub const UNDO_LIMIT: usize = 100;

/// One undoable change.
#[derive(Debug, Clone, PartialEq)]
pub enum Edit {
    /// A single parameter changed.
    Param {
        /// The parameter.
        id: ParamId,
        /// Normalized value before.
        before: f32,
        /// Normalized value after.
        after: f32,
    },
    /// Many values changed at once (preset load, A/B switch).
    Snapshot {
        /// Setting before.
        before: Box<Snapshot>,
        /// Setting after.
        after: Box<Snapshot>,
    },
}

#[derive(Debug, Clone)]
struct Entry {
    edit: Edit,
    /// Time of the last change merged into this entry, seconds.
    time: f64,
}

/// Undo and redo stacks.
#[derive(Debug, Clone, Default)]
pub struct UndoHistory {
    undo: Vec<Entry>,
    redo: Vec<Entry>,
    open: [Option<f32>; PARAM_COUNT],
}

impl UndoHistory {
    /// Empty history.
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether there is something to undo.
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Whether there is something to redo.
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Number of undo steps.
    pub fn undo_len(&self) -> usize {
        self.undo.len()
    }

    /// Starts a gesture on `id` whose value is `before`. A second `begin` before `end` keeps
    /// the first value.
    pub fn begin(&mut self, id: ParamId, before: f32) {
        self.open[id.index()].get_or_insert(before);
    }

    /// Whether a gesture on `id` is open.
    pub fn is_open(&self, id: ParamId) -> bool {
        self.open[id.index()].is_some()
    }

    /// Ends the gesture on `id` with the value `after` at time `now` (seconds). Does nothing
    /// if no gesture is open.
    pub fn end(&mut self, id: ParamId, after: f32, now: f64) {
        if let Some(before) = self.open[id.index()].take() {
            self.record_param(id, before, after, now);
        }
    }

    /// Records a finished single-parameter change, merging it into the previous step if that
    /// step changed the same parameter less than [`MERGE_WINDOW`] ago.
    pub fn record_param(&mut self, id: ParamId, before: f32, after: f32, now: f64) {
        if !id.undoable() {
            return;
        }
        if let Some(top) = self.undo.last_mut()
            && let Edit::Param {
                id: top_id,
                after: top_after,
                before: top_before,
            } = &mut top.edit
            && *top_id == id
            && self.redo.is_empty()
            && now - top.time <= MERGE_WINDOW
            && now >= top.time
        {
            *top_after = after;
            top.time = now;
            if *top_before == *top_after {
                self.undo.pop();
            }
            return;
        }
        if before == after {
            return;
        }
        self.push(Edit::Param { id, before, after }, now);
    }

    /// Records a change of many values. Does nothing if the setting did not change.
    pub fn record_snapshot(&mut self, before: Snapshot, after: Snapshot, now: f64) {
        if before.same_setting(&after) {
            return;
        }
        self.push(
            Edit::Snapshot {
                before: Box::new(before),
                after: Box::new(after),
            },
            now,
        );
    }

    fn push(&mut self, edit: Edit, now: f64) {
        self.redo.clear();
        self.undo.push(Entry { edit, time: now });
        if self.undo.len() > UNDO_LIMIT {
            self.undo.remove(0);
        }
    }

    /// Pops the newest step. Apply its `before` values.
    pub fn undo(&mut self) -> Option<Edit> {
        let entry = self.undo.pop()?;
        let edit = entry.edit.clone();
        self.redo.push(entry);
        Some(edit)
    }

    /// Pops the newest undone step. Apply its `after` values.
    pub fn redo(&mut self) -> Option<Edit> {
        let mut entry = self.redo.pop()?;
        let edit = entry.edit.clone();
        // A redone step never merges with the next gesture.
        entry.time = f64::NEG_INFINITY;
        self.undo.push(entry);
        Some(edit)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn param(id: ParamId, before: f32, after: f32) -> Edit {
        Edit::Param { id, before, after }
    }

    #[test]
    fn gesture_records_before_and_after() {
        let mut h = UndoHistory::new();
        h.begin(ParamId::Push, 0.5);
        h.begin(ParamId::Push, 0.55); // ignored, gesture already open
        assert!(h.is_open(ParamId::Push));
        h.end(ParamId::Push, 0.7, 1.0);
        assert!(!h.is_open(ParamId::Push));
        assert_eq!(h.undo(), Some(param(ParamId::Push, 0.5, 0.7)));
        assert_eq!(h.redo(), Some(param(ParamId::Push, 0.5, 0.7)));
        assert!(!h.can_redo());
    }

    #[test]
    fn end_without_begin_is_ignored() {
        let mut h = UndoHistory::new();
        h.end(ParamId::Push, 0.7, 1.0);
        assert!(!h.can_undo());
    }

    #[test]
    fn consecutive_tweaks_merge() {
        let mut h = UndoHistory::new();
        h.record_param(ParamId::SatAmt, 0.30, 0.32, 1.0);
        h.record_param(ParamId::SatAmt, 0.32, 0.34, 1.3);
        h.record_param(ParamId::SatAmt, 0.34, 0.36, 1.8);
        assert_eq!(h.undo_len(), 1);
        assert_eq!(h.undo(), Some(param(ParamId::SatAmt, 0.30, 0.36)));
    }

    #[test]
    fn tweaks_far_apart_or_on_other_params_do_not_merge() {
        let mut h = UndoHistory::new();
        h.record_param(ParamId::SatAmt, 0.30, 0.32, 1.0);
        h.record_param(ParamId::SatAmt, 0.32, 0.34, 2.0);
        h.record_param(ParamId::Push, 0.5, 0.6, 2.1);
        h.record_param(ParamId::SatAmt, 0.34, 0.36, 2.2);
        assert_eq!(h.undo_len(), 4);
    }

    #[test]
    fn merge_back_to_start_removes_the_step() {
        let mut h = UndoHistory::new();
        h.record_param(ParamId::Push, 0.5, 0.6, 1.0);
        h.record_param(ParamId::Push, 0.6, 0.5, 1.2);
        assert!(!h.can_undo());
        h.record_param(ParamId::Push, 0.5, 0.5, 5.0);
        assert!(!h.can_undo());
    }

    #[test]
    fn new_change_clears_redo_and_redo_does_not_merge() {
        let mut h = UndoHistory::new();
        h.record_param(ParamId::Push, 0.5, 0.6, 1.0);
        h.undo();
        assert!(h.can_redo());
        h.record_param(ParamId::Ceiling, 0.9, 1.0, 1.1);
        assert!(!h.can_redo());

        h.undo();
        h.redo();
        h.record_param(ParamId::Ceiling, 1.0, 0.8, 1.2);
        assert_eq!(h.undo_len(), 2);
    }

    #[test]
    fn monitoring_switches_are_not_recorded() {
        let mut h = UndoHistory::new();
        h.record_param(ParamId::Delta, 0.0, 1.0, 1.0);
        h.begin(ParamId::MatchedBypass, 0.0);
        h.end(ParamId::MatchedBypass, 1.0, 1.0);
        assert!(!h.can_undo());
    }

    #[test]
    fn snapshot_is_one_step_and_skips_no_ops() {
        let mut h = UndoHistory::new();
        let a = Snapshot::default();
        h.record_snapshot(a, a, 1.0);
        assert!(!h.can_undo());

        let mut b = a;
        b.set(ParamId::Push, 0.9);
        b.set(ParamId::SatAmt, 0.1);
        b.target_lufs = -9.0;
        h.record_snapshot(a, b, 1.0);
        // A param tweak right after a snapshot does not merge into it.
        h.record_param(ParamId::Push, 0.9, 0.8, 1.1);
        assert_eq!(h.undo_len(), 2);
        h.undo();
        match h.undo() {
            Some(Edit::Snapshot { before, after }) => {
                assert_eq!(*before, a);
                assert_eq!(*after, b);
            }
            other => panic!("expected snapshot, got {other:?}"),
        }
    }

    #[test]
    fn history_is_bounded() {
        let mut h = UndoHistory::new();
        for i in 0..(UNDO_LIMIT + 20) {
            h.record_param(ParamId::Push, 0.0, 1.0, i as f64 * 10.0);
        }
        assert_eq!(h.undo_len(), UNDO_LIMIT);
    }
}
