//! Meter data produced by the engine for the GUI and the CLI.
//!
//! The engine fills one [`MeterFrame`] per [`Engine::process`](crate::Engine::process) call;
//! read it with [`Engine::meter`](crate::Engine::meter). Frames combine with
//! [`MeterFrame::merge`] (peaks and gain reduction take the maximum, counters add up), so a
//! consumer can accumulate "max since last read" values. The plugin publishes these through
//! atomics and an `rtrb` ring (PLAN.md §6); that transport lives in the plugin crate, not here.
//!
//! Loudness (momentary, short-term, integrated, PLR) is added in M1 by the
//! [`loudness`](crate::loudness) module.

use crate::util::lin_to_db;

/// Meter values for one processed block. `Copy`, so it can cross threads by value.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MeterFrame {
    /// Input sample peak before Push, linear, `[left, right]`.
    pub in_peak: [f32; 2],
    /// Output sample peak after out trim, linear, `[left, right]`.
    pub out_peak: [f32; 2],
    /// Maximum clipper gain reduction in the block, dB, positive.
    pub clip_gr_db: f32,
    /// Maximum limiter gain reduction in the block, dB, positive.
    pub lim_gr_db: f32,
    /// Number of samples the final safety clamp changed. The test suite asserts this stays 0
    /// once the limiter and TP safety exist.
    pub clamp_count: u32,
    /// Number of sample frames this telemetry covers.
    pub frames: u32,
}

impl MeterFrame {
    /// Combines `other` into `self`: peaks and gain reduction take the maximum, counts add.
    pub fn merge(&mut self, other: &MeterFrame) {
        for ch in 0..2 {
            self.in_peak[ch] = self.in_peak[ch].max(other.in_peak[ch]);
            self.out_peak[ch] = self.out_peak[ch].max(other.out_peak[ch]);
        }
        self.clip_gr_db = self.clip_gr_db.max(other.clip_gr_db);
        self.lim_gr_db = self.lim_gr_db.max(other.lim_gr_db);
        self.clamp_count = self.clamp_count.saturating_add(other.clamp_count);
        self.frames = self.frames.saturating_add(other.frames);
    }

    /// Input sample peak over both channels, dBFS.
    pub fn in_peak_db(&self) -> f32 {
        lin_to_db(self.in_peak[0].max(self.in_peak[1]))
    }

    /// Output sample peak over both channels, dBFS.
    pub fn out_peak_db(&self) -> f32 {
        lin_to_db(self.out_peak[0].max(self.out_peak[1]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merge_takes_max_and_sums_counts() {
        let mut a = MeterFrame {
            in_peak: [0.5, 0.2],
            out_peak: [0.9, 0.1],
            clip_gr_db: 1.0,
            lim_gr_db: 0.5,
            clamp_count: 1,
            frames: 64,
        };
        let b = MeterFrame {
            in_peak: [0.1, 0.7],
            out_peak: [0.3, 0.95],
            clip_gr_db: 3.0,
            lim_gr_db: 0.2,
            clamp_count: 2,
            frames: 32,
        };
        a.merge(&b);
        assert_eq!(a.in_peak, [0.5, 0.7]);
        assert_eq!(a.out_peak, [0.9, 0.95]);
        assert_eq!(a.clip_gr_db, 3.0);
        assert_eq!(a.lim_gr_db, 0.5);
        assert_eq!(a.clamp_count, 3);
        assert_eq!(a.frames, 96);
    }
}
