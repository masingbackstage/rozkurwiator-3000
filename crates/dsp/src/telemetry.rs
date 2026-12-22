//! Meter data produced by the engine for the GUI and the CLI.
//!
//! The engine fills one [`MeterFrame`] per [`Engine::process`](crate::Engine::process) call;
//! read it with [`Engine::meter`](crate::Engine::meter). Frames combine with
//! [`MeterFrame::merge`] (peaks and gain reduction take the maximum, counters add up), so a
//! consumer can accumulate "max since last read" values. The plugin publishes these through
//! atomics and an `rtrb` ring (PLAN.md §6); that transport lives in the plugin crate, not here.
//!
//! Loudness comes from [`loudness::LoudnessMeter`](crate::loudness::LoudnessMeter) and true
//! peak from the BS.1770 4x [`TruePeakDetector`](crate::true_peak::TruePeakDetector), both on
//! the input (before Push) and on the output. The output loudness and true peak measure the
//! processed signal (after out trim and dither) whatever route is monitored, so delta,
//! bypass and matched comparisons do not disturb them; the output sample peak is what leaves
//! the plugin.

use crate::util::lin_to_db;

/// Loudness readings at the end of a block, LUFS. Silence reads `-inf`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loudness {
    /// Momentary loudness (400 ms window, updated every 100 ms).
    pub momentary: f32,
    /// Short-term loudness (3 s window, updated every 100 ms).
    pub short_term: f32,
    /// Gated integrated loudness since the engine was prepared or reset.
    pub integrated: f32,
}

impl Default for Loudness {
    fn default() -> Self {
        Self {
            momentary: f32::NEG_INFINITY,
            short_term: f32::NEG_INFINITY,
            integrated: f32::NEG_INFINITY,
        }
    }
}

/// Meter values for one processed block. `Copy`, so it can cross threads by value.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MeterFrame {
    /// Input sample peak before Push, linear, `[left, right]`.
    pub in_peak: [f32; 2],
    /// Output sample peak of what leaves the plugin (the monitored route), linear,
    /// `[left, right]`.
    pub out_peak: [f32; 2],
    /// Input true peak (BS.1770 4x) before Push, linear, `[left, right]`, max over the block.
    pub in_true_peak: [f32; 2],
    /// Output true peak (BS.1770 4x) of the processed signal before routing, linear,
    /// `[left, right]`, max over the block.
    pub out_true_peak: [f32; 2],
    /// Input loudness before Push.
    pub in_loudness: Loudness,
    /// Output loudness of the processed signal before routing.
    pub out_loudness: Loudness,
    /// Maximum clipper gain reduction in the block, dB, positive.
    pub clip_gr_db: f32,
    /// Maximum limiter gain reduction in the block, dB, positive.
    pub lim_gr_db: f32,
    /// Maximum TP safety gain reduction in the block, dB, positive (normally 0 or a few
    /// thousandths of a dB).
    pub safety_gr_db: f32,
    /// Number of samples the sample clamps after the TP safety stage changed. The test suite
    /// asserts this stays 0.
    pub clamp_count: u32,
    /// Attenuation COMPARE applies to what is heard at the end of the block, dB, `≤ 0` (0
    /// unless COMPARE is WET, or while gliding back from it).
    pub match_gain_db: f32,
    /// COMPARE is WET or DRY.
    pub comparing: bool,
    /// The clipper threshold's offset above the ceiling at the end of the block, dB, `≥ 0`
    /// (BALANCE, see [`clip_offset_db`](crate::params::clip_offset_db)).
    pub clip_offset_db: f32,
    /// Number of sample frames this telemetry covers.
    pub frames: u32,
}

impl MeterFrame {
    /// Combines `other` (the later frame) into `self`: peaks and gain reduction take the
    /// maximum, counts add, and loudness takes `other`'s readings, since they are running
    /// values rather than per-block ones.
    pub fn merge(&mut self, other: &MeterFrame) {
        for ch in 0..2 {
            self.in_peak[ch] = self.in_peak[ch].max(other.in_peak[ch]);
            self.out_peak[ch] = self.out_peak[ch].max(other.out_peak[ch]);
            self.in_true_peak[ch] = self.in_true_peak[ch].max(other.in_true_peak[ch]);
            self.out_true_peak[ch] = self.out_true_peak[ch].max(other.out_true_peak[ch]);
        }
        if other.frames > 0 {
            self.in_loudness = other.in_loudness;
            self.out_loudness = other.out_loudness;
        }
        self.clip_gr_db = self.clip_gr_db.max(other.clip_gr_db);
        self.lim_gr_db = self.lim_gr_db.max(other.lim_gr_db);
        self.safety_gr_db = self.safety_gr_db.max(other.safety_gr_db);
        if other.frames > 0 {
            self.match_gain_db = other.match_gain_db;
            self.comparing = other.comparing;
            self.clip_offset_db = other.clip_offset_db;
        }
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

    /// Input true peak over both channels, dBTP.
    pub fn in_true_peak_db(&self) -> f32 {
        lin_to_db(self.in_true_peak[0].max(self.in_true_peak[1]))
    }

    /// Output true peak over both channels, dBTP.
    pub fn out_true_peak_db(&self) -> f32 {
        lin_to_db(self.out_true_peak[0].max(self.out_true_peak[1]))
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
            out_true_peak: [1.1, 0.1],
            clip_gr_db: 1.0,
            lim_gr_db: 0.5,
            clamp_count: 1,
            frames: 64,
            ..MeterFrame::default()
        };
        let later = Loudness {
            momentary: -10.0,
            short_term: -11.0,
            integrated: -12.0,
        };
        let b = MeterFrame {
            in_peak: [0.1, 0.7],
            out_peak: [0.3, 0.95],
            out_true_peak: [0.3, 0.99],
            out_loudness: later,
            clip_gr_db: 3.0,
            lim_gr_db: 0.2,
            clamp_count: 2,
            frames: 32,
            ..MeterFrame::default()
        };
        a.merge(&b);
        assert_eq!(a.in_peak, [0.5, 0.7]);
        assert_eq!(a.out_peak, [0.9, 0.95]);
        assert_eq!(a.out_true_peak, [1.1, 0.99]);
        assert_eq!(a.out_loudness, later);
        assert_eq!(a.in_loudness.integrated, f32::NEG_INFINITY);
        assert_eq!(a.clip_gr_db, 3.0);
        assert_eq!(a.lim_gr_db, 0.5);
        assert_eq!(a.clamp_count, 3);
        assert_eq!(a.frames, 96);
    }
}
