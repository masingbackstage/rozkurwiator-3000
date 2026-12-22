//! Loudness match for COMPARE (formerly the matched bypass) (PLAN.md §6, decision 2).
//!
//! [`LoudnessMatch`] measures the K-weighted energy of the processed output and of the
//! latency-aligned dry input over the last [`WINDOW_S`] seconds and returns the gain that
//! brings the processed signal down to the dry signal's loudness. It never boosts: the gain is
//! at most 1, so the dry path is always heard at unity and the monitoring path cannot clip.
//!
//! - Energy is summed in [`BLOCK_S`] blocks (BS.1770 channel sum, `f64`). A block counts only
//!   when the dry block reads at least [`GATE_LUFS`], so pauses do not pull the estimate, and
//!   within [`RELATIVE_GATE_LU`] of the loudest block, so quiet passages, where the limiter
//!   rests, do not either.
//! - A block more than [`RESTART_LU`] above everything measured so far (a quiet intro ends)
//!   starts the measurement again: a gain found on the intro is far too low for what follows.
//! - The estimate is the ratio of the sums over the window (not an average of per-block
//!   ratios), `gain = sqrt(ΣE_dry / ΣE_wet)`, limited to `MIN_GAIN_DB..=0` dB.
//! - The applied gain follows the estimate through a one-pole with a [`SMOOTH_S`] time
//!   constant, per sample. The first valid block sets it directly, so a comparison made a
//!   few seconds after starting playback is already matched.
//! - [`LoudnessMatch::is_settled`] tells when [`SETTLE_S`] of gated audio have been measured:
//!   COMPARE freezes the gain only then, not on a single 100 ms block.

use crate::loudness::{KWeighting, LOUDNESS_OFFSET};
use crate::util::db_to_lin;

/// Measurement window, seconds.
pub const WINDOW_S: f64 = 10.0;
/// Energy block length, seconds.
pub const BLOCK_S: f64 = 0.1;
/// Blocks whose dry loudness is below this are ignored, LUFS.
pub const GATE_LUFS: f64 = -50.0;
/// Blocks this far below the loudest one of the window are ignored, LU.
pub const RELATIVE_GATE_LU: f64 = 10.0;
/// A block this much above the loudest one measured restarts the measurement, LU.
pub const RESTART_LU: f64 = 6.0;
/// Time constant of the applied gain, seconds.
pub const SMOOTH_S: f64 = 1.5;
/// Largest attenuation, dB.
pub const MIN_GAIN_DB: f32 = -40.0;
/// Gated audio the estimate must have measured before COMPARE may freeze it, seconds.
pub const SETTLE_S: f64 = 3.0;

/// Gated audio after which the estimate is good enough to be heard, seconds. Until then the
/// gain follows the measurement without smoothing.
pub const READY_S: f64 = 0.4;

const BLOCKS: usize = 100;
const READY_BLOCKS: usize = 4;
const _: () = assert!((READY_S / BLOCK_S) as usize == READY_BLOCKS);
const _: () = assert!((WINDOW_S / BLOCK_S) as usize == BLOCKS);
const SETTLE_BLOCKS: usize = 30;
const _: () = assert!((SETTLE_S / BLOCK_S) as usize == SETTLE_BLOCKS);

/// Wet-to-dry loudness match. Allocation-free after [`LoudnessMatch::new`] (which does not
/// allocate either: the block ring is a fixed array).
#[derive(Debug, Clone)]
pub struct LoudnessMatch {
    kw_wet: [KWeighting; 2],
    kw_dry: [KWeighting; 2],
    block_len: usize,
    pos: usize,
    acc_wet: f64,
    acc_dry: f64,
    ring: [(f64, f64); BLOCKS],
    ring_pos: usize,
    target: f64,
    gain: f64,
    coef: f64,
    valid: bool,
    /// Blocks that passed the gate since the last reset, up to [`SETTLE_BLOCKS`].
    gated: usize,
    /// Loudest dry block (mean square) behind a gain held by [`LoudnessMatch::hold`].
    held: Option<f64>,
}

impl LoudnessMatch {
    /// A matcher for `sample_rate` Hz.
    pub fn new(sample_rate: f32) -> Self {
        let fs = f64::from(sample_rate);
        Self {
            kw_wet: [KWeighting::new(fs); 2],
            kw_dry: [KWeighting::new(fs); 2],
            block_len: ((BLOCK_S * fs).round() as usize).max(1),
            pos: 0,
            acc_wet: 0.0,
            acc_dry: 0.0,
            ring: [(0.0, 0.0); BLOCKS],
            ring_pos: 0,
            target: 1.0,
            gain: 1.0,
            coef: 1.0 - (-1.0 / (SMOOTH_S * fs)).exp(),
            valid: false,
            gated: 0,
            held: None,
        }
    }

    /// Forgets everything; the gain returns to 1.
    pub fn reset(&mut self) {
        self.kw_wet.iter_mut().for_each(KWeighting::reset);
        self.kw_dry.iter_mut().for_each(KWeighting::reset);
        self.pos = 0;
        self.acc_wet = 0.0;
        self.acc_dry = 0.0;
        self.target = 1.0;
        self.gain = 1.0;
        self.restart();
    }

    /// Forgets the measured blocks.
    fn restart(&mut self) {
        self.ring = [(0.0, 0.0); BLOCKS];
        self.ring_pos = 0;
        self.valid = false;
        self.gated = 0;
        self.held = None;
    }

    /// Tells the matcher that its current gain is being held: until [`LoudnessMatch::release`],
    /// new material is compared with the loudest block behind that gain, not with what has come
    /// since, so a slow rise also restarts the measurement in the end.
    pub fn hold(&mut self) {
        self.held = Some(self.loudest());
    }

    /// Ends [`LoudnessMatch::hold`].
    pub fn release(&mut self) {
        self.held = None;
    }

    /// The loudest dry block of the window, mean square.
    fn loudest(&self) -> f64 {
        self.ring.iter().fold(0.0, |m, b| m.max(b.1))
    }

    /// Measures one stereo frame of the processed output (`wet`) and the aligned dry input,
    /// and returns the smoothed match gain (linear, `≤ 1`) for this frame.
    #[inline]
    pub fn process(&mut self, wet: [f32; 2], dry: [f32; 2]) -> f32 {
        for c in 0..2 {
            let w = self.kw_wet[c].process(f64::from(wet[c]));
            let d = self.kw_dry[c].process(f64::from(dry[c]));
            self.acc_wet += w * w;
            self.acc_dry += d * d;
        }
        self.pos += 1;
        if self.pos == self.block_len {
            self.end_block();
        }
        self.gain += self.coef * (self.target - self.gain);
        self.gain as f32
    }

    fn end_block(&mut self) {
        let n = self.block_len as f64;
        let (wet, dry) = (self.acc_wet / n, self.acc_dry / n);
        self.pos = 0;
        self.acc_wet = 0.0;
        self.acc_dry = 0.0;
        let dry_lufs = LOUDNESS_OFFSET + 10.0 * dry.max(1e-30).log10();
        if dry_lufs < GATE_LUFS {
            return;
        }
        let reference = self.held.unwrap_or_else(|| self.loudest());
        if self.valid && dry > reference * 10f64.powf(RESTART_LU / 10.0) {
            self.restart();
        }
        self.gated = (self.gated + 1).min(SETTLE_BLOCKS);
        self.ring[self.ring_pos] = (wet, dry);
        self.ring_pos = (self.ring_pos + 1) % BLOCKS;
        let gate = self.loudest() * 10f64.powf(-RELATIVE_GATE_LU / 10.0);
        let (sum_wet, sum_dry) = self
            .ring
            .iter()
            .filter(|b| b.1 >= gate)
            .fold((0.0, 0.0), |(w, d), &(bw, bd)| (w + bw, d + bd));
        let min_gain = f64::from(db_to_lin(MIN_GAIN_DB));
        self.target = if sum_wet > 0.0 {
            (sum_dry / sum_wet).sqrt().clamp(min_gain, 1.0)
        } else {
            1.0
        };
        self.valid = true;
        if self.gated <= READY_BLOCKS {
            self.gain = self.target;
        }
    }

    /// The current (smoothed) match gain, linear.
    pub fn gain(&self) -> f32 {
        self.gain as f32
    }

    /// Whether at least one block passed the gate since the last reset.
    pub fn is_valid(&self) -> bool {
        self.valid
    }

    /// Whether at least [`READY_S`] of gated audio have been measured since the last reset or
    /// restart.
    pub fn is_ready(&self) -> bool {
        self.gated >= READY_BLOCKS
    }

    /// Whether at least [`SETTLE_S`] of gated audio have been measured since the last reset,
    /// so the estimate is worth freezing.
    pub fn is_settled(&self) -> bool {
        self.gated >= SETTLE_BLOCKS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(m: &mut LoudnessMatch, wet_amp: f32, dry_amp: f32, seconds: f32) -> f32 {
        let fs = 48_000.0;
        let mut g = 1.0;
        for i in 0..(seconds * fs) as usize {
            let s = (std::f32::consts::TAU * 1000.0 * i as f32 / fs).sin();
            g = m.process([wet_amp * s; 2], [dry_amp * s; 2]);
        }
        g
    }

    #[test]
    fn matches_wet_down_to_dry() {
        let mut m = LoudnessMatch::new(48_000.0);
        let g = run(&mut m, 0.8, 0.2, 1.0);
        assert!((g - 0.25).abs() < 1e-3, "{g}");
        // Never boosts.
        let mut m = LoudnessMatch::new(48_000.0);
        assert_eq!(run(&mut m, 0.1, 0.5, 1.0), 1.0);
    }

    #[test]
    fn settles_after_three_seconds_of_gated_audio() {
        let mut m = LoudnessMatch::new(48_000.0);
        run(&mut m, 0.8, 0.0, 5.0);
        assert!(!m.is_valid() && !m.is_settled(), "silence counts");
        run(&mut m, 0.8, 0.2, 2.95);
        assert!(m.is_valid() && !m.is_settled());
        run(&mut m, 0.8, 0.2, 0.1);
        assert!(m.is_settled());
        m.reset();
        assert!(!m.is_settled());
    }

    #[test]
    fn a_much_louder_passage_restarts_the_measurement() {
        for held in [false, true] {
            let mut m = LoudnessMatch::new(48_000.0);
            run(&mut m, 0.5, 0.05, 4.0);
            if held {
                m.hold();
            }
            // 5 dB up is ordinary dynamics.
            run(&mut m, 0.7, 0.088, 0.5);
            assert!(m.is_settled());
            run(&mut m, 0.8, 0.4, 0.15);
            assert!(!m.is_ready());
            let g = run(&mut m, 0.8, 0.4, 0.4);
            assert!(m.is_ready() && (g - 0.5).abs() < 0.01, "{g}");
        }
        // Quiet passages below the relative gate do not move the estimate.
        let mut m = LoudnessMatch::new(48_000.0);
        run(&mut m, 0.8, 0.4, 3.0);
        let g = run(&mut m, 0.5, 0.05, 6.0);
        assert!((g - 0.5).abs() < 0.01, "{g}");
    }

    #[test]
    fn follows_changes_slowly_and_ignores_silence() {
        let mut m = LoudnessMatch::new(48_000.0);
        run(&mut m, 0.8, 0.2, 10.0);
        // Dry silent: blocks are gated, the estimate holds.
        let g = run(&mut m, 0.8, 0.0, 5.0);
        assert!((g - 0.25).abs() < 1e-3, "{g}");
        // A new ratio (under 6 LU louder) takes over within the window, smoothed over 1.5 s.
        let g1 = run(&mut m, 0.8, 0.39, 0.5);
        assert!(g1 > 0.25 && g1 < 0.4, "{g1}");
        let g2 = run(&mut m, 0.8, 0.39, 20.0);
        assert!((g2 - 0.4875).abs() < 2e-3, "{g2}");
    }
}
