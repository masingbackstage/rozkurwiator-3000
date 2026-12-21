//! Trim: lookahead correction that removes the overshoot the clipper's decimation filter
//! leaves behind (PLAN.md §3).
//!
//! A BS.1770 4x [`TruePeakDetector`] reports, for each inter-sample interval, the largest
//! magnitude of the reconstructed signal. The value goes to the positive side when both of
//! the interval's samples are `≥ 0`, to the negative side when both are `≤ 0`, and to both
//! across a sign change (the detector gives no sign). A sample's own value always counts for
//! its own side. Four hold + box envelopes ([`TRIM_MS`] lookahead) follow, per side, the
//! excess over the target `E±` and the peak magnitude `P±`. Their plateau spans the two
//! intervals that touch the output sample plus one more on each side, so the correction is
//! flat across the interpolator's main lobe. With the signal delayed by the detector latency
//! plus the lookahead:
//!
//! ```text
//! s = E₋ − E₊                                                  additive correction
//! W = max(P₊ + G_max·E₋ − G_min·E₊,  P₋ + G_max·E₊ − G_min·E₋)  bound after the shift
//! y = (x + s) · min(1, T / W)                                  gain where the shift is not enough
//! ```
//!
//! `G_min..G_max` (0.973..1.002) are the DC gains of the detector's four phases: a shift `s`
//! moves a phase's reading by `G·s`, so the excess is divided by `G_min` before it enters
//! `E±` and every phase comes down by at least its excess.
//!
//! For an overshoot of one polarity (a clipped peak with its decimation ripple) the gain is 1:
//! the smooth bump `E₊` is subtracted and nothing else changes. Where both polarities exceed
//! the target within one window (high-frequency content), or where the bump would push the
//! other polarity past it, the gain takes out the rest. Because `P±` and `E±` bound the signal
//! at every sample they cover, the sample peak never exceeds the target. Between samples the
//! shift and gain move, so the 4x reading can exceed the target by an amount that grows with
//! the size of the correction: at most 0.03 dB measured at 2x–16x and 0.25 dB at 1x, where
//! the clipper leaves large overshoots on transients (`tests/clipper.rs`).
//!
//! Anything at or below the target everywhere in the window passes unchanged (`s = 0`,
//! `g = 1` exactly).
//!
//! On steady high tones the gain follows the detector's reading, which beats slowly against
//! the sample grid, so it adds small sidebands (-38 dB re the tone on a clipped 12 kHz sine,
//! -50 to -56 dB at 5–7 kHz). That is a property of any sample-grid true-peak control; the
//! limiter after the trim (M4) behaves the same way.

use super::envelope::HoldBox;
use crate::true_peak::{BS1770_PHASES, TruePeakDetector};

/// Lookahead (and ramp length) of the correction, ms.
pub const TRIM_MS: f64 = 0.5;

/// Lookahead of the trim in samples at `sample_rate`.
pub fn trim_lookahead(sample_rate: f32) -> usize {
    ((TRIM_MS * 1e-3 * f64::from(sample_rate)).round() as usize).max(1)
}

/// One channel of the trim stage.
#[derive(Debug, Clone)]
pub struct Trim {
    detector: TruePeakDetector,
    /// Excess over the target, positive and negative side.
    excess: [HoldBox; 2],
    /// Peak magnitude, positive and negative side.
    peak: [HoldBox; 2],
    /// Input history, newest at `ring[pos]`.
    ring: Vec<f32>,
    pos: usize,
    lookahead: usize,
    det_latency: usize,
    /// Smallest and largest DC gain over the detector's phases (and the sample itself).
    dc_min: f64,
    dc_max: f64,
}

impl Trim {
    /// Allocates a trim channel for `sample_rate`.
    pub fn new(sample_rate: f32) -> Self {
        let detector = TruePeakDetector::bs1770();
        let lookahead = trim_lookahead(sample_rate);
        let det_latency = detector.latency_samples();
        let env = || {
            let mut e = HoldBox::new(lookahead + 2);
            // Hold L + 2, box L − 1: env[n] covers detector outputs n − L − 1 ..= n − L + 2,
            // i.e. the two intervals that touch sample n − L − latency and one more on each
            // side, so the plateau spans the interpolator's main lobe.
            e.set_lengths(lookahead + 2, lookahead - 1);
            e
        };
        let (dc_min, dc_max) = BS1770_PHASES
            .iter()
            .map(|p| p.iter().map(|&c| f64::from(c)).sum::<f64>())
            .fold((1.0f64, 1.0f64), |(lo, hi), g| (lo.min(g), hi.max(g)));
        Self {
            dc_min,
            dc_max,
            detector,
            excess: [env(), env()],
            peak: [env(), env()],
            ring: vec![0.0; det_latency + lookahead + 2],
            pos: 0,
            lookahead,
            det_latency,
        }
    }

    /// Latency in samples.
    pub fn latency_samples(&self) -> usize {
        self.det_latency + self.lookahead
    }

    /// Clears the state.
    pub fn reset(&mut self) {
        self.detector.reset();
        self.excess.iter_mut().for_each(HoldBox::reset);
        self.peak.iter_mut().for_each(HoldBox::reset);
        self.ring.fill(0.0);
        self.pos = 0;
    }

    #[inline]
    fn past(&self, age: usize) -> f32 {
        let len = self.ring.len();
        self.ring[(self.pos + len - age) % len]
    }

    /// Processes one sample against `target` (linear). With `active == false` the signal is
    /// only delayed (the state keeps running so switching back on is seamless).
    #[inline]
    pub fn process_sample(&mut self, x: f32, target: f32, active: bool) -> f32 {
        self.process_sample_weighted(x, target, if active { 1.0 } else { 0.0 })
    }

    /// Like [`Trim::process_sample`], with the correction scaled by `weight` (`0..=1`): the
    /// output is `delayed + weight · (corrected − delayed)`. Used to fade the trim in and out
    /// together with the clipper.
    #[inline]
    pub fn process_sample_weighted(&mut self, x: f32, target: f32, weight: f32) -> f32 {
        self.pos += 1;
        if self.pos == self.ring.len() {
            self.pos = 0;
        }
        self.ring[self.pos] = x;
        let tp = f64::from(self.detector.process_sample(x));
        // The detector's value covers the interval (n − lat − 1, n − lat].
        let a = f64::from(self.past(self.det_latency));
        let b = f64::from(self.past(self.det_latency + 1));
        // The detector reports magnitudes only. An interval between samples of one sign
        // peaks with that sign; across a sign change the peak may have either sign, so it
        // counts for both sides (the gain then takes it out).
        let (mut pp, mut pn) = if a >= 0.0 && b >= 0.0 {
            (tp, 0.0)
        } else if a <= 0.0 && b <= 0.0 {
            (0.0, tp)
        } else {
            (tp, tp)
        };
        // A sample's own value always goes by its sign.
        pp = pp.max(a);
        pn = pn.max(-a);
        let t = f64::from(target);
        // A shift `s` moves a detector phase by `G·s`, with `G` its DC gain (0.973 to 1.002
        // for the BS.1770 filter). Excess is scaled by `1/G_min` so every phase comes down
        // by at least the excess.
        let ep = self.excess[0].process((pp - t) / self.dc_min);
        let en = self.excess[1].process((pn - t) / self.dc_min);
        let peak_p = self.peak[0].process(pp);
        let peak_n = self.peak[1].process(pn);
        let delayed = self.past(self.det_latency + self.lookahead);
        if weight <= 0.0 {
            return delayed;
        }
        let s = en - ep;
        // Upper bounds of every phase after the shift: pushed up by at most `G_max`, pulled
        // down by at least `G_min`.
        let worst = (peak_p + self.dc_max * en - self.dc_min * ep)
            .max(peak_n + self.dc_max * ep - self.dc_min * en);
        let y = f64::from(delayed) + s;
        let y = if worst > t { y * (t / worst) } else { y };
        if weight >= 1.0 {
            y as f32
        } else {
            let d = f64::from(delayed);
            (d + f64::from(weight) * (y - d)) as f32
        }
    }
}
