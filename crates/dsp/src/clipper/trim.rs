//! Trim: lookahead correction that removes the overshoot the clipper's decimation filter
//! leaves behind (PLAN.md §3).
//!
//! A BS.1770 4x [`TruePeakDetector`] reports, for each inter-sample interval, the largest
//! value of the reconstructed signal on each side: positive peaks go to the positive side,
//! negative ones to the negative side, whatever the signs of the interval's two samples (the
//! reconstruction can cross zero between samples of one sign). Across a sign change the
//! larger of the two counts for both sides. A sample's own value always counts for its own
//! side. Four hold + box envelopes ([`TRIM_MS`] lookahead) follow, per side, the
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
//! the size of the correction, on top of the [`INTERP_TOLERANCE_DB`] it leaves alone: at most
//! 0.034 dB together on the test corpus at 1x–16x (`tests/clipper.rs`), up to 0.1 dB on white
//! noise just over the threshold at 1x.
//!
//! Anything at or below the target everywhere in the window (between samples: up to
//! [`INTERP_TOLERANCE_DB`] above it) passes unchanged (`s = 0`, `g = 1` exactly).
//!
//! On steady high tones the gain follows the detector's reading, which beats slowly against
//! the sample grid, so it adds small sidebands (-38 dB re the tone on a clipped 12 kHz sine,
//! -50 to -56 dB at 5–7 kHz). That is a property of any sample-grid true-peak control; the
//! limiter after the trim (M4) behaves the same way.

use super::envelope::HoldBox;
use crate::true_peak::{BS1770_PHASES, TruePeakDetector};

/// Lookahead (and ramp length) of the correction, ms.
pub const TRIM_MS: f64 = 0.5;

/// Interpolated values may pass the target by this much before the trim acts, dB; sample peaks
/// may not. The BS.1770 filter's phases have DC gains up to 1.0019, so a clean flat top at the
/// target reads up to +0.018 dB. Correcting that put a small bump on every flat top, placed on
/// the sample grid instead of the signal's own period: inharmonic products at -95 dB on a bass
/// note at Push +24 dB that no oversampling factor could lower (#20). The limiter takes these
/// 0.02 dB with a steady gain instead. The tolerance closes between this and twice this much
/// overshoot: a larger one is corrected in full.
pub const INTERP_TOLERANCE_DB: f64 = 0.025;

/// Samples per internal pass of [`Trim::process_block`].
const TRIM_CHUNK: usize = 64;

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
    /// [`INTERP_TOLERANCE_DB`] as a fraction of the target.
    tolerance: f32,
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
            tolerance: (10f64.powf(INTERP_TOLERANCE_DB / 20.0) - 1.0) as f32,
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
        let mut y = [x];
        self.process_block(&mut y, target, &[weight], true);
        y[0]
    }

    /// [`Trim::process_sample_weighted`] over a block in place, with `weights[i]` for
    /// `x[i]`, or weight 0 everywhere when `active` is false.
    pub fn process_block(&mut self, x: &mut [f32], target: f32, weights: &[f32], active: bool) {
        let n = x.len().min(weights.len());
        let mut start = 0;
        while start < n {
            let m = TRIM_CHUNK.min(n - start);
            self.process_chunk(
                &mut x[start..start + m],
                target,
                &weights[start..start + m],
                active,
            );
            start += m;
        }
    }

    fn process_chunk(&mut self, x: &mut [f32], target: f32, weights: &[f32], active: bool) {
        let m = x.len();
        let t = f64::from(target);
        let tolerance = target * self.tolerance;
        let len = self.ring.len();
        let past = |ring: &[f32], pos: usize, age: usize| {
            let i = pos + len - age;
            ring[if i >= len { i - len } else { i }]
        };
        // Envelope inputs: excess over the target and peak, per side; and the delayed input.
        let mut env_in = [[0.0f64; TRIM_CHUNK]; 4];
        let mut delayed = [0.0f32; TRIM_CHUNK];
        let mut tp = [[0.0f32; TRIM_CHUNK]; 3];
        let [tp_s, tp_hi, tp_lo] = &mut tp;
        self.detector
            .process_block_signed(x, &mut tp_s[..m], &mut tp_hi[..m], &mut tp_lo[..m]);
        for (k, &xk) in x.iter().enumerate() {
            self.pos += 1;
            if self.pos == len {
                self.pos = 0;
            }
            self.ring[self.pos] = xk;
            // The detector's values cover the interval (n − lat − 1, n − lat]: the sample
            // `x[n − lat]` and the largest interpolated value of each sign. Samples of one sign
            // do not make the interval one-signed: between them the reconstruction can cross
            // zero, and once the shift lifts the other side that crossing becomes the peak.
            let a = tp_s[k];
            let b = past(&self.ring, self.pos, self.det_latency + 1);
            let forgive = |v: f32| {
                let over = v - target;
                if over <= 0.0 || over >= 2.0 * tolerance {
                    v
                } else {
                    target + 2.0 * (over - tolerance).max(0.0)
                }
            };
            let (hi, lo) = (forgive(tp_hi[k]), forgive(tp_lo[k]));
            let (mut pp, mut pn) = (hi.max(a), lo.max(-a));
            // Across a sign change the peak counts for both sides. That is not needed for the
            // bound, but the gain it brings covers the shift's variation under the
            // interpolator's side lobes (without it, 48 kHz 8x/16x read 0.036 dB instead of
            // 0.017 dB over T on the full matrix in `tests/clipper.rs`).
            if a * b < 0.0 {
                pp = pp.max(pn);
                pn = pp;
            }
            let (pp, pn) = (f64::from(pp), f64::from(pn));
            // A shift `s` moves a detector phase by `G·s`, with `G` its DC gain (0.973 to 1.002
            // for the BS.1770 filter). Excess is scaled by `1/G_min` so every phase comes down
            // by at least the excess.
            env_in[0][k] = (pp - t) / self.dc_min;
            env_in[1][k] = (pn - t) / self.dc_min;
            env_in[2][k] = pp;
            env_in[3][k] = pn;
            delayed[k] = past(&self.ring, self.pos, self.det_latency + self.lookahead);
        }
        let mut env = [[0.0f64; TRIM_CHUNK]; 4];
        for (i, e) in self.excess.iter_mut().chain(&mut self.peak).enumerate() {
            e.process_block(&env_in[i][..m], &mut env[i][..m]);
        }
        let [ep, en, peak_p, peak_n] = &env;
        for (k, (y, &w)) in x.iter_mut().zip(weights).enumerate() {
            let delayed = delayed[k];
            let weight = if active { w } else { 0.0 };
            if weight <= 0.0 {
                *y = delayed;
                continue;
            }
            let (ep, en) = (ep[k], en[k]);
            let s = en - ep;
            // Upper bounds of every phase after the shift: pushed up by at most `G_max`,
            // pulled down by at least `G_min`.
            let worst = (peak_p[k] + self.dc_max * en - self.dc_min * ep)
                .max(peak_n[k] + self.dc_max * ep - self.dc_min * en);
            let v = f64::from(delayed) + s;
            let v = if worst > t { v * (t / worst) } else { v };
            *y = if weight >= 1.0 {
                v as f32
            } else {
                let d = f64::from(delayed);
                (d + f64::from(weight) * (v - d)) as f32
            };
        }
    }
}
