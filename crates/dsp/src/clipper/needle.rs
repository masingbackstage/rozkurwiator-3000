//! Needle stage (#57): a very short gain ride in front of the clipper's curve that turns an
//! isolated needle down as a whole.
//!
//! With oversampling the clipper works in residual form with anti-aliasing (ADAA, the
//! decimation filter): it removes only the part of the clip error that fits below Nyquist. A
//! needle one sample wide (the impulse of a linear analyser) has a clip error just as thin,
//! so an anti-aliased clipper cannot take its top off, by design: the decimation filter
//! low-passes the error, and the trim then pulls the leftover overshoot down with the rest. A
//! clipped impulse read −3 dB in the lows and +2 dB at 20 kHz (+12 dB over the threshold),
//! worse further up. A gain scales the needle as a whole: a scaled impulse.
//!
//! The stage runs at 2x and above only. At 1x the clip is memoryless (no ADAA, nothing to
//! anti-alias): it maps a needle to a scaled impulse by itself, and the stage would only
//! turn it down further (−0.7 dB at SHAPE 75%). Along an oversampling switch between 1x and
//! a higher factor it runs for the whole switch (a gain ramp along the crossfade lagged the
//! crossfade by the clipper's delay and let the oversampled path spread needles).
//!
//! ```text
//! p[n]   = max(x/c₊, −x/c₋, 0)                          level re the threshold
//! a[n]   = max(p[n − R..n − 1], p[n + 1..n + R])         the largest sample around it
//! r[n]   = max(p[n] / max(K·a[n], 1) − 1, 0)             excess of an isolated peak
//! g[n]   = 1 / (1 + box_W(slidingmax_W(r))[n])           ramps of W into and out of it
//! ```
//!
//! `R` is [`NEEDLE_RING_MS`], `K` [`NEEDLE_KNEE`] and `W` [`NEEDLE_RAMP_MS`]. Only a sample
//! that stands more than `K` above every other sample within `R` on both sides counts, and
//! it is turned down to `max(K·a, 1)`: to the threshold when it stands alone, so the curve
//! has nothing left to clip. A periodic wave always has another peak of about the same height
//! within `R` (every period up to 1 ms), so tones, a clipped bass or a sweep never reach
//! the stage, and nothing changes for them, bit for bit (`g = 1` exactly). Neither do noise
//! and noisy drums (white noise, snares, hats, cymbals): no peak of theirs stands `K` out of
//! its surroundings. What is left is a real click or an analyser's impulse.
//!
//! The stage looks `R + W − 1` samples ahead, which fits in the split's delay, so the
//! clipper's latency does not change. Its gain goes to the delayed input in front of the
//! curve and to the dry path, so the output is `g·x + e(g·x)`: a needle leaves as a scaled
//! impulse, without filtering and without a polarity change. The split's low band `L` was
//! computed from the input before the gain was known; the stage passes what the gain takes
//! off it, `LP((1 − g)·x)`, from the gains known so far (all taps but the first `R + W − 1`,
//! the far end of the filter's pre-ringing), so DETAIL's ride sees the needle turned down
//! as well. Without that, the low band of a needle 24 dB over the threshold rode over the
//! curve around it at DETAIL 100% (1x hard clip: −1.8 to +1.3 dB; SHAPE 0%: a −39 dB notch).

use super::envelope::HoldBox;
use super::split::Split;
use crate::util::DelayLine;

/// Radius of the surroundings a needle must stand out from, ms. One period of the lowest
/// frequency whose peaks could otherwise stand out of their own wave: a sine sampled at its
/// top has its next-largest sample within about `K` of it below about 3.6 kHz (48 kHz).
pub const NEEDLE_RING_MS: f64 = 1.0;
/// Length of the gain's ramp into and out of a needle, ms.
pub const NEEDLE_RAMP_MS: f64 = 0.1;
/// A needle has to stand this far above every other sample within the ring, and is turned
/// down to this multiple of the largest one (or to the threshold, if that is higher): 8 dB.
/// The peaks of noise stand out of their surroundings by less. 1 dB caught them all the time
/// and replaced part of the anti-aliased clip of noise, snares, hats and cymbals with a
/// base-rate gain, which filled the notches of a noise power ratio test by up to 3 dB. 6 dB
/// still rode about two peaks in 10 s of white noise, a decaying snare or a cymbal, 7 dB one
/// of the snare's and the cymbal's (`noise_and_drums_pass`).
pub const NEEDLE_KNEE: f64 = 2.511_886_431_509_580_6;

/// Samples handled at a time.
const PIECE: usize = 64;

/// The needle stage of one channel. Allocates only in [`Needle::new`].
#[derive(Debug, Clone)]
pub(crate) struct Needle {
    ring: usize,
    /// Sliding max of the level over `ring` samples.
    around: HoldBox,
    /// The last `ring + 2` levels and sliding maxima, newest at `pos`.
    level: Vec<f64>,
    max: Vec<f64>,
    pos: usize,
    /// Hold + box of the excess (the gain's ramps).
    env: HoldBox,
    /// The input, `lookahead` samples back (the sample the newest gain is for).
    x_delay: DelayLine,
    /// Lines the gain up with the split's output.
    align: DelayLine,
    /// The split's low-pass taps `lookahead..=2D`, and the last that many values of what the
    /// gain took off, `u = (1 − g)·x`, newest at `u_pos`.
    taps: Vec<f64>,
    u: Vec<f64>,
    u_pos: usize,
    /// Samples since `u` was last non-zero (the correction is 0 once all of `u` is).
    quiet: usize,
}

impl Needle {
    /// The stage for `sample_rate` in front of `split`: gains line up with its delayed
    /// output, low-band corrections with its high band.
    pub(crate) fn new(sample_rate: f32, split: &Split) -> Self {
        let fs = f64::from(sample_rate);
        let samples = |ms: f64| ((ms * 1e-3 * fs).round() as usize).max(1);
        let ring = samples(NEEDLE_RING_MS);
        let ramp = samples(NEEDLE_RAMP_MS);
        let mut around = HoldBox::new(ring);
        around.set_lengths(ring, 1);
        let mut env = HoldBox::new(ramp);
        env.set_lengths(ramp, ramp);
        let delay = split.delay();
        let lookahead = ring + ramp - 1;
        assert!(lookahead <= delay, "needle lookahead {lookahead} > {delay}");
        let line = |len: usize| {
            let mut d = DelayLine::new();
            d.allocate(len);
            d.set_delay(len);
            d
        };
        let taps: Vec<f64> = (lookahead..=2 * delay)
            .map(|k| f64::from(split.tap(k)))
            .collect();
        let mut needle = Self {
            ring,
            around,
            level: vec![0.0; ring + 2],
            max: vec![0.0; ring + 2],
            pos: 0,
            env,
            x_delay: line(lookahead),
            align: line(delay - lookahead),
            u: vec![0.0; taps.len()],
            taps,
            u_pos: 0,
            quiet: usize::MAX,
        };
        needle.reset();
        needle
    }

    /// Clears the state (gain 1).
    pub(crate) fn reset(&mut self) {
        self.around.reset();
        self.level.fill(0.0);
        self.max.fill(0.0);
        self.pos = 0;
        self.env.reset();
        self.x_delay.reset();
        self.align.reset();
        for _ in 0..=self.align.delay() {
            self.align.process(1.0);
        }
        self.u.fill(0.0);
        self.u_pos = 0;
        self.quiet = usize::MAX;
    }

    /// Pushes `x` (thresholds `cp`, `cn`, linear). Writes to `g` the gains for the split's
    /// delayed output and to `low` what they take off its low band (`LP((1 − g)·x)`, from
    /// the gains known so far). Returns whether any gain is below 1 or any correction is not 0;
    /// if not, `g` is all 1 and `low` all 0.
    pub(crate) fn process(
        &mut self,
        x: &[f32],
        cp: f64,
        cn: f64,
        g: &mut [f32],
        low: &mut [f32],
    ) -> bool {
        let (inv_p, inv_n) = (1.0 / cp, 1.0 / cn);
        let len = self.level.len();
        let ring = self.ring;
        let n = x.len().min(g.len()).min(low.len());
        let mut any = false;
        let mut start = 0;
        while start < n {
            let m = PIECE.min(n - start);
            let x = &x[start..start + m];
            let mut p = [0.0f64; PIECE];
            for (p, &v) in p[..m].iter_mut().zip(x) {
                let v = f64::from(v);
                *p = (v * inv_p).max(-v * inv_n).max(0.0);
            }
            // `ahead[k]`: the largest level of the `ring` samples up to k.
            let mut ahead = [0.0f64; PIECE];
            self.around.process_block(&p[..m], &mut ahead[..m]);
            let mut r = [0.0f64; PIECE];
            for ((r, &p), &ahead) in r[..m].iter_mut().zip(&p[..m]).zip(&ahead[..m]) {
                self.pos = if self.pos + 1 == len { 0 } else { self.pos + 1 };
                self.level[self.pos] = p;
                self.max[self.pos] = ahead;
                let back = |age: usize| {
                    let i = self.pos + len - age;
                    if i >= len { i - len } else { i }
                };
                // The sample `ring` back; the ring after it ends now, the one before it ended
                // one sample before it.
                let centre = self.level[back(ring)];
                let around = ahead.max(self.max[back(ring + 1)]);
                *r = (centre / (NEEDLE_KNEE * around).max(1.0) - 1.0).max(0.0);
            }
            let mut env = [0.0f64; PIECE];
            self.env.process_block(&r[..m], &mut env[..m]);
            let out = g[start..start + m]
                .iter_mut()
                .zip(&mut low[start..start + m]);
            for ((g, low), (&e, &x)) in out.zip(env[..m].iter().zip(x)) {
                // The gain for the sample `lookahead` back.
                let x_back = f64::from(self.x_delay.process(x));
                let gain = if e > 0.0 { 1.0 / (1.0 + e) } else { 1.0 };
                *g = self.align.process(gain as f32);
                *low = self.correction((1.0 - gain) * x_back);
                any |= *g < 1.0 || *low != 0.0;
            }
            start += m;
        }
        any
    }

    /// Pushes `u` and returns `Σ taps[i]·u[n − i]` (0 once the last non-zero `u` has left).
    #[inline]
    fn correction(&mut self, u: f64) -> f32 {
        let len = self.u.len();
        self.u_pos = if self.u_pos + 1 == len {
            0
        } else {
            self.u_pos + 1
        };
        self.u[self.u_pos] = u;
        if u != 0.0 {
            self.quiet = 0;
        } else if self.quiet < len {
            self.quiet += 1;
        }
        if self.quiet >= len {
            return 0.0;
        }
        // `u[u_pos]` is the newest and goes with `taps[0]`; older ones run backwards.
        let (newer, older) = self.u.split_at(self.u_pos + 1);
        let mut sum = 0.0;
        for (t, &u) in self
            .taps
            .iter()
            .zip(newer.iter().rev().chain(older.iter().rev()))
        {
            sum += t * u;
        }
        sum as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const FS: f32 = 48_000.0;
    const DELAY: usize = 96;

    fn gains(x: &[f32]) -> Vec<f32> {
        let mut needle = Needle::new(FS, &Split::new(FS, 100));
        let mut g = vec![0.0; x.len()];
        let mut low = vec![0.0; x.len()];
        for ((x, g), low) in x
            .chunks(100)
            .zip(g.chunks_mut(100))
            .zip(low.chunks_mut(100))
        {
            needle.process(x, 1.0, 1.0, g, low);
        }
        g
    }

    /// An impulse over the threshold leaves at exactly the threshold, lined up with the
    /// delayed signal.
    #[test]
    fn an_impulse_is_turned_down_to_the_threshold() {
        for amp in [1.5f32, 4.0, -16.0] {
            let mut x = vec![0.0f32; 1_000];
            x[300] = amp;
            let g = gains(&x);
            let at = 300 + DELAY;
            assert!((g[at] * amp.abs() - 1.0).abs() < 1e-6, "{amp}: {}", g[at]);
            let ramp = (f64::from(FS) * NEEDLE_RAMP_MS * 1e-3).round() as usize;
            for (i, &g) in g.iter().enumerate() {
                if i + ramp <= at || i >= at + ramp {
                    assert_eq!(g, 1.0, "{amp}: sample {i}");
                }
            }
        }
    }

    /// Below the threshold, nothing happens.
    #[test]
    fn a_quiet_impulse_passes() {
        let mut x = vec![0.0f32; 1_000];
        x[300] = 0.99;
        assert!(gains(&x).iter().all(|&g| g == 1.0));
    }

    /// Tones and a log sweep far over the threshold never reach the stage: every peak has a
    /// neighbour of about its height within the ring.
    #[test]
    fn periodic_waves_pass() {
        let n = 48_000;
        let mut signals: Vec<Vec<f32>> = [40.0, 94.2, 997.0, 3_001.0, 7_001.0, 12_007.0, 19_997.0]
            .iter()
            .map(|&f| {
                (0..n)
                    .map(|i| (8.0 * (TAU * f * i as f64 / f64::from(FS)).sin()) as f32)
                    .collect()
            })
            .collect();
        let k = (20_000.0f64 / 20.0).ln() / n as f64;
        signals.push(
            (0..n)
                .map(|i| {
                    let ph = TAU * 20.0 * ((k * i as f64).exp() - 1.0) / k / f64::from(FS);
                    (8.0 * ph.sin()) as f32
                })
                .collect(),
        );
        for (s, x) in signals.iter().enumerate() {
            assert!(gains(x).iter().all(|&g| g == 1.0), "signal {s}");
        }
    }

    /// Gaussian noise from a fixed seed (Box–Muller).
    fn noise(n: usize, seed: u64) -> Vec<f64> {
        let mut state = seed;
        let mut uniform = move || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((state >> 11) as f64 + 0.5) / (1u64 << 53) as f64
        };
        (0..n)
            .map(|_| (-2.0 * uniform().ln()).sqrt() * (TAU * uniform()).cos())
            .collect()
    }

    /// Noise and noise-like drums far over the threshold never reach the stage either: no
    /// peak stands 8 dB over everything within the ring. With a 1 dB knee the stage rode
    /// 17 532 samples of this white noise alone, with a base-rate gain in place of the
    /// anti-aliased clip, and filled the notches of a noise power ratio test (wideband
    /// noise, Push +4, 8x: −37.2 → −35.4 dB); with 6 dB still 18 samples of it, and of the
    /// snare and the cymbal.
    #[test]
    fn noise_and_drums_pass() {
        let n = 10 * 48_000;
        let fs = f64::from(FS);
        let white = noise(n, 1);
        let hiss = noise(n, 2);
        let period = 12_000;
        let mut signals: Vec<(&str, Vec<f32>)> = Vec::new();
        for rms in [0.4, 1.0, 4.0] {
            signals.push((
                "white noise",
                white.iter().map(|v| (rms * v) as f32).collect(),
            ));
        }
        // Hats: differenced noise (a 6 dB/oct tilt up), 40 ms decays.
        let hats = (0..n)
            .map(|i| {
                let t = (i % (period / 2)) as f64 / fs;
                let d = hiss[i] - if i > 0 { hiss[i - 1] } else { 0.0 };
                (3.0 * d * (-t / 0.04).exp()) as f32
            })
            .collect();
        signals.push(("hats", hats));
        // Snare: a 190 Hz body and noise, 120 ms decay, every 250 ms from silence.
        let snare = (0..n)
            .map(|i| {
                let t = (i % period) as f64 / fs;
                let body = (TAU * 190.0 * t).sin();
                (6.0 * (body + 1.5 * white[i]) * (-t / 0.12).exp()) as f32
            })
            .collect();
        signals.push(("snare", snare));
        // Cymbal: noise with a slow 1.5 s decay, crashed every 2 s.
        let cymbal = (0..n)
            .map(|i| {
                let t = (i % 96_000) as f64 / fs;
                let d = hiss[i] - if i > 0 { 0.5 * hiss[i - 1] } else { 0.0 };
                (5.0 * d * (-t / 1.5).exp()) as f32
            })
            .collect();
        signals.push(("cymbal", cymbal));
        for (name, x) in &signals {
            let g = gains(x);
            let hit = g.iter().filter(|&&g| g != 1.0).count();
            assert_eq!(hit, 0, "{name}: {hit} samples ridden");
        }
    }
}
