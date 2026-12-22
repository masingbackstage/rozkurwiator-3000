//! TRANSPARENT CLIP (#27, experimental): the clipper's other mode, a fast gain ride instead of
//! a curve.
//!
//! A clipper cuts the wave at the threshold, so a low note leaves as a square with harmonics
//! up to the top of the band. This stage turns the wave down around each peak instead and
//! keeps its shape:
//!
//! ```text
//! p[n] = max(|L|, |R|, T) / T                      (stereo linked, 1 below the threshold)
//! r[n] = max(p[n], 1 + (r[n−1] − 1)·a)             (instant attack, release SPEED)
//! e_W[n] = box(slidingmax(r, W), W)                (lookahead window W)
//! e = (1 − s)·e_1ms + s·e_0.25ms                   (s = SPEED, both lined up with x)
//! y[n] = x[n − L] / e[n]
//! ```
//!
//! Each `e_W`, so any mix of them, is at least `p` of the sample it is applied to: sample peaks never pass `T` in the
//! steady state, and the gain moves in ramps, never in steps.
//! No filter touches the signal: below the threshold the output is the delayed input,
//! bit-exact.
//!
//! SPEED sets the release ([`release_ms`]). Slow (0%), the gain stays down between the peaks
//! of a bass note and a sine leaves as a sine; fast (100%), it recovers within the half-wave,
//! so the sides get steep and the tops stay rounded: closer to a clipper, denser and louder.
//!
//! The stage works at the base rate and
//! fits inside the detail clipper's latency `L`, which does not change. While it runs alone,
//! the detail clipper is off and only delays. Switching modes runs both side by side and mixes
//! their finished outputs over [`FADE_MS`](super::FADE_MS), each at `T` or below, so the limiter
//! never sees the unclipped signal in between; the engine keeps the outgoing stage running until
//! the incoming one is ready. What an inter-sample peak leaves above `T` is up to the limiter
//! and TP safety.

use super::FADE_MS;
use super::envelope::HoldBox;
use crate::util::DelayLine;

/// Lookahead window at SPEED 0%, the length of the gain's ramp into a peak, ms.
pub const WINDOW_SLOW_MS: f64 = 1.0;
/// Lookahead window at SPEED 100%, ms. With 1 ms the gain cannot follow a hard-driven bass
/// wave through its zero crossings, and 100% would stay close to a sine.
pub const WINDOW_FAST_MS: f64 = 0.25;
/// Release time constant at SPEED 0%, ms.
pub const RELEASE_SLOW_MS: f64 = 120.0;
/// Release time constant at SPEED 100%, ms.
pub const RELEASE_FAST_MS: f64 = 0.25;

/// Time constant of the window mix when SPEED moves, ms.
const SMOOTH_MS: f64 = 20.0;

/// Frames handled at a time.
const PIECE: usize = 64;

/// Release time constant for a SPEED in percent (`0..=100`), ms: logarithmic between
/// [`RELEASE_SLOW_MS`] and [`RELEASE_FAST_MS`].
pub fn release_ms(speed: f32) -> f64 {
    RELEASE_SLOW_MS * (RELEASE_FAST_MS / RELEASE_SLOW_MS).powf(speed_share(speed))
}

/// SPEED as `0..=1`.
fn speed_share(speed: f32) -> f64 {
    if speed.is_finite() {
        f64::from(speed / 100.0).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// The gain ride. [`TransparentClip::gains`] looks at the input, [`TransparentClip::apply`]
/// turns down the same block of the delayed input and mixes it with the detail clipper's output.
#[derive(Debug, Clone)]
pub struct TransparentClip {
    sample_rate: f64,
    /// Released level above the threshold, `r − 1`.
    excess: f64,
    decay: f64,
    /// Envelopes with the slow and the fast window, and the delays that line them up with the
    /// signal behind the clipper's latency.
    env: [HoldBox; 2],
    align: [DelayLine; 2],
    /// Share of the fast window (smoothed) and its target.
    mix: f64,
    mix_target: f64,
    mix_coef: f64,
    gain: Vec<f32>,
    weights: Vec<f32>,
    /// Weight of the ride against the detail clipper, `0..=1` (fade between the modes).
    weight: f32,
    weight_step: f32,
    on: bool,
    speed: f32,
    fresh: bool,
}

impl TransparentClip {
    /// Allocates for `sample_rate`, blocks of up to `max_block` frames and a signal delayed by
    /// `latency` samples (the detail clipper's).
    pub fn new(sample_rate: f32, max_block: usize, latency: usize) -> Self {
        let fs = f64::from(sample_rate);
        // An envelope lags its input by `window − 1`; that has to fit the latency.
        let window = |ms: f64| ((ms * 1e-3 * fs).round() as usize).clamp(1, latency + 1);
        let windows = [window(WINDOW_SLOW_MS), window(WINDOW_FAST_MS)];
        let env = windows.map(|w| {
            let mut env = HoldBox::new(w);
            env.set_lengths(w, w);
            env
        });
        let align = windows.map(|w| {
            let mut d = DelayLine::new();
            d.allocate(latency + 1 - w);
            d.set_delay(latency + 1 - w);
            d
        });
        let mut s = Self {
            sample_rate: fs,
            excess: 0.0,
            decay: 0.0,
            env,
            align,
            mix: 0.0,
            mix_target: 0.0,
            mix_coef: 1.0 - (-1.0 / (SMOOTH_MS * 1e-3 * fs)).exp(),
            gain: vec![1.0; max_block.max(1)],
            weights: vec![0.0; max_block.max(1)],
            weight: 0.0,
            weight_step: (1.0 / (FADE_MS * 1e-3 * fs)) as f32,
            on: false,
            speed: f32::NAN,
            fresh: true,
        };
        s.set_params(false, 50.0);
        s.reset();
        s
    }

    /// Switches the ride and sets SPEED (percent). Real-time safe.
    pub fn set_params(&mut self, on: bool, speed: f32) {
        self.on = on;
        if speed.to_bits() != self.speed.to_bits() {
            self.speed = speed;
            self.mix_target = speed_share(speed);
            self.decay = (-1.0 / (release_ms(speed) * 1e-3 * self.sample_rate)).exp();
        }
    }

    /// Weight of the ride after the last block: 0 when only the detail clipper is heard, 1 when
    /// only the ride is.
    pub fn weight(&self) -> f32 {
        self.weight
    }

    /// Clears the state; the next setting applies without a fade. Real-time safe.
    pub fn reset(&mut self) {
        self.excess = 0.0;
        self.env.iter_mut().for_each(HoldBox::reset);
        // The envelope of silence is 1, but the cleared windows hold 0: a partial window
        // would average below the peak in it. Fill them.
        for (env, align) in self.env.iter_mut().zip(&mut self.align) {
            for _ in 0..2 * env.hold() {
                env.process_block(&[1.0], &mut [0.0]);
            }
            for _ in 0..=align.delay() {
                align.process(1.0);
            }
        }
        self.fresh = true;
    }

    /// Computes the gains for a block from the clipper's input and threshold (linear). Runs in
    /// both modes, so switching to this one starts from a settled envelope.
    pub fn gains(&mut self, left: &[f32], right: &[f32], threshold: f32) {
        let n = left.len().min(right.len()).min(self.gain.len());
        if self.fresh {
            self.weight = if self.on { 1.0 } else { 0.0 };
            self.mix = self.mix_target;
            self.fresh = false;
        }
        let inv = 1.0 / f64::from(threshold.max(1e-6));
        let target = if self.on { 1.0 } else { 0.0 };
        let mut start = 0;
        while start < n {
            let len = PIECE.min(n - start);
            let mut level = [0.0f64; PIECE];
            let (mut slow, mut fast) = ([0.0f64; PIECE], [0.0f64; PIECE]);
            let x = left[start..].iter().zip(&right[start..]);
            for (p, (&l, &r)) in level[..len].iter_mut().zip(x) {
                let over = f64::from(l.abs().max(r.abs())) * inv - 1.0;
                self.excess = (self.excess * self.decay).max(over).max(0.0);
                if self.excess < 1e-9 {
                    self.excess = 0.0;
                }
                *p = 1.0 + self.excess;
            }
            self.env[0].process_block(&level[..len], &mut slow[..len]);
            self.env[1].process_block(&level[..len], &mut fast[..len]);
            let env = slow.iter().zip(&fast);
            let out = self.gain[start..start + len]
                .iter_mut()
                .zip(&mut self.weights[start..start + len]);
            for ((g, w), (&slow, &fast)) in out.zip(env) {
                let slow = f64::from(self.align[0].process(slow as f32));
                let fast = f64::from(self.align[1].process(fast as f32));
                let d = self.mix_target - self.mix;
                self.mix = if d.abs() < 1e-6 {
                    self.mix_target
                } else {
                    self.mix + self.mix_coef * d
                };
                *g = (1.0 / (slow + self.mix * (fast - slow))) as f32;
                self.weight = if self.weight < target {
                    (self.weight + self.weight_step).min(target)
                } else {
                    (self.weight - self.weight_step).max(target)
                };
                *w = self.weight;
            }
            start += len;
        }
    }

    /// Mixes the ride into the detail clipper's output `left`, `right`. `dry` is the clipper's
    /// input delayed by its latency; the gains are those of the last
    /// [`TransparentClip::gains`] call. Returns the ride's largest gain reduction, dB, positive.
    pub fn apply(&self, left: &mut [f32], right: &mut [f32], dry: [&[f32]; 2]) -> f32 {
        let mut lowest = 1.0f32;
        for (i, (l, r)) in left.iter_mut().zip(right.iter_mut()).enumerate() {
            let (g, w) = (self.gain[i], self.weights[i]);
            if w == 0.0 {
                continue;
            }
            let (ride_l, ride_r) = (dry[0][i] * g, dry[1][i] * g);
            if w == 1.0 {
                (*l, *r) = (ride_l, ride_r);
            } else {
                *l += w * (ride_l - *l);
                *r += w * (ride_r - *r);
            }
            lowest = lowest.min(g);
        }
        -20.0 * lowest.max(1e-6).log10()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f32 = 48_000.0;
    const LATENCY: usize = 217;

    /// Runs `x` (both channels) at threshold 1 and returns the output without the latency.
    fn run(x: &[f32], speed: f32) -> Vec<f32> {
        let mut t = TransparentClip::new(FS, 256, LATENCY);
        t.set_params(true, speed);
        let mut delayed = vec![0.0; LATENCY];
        delayed.extend_from_slice(x);
        let mut input = x.to_vec();
        input.resize(delayed.len(), 0.0);
        let mut right = delayed.clone();
        for ((i, l), r) in input
            .chunks(256)
            .zip(delayed.chunks_mut(256))
            .zip(right.chunks_mut(256))
        {
            t.gains(i, i, 1.0);
            let dry = l.to_vec();
            t.apply(l, r, [&dry, &dry]);
        }
        assert_eq!(delayed, right);
        delayed.split_off(LATENCY)
    }

    fn sine(freq: f64, amp: f64, len: usize) -> Vec<f32> {
        let w = std::f64::consts::TAU * freq / f64::from(FS);
        (0..len)
            .map(|i| (amp * (w * i as f64).sin()) as f32)
            .collect()
    }

    fn crest_db(y: &[f32]) -> f64 {
        let peak = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let ms = y.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / y.len() as f64;
        20.0 * (f64::from(peak) / ms.sqrt()).log10()
    }

    #[test]
    fn quiet_signals_pass_bit_exact() {
        let x = sine(997.0, 0.999, 10_000);
        assert_eq!(run(&x, 50.0), x);
    }

    #[test]
    fn peaks_stay_at_the_threshold() {
        // Bursts and noise from the first sample on, far over the threshold.
        let mut seed = 1u32;
        let x: Vec<f32> = (0..40_000)
            .map(|i| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let n = (seed >> 8) as f32 / 8_388_608.0 - 1.0;
                n * if i % 5_000 < 700 { 20.0 } else { 0.8 }
            })
            .collect();
        for speed in [0.0, 50.0, 100.0] {
            let peak = run(&x, speed).iter().fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(peak <= 1.0 + 1e-6, "SPEED {speed}: {peak}");
        }
    }

    /// SPEED 0% leaves a loud bass sine a sine (crest 3.01 dB), 100% makes it denser without
    /// the flat top of a clipper.
    #[test]
    fn speed_goes_from_sine_to_dense() {
        let x = sine(99.6, 10f64.powf(24.0 / 20.0), 96_000);
        let crest = |speed| crest_db(&run(&x, speed)[48_000..]);
        let (slow, mid, fast) = (crest(0.0), crest(50.0), crest(100.0));
        eprintln!("crest at SPEED 0/50/100: {slow:.2} {mid:.2} {fast:.2} dB");
        assert!(slow > 2.7, "{slow}");
        assert!(slow > mid && mid > fast, "{slow} {mid} {fast}");
        assert!(fast < 1.5, "{fast}");
    }

    #[test]
    fn switching_fades() {
        let x = sine(99.6, 4.0, 4_800);
        let mut t = TransparentClip::new(FS, 256, LATENCY);
        t.set_params(false, 50.0);
        t.gains(&x[..256], &x[..256], 1.0);
        assert_eq!(t.weight(), 0.0);
        t.set_params(true, 50.0);
        let mut last = 0.0f32;
        for c in x[256..].as_chunks::<256>().0 {
            t.gains(c, c, 1.0);
            for &w in &t.weights {
                assert!((w - last).abs() < 0.003, "{last} -> {w}");
                last = w;
            }
        }
        assert_eq!(last, 1.0);
    }

    #[test]
    fn speed_is_logarithmic() {
        assert!((release_ms(0.0) - RELEASE_SLOW_MS).abs() < 1e-9);
        assert!((release_ms(100.0) - RELEASE_FAST_MS).abs() < 1e-9);
        let mid = (RELEASE_SLOW_MS * RELEASE_FAST_MS).sqrt();
        assert!((release_ms(50.0) - mid).abs() < 1e-9);
    }
}
