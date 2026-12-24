//! TRANSPARENT CLIP (#27, experimental): the clipper's other mode, a fast gain ride instead of
//! a curve.
//!
//! A clipper cuts the wave at the threshold, so a low note leaves as a square with harmonics
//! up to the top of the band. This stage turns the wave down around each peak instead and
//! keeps its shape:
//!
//! ```text
//! p[n] = max(|L|, |R|, T) / T                      (stereo linked, 1 below the threshold)
//! e_W[n] = box(slidingmax(p, W), W)                (lookahead window W, lined up with x)
//! e = e_Wk + f·(e_Wk+1 − e_Wk)                     (SPEED picks two neighbouring windows)
//! y[n] = x[n − L] / e[n]
//! ```
//!
//! Each `e_W`, so any mix of them, is at least `p` of the sample it is applied to: sample peaks
//! never pass `T` in the steady state, and the gain moves in ramps, never in steps.
//! No filter touches the signal: below the threshold the output is the delayed input,
//! bit-exact, and an impulse leaves as a scaled impulse (a flat line in a linear analyser).
//!
//! There is no separate release (#58): the gain comes back within the window, `W` down into a
//! peak and `W` back up after it. A one-pole release of 2–30 ms (5.5 ms at the old SPEED 50) pulled the
//! whole mix down at every kick and let it back up a few milliseconds later, which is heard as
//! level jumping between hits, a limiter with a fast release. A gain that recovers within the
//! window acts on the wave itself instead, as Flatline's CLIP+ does (2.9 ms at its Speed 0,
//! 0.65 ms at 50). Holding the gain for a bass period and releasing slowly (10–25 ms, then
//! 50–150 ms) pumped more and cost 0.7–3 LU.
//!
//! SPEED sets the window ([`window_ms`]): 3 ms at 0%, the cleanest, where the gain spans whole
//! peaks of a bass note; 0.65 ms at 50%, where a kick + bass + pad mix moves least; 0.14 ms at
//! 100%, closest to a clipper, denser and louder.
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

/// Lookahead window at SPEED 0%, ms: down into a peak and back up in 3 ms each.
pub const WINDOW_SLOW_MS: f64 = 3.0;
/// Lookahead window at SPEED 100%, ms.
pub const WINDOW_FAST_MS: f64 = 0.14;

/// Windows run side by side, at SPEED 0, 25, 50, 75 and 100%; SPEED in between mixes the two
/// nearest.
const WINDOWS: usize = 5;

/// Time constant of the window mix when SPEED moves, ms.
const SMOOTH_MS: f64 = 20.0;

/// Frames handled at a time.
const PIECE: usize = 64;

/// Lookahead window for a SPEED in percent (`0..=100`), ms: logarithmic between
/// [`WINDOW_SLOW_MS`] and [`WINDOW_FAST_MS`].
pub fn window_ms(speed: f32) -> f64 {
    WINDOW_SLOW_MS * (WINDOW_FAST_MS / WINDOW_SLOW_MS).powf(speed_share(speed))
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
    /// Envelopes with the windows of SPEED 0, 25, 50, 75 and 100%, and the delays that line
    /// them up with the signal behind the clipper's latency.
    env: [HoldBox; WINDOWS],
    align: [DelayLine; WINDOWS],
    /// SPEED as `0..=1` (smoothed) and its target.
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
        let windows: [usize; WINDOWS] =
            std::array::from_fn(|k| window(window_ms((100 * k / (WINDOWS - 1)) as f32)));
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
        }
    }

    /// Weight of the ride after the last block: 0 when only the detail clipper is heard, 1 when
    /// only the ride is.
    pub fn weight(&self) -> f32 {
        self.weight
    }

    /// Clears the state; the next setting applies without a fade. Real-time safe.
    pub fn reset(&mut self) {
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
            let mut env = [[0.0f64; PIECE]; WINDOWS];
            let x = left[start..].iter().zip(&right[start..]);
            for (p, (&l, &r)) in level[..len].iter_mut().zip(x) {
                *p = (f64::from(l.abs().max(r.abs())) * inv).max(1.0);
            }
            for (box_, out) in self.env.iter_mut().zip(&mut env) {
                box_.process_block(&level[..len], &mut out[..len]);
            }
            let out = self.gain[start..start + len]
                .iter_mut()
                .zip(&mut self.weights[start..start + len]);
            for (i, (g, w)) in out.enumerate() {
                let e: [f64; WINDOWS] =
                    std::array::from_fn(|k| f64::from(self.align[k].process(env[k][i] as f32)));
                let d = self.mix_target - self.mix;
                self.mix = if d.abs() < 1e-6 {
                    self.mix_target
                } else {
                    self.mix + self.mix_coef * d
                };
                let pos = self.mix * (WINDOWS - 1) as f64;
                let k = (pos as usize).min(WINDOWS - 2);
                let f = pos - k as f64;
                *g = (1.0 / (e[k] + f * (e[k + 1] - e[k]))) as f32;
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

    /// SPEED 0% leaves a loud bass sine close to a sine (crest 3.01 dB), 100% makes it denser
    /// without the flat top of a clipper. Measured: 2.88, 1.79 and 0.65 dB at 0, 50 and 100%.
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

    /// No release (#58): a click far over the threshold leaves as a scaled click, and the
    /// signal around it is untouched beyond one window on either side. The old 5.5 ms release
    /// at SPEED 50 held the gain more than 0.1 dB down for 35 ms after this click.
    #[test]
    fn the_gain_comes_back_within_the_window() {
        for speed in [0.0, 50.0, 100.0] {
            let w = (window_ms(speed) * 1e-3 * f64::from(FS)).round() as usize;
            let mut x = sine(997.0, 0.5, 9_600);
            let at = 4_800;
            x[at] = 8.0;
            let y = run(&x, speed);
            assert!((y[at] - 1.0).abs() < 1e-6, "SPEED {speed}: {}", y[at]);
            for (i, (a, b)) in x.iter().zip(&y).enumerate() {
                if i.abs_diff(at) >= w {
                    assert_eq!(
                        a,
                        b,
                        "SPEED {speed}, {} samples from the click",
                        i.abs_diff(at)
                    );
                }
            }
        }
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
        assert!((window_ms(0.0) - WINDOW_SLOW_MS).abs() < 1e-9);
        assert!((window_ms(100.0) - WINDOW_FAST_MS).abs() < 1e-9);
        let mid = (WINDOW_SLOW_MS * WINDOW_FAST_MS).sqrt();
        assert!((window_ms(50.0) - mid).abs() < 1e-9);
        assert!((mid - 0.65).abs() < 0.01, "{mid}");
    }
}
