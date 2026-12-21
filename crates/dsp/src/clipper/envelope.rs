//! Hold + box lookahead envelope.
//!
//! A sliding maximum over `hold` samples followed by a moving average over `boxlen` samples.
//! With `hold ≥ boxlen`, the output at sample `n` is at least the input at every sample in
//! `[n − hold + 1, n − boxlen + 1]`: each of the `boxlen` held values being averaged covers
//! all of them. Delaying the signal the envelope protects by `boxlen − 1` samples (or more,
//! up to `hold − 1`) therefore gives a smooth envelope that is never below it, which ramps up
//! over `boxlen` samples ahead of a peak and down after it.
//!
//! The average is kept as an exact integer running sum of values in fixed point (rounded up,
//! 2^-40 resolution), so it never drifts and returns to exactly 0 after silence.

/// Fixed-point scale of the running sum.
const SCALE: f64 = (1u64 << 40) as f64;
/// Inputs are clamped to this, which keeps the sum far from overflow for any window.
const MAX_VALUE: f64 = 4096.0;

/// Sliding max then moving average, for non-negative inputs. Allocates only in
/// [`HoldBox::new`].
///
/// The sliding max uses the van Herk / Gil-Werman scheme: the input is cut into blocks of
/// `hold` samples; the max over the window ending at sample `i` is the max of the running
/// prefix max of `i`'s block and the suffix max of the previous block from the window's
/// start. That is two comparisons per sample plus one backward pass per block, with no
/// data-dependent loops (a monotone deque needs about as many, but branches unpredictably).
/// The result is the exact sliding max either way.
#[derive(Debug, Clone)]
pub(crate) struct HoldBox {
    hold: usize,
    boxlen: usize,
    /// The current block's values, `hold` of them used.
    block: Vec<i64>,
    /// Suffix maxima of the previous block: `suffix[j] = max(prev[j..hold])`.
    suffix: Vec<i64>,
    /// Position in the current block and its running max.
    pos: usize,
    prefix: i64,
    /// The last `boxlen` held values and their sum.
    ring: Vec<i64>,
    ring_pos: usize,
    sum: i64,
    inv_box: f64,
}

impl HoldBox {
    /// Allocates for windows up to `capacity` samples.
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let mut env = Self {
            hold: 1,
            boxlen: 1,
            block: vec![0; capacity],
            suffix: vec![0; capacity + 1],
            pos: 0,
            prefix: 0,
            ring: vec![0; capacity],
            ring_pos: 0,
            sum: 0,
            inv_box: 1.0,
        };
        env.set_lengths(1, 1);
        env
    }

    /// Sets the window lengths (clamped to the capacity, `boxlen ≤ hold`) and clears the
    /// state.
    pub(crate) fn set_lengths(&mut self, hold: usize, boxlen: usize) {
        let cap = self.ring.len();
        self.hold = hold.clamp(1, cap);
        self.boxlen = boxlen.clamp(1, self.hold);
        self.inv_box = 1.0 / (self.boxlen as f64 * SCALE);
        self.reset();
    }

    /// Clears the state.
    pub(crate) fn reset(&mut self) {
        self.block.fill(0);
        self.suffix.fill(0);
        self.pos = 0;
        self.prefix = 0;
        self.ring.fill(0);
        self.ring_pos = 0;
        self.sum = 0;
    }

    /// Pushes one value (`≥ 0`) and returns the envelope.
    #[inline]
    pub(crate) fn process(&mut self, x: f64) -> f64 {
        // Rounded up. `f64::ceil` is a library call on baseline x86-64 (no SSE4.1); the
        // truncation is exact here (values below 2^53) and non-negative, so this is the same.
        let v = x.clamp(0.0, MAX_VALUE) * SCALE;
        let t = v as i64;
        let q = if (t as f64) < v { t + 1 } else { t };
        let pos = self.pos;
        self.block[pos] = q;
        self.prefix = if pos == 0 { q } else { self.prefix.max(q) };
        // The window [i − hold + 1, i] starts at `pos + 1` in the previous block (or is the
        // whole current block when `pos + 1 == hold`; `suffix[hold]` is 0).
        let held = self.prefix.max(self.suffix[pos + 1]);
        self.pos += 1;
        if self.pos == self.hold {
            self.pos = 0;
            let hold = self.hold;
            self.suffix[hold] = 0;
            let mut m = 0;
            for j in (0..hold).rev() {
                m = m.max(self.block[j]);
                self.suffix[j] = m;
            }
        }

        self.sum += held - self.ring[self.ring_pos];
        self.ring[self.ring_pos] = held;
        self.ring_pos += 1;
        if self.ring_pos == self.boxlen {
            self.ring_pos = 0;
        }
        self.sum as f64 * self.inv_box
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn envelope_covers_its_window() {
        let mut rng = 0x1234_5678_u64;
        let x: Vec<f64> = (0..5000)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let u = (rng >> 11) as f64 / (1u64 << 53) as f64;
                if u > 0.97 { u * 3.0 } else { u * 0.1 }
            })
            .collect();
        for (hold, boxlen) in [(1, 1), (5, 5), (48, 48), (25, 24), (383, 383)] {
            let mut env = HoldBox::new(400);
            env.set_lengths(hold, boxlen);
            let y: Vec<f64> = x.iter().map(|&v| env.process(v)).collect();
            for (n, &env_n) in y.iter().enumerate().skip(hold) {
                let window = &x[n + 1 - hold..=n + 1 - boxlen];
                let covered = window.iter().fold(0.0f64, |m, &v| m.max(v));
                assert!(
                    env_n >= covered,
                    "hold {hold} box {boxlen}: y[{n}] below its window"
                );
            }
        }
    }

    #[test]
    fn hold_is_the_exact_sliding_max() {
        let mut rng = 0x9e37_79b9_u64;
        let x: Vec<f64> = (0..3000)
            .map(|_| {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                (rng >> 11) as f64 / (1u64 << 53) as f64
            })
            .collect();
        for hold in [1, 2, 3, 7, 48, 100] {
            let mut env = HoldBox::new(128);
            env.set_lengths(hold, 1);
            for (n, &v) in x.iter().enumerate() {
                let y = env.process(v);
                let start = (n + 1).saturating_sub(hold);
                let want = x[start..=n].iter().fold(0.0f64, |m, &v| m.max(v));
                let want = (want * SCALE).ceil() / SCALE;
                assert_eq!(y, want, "hold {hold}, n {n}");
            }
        }
    }

    #[test]
    fn envelope_returns_to_zero() {
        let mut env = HoldBox::new(64);
        env.set_lengths(48, 48);
        for i in 0..1000 {
            env.process((i as f64 * 0.37).sin().abs() * 0.3);
        }
        let mut last = 1.0;
        for _ in 0..96 {
            last = env.process(0.0);
        }
        assert_eq!(last, 0.0);
    }
}
