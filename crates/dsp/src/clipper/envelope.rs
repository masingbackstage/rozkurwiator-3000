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
#[derive(Debug, Clone)]
pub(crate) struct HoldBox {
    hold: usize,
    boxlen: usize,
    /// Monotone deque of `(index, value)` candidates for the sliding max, as a ring.
    dq_idx: Vec<u64>,
    dq_val: Vec<i64>,
    dq_head: usize,
    dq_len: usize,
    /// The last `boxlen` held values and their sum.
    ring: Vec<i64>,
    ring_pos: usize,
    sum: i64,
    n: u64,
    inv_box: f64,
}

impl HoldBox {
    /// Allocates for windows up to `capacity` samples.
    pub(crate) fn new(capacity: usize) -> Self {
        let capacity = capacity.max(1);
        let mut env = Self {
            hold: 1,
            boxlen: 1,
            dq_idx: vec![0; capacity + 1],
            dq_val: vec![0; capacity + 1],
            dq_head: 0,
            dq_len: 0,
            ring: vec![0; capacity],
            ring_pos: 0,
            sum: 0,
            n: 0,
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
        self.dq_head = 0;
        self.dq_len = 0;
        self.ring.fill(0);
        self.ring_pos = 0;
        self.sum = 0;
        self.n = 0;
    }

    /// Pushes one value (`≥ 0`) and returns the envelope.
    #[inline]
    pub(crate) fn process(&mut self, x: f64) -> f64 {
        let q = (x.clamp(0.0, MAX_VALUE) * SCALE).ceil() as i64;
        let cap = self.dq_idx.len();
        // Ring index `head + k` without a division (`k < cap`).
        let wrap = |i: usize| if i >= cap { i - cap } else { i };
        // Drop candidates that the new value dominates.
        while self.dq_len > 0 {
            let back = wrap(self.dq_head + self.dq_len - 1);
            if self.dq_val[back] <= q {
                self.dq_len -= 1;
            } else {
                break;
            }
        }
        let slot = wrap(self.dq_head + self.dq_len);
        self.dq_idx[slot] = self.n;
        self.dq_val[slot] = q;
        self.dq_len += 1;
        // Drop the front once it leaves the hold window.
        if self.dq_idx[self.dq_head] + self.hold as u64 <= self.n {
            self.dq_head = wrap(self.dq_head + 1);
            self.dq_len -= 1;
        }
        self.n += 1;
        let held = self.dq_val[self.dq_head];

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
