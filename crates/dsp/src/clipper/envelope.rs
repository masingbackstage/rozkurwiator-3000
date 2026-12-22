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
/// Samples per internal pass of [`HoldBox::process_block`].
const PIECE: usize = 256;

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
    /// Held values: the last `boxlen` (oldest first), then those of the current pass.
    hist: Vec<i64>,
    /// Sum of the last `boxlen` held values.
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
            hist: vec![0; capacity + PIECE],
            sum: 0,
            inv_box: 1.0,
        };
        env.set_lengths(1, 1);
        env
    }

    /// Sets the window lengths (clamped to the capacity, `boxlen ≤ hold`) and clears the
    /// state.
    pub(crate) fn set_lengths(&mut self, hold: usize, boxlen: usize) {
        let cap = self.block.len();
        self.hold = hold.clamp(1, cap);
        self.boxlen = boxlen.clamp(1, self.hold);
        self.inv_box = 1.0 / (self.boxlen as f64 * SCALE);
        self.reset();
    }

    /// The hold window, samples.
    pub(crate) fn hold(&self) -> usize {
        self.hold
    }

    /// Clears the state.
    pub(crate) fn reset(&mut self) {
        self.block.fill(0);
        self.suffix.fill(0);
        self.pos = 0;
        self.prefix = 0;
        self.hist.fill(0);
        self.sum = 0;
    }

    /// Pushes one value (`≥ 0`) and returns the envelope.
    #[cfg(test)]
    pub(crate) fn process(&mut self, x: f64) -> f64 {
        let mut out = [0.0];
        self.process_block(&[x], &mut out);
        out[0]
    }

    /// Pushes `x` (values `≥ 0`) and writes the envelope after each value to `out`.
    #[inline]
    pub(crate) fn process_block(&mut self, x: &[f64], out: &mut [f64]) {
        let n = x.len().min(out.len());
        let mut start = 0;
        while start < n {
            let len = PIECE.min(n - start);
            self.piece(&x[start..start + len], &mut out[start..start + len]);
            start += len;
        }
    }

    /// [`HoldBox::process_block`] for at most [`PIECE`] values.
    #[inline(always)]
    fn piece(&mut self, x: &[f64], out: &mut [f64]) {
        let n = x.len();
        let hold = self.hold;
        let boxlen = self.boxlen;
        // Sliding max, one segment up to the end of the current `hold` block at a time.
        let mut k0 = 0;
        while k0 < n {
            let pos = self.pos;
            let len = (hold - pos).min(n - k0);
            let block = &mut self.block[pos..pos + len];
            quantize(&x[k0..k0 + len], block);
            // The window [i − hold + 1, i] starts at `pos + k + 1` in the previous block (or
            // is the whole current block when `pos + k + 1 == hold`; `suffix[hold]` is 0).
            let suffix = &self.suffix[pos + 1..pos + 1 + len];
            let held = &mut self.hist[boxlen + k0..boxlen + k0 + len];
            let mut prefix = if pos == 0 { 0 } else { self.prefix };
            for ((h, &q), &s) in held.iter_mut().zip(block.iter()).zip(suffix) {
                prefix = prefix.max(q);
                *h = prefix.max(s);
            }
            self.prefix = prefix;
            self.pos = pos + len;
            if self.pos == hold {
                self.pos = 0;
                let block = &self.block[..hold];
                let suffix = &mut self.suffix[..=hold];
                suffix[hold] = 0;
                let mut m = 0;
                for j in (0..hold).rev() {
                    m = m.max(block[j]);
                    suffix[j] = m;
                }
            }
            k0 += len;
        }
        // Moving average: add the new held value, drop the one `boxlen` samples older.
        let hist = &self.hist[..boxlen + n];
        let inv_box = self.inv_box;
        let mut sum = self.sum;
        for ((o, &add), &drop) in out.iter_mut().zip(&hist[boxlen..]).zip(&hist[..n]) {
            sum += add - drop;
            *o = sum as f64 * inv_box;
        }
        self.sum = sum;
        self.hist.copy_within(n..n + boxlen, 0);
    }
}

/// The fixed-point value of each input: `ceil(clamp(x, 0, MAX_VALUE)·SCALE)`, NaN as 0.
#[inline]
fn quantize(x: &[f64], q: &mut [i64]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // SAFETY: AVX2 is available (runtime check).
        unsafe { quantize_avx2(x, q) };
        return;
    }
    for (q, &x) in q.iter_mut().zip(x) {
        *q = quantize_one(x);
    }
}

#[inline(always)]
#[allow(clippy::manual_clamp)] // `clamp` keeps NaN; this maps it to 0.
fn quantize_one(x: f64) -> i64 {
    // `max` first maps NaN to 0. Rounded up: `f64::ceil` is a library call on baseline x86-64
    // (no SSE4.1); the truncation is exact here (non-negative values up to 2^52), so this is
    // the same.
    let v = x.max(0.0).min(MAX_VALUE) * SCALE;
    // SAFETY: `v` is finite and in `0..=2^52`, so it fits an i64.
    let t = unsafe { v.to_int_unchecked::<i64>() };
    t + i64::from((t as f64) < v)
}

/// [`quantize`] on four lanes: `ceil` by rounding, then the integer from the bits of
/// `c + 2^52` (exact for integers `0..=2^52`). Same results as [`quantize_one`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn quantize_avx2(x: &[f64], q: &mut [i64]) {
    use std::arch::x86_64::*;
    let n = x.len().min(q.len());
    let zero = _mm256_setzero_pd();
    let max = _mm256_set1_pd(MAX_VALUE);
    let scale = _mm256_set1_pd(SCALE);
    let magic = _mm256_set1_pd(4_503_599_627_370_496.0); // 2^52
    let magic_bits = _mm256_castpd_si256(magic);
    let mut j = 0;
    while j + 4 <= n {
        // SAFETY: `j + 4 <= n` for both slices.
        unsafe {
            // maxpd returns the second operand for NaN, like `f64::max(NaN, 0)`.
            let v = _mm256_mul_pd(
                _mm256_min_pd(_mm256_max_pd(_mm256_loadu_pd(x.as_ptr().add(j)), zero), max),
                scale,
            );
            let c = _mm256_round_pd::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(v);
            let bits = _mm256_sub_epi64(_mm256_castpd_si256(_mm256_add_pd(c, magic)), magic_bits);
            _mm256_storeu_si256(q.as_mut_ptr().add(j).cast(), bits);
        }
        j += 4;
    }
    for k in j..n {
        q[k] = quantize_one(x[k]);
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
