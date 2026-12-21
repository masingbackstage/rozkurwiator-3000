//! Linear-phase band split at 1.2 kHz: `L = LP(x)`, `xd = delay(x)`, `H = xd − L`.
//!
//! The low-pass is a Kaiser-windowed sinc with an odd length `2D + 1`, so it is linear phase
//! with an integer delay of `D` samples and `L + H` is exactly the delayed input. `D` is
//! [`SPLIT_DELAY_MS`] at every sample rate, so the split behaves the same in time at
//! 44.1–192 kHz (and costs `D + 1` multiply-adds per sample, about 97 at 48 kHz).

use std::f64::consts::PI;

/// Split frequency, Hz.
pub const SPLIT_HZ: f64 = 1200.0;
/// Half length of the split filter (and its delay), ms.
pub const SPLIT_DELAY_MS: f64 = 2.0;
/// Kaiser β of the split filter: about 63 dB stopband, transition about ±480 Hz around
/// [`SPLIT_HZ`] (at 2 ms half length, any sample rate).
pub const SPLIT_KAISER_BETA: f64 = 6.0;

/// Delay of the split filter in samples at `sample_rate`.
pub fn split_delay(sample_rate: f32) -> usize {
    (SPLIT_DELAY_MS * 1e-3 * f64::from(sample_rate)).round() as usize
}

#[derive(Debug, Clone)]
pub(crate) struct Split {
    /// `taps[k]`, `k = 0..D`, multiplies `x[n − k] + x[n − 2D + k]`; `taps[D]` is the centre.
    taps: Vec<f32>,
    d: usize,
    /// `2D` samples of history followed by room for one block.
    buf: Vec<f32>,
}

impl Split {
    /// Designs the filter and allocates for blocks up to `max_block`.
    pub(crate) fn new(sample_rate: f32, max_block: usize) -> Self {
        let d = split_delay(sample_rate).max(1);
        let fs = f64::from(sample_rate);
        let wc = 2.0 * SPLIT_HZ / fs;
        let i0b = bessel_i0(SPLIT_KAISER_BETA);
        let mut h: Vec<f64> = (0..=d)
            .map(|k| {
                let m = k as f64 - d as f64;
                let sinc = if m == 0.0 {
                    wc
                } else {
                    (PI * wc * m).sin() / (PI * m)
                };
                let r = m / d as f64;
                sinc * bessel_i0(SPLIT_KAISER_BETA * (1.0 - r * r).max(0.0).sqrt()) / i0b
            })
            .collect();
        // Unity DC gain, so H carries no DC or deep bass.
        let sum: f64 = 2.0 * h[..d].iter().sum::<f64>() + h[d];
        h.iter_mut().for_each(|t| *t /= sum);
        Self {
            taps: h.iter().map(|&t| t as f32).collect(),
            d,
            buf: vec![0.0; 2 * d + max_block.max(1)],
        }
    }

    /// Delay in samples.
    pub(crate) fn delay(&self) -> usize {
        self.d
    }

    pub(crate) fn reset(&mut self) {
        self.buf.fill(0.0);
    }

    /// Stores a block in the history without filtering (keeps the split ready while the
    /// clipper is off).
    pub(crate) fn push_only(&mut self, x: &[f32]) {
        let hist = 2 * self.d;
        let n = x.len();
        self.buf[hist..hist + n].copy_from_slice(x);
        self.buf.copy_within(n..n + hist, 0);
    }

    /// Writes the delayed input to `xd` and, if `high` is given, the high band `H = xd − L`.
    pub(crate) fn process(&mut self, x: &[f32], xd: &mut [f32], high: Option<&mut [f32]>) {
        let d = self.d;
        let hist = 2 * d;
        let n = x.len();
        self.buf[hist..hist + n].copy_from_slice(x);
        for (i, out) in xd[..n].iter_mut().enumerate() {
            *out = self.buf[i + d];
        }
        if let Some(high) = high {
            let (side, centre) = self.taps.split_at(d);
            let centre = centre[0];
            for (i, out) in high[..n].iter_mut().enumerate() {
                // buf[i + 2D − k] is x[n − k].
                let w = &self.buf[i..=i + hist];
                let (lo, hi) = w.split_at(d);
                // Eight partial sums, so the loop vectorizes (a single f32 accumulator
                // forces a serial chain of adds).
                let mut acc = [0.0f32; 8];
                let mut k = 0;
                while k + 8 <= d {
                    for l in 0..8 {
                        acc[l] += side[k + l] * (lo[k + l] + hi[hist - d - k - l]);
                    }
                    k += 8;
                }
                let mut tail = centre * hi[0];
                while k < d {
                    tail += side[k] * (lo[k] + hi[hist - d - k]);
                    k += 1;
                }
                let acc = acc.iter().sum::<f32>() + tail;
                *out = hi[0] - acc;
            }
        }
        self.buf.copy_within(n..n + hist, 0);
    }
}

/// Zeroth-order modified Bessel function of the first kind (power series).
fn bessel_i0(x: f64) -> f64 {
    let q = x * x / 4.0;
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..64 {
        term *= q / (k * k) as f64;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Magnitude of the high band's response at `f`, from a long steady sine.
    fn high_gain(fs: f32, f: f64) -> f64 {
        let mut s = Split::new(fs, 4096);
        let x: Vec<f32> = (0..4096)
            .map(|n| (2.0 * PI * f * n as f64 / f64::from(fs)).sin() as f32)
            .collect();
        let mut xd = vec![0.0; 4096];
        let mut h = vec![0.0; 4096];
        s.process(&x, &mut xd, Some(&mut h));
        let tail = &h[1024..];
        (tail.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>() / tail.len() as f64 * 2.0).sqrt()
    }

    #[test]
    fn split_is_complementary_and_crosses_at_1k2() {
        for fs in [44_100.0, 48_000.0, 96_000.0] {
            assert!(high_gain(fs, 60.0) < 1e-3, "{fs}: bass leaks into H");
            assert!((high_gain(fs, 5000.0) - 1.0).abs() < 1e-3);
            let mid = high_gain(fs, SPLIT_HZ);
            assert!((mid - 0.5).abs() < 0.05, "{fs}: H at 1.2 kHz {mid}");
        }
    }

    #[test]
    fn delayed_input_is_exact() {
        let mut s = Split::new(48_000.0, 64);
        let d = s.delay();
        assert_eq!(d, 96);
        let x: Vec<f32> = (0..300).map(|i| i as f32).collect();
        let mut xd = vec![0.0; 300];
        for (xc, dc) in x.chunks(64).zip(xd.chunks_mut(64)) {
            s.process(xc, dc, None);
        }
        for (i, &v) in xd.iter().enumerate().skip(d) {
            assert_eq!(v, (i - d) as f32);
        }
    }
}
