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

    /// Tap `k` of the low-pass, `0..=2D`: `L[n] = Σ tap(k)·x[n − k]`.
    pub(crate) fn tap(&self, k: usize) -> f32 {
        self.taps[k.min(2 * self.d - k)]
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
            high_band(&self.taps, d, &self.buf[..hist + n], &mut high[..n]);
        }
        self.buf.copy_within(n..n + hist, 0);
    }
}

/// One output of the high band: `w[D] − L`, with `L` summed in eight partial sums over the
/// taps (`acc[l]` takes taps `k ≡ l mod 8` below the last multiple of 8), the rest and the
/// centre in `tail`, then `acc[0] + … + acc[7] + tail`.
#[inline(always)]
fn high_one(taps: &[f32], d: usize, w: &[f32]) -> f32 {
    let (side, centre) = taps.split_at(d);
    let centre = centre[0];
    let mut acc = [0.0f32; 8];
    let mut k = 0;
    while k + 8 <= d {
        for l in 0..8 {
            acc[l] += side[k + l] * (w[k + l] + w[2 * d - k - l]);
        }
        k += 8;
    }
    let mut tail = centre * w[d];
    while k < d {
        tail += side[k] * (w[k] + w[2 * d - k]);
        k += 1;
    }
    w[d] - (acc.iter().sum::<f32>() + tail)
}

/// `high[i] = high_one(&buf[i..=i + 2D])`, vectorized over eight outputs at a time with the
/// same operations in the same order per output (bit-identical, no fused multiply-add).
#[inline(always)]
fn high_band_generic(taps: &[f32], d: usize, buf: &[f32], high: &mut [f32]) {
    let n = high.len();
    assert!(taps.len() == d + 1 && buf.len() >= n + 2 * d);
    let (side, centre) = taps.split_at(d);
    let centre = centre[0];
    let d8 = d / 8 * 8;
    let lanes = |at: usize| -> [f32; 8] { buf[at..at + 8].try_into().unwrap() };
    let mut i = 0;
    while i + 8 <= n {
        let mut acc = [[0.0f32; 8]; 8];
        for k in 0..d8 {
            let (a, b) = (lanes(i + k), lanes(i + 2 * d - k));
            let t = side[k];
            let acc = &mut acc[k % 8];
            for o in 0..8 {
                acc[o] += t * (a[o] + b[o]);
            }
        }
        let mid = lanes(i + d);
        let mut tail = mid.map(|v| centre * v);
        for (k, &t) in side.iter().enumerate().take(d).skip(d8) {
            let (a, b) = (lanes(i + k), lanes(i + 2 * d - k));
            for o in 0..8 {
                tail[o] += t * (a[o] + b[o]);
            }
        }
        for o in 0..8 {
            // Iterator `sum` of f32 starts from -0.0 and adds in order.
            let mut sum = -0.0f32;
            for a in &acc {
                sum += a[o];
            }
            high[i + o] = mid[o] - (sum + tail[o]);
        }
        i += 8;
    }
    for (o, y) in high.iter_mut().enumerate().skip(i) {
        *y = high_one(taps, d, &buf[o..=o + 2 * d]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn high_band_avx2(taps: &[f32], d: usize, buf: &[f32], high: &mut [f32]) {
    high_band_generic(taps, d, buf, high);
}

/// The high band of a block (`buf` holds `2D` samples of history, then the block).
fn high_band(taps: &[f32], d: usize, buf: &[f32], high: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // SAFETY: AVX2 is available (runtime check).
        unsafe { high_band_avx2(taps, d, buf, high) };
        return;
    }
    high_band_generic(taps, d, buf, high);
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
