//! True-peak detection (M1/M4, PLAN.md §4 and §6).
//!
//! [`TruePeakDetector`] is a streaming, per-channel polyphase interpolator that reports the
//! largest magnitude of the reconstructed (continuous) signal:
//!
//! - [`TruePeakDetector::bs1770`]: the ITU-R BS.1770-4 Annex 2 detector, 4x with the 48-tap
//!   filter from the recommendation ([`BS1770_PHASES`]). Used by the meters and by the
//!   limiter's detector.
//! - [`TruePeakDetector::oversampled`]: any factor (8x for the TP safety stage) with a
//!   Kaiser-windowed sinc designed at construction.
//!
//! Each input sample `x[n]` yields one value: the peak over the interval `(t − 1, t]` with
//! `t = n − latency`, i.e. the sample `x[t]` and every interpolated point between `x[t − 1]`
//! and `x[t]`. The limiter extends this by one sample to cover both sides of each
//! inter-sample interval (PLAN.md §4).
//!
//! The BS.1770 filter has an even length, so its four phases sit at 1/8, 3/8, 5/8 and 7/8 of
//! the sample interval and never on a sample; the detector therefore also takes the sample
//! itself, so true peak is never below sample peak. The generic filter has odd symmetry about
//! a sample, so its phases sit at `p/F` and phase 0 is the sample itself.

use std::f64::consts::PI;

/// BS.1770-4 Annex 2, Table 1: the 48-tap 4x interpolation filter, split into its four
/// phases. `BS1770_PHASES[p][k]` is tap `4k + p` and multiplies `x[n − k]`.
// Copied verbatim from the recommendation. Every value is a multiple of 2^-13, so it is exact
// in `f32` even though the decimal form is longer than `f32` needs.
#[allow(clippy::excessive_precision)]
pub const BS1770_PHASES: [[f32; 12]; 4] = [
    [
        0.001_708_984_375,
        0.010_986_328_125,
        -0.019_653_320_312_5,
        0.033_203_125,
        -0.059_448_242_187_5,
        0.137_329_101_562_5,
        0.972_167_968_75,
        -0.102_294_921_875,
        0.047_607_421_875,
        -0.026_611_328_125,
        0.014_892_578_125,
        -0.008_300_781_25,
    ],
    [
        -0.029_174_804_687_5,
        0.029_296_875,
        -0.051_757_812_5,
        0.089_111_328_125,
        -0.166_503_906_25,
        0.465_087_890_625,
        0.779_785_156_25,
        -0.200_317_382_812_5,
        0.101_562_5,
        -0.058_227_539_062_5,
        0.033_081_054_687_5,
        -0.018_920_898_437_5,
    ],
    [
        -0.018_920_898_437_5,
        0.033_081_054_687_5,
        -0.058_227_539_062_5,
        0.101_562_5,
        -0.200_317_382_812_5,
        0.779_785_156_25,
        0.465_087_890_625,
        -0.166_503_906_25,
        0.089_111_328_125,
        -0.051_757_812_5,
        0.029_296_875,
        -0.029_174_804_687_5,
    ],
    [
        -0.008_300_781_25,
        0.014_892_578_125,
        -0.026_611_328_125,
        0.047_607_421_875,
        -0.102_294_921_875,
        0.972_167_968_75,
        0.137_329_101_562_5,
        -0.059_448_242_187_5,
        0.033_203_125,
        -0.019_653_320_312_5,
        0.010_986_328_125,
        0.001_708_984_375,
    ],
];

/// Streaming true-peak detector for one channel. Allocates only in its constructors.
#[derive(Debug, Clone)]
pub struct TruePeakDetector {
    factor: usize,
    /// Taps per phase.
    taps: usize,
    /// Interpolating phases evaluated per input sample, `phases × taps`, phase-major;
    /// `coeffs[p · taps + k]` multiplies `x[n − k]`.
    coeffs: Vec<f32>,
    /// History index of the sample that ends the reported interval; equals the latency.
    sample_tap: usize,
    /// Mirrored ring: `hist[pos..pos + taps]` is `x[n], x[n − 1], ...` without wrapping.
    hist: Vec<f32>,
    pos: usize,
}

impl TruePeakDetector {
    /// The BS.1770-4 Annex 2 4x detector. Latency 5 samples.
    pub fn bs1770() -> Self {
        let taps = BS1770_PHASES[0].len();
        // Phases sit at n − 5.875 + p/4 (the 48-tap filter delays by 23.5 high-rate samples),
        // i.e. between x[n − 6] and x[n − 5]; the interval ends at x[n − 5].
        Self::from_parts(4, taps, BS1770_PHASES.concat(), 5)
    }

    /// A `factor`x detector with `taps_per_phase` taps per phase (rounded up to even),
    /// designed as a Kaiser-windowed sinc (β = 8.6, about 85 dB image rejection) with each
    /// phase normalized to unity DC gain. Latency `taps_per_phase / 2 − 1` samples.
    ///
    /// The transition band is centred on Nyquist and about `11 / taps_per_phase` of the
    /// sample rate wide, so content near Nyquist reads low. 48 taps keep the passband flat to
    /// about 0.45·fs (19.8 kHz at 44.1 kHz). Per sample it costs `(factor − 1) ·
    /// taps_per_phase` multiply-adds.
    pub fn oversampled(factor: usize, taps_per_phase: usize) -> Self {
        let factor = factor.max(2);
        let taps = taps_per_phase.max(2).next_multiple_of(2);
        let half = taps / 2;
        let len = factor * taps;
        let centre = (factor * half) as f64;
        let beta = 8.6;
        let i0_beta = bessel_i0(beta);
        // Phase p (1..factor) uses taps j = k·factor + p and sits at n − half + p/factor,
        // i.e. between x[n − half] and x[n − half + 1]: the interval ends at x[n − (half − 1)].
        let mut coeffs = Vec::with_capacity((factor - 1) * taps);
        for p in 1..factor {
            let start = coeffs.len();
            for k in 0..taps {
                let j = (k * factor + p) as f64;
                let m = (j - centre) / factor as f64;
                let r = (j - centre) / (len as f64 / 2.0);
                let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
                coeffs.push(sinc(m) * w);
            }
            let sum: f64 = coeffs[start..].iter().sum();
            coeffs[start..].iter_mut().for_each(|c| *c /= sum);
        }
        let coeffs = coeffs.into_iter().map(|c| c as f32).collect();
        Self::from_parts(factor, taps, coeffs, half - 1)
    }

    fn from_parts(factor: usize, taps: usize, coeffs: Vec<f32>, sample_tap: usize) -> Self {
        Self {
            factor,
            taps,
            coeffs,
            sample_tap,
            hist: vec![0.0; 2 * taps],
            pos: 0,
        }
    }

    /// The oversampling factor.
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Delay in samples between an input sample and the value that covers it.
    pub fn latency_samples(&self) -> usize {
        self.sample_tap
    }

    /// Clears the history. Real-time safe.
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0;
    }

    /// Pushes one sample and returns the true peak (linear magnitude) of the interval ending
    /// [`TruePeakDetector::latency_samples`] samples ago.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let taps = self.taps;
        self.pos = if self.pos == 0 {
            taps - 1
        } else {
            self.pos - 1
        };
        self.hist[self.pos] = x;
        self.hist[self.pos + taps] = x;
        let window = &self.hist[self.pos..self.pos + taps];
        let mut peak = window[self.sample_tap].abs();
        for phase in self.coeffs.chunks_exact(taps) {
            let y: f32 = phase.iter().zip(window).map(|(c, x)| c * x).sum();
            peak = peak.max(y.abs());
        }
        peak
    }

    /// Processes a block and returns its largest true-peak value (linear).
    pub fn process_block(&mut self, block: &[f32]) -> f32 {
        block
            .iter()
            .fold(0.0, |peak, &x| peak.max(self.process_sample(x)))
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-12 {
        1.0
    } else {
        (PI * x).sin() / (PI * x)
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

    #[test]
    fn bs1770_filter_is_symmetric() {
        let flat = BS1770_PHASES.concat();
        // Interleave phases back to the 48-tap filter: tap 4k + p = phase p, entry k.
        let h: Vec<f32> = (0..48).map(|j| BS1770_PHASES[j % 4][j / 4]).collect();
        for (a, b) in h.iter().zip(h.iter().rev()) {
            assert_eq!(a, b);
        }
        assert_eq!(flat.len(), 48);
    }

    #[test]
    fn bessel_matches_reference() {
        assert!((bessel_i0(0.0) - 1.0).abs() < 1e-15);
        assert!((bessel_i0(1.0) - 1.266_065_877_752_008_4).abs() < 1e-12);
    }

    #[test]
    fn dc_reads_its_level() {
        for mut d in [
            TruePeakDetector::bs1770(),
            TruePeakDetector::oversampled(8, 48),
        ] {
            let mut peak = 0.0;
            for _ in 0..200 {
                peak = d.process_sample(0.5);
            }
            // The BS.1770 phases have DC gains of 1.0016 and 0.973.
            assert!((peak - 0.5).abs() < 0.001, "{peak}");
        }
    }

    #[test]
    fn impulse_appears_after_latency() {
        for mut d in [
            TruePeakDetector::bs1770(),
            TruePeakDetector::oversampled(8, 32),
        ] {
            let lat = d.latency_samples();
            let out: Vec<f32> = (0..40)
                .map(|n| d.process_sample(if n == 0 { 1.0 } else { 0.0 }))
                .collect();
            assert!(out[lat] >= 1.0, "{out:?}");
        }
    }
}
