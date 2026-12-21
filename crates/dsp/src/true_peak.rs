//! True-peak detection (M1/M4, PLAN.md §4 and §6).
//!
//! [`TruePeakDetector`] is a streaming, per-channel polyphase interpolator that reports the
//! largest magnitude of the reconstructed (continuous) signal:
//!
//! - [`TruePeakDetector::bs1770`]: the ITU-R BS.1770 Annex 2 detector, 4x with the 48-tap
//!   filter from the recommendation ([`BS1770_PHASES`]). Used by the meters.
//! - [`TruePeakDetector::oversampled`]: any factor with a Kaiser-windowed sinc designed at
//!   construction.
//! - [`TruePeakDetector::refined8x`]: the limiter's detector (main and TP safety): 8x Kaiser
//!   with parabolic refinement of the grid peaks, plus the four BS.1770 phases, so it reads
//!   within a few thousandths of a dB of the true peak up to 0.45·fs and never below the
//!   BS.1770 meter.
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
//!
//! # Coefficients
//!
//! [`BS1770_PHASES`] was checked number for number against Table 1 of Annex 2 in the published
//! ITU-R BS.1770-5 (11/2023) PDF; it is identical (and identical to the BS.1770-4 table). The
//! filter reads steady tones up to about 0.2 dB high on a sweep (0.05 dB at fs/4): that is a
//! property of the published filter (its passband ripple), not a transcription error.
//!
//! # Speed
//!
//! The phases are stored transposed, `coeffs[k][p]`, so one input sample is broadcast across
//! all phases and each tap is a single SIMD multiply-add over the phase lanes (4, 8 or 16 lanes,
//! zero-padded). Four independent accumulators break the add dependency chain. The kernels
//! use explicit intrinsics (LLVM did not vectorise the array version): SSE on any x86-64, and
//! an AVX2 build of the same code, picked at construction when the CPU has it. The refined
//! detector's eighth lane is the identity at `x[t]`, so its grid stays in one register and
//! the parabolic refinement runs on all eight points at once. There is no FMA and every path
//! does the same operations in the same order, so all paths give bit-identical results.
//!
//! Measured (release, one core, mono, 48 kHz): BS.1770 about 14 ns per sample, 8x/48 taps
//! 22 ns, refined 8x 42 ns (about 500x real time mono, 260x stereo).

use std::f64::consts::PI;

/// BS.1770-4/-5 Annex 2, Table 1: the 48-tap 4x interpolation filter, split into its four
/// phases. `BS1770_PHASES[p][k]` is tap `4k + p` and multiplies `x[n − k]`.
// Copied verbatim from the recommendation and checked against the BS.1770-5 PDF. Every value
// is a multiple of 2^-13, so it is exact in `f32` even though the decimal form is longer than
// `f32` needs.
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

/// Latency of [`TruePeakDetector::bs1770`] in samples.
pub const BS1770_LATENCY: usize = 5;

/// Taps per phase of [`TruePeakDetector::refined8x`].
pub const REFINED_TAPS: usize = 64;

/// A group of interpolating phases evaluated together, one phase per SIMD lane.
#[derive(Debug, Clone)]
struct Bank {
    /// Lanes per chunk: 4, 8 or 16.
    width: usize,
    /// Taps, a multiple of 4.
    taps: usize,
    /// First history index the bank reads; tap `k` multiplies `window[offset + k]`.
    offset: usize,
    /// Number of `width`-lane chunks (kept so the hot loop has no integer division).
    chunks: usize,
    /// `chunks × taps × width`, chunk-major, then tap-major: `coeffs[(c·taps + k)·width + l]`.
    coeffs: Vec<f32>,
}

impl Bank {
    /// Builds a bank from phase-major coefficients (`phases[p][k]` multiplies `x[n − offset − k]`),
    /// padding taps to a multiple of 4 and phases to the lane width with zeros.
    fn new(phases: &[Vec<f32>], offset: usize) -> Self {
        let taps = phases
            .iter()
            .map(Vec::len)
            .max()
            .unwrap_or(0)
            .next_multiple_of(4);
        let width = match phases.len() {
            0..=4 => 4,
            5..=8 => 8,
            _ => 16,
        };
        let chunks = phases.len().div_ceil(width).max(1);
        let mut coeffs = vec![0.0; chunks * taps * width];
        for (p, phase) in phases.iter().enumerate() {
            let (c, l) = (p / width, p % width);
            for (k, &v) in phase.iter().enumerate() {
                coeffs[(c * taps + k) * width + l] = v;
            }
        }
        Self {
            width,
            taps,
            offset,
            chunks,
            coeffs,
        }
    }

    /// History samples this bank needs.
    fn span(&self) -> usize {
        self.offset + self.taps
    }

    /// Largest `Σ|c|` over this bank's phases.
    fn max_abs_sum(&self) -> f32 {
        let mut best = 0.0f32;
        for chunk in self.coeffs.chunks_exact(self.taps * self.width) {
            for l in 0..self.width {
                let s: f32 = (0..self.taps)
                    .map(|k| chunk[k * self.width + l].abs())
                    .sum();
                best = best.max(s);
            }
        }
        best
    }
}

/// A vector of `N` f32 lanes. Every implementation performs the same IEEE operations per lane
/// (multiply, then add; no FMA) in the same order, so all paths agree bit for bit.
trait Lanes: Copy {
    const N: usize;
    fn zero() -> Self;
    fn splat(x: f32) -> Self;
    /// Loads `N` floats. Safety: `p` must be valid for `N` reads.
    unsafe fn load(p: *const f32) -> Self;
    /// `self + c · x`.
    fn mul_add(self, c: Self, x: Self) -> Self;
    fn add(self, o: Self) -> Self;
    /// Stores `N` floats. Safety: `p` must be valid for `N` writes.
    unsafe fn store(self, p: *mut f32);

    /// Refined peak of an 8-lane chunk (the seven 8x phases and `x[t]`, see [`refined_peak`]).
    /// `state` holds the previous call's last phase and `x[t − 1]` and is updated. Vector
    /// overrides must match this bit for bit.
    #[inline(always)]
    fn refined_chunk(chunk: &[f32], window: &[f32], state: &mut [f32; 2]) -> f32 {
        let mut out = [0.0f32; 16];
        chunk_values::<Self>(chunk, window, 8, &mut out);
        let grid = [
            state[0], state[1], out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
        ];
        *state = [out[6], out[7]];
        refined_peak(&grid)
    }
}

/// Portable fallback.
#[derive(Clone, Copy)]
#[cfg_attr(target_arch = "x86_64", allow(dead_code))]
struct Scalar4([f32; 4]);

impl Lanes for Scalar4 {
    const N: usize = 4;
    #[inline(always)]
    fn zero() -> Self {
        Self([0.0; 4])
    }
    #[inline(always)]
    fn splat(x: f32) -> Self {
        Self([x; 4])
    }
    #[inline(always)]
    unsafe fn load(p: *const f32) -> Self {
        // SAFETY: the caller guarantees `p` is valid for 4 reads.
        Self(unsafe { p.cast::<[f32; 4]>().read_unaligned() })
    }
    #[inline(always)]
    fn mul_add(self, c: Self, x: Self) -> Self {
        Self(std::array::from_fn(|l| self.0[l] + c.0[l] * x.0[l]))
    }
    #[inline(always)]
    fn add(self, o: Self) -> Self {
        Self(std::array::from_fn(|l| self.0[l] + o.0[l]))
    }
    #[inline(always)]
    unsafe fn store(self, p: *mut f32) {
        // SAFETY: the caller guarantees `p` is valid for 4 writes.
        unsafe { p.cast::<[f32; 4]>().write_unaligned(self.0) }
    }
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::{Lanes, chunk_lanes, fmax};
    use std::arch::x86_64::*;

    /// SSE (part of the x86-64 baseline).
    #[derive(Clone, Copy)]
    pub(super) struct Sse4(__m128);

    impl Lanes for Sse4 {
        const N: usize = 4;
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: SSE is always available on x86-64.
            Self(unsafe { _mm_setzero_ps() })
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            // SAFETY: as above.
            Self(unsafe { _mm_set1_ps(x) })
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: the caller guarantees `p` is valid for 4 reads.
            Self(unsafe { _mm_loadu_ps(p) })
        }
        #[inline(always)]
        fn mul_add(self, c: Self, x: Self) -> Self {
            // SAFETY: SSE is always available on x86-64.
            Self(unsafe { _mm_add_ps(self.0, _mm_mul_ps(c.0, x.0)) })
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            // SAFETY: as above.
            Self(unsafe { _mm_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: the caller guarantees `p` is valid for 4 writes.
            unsafe { _mm_storeu_ps(p, self.0) }
        }
    }

    /// AVX2. Only used inside `evaluate_avx2`, which is compiled with AVX2 enabled and only
    /// called after runtime detection; that is the safety argument for every intrinsic here.
    #[derive(Clone, Copy)]
    pub(super) struct Avx8(__m256);

    impl Lanes for Avx8 {
        const N: usize = 8;
        #[inline(always)]
        fn zero() -> Self {
            // SAFETY: see the type's docs.
            Self(unsafe { _mm256_setzero_ps() })
        }
        #[inline(always)]
        fn splat(x: f32) -> Self {
            // SAFETY: see the type's docs.
            Self(unsafe { _mm256_set1_ps(x) })
        }
        #[inline(always)]
        unsafe fn load(p: *const f32) -> Self {
            // SAFETY: see the type's docs; the caller guarantees `p` is valid for 8 reads.
            Self(unsafe { _mm256_loadu_ps(p) })
        }
        #[inline(always)]
        fn mul_add(self, c: Self, x: Self) -> Self {
            // SAFETY: see the type's docs.
            Self(unsafe { _mm256_add_ps(self.0, _mm256_mul_ps(c.0, x.0)) })
        }
        #[inline(always)]
        fn add(self, o: Self) -> Self {
            // SAFETY: see the type's docs.
            Self(unsafe { _mm256_add_ps(self.0, o.0) })
        }
        #[inline(always)]
        unsafe fn store(self, p: *mut f32) {
            // SAFETY: see the type's docs; the caller guarantees `p` is valid for 8 writes.
            unsafe { _mm256_storeu_ps(p, self.0) }
        }

        /// The default implementation on all eight grid points at once, kept in registers
        /// (the neighbours come from lane permutes, not from memory). Same operations in the
        /// same order; `maxps(a, b)` is `if a > b { a } else { b }`, i.e. [`fmax`].
        #[inline(always)]
        fn refined_chunk(chunk: &[f32], window: &[f32], state: &mut [f32; 2]) -> f32 {
            let c = chunk_lanes::<Self>(chunk, window, 8, 0).0;
            // SAFETY: see the type's docs.
            unsafe {
                let s0 = _mm256_set1_ps(state[0]);
                let s1 = _mm256_set1_ps(state[1]);
                // c = grid[2..10], b = grid[1..9], a = grid[0..8].
                let up1 = _mm256_permutevar8x32_ps(c, _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6));
                let up2 = _mm256_permutevar8x32_ps(c, _mm256_setr_epi32(7, 7, 0, 1, 2, 3, 4, 5));
                let b = _mm256_blend_ps::<0b01>(up1, s1);
                let a = _mm256_blend_ps::<0b01>(_mm256_blend_ps::<0b10>(up2, s1), s0);
                let hi = _mm256_extractf128_ps::<1>(c);
                let last = _mm_cvtss_f32(_mm_shuffle_ps::<2>(hi, hi));
                let xt = _mm_cvtss_f32(_mm_shuffle_ps::<3>(hi, hi));
                *state = [last, xt];

                let sign = _mm256_and_ps(b, _mm256_set1_ps(-0.0));
                let (a, b, c) = (
                    _mm256_xor_ps(a, sign),
                    _mm256_xor_ps(b, sign),
                    _mm256_xor_ps(c, sign),
                );
                let den = _mm256_sub_ps(_mm256_sub_ps(_mm256_add_ps(b, b), a), c);
                let d = _mm256_sub_ps(a, c);
                let local_max = _mm256_and_ps(
                    _mm256_and_ps(
                        _mm256_cmp_ps::<_CMP_GE_OQ>(b, a),
                        _mm256_cmp_ps::<_CMP_GE_OQ>(b, c),
                    ),
                    _mm256_cmp_ps::<_CMP_GT_OQ>(den, _mm256_setzero_ps()),
                );
                let den = _mm256_blendv_ps(_mm256_set1_ps(1.0), den, local_max);
                let corr = _mm256_div_ps(
                    _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.125), d), d),
                    den,
                );
                let v = _mm256_blendv_ps(b, _mm256_add_ps(b, corr), local_max);
                let m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps::<1>(v));
                let m = _mm_max_ps(m, _mm_movehl_ps(m, m));
                let m = _mm_max_ss(m, _mm_shuffle_ps::<1>(m, m));
                fmax(_mm_cvtss_f32(m), xt.abs())
            }
        }
    }
}

/// Lanes `o..o + N` of one chunk: `Σ_k chunk[k][l] · window[k]`, with four accumulators
/// summed as `(a0 + a1) + (a2 + a3)`. `chunk` is `taps × width` (tap-major), `window` is
/// `taps` long.
#[inline(always)]
fn chunk_lanes<V: Lanes>(chunk: &[f32], window: &[f32], width: usize, o: usize) -> V {
    let taps = window.len();
    assert!(taps.is_multiple_of(4) && o + V::N <= width && chunk.len() == taps * width);
    let c = chunk.as_ptr();
    let mut acc = [V::zero(); 4];
    for (g, x4) in window.as_chunks::<4>().0.iter().enumerate() {
        for (j, acc) in acc.iter_mut().enumerate() {
            // SAFETY: (4g + j)·width + o + N ≤ taps·width = chunk.len() (asserted above).
            let cv = unsafe { V::load(c.add((4 * g + j) * width + o)) };
            *acc = acc.mul_add(cv, V::splat(x4[j]));
        }
    }
    acc[0].add(acc[1]).add(acc[2].add(acc[3]))
}

/// Signed outputs of one chunk (`width ≤ 16` phases, a multiple of `V::N`) into
/// `out[..width]`.
#[inline(always)]
fn chunk_values<V: Lanes>(chunk: &[f32], window: &[f32], width: usize, out: &mut [f32; 16]) {
    assert!(width <= 16 && width.is_multiple_of(V::N));
    for o in (0..width).step_by(V::N) {
        let y = chunk_lanes::<V>(chunk, window, width, o);
        // SAFETY: o + N ≤ width ≤ 16.
        unsafe { y.store(out.as_mut_ptr().add(o)) };
    }
}

/// `a.max(b)` for values that are never NaN (a single `maxss`).
#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Peak of an 8x grid with parabolic refinement. `grid` holds ten consecutive points spaced
/// 1/8 sample apart: the previous interval's last phase, `x[t − 1]`, the seven phases and
/// `x[t]`. Every local maximum of `|grid|` among points 1..=8 is replaced by the vertex of the
/// parabola through it and its neighbours; point 9 (`x[t]`) is refined by the next call.
#[inline(always)]
fn refined_peak(grid: &[f32; 10]) -> f32 {
    let mut v = [0.0f32; 8];
    for (l, v) in v.iter_mut().enumerate() {
        let s = 1.0f32.copysign(grid[l + 1]);
        let (a, b, c) = (s * grid[l], s * grid[l + 1], s * grid[l + 2]);
        let den = 2.0 * b - a - c;
        let d = a - c;
        let local_max = b >= a && b >= c && den > 0.0;
        // den ≥ |a − c| at a local maximum, so the correction is at most den / 8.
        let corr = 0.125 * d * d / if local_max { den } else { 1.0 };
        *v = if local_max { b + corr } else { b };
    }
    // The same reduction order as the vector implementation.
    let m = [
        fmax(v[0], v[4]),
        fmax(v[1], v[5]),
        fmax(v[2], v[6]),
        fmax(v[3], v[7]),
    ];
    fmax(fmax(fmax(m[0], m[2]), fmax(m[1], m[3])), grid[9].abs())
}

/// Interpolated peak over all banks; `refine` names the 8-lane bank (seven 8x phases and
/// `x[t]`) whose grid is refined, with `state` its carry-over (see [`Lanes::refined_chunk`]).
/// `V4` evaluates 4-wide banks, `V8` the wider ones.
#[inline(always)]
fn evaluate<V4: Lanes, V8: Lanes>(
    banks: &[Bank],
    window: &[f32],
    refine: Option<usize>,
    state: &mut [f32; 2],
) -> f32 {
    let mut peak = 0.0f32;
    let mut out = [0.0f32; 16];
    for (i, b) in banks.iter().enumerate() {
        let w = &window[b.offset..b.offset + b.taps];
        if refine == Some(i) {
            peak = fmax(peak, V8::refined_chunk(&b.coeffs, w, state));
            continue;
        }
        let len = b.taps * b.width;
        for c in 0..b.chunks {
            let chunk = &b.coeffs[c * len..(c + 1) * len];
            if b.width % V8::N == 0 {
                chunk_values::<V8>(chunk, w, b.width, &mut out);
            } else {
                chunk_values::<V4>(chunk, w, b.width, &mut out);
            }
            for &y in &out[..b.width] {
                peak = fmax(peak, y.abs());
            }
        }
    }
    peak
}

/// The portable path (SSE on x86-64).
#[inline(always)]
fn evaluate_generic(
    banks: &[Bank],
    window: &[f32],
    refine: Option<usize>,
    state: &mut [f32; 2],
) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        evaluate::<x86::Sse4, x86::Sse4>(banks, window, refine, state)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        evaluate::<Scalar4, Scalar4>(banks, window, refine, state)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn evaluate_avx2(
    banks: &[Bank],
    window: &[f32],
    refine: Option<usize>,
    state: &mut [f32; 2],
) -> f32 {
    evaluate::<x86::Sse4, x86::Avx8>(banks, window, refine, state)
}

/// Streaming true-peak detector for one channel. Allocates only in its constructors.
///
/// Stays `Clone`/`Debug` so stages that own it can be cloned (e.g. for Learn).
#[derive(Debug, Clone)]
pub struct TruePeakDetector {
    factor: usize,
    banks: Vec<Bank>,
    /// History index of the sample that ends the reported interval; equals the latency.
    sample_tap: usize,
    /// History length (largest bank span, at least `sample_tap + 1`).
    len: usize,
    /// Mirrored ring: `hist[pos..pos + len]` is `x[n], x[n − 1], ...` without wrapping.
    hist: Vec<f32>,
    pos: usize,
    avx2: bool,
    /// Bank whose 8x grid gets parabolic refinement.
    refine: Option<usize>,
    /// Refinement carry-over: the previous interval's last phase and `x[t − 1]`.
    refine_state: [f32; 2],
}

impl TruePeakDetector {
    /// The BS.1770 Annex 2 4x detector. Latency [`BS1770_LATENCY`] (5) samples.
    pub fn bs1770() -> Self {
        // Phases sit at n − 5.875 + p/4 (the 48-tap filter delays by 23.5 high-rate samples),
        // i.e. between x[n − 6] and x[n − 5]; the interval ends at x[n − 5].
        Self::from_banks(4, vec![Self::bs1770_bank(0)], BS1770_LATENCY)
    }

    /// A `factor`x detector with `taps_per_phase` taps per phase (rounded up to even),
    /// designed as a Kaiser-windowed sinc (β = 8.6, about 85 dB image rejection) with each
    /// phase normalized to unity DC gain. Latency `taps_per_phase / 2 − 1` samples.
    ///
    /// The transition band is centred on Nyquist and about `11 / taps_per_phase` of the
    /// sample rate wide, so content near Nyquist reads low. 48 taps keep the passband flat to
    /// about 0.45·fs (19.8 kHz at 44.1 kHz). Per sample it costs `(factor − 1) ·
    /// taps_per_phase` multiply-adds (fewer SIMD operations).
    pub fn oversampled(factor: usize, taps_per_phase: usize) -> Self {
        let factor = factor.max(2);
        let taps = taps_per_phase.max(2).next_multiple_of(2);
        let half = taps / 2;
        Self::from_banks(
            factor,
            vec![Bank::new(&kaiser_phases(factor, taps), 0)],
            half - 1,
        )
    }

    /// The limiter's detector (main limiter and TP safety): an 8x Kaiser interpolator with
    /// [`REFINED_TAPS`] taps per phase whose grid peaks are refined with a parabola through
    /// each local maximum and its neighbours, plus the four BS.1770 phases aligned to the
    /// same interval. Latency `REFINED_TAPS / 2 − 1` (31) samples.
    ///
    /// The plain 8x grid reads a tone at 0.45·fs up to 0.14 dB low (the peak falls between
    /// grid points); the refinement brings that under 0.004 dB, and 64 taps keep the filter
    /// flat to 0.45·fs. Including the BS.1770 phases makes it read at least what the BS.1770
    /// meter reads, whose filter overshoots some tones by up to 0.22 dB.
    pub fn refined8x() -> Self {
        let taps = REFINED_TAPS;
        let half = taps / 2;
        let sample_tap = half - 1;
        // Shift the 12-tap BS.1770 filter so its interval ends on the same sample.
        let offset = sample_tap - BS1770_LATENCY;
        // The eighth lane is the identity at x[t], so the refinement gets the whole grid
        // from one vector.
        let mut phases = kaiser_phases(8, taps);
        let mut identity = vec![0.0; taps];
        identity[sample_tap] = 1.0;
        phases.push(identity);
        let mut d = Self::from_banks(
            8,
            vec![Bank::new(&phases, 0), Self::bs1770_bank(offset)],
            sample_tap,
        );
        d.refine = Some(0);
        d
    }

    fn bs1770_bank(offset: usize) -> Bank {
        let phases: Vec<Vec<f32>> = BS1770_PHASES.iter().map(|p| p.to_vec()).collect();
        Bank::new(&phases, offset)
    }

    fn from_banks(factor: usize, banks: Vec<Bank>, sample_tap: usize) -> Self {
        let len = banks
            .iter()
            .map(Bank::span)
            .max()
            .unwrap_or(0)
            .max(sample_tap + 1);
        Self {
            factor,
            banks,
            sample_tap,
            len,
            hist: vec![0.0; 2 * len],
            pos: 0,
            avx2: detect_avx2(),
            refine: None,
            refine_state: [0.0; 2],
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

    /// The largest `Σ|c|` over the interpolating phases: how much the detector can amplify a
    /// bounded disturbance (e.g. dither noise) relative to its sample-peak size. At least 1.
    pub fn interpolation_gain_bound(&self) -> f32 {
        self.banks.iter().map(Bank::max_abs_sum).fold(1.0, f32::max)
    }

    /// Clears the history. Real-time safe.
    pub fn reset(&mut self) {
        self.hist.fill(0.0);
        self.pos = 0;
        self.refine_state = [0.0; 2];
    }

    #[inline]
    fn push(&mut self, x: f32) {
        let len = self.len;
        self.pos = if self.pos == 0 { len - 1 } else { self.pos - 1 };
        self.hist[self.pos] = x;
        self.hist[self.pos + len] = x;
    }

    #[inline]
    fn interpolated_peak(&mut self) -> f32 {
        let window = &self.hist[self.pos..self.pos + self.len];
        #[cfg(target_arch = "x86_64")]
        if self.avx2 {
            // SAFETY: `avx2` is only set when the CPU reports AVX2.
            return unsafe {
                evaluate_avx2(&self.banks, window, self.refine, &mut self.refine_state)
            };
        }
        evaluate_generic(&self.banks, window, self.refine, &mut self.refine_state)
    }

    /// Pushes one sample and returns the true peak (linear magnitude) of the interval ending
    /// [`TruePeakDetector::latency_samples`] samples ago.
    #[inline]
    pub fn process_sample(&mut self, x: f32) -> f32 {
        let (sample, interpolated) = self.process_sample_split(x);
        sample.max(interpolated)
    }

    /// Like [`TruePeakDetector::process_sample`], but returns the sample magnitude `|x[t]|` and
    /// the largest interpolated magnitude in `(t − 1, t)` separately.
    #[inline]
    pub fn process_sample_split(&mut self, x: f32) -> (f32, f32) {
        self.push(x);
        let sample = self.hist[self.pos + self.sample_tap].abs();
        (sample, self.interpolated_peak())
    }

    /// Pushes one sample and returns only `|x[t]|`, with the same latency as
    /// [`TruePeakDetector::process_sample`] and without the interpolation cost. Keeps the
    /// history current, so the caller can switch between the two at any sample (the refined
    /// detector's first interval after a switch uses `x[t − 1]` in place of the previous
    /// interval's last phase, which can only raise the refined value of `x[t − 1]`).
    #[inline]
    pub fn process_sample_peak_only(&mut self, x: f32) -> f32 {
        self.push(x);
        let xt = self.hist[self.pos + self.sample_tap];
        // Keep `x[t − 1]` exact for a later switch; the last phase is unknown, use x[t].
        self.refine_state = [xt, xt];
        xt.abs()
    }

    /// Processes a block and returns its largest true-peak value (linear).
    pub fn process_block(&mut self, block: &[f32]) -> f32 {
        block
            .iter()
            .fold(0.0, |peak, &x| peak.max(self.process_sample(x)))
    }
}

fn detect_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Phases `1..factor` of a Kaiser-windowed sinc interpolator, `taps` taps each, phase-major.
/// Phase p uses taps j = k·factor + p and sits at n − taps/2 + p/factor, i.e. between
/// x[n − taps/2] and x[n − taps/2 + 1]: the interval ends at x[n − (taps/2 − 1)].
fn kaiser_phases(factor: usize, taps: usize) -> Vec<Vec<f32>> {
    let half = taps / 2;
    let len = factor * taps;
    let centre = (factor * half) as f64;
    let beta = 8.6;
    let i0_beta = bessel_i0(beta);
    (1..factor)
        .map(|p| {
            let mut phase: Vec<f64> = (0..taps)
                .map(|k| {
                    let j = (k * factor + p) as f64;
                    let m = (j - centre) / factor as f64;
                    let r = (j - centre) / (len as f64 / 2.0);
                    let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0_beta;
                    sinc(m) * w
                })
                .collect();
            let sum: f64 = phase.iter().sum();
            phase.iter_mut().for_each(|c| *c /= sum);
            phase.into_iter().map(|c| c as f32).collect()
        })
        .collect()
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

    /// Straightforward scalar reference: phase-major dot products over the same history.
    fn reference(phases: &[Vec<f32>], offset: usize, sample_tap: usize, x: &[f32]) -> Vec<f32> {
        (0..x.len())
            .map(|n| {
                let at = |k: usize| if k <= n { x[n - k] } else { 0.0 };
                let mut peak = at(sample_tap).abs();
                for ph in phases {
                    let y: f64 = ph
                        .iter()
                        .enumerate()
                        .map(|(k, &c)| f64::from(c) * f64::from(at(offset + k)))
                        .sum();
                    peak = peak.max(y.abs() as f32);
                }
                peak
            })
            .collect()
    }

    fn noise(len: usize) -> Vec<f32> {
        let mut s = 0x1234_5678_9abc_def0u64;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 1.8
            })
            .collect()
    }

    #[test]
    fn simd_layout_matches_reference() {
        let x = noise(2000);
        let bs: Vec<Vec<f32>> = BS1770_PHASES.iter().map(|p| p.to_vec()).collect();
        let cases: Vec<(TruePeakDetector, Vec<f32>)> = vec![
            (TruePeakDetector::bs1770(), reference(&bs, 0, 5, &x)),
            (
                TruePeakDetector::oversampled(8, 48),
                reference(&kaiser_phases(8, 48), 0, 23, &x),
            ),
            (
                TruePeakDetector::oversampled(16, 30),
                reference(&kaiser_phases(16, 30), 0, 14, &x),
            ),
            (
                TruePeakDetector::oversampled(8, 64),
                reference(&kaiser_phases(8, 64), 0, 31, &x),
            ),
        ];
        for (mut d, want) in cases {
            for (n, (&v, &w)) in x.iter().zip(&want).enumerate() {
                let got = d.process_sample(v);
                assert!((got - w).abs() <= 2e-6 * w.max(1.0), "{n}: {got} vs {w}");
            }
        }
    }

    #[test]
    fn avx2_and_generic_paths_agree_bitwise() {
        let x = noise(3000);
        for make in [
            TruePeakDetector::bs1770 as fn() -> TruePeakDetector,
            TruePeakDetector::refined8x,
            || TruePeakDetector::oversampled(16, 32),
        ] {
            let mut a = make();
            let mut b = make();
            b.avx2 = false;
            for &v in &x {
                assert_eq!(a.process_sample(v).to_bits(), b.process_sample(v).to_bits());
            }
        }
    }

    /// The portable path (used off x86-64) agrees bit for bit with the SIMD paths.
    #[test]
    fn scalar_path_agrees_bitwise() {
        let x = noise(3000);
        for make in [
            TruePeakDetector::bs1770 as fn() -> TruePeakDetector,
            TruePeakDetector::refined8x,
            || TruePeakDetector::oversampled(16, 32),
        ] {
            let mut d = make();
            let mut state = [0.0f32; 2];
            for &v in &x {
                let got = d.process_sample(v);
                let window = &d.hist[d.pos..d.pos + d.len];
                let interp = evaluate::<Scalar4, Scalar4>(&d.banks, window, d.refine, &mut state);
                let want = d.hist[d.pos + d.sample_tap].abs().max(interp);
                assert_eq!(got.to_bits(), want.to_bits());
            }
        }
    }

    #[test]
    fn refined_reads_at_least_both_detectors() {
        let x = noise(3000);
        let mut s = TruePeakDetector::refined8x();
        let mut k = TruePeakDetector::oversampled(8, 64);
        let mut b = TruePeakDetector::bs1770();
        // Align the BS.1770 detector (latency 5) to the refined detector (latency 31).
        let bs: Vec<f32> = x.iter().map(|&v| b.process_sample(v)).collect();
        for (n, &v) in x.iter().enumerate() {
            let sv = s.process_sample(v);
            let kv = k.process_sample(v);
            assert!(sv >= kv);
            if n >= 26 {
                assert!(sv >= bs[n - 26], "{n}");
            }
        }
        assert_eq!(s.latency_samples(), 31);
        let g = TruePeakDetector::bs1770().interpolation_gain_bound();
        assert!((2.0..2.1).contains(&g), "{g}");
    }

    /// Tones whose peaks all fall halfway between 8x grid points (the worst case for a plain
    /// grid; a steady tone at other frequencies drifts across the grid and hides the error):
    /// the refined detector stays within 0.005 dB, the plain 8x grid reads up to 0.13 dB low.
    #[test]
    fn refined_detector_does_not_under_read_tones() {
        let mut worst_refined = 0.0f64;
        let mut worst_plain = 0.0f64;
        // Half periods are multiples of 1/8 sample, so every peak sits at the same offset.
        for f in [1.0 / 8.0, 1.0 / 4.0, 2.0 / 5.0, 4.0 / 9.0] {
            for t0 in [1.0 / 16.0, 0.03, 0.0] {
                let x: Vec<f32> = (0..1200)
                    .map(|n| (0.5 * (2.0 * PI * f * (n as f64 - t0)).cos()) as f32)
                    .collect();
                let mut r = TruePeakDetector::refined8x();
                let mut p = TruePeakDetector::oversampled(8, 64);
                let (mut mr, mut mp) = (0.0f32, 0.0f32);
                for (n, &v) in x.iter().enumerate() {
                    let (a, b) = (r.process_sample(v), p.process_sample(v));
                    if n > 200 {
                        mr = mr.max(a);
                        mp = mp.max(b);
                    }
                }
                let (dr, dp) = (
                    20.0 * (f64::from(mr) / 0.5).log10(),
                    20.0 * (f64::from(mp) / 0.5).log10(),
                );
                worst_refined = worst_refined.min(dr);
                worst_plain = worst_plain.min(dp);
            }
        }
        assert!(worst_refined > -0.005, "{worst_refined}");
        assert!(worst_plain < -0.1, "{worst_plain}");
    }

    #[test]
    fn peak_only_tracks_the_same_sample() {
        let x = noise(100);
        let mut a = TruePeakDetector::bs1770();
        let mut b = TruePeakDetector::bs1770();
        for &v in &x {
            let (s, _) = a.process_sample_split(v);
            assert_eq!(s, b.process_sample_peak_only(v));
        }
    }
}
