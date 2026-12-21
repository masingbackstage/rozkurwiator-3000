//! Oversampling (M1, PLAN.md §1).
//!
//! Linear-phase FIR halfband cascade, 2x per stage, up to 16x. Coefficients are designed
//! offline by `tools/filters/design_halfbands.py` and committed as `const` arrays in the
//! generated `oversampling/coeffs.rs`, one set for the 44.1 kHz family and one for 48 kHz;
//! 88.2 kHz and up reuse the same normalized coefficients ([`RateFamily::from_sample_rate`]).
//! Every stage passes 0..20 kHz with at most ±0.0001 dB ripple and rejects everything that
//! would alias into 0..20 kHz by at least 100 dB:
//!
//! | Family | Stage 1 (2x) | 2 (4x) | 3 (8x) | 4 (16x) | Round trip, padded |
//! |---|---|---|---|---|---|
//! | 44.1 kHz | 131 taps | 23 | 15 | 11 | 73 samples |
//! | 48 kHz | 75 taps | 19 | 11 | 11 | 44 samples |
//!
//! # Structure
//!
//! A halfband of length `4K − 1` has a centre tap of ½ and only `K` distinct non-zero side
//! taps. Each stage runs polyphase: the 2x upsampler computes one output phase as a `2K`-tap
//! symmetric FIR (`K` multiplies) and the other as a pure delay; the 2x decimator does the
//! mirror image. Filters work on contiguous history buffers (no ring indexing in the inner
//! loop), so a SIMD version can drop in later.
//!
//! # Constant latency
//!
//! Every factor's round trip is padded to the 16x round-trip latency, rounded up to whole
//! samples ([`latency_samples`]). The padding is an integer delay at the innermost
//! (oversampled) rate, so the round trip of every factor, including 1x, is a symmetric
//! linear-phase filter centred on exactly the same sample. Switching factor never changes
//! latency.
//!
//! # Use
//!
//! - [`Oversampler::process`] runs `up → f → down` in place with a closure.
//! - [`Oversampler::process_residual`] runs `y = x + ↓(f(x↑) − x↑)` (`x` delayed by the
//!   round trip), so clean audio is only delayed and never filtered.
//! - [`Oversampler::process_up`] / [`Oversampler::process_down`] split the round trip for
//!   callers that cannot use a closure.
//! - [`DryEquivalent`] is the base-rate FIR that an idle `up → down` round trip applies. The
//!   dry path runs through it so delta and bypass null against an idle wet path.
//!
//! All buffers are allocated in the constructors. Processing never allocates.
//!
//! The factor is relative to 48 kHz
//! ([`Oversampling::effective_factor`](crate::Oversampling::effective_factor)); this module
//! takes the effective factor (1, 2, 4, 8 or 16) and does not look at the sample rate.

mod coeffs;

use crate::params::rate_family_multiple;

/// log2 of the highest supported factor (16x).
pub const MAX_FACTOR_LOG2: usize = 4;

/// Number of 2x stages in the cascade.
const STAGES: usize = MAX_FACTOR_LOG2;

/// Which coefficient set to use: the 44.1 kHz family (44.1, 88.2, 176.4 kHz) or the 48 kHz
/// family (48, 96, 192 kHz).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RateFamily {
    /// 44.1 kHz and its multiples.
    Hz44k1,
    /// 48 kHz and its multiples.
    Hz48k,
}

impl RateFamily {
    /// The family of `sample_rate`. Rates are first divided down to the base family
    /// ([`rate_family_multiple`]); base rates below 46.05 kHz count as 44.1 kHz.
    pub fn from_sample_rate(sample_rate: f32) -> Self {
        let base = sample_rate / rate_family_multiple(sample_rate) as f32;
        if base < 46_050.0 {
            RateFamily::Hz44k1
        } else {
            RateFamily::Hz48k
        }
    }

    /// The family's base rate in Hz (44 100 or 48 000).
    pub const fn base_rate(self) -> f32 {
        match self {
            RateFamily::Hz44k1 => 44_100.0,
            RateFamily::Hz48k => 48_000.0,
        }
    }

    /// The `K` distinct side taps of the unit-gain halfband for `stage` (0 = 2x, 3 = 16x),
    /// outermost first (layout documented in `oversampling/coeffs.rs`).
    pub const fn halfband(self, stage: usize) -> &'static [f64] {
        match self {
            RateFamily::Hz44k1 => coeffs::HALFBANDS_44K1[stage],
            RateFamily::Hz48k => coeffs::HALFBANDS_48K[stage],
        }
    }
}

/// Round-trip latency in base-rate samples, identical for every factor (1x to 16x).
///
/// This is the 16x up/down latency rounded up to a whole sample: 73 for the 44.1 kHz family
/// and 44 for 48 kHz. It is the same number of samples at 88.2/96 kHz and above.
pub const fn latency_samples(family: RateFamily) -> usize {
    sixteenths_to_samples(round_trip_sixteenths(family, STAGES))
}

/// Unpadded round-trip latency of the first `stages` stages, in 1/16 base samples.
///
/// One stage of length `4K − 1` delays by `2K − 1` samples at its own rate in each direction,
/// so stage `s` (0-based) contributes `(2K − 1) / 2^s` base samples to the round trip.
const fn round_trip_sixteenths(family: RateFamily, stages: usize) -> usize {
    let mut total = 0;
    let mut s = 0;
    while s < stages {
        total += (2 * family.halfband(s).len() - 1) << (MAX_FACTOR_LOG2 - s);
        s += 1;
    }
    total
}

const fn sixteenths_to_samples(sixteenths: usize) -> usize {
    sixteenths.div_ceil(1 << MAX_FACTOR_LOG2)
}

/// Padding for factor `2^log2`, in samples at the oversampled rate, that brings its round
/// trip up to [`latency_samples`].
fn padding(family: RateFamily, log2: usize) -> usize {
    let target = latency_samples(family) << MAX_FACTOR_LOG2;
    let own = round_trip_sixteenths(family, log2);
    (target - own) >> (MAX_FACTOR_LOG2 - log2)
}

/// Converts a factor (1, 2, 4, 8, 16) to its log2, rounding down and clamping to `max_log2`.
#[inline]
fn factor_log2(factor: u32, max_log2: usize) -> usize {
    (factor.max(1).ilog2() as usize).min(max_log2)
}

/// Sum of `taps[j] · (w[j] + w[2K − 1 − j])` over a `2K`-sample window: one output of a
/// symmetric even-length FIR whose distinct taps are `taps`.
#[inline]
fn symmetric_dot(taps: &[f32], window: &[f32]) -> f32 {
    let k = taps.len();
    let (lo, hi) = window.split_at(k);
    taps.iter()
        .zip(lo)
        .zip(hi.iter().rev())
        .fold(0.0, |acc, ((&t, &a), &b)| acc + t * (a + b))
}

/// Outputs per SIMD block of [`symmetric_fir`].
const LANES: usize = 8;

/// `out[i] = symmetric_dot(taps, &buf[i..i + 2K])` for every `i < out.len()`.
///
/// Vectorized over outputs: each output's sum is accumulated tap by tap in the same order as
/// [`symmetric_dot`], so the result is bit-identical to it (and on every instruction set:
/// there is no fused multiply-add).
#[inline(always)]
fn symmetric_fir_generic(taps: &[f32], buf: &[f32], out: &mut [f32]) {
    let k = taps.len();
    let n = out.len();
    assert!(buf.len() + 1 >= n + 2 * k);
    let mut i = 0;
    while i + LANES <= n {
        let mut acc = [0.0f32; LANES];
        for (j, &t) in taps.iter().enumerate() {
            let a: &[f32; LANES] = buf[i + j..i + j + LANES].try_into().unwrap();
            let o = i + 2 * k - 1 - j;
            let b: &[f32; LANES] = buf[o..o + LANES].try_into().unwrap();
            for l in 0..LANES {
                acc[l] += t * (a[l] + b[l]);
            }
        }
        out[i..i + LANES].copy_from_slice(&acc);
        i += LANES;
    }
    for (o, y) in out.iter_mut().enumerate().skip(i) {
        *y = symmetric_dot(taps, &buf[o..o + 2 * k]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn symmetric_fir_avx2(taps: &[f32], buf: &[f32], out: &mut [f32]) {
    symmetric_fir_generic(taps, buf, out);
}

/// [`symmetric_fir_generic`], with AVX2 when the CPU has it (same results).
#[inline]
fn symmetric_fir(taps: &[f32], buf: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // SAFETY: AVX2 is available (runtime check).
        unsafe { symmetric_fir_avx2(taps, buf, out) };
        return;
    }
    symmetric_fir_generic(taps, buf, out);
}

/// One 2x interpolation stage (gain 2, so the output has the input's amplitude).
#[derive(Debug, Clone)]
struct UpStage {
    /// The `K` distinct even-phase taps, times 2.
    taps: Vec<f32>,
    /// `2K − 1` samples of history followed by room for one input block.
    buf: Vec<f32>,
    /// The even output phase of one block.
    even: Vec<f32>,
}

impl UpStage {
    fn new(side_taps: &[f64], max_in: usize) -> Self {
        let k = side_taps.len();
        Self {
            taps: side_taps.iter().map(|&t| (2.0 * t) as f32).collect(),
            buf: vec![0.0; 2 * k - 1 + max_in],
            even: vec![0.0; max_in],
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
    }

    /// `output.len()` must be `2 · input.len()`.
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let k = self.taps.len();
        let hist = 2 * k - 1;
        let n = input.len();
        self.buf[hist..hist + n].copy_from_slice(input);
        // buf[i + 2K − 1 − j] is x[i − j].
        symmetric_fir(&self.taps, &self.buf[..hist + n], &mut self.even[..n]);
        for ((out, &e), &c) in output
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .zip(&self.even[..n])
            .zip(&self.buf[k..k + n])
        {
            out[0] = e;
            // The odd phase has a single tap (the centre): x[i − (K − 1)].
            out[1] = c;
        }
        self.buf.copy_within(n..n + hist, 0);
    }
}

/// One 2x decimation stage (unity gain).
#[derive(Debug, Clone)]
struct DownStage {
    /// The `K` distinct side taps of the unit-gain halfband.
    taps: Vec<f32>,
    /// Even input samples: `2K − 1` of history followed by one block.
    even: Vec<f32>,
    /// Odd input samples: `K` of history followed by one block.
    odd: Vec<f32>,
}

impl DownStage {
    fn new(side_taps: &[f64], max_out: usize) -> Self {
        let k = side_taps.len();
        Self {
            taps: side_taps.iter().map(|&t| t as f32).collect(),
            even: vec![0.0; 2 * k - 1 + max_out],
            odd: vec![0.0; k + max_out],
        }
    }

    fn reset(&mut self) {
        self.even.fill(0.0);
        self.odd.fill(0.0);
    }

    /// `input.len()` must be `2 · output.len()`.
    fn process(&mut self, input: &[f32], output: &mut [f32]) {
        let k = self.taps.len();
        let (he, ho) = (2 * k - 1, k);
        let n = output.len();
        for (i, pair) in input.as_chunks::<2>().0.iter().enumerate().take(n) {
            self.even[he + i] = pair[0];
            self.odd[ho + i] = pair[1];
        }
        // y[i] = Σ h[2j]·v_even[i − j] + ½·v_odd[i − K]
        symmetric_fir(&self.taps, &self.even[..he + n], output);
        for (out, &o) in output.iter_mut().zip(&self.odd[..n]) {
            *out += 0.5 * o;
        }
        self.even.copy_within(n..n + he, 0);
        self.odd.copy_within(n..n + ho, 0);
    }
}

/// Fixed integer delay applied in place to blocks.
#[derive(Debug, Clone, Default)]
struct BlockDelay {
    buf: Vec<f32>,
    pos: usize,
}

impl BlockDelay {
    fn new(delay: usize) -> Self {
        Self {
            buf: vec![0.0; delay],
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    fn process(&mut self, block: &mut [f32]) {
        let len = self.buf.len();
        if len == 0 {
            return;
        }
        for s in block {
            std::mem::swap(s, &mut self.buf[self.pos]);
            self.pos += 1;
            if self.pos == len {
                self.pos = 0;
            }
        }
    }
}

/// Mono halfband up/down sampler for factors 1, 2, 4, 8 and 16.
///
/// Lifecycle: [`Oversampler::new`] allocates for a maximum factor and block size; after that
/// nothing allocates. Use one instance per channel.
///
/// Changing the factor between calls clears the filter state (the stages that become active
/// hold stale history), so the oversampled signal after a switch starts from silence.
/// Click-free switching (PLAN.md §1: 20 ms crossfade from a pre-rolled state) is the
/// caller's job. The residual form's dry delay is not cleared, so with an identity `f`
/// [`Oversampler::process_residual`] stays an exact delay across a switch.
#[derive(Debug, Clone)]
pub struct Oversampler {
    family: RateFamily,
    max_log2: usize,
    max_block: usize,
    factor_log2: usize,
    up: Vec<UpStage>,
    down: Vec<DownStage>,
    /// Padding to the 16x latency at the innermost rate, one per factor.
    pads: Vec<BlockDelay>,
    /// Base-rate delay of the dry input for [`Oversampler::process_residual`].
    dry: BlockDelay,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    /// Copy of the upsampled input for the residual form.
    up_copy: Vec<f32>,
    /// Base-rate scratch for the downsampled residual.
    scratch: Vec<f32>,
    /// Length (base frames) of the last `process_up` and which buffer holds its output.
    up_len: usize,
    up_in_a: bool,
}

impl Oversampler {
    /// Allocates an oversampler for factors up to `2^max_factor_log2` (at most 16x) and
    /// blocks of at most `max_block` base-rate frames.
    pub fn new(family: RateFamily, max_factor_log2: usize, max_block: usize) -> Self {
        let max_log2 = max_factor_log2.min(MAX_FACTOR_LOG2);
        let max_block = max_block.max(1);
        let up = (0..max_log2)
            .map(|s| UpStage::new(family.halfband(s), max_block << s))
            .collect();
        let down = (0..max_log2)
            .map(|s| DownStage::new(family.halfband(s), max_block << s))
            .collect();
        let pads = (0..=max_log2)
            .map(|log2| BlockDelay::new(padding(family, log2)))
            .collect();
        let os_len = max_block << max_log2;
        Self {
            family,
            max_log2,
            max_block,
            factor_log2: 0,
            up,
            down,
            pads,
            dry: BlockDelay::new(latency_samples(family)),
            buf_a: vec![0.0; os_len],
            buf_b: vec![0.0; os_len],
            up_copy: vec![0.0; os_len],
            scratch: vec![0.0; max_block],
            up_len: 0,
            up_in_a: true,
        }
    }

    /// The coefficient family this instance was built for.
    pub fn family(&self) -> RateFamily {
        self.family
    }

    /// The largest factor this instance supports.
    pub fn max_factor(&self) -> u32 {
        1 << self.max_log2
    }

    /// The largest block (base-rate frames) [`Oversampler::process_up`] accepts.
    pub fn max_block(&self) -> usize {
        self.max_block
    }

    /// The factor used by the last call.
    pub fn factor(&self) -> u32 {
        1 << self.factor_log2
    }

    /// Round-trip latency in base-rate samples; the same for every factor.
    pub fn latency_samples(&self) -> usize {
        latency_samples(self.family)
    }

    /// Clears all filter and delay state. Real-time safe.
    pub fn reset(&mut self) {
        self.reset_filters();
        self.dry.reset();
    }

    /// Clears the state that depends on the factor: the up/down stages and the padding.
    fn reset_filters(&mut self) {
        self.up.iter_mut().for_each(UpStage::reset);
        self.down.iter_mut().for_each(DownStage::reset);
        self.pads.iter_mut().for_each(BlockDelay::reset);
        self.up_len = 0;
    }

    fn select_factor(&mut self, factor: u32) -> usize {
        let log2 = factor_log2(factor, self.max_log2);
        if log2 != self.factor_log2 {
            // The base-rate dry delay of the residual form does not depend on the factor; it
            // keeps running so clean audio is not muted for a round trip.
            self.reset_filters();
            self.factor_log2 = log2;
        }
        log2
    }

    /// Upsamples `input` by `factor` (1, 2, 4, 8 or 16; other values round down to a power of
    /// two and clamp to [`Oversampler::max_factor`]) and returns the oversampled block,
    /// `factor · input.len()` samples long, for the caller to modify in place before
    /// [`Oversampler::process_down`].
    ///
    /// Only the first [`Oversampler::max_block`] frames of `input` are used.
    pub fn process_up(&mut self, input: &[f32], factor: u32) -> &mut [f32] {
        let log2 = self.select_factor(factor);
        let n = input.len().min(self.max_block);
        let input = &input[..n];
        let mut in_a = true;
        let mut len = n;
        if log2 == 0 {
            self.buf_a[..n].copy_from_slice(input);
        } else {
            self.up[0].process(input, &mut self.buf_a[..2 * n]);
            len = 2 * n;
            for stage in &mut self.up[1..log2] {
                if in_a {
                    stage.process(&self.buf_a[..len], &mut self.buf_b[..2 * len]);
                } else {
                    stage.process(&self.buf_b[..len], &mut self.buf_a[..2 * len]);
                }
                in_a = !in_a;
                len *= 2;
            }
        }
        self.up_len = n;
        self.up_in_a = in_a;
        let out = if in_a {
            &mut self.buf_a[..len]
        } else {
            &mut self.buf_b[..len]
        };
        self.pads[log2].process(out);
        out
    }

    /// Downsamples the block returned by the last [`Oversampler::process_up`] into `output`,
    /// which should be as long as that call's input (extra samples are left untouched).
    pub fn process_down(&mut self, output: &mut [f32]) {
        let log2 = self.factor_log2;
        let n = self.up_len.min(output.len());
        let output = &mut output[..n];
        let mut in_a = self.up_in_a;
        if log2 == 0 {
            output.copy_from_slice(&self.buf_a[..n]);
            return;
        }
        let mut len = n << log2;
        for stage in self.down[1..log2].iter_mut().rev() {
            if in_a {
                stage.process(&self.buf_a[..len], &mut self.buf_b[..len / 2]);
            } else {
                stage.process(&self.buf_b[..len], &mut self.buf_a[..len / 2]);
            }
            in_a = !in_a;
            len /= 2;
        }
        let src = if in_a {
            &self.buf_a[..len]
        } else {
            &self.buf_b[..len]
        };
        self.down[0].process(src, output);
    }

    /// Runs `block → up → f → down → block` in place. `f` sees each oversampled chunk (blocks
    /// longer than [`Oversampler::max_block`] are split). The output is delayed by
    /// [`Oversampler::latency_samples`].
    pub fn process(&mut self, block: &mut [f32], factor: u32, mut f: impl FnMut(&mut [f32])) {
        for chunk in block.chunks_mut(self.max_block) {
            f(self.process_up(chunk, factor));
            self.process_down(chunk);
        }
    }

    /// Residual form: `y = x + ↓(f(x↑) − x↑)` with `x` delayed by the round trip. `f` sees
    /// the oversampled signal and modifies it in place; only the change it makes goes through
    /// the decimator, so when `f` does nothing the output is exactly the delayed input.
    pub fn process_residual(
        &mut self,
        block: &mut [f32],
        factor: u32,
        mut f: impl FnMut(&mut [f32]),
    ) {
        let max_block = self.max_block;
        for chunk in block.chunks_mut(max_block) {
            let n = chunk.len();
            let len = self.process_up(chunk, factor).len();
            let os = if self.up_in_a {
                &mut self.buf_a[..len]
            } else {
                &mut self.buf_b[..len]
            };
            let copy = &mut self.up_copy[..len];
            copy.copy_from_slice(os);
            f(os);
            for (y, &x) in os.iter_mut().zip(copy.iter()) {
                *y -= x;
            }
            let mut scratch = std::mem::take(&mut self.scratch);
            self.process_down(&mut scratch[..n]);
            self.dry.process(chunk);
            for (y, &r) in chunk.iter_mut().zip(&scratch[..n]) {
                *y += r;
            }
            self.scratch = scratch;
        }
    }
}

/// The base-rate linear filter an idle `up → down` round trip applies, for each factor.
///
/// It is a symmetric FIR of `2 · latency + 1` taps centred on [`latency_samples`], so the
/// dry path can be matched to an idle wet path (delta and bypass null). For 1x it is a pure
/// delay. Kernels are derived in `f64` straight from the halfband coefficients (noble
/// identities), not by measuring an [`Oversampler`], so tests comparing the two are
/// meaningful.
///
/// Unlike [`Oversampler`], switching factor is seamless: the history is the raw input, so the
/// new kernel applies from the next sample on (crossfading is still advisable).
#[derive(Debug, Clone)]
pub struct DryEquivalent {
    /// Kernel per factor log2, each `2 · latency + 1` taps. Index 0 is unused (pure delay).
    kernels: Vec<Vec<f32>>,
    latency: usize,
    max_block: usize,
    factor_log2: usize,
    /// `2 · latency` samples of history followed by room for one block.
    buf: Vec<f32>,
}

impl DryEquivalent {
    /// Allocates the kernels for every factor up to 16x and a history for blocks of up to
    /// `max_block` frames (longer blocks are split).
    pub fn new(family: RateFamily, max_block: usize) -> Self {
        let latency = latency_samples(family);
        let max_block = max_block.max(1);
        let kernels = (0..=MAX_FACTOR_LOG2)
            .map(|log2| {
                dry_kernel(family, log2)
                    .into_iter()
                    .map(|t| t as f32)
                    .collect()
            })
            .collect();
        Self {
            kernels,
            latency,
            max_block,
            factor_log2: 0,
            buf: vec![0.0; 2 * latency + max_block],
        }
    }

    /// Selects the factor whose round trip to match (1, 2, 4, 8 or 16).
    pub fn set_factor(&mut self, factor: u32) {
        self.factor_log2 = factor_log2(factor, MAX_FACTOR_LOG2);
    }

    /// The selected factor.
    pub fn factor(&self) -> u32 {
        1 << self.factor_log2
    }

    /// Latency in base-rate samples (equals [`latency_samples`]).
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// The `2 · latency + 1` taps applied for `factor`.
    pub fn kernel(&self, factor: u32) -> &[f32] {
        &self.kernels[factor_log2(factor, MAX_FACTOR_LOG2)]
    }

    /// Clears the history. Real-time safe.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
    }

    /// Filters `block` in place.
    pub fn process(&mut self, block: &mut [f32]) {
        let d = self.latency;
        let hist = 2 * d;
        for chunk in block.chunks_mut(self.max_block) {
            let n = chunk.len();
            self.buf[hist..hist + n].copy_from_slice(chunk);
            if self.factor_log2 == 0 {
                chunk.copy_from_slice(&self.buf[d..d + n]);
            } else {
                let kernel = &self.kernels[self.factor_log2];
                let (outer, centre) = (&kernel[..d], kernel[d]);
                for (i, y) in chunk.iter_mut().enumerate() {
                    // buf[i + 2d − j] is x[i − j]; the kernel is symmetric about d.
                    let w = &self.buf[i..=i + hist];
                    let (lo, rest) = w.split_at(d);
                    let (mid, hi) = rest.split_at(1);
                    *y = outer
                        .iter()
                        .zip(lo)
                        .zip(hi.iter().rev())
                        .fold(centre * mid[0], |acc, ((&t, &a), &b)| acc + t * (a + b));
                }
            }
            self.buf.copy_within(n..n + hist, 0);
        }
    }
}

/// The full unit-gain halfband of `stage` (length `4K − 1`), from the `f32`-rounded taps the
/// processing code uses.
fn full_halfband(family: RateFamily, stage: usize) -> Vec<f64> {
    let side = family.halfband(stage);
    let k = side.len();
    let mut h = vec![0.0; 4 * k - 1];
    for (i, &t) in side.iter().enumerate() {
        let t = f64::from(t as f32);
        h[2 * i] = t;
        h[4 * k - 2 - 2 * i] = t;
    }
    h[2 * k - 1] = 0.5;
    h
}

fn convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        if x != 0.0 {
            for (o, &y) in out[i..].iter_mut().zip(b) {
                *o += x * y;
            }
        }
    }
    out
}

/// Base-rate impulse response of the idle round trip at factor `2^log2`, `2·latency + 1` taps.
///
/// By the noble identities the cascade of stages `1..=m` equals one filter
/// `H(z) = Π_s H_s(z^(2^(m−s)))` at the oversampled rate. Upsampling (gain `2^m`), `H`, the
/// padding delay `P`, `H` again and decimation keep every `2^m`-th sample of
/// `2^m · z^−P · H(z)²`.
fn dry_kernel(family: RateFamily, log2: usize) -> Vec<f64> {
    let latency = latency_samples(family);
    let mut kernel = vec![0.0; 2 * latency + 1];
    if log2 == 0 {
        kernel[latency] = 1.0;
        return kernel;
    }
    let mut cascade = vec![1.0];
    for stage in 0..log2 {
        let h = full_halfband(family, stage);
        let spread = 1 << (log2 - 1 - stage);
        let mut up = vec![0.0; (h.len() - 1) * spread + 1];
        for (i, &t) in h.iter().enumerate() {
            up[i * spread] = t;
        }
        cascade = convolve(&cascade, &up);
    }
    let round_trip = convolve(&cascade, &cascade);
    let m = 1usize << log2;
    let pad = padding(family, log2);
    for (q, k) in kernel.iter_mut().enumerate() {
        if let Some(j) = (q * m).checked_sub(pad) {
            *k = round_trip.get(j).map_or(0.0, |&v| v * m as f64);
        }
    }
    // Symmetric in exact arithmetic; average the rounding noise away so the symmetric FIR in
    // `process` is exact.
    for j in 0..latency {
        let avg = 0.5 * (kernel[j] + kernel[2 * latency - j]);
        kernel[j] = avg;
        kernel[2 * latency - j] = avg;
    }
    kernel
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_matches_plan() {
        assert_eq!(latency_samples(RateFamily::Hz44k1), 73);
        assert_eq!(latency_samples(RateFamily::Hz48k), 44);
        for family in [RateFamily::Hz44k1, RateFamily::Hz48k] {
            for log2 in 0..=MAX_FACTOR_LOG2 {
                let own = round_trip_sixteenths(family, log2);
                assert_eq!(
                    own + (padding(family, log2) << (MAX_FACTOR_LOG2 - log2)),
                    latency_samples(family) << MAX_FACTOR_LOG2
                );
            }
        }
    }

    #[test]
    fn family_from_rate() {
        use RateFamily::*;
        for (sr, f) in [
            (44_100.0, Hz44k1),
            (48_000.0, Hz48k),
            (88_200.0, Hz44k1),
            (96_000.0, Hz48k),
            (176_400.0, Hz44k1),
            (192_000.0, Hz48k),
            (32_000.0, Hz44k1),
        ] {
            assert_eq!(RateFamily::from_sample_rate(sr), f, "{sr}");
        }
    }

    #[test]
    fn halfband_structure() {
        for family in [RateFamily::Hz44k1, RateFamily::Hz48k] {
            for s in 0..STAGES {
                let h = full_halfband(family, s);
                let dc: f64 = h.iter().sum();
                // DC sits inside the ±1e-5 passband ripple.
                assert!((dc - 1.0).abs() < 1.2e-5, "{family:?} stage {s}: DC {dc}");
                for (a, b) in h.iter().zip(h.iter().rev()) {
                    assert_eq!(a, b);
                }
            }
        }
    }

    #[test]
    fn dry_kernels_have_unit_dc() {
        for family in [RateFamily::Hz44k1, RateFamily::Hz48k] {
            for log2 in 0..=MAX_FACTOR_LOG2 {
                let k = dry_kernel(family, log2);
                let dc: f64 = k.iter().sum();
                assert!((dc - 1.0).abs() < 1e-4, "{family:?} {log2}: {dc}");
            }
        }
    }
}
