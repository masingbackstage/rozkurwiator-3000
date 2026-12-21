//! Loudness metering (M1, PLAN.md §6).
//!
//! ITU-R BS.1770-4 / EBU R128 loudness, streaming and allocation-free after construction:
//!
//! - [`KWeighting`]: the BS.1770 pre-filter (high shelf + RLB high-pass) for any sample rate,
//!   using the libebur128 formulas, in `f64`.
//! - [`LoudnessMeter`]: momentary (400 ms), short-term (3 s), integrated (gated) loudness and
//!   loudness range (EBU Tech 3342), plus the maxima of momentary and short-term.
//!
//! The meter sums K-weighted energy into 100 ms sub-blocks (`(fs + 5) / 10` samples, as in
//! libebur128). Momentary and short-term are the means of the last 4 and 30 sub-blocks, so
//! they update every 100 ms. Every 100 ms sub-block also completes a 400 ms gating block
//! (75 % overlap), and every 10th, from 3 s on, a short-term block for LRA (1 s hop).
//!
//! Gating never stores blocks. Blocks above the -70 LUFS absolute gate go into a fixed
//! histogram of 10 000 bins of 0.01 LU (-70 to +30 LUFS) that keeps both the count and the
//! summed energy per bin. The relative gate (-10 LU for integrated, -20 LU for LRA) then works
//! on exact energies; only the bin the relative threshold falls in is split, in proportion
//! to where the threshold sits inside it. LRA percentiles resolve to the mean energy of the
//! bin that holds them. PLAN.md planned 1000 bins of 0.1 LU; on random programmes that split
//! bin alone cost up to 0.009 LU against libebur128, so the bins are 10x finer (120 kB per
//! histogram, two per meter).
//!
//! Channel weights `G` are 1 for every channel by default (mono and stereo);
//! [`LoudnessMeter::with_weights`] takes per-channel weights for surround
//! ([`SURROUND_5_1_WEIGHTS`]: LFE 0, surrounds 1.41). A mono signal is not doubled, so a mono
//! 1 kHz sine at -23 dBFS reads -26 LUFS, as in libebur128.
//!
//! Non-finite input samples (NaN, ±inf) are measured as 0, so one bad sample cannot poison
//! the K-weighting filter state and every reading after it.
//!
//! The K-weighted energy ratio for matched bypass (PLAN.md §6) arrives with M5.

use crate::util::flush_denormal_f64;

/// Offset in the BS.1770 loudness formula: `L = −0.691 + 10·log10(Σ G·z)`.
pub const LOUDNESS_OFFSET: f64 = -0.691;

/// Absolute gate for integrated loudness and LRA, LUFS.
pub const ABSOLUTE_GATE_LUFS: f64 = -70.0;

/// Relative gate for integrated loudness, LU below the absolute-gated mean.
pub const RELATIVE_GATE_LU: f64 = -10.0;

/// Relative gate for loudness range (EBU Tech 3342), LU.
pub const LRA_RELATIVE_GATE_LU: f64 = -20.0;

/// Number of bins in the gating histograms.
pub const HISTOGRAM_BINS: usize = 10_000;

/// Width of one histogram bin, LU.
pub const HISTOGRAM_STEP_LU: f64 = 0.01;

/// BS.1770 channel weights for 5.1 in the WAV / SMPTE order L, R, C, LFE, Ls, Rs: the LFE is
/// not measured and the surrounds count +1.5 dB (1.41, as in libebur128).
pub const SURROUND_5_1_WEIGHTS: [f64; 6] = [1.0, 1.0, 1.0, 0.0, 1.41, 1.41];

/// Sub-blocks (100 ms) per momentary window.
const MOMENTARY_SUB_BLOCKS: usize = 4;
/// Sub-blocks per short-term window.
const SHORT_TERM_SUB_BLOCKS: usize = 30;
/// Sub-blocks between short-term blocks used for LRA.
const LRA_HOP_SUB_BLOCKS: u64 = 10;

/// Mean-square energy to LUFS. Zero or negative energy gives `-inf`.
#[inline]
pub fn energy_to_lufs(energy: f64) -> f64 {
    if energy > 0.0 {
        LOUDNESS_OFFSET + 10.0 * energy.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// LUFS to mean-square energy.
#[inline]
pub fn lufs_to_energy(lufs: f64) -> f64 {
    10f64.powf((lufs - LOUDNESS_OFFSET) / 10.0)
}

/// Transposed direct form II biquad in `f64`.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    z1: f64,
    z2: f64,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.z1;
        self.z1 = flush_denormal_f64(self.b1 * x - self.a1 * y + self.z2);
        self.z2 = flush_denormal_f64(self.b2 * x - self.a2 * y);
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// The BS.1770 K-weighting pre-filter for one channel.
///
/// Coefficients follow libebur128, which re-derives the two analog prototypes so the filter
/// matches the recommendation's 48 kHz coefficients and stays correct at any sample rate.
#[derive(Debug, Clone, Copy)]
pub struct KWeighting {
    shelf: Biquad,
    highpass: Biquad,
}

impl KWeighting {
    /// Designs the filter for `sample_rate` Hz.
    pub fn new(sample_rate: f64) -> Self {
        // Stage 1: high shelf, +4 dB above about 1.7 kHz.
        let f0 = 1_681.974_450_955_533;
        let gain_db = 3.999_843_853_973_347;
        let q = 0.707_175_236_955_419_6;
        let k = (std::f64::consts::PI * f0 / sample_rate).tan();
        let vh = 10f64.powf(gain_db / 20.0);
        let vb = vh.powf(0.499_666_774_154_541_6);
        let a0 = 1.0 + k / q + k * k;
        let shelf = Biquad {
            b0: (vh + vb * k / q + k * k) / a0,
            b1: 2.0 * (k * k - vh) / a0,
            b2: (vh - vb * k / q + k * k) / a0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            ..Biquad::default()
        };

        // Stage 2: RLB high-pass at about 38 Hz.
        let f0 = 38.135_470_876_024_44;
        let q = 0.500_327_037_323_877_3;
        let k = (std::f64::consts::PI * f0 / sample_rate).tan();
        let a0 = 1.0 + k / q + k * k;
        let highpass = Biquad {
            b0: 1.0,
            b1: -2.0,
            b2: 1.0,
            a1: 2.0 * (k * k - 1.0) / a0,
            a2: (1.0 - k / q + k * k) / a0,
            ..Biquad::default()
        };
        Self { shelf, highpass }
    }

    /// Filters one sample.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        self.highpass.process(self.shelf.process(x))
    }

    /// Clears the filter state.
    pub fn reset(&mut self) {
        self.shelf.reset();
        self.highpass.reset();
    }
}

/// Fixed histogram of block energies: count and summed energy per [`HISTOGRAM_STEP_LU`]
/// (0.01 LU) bin.
#[derive(Debug, Clone)]
struct GateHistogram {
    counts: Vec<u32>,
    energy: Vec<f64>,
    total_count: u64,
    total_energy: f64,
}

impl GateHistogram {
    fn new() -> Self {
        Self {
            counts: vec![0; HISTOGRAM_BINS],
            energy: vec![0.0; HISTOGRAM_BINS],
            total_count: 0,
            total_energy: 0.0,
        }
    }

    fn reset(&mut self) {
        self.counts.fill(0);
        self.energy.fill(0.0);
        self.total_count = 0;
        self.total_energy = 0.0;
    }

    /// Bin index and position inside the bin (0..1) of `lufs`.
    fn locate(lufs: f64) -> (usize, f64) {
        let x = ((lufs - ABSOLUTE_GATE_LUFS) / HISTOGRAM_STEP_LU).max(0.0);
        let bin = (x as usize).min(HISTOGRAM_BINS - 1);
        (bin, (x - bin as f64).clamp(0.0, 1.0))
    }

    /// Adds a block if it passes the absolute gate.
    fn add(&mut self, block_energy: f64) {
        if block_energy < lufs_to_energy(ABSOLUTE_GATE_LUFS) || !block_energy.is_finite() {
            return;
        }
        let (bin, _) = Self::locate(energy_to_lufs(block_energy));
        self.counts[bin] += 1;
        self.energy[bin] += block_energy;
        self.total_count += 1;
        self.total_energy += block_energy;
    }

    /// The relative threshold's bin and the fraction of that bin above the threshold (every
    /// later bin is wholly above it). `None` without blocks.
    fn relative_gate(&self, gate_lu: f64) -> Option<(usize, f64)> {
        if self.total_count == 0 {
            return None;
        }
        let mean = self.total_energy / self.total_count as f64;
        let threshold = energy_to_lufs(mean) + gate_lu;
        if threshold < ABSOLUTE_GATE_LUFS {
            return Some((0, 1.0));
        }
        let (bin, pos) = Self::locate(threshold);
        Some((bin, 1.0 - pos))
    }

    /// Mean energy of the blocks above the relative gate.
    fn gated_mean(&self, gate_lu: f64) -> Option<f64> {
        let (bin, frac) = self.relative_gate(gate_lu)?;
        let mut count = frac * self.counts[bin] as f64;
        let mut energy = frac * self.energy[bin];
        for (&c, &e) in self.counts[bin + 1..].iter().zip(&self.energy[bin + 1..]) {
            count += c as f64;
            energy += e;
        }
        (count > 0.0).then(|| energy / count)
    }

    /// EBU Tech 3342 loudness range: spread between the 10th and 95th percentile of the
    /// blocks above the relative gate. Percentile ranks follow libebur128.
    fn loudness_range(&self, gate_lu: f64) -> f64 {
        let Some((first, frac)) = self.relative_gate(gate_lu) else {
            return 0.0;
        };
        // Whole bins only for ranking; take the threshold bin if most of it is above.
        let first = if frac >= 0.5 { first } else { first + 1 };
        let size: u64 = self.counts[first.min(HISTOGRAM_BINS)..]
            .iter()
            .map(|&c| u64::from(c))
            .sum();
        if size == 0 {
            return 0.0;
        }
        let rank = |p: f64| ((size - 1) as f64 * p + 0.5) as u64;
        let value = |rank: u64| {
            let mut seen = 0;
            for bin in first..HISTOGRAM_BINS {
                seen += u64::from(self.counts[bin]);
                if seen > rank {
                    return energy_to_lufs(self.energy[bin] / self.counts[bin] as f64);
                }
            }
            f64::NAN
        };
        value(rank(0.95)) - value(rank(0.10))
    }
}

/// Streaming BS.1770 / EBU R128 loudness meter for up to `channels` channels.
///
/// Allocates in [`LoudnessMeter::new`] only. Feed audio with [`LoudnessMeter::process`];
/// read values at any time. All loudness values are in LUFS (`-inf` for silence), LRA in LU.
#[derive(Debug, Clone)]
pub struct LoudnessMeter {
    sample_rate: f32,
    filters: Vec<KWeighting>,
    /// BS.1770 channel weight `G` per channel, same length as `filters`.
    weights: Vec<f64>,
    sub_block_len: usize,
    /// K-weighted energy (weighted sum over channels of `y²`) of the current sub-block so far.
    acc: f64,
    acc_len: usize,
    /// Energies of the last 30 completed sub-blocks, a ring.
    sub_blocks: [f64; SHORT_TERM_SUB_BLOCKS],
    ring_pos: usize,
    completed: u64,
    momentary: f64,
    short_term: f64,
    max_momentary: f64,
    max_short_term: f64,
    integrated: f64,
    gating: GateHistogram,
    lra_blocks: GateHistogram,
}

impl LoudnessMeter {
    /// Creates a meter for `channels` channels at `sample_rate` Hz, every channel weighted
    /// 1 (mono, stereo). Allocates.
    pub fn new(sample_rate: f32, channels: usize) -> Self {
        Self::with_weights(sample_rate, &vec![1.0; channels.max(1)])
    }

    /// Creates a meter with one BS.1770 channel weight `G` per channel (e.g.
    /// [`SURROUND_5_1_WEIGHTS`]); a weight of 0 leaves that channel out. Non-finite or negative
    /// weights count as 0. An empty slice gives one channel of weight 1. Allocates.
    pub fn with_weights(sample_rate: f32, weights: &[f64]) -> Self {
        let weights: Vec<f64> = if weights.is_empty() {
            vec![1.0]
        } else {
            weights
                .iter()
                .map(|&g| if g.is_finite() && g > 0.0 { g } else { 0.0 })
                .collect()
        };
        let sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        Self {
            sample_rate,
            filters: vec![KWeighting::new(f64::from(sample_rate)); weights.len()],
            weights,
            // libebur128 rounds the 100 ms block to the nearest sample.
            sub_block_len: ((sample_rate.round() as usize + 5) / 10).max(1),
            acc: 0.0,
            acc_len: 0,
            sub_blocks: [0.0; SHORT_TERM_SUB_BLOCKS],
            ring_pos: 0,
            completed: 0,
            momentary: 0.0,
            short_term: 0.0,
            max_momentary: 0.0,
            max_short_term: 0.0,
            integrated: f64::NEG_INFINITY,
            gating: GateHistogram::new(),
            lra_blocks: GateHistogram::new(),
        }
    }

    /// The sample rate the meter was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// The number of channels measured.
    pub fn channels(&self) -> usize {
        self.filters.len()
    }

    /// The BS.1770 weight of each channel.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Forgets everything measured so far, including integrated loudness. Real-time safe.
    pub fn reset(&mut self) {
        self.filters.iter_mut().for_each(KWeighting::reset);
        self.acc = 0.0;
        self.acc_len = 0;
        self.sub_blocks = [0.0; SHORT_TERM_SUB_BLOCKS];
        self.ring_pos = 0;
        self.completed = 0;
        self.momentary = 0.0;
        self.short_term = 0.0;
        self.max_momentary = 0.0;
        self.max_short_term = 0.0;
        self.integrated = f64::NEG_INFINITY;
        self.gating.reset();
        self.lra_blocks.reset();
    }

    /// Measures planar audio: one slice per channel, all the same length (the shortest one
    /// is used). Slices beyond [`LoudnessMeter::channels`] are ignored; missing channels
    /// count as silence. Non-finite samples are measured as 0. Real-time safe.
    pub fn process(&mut self, channels: &[&[f32]]) {
        let channels = &channels[..channels.len().min(self.filters.len())];
        let len = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let mut start = 0;
        while start < len {
            let n = (self.sub_block_len - self.acc_len).min(len - start);
            for ((filter, &g), ch) in self.filters.iter_mut().zip(&self.weights).zip(channels) {
                if g == 0.0 {
                    continue;
                }
                let energy = ch[start..start + n].iter().fold(0.0, |sum, &x| {
                    // A NaN or inf would stay in the filter state for good.
                    let x = if x.is_finite() { f64::from(x) } else { 0.0 };
                    let y = filter.process(x);
                    sum + y * y
                });
                self.acc += g * energy;
            }
            self.acc_len += n;
            start += n;
            if self.acc_len == self.sub_block_len {
                self.complete_sub_block();
            }
        }
    }

    fn complete_sub_block(&mut self) {
        self.sub_blocks[self.ring_pos] = self.acc;
        self.ring_pos = (self.ring_pos + 1) % SHORT_TERM_SUB_BLOCKS;
        self.acc = 0.0;
        self.acc_len = 0;
        self.completed += 1;

        let window_energy = |subs: usize| {
            let sum: f64 = (1..=subs)
                .map(|back| {
                    self.sub_blocks
                        [(self.ring_pos + SHORT_TERM_SUB_BLOCKS - back) % SHORT_TERM_SUB_BLOCKS]
                })
                .sum();
            sum / (subs * self.sub_block_len) as f64
        };
        self.momentary = window_energy(MOMENTARY_SUB_BLOCKS);
        self.short_term = window_energy(SHORT_TERM_SUB_BLOCKS);
        self.max_momentary = self.max_momentary.max(self.momentary);
        self.max_short_term = self.max_short_term.max(self.short_term);

        if self.completed >= MOMENTARY_SUB_BLOCKS as u64 {
            self.gating.add(self.momentary);
            self.integrated = self
                .gating
                .gated_mean(RELATIVE_GATE_LU)
                .map_or(f64::NEG_INFINITY, energy_to_lufs);
        }
        let st = SHORT_TERM_SUB_BLOCKS as u64;
        if self.completed >= st && (self.completed - st).is_multiple_of(LRA_HOP_SUB_BLOCKS) {
            self.lra_blocks.add(self.short_term);
        }
    }

    /// Momentary loudness: the last 400 ms, updated every 100 ms.
    pub fn momentary(&self) -> f64 {
        energy_to_lufs(self.momentary)
    }

    /// Short-term loudness: the last 3 s, updated every 100 ms.
    pub fn short_term(&self) -> f64 {
        energy_to_lufs(self.short_term)
    }

    /// Largest momentary loudness since the last reset.
    pub fn max_momentary(&self) -> f64 {
        energy_to_lufs(self.max_momentary)
    }

    /// Largest short-term loudness since the last reset.
    pub fn max_short_term(&self) -> f64 {
        energy_to_lufs(self.max_short_term)
    }

    /// Gated integrated loudness since the last reset.
    pub fn integrated(&self) -> f64 {
        self.integrated
    }

    /// Loudness range (EBU Tech 3342) since the last reset, LU. 0 before 3 s of audio.
    pub fn loudness_range(&self) -> f64 {
        self.lra_blocks.loudness_range(LRA_RELATIVE_GATE_LU)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The recommendation's 48 kHz coefficients (BS.1770-4, Tables 1 and 2).
    #[test]
    fn k_weighting_matches_bs1770_at_48k() {
        let k = KWeighting::new(48_000.0);
        let s = k.shelf;
        let close = |a: f64, b: f64| (a - b).abs() < 1e-8;
        assert!(close(s.b0, 1.535_124_859_586_97));
        assert!(close(s.b1, -2.691_696_189_406_38));
        assert!(close(s.b2, 1.198_392_810_852_85));
        assert!(close(s.a1, -1.690_659_293_182_41));
        assert!(close(s.a2, 0.732_480_774_215_85));
        let h = k.highpass;
        assert!(close(h.a1, -1.990_047_454_833_98));
        assert!(close(h.a2, 0.990_072_250_366_21));
    }

    #[test]
    fn silence_is_minus_infinity() {
        let mut m = LoudnessMeter::new(48_000.0, 2);
        let z = vec![0.0; 48_000];
        m.process(&[&z, &z]);
        assert_eq!(m.momentary(), f64::NEG_INFINITY);
        assert_eq!(m.integrated(), f64::NEG_INFINITY);
        assert_eq!(m.loudness_range(), 0.0);
    }

    /// Deterministic noise in [-0.5, 0.5).
    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
            })
            .collect()
    }

    /// One NaN or infinity must not break the meter for good: it reads exactly as if the
    /// sample were 0.
    #[test]
    fn non_finite_samples_are_measured_as_zero() {
        let fs = 48_000.0;
        let clean = noise(6 * 48_000, 3);
        let mut bad = clean.clone();
        let mut zeroed = clean.clone();
        for (i, v) in [
            (1_000, f32::NAN),
            (50_000, f32::INFINITY),
            (50_001, f32::NEG_INFINITY),
        ] {
            bad[i] = v;
            zeroed[i] = 0.0;
        }
        let (mut a, mut b) = (LoudnessMeter::new(fs, 2), LoudnessMeter::new(fs, 2));
        for (x, z) in bad.chunks(512).zip(zeroed.chunks(512)) {
            a.process(&[x, z]);
            b.process(&[z, z]);
        }
        for (got, want) in [
            (a.momentary(), b.momentary()),
            (a.short_term(), b.short_term()),
            (a.max_momentary(), b.max_momentary()),
            (a.integrated(), b.integrated()),
            (a.loudness_range(), b.loudness_range()),
        ] {
            assert!(got.is_finite(), "{got}");
            assert_eq!(got.to_bits(), want.to_bits(), "{got} vs {want}");
        }
    }

    #[test]
    fn channel_weights_scale_energy() {
        let fs = 48_000.0;
        let x = noise(4 * 48_000, 9);
        let z = vec![0.0f32; x.len()];
        let read = |weights: &[f64], chans: &[&[f32]]| {
            let mut m = LoudnessMeter::with_weights(fs, weights);
            m.process(chans);
            m.integrated()
        };
        let plain = read(&[1.0], &[&x]);
        // LFE (weight 0) is ignored however loud it is.
        let lfe = read(&SURROUND_5_1_WEIGHTS, &[&z, &z, &z, &x, &z, &z]);
        assert_eq!(lfe, f64::NEG_INFINITY);
        // A surround channel counts 1.41 times.
        let ls = read(&SURROUND_5_1_WEIGHTS, &[&z, &z, &z, &z, &x, &z]);
        assert!(
            (ls - plain - 10.0 * 1.41f64.log10()).abs() < 1e-9,
            "{ls} {plain}"
        );
        // Default weights are 1.
        assert_eq!(LoudnessMeter::new(fs, 3).weights(), &[1.0, 1.0, 1.0]);
    }

    #[test]
    fn histogram_bins() {
        assert_eq!(GateHistogram::locate(-70.0).0, 0);
        assert_eq!(GateHistogram::locate(-69.995).0, 0);
        assert_eq!(GateHistogram::locate(-69.95).0, 4);
        assert_eq!(GateHistogram::locate(-23.05).0, 4695);
        assert_eq!(GateHistogram::locate(100.0).0, HISTOGRAM_BINS - 1);
    }
}
