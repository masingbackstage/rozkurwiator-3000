//! `rk3k bands`: how a processor changed the level of each frequency band (#28).
//!
//! Works on any pair of files, so a render from another plugin can be compared with ours. The
//! output is lined up with the input first; levels come from averaged spectra, both channels
//! summed. The numbers are differences of long-term levels: they show whether a master got
//! brighter or duller, not how it sounds.

use rustfft::{FftPlanner, num_complex::Complex};

/// The measured bands, Hz.
pub const BANDS: [(f64, f64); 5] = [
    (200.0, 500.0),
    (500.0, 2_000.0),
    (2_000.0, 6_000.0),
    (6_000.0, 12_000.0),
    (12_000.0, 20_000.0),
];
/// Column titles of [`BANDS`].
pub const BAND_NAMES: [&str; 5] = ["0.2-0.5k", "0.5-2k", "2-6k", "6-12k", "12-20k"];
/// The band [`BandChange::re_mid`] refers to.
const MID: usize = 1;

/// Largest offset between the two files that [`compare`] finds, seconds.
pub const MAX_LAG_S: f64 = 1.0;
/// Audio used to find the offset (from the middle of the files), seconds.
const ALIGN_S: f64 = 20.0;
/// Correlation below which the offset cannot be trusted.
pub const WEAK_MATCH: f64 = 0.5;
/// No offset wins when it correlates this closely to the best one: loops repeat exactly.
const NO_LAG_MARGIN: f64 = 0.01;
/// Lowest usable sample rate, Hz.
const MIN_RATE: u32 = 4_000;
/// A band this far below the whole signal counts as empty, dB.
const EMPTY_DB: f64 = -100.0;

/// Level changes from input to output, dB.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BandChange {
    /// How many samples the output is late (negative: early). Compensated.
    pub lag: i64,
    /// How well the files correlate at that offset, 0..=1. Below [`WEAK_MATCH`] the offset is
    /// a guess.
    pub correlation: f64,
    /// Change of the whole signal's RMS level.
    pub total: f64,
    /// Change of each band's level, NaN where input or output has nothing in the band.
    pub bands: [f64; 5],
}

impl BandChange {
    /// Band changes with input and output at the same RMS level.
    pub fn re_rms(&self) -> [f64; 5] {
        self.bands.map(|b| b - self.total)
    }

    /// Band changes relative to the 0.5-2 kHz band.
    pub fn re_mid(&self) -> [f64; 5] {
        self.bands.map(|b| b - self.bands[MID])
    }
}

/// Compares `output` with `input` (both left, right), which share `sample_rate`.
pub fn compare(
    sample_rate: u32,
    input: [&[f32]; 2],
    output: [&[f32]; 2],
) -> Result<BandChange, String> {
    if sample_rate < MIN_RATE {
        return Err(format!("the sample rate ({sample_rate} Hz) is too low"));
    }
    for (name, x) in [("input", input), ("output", output)] {
        if x.iter().any(|c| c.iter().any(|v| !v.is_finite())) {
            return Err(format!("the {name} contains NaN or infinite samples"));
        }
    }
    let sr = f64::from(sample_rate);
    let (n_in, n_out) = (input[0].len(), output[0].len());
    let (lag, correlation) = find_lag(sr, input, output);
    let (a, b) = ((-lag).max(0) as usize, lag.max(0) as usize);
    let n = n_in.saturating_sub(a).min(n_out.saturating_sub(b));
    if n == 0 {
        return Err("the files do not overlap".to_owned());
    }
    let (total_in, bands_in) = band_powers(sr, input.map(|x| &x[a..a + n]));
    let (total_out, bands_out) = band_powers(sr, output.map(|x| &x[b..b + n]));
    for (name, total) in [("input", total_in), ("output", total_out)] {
        if total <= 0.0 {
            return Err(format!("the {name} is silent"));
        }
    }
    let db = |ratio: f64| 10.0 * ratio.log10();
    let mut bands = [f64::NAN; 5];
    for (d, (i, o)) in bands.iter_mut().zip(bands_in.into_iter().zip(bands_out)) {
        if db(i / total_in) > EMPTY_DB && db(o / total_out) > EMPTY_DB {
            *d = db(o / i);
        }
    }
    Ok(BandChange {
        lag,
        correlation,
        total: db(total_out / total_in),
        bands,
    })
}

/// The offset with the strongest correlation of either polarity, samples. The correlation is
/// normalized by the energy of the overlap, so repeating music does not favour short offsets.
/// Also returns that correlation.
fn find_lag(sr: f64, input: [&[f32]; 2], output: [&[f32]; 2]) -> (i64, f64) {
    let common = input[0].len().min(output[0].len());
    let n = common.min((ALIGN_S * sr) as usize);
    // The loudest stretch of the input: the middle may be a break.
    let energy = |from: usize| {
        let sum = |x: &[f32]| -> f64 {
            let x = &x[from..from + n];
            x.iter().map(|v| f64::from(*v).powi(2)).sum()
        };
        sum(input[0]) + sum(input[1])
    };
    let start = (0..=common - n)
        .step_by((n / 2).max(1))
        .chain([(common - n) / 2])
        .map(|from| (from, energy(from)))
        .fold((0, -1.0), |best, x| if x.1 > best.1 { x } else { best })
        .0;
    let max_lag = ((MAX_LAG_S * sr) as usize).min(n / 2);
    let size = (n + max_lag + 1).next_power_of_two();
    let mut planner = FftPlanner::new();
    let forward = planner.plan_fft_forward(size);
    let inverse = planner.plan_fft_inverse(size);
    // The slope instead of the signal, so bass does not blur the peak. Returns the spectrum
    // and adds to the running energy.
    let spectrum = |x: &[f32], energy: &mut [f64]| {
        let mut z = vec![Complex::new(0.0, 0.0); size];
        let mut sum = 0.0;
        for (i, w) in x[start..start + n].windows(2).enumerate() {
            let d = f64::from(w[1]) - f64::from(w[0]);
            z[i].re = d;
            sum += d * d;
            energy[i + 1] += sum;
        }
        forward.process(&mut z);
        z
    };
    let mut corr = vec![0.0; size];
    let (mut ex, mut ey) = (vec![0.0; n.max(1)], vec![0.0; n.max(1)]);
    for (x, y) in input.into_iter().zip(output) {
        let (x, y) = (spectrum(x, &mut ex), spectrum(y, &mut ey));
        let mut product: Vec<_> = x.iter().zip(&y).map(|(x, y)| y * x.conj()).collect();
        inverse.process(&mut product);
        // Per channel, so one with inverted polarity does not cancel the other.
        for (c, p) in corr.iter_mut().zip(product) {
            *c += p.re.abs() / size as f64;
        }
    }
    let score = |lag: i64| {
        let c = corr[lag.rem_euclid(size as i64) as usize];
        let (late, early) = (lag.max(0) as usize, (-lag).max(0) as usize);
        let last = ex.len() - 1;
        // Energy of the samples of each file that overlap at this offset.
        let e = (ex[last - late] - ex[early]) * (ey[last - early] - ey[late]);
        if e > 0.0 { c / e.sqrt() } else { 0.0 }
    };
    let max_lag = max_lag as i64;
    let none = (0, score(0));
    let best = (-max_lag..=max_lag)
        .map(|lag| (lag, score(lag)))
        .fold(none, |best, x| if x.1 > best.1 { x } else { best });
    if none.1 >= best.1 - NO_LAG_MARGIN {
        none
    } else {
        best
    }
}

/// Power of the whole signal and of each band: Hann-windowed spectra of about 0.17 s,
/// half overlapping, averaged. Only ratios of the result mean anything.
fn band_powers(sr: f64, x: [&[f32]; 2]) -> (f64, [f64; 5]) {
    let size = ((sr / 6.0) as usize).next_power_of_two();
    let fft = FftPlanner::<f64>::new().plan_fft_forward(size);
    let window: Vec<f64> = (0..size)
        .map(|i| 0.5 - 0.5 * (std::f64::consts::TAU * i as f64 / size as f64).cos())
        .collect();
    let mut buf = vec![Complex::new(0.0, 0.0); size];
    let (mut total, mut bands) = (0.0, [0.0; 5]);
    let mut start = 0;
    loop {
        // Left and right in one complex transform: |Z(f)|² + |Z(-f)|² = 2(|L|² + |R|²).
        for (i, (z, w)) in buf.iter_mut().zip(&window).enumerate() {
            let s = |ch: &[f32]| f64::from(ch.get(start + i).copied().unwrap_or(0.0));
            *z = Complex::new(s(x[0]) * w, s(x[1]) * w);
        }
        fft.process(&mut buf);
        for k in 1..size / 2 {
            let f = k as f64 * sr / size as f64;
            let p = buf[k].norm_sqr() + buf[size - k].norm_sqr();
            total += p;
            if let Some(b) = BANDS.iter().position(|&(lo, hi)| f >= lo && f < hi) {
                bands[b] += p;
            }
        }
        start += size / 2;
        // Whole windows only (a short file is padded): a cut end would smear over all bands.
        if start + size > x[0].len() {
            break;
        }
    }
    (total, bands)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    const SR: u32 = 48_000;
    /// One tone in each band.
    const TONES: [f64; 5] = [300.0, 1_000.0, 3_000.0, 8_000.0, 15_000.0];

    fn tones(gains_db: [f64; 5], delay: usize, seconds: f64) -> Vec<f32> {
        let n = (seconds * f64::from(SR)) as usize;
        (0..n)
            .map(|i| {
                let Some(i) = i.checked_sub(delay) else {
                    return 0.0;
                };
                // A slow, aperiodic swell makes the alignment unambiguous.
                let t = i as f64 / f64::from(SR);
                let swell = 1.0 + 0.5 * (TAU * (0.7 * t + 0.9 * t * t)).sin();
                let sum: f64 = TONES
                    .iter()
                    .zip(gains_db)
                    .map(|(f, g)| 0.05 * 10f64.powf(g / 20.0) * (TAU * f * t).sin())
                    .sum();
                (swell * sum) as f32
            })
            .collect()
    }

    /// Known gains per band, a known delay and an inverted polarity come back exactly.
    #[test]
    fn known_gains_and_delay() {
        let gains = [-1.0, 0.5, 2.0, -3.0, 0.1];
        let x = tones([0.0; 5], 0, 3.0);
        for (delay, sign) in [(0usize, 1.0f32), (577, 1.0), (577, -1.0), (40_000, 1.0)] {
            let y: Vec<f32> = tones(gains, delay, 3.0).iter().map(|v| v * sign).collect();
            let d = compare(SR, [&x, &x], [&y, &y]).unwrap();
            assert_eq!(d.lag, delay as i64);
            for (got, want) in d.bands.iter().zip(gains) {
                assert!((got - want).abs() < 0.05, "{delay}: {:?}", d.bands);
            }
            for (got, want) in d.re_mid().iter().zip(gains) {
                assert!((got - (want - 0.5)).abs() < 0.05, "{:?}", d.re_mid());
            }
            // Five equal tones: the RMS changes by the mean of the power gains.
            let mean = gains.iter().map(|g| 10f64.powf(g / 10.0)).sum::<f64>() / 5.0;
            assert!((d.total - 10.0 * mean.log10()).abs() < 0.05, "{}", d.total);
            assert!((d.re_rms()[2] - (2.0 - d.total)).abs() < 0.05);
            // And the other way round, the output is early.
            assert_eq!(compare(SR, [&y, &y], [&x, &x]).unwrap().lag, -d.lag);
        }
    }

    /// A gain alone changes no band relative to the others, also with different channels and
    /// files of different length.
    #[test]
    fn gain_is_flat() {
        let l = tones([0.0; 5], 0, 2.0);
        let r = tones([3.0, 0.0, -6.0, 0.0, 2.0], 100, 2.0);
        let up = |x: &[f32]| x[..80_000].iter().map(|v| v * 2.0).collect::<Vec<f32>>();
        let d = compare(SR, [&l, &r], [&up(&l), &up(&r)]).unwrap();
        assert_eq!(d.lag, 0);
        assert!((d.total - 6.0206).abs() < 1e-3, "{}", d.total);
        for v in d.re_rms().into_iter().chain(d.re_mid()) {
            assert!(v.abs() < 1e-3, "{d:?}");
        }
    }

    /// Loops, a break in the middle, one inverted channel; unrelated files are reported as such.
    #[test]
    fn alignment_of_awkward_files() {
        let beat = tones([0.0; 5], 0, 0.5);
        let mut played = beat.repeat(8);
        let plain = played.clone();
        // Processing differs a little at the start.
        played[..10_000].iter_mut().for_each(|v| *v *= 0.8);
        assert_eq!(
            compare(SR, [&plain, &plain], [&played, &played])
                .unwrap()
                .lag,
            0
        );

        let x = tones([0.0; 5], 0, 3.0);
        let inverted: Vec<f32> = x.iter().map(|v| -v).collect();
        let d = compare(SR, [&x, &x], [&x, &inverted]).unwrap();
        assert_eq!(d.lag, 0);
        assert!(d.correlation > 0.99);

        let with_break = |delay: usize| {
            let mut y = tones([0.0; 5], delay, 15.0);
            y.extend(vec![0.0; 22 * SR as usize]);
            y.extend(tones([0.0; 5], delay, 15.0));
            y
        };
        let (a, b) = (with_break(0), with_break(575));
        assert_eq!(compare(SR, [&a, &a], [&b, &b]).unwrap().lag, 575);

        let mut seed = 1u32;
        let noise: Vec<f32> = (0..x.len())
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                seed as f32 / u32::MAX as f32 - 0.5
            })
            .collect();
        let d = compare(SR, [&x, &x], [&noise, &noise]).unwrap();
        assert!(d.correlation < WEAK_MATCH, "{}", d.correlation);
    }

    /// Empty bands are not numbers, silence and files without overlap are errors.
    #[test]
    fn nothing_to_measure() {
        let tone: Vec<f32> = (0..48_000)
            .map(|i| (0.5 * (TAU * 1_000.0 * f64::from(i) / 48_000.0).sin()) as f32)
            .collect();
        let d = compare(SR, [&tone, &tone], [&tone, &tone]).unwrap();
        assert!(d.bands[1].abs() < 1e-9 && d.bands[4].is_nan(), "{d:?}");
        let zero = vec![0.0f32; 48_000];
        assert!(compare(SR, [&tone, &tone], [&zero, &zero]).is_err());
        assert!(compare(SR, [&tone, &tone], [&[], &[]]).is_err());
        assert!(compare(0, [&tone, &tone], [&tone, &tone]).is_err());
        let mut bad = tone.clone();
        bad[7] = f32::NAN;
        assert!(compare(SR, [&tone, &tone], [&bad, &bad]).is_err());
    }
}
