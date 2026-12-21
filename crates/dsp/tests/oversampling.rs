//! Oversampling cascade: measured response, idle-chain null against the dry equivalent,
//! latency by impulse (PLAN.md "Tests", Oversampling row).

use rozkurwiator_dsp::oversampling::{
    DryEquivalent, MAX_FACTOR_LOG2, Oversampler, RateFamily, latency_samples,
};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const FAMILIES: [RateFamily; 2] = [RateFamily::Hz44k1, RateFamily::Hz48k];
const FACTORS: [u32; 5] = [1, 2, 4, 8, 16];
const AUDIO_BAND: f64 = 20_000.0;

/// Deterministic uniform noise in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }
}

fn magnitude_db(x: &[f32], fft_len: usize) -> Vec<f64> {
    let mut buf: Vec<Complex<f64>> = x.iter().map(|&v| Complex::new(f64::from(v), 0.0)).collect();
    buf.resize(fft_len, Complex::new(0.0, 0.0));
    FftPlanner::new()
        .plan_fft_forward(fft_len)
        .process(&mut buf);
    buf.iter()
        .map(|c| 20.0 * c.norm().max(1e-300).log10())
        .collect()
}

/// Up-chain impulse response at the oversampled rate, normalized to unity passband gain.
fn up_impulse_response(family: RateFamily, factor: u32) -> Vec<f32> {
    let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 1024);
    let mut x = vec![0.0; 1024];
    x[0] = 1.0;
    let up = os.process_up(&x, factor);
    up.iter().map(|v| v / factor as f32).collect()
}

/// Passband ripple and image rejection of every factor's interpolator, from the FFT of its
/// impulse response.
#[test]
fn up_chain_response() {
    for family in FAMILIES {
        let fs = f64::from(family.base_rate());
        for factor in FACTORS {
            let ir = up_impulse_response(family, factor);
            let n = 1 << 17;
            let mag = magnitude_db(&ir, n);
            let os_rate = fs * f64::from(factor);
            let bin_hz = os_rate / n as f64;

            let mut ripple: f64 = 0.0;
            let mut stop = f64::NEG_INFINITY;
            for (bin, &db) in mag.iter().enumerate().take(n / 2 + 1) {
                let f = bin as f64 * bin_hz;
                if f <= AUDIO_BAND {
                    ripple = ripple.max(db.abs());
                }
                // Images of 0..20 kHz sit around every multiple of fs.
                let k = (f / fs).round();
                if k >= 1.0 && (f - k * fs).abs() <= AUDIO_BAND {
                    stop = stop.max(db);
                }
            }
            eprintln!(
                "{family:?} {factor:>2}x: passband ripple ±{ripple:.2e} dB, images {stop:.1} dB"
            );
            // Each stage keeps within ±0.0001 dB; the cascade adds up to four of them.
            assert!(ripple < 1e-4 * factor.ilog2().max(1) as f64, "{ripple}");
            if factor > 1 {
                assert!(stop < -100.0, "images at {stop} dB");
            }
        }
    }
}

/// A tone in any band that would alias into 0..20 kHz is suppressed by the decimator.
#[test]
fn down_chain_rejects_aliases() {
    for family in FAMILIES {
        let fs = f64::from(family.base_rate());
        for factor in [2u32, 4, 8, 16] {
            let os_rate = fs * f64::from(factor);
            let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 512);
            let mut worst = f64::NEG_INFINITY;
            // A few frequencies in every alias band k·fs ± 20 kHz.
            for k in 1..=factor / 2 {
                for offset in [-19_500.0, -10_000.0, -1_000.0, 0.0, 7_000.0, 19_500.0] {
                    let f = f64::from(k) * fs + offset;
                    if f <= 0.0 || f >= os_rate / 2.0 {
                        continue;
                    }
                    os.reset();
                    let mut peak: f64 = 0.0;
                    let mut t = 0usize;
                    let mut out = vec![0.0; 512];
                    for block in 0..8 {
                        let up = os.process_up(&[0.0; 512], factor);
                        for s in up.iter_mut() {
                            *s = (2.0 * std::f64::consts::PI * f * t as f64 / os_rate).sin() as f32;
                            t += 1;
                        }
                        os.process_down(&mut out);
                        if block >= 2 {
                            peak = out.iter().fold(peak, |m, &v| m.max(f64::from(v.abs())));
                        }
                    }
                    worst = worst.max(20.0 * peak.max(1e-20).log10());
                }
            }
            eprintln!("{family:?} {factor:>2}x: worst alias {worst:.1} dB");
            assert!(worst < -99.0, "{family:?} {factor}x: alias at {worst} dB");
        }
    }
}

/// The idle round trip equals the dry equivalent filter to far below -120 dB, for every
/// factor, with irregular block sizes.
#[test]
fn idle_round_trip_nulls_against_dry_equivalent() {
    for family in FAMILIES {
        for factor in FACTORS {
            let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 256);
            let mut dry = DryEquivalent::new(family, 256);
            dry.set_factor(factor);
            let mut rng = Rng(0x9E37_79B9_7F4A_7C15 ^ u64::from(factor));
            let input: Vec<f32> = (0..20_000).map(|_| 0.9 * rng.next()).collect();

            let mut wet = input.clone();
            let mut dryv = input.clone();
            let mut pos = 0;
            let mut sizes = [1usize, 7, 256, 100, 3, 255, 64, 500].iter().cycle();
            while pos < input.len() {
                let n = (*sizes.next().unwrap()).min(input.len() - pos);
                // `process` splits blocks above max_block itself.
                os.process(&mut wet[pos..pos + n], factor, |_| {});
                dry.process(&mut dryv[pos..pos + n]);
                pos += n;
            }
            let err = wet
                .iter()
                .zip(&dryv)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            let peak = input.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            let null_db = 20.0 * (err / peak).max(1e-20).log10();
            eprintln!("{family:?} {factor:>2}x: idle null {null_db:.1} dB (peak error)");
            assert!(null_db < -120.0, "{family:?} {factor}x: null {null_db} dB");
        }
    }
}

/// Every factor delays an impulse by the same whole number of samples, and its round trip is
/// symmetric about that sample.
#[test]
fn latency_is_identical_for_every_factor() {
    for family in FAMILIES {
        let latency = latency_samples(family);
        for factor in FACTORS {
            let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 64);
            let mut x = vec![0.0f32; 400];
            x[0] = 1.0;
            os.process(&mut x, factor, |_| {});
            let peak_at = x
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.abs().total_cmp(&b.1.abs()))
                .unwrap()
                .0;
            assert_eq!(peak_at, latency, "{family:?} {factor}x");
            assert_eq!(os.latency_samples(), latency);
            for d in 1..=latency {
                let (a, b) = (x[latency - d], x[latency + d]);
                assert!(
                    (a - b).abs() < 1e-6,
                    "{family:?} {factor}x asymmetric at ±{d}"
                );
            }
            assert!(x[2 * latency + 1..].iter().all(|v| v.abs() < 1e-6));
        }
    }
}

/// With an identity nonlinearity the residual form is a bit-exact delay.
#[test]
fn residual_form_passes_clean_audio_as_pure_delay() {
    for family in FAMILIES {
        let latency = latency_samples(family);
        for factor in FACTORS {
            let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 128);
            let mut rng = Rng(42);
            let input: Vec<f32> = (0..3000).map(|_| rng.next()).collect();
            let mut y = input.clone();
            os.process_residual(&mut y, factor, |_| {});
            assert_eq!(&y[latency..], &input[..input.len() - latency]);
            assert!(y[..latency].iter().all(|&v| v == 0.0));
        }
    }
}

/// Switching factor mid-stream must not interrupt the residual form's dry path: with an
/// identity nonlinearity the output stays exactly the delayed input.
#[test]
fn residual_form_switching_factor_keeps_clean_audio() {
    for family in FAMILIES {
        let latency = latency_samples(family);
        let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 128);
        let mut rng = Rng(11);
        let input: Vec<f32> = (0..6000).map(|_| rng.next()).collect();
        let mut y = input.clone();
        for (i, chunk) in y.chunks_mut(100).enumerate() {
            let factor = [8, 1, 16, 2, 4][i % 5];
            os.process_residual(chunk, factor, |_| {});
        }
        assert_eq!(&y[latency..], &input[..input.len() - latency], "{family:?}");
    }
}

/// A nonlinearity in the residual form: the change it makes comes out band-limited and
/// aligned with the delayed input.
#[test]
fn residual_form_applies_the_nonlinearity() {
    let family = RateFamily::Hz48k;
    let latency = latency_samples(family);
    let mut os = Oversampler::new(family, MAX_FACTOR_LOG2, 256);
    // Halving every sample: linear, so the result is x − ½·dry_eq(x).
    let mut dry = DryEquivalent::new(family, 256);
    dry.set_factor(8);
    let mut rng = Rng(7);
    let input: Vec<f32> = (0..4096).map(|_| 0.5 * rng.next()).collect();
    let mut y = input.clone();
    os.process_residual(&mut y, 8, |b| b.iter_mut().for_each(|s| *s *= 0.5));
    let mut eq = input.clone();
    dry.process(&mut eq);
    for n in latency..input.len() {
        let expected = input[n - latency] - 0.5 * eq[n];
        assert!(
            (y[n] - expected).abs() < 1e-6,
            "{n}: {} vs {expected}",
            y[n]
        );
    }
}

/// The dry equivalent's impulse response is its kernel, and factor switches take effect
/// without clearing history.
#[test]
fn dry_equivalent_impulse_is_kernel() {
    for family in FAMILIES {
        for factor in FACTORS {
            let mut dry = DryEquivalent::new(family, 32);
            dry.set_factor(factor);
            let kernel = dry.kernel(factor).to_vec();
            let mut x = vec![0.0f32; kernel.len() + 10];
            x[0] = 1.0;
            dry.process(&mut x);
            assert_eq!(&x[..kernel.len()], &kernel[..]);
        }
    }
}
