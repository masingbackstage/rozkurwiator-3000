//! Dither (PLAN.md §5, "Tests": Dither): noise spectra against theory, a −100 dBFS tone,
//! error bounds, the high-rate fallback and pass-through.
//!
//! Spectra are Welch estimates (4096-point Blackman-Harris segments, 50% overlap) normalised
//! so that white noise of variance σ² reads σ² in every bin. Theory: the total quantisation
//! error (TPDF dither plus rounding) is white with variance LSB²/4; noise shaping colours it
//! by `|H(e^jω)|²` with `H(z) = 1 − Σ_k F_WEIGHTED[k]·z^−(k+1)`.

use std::f64::consts::PI;

use rozkurwiator_dsp::DitherMode;
use rozkurwiator_dsp::dither::{Dither, F_WEIGHTED, shaping_available};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const SEG: usize = 4096;

fn lsb(mode: DitherMode) -> f64 {
    match mode {
        DitherMode::Tpdf24 => 1.0 / 8_388_608.0,
        _ => 1.0 / 32_768.0,
    }
}

fn db(x: f64) -> f64 {
    10.0 * x.log10()
}

/// Runs `x` (both channels) through dither and returns the left and right outputs.
fn dither(mode: DitherMode, sr: f32, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut d = Dither::new(sr);
    d.set_mode(mode);
    let mut l = x.to_vec();
    let mut r = x.to_vec();
    for (a, b) in l.chunks_mut(1000).zip(r.chunks_mut(1000)) {
        d.process(a, b);
    }
    (l, r)
}

/// Welch PSD (bins `0..=SEG/2`), normalised so white noise of variance σ² reads σ².
fn welch(x: &[f64]) -> Vec<f64> {
    let w: Vec<f64> = (0..SEG)
        .map(|n| {
            let t = 2.0 * PI * n as f64 / SEG as f64;
            0.35875 - 0.48829 * t.cos() + 0.14128 * (2.0 * t).cos() - 0.01168 * (3.0 * t).cos()
        })
        .collect();
    let w2: f64 = w.iter().map(|v| v * v).sum();
    let fft = FftPlanner::new().plan_fft_forward(SEG);
    let mut acc = vec![0.0; SEG / 2 + 1];
    let mut count = 0;
    let mut buf = vec![Complex::new(0.0, 0.0); SEG];
    for start in (0..=x.len() - SEG).step_by(SEG / 2) {
        for (b, (&v, &wv)) in buf.iter_mut().zip(x[start..].iter().zip(&w)) {
            *b = Complex::new(v * wv, 0.0);
        }
        fft.process(&mut buf);
        for (a, b) in acc.iter_mut().zip(&buf) {
            *a += b.norm_sqr() / w2;
        }
        count += 1;
    }
    acc.iter_mut().for_each(|a| *a /= f64::from(count));
    acc
}

/// `|H(e^jω)|²` of the shaping filter at `f` (Hz).
fn shaping_gain(f: f64, sr: f64) -> f64 {
    let w = 2.0 * PI * f / sr;
    let mut h = Complex::new(1.0, 0.0);
    for (k, &c) in F_WEIGHTED.iter().enumerate() {
        h -= Complex::from_polar(c, -w * (k + 1) as f64);
    }
    h.norm_sqr()
}

/// Theoretical noise PSD of `mode` at bin `k` (same normalisation as [`welch`]).
fn theory(mode: DitherMode, sr: f32, k: usize) -> f64 {
    let var = lsb(mode).powi(2) / 4.0;
    let f = k as f64 * f64::from(sr) / SEG as f64;
    if mode == DitherMode::Shaped16 && shaping_available(sr) {
        var * shaping_gain(f, f64::from(sr))
    } else {
        var
    }
}

/// Third-octave bands from 250 Hz to 0.95·Nyquist as bin ranges.
fn bands(sr: f32) -> Vec<(f64, std::ops::Range<usize>)> {
    let bin = f64::from(sr) / SEG as f64;
    let top = 0.95 * f64::from(sr) / 2.0;
    let mut out = Vec::new();
    let mut f = 250.0f64;
    while f * 2f64.powf(1.0 / 6.0) < top {
        let (lo, hi) = (f * 2f64.powf(-1.0 / 6.0), f * 2f64.powf(1.0 / 6.0));
        out.push((
            f,
            (lo / bin).ceil() as usize..(hi / bin).floor() as usize + 1,
        ));
        f *= 2f64.powf(1.0 / 3.0);
    }
    out
}

#[test]
fn noise_spectra_match_theory() {
    let n = 1 << 20;
    let silence = vec![0.0f32; n];
    let mut report = String::new();
    for sr in [44_100.0f32, 48_000.0] {
        for mode in [DitherMode::Tpdf24, DitherMode::Tpdf16, DitherMode::Shaped16] {
            let (l, r) = dither(mode, sr, &silence);
            let mut worst = 0.0f64;
            for ch in [&l, &r] {
                let x: Vec<f64> = ch.iter().map(|&v| f64::from(v)).collect();
                let psd = welch(&x);
                for (_, range) in bands(sr) {
                    let got: f64 = psd[range.clone()].iter().sum();
                    let want: f64 = range.clone().map(|k| theory(mode, sr, k)).sum();
                    let dev = db(got / want);
                    if dev.abs() > worst.abs() {
                        worst = dev;
                    }
                }
            }
            report += &format!("  {sr} Hz {mode:?}: worst third-octave deviation {worst:+.3} dB\n");
            assert!(worst.abs() < 0.5, "{sr} {mode:?}: {worst} dB");
        }
    }
    eprintln!("dither noise vs theory (250 Hz – 0.95·Nyquist):\n{report}");
}

#[test]
fn shaped_noise_follows_the_filter() {
    // The shaping is visible: about 20 dB less noise than flat TPDF around 3–4 kHz, and much
    // more near Nyquist, as |H|² predicts.
    let sr = 44_100.0f32;
    let n = 1 << 20;
    let (l, _) = dither(DitherMode::Shaped16, sr, &vec![0.0; n]);
    let psd = welch(&l.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
    let flat = lsb(DitherMode::Shaped16).powi(2) / 4.0;
    let band = |f0: f64, f1: f64| {
        let bin = f64::from(sr) / SEG as f64;
        let r = (f0 / bin) as usize..(f1 / bin) as usize;
        db(psd[r.clone()].iter().sum::<f64>() / (r.len() as f64 * flat))
    };
    let (mid, top) = (band(3_000.0, 4_500.0), band(18_000.0, 20_000.0));
    let (mid_t, top_t) = (
        db((3_000..4_500)
            .step_by(10)
            .map(|f| shaping_gain(f64::from(f), f64::from(sr)))
            .sum::<f64>()
            / 150.0),
        db((18_000..20_000)
            .step_by(10)
            .map(|f| shaping_gain(f64::from(f), f64::from(sr)))
            .sum::<f64>()
            / 200.0),
    );
    eprintln!(
        "shaped vs flat TPDF: 3–4.5 kHz {mid:.1} dB (|H|² {mid_t:.1}), 18–20 kHz {top:.1} dB (|H|² {top_t:.1})"
    );
    assert!(mid < -10.0 && top > 10.0);
    assert!((mid - mid_t).abs() < 0.5 && (top - top_t).abs() < 0.5);
}

#[test]
fn quiet_tone_survives_without_harmonics() {
    // A −100 dBFS tone is a third of a 16-bit LSB: plain rounding would erase it. With
    // dither it comes through at its level and the error stays noise (no harmonics).
    let amp = 10f64.powf(-100.0 / 20.0);
    let mut report = String::new();
    for (sr, mode) in [
        (48_000.0f32, DitherMode::Tpdf16),
        (44_100.0, DitherMode::Shaped16),
        (48_000.0, DitherMode::Shaped16),
    ] {
        let k0 = 85; // bin-centred tone near 1 kHz
        let f = k0 as f64 * f64::from(sr) / SEG as f64;
        let n = 1 << 21;
        let x: Vec<f32> = (0..n)
            .map(|i| (amp * (2.0 * PI * f * i as f64 / f64::from(sr)).sin()) as f32)
            .collect();
        let (l, _) = dither(mode, sr, &x);
        let psd = welch(&l.iter().map(|&v| f64::from(v)).collect::<Vec<_>>());
        // Excess over the theoretical noise in a ±4-bin lobe (Blackman-Harris main lobe).
        let lobe = |k: usize| -> (f64, f64) {
            let r = k - 4..k + 5;
            let got: f64 = psd[r.clone()].iter().sum();
            let noise: f64 = r.map(|j| theory(mode, sr, j)).sum();
            (got, noise)
        };
        let (got, noise) = lobe(k0);
        // A sine of power A²/2 puts A²/4 in each of the two lobes, times SEG with this scaling.
        let level = db((got - noise) / (SEG as f64 * amp * amp / 4.0));
        let mut worst_h = f64::NEG_INFINITY;
        for h in 2..=5 {
            let (g, nz) = lobe(h * k0);
            worst_h = worst_h.max(db(g / nz));
        }
        report += &format!(
            "  {sr} Hz {mode:?}: fundamental {level:+.3} dB re −100 dBFS, harmonics 2–5 at most {worst_h:+.3} dB re noise\n"
        );
        assert!(level.abs() < 0.5, "{mode:?} fundamental {level} dB");
        assert!(
            worst_h < 0.5,
            "{mode:?} harmonic {worst_h} dB over the noise"
        );
    }
    // Control: without dither the tone is rounded away entirely at 16 bit.
    let rounded = x_round_16(amp);
    assert!(rounded.iter().all(|&v| v == 0.0));
    eprintln!("−100 dBFS tone through dither:\n{report}");
}

fn x_round_16(amp: f64) -> Vec<f64> {
    (0..4096)
        .map(|i| (amp * (2.0 * PI * 1000.0 * f64::from(i) / 48_000.0).sin() * 32_768.0).round())
        .collect()
}

#[test]
fn error_is_bounded_and_output_on_grid() {
    let mut state = 0x1234_5678_9abc_def0u64;
    let mut rand = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0
    };
    // Full-scale noise, quiet noise and a near-ceiling square.
    let n = 200_000;
    let x: Vec<f32> = (0..n)
        .map(|i| match i / 50_000 {
            0 => rand() as f32,
            1 => (rand() * 1e-4) as f32,
            2 => {
                if (i / 37) % 2 == 0 {
                    0.999
                } else {
                    -0.999
                }
            }
            _ => (0.9 * (i as f64 * 0.21).sin()) as f32,
        })
        .collect();
    let mut report = String::new();
    for sr in [44_100.0f32, 48_000.0, 96_000.0] {
        for mode in [DitherMode::Tpdf24, DitherMode::Tpdf16, DitherMode::Shaped16] {
            let bound = Dither::peak_error(mode, sr);
            let scale = 1.0 / lsb(mode);
            let (l, r) = dither(mode, sr, &x);
            let mut worst = 0.0f32;
            for y in [&l, &r] {
                for (&a, &b) in x.iter().zip(y.iter()) {
                    worst = worst.max((b - a).abs());
                    let q = f64::from(b) * scale;
                    assert_eq!(q, q.round(), "{mode:?} output off the grid");
                }
            }
            report += &format!(
                "  {sr} Hz {mode:?}: max |y − x| {:.3} LSB, bound {:.3} LSB\n",
                f64::from(worst) * scale,
                f64::from(bound) * scale
            );
            assert!(worst <= bound, "{sr} {mode:?}: {worst} > {bound}");
        }
    }
    eprintln!("dither error bounds:\n{report}");
}

#[test]
fn shaping_falls_back_to_tpdf_at_high_rates() {
    assert!(shaping_available(44_100.0) && shaping_available(48_000.0));
    assert!(!shaping_available(88_200.0) && !shaping_available(96_000.0));
    assert!(!shaping_available(32_000.0) && !shaping_available(192_000.0));
    let x: Vec<f32> = (0..20_000)
        .map(|i| (i as f32 * 0.013).sin() * 0.3)
        .collect();
    for sr in [88_200.0f32, 96_000.0, 192_000.0] {
        let shaped = dither(DitherMode::Shaped16, sr, &x);
        let tpdf = dither(DitherMode::Tpdf16, sr, &x);
        assert_eq!(shaped, tpdf, "{sr}");
        assert_eq!(
            Dither::peak_error(DitherMode::Shaped16, sr),
            Dither::peak_error(DitherMode::Tpdf16, sr)
        );
    }
    // And it does shape at 48 kHz.
    assert_ne!(
        dither(DitherMode::Shaped16, 48_000.0, &x),
        dither(DitherMode::Tpdf16, 48_000.0, &x)
    );
}

#[test]
fn off_passes_through_and_channels_are_independent() {
    let x: Vec<f32> = (0..50_000).map(|i| (i as f32 * 0.07).sin() * 0.7).collect();
    let (l, r) = dither(DitherMode::Off, 48_000.0, &x);
    assert_eq!(l, x);
    assert_eq!(r, x);
    assert_eq!(Dither::peak_error(DitherMode::Off, 48_000.0), 0.0);

    // Same input on both channels: the noise is uncorrelated between them.
    let (l, r) = dither(DitherMode::Tpdf16, 48_000.0, &vec![0.0; 1 << 18]);
    let (mut lr, mut ll, mut rr) = (0.0f64, 0.0f64, 0.0f64);
    for (&a, &b) in l.iter().zip(&r) {
        let (a, b) = (f64::from(a), f64::from(b));
        lr += a * b;
        ll += a * a;
        rr += b * b;
    }
    let rho = lr / (ll * rr).sqrt();
    assert!(rho.abs() < 0.01, "L/R correlation {rho}");

    // Fixed seeds: a reset reproduces the render.
    let mut d = Dither::new(48_000.0);
    d.set_mode(DitherMode::Shaped16);
    let (mut a, mut b) = (x.clone(), x.clone());
    d.process(&mut a, &mut b);
    d.reset();
    let (mut c, mut e) = (x.clone(), x.clone());
    d.process(&mut c, &mut e);
    assert_eq!((a, b), (c, e));
}
