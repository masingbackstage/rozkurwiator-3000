//! Aliasing of the whole chain on a clipped bass tone (#20).
//!
//! A 94.2 Hz sine at 0 dBFS (509.55 samples per period, so peaks fall differently on the
//! sample grid every cycle) pushed into the chain with saturation off. Products that are not
//! harmonics of the tone came from base-rate stages whose control follows a peak reading that
//! beats against the sample grid: the clipper's trim and the limiter. #20 measured -77 dB at
//! every factor at Push +24 dB. The flat tops of #21, the trim's headroom (overshoot below
//! 0.1 dB goes to the limiter, #56) and the limiter's ripple dead band keep both still on this
//! tone. What is left rises 1 dB per dB of Push at every factor, as `f32` rounding of the
//! overdriven signal does.

use std::f64::consts::TAU;

use rozkurwiator_dsp::{DEFAULT_BALANCE, Engine, EngineParams, Oversampling};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const FS: f64 = 48_000.0;
const F0: f64 = 94.2;

fn bessel_i0(x: f64) -> f64 {
    let (mut sum, mut term) = (1.0, 1.0);
    for k in 1..200 {
        term *= (x / (2.0 * k as f64)).powi(2);
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum
}

/// Inharmonic power (20 Hz–20 kHz, outside ±8 bins of every harmonic of `F0`) relative to
/// the fundamental, dB, over 2 s (Kaiser β = 20).
fn inharmonic_db(y: &[f32]) -> f64 {
    let n = y.len();
    let beta = 20.0;
    let i0b = bessel_i0(beta);
    let mut buf: Vec<Complex<f64>> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let r = 2.0 * i as f64 / (n - 1) as f64 - 1.0;
            let w = bessel_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
            Complex::new(f64::from(v) * w, 0.0)
        })
        .collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let bin_hz = FS / n as f64;
    let (mut fund, mut other) = (0.0, 0.0);
    for (bin, c) in buf.iter().enumerate().take(n / 2) {
        let f = bin as f64 * bin_hz;
        if !(20.0..=20_000.0).contains(&f) {
            continue;
        }
        let k = (f / F0).round().max(1.0);
        let near = ((f - k * F0) / bin_hz).abs() <= 8.0;
        if near && k == 1.0 {
            fund += c.norm_sqr();
        } else if !near {
            other += c.norm_sqr();
        }
    }
    10.0 * (other.max(1e-300) / fund).log10()
}

/// Renders the tone through a fresh engine and returns the inharmonic level, dB.
fn chain(p: EngineParams, trim: bool) -> f64 {
    let mut e = Engine::new();
    e.prepare(FS as f32, 512, p.offline16);
    e.set_clipper_trim_enabled(trim);
    let len = 3 * FS as usize;
    let x: Vec<f32> = (0..len)
        .map(|i| (TAU * F0 * i as f64 / FS).sin() as f32)
        .collect();
    let mut l = x.clone();
    let mut r = x;
    for (lc, rc) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
        e.process(lc, rc, &p);
    }
    inharmonic_db(&l[FS as usize..])
}

fn tone_params(push_db: f32, os: Oversampling, offline16: bool) -> EngineParams {
    EngineParams {
        push_db,
        sat_amount: 0.0,
        oversampling: os,
        offline16,
        ..EngineParams::default()
    }
}

/// 8x, default SHAPE, saturation off: below -130 dB at Push +12 dB and below -118 dB at +24 dB,
/// at the default BALANCE and at 100%, with TRUE PEAK off and on (measured -133 and -121 dB;
/// -124.2 and -95.0 dB before #20).
#[test]
fn clipped_bass_aliasing() {
    for (push, limit) in [(12.0, -130.0), (24.0, -118.0)] {
        for balance in [DEFAULT_BALANCE, 100.0] {
            for true_peak in [false, true] {
                let p = EngineParams {
                    balance,
                    true_peak,
                    ..tone_params(push, Oversampling::X8, false)
                };
                let a = chain(p, true);
                println!("+{push} dB, BALANCE {balance}, TP {true_peak}: inharmonic {a:.1} dB");
                assert!(a < limit, "+{push} dB, {balance}, {true_peak}: {a:.1} dB");
            }
        }
    }
}

/// Inharmonic level per oversampling factor, Push +12/+18/+24 dB, BALANCE 100% and default,
/// with the trim (as the chain runs) and without it.
#[test]
#[ignore = "report: run in release with --ignored --nocapture"]
fn chain_aliasing_report() {
    for balance in [100.0, DEFAULT_BALANCE] {
        for push in [12.0, 18.0, 24.0] {
            for (os, off, name) in [
                (Oversampling::X1, false, "1x"),
                (Oversampling::X2, false, "2x"),
                (Oversampling::X4, false, "4x"),
                (Oversampling::X8, false, "8x"),
                (Oversampling::X8, true, "16x"),
            ] {
                let p = EngineParams {
                    balance,
                    ..tone_params(push, os, off)
                };
                println!(
                    "BALANCE {balance:>3}% Push +{push} dB {name:>3}: trim {:.1} dB, no trim {:.1} dB",
                    chain(p, true),
                    chain(p, false)
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// SHAPE 100% and Push with oversampling (#56)

/// Highest line that is not a harmonic of `f0` (outside ±4 Hz of every multiple) in 20–95,
/// 105–500 and 500–1500 Hz, dB re the fundamental (Blackman-Harris window).
fn band_lines_db(y: &[f32], f0: f64) -> [f64; 3] {
    let n = y.len();
    let a = [0.35875, 0.48829, 0.14128, 0.01168];
    let mut buf: Vec<Complex<f64>> = y
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let k = TAU * i as f64 / (n - 1) as f64;
            let w = a[0] - a[1] * k.cos() + a[2] * (2.0 * k).cos() - a[3] * (3.0 * k).cos();
            Complex::new(f64::from(v) * w, 0.0)
        })
        .collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let bin_hz = FS / n as f64;
    let mag = |bin: usize| buf[bin].norm();
    let fund = (0..n / 2)
        .filter(|&b| (b as f64 * bin_hz - f0).abs() < 3.0)
        .map(mag)
        .fold(0.0, f64::max);
    let mut out = [f64::NEG_INFINITY; 3];
    for (i, (lo, hi)) in [(20.0, 95.0), (105.0, 500.0), (500.0, 1500.0)]
        .into_iter()
        .enumerate()
    {
        for bin in 0..n / 2 {
            let f = bin as f64 * bin_hz;
            if f < lo || f > hi || (f - (f / f0).round() * f0).abs() < 4.0 {
                continue;
            }
            out[i] = out[i].max(20.0 * (mag(bin) / fund).log10());
        }
    }
    out
}

/// A 99.6 Hz sine at 0 dBFS through a fresh engine (real time, so 8x stays 8x). Returns the
/// band lines of 2 s after 1.5 s of settling.
fn tone_lines(p: &EngineParams) -> [f64; 3] {
    const F: f64 = 99.6;
    let mut e = Engine::new();
    e.prepare(FS as f32, 512, false);
    let len = (3.5 * FS) as usize;
    let x: Vec<f32> = (0..len)
        .map(|i| (TAU * F * i as f64 / FS).sin() as f32)
        .collect();
    let mut l = x.clone();
    let mut r = x;
    for (lc, rc) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
        e.process(lc, rc, p);
    }
    band_lines_db(&l[(1.5 * FS) as usize..], F)
}

/// The #56 setting: Push +12 dB, ceiling 0 dBFS, DETAIL 0%, limiter off (the TP safety still
/// runs), saturation off and on. SHAPE 100% (a hard clip) is as clean as SHAPE 97% at every
/// factor, up to Push +24 dB. The hard clip's corners ring through the decimation filter a
/// little differently every cycle; while the trim corrected that overshoot, it turned the
/// jitter into lines up to -79 dB at 8x (SHAPE 97%: -100, -104, -118 dB). Without the limiter
/// the trim leaves 0.2 dB alone (#61): with 0.1 dB, the overshoot at Push +24 (0.107 dB at 8x)
/// made lines at -82 dB, and with HARD LIMIT riding it at the ceiling, -78 dB.
///
/// At 2x and above. At 1x the clip is memoryless (#57): a hard clip's harmonics above Nyquist
/// fold back unfiltered, and some land between the tone's harmonics, while SHAPE 97% has far
/// weaker high harmonics. That is aliasing, not the trim's jitter this test is about, so 1x
/// only has to stay below -80 dB (measured SHAPE 100% -96.2 / -96.2 / -95.1 dB at Push +12,
/// -84.4 / -83.2 / -83.2 at +24, -86.7 / -85.3 / -85.2 at +24 with saturation; SHAPE 97%
/// -97 to -117 dB). With the averaged ADAA1 of alpha.4, 1x read like 2x.
#[test]
fn shape_100_is_as_clean_as_shape_97() {
    for (push_db, sat_on) in [(12.0, false), (24.0, false), (24.0, true)] {
        for os in [
            Oversampling::X1,
            Oversampling::X2,
            Oversampling::X4,
            Oversampling::X8,
        ] {
            let p = |clip_shape| EngineParams {
                push_db,
                ceiling_db: 0.0,
                clip_shape,
                clip_detail: 0.0,
                sat_on,
                lim_on: false,
                oversampling: os,
                ..EngineParams::default()
            };
            let soft = tone_lines(&p(97.0));
            let hard = tone_lines(&p(100.0));
            println!(
                "Push +{push_db} SAT {sat_on} {os:?}: SHAPE 97% {soft:.1?} dB, SHAPE 100% {hard:.1?} dB"
            );
            for band in 0..3 {
                if os == Oversampling::X1 {
                    assert!(
                        hard[band] < -80.0,
                        "Push +{push_db} SAT {sat_on} 1x band {band}: SHAPE 100% {:.1} dB",
                        hard[band]
                    );
                    continue;
                }
                assert!(
                    hard[band] <= soft[band] + 3.0 && hard[band] < -95.0,
                    "Push +{push_db} SAT {sat_on} {os:?} band {band}: SHAPE 100% {:.1} dB vs 97% {:.1} dB",
                    hard[band],
                    soft[band]
                );
            }
        }
    }
}

/// The default chain (saturation, clipper, limiter, TP safety at 8x) on the #56 tone, pushed
/// hard: every band below -95 dB re the fundamental at Push +18, +20 and +24 dB, SHAPE 97% and
/// 100%. Before the trim left overshoot below 0.1 dB to the limiter and the limiter got its
/// 0.1 dB dead band, SHAPE 100% read -69 dB at +18, -76 dB at +20 and SHAPE 97% -70 dB at +24.
#[test]
fn pushed_tone_stays_clean() {
    for push_db in [18.0, 20.0, 24.0] {
        for clip_shape in [97.0, 100.0] {
            let lines = tone_lines(&EngineParams {
                push_db,
                clip_shape,
                ..EngineParams::default()
            });
            println!("Push +{push_db} dB SHAPE {clip_shape}%: {lines:.1?} dB");
            for (band, &db) in lines.iter().enumerate() {
                assert!(
                    db < -95.0,
                    "Push +{push_db} dB SHAPE {clip_shape}% band {band}: {db:.1} dB"
                );
            }
        }
    }
}
