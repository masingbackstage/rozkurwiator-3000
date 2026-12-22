//! Aliasing of the whole chain on a clipped bass tone (#20).
//!
//! A 94.2 Hz sine at 0 dBFS (509.55 samples per period, so peaks fall differently on the
//! sample grid every cycle) pushed into the chain with saturation off. Products that are not
//! harmonics of the tone came from base-rate stages whose control follows a peak reading that
//! beats against the sample grid: the clipper's trim and the limiter. #20 measured -77 dB at
//! every factor at Push +24 dB. The flat tops of #21, the trim's interpolation tolerance and
//! the limiter's ripple hold keep both still on this tone. What is left rises 1 dB per dB of
//! Push at every factor, as `f32` rounding of the overdriven signal does.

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
/// -124.2 and -95.0 dB before the trim tolerance and the ripple hold).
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
