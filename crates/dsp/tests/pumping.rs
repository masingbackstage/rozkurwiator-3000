//! Pumping of TRANSPARENT CLIP (#58): how much a quiet sustained pad moves in level while
//! kicks and a bass drive the clipper.
//!
//! The mix: a kick every 0.5 s (150 → 50 Hz pitch drop, 120 ms decay) and a 55 Hz bass, then a
//! 1 kHz pad 30 dB under the kick. The chain runs once with the pad and once without; the
//! difference is what became of the pad, gain riding and intermodulation with the kick and bass
//! included. Its envelope (the band 500–1500 Hz, analytic) is the level the ear follows, and its
//! modulation, RMS of `env / mean − 1` from 2 to 30 Hz, is the pumping a listener hears as level
//! jumping between hits.
//!
//! Measured at Push +6 / +9 dB with the gain recovering within its window: SPEED 0% (4.5 ms)
//! 13.2% / 21.3%, 50% 10.7% / 17.7%, 100% (0.65 ms) 6.8% / 11.5%. With the old one-pole
//! release: SPEED 0% 19.6% / 27.9%, 50% (5.5 ms) 13.2% / 20.8%, 100% 12.6% / 20.1%. CLIP mode
//! at +6 dB: 16.2%, most of it intermodulation, not gain movement.

use std::f64::consts::TAU;

use rozkurwiator_dsp::{ClipMode, Engine, EngineParams};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const FS: f64 = 48_000.0;
/// Pad tone, Hz, and its level.
const PAD_HZ: f64 = 1_000.0;
const PAD: f64 = 0.03;
/// Analysed length (after 1 s of settling), samples: 2.7 s, five kicks and a bit.
const N: usize = 1 << 17;
const SETTLE: usize = 48_000;

fn mix(len: usize, pad: f64) -> Vec<f32> {
    let period = (0.5 * FS) as usize;
    (0..len)
        .map(|i| {
            let t = i as f64 / FS;
            let tk = (i % period) as f64 / FS;
            // Pitch 150 → 50 Hz, phase integrated analytically.
            let (f0, f1, tau) = (150.0, 50.0, 0.03);
            let ph = TAU * (f1 * tk + (f0 - f1) * tau * (1.0 - (-tk / tau).exp()));
            let kick = 0.9 * (-tk / 0.12).exp() * ph.sin();
            let bass = 0.3 * (TAU * 55.0 * t).sin();
            (kick + bass + pad * (TAU * PAD_HZ * t).sin()) as f32
        })
        .collect()
}

fn render(x: &[f32], p: &EngineParams) -> Vec<f32> {
    let mut e = Engine::new();
    e.prepare(FS as f32, 512, false);
    let mut l = x.to_vec();
    let mut r = x.to_vec();
    for (lc, rc) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
        e.process(lc, rc, p);
    }
    l
}

/// Modulation of the pad's level from 2 to 30 Hz, RMS, relative to its mean level.
fn pad_modulation(p: &EngineParams) -> f64 {
    let len = SETTLE + N;
    let (with, without) = (render(&mix(len, PAD), p), render(&mix(len, 0.0), p));
    let mut planner = FftPlanner::new();
    let mut buf: Vec<Complex<f64>> = (SETTLE..len)
        .map(|i| Complex::new(f64::from(with[i]) - f64::from(without[i]), 0.0))
        .collect();
    planner.plan_fft_forward(N).process(&mut buf);
    // Analytic signal of the band PAD_HZ ± 500 Hz: its magnitude is the envelope.
    let bin = FS / N as f64;
    let (lo, hi) = (
        ((PAD_HZ - 500.0) / bin) as usize,
        ((PAD_HZ + 500.0) / bin) as usize,
    );
    let mut band = vec![Complex::new(0.0, 0.0); N];
    for k in lo..=hi {
        band[k] = buf[k] * 2.0 / N as f64;
    }
    planner.plan_fft_inverse(N).process(&mut band);
    let env: Vec<f64> = band.iter().map(|c| c.norm()).collect();
    let mean = env.iter().sum::<f64>() / N as f64;
    let mut m: Vec<Complex<f64>> = env
        .iter()
        .map(|v| Complex::new(v / mean - 1.0, 0.0))
        .collect();
    planner.plan_fft_forward(N).process(&mut m);
    let (k0, k1) = ((2.0 / bin).round() as usize, (30.0 / bin).round() as usize);
    // Parseval, both sides of the spectrum.
    let e: f64 = m[k0..=k1].iter().map(|c| c.norm_sqr()).sum::<f64>() * 2.0;
    (e / (N as f64 * N as f64)).sqrt()
}

/// At the default SPEED the pad moves less than with the old 5.5 ms release (13.2% / 20.8%),
/// and at SPEED 100% about half as much.
#[test]
fn transparent_clip_does_not_pump() {
    for (push_db, clip_speed, limit) in [(6.0, 50.0, 0.115), (9.0, 50.0, 0.19), (6.0, 100.0, 0.08)]
    {
        let p = EngineParams {
            push_db,
            clip_mode: ClipMode::Transparent,
            clip_speed,
            ..EngineParams::default()
        };
        let m = pad_modulation(&p);
        println!(
            "Push +{push_db} dB, SPEED {clip_speed}%: pad modulation 2-30 Hz {:.1}%",
            100.0 * m
        );
        assert!(
            m < limit,
            "Push +{push_db}, SPEED {clip_speed}: {:.1}%",
            100.0 * m
        );
    }
}
