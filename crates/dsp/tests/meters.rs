//! Loudness and true-peak meters: EBU Tech 3341 cases that can be synthesized, and random
//! signals against the `ebur128` crate (a port of libebur128).

use ebur128::{EbuR128, Mode};
use rozkurwiator_dsp::loudness::LoudnessMeter;
use rozkurwiator_dsp::true_peak::TruePeakDetector;

/// Deterministic uniform noise in [-1, 1).
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn db(x: f64) -> f64 {
    20.0 * x.log10()
}

/// 1 kHz sine with a level per segment `(dBFS, seconds)`, phase continuous.
fn sine_segments(sample_rate: f64, segments: &[(f64, f64)]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut n = 0usize;
    for &(level, secs) in segments {
        let amp = 10f64.powf(level / 20.0);
        let len = (secs * sample_rate).round() as usize;
        for _ in 0..len {
            let phase = 2.0 * std::f64::consts::PI * 1000.0 * n as f64 / sample_rate;
            out.push((amp * phase.sin()) as f32);
            n += 1;
        }
    }
    out
}

fn integrated(sample_rate: f64, channels: &[&[f32]]) -> f64 {
    let mut m = LoudnessMeter::new(sample_rate as f32, channels.len());
    m.process(channels);
    m.integrated()
}

fn assert_lu(name: &str, got: f64, want: f64, tol: f64) {
    eprintln!("{name}: {got:.3} (expected {want:.1})");
    assert!(
        (got - want).abs() <= tol,
        "{name}: {got} not within {tol} of {want}"
    );
}

// ---------------------------------------------------------------------------------------
// EBU Tech 3341 (minimum requirements), cases that need no external material.

#[test]
fn ebu3341_cases_1_and_2_stereo_sine() {
    for sr in [44_100.0, 48_000.0, 96_000.0] {
        for level in [-23.0, -33.0] {
            let x = sine_segments(sr, &[(level, 20.0)]);
            let mut m = LoudnessMeter::new(sr as f32, 2);
            m.process(&[&x, &x]);
            assert_lu(
                &format!("{sr} Hz {level} dBFS I"),
                m.integrated(),
                level,
                0.1,
            );
            assert_lu("  M", m.momentary(), level, 0.1);
            assert_lu("  S", m.short_term(), level, 0.1);
        }
    }
}

#[test]
fn ebu3341_cases_3_to_5_gating() {
    let sr = 48_000.0;
    let cases: [&[(f64, f64)]; 3] = [
        &[(-36.0, 10.0), (-23.0, 60.0), (-36.0, 10.0)],
        &[
            (-72.0, 10.0),
            (-36.0, 10.0),
            (-23.0, 60.0),
            (-36.0, 10.0),
            (-72.0, 10.0),
        ],
        &[(-26.0, 20.0), (-20.0, 20.1), (-26.0, 20.0)],
    ];
    for (i, segments) in cases.iter().enumerate() {
        let x = sine_segments(sr, segments);
        assert_lu(
            &format!("case {}", i + 3),
            integrated(sr, &[&x, &x]),
            -23.0,
            0.1,
        );
    }
}

#[test]
fn mono_sine_is_not_doubled() {
    let sr = 48_000.0;
    let x = sine_segments(sr, &[(-23.0, 20.0)]);
    assert_lu("mono -23 dBFS", integrated(sr, &[&x]), -26.0, 0.1);
}

/// Case 9: S stays at -23 LUFS for alternating 1.34 s at -20 and 1.66 s at -30 dBFS.
/// Case 12: M stays at -23 LUFS for alternating 0.18 s at -20 and 0.22 s at -30 dBFS.
#[test]
fn ebu3341_cases_9_and_12_constant_windows() {
    let sr = 48_000.0;
    let hop = 4800;
    for (case, on, off, warmup, short) in [(9, 1.34, 1.66, 3.0, true), (12, 0.18, 0.22, 0.4, false)]
    {
        let pattern: Vec<(f64, f64)> = (0..10).flat_map(|_| [(-20.0, on), (-30.0, off)]).collect();
        let x = sine_segments(sr, &pattern);
        let mut m = LoudnessMeter::new(sr as f32, 2);
        let mut worst: f64 = 0.0;
        for (i, chunk) in x.chunks(hop).enumerate() {
            m.process(&[chunk, chunk]);
            if (i + 1) as f64 * 0.1 >= warmup + 0.1 && chunk.len() == hop {
                let v = if short { m.short_term() } else { m.momentary() };
                worst = worst.max((v + 23.0).abs());
            }
        }
        eprintln!("case {case}: worst deviation {worst:.3} LU");
        assert!(worst <= 0.1, "case {case}: {worst}");
    }
}

/// Case 13-style: max momentary of a 0.4 s burst at -23 dBFS aligned to the 100 ms grid.
#[test]
fn max_momentary_of_a_burst() {
    let sr = 48_000.0;
    let x = sine_segments(sr, &[(-70.0, 1.0), (-23.0, 0.4), (-70.0, 1.0)]);
    let mut m = LoudnessMeter::new(sr as f32, 2);
    m.process(&[&x, &x]);
    assert_lu("max M", m.max_momentary(), -23.0, 0.1);
}

// ---------------------------------------------------------------------------------------
// Against the ebur128 crate.

/// Stereo noise in 1.5–4 s segments of random level (-45 to -8 dBFS) and colour, with
/// occasional silence, so both gates do work.
fn random_program(sample_rate: f64, seconds: f64, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let len = (seconds * sample_rate) as usize;
    let (mut l, mut r) = (Vec::with_capacity(len), Vec::with_capacity(len));
    let (mut lp_l, mut lp_r) = (0.0, 0.0);
    while l.len() < len {
        let seg = ((1.5 + 2.5 * (rng.next() + 1.0) / 2.0) * sample_rate) as usize;
        let level = if rng.next() < -0.8 {
            0.0
        } else {
            10f64.powf((-30.0 + 15.0 * rng.next()) / 20.0)
        };
        let smooth = 0.2 + 0.75 * (rng.next() + 1.0) / 2.0;
        let width = (rng.next() + 1.0) / 2.0;
        for _ in 0..seg.min(len - l.len()) {
            let common = rng.next();
            lp_l = smooth * lp_l + (1.0 - smooth) * (common + width * rng.next());
            lp_r = smooth * lp_r + (1.0 - smooth) * (common + width * rng.next());
            l.push((level * lp_l * 3.0) as f32);
            r.push((level * lp_r * 3.0) as f32);
        }
    }
    (l, r)
}

#[test]
fn loudness_matches_ebur128_crate() {
    for (sr, seed) in [(44_100u32, 1u64), (48_000, 2), (96_000, 3)] {
        let (l, r) = random_program(f64::from(sr), 40.0, seed);
        let mut ours = LoudnessMeter::new(sr as f32, 2);
        let mut theirs = EbuR128::new(2, sr, Mode::I | Mode::S | Mode::M | Mode::LRA).unwrap();
        let hop = (sr as usize + 5) / 10;
        let (mut worst_m, mut worst_s): (f64, f64) = (0.0, 0.0);
        for (cl, cr) in l.chunks(hop).zip(r.chunks(hop)) {
            ours.process(&[cl, cr]);
            theirs.add_frames_planar_f32(&[cl, cr]).unwrap();
            if cl.len() == hop {
                let (a, b) = (ours.momentary(), theirs.loudness_momentary().unwrap());
                if b > -70.0 {
                    worst_m = worst_m.max((a - b).abs());
                }
                let (a, b) = (ours.short_term(), theirs.loudness_shortterm().unwrap());
                if b > -70.0 {
                    worst_s = worst_s.max((a - b).abs());
                }
            }
        }
        let di = ours.integrated() - theirs.loudness_global().unwrap();
        let dlra = ours.loudness_range() - theirs.loudness_range().unwrap();
        eprintln!(
            "{sr} Hz: I {:.3} LUFS (Δ {di:+.5}), LRA {:.2} LU (Δ {dlra:+.3}), max ΔM {worst_m:.2e}, max ΔS {worst_s:.2e}",
            ours.integrated(),
            ours.loudness_range()
        );
        assert!(di.abs() <= 0.01, "integrated Δ {di}");
        assert!(worst_m <= 0.01 && worst_s <= 0.01);
        assert!(dlra.abs() <= 0.1, "LRA Δ {dlra}");
    }
}

// ---------------------------------------------------------------------------------------
// True peak.

fn true_peak_db(det: &mut TruePeakDetector, x: &[f32]) -> f64 {
    let p = det.process_block(x);
    // Flush the detector latency.
    let tail = det.process_block(&vec![0.0; det.latency_samples() + 1]);
    db(f64::from(p.max(tail)))
}

/// True peak of a steady signal: ignores the first and last `skip` samples, where switching
/// the signal on and off adds Gibbs overshoot of its own.
fn steady_true_peak_db(det: &mut TruePeakDetector, x: &[f32], skip: usize) -> f64 {
    let out: Vec<f32> = x.iter().map(|&v| det.process_sample(v)).collect();
    db(f64::from(
        out[skip..x.len() - skip]
            .iter()
            .fold(0.0f32, |m, &v| m.max(v)),
    ))
}

/// fs/4 sine at 45° phase: samples at ±0.707·A, true peak A (+3.01 dB over sample peak).
/// EBU Tech 3341 tolerance for true peak is +0.2 / −0.4 dB.
#[test]
fn fs4_sine_at_45_degrees() {
    for sr in [44_100.0, 48_000.0] {
        let amp = 0.5;
        let x: Vec<f32> = (0..(sr as usize))
            .map(|n| {
                (amp * (std::f64::consts::FRAC_PI_2 * n as f64 + std::f64::consts::FRAC_PI_4).sin())
                    as f32
            })
            .collect();
        let sample_peak = db(x.iter().fold(0.0f32, |m, v| m.max(v.abs())).into());
        let tp4 = steady_true_peak_db(&mut TruePeakDetector::bs1770(), &x, 200);
        let tp8 = steady_true_peak_db(&mut TruePeakDetector::oversampled(8, 48), &x, 200);
        let mut crate_meter = EbuR128::new(1, sr as u32, Mode::TRUE_PEAK).unwrap();
        // Warm the crate's interpolator up so its onset transient is not counted either.
        crate_meter.seed_frames_planar_f32(&[&x[..200]]).unwrap();
        crate_meter.add_frames_f32(&x[200..x.len() - 200]).unwrap();
        let tpc = db(crate_meter.true_peak(0).unwrap());
        let want = db(amp);
        eprintln!(
            "{sr} Hz fs/4 @45°: sample {sample_peak:.2}, BS.1770 4x {tp4:.3}, 8x {tp8:.3}, ebur128 {tpc:.3}, true {want:.3} dBTP"
        );
        assert!((sample_peak - (want - 3.0103)).abs() < 0.01);
        assert!(tp4 - want <= 0.2 && want - tp4 <= 0.4, "{tp4}");
        assert!((tp8 - want).abs() <= 0.05, "{tp8}");
    }
}

/// Our BS.1770 detector against the crate's (a 48-tap Hann-windowed sinc at the same 4x,
/// with phases on the sample grid instead of between samples) on random signals.
///
/// Full-band white noise is reported but held to a looser bound: near Nyquist the two
/// filters differ by design (the Hann sinc rolls off early and reads low).
#[test]
fn true_peak_matches_ebur128_crate() {
    for (sr, seed) in [(44_100u32, 11u64), (48_000, 12)] {
        let mut rng = Rng(seed);
        let kinds: [(&str, Vec<f32>); 4] = [
            (
                "white",
                (0..sr).map(|_| (0.5 * rng.next()) as f32).collect(),
            ),
            ("pink-ish", {
                let (mut a, mut b) = (0.0, 0.0);
                (0..sr)
                    .map(|_| {
                        a = 0.95 * a + 0.05 * rng.next();
                        b = 0.5 * b + 0.5 * rng.next();
                        (2.0 * a + 0.3 * b) as f32
                    })
                    .collect()
            }),
            ("lowpass", {
                let mut s = 0.0;
                (0..sr)
                    .map(|_| {
                        s = 0.7 * s + 0.3 * rng.next();
                        (1.5 * s) as f32
                    })
                    .collect()
            }),
            ("program", {
                // Content mostly below 0.4·fs, like music.
                let mut s = 0.0;
                random_program(f64::from(sr), 3.0, seed)
                    .0
                    .into_iter()
                    .map(|v| {
                        s = 0.6 * s + 0.4 * f64::from(v);
                        (4.0 * s) as f32
                    })
                    .collect()
            }),
        ];
        for (name, x) in kinds {
            let ours = true_peak_db(&mut TruePeakDetector::bs1770(), &x);
            let reference = true_peak_db(&mut TruePeakDetector::oversampled(16, 32), &x);
            let mut c = EbuR128::new(1, sr, Mode::TRUE_PEAK).unwrap();
            c.add_frames_f32(&x).unwrap();
            let theirs = db(c.true_peak(0).unwrap());
            eprintln!(
                "{sr} Hz {name}: ours {ours:.3}, ebur128 {theirs:.3}, 16x reference {reference:.3} dBTP"
            );
            let tol = if name == "white" { 0.5 } else { 0.1 };
            assert!((ours - theirs).abs() <= tol, "{name}: {ours} vs {theirs}");
        }
    }
}

/// The 8x detector against the analytic peak of a band-limited periodic signal.
#[test]
fn oversampled_detector_accuracy() {
    let sr = 48_000.0;
    let period = 1024usize;
    let mut rng = Rng(99);
    // 12 random partials below 16 kHz, periodic in 1024 samples.
    let partials: Vec<(f64, f64, f64)> = (0..12)
        .map(|_| {
            let bin = 1.0 + ((rng.next() + 1.0) / 2.0 * 340.0).floor();
            (
                bin / period as f64,
                0.1 * (rng.next() + 1.1),
                3.0 * rng.next(),
            )
        })
        .collect();
    let eval = |t: f64| -> f64 {
        partials
            .iter()
            .map(|&(f, a, ph)| a * (2.0 * std::f64::consts::PI * f * t + ph).sin())
            .sum()
    };
    // Analytic peak: dense grid, then refine around the best point.
    let mut best = (0.0, 0.0f64);
    for i in 0..period * 32 {
        let t = i as f64 / 32.0;
        let v = eval(t).abs();
        if v > best.1 {
            best = (t, v);
        }
    }
    let (mut lo, mut hi) = (best.0 - 1.0 / 32.0, best.0 + 1.0 / 32.0);
    for _ in 0..60 {
        let (m1, m2) = (lo + (hi - lo) / 3.0, hi - (hi - lo) / 3.0);
        if eval(m1).abs() < eval(m2).abs() {
            lo = m1;
        } else {
            hi = m2;
        }
    }
    let truth = db(eval(lo).abs());
    let x: Vec<f32> = (0..period * 4).map(|n| eval(n as f64) as f32).collect();
    let sample_peak = db(x.iter().fold(0.0f32, |m, v| m.max(v.abs())).into());
    let tp4 = steady_true_peak_db(&mut TruePeakDetector::bs1770(), &x, 100);
    let tp8 = steady_true_peak_db(&mut TruePeakDetector::oversampled(8, 48), &x, 100);
    eprintln!(
        "{sr} Hz partials: truth {truth:.3}, sample {sample_peak:.3}, 4x {tp4:.3}, 8x {tp8:.3} dB"
    );
    assert!((tp8 - truth).abs() < 0.05, "8x: {tp8} vs {truth}");
    assert!(
        tp4 - truth < 0.2 && truth - tp4 < 0.4,
        "4x: {tp4} vs {truth}"
    );
}
