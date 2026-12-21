//! Saturation (PLAN.md §2 and the Transparency and Aliasing rows of "Tests").
//!
//! Run with `--nocapture` to see the measured numbers.

use rozkurwiator_dsp::EngineParams;
use rozkurwiator_dsp::saturation::curve::{self, Adaa1, Curve};
use rozkurwiator_dsp::saturation::filters::FirstOrder;
use rozkurwiator_dsp::saturation::{Saturation, SaturationParams, transfer};
use rozkurwiator_dsp::util::db_to_lin;
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;
use std::f64::consts::TAU;

const FS: f32 = 48_000.0;
const BLOCK: usize = 512;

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

fn db(x: f64) -> f64 {
    20.0 * x.max(1e-300).log10()
}

fn params() -> SaturationParams {
    SaturationParams::default()
}

fn sine(freq: f64, amp: f64, len: usize) -> Vec<f32> {
    (0..len)
        .map(|i| (amp * (TAU * freq * i as f64 / f64::from(FS)).sin()) as f32)
        .collect()
}

/// Runs a fresh stage over `left`/`right` in blocks of [`BLOCK`]; returns the outputs.
fn run(
    p: &SaturationParams,
    factor: u32,
    left: &[f32],
    right: &[f32],
) -> (Vec<f32>, Vec<f32>, usize) {
    let mut sat = Saturation::new(FS, BLOCK);
    sat.set_oversampling(factor);
    sat.set_params(p);
    let (mut l, mut r) = (left.to_vec(), right.to_vec());
    for (cl, cr) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)) {
        sat.process(cl, cr);
    }
    (l, r, sat.latency_samples())
}

/// Peak of `y − x·z^−latency` relative to the peak of `x`, in dB.
fn null_db(x: &[f32], y: &[f32], latency: usize) -> f64 {
    let peak = x.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
    let err = y[latency..].iter().zip(x).fold(0.0f64, |m, (&a, &b)| {
        m.max((f64::from(a) - f64::from(b)).abs())
    });
    db(err / peak)
}

/// Single-sided amplitude spectrum of `x` (rectangular window, coherent tones only).
fn amplitudes(x: &[f32]) -> Vec<f64> {
    let n = x.len();
    let mut buf: Vec<Complex<f64>> = x.iter().map(|&v| Complex::new(f64::from(v), 0.0)).collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    buf[..n / 2]
        .iter()
        .enumerate()
        .map(|(k, c)| c.norm() * if k == 0 { 1.0 } else { 2.0 } / n as f64)
        .collect()
}

#[test]
fn curve_basics() {
    for drive in [1.0, 30.0, 100.0] {
        for eo in [0.0, 20.0, 100.0] {
            for side_db in [0.0, 12.0] {
                let c0 = Curve::from_settings(drive, eo);
                let c = Curve::new(c0.g() * 10f64.powf(side_db / 20.0), c0.t());
                assert_eq!(c.f(0.0), 0.0);
                assert_eq!(c.h(0.0), 0.0);
                assert_eq!(c.big_h(0.0), 0.0);
                let d = 1e-6;
                let slope = (c.f(d) - c.f(-d)) / (2.0 * d);
                assert!((slope - 1.0).abs() < 1e-9, "f'(0) = {slope}");
                // Strictly increasing where f64 resolves it; never decreasing by more than
                // rounding once tanh is within a few ulp of ±1.
                let mut prev = c.f(-30.0);
                for i in -2999..=3000 {
                    let u = i as f64 * 0.01;
                    let y = c.f(u);
                    assert!(
                        y >= prev - 4.0 * f64::EPSILON * prev.abs(),
                        "decreasing at {u}"
                    );
                    if (c.g() * u).abs() < 8.0 {
                        assert!(y > prev, "flat at {u}");
                    }
                    prev = y;
                }
            }
        }
    }
}

#[test]
fn gain_reduction_follows_drive() {
    for drive in (0..=100).step_by(10) {
        let c = Curve::from_settings(f64::from(drive), 0.0);
        let gr = -db(c.f(1.0));
        let want = 3.0 * f64::from(drive) / 100.0;
        assert!((gr - want).abs() < 1e-9, "{drive}%: {gr} dB");
        eprintln!("drive {drive:>3}%: g = {:.4}, GR at u=1 {gr:.4} dB", c.g());
    }
    // Through the processor: 50 Hz sine peaking exactly at the ceiling, EO 0, no tilt.
    for (drive, want) in [(30.0, 0.9), (100.0, 3.0)] {
        let p = SaturationParams {
            drive,
            even_odd: 0.0,
            tilt_db: 0.0,
            ceiling_db: -0.1,
            ..params()
        };
        let t = f64::from(db_to_lin(-0.1));
        let x = sine(50.0, t, 96_000);
        let (y, _, _) = run(&p, 8, &x, &x);
        let peak = y[48_000..]
            .iter()
            .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
        let gr = -db(peak / t);
        eprintln!("processed: drive {drive}% → GR {gr:.3} dB (want {want})");
        assert!((gr - want).abs() < 0.05, "{gr}");
    }
}

/// ADAA1 returns the average of `h` between consecutive inputs. On slowly varying input that
/// is `h` at the midpoint (up to `h''·Δ²/24`); Simpson's rule gives the average to `O(Δ⁴)`.
#[test]
fn adaa_matches_direct_evaluation() {
    for (drive, eo) in [(30.0, 20.0), (100.0, 100.0)] {
        let c = Curve::from_settings(drive, eo);
        for (period, amp) in [
            (1e6, 3.0),
            (1e5, 3.0),
            (2_000.0, 3.0),
            (5e4, 0.05),
            (1e3, 0.01),
        ] {
            let mut adaa = Adaa1::new();
            let mut prev = 0.0;
            let (mut worst_mid, mut worst_simpson, mut scale): (f64, f64, f64) = (0.0, 0.0, 0.0);
            for n in 0..200_000 {
                let u = amp * (TAU * n as f64 / period).sin();
                let y = adaa.process_curve(&c, u);
                if n > 0 {
                    let mid = c.h(0.5 * (u + prev));
                    let simpson = (c.h(prev) + 4.0 * mid + c.h(u)) / 6.0;
                    worst_mid = worst_mid.max((y - mid).abs());
                    worst_simpson = worst_simpson.max((y - simpson).abs());
                    scale = scale.max(mid.abs());
                }
                prev = u;
            }
            eprintln!(
                "ADAA drive {drive}% EO {eo}%, period {period}, amp {amp}: vs midpoint \
                 {worst_mid:.1e}, vs Simpson {worst_simpson:.1e} (residual peak {scale:.1e})"
            );
            // Above the fallback threshold the quotient is the exact average; below it the
            // midpoint differs from the average by h''·Δ²/24 < 1e-9 (-180 dB re T).
            assert!(worst_simpson < 1e-9, "{worst_simpson}");
            if period >= 1e5 {
                assert!(worst_mid < 1e-8, "{worst_mid}");
            }
        }
    }
}

#[test]
fn transparent_when_idle() {
    let t = db_to_lin(-0.1);
    let mut rng = Rng(7);
    // Signal peaking 1 dB below the ceiling: sine plus noise.
    let len = 20_000;
    let peak = f64::from(t) * 10f64.powf(-1.0 / 20.0);
    let mut x: Vec<f32> = (0..len)
        .map(|i| 0.7 * (TAU * 997.0 * i as f64 / 48e3).sin() as f32 + 0.3 * rng.next())
        .collect();
    let m = x.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
    x.iter_mut().for_each(|v| *v *= peak as f32 / m);
    let xr: Vec<f32> = x.iter().map(|v| -0.5 * v).collect();

    let cases = [
        (
            "drive 0",
            SaturationParams {
                drive: 0.0,
                ..params()
            },
        ),
        (
            "mix 0",
            SaturationParams {
                mix: 0.0,
                ..params()
            },
        ),
        (
            "drive 0, mix 0",
            SaturationParams {
                drive: 0.0,
                mix: 0.0,
                ..params()
            },
        ),
        (
            "off",
            SaturationParams {
                on: false,
                ..params()
            },
        ),
        (
            "off, M/S",
            SaturationParams {
                on: false,
                mid_side: true,
                side_db: 12.0,
                ..params()
            },
        ),
        (
            "mix 0, M/S",
            SaturationParams {
                mix: 0.0,
                mid_side: true,
                ..params()
            },
        ),
    ];
    for (name, p) in cases {
        for factor in [1, 8, 16] {
            let (l, r, lat) = run(&p, factor, &x, &xr);
            let (nl, nr) = (null_db(&x, &l, lat), null_db(&xr, &r, lat));
            eprintln!("{name}, {factor}x: null L {nl:.1} dB, R {nr:.1} dB");
            assert!(nl < -120.0 && nr < -120.0, "{name} {factor}x: {nl} {nr}");
        }
    }
}

#[test]
fn quiet_signals_nearly_untouched() {
    let len = 48_000;
    for (name, p, limit) in [
        ("default", params(), -60.0),
        (
            "EO 0",
            SaturationParams {
                even_odd: 0.0,
                ..params()
            },
            -90.0,
        ),
        (
            "drive 100%, EO 100%",
            SaturationParams {
                drive: 100.0,
                even_odd: 100.0,
                ..params()
            },
            -45.0,
        ),
    ] {
        let x = sine(1000.0, f64::from(db_to_lin(-40.0)), len);
        let (y, _, lat) = run(&p, 8, &x, &x);
        // Skip the DC blocker's start-up.
        let n = null_db(&x[24_000..len - lat], &y[24_000..], lat);
        eprintln!("-40 dBFS 1 kHz sine, {name}: deviation {n:.1} dB");
        assert!(n < limit, "{name}: {n}");
    }
}

#[test]
fn tilt_pair_is_reciprocal() {
    // The shelf pair on its own.
    for fs in [44_100.0, 48_000.0, 96_000.0] {
        for tilt in [0.5, 2.0, 6.0] {
            let mut pre = FirstOrder::pre_emphasis(tilt, fs);
            let mut de = FirstOrder::de_emphasis(tilt, fs);
            let mut rng = Rng(3);
            let mut worst: f64 = 0.0;
            let amp = 1e-5;
            for _ in 0..48_000 {
                let x = f64::from(rng.next()) * amp;
                let y = de.process(pre.process(x));
                worst = worst.max((y - x).abs());
            }
            let n = db(worst / amp);
            assert!(n < -100.0, "{fs} {tilt}: {n}");
            if fs == 48_000.0 {
                eprintln!("Pre/De pair, tilt {tilt} dB: null {n:.1} dB");
            }
        }
    }
    // The whole stage at a very low level, maximum tilt and drive, symmetric curve: the
    // residual vanishes and the output is the delayed input.
    let p = SaturationParams {
        drive: 100.0,
        tilt_db: 6.0,
        even_odd: 0.0,
        ..params()
    };
    let mut rng = Rng(11);
    let x: Vec<f32> = (0..20_000).map(|_| rng.next() * 1e-5).collect();
    let (y, _, lat) = run(&p, 8, &x, &x);
    let n = null_db(&x, &y, lat);
    eprintln!("stage at -100 dBFS, tilt 6 dB, drive 100%: null {n:.1} dB");
    assert!(n < -100.0, "{n}");
}

/// Worst non-harmonic component in 0..20 kHz for a coherent tone at +6 dB over the ceiling.
/// Returns (dBc, dB relative to a sine at the ceiling).
fn alias_level(p: &SaturationParams, factor: u32, bin: usize) -> (f64, f64) {
    const N: usize = 16_384;
    const SETTLE: usize = 24_000;
    let t = f64::from(db_to_lin(p.ceiling_db));
    let f0 = bin as f64 * f64::from(FS) / N as f64;
    let x = sine(f0, 2.0 * t, SETTLE + N + 64);
    let (y, _, lat) = run(p, factor, &x, &x);
    let a = amplitudes(&y[SETTLE + lat..SETTLE + lat + N]);
    let fund = a[bin];
    let mut worst: f64 = 0.0;
    let max_bin = (20_000.0 * N as f64 / f64::from(FS)) as usize;
    for (k, &v) in a.iter().enumerate().take(max_bin + 1).skip(8) {
        if k % bin != 0 {
            worst = worst.max(v);
        }
    }
    (db(worst / fund), db(worst / t))
}

#[test]
fn aliasing_per_factor() {
    // Bins of 2.93 Hz; odd bin numbers keep aliases off the harmonic bins.
    let tones = [1707usize, 2389, 3755, 4437, 5803, 6485]; // ≈ 5, 7, 11, 13, 17, 19 kHz
    let p = params();
    for factor in [1u32, 2, 4, 8, 16] {
        let mut worst_c = f64::NEG_INFINITY;
        let mut worst_t = f64::NEG_INFINITY;
        let mut line = String::new();
        for &bin in &tones {
            let (c, t) = alias_level(&p, factor, bin);
            line += &format!(" {:.1}k:{c:.0}", bin as f64 * 48.0 / 16_384.0);
            worst_c = worst_c.max(c);
            worst_t = worst_t.max(t);
        }
        eprintln!(
            "aliasing {factor:>2}x (default settings, +6 dB over T): worst {worst_c:.1} dBc / \
             {worst_t:.1} dB re T |{line}"
        );
        if factor >= 8 {
            assert!(worst_c <= -90.0, "{factor}x: {worst_c} dBc");
        }
    }
}

#[test]
fn even_odd_harmonics_and_dc() {
    const N: usize = 16_384;
    let bin = 341; // ≈ 999 Hz
    let f0 = bin as f64 * 48_000.0 / N as f64;
    let t = f64::from(db_to_lin(-0.1));
    let x = sine(f0, 2.0 * t, 48_000 + N + 64);
    for (eo, check) in [(0.0, "none"), (20.0, "some"), (100.0, "some")] {
        let p = SaturationParams {
            even_odd: eo,
            ..params()
        };
        let (y, _, lat) = run(&p, 8, &x, &x);
        let seg = &y[48_000 + lat..48_000 + lat + N];
        let a = amplitudes(seg);
        let (h1, h2, h3) = (a[bin], a[2 * bin], a[3 * bin]);
        let mean = seg.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        eprintln!(
            "EO {eo:>3}%: H2 {:.1} dBc, H3 {:.1} dBc, DC {:.1} dB re T",
            db(h2 / h1),
            db(h3 / h1),
            db(mean.abs() / t)
        );
        assert!(db(h3 / h1) > -60.0);
        if check == "none" {
            assert!(db(h2 / h1) < -120.0, "{}", db(h2 / h1));
        } else {
            assert!(db(h2 / h1) > -50.0, "{}", db(h2 / h1));
        }
        assert!(db(mean.abs() / t) < -100.0, "DC {}", db(mean.abs() / t));
    }
}

#[test]
fn mid_side() {
    let mut rng = Rng(5);
    let t = db_to_lin(-0.1);
    let x: Vec<f32> = (0..30_000)
        .map(|i| 2.0 * t * (0.6 * (i as f32 * 0.05).sin() + 0.4 * rng.next()))
        .collect();
    for side_db in [-12.0, 0.0, 12.0] {
        let p = SaturationParams {
            mid_side: true,
            side_db,
            drive: 100.0,
            ..params()
        };
        let (l, r, _) = run(&p, 8, &x, &x);
        let side = l
            .iter()
            .zip(&r)
            .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
        assert_eq!(side, 0.0, "side {side_db} dB");
        // M/S mode with identical channels equals L/R mode for the mid.
        let (lr, _, _) = run(
            &SaturationParams {
                mid_side: false,
                ..p
            },
            8,
            &x,
            &x,
        );
        assert_eq!(l, lr);
    }
    // Side drive acts on the side only: a pure side signal changes with it.
    let xr: Vec<f32> = x.iter().map(|v| -v).collect();
    let run_side = |side_db| {
        let p = SaturationParams {
            mid_side: true,
            side_db,
            ..params()
        };
        run(&p, 8, &x, &xr).0
    };
    let (a, b) = (run_side(0.0), run_side(12.0));
    let diff = a
        .iter()
        .zip(&b)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(diff > 0.01, "{diff}");
    eprintln!("M/S with L = R: side exactly 0 for side drive -12/0/+12 dB");
}

/// Residual `y − x·z^−L` of a run that changes parameters halfway.
fn residual_with_switch(
    p0: &SaturationParams,
    p1: &SaturationParams,
    f0: u32,
    f1: u32,
    x: &[f32],
) -> (Vec<f32>, usize) {
    let mut sat = Saturation::new(FS, BLOCK);
    sat.set_oversampling(f0);
    sat.set_params(p0);
    let mut y = x.to_vec();
    let mut r = x.to_vec();
    let half = x.len() / 2;
    for (i, (cl, cr)) in y.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)).enumerate() {
        if i * BLOCK >= half {
            sat.set_params(p1);
            sat.set_oversampling(f1);
        }
        sat.process(cl, cr);
    }
    let lat = sat.latency_samples();
    let res = (0..x.len())
        .map(|i| y[i] - if i >= lat { x[i - lat] } else { 0.0 })
        .collect();
    (res, half)
}

#[test]
fn switching_is_click_free() {
    let t = f64::from(db_to_lin(-0.1));
    let x = sine(80.0, 2.0 * t, 48_000);
    let max_step = |r: &[f32]| r.windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
    let on = params();
    let cases = [
        ("on → off", on, SaturationParams { on: false, ..on }, 8, 8),
        ("off → on", SaturationParams { on: false, ..on }, on, 8, 8),
        ("8x → 2x", on, on, 8, 2),
        (
            "L/R → M/S",
            on,
            SaturationParams {
                mid_side: true,
                ..on
            },
            8,
            8,
        ),
        (
            "drive 30 → 100%",
            on,
            SaturationParams { drive: 100.0, ..on },
            8,
            8,
        ),
        (
            "mix 100 → 0%",
            on,
            SaturationParams { mix: 0.0, ..on },
            8,
            8,
        ),
    ];
    // Steady-state reference: the largest step of the residual at 100% drive.
    let (r_ref, _) = residual_with_switch(
        &SaturationParams { drive: 100.0, ..on },
        &SaturationParams { drive: 100.0, ..on },
        8,
        8,
        &x,
    );
    let steady = max_step(&r_ref[10_000..]);
    for (name, p0, p1, f0, f1) in cases {
        let (r, half) = residual_with_switch(&p0, &p1, f0, f1, &x);
        let around = max_step(&r[half - 2_000..half + 4_000]);
        eprintln!(
            "{name}: max residual step around the switch {:.2e} (steady state at 100% drive {:.2e})",
            around, steady
        );
        assert!(around <= steady * 1.05, "{name}: {around} vs {steady}");
        if !p1.on {
            // After the 10 ms fade the output is exactly the delayed input.
            assert!(r[half + 2_000..].iter().all(|&v| v == 0.0), "{name}");
        }
        if p1.mix == 0.0 {
            // The mix smoother snaps to 0 after about 16 time constants.
            assert!(r[half + 18_000..].iter().all(|&v| v == 0.0), "{name}");
        }
    }
}

#[test]
fn transfer_curve_matches_static_saturation() {
    let p = params();
    let t = db_to_lin(p.ceiling_db);
    let c = p.curve();
    for i in -40..=40 {
        let x = i as f32 * 0.1 * t;
        let y = transfer(x, &p);
        let want = f64::from(t) * c.f(f64::from(x / t));
        assert!((f64::from(y) - want).abs() < 1e-6, "{x}");
    }
    assert_eq!(transfer(0.7, &SaturationParams { on: false, ..p }), 0.7);
    let half = SaturationParams { mix: 50.0, ..p };
    let x = 1.5 * t;
    assert!((transfer(x, &half) - 0.5 * (x + transfer(x, &p))).abs() < 1e-6);
    assert_eq!(SaturationParams::from(&EngineParams::default()), p);
    assert!((curve::drive_to_g(30.0) - 0.5786).abs() < 1e-3);
}

/// Release-mode CPU measurement: `cargo test --release -p rozkurwiator-dsp --test saturation
/// -- --ignored --nocapture`.
#[test]
#[ignore]
fn bench_realtime_factor() {
    let seconds = 10.0;
    let len = (f64::from(FS) * seconds) as usize;
    let mut rng = Rng(9);
    let t = db_to_lin(-0.1);
    let x: Vec<f32> = (0..len)
        .map(|i| 2.0 * t * (0.5 * (i as f32 * 0.013).sin() + 0.5 * rng.next()))
        .collect();
    for (name, p) in [
        ("default", params()),
        (
            "M/S",
            SaturationParams {
                mid_side: true,
                ..params()
            },
        ),
    ] {
        for factor in [1u32, 2, 4, 8, 16] {
            let mut sat = Saturation::new(FS, BLOCK);
            sat.set_oversampling(factor);
            sat.set_params(&p);
            let (mut l, mut r) = (x.clone(), x.clone());
            let start = std::time::Instant::now();
            for (cl, cr) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)) {
                sat.process(cl, cr);
            }
            let elapsed = start.elapsed().as_secs_f64();
            std::hint::black_box((&l, &r));
            eprintln!(
                "{name} {factor:>2}x: {:.0}x real time (48 kHz stereo)",
                seconds / elapsed
            );
        }
    }
}

#[test]
fn other_sample_rates() {
    use rozkurwiator_dsp::oversampling::{RateFamily, latency_samples};
    for (fs, factor) in [(44_100.0f32, 8u32), (96_000.0, 4), (192_000.0, 2)] {
        let mut sat = Saturation::new(fs, BLOCK);
        assert_eq!(
            sat.latency_samples(),
            latency_samples(RateFamily::from_sample_rate(fs))
        );
        sat.set_oversampling(factor);
        sat.set_params(&SaturationParams {
            even_odd: 0.0,
            ..params()
        });
        let x: Vec<f32> = (0..20_000)
            .map(|i| (1e-3 * (TAU * 1000.0 * i as f64 / f64::from(fs)).sin()) as f32)
            .collect();
        let (mut l, mut r) = (x.clone(), x.clone());
        for (cl, cr) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)) {
            sat.process(cl, cr);
        }
        let n = null_db(&x, &l, sat.latency_samples());
        eprintln!("{fs} Hz, {factor}x: -60 dBFS sine deviation {n:.1} dB");
        assert!(n < -110.0, "{fs}: {n}");
        assert_eq!(l, r);
    }
}
