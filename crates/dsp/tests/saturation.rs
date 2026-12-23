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
            for boost_db in [0.0, 12.0] {
                let c0 = Curve::from_settings(drive, eo);
                let c = Curve::new(c0.g() * 10f64.powf(boost_db / 20.0), c0.t());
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

/// THD and the 2nd/3rd harmonics of the static curve for a sine of amplitude `amp` (in `u`
/// units), from a 4096-point DFT of one period.
fn static_harmonics(c: &Curve, amp: f64) -> (f64, f64, f64) {
    const N: usize = 4096;
    let y: Vec<f32> = (0..N)
        .map(|i| c.f(amp * (TAU * i as f64 / N as f64).sin()) as f32)
        .collect();
    let a = amplitudes(&y);
    let thd = (2..=20).map(|k| a[k] * a[k]).sum::<f64>().sqrt() / a[1];
    (thd, a[2] / a[1], a[3] / a[1])
}

#[test]
fn drive_is_calibrated_by_thd() {
    const MIN: f64 = 0.75;
    for eo in [0.0, 20.0, 50.0, 100.0] {
        let mut line = format!("EO {eo:>3}%:");
        for drive in (10..=100).step_by(10) {
            let drive = f64::from(drive);
            let c = Curve::from_settings(drive, eo);
            let (thd, _, _) = static_harmonics(&c, curve::DRIVE_REF_U);
            let nominal = curve::drive_thd(drive);
            let ratio = thd / nominal;
            line += &format!(" {drive}%: {:.2}%", 100.0 * thd);
            // The low-order estimate reads a little high where the 3rd harmonic matters
            // (symmetric curve, high drive); the higher-order terms lower the real THD.
            assert!(
                ratio > MIN && ratio < 1.02,
                "EO {eo} drive {drive}: {ratio}"
            );
        }
        eprintln!("static THD at u = {}: {line}", curve::DRIVE_REF_U);
    }
    assert_eq!(Curve::from_settings(0.0, 50.0).g(), 0.0);
    assert!(Curve::from_settings(0.0, 50.0).is_identity());
    assert!(!Curve::from_settings(0.2, 50.0).is_identity());
    assert!((curve::drive_thd(30.0) - 0.10 * 0.3f64.powf(1.5)).abs() < 1e-12);
}

/// Measured through the stage (8x): THD, H2 and H3 of a coherent ~1 kHz sine.
fn stage_harmonics(p: &SaturationParams, u: f64) -> (f64, f64, f64) {
    const N: usize = 16_384;
    const SETTLE: usize = 24_000;
    let bin = 341; // ≈ 999 Hz
    let t = f64::from(db_to_lin(p.ceiling_db));
    let f0 = bin as f64 * f64::from(FS) / N as f64;
    let x = sine(f0, u * t, SETTLE + N + 64);
    let (y, _, lat) = run(p, 8, &x, &x);
    let a = amplitudes(&y[SETTLE + lat..SETTLE + lat + N]);
    let h = |k: usize| a[k * bin];
    let thd = (2..=10).map(|k| h(k) * h(k)).sum::<f64>().sqrt() / h(1);
    (thd, h(2) / h(1), h(3) / h(1))
}

/// Issue #16 acceptance: at Push +14 dB (the default until #55) and the default Even/Odd, a
/// 1 kHz sine at −14, −6 and 0 dBFS (`u` = 1, 2.5 and 5) gets a 2nd harmonic well above the
/// 3rd at every drive. Since #30, 30% is about 2% THD at most and 100% distorts for real,
/// around 10%.
#[test]
fn tape_harmonics_at_push_14() {
    let push_db = f64::from(rozkurwiator_dsp::params::LEGACY_DEFAULT_PUSH_DB);
    let mut table = String::from("input   u     | drive:  THD      H2 dBc   H3 dBc  (H2 − H3)\n");
    for input_dbfs in [-14.0, -6.0, 0.0] {
        let u = 10f64.powf((input_dbfs + push_db) / 20.0);
        for drive in [0.0f32, 10.0, 30.0, 44.8, 50.0, 100.0] {
            let p = SaturationParams { drive, ..params() };
            let (thd, h2, h3) = stage_harmonics(&p, u);
            table += &format!(
                "{input_dbfs:>4} dBFS {u:.2} | {drive:>3}%: {:>7.3}%  {:>7.1}  {:>7.1}  ({:>5.1} dB)\n",
                100.0 * thd,
                db(h2),
                db(h3),
                db(h2) - db(h3)
            );
            if drive == 0.0 {
                assert!(db(thd) < -120.0, "drive 0: {}", db(thd));
                continue;
            }
            assert!(db(h2) - db(h3) >= 7.0, "{input_dbfs} dBFS {drive}%");
            if drive <= 30.0 {
                assert!(thd < 0.025, "{input_dbfs} dBFS {drive}%: {thd}");
            }
            if drive == 100.0 {
                assert!(thd < 0.13, "{input_dbfs} dBFS: {thd}");
            }
        }
    }
    eprintln!("1 kHz sine, Push +{push_db} dB, default Even/Odd, 8x:\n{table}");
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
    // The whole stage at a very low level, maximum drive, symmetric curve: the
    // residual vanishes and the output is the delayed input.
    let p = SaturationParams {
        drive: 100.0,
        even_odd: 0.0,
        ..params()
    };
    let mut rng = Rng(11);
    let x: Vec<f32> = (0..20_000).map(|_| rng.next() * 1e-5).collect();
    let (y, _, lat) = run(&p, 8, &x, &x);
    let n = null_db(&x, &y, lat);
    eprintln!("stage at -100 dBFS, drive 100%: null {n:.1} dB");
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
    let x = sine(f0, 4.0 * t, 48_000 + N + 64);
    for eo in [0.0, 20.0, 50.0, 100.0] {
        let p = SaturationParams {
            even_odd: eo,
            drive: 100.0,
            ..params()
        };
        let (y, _, lat) = run(&p, 8, &x, &x);
        let seg = &y[48_000 + lat..48_000 + lat + N];
        let a = amplitudes(seg);
        let (h1, h2, h3) = (a[bin], a[2 * bin], a[3 * bin]);
        let (h2, h3) = (db(h2 / h1), db(h3 / h1));
        let mean = seg.iter().map(|&v| f64::from(v)).sum::<f64>() / N as f64;
        eprintln!(
            "drive 100%, u = 4, EO {eo:>3}%: H2 {h2:.1} dBc, H3 {h3:.1} dBc, DC {:.1} dB re T",
            db(mean.abs() / t)
        );
        if eo == 0.0 {
            assert!(h2 < -120.0, "{h2}");
            assert!(h3 > -40.0, "{h3}");
        } else {
            assert!(h2 > -40.0, "{h2}");
        }
        if eo == 50.0 {
            assert!((h2 - h3).abs() < 3.0, "{h2} {h3}");
        }
        if eo == 100.0 {
            assert!(h2 - h3 > 60.0, "{h2} {h3}");
        }
        assert!(db(mean.abs() / t) < -100.0, "DC {}", db(mean.abs() / t));
    }
}

/// EVEN/ODD (#32) through the stage at the calibration level (`u = 4`, 8x): 0% has no 2nd
/// harmonic, at 50% the 2nd and 3rd are within 3 dB, at 100% the 3rd is at least 60 dB below
/// the 2nd, at every Drive, and H2/H3 rises over the whole travel without a dead or jumpy part.
#[test]
fn even_odd_sets_the_harmonic_ratio() {
    for drive in [10.0, 30.0, 45.0, 70.0, 100.0] {
        let at = |even_odd: f32| {
            let (thd, h2, h3) = stage_harmonics(
                &SaturationParams {
                    drive,
                    even_odd,
                    ..params()
                },
                4.0,
            );
            // The total stays near Drive's nominal THD, whatever the mix.
            let off = db(thd / curve::drive_thd(f64::from(drive)));
            assert!(
                off.abs() < 2.5,
                "drive {drive}, {even_odd}%: THD {off:+.2} dB"
            );
            (db(h2), db(h3))
        };
        let (h2, h3) = at(0.0);
        assert!(h2 < -120.0 && h3 > -55.0, "drive {drive}, 0%: {h2} {h3}");
        let mut line = format!("drive {drive:>3}%, H2 - H3:  0%: {h2:.0}/{h3:.1} dBc");
        let mut last: Option<f64> = None;
        for eo in (10..=90).step_by(10) {
            let (h2, h3) = at(eo as f32);
            let ratio = h2 - h3;
            line += &format!("  {eo}%: {ratio:+.1}");
            if eo == 50 {
                assert!(ratio.abs() < 3.0, "drive {drive}: {ratio}");
            }
            if let Some(last) = last {
                let step = ratio - last;
                assert!(
                    (2.0..8.0).contains(&step),
                    "drive {drive}, {eo}%: {step} dB"
                );
            }
            last = Some(ratio);
        }
        let (h2, h3) = at(100.0);
        line += &format!("  100%: {:+.1} dB", h2 - h3);
        eprintln!("{line}");
        assert!(h2 - h3 >= 60.0, "drive {drive}, 100%: {h2} {h3}");
    }
}

/// The ratio EVEN/ODD sets holds at the calibration level, peaks 12 dB over the ceiling
/// (`u = 4`). Below it the 3rd harmonic falls twice as fast as the 2nd (it grows with the
/// square of the level, the 2nd linearly), so at 50% the 2nd leads by about 6 dB at `u = 2` and
/// 12 dB at `u = 1` (#59). The ends hold at every level: ODD has no 2nd harmonic, EVEN almost
/// no 3rd. This is what the knob's hint says.
#[test]
fn even_odd_ratio_depends_on_level() {
    for drive in [30.0, 100.0] {
        let mut line = format!("drive {drive:>3}%, 50%, H2 - H3:");
        for u in [1.0, 2.0, 4.0] {
            let at = |even_odd: f32| {
                let p = SaturationParams {
                    drive,
                    even_odd,
                    ..params()
                };
                let (_, h2, h3) = stage_harmonics(&p, u);
                (db(h2), db(h3))
            };
            let (h2, h3) = at(50.0);
            let lead = h2 - h3;
            line += &format!("  u = {u}: {lead:+.1} dB ({h2:.1} / {h3:.1} dBc)");
            let expected = db(4.0 / u);
            assert!(
                (lead - expected).abs() < 3.0,
                "drive {drive}, u = {u}: {lead} dB, expected {expected}"
            );
            let (h2, h3) = at(0.0);
            assert!(
                h2 < -120.0 && h3 > -90.0,
                "drive {drive}, u = {u}, 0%: {h2} {h3}"
            );
            let (h2, h3) = at(100.0);
            assert!(h2 - h3 > 40.0, "drive {drive}, u = {u}, 100%: {h2} {h3}");
        }
        eprintln!("{line}");
    }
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
    // The default is the curve from before #32: t = 0.577 · 50%.
    assert!((c.g() - 0.0284).abs() < 1e-3 && (c.t() - 0.2885).abs() < 1e-4);
    // Settings saved before #30 map to the curve they had; the redline is the old 100%.
    use rozkurwiator_dsp::params::{legacy_drive, legacy_even_odd};
    let old = legacy_drive(30.0);
    let c = Curve::from_settings(f64::from(old), f64::from(legacy_even_odd(old, 50.0)));
    assert!((c.g() - 0.0085).abs() < 1e-4 && (c.t() - 0.2885).abs() < 1e-4);
    let red = f64::from(rozkurwiator_dsp::params::REDLINE_DRIVE);
    assert!((curve::drive_thd(red) - 0.03).abs() < 1e-6);
}

/// Amplitude of the harmonic at `k·bin` of a steady tone through the stage.
fn tone_spectrum(p: &SaturationParams, bin: usize, u: f64) -> Vec<f64> {
    const N: usize = 16_384;
    const SETTLE: usize = 24_000;
    let t = f64::from(db_to_lin(p.ceiling_db));
    let x = sine(
        bin as f64 * f64::from(FS) / N as f64,
        u * t,
        SETTLE + N + 64,
    );
    let (y, _, lat) = run(p, 8, &x, &x);
    amplitudes(&y[SETTLE + lat..SETTLE + lat + N])
}

/// FREQ (#34) at 200 Hz: a 50 Hz tone gets at least 20 dB less 2nd harmonic than with FREQ
/// OFF, a 2 kHz tone keeps all of its harmonics, and neither fundamental changes level.
#[test]
fn freq_spares_the_lows() {
    let off = SaturationParams {
        drive: 50.0,
        ..params()
    };
    let on = SaturationParams {
        freq_hz: 200.0,
        ..off
    };
    for (bin, name) in [(17usize, "50 Hz"), (683, "2 kHz")] {
        let (a, b) = (tone_spectrum(&off, bin, 4.0), tone_spectrum(&on, bin, 4.0));
        let change = |k: usize| db(b[k * bin] / a[k * bin]);
        eprintln!(
            "FREQ 200 Hz vs OFF, {name}: H1 {:+.3} dB, H2 {:+.2} dB, H3 {:+.2} dB",
            change(1),
            change(2),
            change(3)
        );
        assert!(change(1).abs() < 0.1, "{name}: fundamental {}", change(1));
        if bin == 17 {
            assert!(change(2) < -20.0, "{name}: H2 {}", change(2));
        } else {
            assert!(change(2).abs() < 0.5, "{name}: H2 {}", change(2));
            assert!(change(3).abs() < 0.5, "{name}: H3 {}", change(3));
        }
    }
}

/// FREQ never touches the dry signal: with Drive 0% (or MIX 0%) the output is bit for bit the
/// delayed input at any setting. OFF, the bottom of the knob and invalid values are the same
/// full-band saturation, bit for bit.
#[test]
fn freq_keeps_the_dry_signal_and_off_is_off() {
    let mut rng = Rng(5);
    let x: Vec<f32> = (0..20_000).map(|_| 2.0 * rng.next()).collect();
    for freq_hz in [0.0, 25.0, 200.0, 2000.0] {
        for (drive, mix) in [(0.0, 100.0), (100.0, 0.0)] {
            let p = SaturationParams {
                drive,
                mix,
                freq_hz,
                ..params()
            };
            let (y, _, lat) = run(&p, 8, &x, &x);
            assert_eq!(y[lat..], x[..x.len() - lat], "FREQ {freq_hz} drive {drive}");
        }
    }
    let at = |freq_hz: f32| {
        run(
            &SaturationParams {
                freq_hz,
                ..params()
            },
            8,
            &x,
            &x,
        )
    };
    let (off, _, lat) = at(0.0);
    for freq_hz in [20.0, -5.0, f32::NAN] {
        assert_eq!(at(freq_hz).0, off, "{freq_hz}");
    }
    let (on, _, lat_on) = at(200.0);
    assert_ne!(on, off);
    assert_eq!(lat, lat_on, "FREQ changed the latency");
}

/// Moving FREQ, including on and off, puts no click into the residual. A click is a corner
/// in the waveform, measured as the largest third difference: it must stay at least 40 dB
/// below what switching the filter hard would give, or below -90 dBFS where the two settings
/// hardly differ.
#[test]
fn freq_automation_is_click_free() {
    let t = f64::from(db_to_lin(-0.1));
    // A cosine, so the switch falls on a peak of the residual rather than on a zero crossing.
    let x: Vec<f32> = (0..48_000)
        .map(|i| (2.0 * t * (TAU * 80.0 * i as f64 / 48_000.0).cos()) as f32)
        .collect();
    let kink = |r: &[f32]| {
        r.windows(4).fold(0.0f64, |m, w| {
            m.max(f64::from((w[3] - 3.0 * w[2] + 3.0 * w[1] - w[0]).abs()))
        })
    };
    let at = |freq_hz: f32| SaturationParams {
        freq_hz,
        drive: 100.0,
        even_odd: 0.0,
        ..params()
    };
    for (f0, f1) in [
        (0.0, 200.0),
        (200.0, 0.0),
        (0.0, 25.0),
        (25.0, 0.0),
        (30.0, 2000.0),
        (2000.0, 30.0),
        (0.0, 2000.0),
        (2000.0, 0.0),
    ] {
        let (r, half) = residual_with_switch(&at(f0), &at(f1), 8, 8, &x);
        let around = kink(&r[half - 2_000..half + 8_000]);
        let steady = |f: f32| residual_with_switch(&at(f), &at(f), 8, 8, &x).0;
        let (a, b) = (steady(f0), steady(f1));
        let hard = (half..half + 600)
            .map(|i| kink(&[a[i - 1], a[i], b[i + 1], b[i + 2]]))
            .fold(0.0, f64::max);
        eprintln!(
            "FREQ {f0} -> {f1} Hz: corner {:.1} dBFS, hard switch {:.1} dBFS",
            db(around),
            db(hard)
        );
        assert!(
            around < 0.01 * hard || db(around) < -90.0,
            "{f0} -> {f1}: {around} vs {hard}"
        );
    }
}

/// Moving DRIVE or EVEN/ODD puts no click into the residual, though both change the shape of
/// the curve (same measure as FREQ above).
#[test]
fn drive_and_even_odd_automation_is_click_free() {
    let t = f64::from(db_to_lin(-0.1));
    let kink = |r: &[f32]| {
        r.windows(4).fold(0.0f64, |m, w| {
            m.max(f64::from((w[3] - 3.0 * w[2] + 3.0 * w[1] - w[0]).abs()))
        })
    };
    let x: Vec<f32> = (0..48_000)
        .map(|i| (4.0 * t * (TAU * 80.0 * i as f64 / 48_000.0).cos()) as f32)
        .collect();
    let at = |(drive, even_odd): (f32, f32)| SaturationParams {
        drive,
        even_odd,
        ..params()
    };
    for (from, to) in [
        ((100.0, 0.0), (100.0, 100.0)),
        ((100.0, 100.0), (100.0, 0.0)),
        ((30.0, 50.0), (30.0, 100.0)),
        ((10.0, 50.0), (100.0, 50.0)),
        ((100.0, 50.0), (10.0, 50.0)),
        ((10.0, 97.0), (100.0, 97.0)),
        ((100.0, 97.0), (10.0, 97.0)),
    ] {
        let (r, half) = residual_with_switch(&at(from), &at(to), 8, 8, &x);
        let around = kink(&r[half - 2_000..half + 8_000]);
        let steady = |s| residual_with_switch(&at(s), &at(s), 8, 8, &x).0;
        let (a, b) = (steady(from), steady(to));
        let hard = (half..half + 600)
            .map(|i| kink(&[a[i - 1], a[i], b[i + 1], b[i + 2]]))
            .fold(0.0, f64::max);
        eprintln!(
            "drive/even-odd {from:?} -> {to:?}: corner {:.1} dBFS, hard switch {:.1} dBFS, steady {:.1}",
            db(around),
            db(hard),
            db(kink(&a[10_000..]).max(kink(&b[10_000..])))
        );
        assert!(
            around < 0.01 * hard,
            "{from:?} -> {to:?}: {around} vs {hard}"
        );
    }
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
    let on = SaturationParams {
        freq_hz: 200.0,
        ..params()
    };
    let moved = SaturationParams {
        drive: 60.0,
        ..params()
    };
    for (name, p, other) in [
        ("default", params(), params()),
        ("FREQ 200 Hz", on, on),
        ("DRIVE moving", params(), moved),
    ] {
        for factor in [1u32, 2, 4, 8, 16] {
            let mut sat = Saturation::new(FS, BLOCK);
            sat.set_oversampling(factor);
            sat.set_params(&p);
            let (mut l, mut r) = (x.clone(), x.clone());
            let start = std::time::Instant::now();
            for (i, (cl, cr)) in l.chunks_mut(BLOCK).zip(r.chunks_mut(BLOCK)).enumerate() {
                sat.set_params(if i % 2 == 0 { &p } else { &other });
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
