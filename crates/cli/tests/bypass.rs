//! Module bypass and HARD LIMIT (#61): with every combination of bypassed modules (SAT, CLIP,
//! LIM each on or off), at any Push up to its maximum, the output never passes the ceiling.
//!
//! HARD LIMIT is the TP safety stage and the sample clamp after it, which cannot be bypassed.
//! Pass, with the same rules as `e2e::ceiling_holds_on_the_corpus`:
//! - sample peak ≤ ceiling, exactly;
//! - with TRUE PEAK on, BS.1770 true peak ≤ ceiling (+0.001 dB for the meter's rounding).
//!
//! Signals: the corpus plus white noise, a 10 kHz sine and an impulse train (single samples
//! every 100 ms, alternating sign, +6 dBFS before Push), each followed by 50 ms of silence so
//! the tail is measured too. The extra signals start at full level on their first sample. The quick test runs on every `cargo test`; the full matrix (three rates,
//! 1x/4x/8x and the offline 16x render, longer files):
//!
//! ```text
//! cargo test --release -p rozkurwiator-cli --test bypass -- --ignored --nocapture
//! ```

use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rozkurwiator_cli::analyze::Analysis;
use rozkurwiator_cli::corpus;
use rozkurwiator_cli::render;
use rozkurwiator_dsp::{EngineParams, Oversampling, presets};

/// The eight bypass combinations as (SAT, CLIP, LIM) on; all on first, all off last.
fn combinations() -> [(bool, bool, bool); 8] {
    std::array::from_fn(|k| (k & 1 == 0, k & 2 == 0, k & 4 == 0))
}

fn name((sat, clip, lim): (bool, bool, bool)) -> String {
    let on = |on: bool, s: &str| {
        if on {
            s.to_owned()
        } else {
            "-".repeat(s.len())
        }
    };
    format!("{} {} {}", on(sat, "SAT"), on(clip, "CLIP"), on(lim, "LIM"))
}

/// A test signal, stereo.
struct Signal {
    name: &'static str,
    left: Vec<f32>,
    right: Vec<f32>,
}

/// The seed of [`signals`]' white noise.
const NOISE_SEED: u64 = 0x2545_f491_4f6c_dd1d;

/// White noise from an LCG started at `seed`, uncorrelated channels, `peak` linear.
fn white_noise(len: usize, seed: u64, peak: f32) -> Signal {
    let mut state = seed;
    let mut noise = || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * peak
    };
    let (left, right): (Vec<f32>, Vec<f32>) = (0..len).map(|_| (noise(), noise())).unzip();
    Signal {
        name: "white_noise",
        left,
        right,
    }
}

/// The corpus and the extra signals, `seconds` long, with 50 ms of silence appended.
fn signals(sr: u32, seconds: f64) -> Vec<Signal> {
    let len = (seconds * f64::from(sr)) as usize;
    let mut out: Vec<Signal> = corpus::corpus(sr, seconds)
        .into_iter()
        .map(|s| Signal {
            name: s.file_name,
            left: s.left,
            right: s.right,
        })
        .collect();
    out.push(white_noise(len, NOISE_SEED, 0.5));
    let sine: Vec<f32> = (0..len)
        .map(|i| (std::f64::consts::TAU * 10_000.0 * i as f64 / f64::from(sr)).sin() as f32)
        .map(|v| 0.9 * v)
        .collect();
    out.push(Signal {
        name: "sine_10k",
        left: sine.clone(),
        right: sine,
    });
    let step = sr as usize / 10;
    let impulses: Vec<f32> = (0..len)
        .map(|i| match ((i + step / 2) % step, (i / step) % 2) {
            (0, 0) => 2.0,
            (0, _) => -2.0,
            _ => 0.0,
        })
        .collect();
    out.push(Signal {
        name: "impulses",
        left: impulses.clone(),
        right: impulses,
    });
    // The extra signals start at full level on their first sample, as after a host reset in
    // the middle of a song: the output starts from silence, too, and HARD LIMIT holds that
    // step (see `abrupt_start_holds_the_ceiling`).
    let pad = sr as usize / 20;
    for s in &mut out {
        s.left.resize(s.left.len() + pad, 0.0);
        s.right.resize(s.right.len() + pad, 0.0);
    }
    out
}

/// The worst result of one bypass combination.
#[derive(Debug, Clone, Copy)]
struct Row {
    /// Sample peak re the ceiling, dB.
    peak_db: f64,
    /// True peak re the ceiling with TRUE PEAK on, dB.
    tp_db: f64,
    /// Largest HARD LIMIT gain reduction, dB.
    safety_gr_db: f32,
}

/// One render: rate, oversampling (with the offline 16x render), Push, TRUE PEAK, combination
/// and signal.
#[derive(Debug, Clone, Copy)]
struct Job {
    sr: u32,
    os: Oversampling,
    offline16: bool,
    push_db: f32,
    true_peak: bool,
    combo: usize,
    signal: usize,
}

/// Renders every job on up to eight threads and returns, per combination, the worst sample
/// peak, true peak and HARD LIMIT reduction. Panics on any over.
fn sweep(rates: &[u32], os: &[(Oversampling, bool)], pushes: &[f32], seconds: f64) -> Vec<Row> {
    let ceiling_db = -0.1f32;
    let ceiling = 10f64.powf(f64::from(ceiling_db) / 20.0);
    let rows: Vec<Mutex<Row>> = (0..8)
        .map(|_| {
            Mutex::new(Row {
                peak_db: f64::NEG_INFINITY,
                tp_db: f64::NEG_INFINITY,
                safety_gr_db: 0.0,
            })
        })
        .collect();
    let failures = Mutex::new(Vec::<String>::new());
    for &sr in rates {
        let signals = signals(sr, seconds);
        let mut jobs = Vec::new();
        for &(os, offline16) in os {
            for &push_db in pushes {
                for true_peak in [true, false] {
                    for combo in 0..8 {
                        for signal in 0..signals.len() {
                            jobs.push(Job {
                                sr,
                                os,
                                offline16,
                                push_db,
                                true_peak,
                                combo,
                                signal,
                            });
                        }
                    }
                }
            }
        }
        let next = AtomicUsize::new(0);
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get().min(8));
        std::thread::scope(|s| {
            for _ in 0..threads {
                s.spawn(|| {
                    while let Some(job) = jobs.get(next.fetch_add(1, Ordering::Relaxed)) {
                        let (sat_on, clip_on, lim_on) = combinations()[job.combo];
                        let p = EngineParams {
                            push_db: job.push_db,
                            ceiling_db,
                            oversampling: job.os,
                            offline16: job.offline16,
                            true_peak: job.true_peak,
                            sat_on,
                            clip_on,
                            lim_on,
                            ..presets::find("Loud -4 LUFS").expect("Loud preset").params()
                        };
                        let sig = &signals[job.signal];
                        let out = render::render(
                            &sig.left,
                            &sig.right,
                            job.sr as f32,
                            &p,
                            512,
                            job.offline16,
                        );
                        let label = format!(
                            "{} {} {} {:?}{} push {} TP {}",
                            name(combinations()[job.combo]),
                            sig.name,
                            job.sr,
                            job.os,
                            if job.offline16 { " (16x render)" } else { "" },
                            job.push_db,
                            job.true_peak
                        );
                        let peak = out
                            .left
                            .iter()
                            .chain(&out.right)
                            .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
                        if peak > ceiling {
                            failures
                                .lock()
                                .unwrap()
                                .push(format!("sample peak {peak} > {ceiling}: {label}"));
                        }
                        let peak_db = 20.0 * (peak / ceiling).max(1e-30).log10();
                        let mut tp_db = f64::NEG_INFINITY;
                        if job.true_peak {
                            tp_db = Analysis::measure(job.sr, &[&out.left, &out.right])
                                .unwrap()
                                .true_peak()
                                - f64::from(ceiling_db);
                            if tp_db > 1e-3 {
                                failures
                                    .lock()
                                    .unwrap()
                                    .push(format!("true peak {tp_db:+.4} dB over: {label} clamps {} safety {:.2} lim {:.2} clip {:.2}", out.clamp_count, out.safety_gr_max_db, out.lim_gr_max_db, out.clip_gr_max_db));
                            }
                        }
                        let mut row = rows[job.combo].lock().unwrap();
                        row.peak_db = row.peak_db.max(peak_db);
                        row.tp_db = row.tp_db.max(tp_db);
                        row.safety_gr_db = row.safety_gr_db.max(out.safety_gr_max_db);
                    }
                });
            }
        });
    }
    let rows: Vec<Row> = rows.into_iter().map(|r| r.into_inner().unwrap()).collect();
    let failures = failures.into_inner().unwrap();
    assert!(
        failures.is_empty(),
        "{} overs:\n{}",
        failures.len(),
        failures.join("\n")
    );
    println!(
        "| modules on | sample peak re ceiling | true peak re ceiling (TP on) | HARD LIMIT GR max |"
    );
    println!("|---|---|---|---|");
    for (combo, row) in rows.iter().enumerate() {
        println!(
            "| {} | {:+.4} dB | {:+.4} dB | {:.1} dB |",
            name(combinations()[combo]),
            row.peak_db,
            row.tp_db,
            row.safety_gr_db
        );
    }
    rows
}

/// All eight combinations at Push 0, 14 and 24 dB, 48 kHz, 1x and 8x.
#[test]
fn ceiling_holds_with_every_bypass() {
    let rows = sweep(
        &[48_000],
        &[(Oversampling::X1, false), (Oversampling::X8, false)],
        &[0.0, 14.0, 24.0],
        0.5,
    );
    // With every module bypassed at Push max, HARD LIMIT alone holds the ceiling, and with
    // every module on it has (next to) nothing to do.
    assert!(rows[7].safety_gr_db > 20.0, "{:?}", rows[7]);
    assert!(rows[0].safety_gr_db < 1.0, "{:?}", rows[0]);
}

/// A signal at full level from its very first sample, as when playback starts in the middle
/// of a song after a host reset: the stages' filters ring ahead of that sample, but the output
/// starts from silence, and that step is a true peak HARD LIMIT has to hold, too. Full-level
/// white noise, eight seeds, 44.1 and 48 kHz, 4x and 8x, every combination, Push +24.
/// Without it the clipper alone read up to +0.43 dB over at 8x.
#[test]
fn abrupt_start_holds_the_ceiling() {
    let ceiling_db = -0.1f32;
    let ceiling = 10f64.powf(f64::from(ceiling_db) / 20.0);
    let mut failures = Vec::new();
    let mut worst = f64::NEG_INFINITY;
    for sr in [44_100u32, 48_000] {
        for os in [Oversampling::X4, Oversampling::X8] {
            for combo in combinations() {
                let (sat_on, clip_on, lim_on) = combo;
                let p = EngineParams {
                    push_db: 24.0,
                    ceiling_db,
                    oversampling: os,
                    true_peak: true,
                    sat_on,
                    clip_on,
                    lim_on,
                    ..presets::find("Loud -4 LUFS").expect("Loud preset").params()
                };
                for seed in 1..=8 {
                    let mut sig = white_noise(2048, seed, 1.0);
                    for ch in [&mut sig.left, &mut sig.right] {
                        ch.resize(ch.len() + 1024, 0.0);
                    }
                    let out = render::render(&sig.left, &sig.right, sr as f32, &p, 512, false);
                    let peak = out
                        .left
                        .iter()
                        .chain(&out.right)
                        .fold(0.0f64, |m, &v| m.max(f64::from(v).abs()));
                    let tp = Analysis::measure(sr, &[&out.left, &out.right])
                        .unwrap()
                        .true_peak()
                        - f64::from(ceiling_db);
                    worst = worst.max(tp);
                    if peak > ceiling || tp > 1e-3 {
                        failures.push(format!(
                            "{} {sr} {os:?} seed {seed}: true peak {tp:+.4} dB, sample peak {peak}",
                            name(combo)
                        ));
                    }
                }
            }
        }
    }
    println!("worst true peak {worst:+.4} dB re ceiling");
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// HARD LIMIT as the only limiter keeps a wider true-peak margin (0.1 dB instead of
/// 0.005 dB, `TP_SAFETY_ALONE_MARGIN_DB`): saturated white noise at Push +24 dB, 44.1 kHz,
/// clipper and limiter off. With the narrow margin it read +0.02 dBTP (BS.1770) at 4x; the
/// gain moves within the interpolation filter's span as fast as the 0.25 ms lookahead allows.
#[test]
fn hard_limit_alone_holds_true_peak() {
    let sr = 44_100;
    let mut sig = white_noise(sr as usize, NOISE_SEED, 0.5);
    let fade = sr as usize / 100;
    for ch in [&mut sig.left, &mut sig.right] {
        for (i, v) in ch.iter_mut().take(fade).enumerate() {
            *v *= i as f32 / fade as f32;
        }
        ch.resize(ch.len() + sr as usize / 20, 0.0);
    }
    let ceiling_db = -0.1f32;
    for os in [Oversampling::X4, Oversampling::X8] {
        let p = EngineParams {
            push_db: 24.0,
            ceiling_db,
            oversampling: os,
            true_peak: true,
            sat_on: true,
            clip_on: false,
            lim_on: false,
            ..presets::find("Loud -4 LUFS").expect("Loud preset").params()
        };
        let out = render::render(&sig.left, &sig.right, sr as f32, &p, 512, false);
        let tp = Analysis::measure(sr, &[&out.left, &out.right])
            .unwrap()
            .true_peak()
            - f64::from(ceiling_db);
        println!(
            "{os:?}: true peak {tp:+.4} dB re ceiling, HARD LIMIT {:.1} dB",
            out.safety_gr_max_db
        );
        assert!(out.safety_gr_max_db > 20.0, "{os:?}: HARD LIMIT idle");
        assert!(tp <= 1e-3, "{os:?}: true peak {tp:+.4} dB over the ceiling");
    }
}

#[test]
#[ignore = "heavy: run in release"]
fn ceiling_holds_with_every_bypass_full() {
    sweep(
        &[44_100, 48_000, 96_000],
        &[
            (Oversampling::X1, false),
            (Oversampling::X4, false),
            (Oversampling::X8, false),
            (Oversampling::X8, true),
        ],
        &[0.0, 14.0, 24.0],
        4.0,
    );
}

/// With every module bypassed and the signal under the ceiling, nothing touches it: the
/// output is the input times Push (HARD LIMIT has nothing to do), whatever the oversampling,
/// with saturation at full drive.
#[test]
fn bypassed_modules_pass_the_signal_through() {
    let sr = 48_000;
    let push_db = 3.0f32;
    let gain = 10f32.powf(push_db / 20.0);
    for sig in signals(sr, 1.0) {
        let peak = sig
            .left
            .iter()
            .chain(&sig.right)
            .fold(0.0f32, |m, v| m.max(v.abs()));
        if peak == 0.0 {
            continue;
        }
        // −12 dBFS sample peak before Push, −9 dBFS after: under the ceiling in true peak, too.
        let scale = 0.25 / peak;
        let l: Vec<f32> = sig.left.iter().map(|v| v * scale).collect();
        let r: Vec<f32> = sig.right.iter().map(|v| v * scale).collect();
        for os in [Oversampling::X1, Oversampling::X8] {
            let base = EngineParams {
                push_db,
                oversampling: os,
                sat_amount: 100.0,
                ..presets::find("Loud -4 LUFS").expect("Loud preset").params()
            };
            let p = EngineParams {
                sat_on: false,
                clip_on: false,
                lim_on: false,
                ..base
            };
            let off = render::render(&l, &r, sr as f32, &p, 512, false);
            let err = l
                .iter()
                .chain(&r)
                .zip(off.left.iter().chain(&off.right))
                .fold(0.0f32, |m, (x, y)| m.max((x * gain - y).abs()));
            assert!(err < 1e-5, "{} {os:?}: off by {err}", sig.name);
            assert_eq!(off.safety_gr_max_db.max(0.0), 0.0, "{} {os:?}", sig.name);
        }
    }
}
