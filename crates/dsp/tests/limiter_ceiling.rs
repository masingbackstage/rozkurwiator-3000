//! Ceiling tests (PLAN.md "Tests", Ceiling row): limiter → TP safety → dither on a synthetic
//! corpus pushed 0–24 dB, across sample rates, lookahead, link, ceiling, true-peak mode and
//! dither mode.
//!
//! Pass:
//! - sample peak ≤ ceiling exactly (every case);
//! - with true peak on: BS.1770 true peak from our meter ≤ ceiling, and a near-exact
//!   reference (16x Kaiser, 64 taps per phase) ≤ ceiling;
//! - the `ebur128` crate's true peak ≤ ceiling + [`CRATE_TOLERANCE_DB`]. The crate's 4x
//!   interpolator is a 48-tap Hann-windowed sinc whose phases are not normalized: its
//!   half-sample phase has a DC gain of 1.0009, peaks at +0.11 dB in the passband and has an
//!   absolute coefficient sum of 1.86, so on wideband material it reads up to about 0.24 dB
//!   above the reference on the very same output (pink noise at 44.1 kHz; the run reports
//!   the largest such difference). Our own readings of that output stay under the ceiling;
//! - the TP safety clamp never fires.
//!
//! The default run covers every value of every axis with a rotating combination per signal
//! (fast enough for debug builds). `full_ceiling_matrix` (ignored; run with
//! `cargo test --release -p rozkurwiator-dsp --test limiter_ceiling -- --ignored`) runs the
//! full cross product on all cores.

mod limiter_support;

use std::sync::Mutex;

use limiter_support::*;
use rozkurwiator_dsp::DitherMode;

/// Allowance for the `ebur128` crate's own detector error, dB (see the module docs).
const CRATE_TOLERANCE_DB: f64 = 0.3;

#[derive(Debug, Clone, Copy)]
struct Case {
    sr: f32,
    signal: usize,
    push_db: f32,
    lookahead_ms: f32,
    link: f32,
    ceiling_db: f32,
    true_peak: bool,
    dither: DitherMode,
}

#[derive(Debug, Default)]
struct Worst {
    runs: usize,
    sample_over_db: Option<f64>,
    tp_over_db: Option<(f64, String)>,
    reference_over_db: Option<(f64, String)>,
    crate_over_db: Option<(f64, String)>,
    crate_error_db: Option<f64>,
    safety_gr_db: f32,
}

fn keep_max(slot: &mut Option<(f64, String)>, v: f64, label: &str) {
    if slot.as_ref().is_none_or(|(w, _)| v > *w) {
        *slot = Some((v, label.to_string()));
    }
}

fn run(case: Case, secs: f64, worst: &Mutex<Worst>) {
    let sig = corpus(case.signal, case.sr, secs);
    let gain = db_to_lin_f64(f64::from(case.push_db)) as f32;
    let mut l: Vec<f32> = sig.0.iter().map(|v| v * gain).collect();
    let mut r: Vec<f32> = sig.1.iter().map(|v| v * gain).collect();
    let params = Chain {
        ceiling_db: case.ceiling_db,
        lookahead_ms: case.lookahead_ms,
        link: case.link,
        true_peak: case.true_peak,
        dither: case.dither,
        ..Chain::default()
    };
    let out = run_chain(case.sr, &params, &mut l, &mut r);
    let ceiling = db_to_lin_f64(f64::from(case.ceiling_db));
    let label = format!("{} {:?}", CORPUS_NAMES[case.signal], case);

    assert_eq!(out.clamp_hits, 0, "TP safety clamp fired: {label}");
    let sp = sample_peak(&l).max(sample_peak(&r));
    assert!(
        sp <= ceiling,
        "sample peak {sp} over ceiling {ceiling}: {label}"
    );

    let mut tp_values = None;
    if case.true_peak {
        let tp = bs1770_tp(&l).max(bs1770_tp(&r));
        let reference = accurate_tp(&l).max(accurate_tp(&r));
        let tc = crate_tp(case.sr, &l, &r);
        assert!(
            tp <= ceiling,
            "BS.1770 TP {:+.4} dB over: {label}",
            db(tp / ceiling)
        );
        assert!(
            reference <= ceiling,
            "reference TP {:+.4} dB over: {label}",
            db(reference / ceiling)
        );
        assert!(
            db(tc / ceiling) <= CRATE_TOLERANCE_DB,
            "ebur128 TP {:+.4} dB over: {label}",
            db(tc / ceiling)
        );
        tp_values = Some((tp, reference, tc));
    }

    let mut w = worst.lock().unwrap();
    w.runs += 1;
    let so = db(sp / ceiling);
    w.sample_over_db = Some(w.sample_over_db.map_or(so, |v: f64| v.max(so)));
    w.safety_gr_db = w.safety_gr_db.max(out.safety_gr_db);
    if let Some((tp, reference, tc)) = tp_values {
        keep_max(&mut w.tp_over_db, db(tp / ceiling), &label);
        keep_max(&mut w.reference_over_db, db(reference / ceiling), &label);
        keep_max(&mut w.crate_over_db, db(tc / ceiling), &label);
        let e = db(tc / reference);
        w.crate_error_db = Some(w.crate_error_db.map_or(e, |v: f64| v.max(e)));
    }
}

fn report(name: &str, w: &Worst) {
    let show = |s: &Option<(f64, String)>| {
        s.as_ref()
            .map_or("-".to_string(), |(v, l)| format!("{v:+.4} dB ({l})"))
    };
    eprintln!("{name}: {} runs", w.runs);
    eprintln!(
        "  worst sample peak re ceiling: {:+.4} dB",
        w.sample_over_db.unwrap_or(f64::NAN)
    );
    eprintln!(
        "  worst BS.1770 TP (ours) re ceiling: {}",
        show(&w.tp_over_db)
    );
    eprintln!(
        "  worst 16x/64-tap reference TP re ceiling: {}",
        show(&w.reference_over_db)
    );
    eprintln!("  worst ebur128 TP re ceiling: {}", show(&w.crate_over_db));
    eprintln!(
        "  largest ebur128 reading above the reference on the same output: {:+.4} dB",
        w.crate_error_db.unwrap_or(f64::NAN)
    );
    eprintln!(
        "  largest TP-safety gain reduction: {:.4} dB",
        w.safety_gr_db
    );
}

const RATES: [f32; 3] = [44_100.0, 48_000.0, 96_000.0];
const PUSHES: [f32; 5] = [0.0, 6.0, 12.0, 18.0, 24.0];
const LOOKAHEADS: [f32; 3] = [0.5, 1.5, 5.0];
const LINKS: [f32; 3] = [0.0, 50.0, 100.0];
const CEILINGS: [f32; 2] = [0.0, -1.0];
const DITHERS: [DitherMode; 4] = [
    DitherMode::Off,
    DitherMode::Tpdf24,
    DitherMode::Tpdf16,
    DitherMode::Shaped16,
];

#[test]
fn ceiling_holds_on_corpus() {
    let worst = Mutex::new(Worst::default());
    let mut cases = Vec::new();
    let mut k = 0usize;
    for sr in RATES {
        for signal in 0..CORPUS_NAMES.len() {
            for true_peak in [true, false] {
                for push_db in PUSHES {
                    // Rotate the remaining axes so each value appears with every signal.
                    cases.push(Case {
                        sr,
                        signal,
                        push_db,
                        lookahead_ms: LOOKAHEADS[k % 3],
                        link: LINKS[(k / 3) % 3],
                        ceiling_db: CEILINGS[(k / 2) % 2],
                        true_peak,
                        dither: DITHERS[(k / 5) % 4],
                    });
                    k += 1;
                }
            }
        }
    }
    // Shorter signals in debug builds (CI runs the tests unoptimised); the full matrix below
    // runs 1.5 s per case in release.
    let secs = if cfg!(debug_assertions) { 0.25 } else { 0.6 };
    run_parallel(&cases, secs, &worst);
    report("ceiling (rotating)", &worst.into_inner().unwrap());
}

#[test]
#[ignore = "full cross product (12 960 runs); run in release"]
fn full_ceiling_matrix() {
    let worst = Mutex::new(Worst::default());
    let mut cases = Vec::new();
    for sr in RATES {
        for signal in 0..CORPUS_NAMES.len() {
            for push_db in PUSHES {
                for lookahead_ms in LOOKAHEADS {
                    for link in LINKS {
                        for ceiling_db in CEILINGS {
                            for true_peak in [true, false] {
                                for dither in DITHERS {
                                    cases.push(Case {
                                        sr,
                                        signal,
                                        push_db,
                                        lookahead_ms,
                                        link,
                                        ceiling_db,
                                        true_peak,
                                        dither,
                                    });
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    run_parallel(&cases, 1.5, &worst);
    report("ceiling (full matrix)", &worst.into_inner().unwrap());
}

fn run_parallel(cases: &[Case], secs: f64, worst: &Mutex<Worst>) {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let next = std::sync::atomic::AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&case) = cases.get(i) else { break };
                    run(case, secs, worst);
                }
            });
        }
    });
}

/// The main limiter alone, sample-peak mode: no sample ever exceeds the ceiling, and none
/// exceeds the limiter's own target (which sits 8 ulps under it) by more than `f32` rounding
/// of the final multiply.
#[test]
fn main_limiter_has_zero_sample_overshoot() {
    use rozkurwiator_dsp::limiter::{Limiter, LimiterParams};
    let mut worst = 0.0f64;
    for sr in RATES {
        for (signal, name) in CORPUS_NAMES.iter().enumerate() {
            for (i, lookahead_ms) in LOOKAHEADS.into_iter().enumerate() {
                let (l0, r0) = corpus(signal, sr, 0.6);
                let gain = db_to_lin_f64(6.0 + 9.0 * i as f64) as f32;
                let mut l: Vec<f32> = l0.iter().map(|v| v * gain).collect();
                let mut r: Vec<f32> = r0.iter().map(|v| v * gain).collect();
                let mut lim = Limiter::new(sr, 512);
                lim.set_params(&LimiterParams {
                    true_peak: false,
                    lookahead_ms,
                    link: 50.0 * i as f32,
                    ceiling_db: -0.3,
                    ..LimiterParams::default()
                });
                let target = f64::from(lim.target());
                let latency = lim.latency_samples();
                l.resize(l.len() + latency, 0.0);
                r.resize(r.len() + latency, 0.0);
                process_blocks(&mut l, &mut r, |a, b| lim.process(a, b));
                let peak = sample_peak(&l).max(sample_peak(&r));
                let ceiling = db_to_lin_f64(-0.3);
                assert!(peak <= ceiling, "{} {sr}: {peak} > {ceiling}", name);
                assert!(peak <= target * (1.0 + 4.0 * f64::from(f32::EPSILON)));
                worst = worst.max(peak / target);
            }
        }
    }
    eprintln!(
        "main limiter alone, sample mode: worst peak / target = {worst:.9} ({:+.7} dB)",
        db(worst)
    );
}
