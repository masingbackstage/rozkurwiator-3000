//! End-to-end tests of the whole chain on the synthetic corpus (PLAN.md "Tests").
//!
//! The heavy ones are `#[ignore]`d; run them in release and read the printed numbers:
//!
//! ```text
//! cargo test --release -p rozkurwiator-cli --test e2e -- --ignored --nocapture --test-threads 1
//! ```

use std::time::Instant;

use rozkurwiator_cli::analyze::Analysis;
use rozkurwiator_cli::corpus::{self, Signal};
use rozkurwiator_cli::render::{self, Rendered};
use rozkurwiator_dsp::presets;
use rozkurwiator_dsp::{DitherMode, Engine, EngineParams, Oversampling};

fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

fn rms_db(x: &[f32]) -> f64 {
    let e: f64 = x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len().max(1) as f64;
    10.0 * e.max(1e-300).log10()
}

/// Null depth of `a − b` relative to `b`, dB.
fn null_db(a: &[f32], b: &[f32]) -> f64 {
    let diff: Vec<f32> = a.iter().zip(b).map(|(x, y)| x - y).collect();
    rms_db(&diff) - rms_db(b)
}

/// The default settings at Push +14 dB: the default until #55, now the "Loud -4 LUFS"
/// preset. The tests were written for it.
fn default_params() -> EngineParams {
    presets::find("Loud -4 LUFS").expect("Loud preset").params()
}

fn os_name(os: Oversampling, offline16: bool) -> String {
    if offline16 {
        "16x render".to_owned()
    } else {
        format!("{:?}", os)
    }
}

fn scale(sig: &Signal, gain: f32) -> (Vec<f32>, Vec<f32>) {
    (
        sig.left.iter().map(|x| x * gain).collect(),
        sig.right.iter().map(|x| x * gain).collect(),
    )
}

/// Every corpus file at 44.1, 48 and 96 kHz, every oversampling setting (and the offline 16x
/// render), at Push +14 and +24 dB, without and with ATTACK (#45): the sample peak never exceeds the
/// ceiling, the BS.1770 true peak stays at or below it, the final clamp never fires.
#[test]
#[ignore = "heavy: run in release"]
fn ceiling_holds_on_the_corpus() {
    let ceiling_db = -0.1f32;
    let ceiling = db_to_lin(ceiling_db);
    let mut worst_tp = f64::NEG_INFINITY;
    let mut worst_sample = 0.0f32;
    let mut clamps = 0u64;
    println!(
        "{:>6} {:>10} {:>5} {:>6}  {:>9} {:>9} {:>6}  (worst over the corpus)",
        "rate", "OS", "push", "ATTACK", "peak dBFS", "TP dBTP", "clamp"
    );
    for sr in [44_100u32, 48_000, 96_000] {
        let signals = corpus::corpus(sr, 4.0);
        for (os, offline16) in [
            (Oversampling::X1, false),
            (Oversampling::X2, false),
            (Oversampling::X4, false),
            (Oversampling::X8, false),
            (Oversampling::X8, true),
        ] {
            // The old default DETAIL, 100%, is what saved projects use.
            let (push, detail) = (default_params().push_db, default_params().clip_detail);
            for (push, clip_detail, attack) in [
                (push, detail, 0.0),
                (24.0, detail, 0.0),
                (24.0, 100.0, 0.0),
                (push, detail, 50.0),
                (24.0, detail, 100.0),
            ] {
                let p = EngineParams {
                    clip_detail,
                    oversampling: os,
                    offline16,
                    push_db: push,
                    attack,
                    ceiling_db,
                    ..default_params()
                };
                let (mut row_peak, mut row_tp, mut row_clamps) = (0.0f32, f64::NEG_INFINITY, 0);
                for sig in &signals {
                    // 50 ms of silence after the file, so the output's tail is measured too
                    // (cut off mid-signal, the BS.1770 interpolator sees a step to zero
                    // that is not in the output).
                    let pad = sr as usize / 20;
                    let (mut l, mut r) = (sig.left.clone(), sig.right.clone());
                    l.resize(l.len() + pad, 0.0);
                    r.resize(r.len() + pad, 0.0);
                    let out = render::render(&l, &r, sr as f32, &p, 512, offline16);
                    let peak = out
                        .left
                        .iter()
                        .chain(&out.right)
                        .fold(0.0f32, |m, v| m.max(v.abs()));
                    let tp = Analysis::measure(sr, &[&out.left, &out.right])
                        .unwrap()
                        .true_peak();
                    assert!(
                        peak <= ceiling,
                        "{} {sr} {os:?} push {push}: sample peak {peak} > {ceiling}",
                        sig.file_name
                    );
                    assert!(
                        tp <= f64::from(ceiling_db) + 1e-3,
                        "{} {sr} {os:?} push {push}: true peak {tp:.4} dBTP",
                        sig.file_name
                    );
                    row_peak = row_peak.max(peak);
                    row_tp = row_tp.max(tp);
                    row_clamps += out.clamp_count;
                }
                println!(
                    "{sr:>6} {:>10} {push:>5.1} {attack:>6.0}  {:>9.4} {:>9.4} {:>6}",
                    os_name(os, offline16),
                    20.0 * row_peak.log10(),
                    row_tp,
                    row_clamps
                );
                worst_sample = worst_sample.max(row_peak);
                worst_tp = worst_tp.max(row_tp);
                clamps += row_clamps;
            }
        }
    }
    println!(
        "worst: sample peak {:.4} dBFS, true peak {worst_tp:.4} dBTP, clamps {clamps} (ceiling {ceiling_db} dB)",
        20.0 * worst_sample.log10()
    );
    assert_eq!(clamps, 0, "the safety clamp fired");
}

/// Learn towards −4 LUFS with the default settings on every corpus file (48 kHz, real-time
/// engine). The drum-and-bass loop and pink noise must land within ±0.3 LU; the others are
/// reported (pure tones and the sweep cannot be made that loud inside the ceiling).
#[test]
#[ignore = "heavy: run in release"]
fn learn_reaches_the_target() {
    let sr = 48_000u32;
    let target = -4.0f32;
    println!(
        "{:<24} {:>8} {:>6} {:>9} {:>9} {:>8} {:>8} {:>8} {:>8} {:>8}",
        "file",
        "push dB",
        "steps",
        "in LUFS",
        "out LUFS",
        "TP dBTP",
        "clip GR",
        "lim GR",
        "clip avg",
        "lim avg"
    );
    for sig in corpus::corpus(sr, 10.0) {
        let p = default_params();
        let before = Analysis::measure(sr, &[&sig.left, &sig.right]).unwrap();
        let learned = render::learn(&sig.left, &sig.right, sr as f32, &p, target, 1024, false);
        let Ok(learned) = learned else {
            println!("{:<24} no signal", sig.file_name);
            continue;
        };
        let p = EngineParams {
            push_db: learned.push_db,
            ..p
        };
        let out = render::render(&sig.left, &sig.right, sr as f32, &p, 1024, false);
        let after = Analysis::measure(sr, &[&out.left, &out.right]).unwrap();
        println!(
            "{:<24} {:>8.2} {:>6} {:>9.2} {:>9.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>8.2}{}",
            sig.file_name,
            learned.push_db,
            learned.steps,
            before.integrated,
            after.integrated,
            after.true_peak(),
            out.clip_gr_max_db,
            out.lim_gr_max_db,
            out.clip_gr_mean_db,
            out.lim_gr_mean_db,
            if learned.reached {
                ""
            } else {
                "  (not reached)"
            }
        );
        if sig.file_name.contains("dnb") || sig.file_name.contains("pink") {
            assert!(
                (after.integrated - f64::from(target)).abs() <= 0.3,
                "{}: {:.2} LUFS",
                sig.file_name,
                after.integrated
            );
        }
    }
}

/// BALANCE (#15): with the default settings, the limiter's share of the work grows with Push.
/// On the drum-and-bass loop the limiter's mean gain reduction rises at every step from
/// Push 6 to 24 dB (and the clipper's too), and the ceiling holds.
#[test]
fn limiter_gain_reduction_grows_with_push() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 2.0);
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    let mut last: Option<(f32, f32)> = None;
    for push_db in [6.0, 9.0, 12.0, 15.0, 18.0, 21.0, 24.0] {
        let p = EngineParams {
            push_db,
            ..default_params()
        };
        let out = render::render(&dnb.left, &dnb.right, sr as f32, &p, 1024, false);
        let tp = Analysis::measure(sr, &[&out.left, &out.right])
            .unwrap()
            .true_peak();
        println!(
            "push {push_db:>4.1} dB: clip GR mean {:.2} max {:.2}, lim GR mean {:.2} max {:.2}, TP {tp:.2} dBTP",
            out.clip_gr_mean_db, out.clip_gr_max_db, out.lim_gr_mean_db, out.lim_gr_max_db
        );
        assert!(
            tp <= f64::from(p.ceiling_db) + 0.05,
            "ceiling: {tp:.2} dBTP"
        );
        if let Some((clip, lim)) = last {
            assert!(
                out.lim_gr_mean_db > lim + 0.02,
                "limiter GR did not grow at push {push_db}: {lim:.2} -> {:.2}",
                out.lim_gr_mean_db
            );
            assert!(
                out.clip_gr_mean_db > clip,
                "clipper GR did not grow at push {push_db}"
            );
        }
        last = Some((out.clip_gr_mean_db, out.lim_gr_mean_db));
    }
}

/// BALANCE feels linear (#29): on pink noise at Push +14 dB, 50% splits the mean gain
/// reduction evenly between clipper and limiter (within 1 dB), and every 10% of the travel
/// moves both at Push 14 and 24 dB. At Push 6 pink noise barely reaches the threshold, so the
/// drum loop shows there that the clipper moves.
#[test]
fn balance_splits_evenly_and_has_no_dead_zone() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 3.0);
    let pink = signals
        .iter()
        .find(|s| s.file_name.contains("pink"))
        .unwrap();
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    for (sig, push_db) in [(dnb, 6.0), (pink, 14.0), (pink, 24.0)] {
        let mut last: Option<(f32, f32)> = None;
        for step in (0..=10).rev() {
            let balance = 10.0 * step as f32;
            let p = EngineParams {
                push_db,
                balance,
                oversampling: Oversampling::X2,
                ..default_params()
            };
            let out = render::render(&sig.left, &sig.right, sr as f32, &p, 1024, false);
            let (clip, lim) = (out.clip_gr_mean_db, out.lim_gr_mean_db);
            println!(
                "push {push_db:>4.1} dB, BALANCE {balance:>3.0}%: clip {clip:.2} / lim {lim:.2} dB"
            );
            assert_eq!(out.clamp_count, 0);
            if push_db == 14.0 && balance == 50.0 {
                assert!((clip - lim).abs() < 1.0, "50%: {clip:.2} / {lim:.2} dB");
            }
            if let Some((c, l)) = last {
                let least = if push_db == 6.0 { 0.0 } else { 0.05 };
                assert!(
                    lim > l + least && clip + least < c,
                    "dead at push {push_db}, {balance}%: {c:.3}/{l:.3} -> {clip:.3}/{lim:.3}"
                );
            }
            last = Some((clip, lim));
        }
    }
}

/// With nothing to do (levels well under the ceiling), the chain is the delayed input:
/// saturation off, or on at drive 0 / mix 0, nulls deeply; saturation on at its default drive
/// is reported for reference.
#[test]
fn transparency_below_the_ceiling() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 2.0);
    let vocal = signals
        .iter()
        .find(|s| s.file_name.contains("vocal"))
        .unwrap();
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    let cases = [
        ("sat off", false, 30.0, 100.0),
        ("sat on, drive 0", true, 0.0, 100.0),
        ("sat on, mix 0", true, 30.0, 0.0),
        ("sat on, drive 30 (default)", true, 30.0, 100.0),
    ];
    for sig in [vocal, dnb] {
        // −20 dBFS peak: the clipper and limiter never engage.
        let peak = sig
            .left
            .iter()
            .chain(&sig.right)
            .fold(0.0f32, |m, v| m.max(v.abs()));
        let (l, r) = scale(sig, db_to_lin(-20.0) / peak);
        for (name, sat_on, drive, mix) in cases {
            let p = EngineParams {
                push_db: 0.0,
                ceiling_db: 0.0,
                sat_on,
                sat_amount: drive,
                sat_mix: mix,
                ..default_params()
            };
            let out = render::render(&l, &r, sr as f32, &p, 512, false);
            let null = null_db(&out.left, &l).max(null_db(&out.right, &r));
            println!(
                "{:<24} {name:<28} null {null:>8.1} dB  clip GR {:.3}  lim GR {:.3}",
                sig.file_name, out.clip_gr_max_db, out.lim_gr_max_db
            );
            if !sat_on || drive == 0.0 || mix == 0.0 {
                assert!(null < -100.0, "{name}: null only {null:.1} dB");
            }
        }
    }
}

/// The idle chain is a pure delay: with saturation off and the hardest knee (SHAPE 100%,
/// exactly linear up to 4.3 dB under the clip threshold), a signal well under the ceiling
/// comes out bit-identical at every oversampling factor and with every stage switched on. (At
/// softer SHAPE the knee is never exactly linear: see `transparency_below_the_ceiling`.)
#[test]
fn idle_chain_is_a_pure_delay() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 1.0);
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    let (l, r) = scale(dnb, db_to_lin(-20.0));
    for os in [
        Oversampling::X1,
        Oversampling::X2,
        Oversampling::X4,
        Oversampling::X8,
    ] {
        let p = EngineParams {
            push_db: 0.0,
            ceiling_db: 0.0,
            sat_on: false,
            clip_shape: 100.0,
            oversampling: os,
            ..default_params()
        };
        let out = render::render(&l, &r, sr as f32, &p, 512, false);
        assert_eq!(out.left, l, "{os:?}");
        assert_eq!(out.right, r, "{os:?}");
    }
}

/// A new instance adds no gain (#55): at the default settings a drum loop peaking at −6 dBFS
/// leaves at the level it came in. The default saturation and SHAPE knee still colour it a
/// little (about −53 dB), so it is not bit-exact; with DRIVE 0, SHAPE 100% and the ceiling at
/// 0 dBFS it is the input, bit for bit.
#[test]
fn defaults_add_no_gain() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 1.0);
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    let peak = dnb
        .left
        .iter()
        .chain(&dnb.right)
        .fold(0.0f32, |m, v| m.max(v.abs()));
    let (l, r) = scale(dnb, db_to_lin(-6.0) / peak);
    let p = EngineParams::default();
    assert_eq!(p.push_db, 0.0);
    let out = render::render(&l, &r, sr as f32, &p, 512, false);
    for (y, x) in [(&out.left, &l), (&out.right, &r)] {
        let level = rms_db(y) - rms_db(x);
        assert!(level.abs() < 0.01, "level {level} dB");
        assert!(null_db(y, x) < -40.0, "null {} dB", null_db(y, x));
    }
    let exact = EngineParams {
        sat_amount: 0.0,
        clip_shape: 100.0,
        ceiling_db: 0.0,
        ..p
    };
    let out = render::render(&l, &r, sr as f32, &exact, 512, false);
    assert_eq!(out.left, l);
    assert_eq!(out.right, r);
}

/// Delta is the wet signal minus Push times the aligned dry signal, to rounding, where TP
/// safety does nothing (delta is tapped before it, #8; here it never engages); bypass is the
/// delayed input, exactly.
#[test]
fn delta_nulls_and_bypass_is_the_delayed_input() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 2.0);
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    for os in [Oversampling::X1, Oversampling::X8] {
        let wet_p = EngineParams {
            oversampling: os,
            dither: DitherMode::Off,
            out_trim_db: 0.0,
            ..default_params()
        };
        let wet = render::render(&dnb.left, &dnb.right, sr as f32, &wet_p, 256, false);
        let delta = render::render(
            &dnb.left,
            &dnb.right,
            sr as f32,
            &EngineParams {
                delta: true,
                ..wet_p
            },
            256,
            false,
        );
        let push = db_to_lin(wet_p.push_db);
        let rebuilt: Vec<f32> = delta
            .left
            .iter()
            .zip(&dnb.left)
            .map(|(d, x)| d + push * x)
            .collect();
        let null = null_db(&rebuilt, &wet.left);
        println!("{os:?}: delta + Push·dry vs wet: {null:.1} dB");
        assert!(null < -120.0, "{os:?}: delta null {null:.1} dB");

        let bypass = render::render(
            &dnb.left,
            &dnb.right,
            sr as f32,
            &EngineParams {
                bypass: true,
                ..wet_p
            },
            256,
            false,
        );
        assert_eq!(bypass.left, dnb.left, "{os:?}: bypass left");
        assert_eq!(bypass.right, dnb.right, "{os:?}: bypass right");
    }
}

/// The output of an impulse peaks exactly at the reported latency, for any settings.
#[test]
fn latency_is_constant() {
    for sr in [44_100.0f32, 48_000.0, 96_000.0] {
        let base = EngineParams {
            push_db: 0.0,
            ceiling_db: 0.0,
            ..default_params()
        };
        let settings = [
            base,
            EngineParams {
                oversampling: Oversampling::X1,
                ..base
            },
            EngineParams {
                oversampling: Oversampling::X2,
                lim_lookahead_ms: 0.5,
                ..base
            },
            EngineParams {
                oversampling: Oversampling::X4,
                lim_lookahead_ms: 5.0,
                clip_mode: rozkurwiator_dsp::ClipMode::Transparent,
                ..base
            },
            EngineParams {
                attack: 100.0,
                ..base
            },
            EngineParams {
                sat_on: false,
                clip_on: false,
                lim_on: false,
                ..base
            },
            EngineParams {
                true_peak: false,
                clip_detail: 0.0,
                ..base
            },
        ];
        for offline in [false, true] {
            let latency = Engine::latency_at(sr) as usize;
            for p in &settings {
                let mut e = Engine::new();
                e.prepare(sr, 512, offline);
                assert_eq!(e.latency_samples() as usize, latency);
                let n = latency + 2048;
                let mut l = vec![0.0f32; n];
                l[100] = 0.25;
                let mut r = l.clone();
                for (a, b) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
                    e.process(a, b, p);
                }
                let argmax = l
                    .iter()
                    .enumerate()
                    .fold(
                        (0, 0.0f32),
                        |(i, m), (j, &v)| {
                            if v.abs() > m { (j, v.abs()) } else { (i, m) }
                        },
                    )
                    .0;
                assert_eq!(argmax, 100 + latency, "{sr} offline {offline}: {p:?}");
            }
        }
    }
}

/// Switching oversampling while the clipper and limiter work is click-free: the output's
/// first and second differences (a step or a kink is a click) never exceed what steady
/// renders at the factors involved produce by more than a few percent, and the ceiling holds.
#[test]
fn oversampling_switch_is_click_free() {
    let sr = 48_000.0f32;
    let n = 48_000;
    // A 220 Hz tone pushed 12 dB into the clipper, plus quiet highs for the ride.
    let x: Vec<f32> = (0..n)
        .map(|i| {
            let t = i as f32 / sr;
            0.5 * (std::f32::consts::TAU * 220.0 * t).sin()
                + 0.02 * (std::f32::consts::TAU * 5100.0 * t).sin()
        })
        .collect();
    let p = |os| EngineParams {
        push_db: 12.0,
        oversampling: os,
        ..default_params()
    };
    let max_step = |y: &[f32]| y.windows(2).fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()));
    let max_kink = |y: &[f32]| {
        y.windows(3)
            .fold(0.0f32, |m, w| m.max((w[2] - 2.0 * w[1] + w[0]).abs()))
    };
    let steady = |os| {
        let out = render::render(&x, &x, sr, &p(os), 256, false);
        (max_step(&out.left[4800..]), max_kink(&out.left[4800..]))
    };
    let factors = [
        Oversampling::X1,
        Oversampling::X8,
        Oversampling::X2,
        Oversampling::X4,
        Oversampling::X1,
    ];
    let (bound, kink_bound) = factors
        .iter()
        .map(|&f| steady(f))
        .fold((0.0f32, 0.0f32), |(a, b), (s, k)| (a.max(s), b.max(k)));

    let mut e = Engine::new();
    e.prepare(sr, 256, false);
    let lat = e.latency_samples() as usize;
    let mut l = x.clone();
    l.resize(n + lat, 0.0);
    let mut r = l.clone();
    for (k, (a, b)) in l.chunks_mut(256).zip(r.chunks_mut(256)).enumerate() {
        // A new factor every 0.1 s, after a settled start.
        let f = factors[(k * 256 / 4800).saturating_sub(1).min(factors.len() - 1)];
        e.process(a, b, &p(f));
    }
    let y = &l[lat + 4800..];
    let step = max_step(y);
    let kink = max_kink(y);
    let peak = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    println!(
        "max step: switching {step:.4}, steady worst {bound:.4}; max 2nd difference: switching \
         {kink:.4}, steady worst {kink_bound:.4}; peak {peak:.4}"
    );
    assert!(step <= bound * 1.05, "click: step {step} vs steady {bound}");
    assert!(
        kink <= kink_bound * 1.05,
        "click: kink {kink} vs steady {kink_bound}"
    );
    assert!(peak <= db_to_lin(default_params().ceiling_db));
    assert_eq!(e.meter().clamp_count, 0);
}

/// Real-time factor of the whole chain at each oversampling setting on the drum-and-bass
/// loop, at the Push Learn picks for −4 LUFS.
#[test]
#[ignore = "timing: run in release"]
fn realtime_factor() {
    let sr = 48_000u32;
    let signals = corpus::corpus(sr, 10.0);
    let dnb = signals
        .iter()
        .find(|s| s.file_name.contains("dnb"))
        .unwrap();
    let push = render::learn(
        &dnb.left,
        &dnb.right,
        sr as f32,
        &default_params(),
        -4.0,
        512,
        false,
    )
    .map(|r| r.push_db)
    .unwrap_or(14.0);
    for os in [
        Oversampling::X1,
        Oversampling::X2,
        Oversampling::X4,
        Oversampling::X8,
    ] {
        let p = EngineParams {
            oversampling: os,
            push_db: push,
            ..default_params()
        };
        let mut e = Engine::new();
        e.prepare(sr as f32, 512, false);
        let t = Instant::now();
        let out: Rendered = render::render_with(&mut e, &dnb.left, &dnb.right, &p, 512);
        let elapsed = t.elapsed().as_secs_f64();
        std::hint::black_box(&out.left);
        println!(
            "{os:?}: {:.1}x real time (push {push:.2} dB)",
            10.0 / elapsed
        );
    }
}
