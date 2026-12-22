//! Tonal balance of the Default preset (#28): loudness-matched, the chain must not make a
//! master brighter. The full table behind the choice of the default DETAIL:
//!
//! ```text
//! cargo test --release -p rozkurwiator-cli --test flatness -- --ignored --nocapture
//! ```

use rozkurwiator_cli::analyze::Analysis;
use rozkurwiator_cli::bands::{self, BAND_NAMES, BandChange};
use rozkurwiator_cli::corpus::{self, Signal};
use rozkurwiator_cli::render::{self, Rendered};
use rozkurwiator_dsp::{EngineParams, presets};

const SR: u32 = 48_000;
const FS: f32 = SR as f32;

/// The corpus files that behave like music (the others are test tones).
fn music(seconds: f64) -> Vec<Signal> {
    corpus::corpus(SR, seconds)
        .into_iter()
        .filter(|s| {
            ["kick_bass", "pink", "dnb", "vocal"]
                .iter()
                .any(|k| s.file_name.contains(k))
        })
        .collect()
}

/// A render at the Push that Learn found.
struct Matched {
    out: Rendered,
    push: f32,
    lufs: f64,
    /// Whether the target loudness is within reach.
    reached: bool,
}

/// Learns Push towards `target` and renders.
fn at_loudness(sig: &Signal, p: &EngineParams, target: f32) -> Matched {
    let r = render::learn(&sig.left, &sig.right, FS, p, target, 1024, false).expect("Learn");
    let p = EngineParams {
        push_db: r.push_db,
        ..*p
    };
    Matched {
        out: render::render(&sig.left, &sig.right, FS, &p, 1024, false),
        push: r.push_db,
        lufs: r.output_lufs,
        reached: r.reached,
    }
}

fn change(sig: &Signal, out: &Rendered) -> BandChange {
    let d = bands::compare(SR, [&sig.left, &sig.right], [&out.left, &out.right]).unwrap();
    assert_eq!(d.lag, 0, "{}: the render is aligned", sig.file_name);
    d
}

/// Level of everything above 2 kHz (mean of its three bands) relative to 0.5-2 kHz, dB.
fn brightness(d: &BandChange) -> f64 {
    d.re_mid()[2..].iter().sum::<f64>() / 3.0
}

/// How much the hits starting every `period` seconds from `first` lose, dB: level of the first
/// 12 ms against 90-200 ms after the onset, output minus input, averaged over the hits.
fn punch(sig: &Signal, out: &Rendered, first: f64, period: f64) -> f64 {
    let at = |s: f64| (s * f64::from(SR)) as usize;
    let ratio = |l: &[f32], r: &[f32], onset: usize| {
        let power = |a: usize, b: usize| {
            let sum: f64 = l[a..b]
                .iter()
                .chain(&r[a..b])
                .map(|v| f64::from(*v).powi(2))
                .sum();
            sum / (b - a) as f64
        };
        let hit = power(onset, onset + at(0.012));
        10.0 * (hit / power(onset + at(0.09), onset + at(0.2))).log10()
    };
    let (mut sum, mut count) = (0.0, 0);
    let mut t = first;
    while at(t + 0.2) < sig.left.len() {
        sum += ratio(&out.left, &out.right, at(t)) - ratio(&sig.left, &sig.right, at(t));
        count += 1;
        t += period;
    }
    sum / f64::from(count)
}

/// Mean change of the three bands above 2 kHz with input and output at the same RMS, dB.
fn highs(d: &BandChange) -> f64 {
    d.re_rms()[2..].iter().sum::<f64>() / 3.0
}

/// `p` without saturation and clipper.
fn limiter_only(p: &EngineParams) -> EngineParams {
    EngineParams {
        sat_on: false,
        clip_on: false,
        ..*p
    }
}

/// The factory presets at their targets, as they are and with other DETAIL values.
#[test]
#[ignore = "report: run in release"]
fn preset_report() {
    println!(
        "above 2 kHz at the same RMS, dB / relative to 0.5-2k, dB (Push; ! target not reached)"
    );
    for preset in presets::FACTORY {
        let own = preset.params();
        println!("{} at {} LUFS", preset.name, preset.target_lufs);
        for detail in [own.clip_detail, 100.0, 85.0, 50.0] {
            let p = EngineParams {
                clip_detail: detail,
                ..own
            };
            print!("  DETAIL {detail:>3}%");
            for sig in music(6.0) {
                let m = at_loudness(&sig, &p, preset.target_lufs);
                let d = change(&sig, &m.out);
                print!(
                    "  {} {:+.2} / {:+.2} ({:.1}{})",
                    &sig.file_name[..7],
                    highs(&d),
                    brightness(&d),
                    m.push,
                    if m.reached { "" } else { "!" }
                );
            }
            println!();
        }
    }
}

/// Every candidate DETAIL at the same loudness, with the limiter alone for reference (it never
/// gets that loud: rows marked `!` missed the target, so do not read them as matched): band
/// levels in both conventions of #28, punch per drum, and what the loudness costs.
#[test]
#[ignore = "report: run in release"]
fn detail_report() {
    let base = presets::find("Default").unwrap().params();
    let mut rows: Vec<(String, EngineParams)> = [100.0, 75.0, 50.0, 40.0, 35.0, 30.0, 25.0, 0.0]
        .map(|d| {
            let p = EngineParams {
                clip_detail: d,
                ..base
            };
            (format!("DETAIL {d}%"), p)
        })
        .to_vec();
    rows.push(("limiter only".into(), limiter_only(&base)));
    // Bar of 16 steps at 174 BPM: kicks on 0 and 10, snares on 4 and 12.
    let step = 60.0 / 174.0 / 4.0;
    for target in [-6.0f32, -4.0] {
        for sig in music(10.0) {
            println!("\n{} at {target} LUFS", sig.file_name);
            print!("{:<13}", "same RMS, dB");
            BAND_NAMES.iter().for_each(|n| print!(" {n:>8}"));
            print!("  | re 0.5-2k");
            BAND_NAMES.iter().for_each(|n| print!(" {n:>8}"));
            println!("  | bright |  kick  snare |   push   LUFS  clip GR  lim GR");
            for (name, p) in &rows {
                let m = at_loudness(&sig, p, target);
                let out = &m.out;
                let d = change(&sig, out);
                print!("{name:<13}");
                d.re_rms().iter().for_each(|v| print!(" {v:>+8.2}"));
                print!("  |          ");
                d.re_mid().iter().for_each(|v| print!(" {v:>+8.2}"));
                let (kick, snare) = if sig.file_name.contains("dnb") {
                    let hits = |a: f64, b: f64| {
                        let bar = 16.0 * step;
                        let of = |s: f64| punch(&sig, out, s * step, bar);
                        0.5 * (of(a) + of(b))
                    };
                    (hits(0.0, 10.0), hits(4.0, 12.0))
                } else if sig.file_name.contains("kick") {
                    (punch(&sig, out, 0.0, 0.5), f64::NAN)
                } else {
                    (f64::NAN, f64::NAN)
                };
                println!(
                    "  | {:>+6.2} | {kick:>+5.2}  {snare:>+5.2} | {:>6.2} {:>6.2}{}  {:>6.2}  {:>6.2}",
                    brightness(&d),
                    m.push,
                    m.lufs,
                    if m.reached { " " } else { "!" },
                    out.clip_gr_mean_db,
                    out.lim_gr_mean_db
                );
            }
        }
    }
}

/// The highs of the Default preset at -4 LUFS stay under a limit. The Push values are what
/// Learn finds for these signals (learning here takes minutes in a debug build); the loudness
/// check says when a DSP change makes them stale. Measured with DETAIL 35% / 50% / 100%, each
/// learned: kick + bass -1.39 / -0.69 / +0.90 dB, pink noise
/// +0.32 / +0.37 / +0.61 dB, drum loop +0.02 / +0.40 / +1.65 dB, so 100% fails on every file.
#[test]
fn default_is_not_bright() {
    let base = presets::find("Default").unwrap().params();
    for (key, push_db, limit) in [
        ("kick_bass", 13.54, -0.4),
        ("pink", 13.37, 0.45),
        ("dnb", 18.82, 0.6),
    ] {
        let sig = music(2.0)
            .into_iter()
            .find(|s| s.file_name.contains(key))
            .unwrap();
        let p = EngineParams { push_db, ..base };
        let out = render::render(&sig.left, &sig.right, FS, &p, 1024, false);
        let lufs = Analysis::measure(SR, &[&out.left, &out.right])
            .unwrap()
            .integrated;
        let highs = highs(&change(&sig, &out));
        println!("{key}: {highs:+.3} dB above 2 kHz at {lufs:.2} LUFS");
        assert!(
            (lufs + 4.0).abs() < 0.2,
            "{key}: {lufs:.2} LUFS, learn Push again"
        );
        assert!(highs < limit, "{key}: {highs:+.2} dB, limit {limit} dB");
    }
}
