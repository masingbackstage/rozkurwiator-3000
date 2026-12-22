//! ATTACK on drums (#45, #46): punch and floor-tom distortion at equal loudness, on dry drums and
//! in a mix.
//!
//! Synthetic kits play kick, snare and floor toms, alone and over sustained beds. Push is
//! matched so that every setting reaches −6.3 LUFS, because more Push always costs punch.
//! Measured are:
//!
//! - **Punch**, dB: the level of a hit's first 12 ms against its tail (90 to 200 ms), output
//!   minus input. Less negative is better. Also printed: the mean over three other windows, to
//!   show that a gain is not an artefact of this one.
//! - **Tom distortion**, dB: the energy above 350 Hz relative to that below, for the toms alone
//!   at the Push the whole mix needed.
//!
//! Kit A is tuned to give the numbers in the issues at the settings listed there. ATTACK was
//! developed on kits A and B without a bed and with the first three beds. Kit C and the bed
//! `GROOVE` were held out: they were first measured when the design was finished; only
//! the overall depth (3.0 to 3.2 dB, because of kit A) and the hit threshold (4 to 6 dB, because
//! held chords set off the ride) were changed after that.

use std::f64::consts::{PI, TAU};

use rozkurwiator_cli::render;
use rozkurwiator_dsp::learn::integrated_lufs;
use rozkurwiator_dsp::{EngineParams, Oversampling};

const SR: f64 = 48_000.0;
const TARGET_LUFS: f32 = -6.3;
const HITS: usize = 16;

#[derive(Clone, Copy, PartialEq)]
enum Hit {
    Kick,
    Snare,
    Tom(f64),
}

const PATTERN: [Hit; 8] = [
    Hit::Kick,
    Hit::Snare,
    Hit::Kick,
    Hit::Tom(100.0),
    Hit::Kick,
    Hit::Snare,
    Hit::Tom(100.0),
    Hit::Tom(80.0),
];

/// Decays in seconds, levels linear.
struct Kit {
    name: &'static str,
    step_ms: f64,
    kick: (f64, f64),
    /// Level, share and decay of the slow part of the noise.
    snare: (f64, f64, f64),
    /// Decay, depth and time of the pitch drop.
    tom: (f64, f64, f64),
}

const KIT_A: Kit = Kit {
    name: "A",
    step_ms: 334.0,
    kick: (0.5, 0.07),
    snare: (0.5, 0.27, 0.24),
    tom: (0.245, 1.07, 0.024),
};

const KIT_B: Kit = Kit {
    name: "B",
    step_ms: 270.0,
    kick: (0.65, 0.25),
    snare: (0.48, 0.4, 0.12),
    tom: (0.13, 1.3, 0.025),
};

const KIT_C: Kit = Kit {
    name: "C",
    step_ms: 230.0,
    kick: (0.7, 0.13),
    snare: (0.6, 0.15, 0.3),
    tom: (0.35, 0.6, 0.04),
};

/// What sustains under the drums.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Bed {
    Dry,
    /// 55 Hz with two harmonics.
    Bass,
    /// A detuned four-note chord.
    Pad,
    PadBass,
    /// A moving sub (37 to 49 Hz), chords with vibrato and noise.
    Groove,
}

const BEDS: [Bed; 5] = [Bed::Dry, Bed::Bass, Bed::Pad, Bed::PadBass, Bed::Groove];

fn harmonics(t: f64, hz: f64, levels: &[f64]) -> f64 {
    let partial = |(i, a): (usize, &f64)| a * (TAU * hz * (i + 1) as f64 * t).sin();
    levels.iter().enumerate().map(partial).sum()
}

impl Bed {
    fn render(self, n: usize) -> Vec<f64> {
        let mut noise = Noise(3);
        let mut wave = |level: f64, f: &mut dyn FnMut(f64, &mut Noise) -> f64| {
            let x: Vec<f64> = (0..n).map(|i| f(i as f64 / SR, &mut noise)).collect();
            let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
            x.iter().map(|v| v * level / peak).collect::<Vec<_>>()
        };
        let mut bass = |t: f64, _: &mut Noise| harmonics(t, 55.0, &[1.0, 0.35, 0.15]);
        let mut pad = |t: f64, _: &mut Noise| {
            let note = |hz: f64| harmonics(t, hz, &[1.0, 0.5, 0.3, 0.2, 0.1]);
            let chord = [220.0, 277.2, 329.6, 440.7];
            chord.iter().map(|&hz| note(hz) + note(hz * 1.004)).sum()
        };
        let mut groove = |t: f64, noise: &mut Noise| {
            let sub = [41.2, 49.0, 36.7, 41.2][(t / 0.92) as usize % 4];
            let vibrato = 1.0 + 0.4 * (TAU * 5.0 * t).sin();
            let note = |hz: f64| harmonics(t, hz, &[1.0, 0.6, 0.4, 0.3, 0.2]);
            harmonics(t, sub, &[1.0, 0.5, 0.1])
                + 0.3 * vibrato * (note(330.0) + note(392.0))
                + 0.15 * noise.next()
        };
        match self {
            Bed::Dry => vec![0.0; n],
            Bed::Bass => wave(0.3, &mut bass),
            Bed::Pad => wave(0.3, &mut pad),
            Bed::PadBass => {
                let pad = wave(0.3, &mut pad);
                let bass = wave(0.3, &mut bass);
                pad.iter().zip(bass).map(|(a, b)| a + b).collect()
            }
            Bed::Groove => wave(0.4, &mut groove),
        }
    }
}

/// White noise in ±1 (a fixed LCG, so every run measures the same drums).
struct Noise(u64);

impl Noise {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f64) / f64::from(1u32 << 30) - 1.0
    }
}

fn samples(ms: f64) -> usize {
    (ms * SR / 1000.0) as usize
}

fn add_hit(out: &mut [f64], hit: Hit, kit: &Kit, noise: &mut Noise) {
    let mut phase = 0.0;
    let mut last = 0.0;
    let mut high = 0.0;
    let ms = match hit {
        Hit::Kick => 450.0,
        Hit::Snare => 350.0,
        Hit::Tom(_) => 600.0,
    };
    for (i, out) in out.iter_mut().take(samples(ms)).enumerate() {
        let t = i as f64 / SR;
        let decay = |tau: f64| (-t / tau).exp();
        *out += match hit {
            Hit::Kick => {
                let (level, tau) = kit.kick;
                phase += TAU * (50.0 + 130.0 * decay(0.028)) / SR;
                let click = 0.3 * noise.next() * (1.0 - t / 0.003).max(0.0);
                level * (phase.sin() * decay(tau) + click)
            }
            Hit::Snare => {
                let (level, slow, tau) = kit.snare;
                let n = noise.next();
                high = 0.6 * high + n - last;
                last = n;
                let body = 0.7 * (TAU * 190.0 * t).sin() * decay(0.05);
                let wires = 0.5 * high * ((1.0 - slow) * decay(0.03) + slow * decay(tau));
                level * (body + wires)
            }
            Hit::Tom(hz) => {
                let (tau, drop, drop_tau) = kit.tom;
                phase += TAU * hz * (1.0 + drop * decay(drop_tau)) / SR;
                0.8 * phase.sin() * (1.0 - decay(0.0015)) * decay(tau)
            }
        };
    }
}

/// The kit's pattern over a bed.
fn play(kit: &Kit, bed: Bed) -> (Vec<f32>, Vec<(Hit, usize)>) {
    play_hits(kit, bed, |_| true)
}

/// The kit's toms alone.
fn play_toms(kit: &Kit) -> Vec<f32> {
    play_hits(kit, Bed::Dry, |h| matches!(h, Hit::Tom(_))).0
}

fn play_hits(kit: &Kit, bed: Bed, plays: fn(Hit) -> bool) -> (Vec<f32>, Vec<(Hit, usize)>) {
    let step = samples(kit.step_ms);
    let mut x = bed.render((HITS + 3) * step);
    let mut noise = Noise(7);
    let mut hits = Vec::new();
    for i in 0..HITS {
        let (hit, start) = (PATTERN[i % PATTERN.len()], samples(50.0) + i * step);
        if plays(hit) {
            add_hit(&mut x[start..], hit, kit, &mut noise);
            hits.push((hit, start));
        }
    }
    (x.iter().map(|&v| v as f32).collect(), hits)
}

fn power(x: &[f32]) -> f64 {
    x.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / x.len() as f64
}

/// Window of a punch reading, ms: length of the hit, start and end of the tail.
type Window = [f64; 3];
const WINDOW: Window = [12.0, 90.0, 200.0];
const OTHER_WINDOWS: [Window; 3] = [
    [20.0, 60.0, 160.0],
    [12.0, 120.0, 250.0],
    [30.0, 100.0, 300.0],
];

/// Mean punch change of kicks, snares and toms, dB.
fn punch(x: &[f32], y: &[f32], hits: &[(Hit, usize)], [hit, from, to]: Window) -> [f64; 3] {
    let ratio = |x: &[f32], s: usize| {
        let tail = &x[s + samples(from)..s + samples(to)];
        10.0 * (power(&x[s..s + samples(hit)]) / power(tail)).log10()
    };
    let mean = |is: fn(Hit) -> bool| {
        let d: Vec<f64> = hits
            .iter()
            .filter(|h| is(h.0))
            .map(|h| ratio(y, h.1) - ratio(x, h.1))
            .collect();
        d.iter().sum::<f64>() / d.len() as f64
    };
    [
        mean(|h| h == Hit::Kick),
        mean(|h| h == Hit::Snare),
        mean(|h| matches!(h, Hit::Tom(_))),
    ]
}

/// Energy above 350 Hz relative to that below, dB (8th-order Butterworth split).
fn distortion(x: &[f32]) -> f64 {
    let split = |high: bool| {
        let mut x: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
        let g = (PI * 350.0 / SR).tan();
        for q in [0.509_8, 0.601_3, 0.9, 2.562_9] {
            let k = 1.0 / q;
            let a = 1.0 / (1.0 + g * (g + k));
            let mut s = [0.0; 2];
            for x in &mut x {
                let v3 = *x - s[1];
                let v1 = a * (s[0] + g * v3);
                let v2 = s[1] + g * v1;
                s = [2.0 * v1 - s[0], 2.0 * v2 - s[1]];
                *x = if high { *x - k * v1 - v2 } else { v2 };
            }
        }
        x.iter().map(|x| x * x).sum::<f64>()
    };
    10.0 * (split(true) / split(false)).log10()
}

#[derive(Debug, Clone, Copy)]
struct Reading {
    push: f32,
    /// Kick, snare, toms.
    punch: [f64; 3],
    other_windows: [f64; 3],
    tom_distortion: f64,
}

/// Measures `p` with Push set for [`TARGET_LUFS`].
fn measure(kit: &Kit, bed: Bed, p: EngineParams) -> Reading {
    let (x, hits) = play(kit, bed);
    let render = |x: &[f32], push_db: f32| {
        let p = EngineParams { push_db, ..p };
        let out = render::render(x, x, SR as f32, &p, 1024, false);
        assert_eq!(out.clamp_count, 0);
        out
    };
    // Bisection: loudness rises with Push (`more_push_is_louder`).
    let (mut lo, mut hi) = (0.0f32, 24.0);
    let (push, out) = loop {
        let push = 0.5 * (lo + hi);
        let out = render(&x, push);
        let error = integrated_lufs(&out.left, &out.right, SR as f32) as f32 - TARGET_LUFS;
        if error.abs() < 0.01 {
            break (push, out);
        }
        assert!(hi - lo > 1e-3, "{} {bed:?}: {error} LU off", kit.name);
        *if error > 0.0 { &mut hi } else { &mut lo } = push;
    };
    let other = OTHER_WINDOWS.map(|w| punch(&x, &out.left, &hits, w));
    Reading {
        push,
        punch: punch(&x, &out.left, &hits, WINDOW),
        other_windows: [0, 1, 2].map(|i| other.iter().map(|o| o[i]).sum::<f64>() / 3.0),
        tom_distortion: distortion(&render(&play_toms(kit), push).left),
    }
}

const RECOMMENDED: usize = 2;
const SETTINGS: [f32; 5] = [0.0, 25.0, 50.0, 75.0, 100.0];

/// Every setting against OFF at the same loudness, for every kit and bed.
fn check(base: EngineParams) {
    let cells: Vec<(&Kit, Bed)> = [&KIT_A, &KIT_B, &KIT_C]
        .into_iter()
        .flat_map(|kit| BEDS.map(|bed| (kit, bed)))
        .collect();
    let readings: Vec<[Reading; 5]> = std::thread::scope(|s| {
        let runs: Vec<_> = cells
            .iter()
            .map(|&(kit, bed)| {
                s.spawn(move || {
                    SETTINGS.map(|attack| measure(kit, bed, EngineParams { attack, ..base }))
                })
            })
            .collect();
        runs.into_iter().map(|r| r.join().unwrap()).collect()
    });

    let row = |v: [f64; 3]| v.map(|v| format!("{v:+6.2}")).join(" ");
    println!("OFF: values; others: change against OFF, dB");
    println!("kit bed      ATTACK  Push  punch K/S/T           other windows         toms >350 Hz");
    let mut failed = Vec::new();
    let mut recommended = Vec::new();
    for (&(kit, bed), r) in cells.iter().zip(&readings) {
        let off = r[0];
        let diff = |a: [f64; 3], b: [f64; 3]| [0, 1, 2].map(|i| a[i] - b[i]);
        for (i, (r, attack)) in r.iter().zip(SETTINGS).enumerate() {
            let name = format!("{}   {:<8} {attack:>5}", kit.name, format!("{bed:?}"));
            if i == 0 {
                println!(
                    "{name} {:>6.2}  {}  {}  {:>6.1}",
                    r.push,
                    row(r.punch),
                    row(r.other_windows),
                    r.tom_distortion
                );
                continue;
            }
            let gain = diff(r.punch, off.punch);
            let other = diff(r.other_windows, off.other_windows);
            let dirt = r.tom_distortion - off.tom_distortion;
            println!(
                "{name} {:>6.2}  {}  {}  {dirt:>+6.1}",
                r.push,
                row(gain),
                row(other)
            );

            let mut limit = |ok: bool, what: &str| {
                if !ok {
                    failed.push(format!("{name}: {what}"));
                }
            };
            // No drum loses punch, at any setting.
            limit(gain.iter().all(|&g| g >= -0.1), "a drum loses punch");
            // The price of it: Push pays for the loudness the duck costs, so loud toms are
            // clipped harder. #46 is not solved by this knob, only bounded.
            limit(dirt <= 0.045 * f64::from(attack), "toms too dirty");
            if i == RECOMMENDED {
                // Every kick and tom gains something. How much depends on how hard it is clipped
                // and how well the detector sees it over the bed.
                limit(
                    gain[0] >= 0.05 && gain[2] >= 0.05,
                    "kick or toms gain too little",
                );
                recommended.push(gain);
            }
        }
        // One direction: more ATTACK is more punch for kick and toms.
        for w in r.windows(2) {
            if w[1].punch[0] < w[0].punch[0] - 0.03 || w[1].punch[2] < w[0].punch[2] - 0.03 {
                failed.push(format!("{} {bed:?}: not monotonic", kit.name));
            }
        }
    }
    let mean =
        [0, 1, 2].map(|i| recommended.iter().map(|g| g[i]).sum::<f64>() / recommended.len() as f64);
    println!("mean gain at the recommended setting: {}", row(mean));
    if mean.iter().any(|&g| g < 0.25) {
        failed.push(format!("mean gain at the recommended setting: {mean:.2?}"));
    }
    assert!(failed.is_empty(), "{failed:#?}");
}

#[test]
fn attack_gives_punch_in_a_mix() {
    check(EngineParams {
        oversampling: Oversampling::X2,
        ..EngineParams::default()
    });
}

/// The same at the default oversampling (the table in PLAN.md) and at the old default DETAIL.
#[test]
#[ignore = "heavy: run in release"]
fn attack_gives_punch_in_a_mix_at_8x() {
    for clip_detail in [EngineParams::default().clip_detail, 100.0] {
        println!("DETAIL {clip_detail}%");
        check(EngineParams {
            clip_detail,
            ..EngineParams::default()
        });
    }
}

/// The duck grows slower than the hits do, so Learn can rely on Push: louder in, louder out.
#[test]
fn more_push_is_louder() {
    for bed in [Bed::Dry, Bed::Bass, Bed::Groove] {
        let (x, _) = play(&KIT_A, bed);
        let mut last = f64::NEG_INFINITY;
        for step in 0..=12 {
            let p = EngineParams {
                push_db: 2.0 * step as f32,
                attack: 100.0,
                oversampling: Oversampling::X2,
                ..EngineParams::default()
            };
            let out = render::render(&x, &x, SR as f32, &p, 1024, false);
            let lufs = integrated_lufs(&out.left, &out.right, SR as f32);
            assert!(
                lufs > last + 0.05,
                "{bed:?}, Push {}: {last} -> {lufs}",
                p.push_db
            );
            last = lufs;
        }
    }
}
