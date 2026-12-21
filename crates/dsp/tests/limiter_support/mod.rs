//! Shared helpers for the limiter and dither tests: the synthetic corpus, the
//! limiter → TP safety → dither chain, and measurements.
#![allow(dead_code)]

use std::f64::consts::PI;

use ebur128::{EbuR128, Mode};
use rozkurwiator_dsp::DitherMode;
use rozkurwiator_dsp::dither::Dither;
use rozkurwiator_dsp::limiter::{Limiter, LimiterParams};
use rozkurwiator_dsp::true_peak::TruePeakDetector;

pub fn db(x: f64) -> f64 {
    20.0 * x.max(1e-30).log10()
}

pub fn db_to_lin_f64(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// Deterministic xorshift noise, uniform in [-1, 1).
pub struct Rng(pub u64);
impl Rng {
    pub fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

pub const CORPUS_NAMES: [&str; 6] = [
    "fs/4 sine 45°",
    "log sweep",
    "square",
    "kick + 40 Hz bass",
    "pink noise",
    "drum-and-bass loop",
];

/// A stereo corpus signal, normalized to 0 dBFS sample peak.
pub fn corpus(index: usize, sr: f32, secs: f64) -> (Vec<f32>, Vec<f32>) {
    let sr = f64::from(sr);
    let n = (secs * sr) as usize;
    let (l, r): (Vec<f64>, Vec<f64>) = match index {
        0 => {
            // fs/4 at 45°: samples at ±0.707, true peak 1 (+3 dB over sample peak).
            let f = |k: usize, ph: f64| (PI / 2.0 * k as f64 + ph).sin();
            (
                (0..n).map(|k| f(k, PI / 4.0)).collect(),
                (0..n).map(|k| f(k, -PI / 4.0)).collect(),
            )
        }
        1 => {
            // Log sweep 20 Hz → 0.45·fs; right channel in quadrature.
            let (f0, f1) = (20.0, 0.45 * sr);
            let k = (f1 / f0).ln() / secs;
            let phase = |i: usize| {
                let t = i as f64 / sr;
                2.0 * PI * f0 * ((k * t).exp() - 1.0) / k
            };
            (
                (0..n).map(|i| phase(i).sin()).collect(),
                (0..n).map(|i| phase(i).cos()).collect(),
            )
        }
        2 => {
            // Naive (aliased) squares: Gibbs overshoot between samples.
            let sq = |i: usize, f: f64| {
                if (i as f64 * f / sr).fract() < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            };
            (
                (0..n).map(|i| sq(i, 997.0)).collect(),
                (0..n).map(|i| sq(i, 1499.0)).collect(),
            )
        }
        3 => {
            let mut l = vec![0.0; n];
            for (i, v) in l.iter_mut().enumerate() {
                let t = i as f64 / sr;
                *v = 0.5 * (2.0 * PI * 40.0 * t).sin() + kick(t % 0.5, sr);
            }
            let r = l.iter().map(|v| 0.9 * v).collect();
            (l, r)
        }
        4 => {
            let mut rng = Rng(0x5eed);
            (pink(n, &mut rng), pink(n, &mut rng))
        }
        _ => dnb_loop(sr, n, 0xd0b),
    };
    normalize(l, r)
}

fn normalize(l: Vec<f64>, r: Vec<f64>) -> (Vec<f32>, Vec<f32>) {
    let peak = l
        .iter()
        .chain(&r)
        .fold(0.0f64, |m, v| m.max(v.abs()))
        .max(1e-12);
    (
        l.iter().map(|v| (v / peak) as f32).collect(),
        r.iter().map(|v| (v / peak) as f32).collect(),
    )
}

/// Kick drum at time `t` after its onset: pitch drop 150 → 45 Hz, 200 ms decay, short click.
pub fn kick(t: f64, sr: f64) -> f64 {
    let _ = sr;
    let f0 = 45.0;
    let f1 = 150.0;
    let tau = 0.04;
    // Phase of an exponential pitch glide f(t) = f0 + (f1 − f0)·e^(−t/τ).
    let phase = 2.0 * PI * (f0 * t + (f1 - f0) * tau * (1.0 - (-t / tau).exp()));
    let body = (-t / 0.2).exp() * phase.sin();
    let click = (-t / 0.002).exp() * 0.4 * (2.0 * PI * 3000.0 * t).sin();
    body + click
}

/// Snare at time `t` after its onset: 190 Hz tone plus noise, 120 ms decay.
pub fn snare(t: f64, noise: f64) -> f64 {
    let tone = (-t / 0.08).exp() * (2.0 * PI * 190.0 * t).sin() * 0.6;
    let n = (-t / 0.12).exp() * noise * 0.7;
    tone + n
}

/// Pink noise (Paul Kellet's filter), roughly unit peak.
pub fn pink(n: usize, rng: &mut Rng) -> Vec<f64> {
    let mut b = [0.0f64; 7];
    (0..n)
        .map(|_| {
            let w = rng.next();
            b[0] = 0.99886 * b[0] + w * 0.0555179;
            b[1] = 0.99332 * b[1] + w * 0.0750759;
            b[2] = 0.96900 * b[2] + w * 0.1538520;
            b[3] = 0.86650 * b[3] + w * 0.3104856;
            b[4] = 0.55000 * b[4] + w * 0.5329522;
            b[5] = -0.7616 * b[5] - w * 0.0168980;
            let out = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + w * 0.5362;
            b[6] = w * 0.115926;
            out * 0.11
        })
        .collect()
}

/// Onsets (seconds within one bar) and kinds of a 174 BPM two-step pattern.
pub const BPM: f64 = 174.0;

/// Drum-and-bass loop: kick, snare, 16th hats, detuned saw bass, a pad. Stereo.
pub fn dnb_loop(sr: f64, n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let stems = dnb_stems(sr, n, seed);
    let l = (0..n)
        .map(|i| stems.drums[i] + stems.bass[i] + stems.pad_l[i] + stems.hats_l[i])
        .collect();
    let r = (0..n)
        .map(|i| stems.drums[i] + stems.bass[i] + stems.pad_r[i] + stems.hats_r[i])
        .collect();
    (l, r)
}

pub struct Stems {
    pub drums: Vec<f64>,
    pub bass: Vec<f64>,
    pub pad_l: Vec<f64>,
    pub pad_r: Vec<f64>,
    pub hats_l: Vec<f64>,
    pub hats_r: Vec<f64>,
    /// (onset sample, is_kick)
    pub hits: Vec<(usize, bool)>,
}

pub fn dnb_stems(sr: f64, n: usize, seed: u64) -> Stems {
    let beat = 60.0 / BPM;
    let bar = 4.0 * beat;
    // Kick on 1 and the "and" of 2; snare on 2 and 4.
    let pattern: [(f64, bool); 4] = [
        (0.0, true),
        (beat, false),
        (2.5 * beat, true),
        (3.0 * beat, false),
    ];
    let mut rng = Rng(seed);
    let noise: Vec<f64> = (0..n).map(|_| rng.next()).collect();
    let mut drums = vec![0.0; n];
    let mut hits = Vec::new();
    let mut bar_start = 0.0;
    while bar_start * sr < n as f64 {
        for &(off, is_kick) in &pattern {
            let onset = ((bar_start + off) * sr) as usize;
            if onset >= n {
                continue;
            }
            hits.push((onset, is_kick));
            let len = ((0.45 * sr) as usize).min(n - onset);
            for k in 0..len {
                let t = k as f64 / sr;
                drums[onset + k] += if is_kick {
                    0.9 * kick(t, sr)
                } else {
                    0.8 * snare(t, noise[onset + k])
                };
            }
        }
        bar_start += bar;
    }
    // Detuned saw bass, low-passed, notes per half bar.
    let notes = [43.65, 43.65, 51.91, 38.89];
    let mut bass = vec![0.0; n];
    let (mut p1, mut p2, mut lp1, mut lp2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    let a = (-2.0 * PI * 180.0 / sr).exp();
    for (i, v) in bass.iter_mut().enumerate() {
        let t = i as f64 / sr;
        let f = notes[((t / (bar / 2.0)) as usize) % notes.len()];
        p1 = (p1 + f / sr).fract();
        p2 = (p2 + f * 1.007 / sr).fract();
        let saw = (2.0 * p1 - 1.0) + (2.0 * p2 - 1.0);
        lp1 = a * lp1 + (1.0 - a) * saw;
        lp2 = a * lp2 + (1.0 - a) * lp1;
        *v = 0.45 * lp2;
    }
    let mut pad_l = vec![0.0; n];
    let mut pad_r = vec![0.0; n];
    for i in 0..n {
        let t = i as f64 / sr;
        let chord = [220.0, 261.63, 329.63, 392.0];
        let mut l = 0.0;
        let mut r = 0.0;
        for (j, f) in chord.iter().enumerate() {
            l += (2.0 * PI * f * t + j as f64).sin();
            r += (2.0 * PI * f * 1.003 * t + 2.0 * j as f64).sin();
        }
        pad_l[i] = 0.04 * l;
        pad_r[i] = 0.04 * r;
    }
    let mut hats_l = vec![0.0; n];
    let mut hats_r = vec![0.0; n];
    let sixteenth = beat / 4.0;
    let mut hp = (0.0, 0.0);
    let mut k = 0usize;
    loop {
        let onset = (k as f64 * sixteenth * sr) as usize;
        if onset >= n {
            break;
        }
        let len = ((0.03 * sr) as usize).min(n - onset);
        let level = if k.is_multiple_of(2) { 0.12 } else { 0.07 };
        for j in 0..len {
            let w = noise[(onset + j + 7919) % n];
            // First difference as a crude high-pass.
            let h = w - hp.0;
            hp.0 = w;
            let env = (-(j as f64) / sr / 0.008).exp() * level;
            hats_l[onset + j] += env * h;
            let w2 = noise[(onset + j + 104_729) % n];
            let h2 = w2 - hp.1;
            hp.1 = w2;
            hats_r[onset + j] += env * h2;
        }
        k += 1;
    }
    Stems {
        drums,
        bass,
        pad_l,
        pad_r,
        hats_l,
        hats_r,
        hits,
    }
}

/// Settings for the limiter → TP safety → dither chain.
#[derive(Debug, Clone, Copy)]
pub struct Chain {
    pub ceiling_db: f32,
    pub lookahead_ms: f32,
    pub release_ms: f32,
    pub auto_release: bool,
    pub link: f32,
    pub true_peak: bool,
    pub dither: DitherMode,
    pub lf_hold: bool,
}

impl Default for Chain {
    fn default() -> Self {
        Self {
            ceiling_db: -0.1,
            lookahead_ms: 1.5,
            release_ms: 80.0,
            auto_release: true,
            link: 100.0,
            true_peak: true,
            dither: DitherMode::Off,
            lf_hold: true,
        }
    }
}

impl Chain {
    pub fn limiter_params(&self, sr: f32) -> LimiterParams {
        LimiterParams {
            enabled: true,
            ceiling_db: self.ceiling_db,
            lookahead_ms: self.lookahead_ms,
            release_ms: self.release_ms,
            auto_release: self.auto_release,
            link: self.link,
            true_peak: self.true_peak,
            dither_margin: Dither::peak_error(self.dither, sr),
            lf_hold: self.lf_hold,
        }
    }
}

pub struct ChainResult {
    pub clamp_hits: u64,
    /// Largest block GR of the TP safety stage, dB.
    pub safety_gr_db: f32,
    pub latency: usize,
}

/// Block sizes that vary, to exercise block boundaries.
pub const BLOCKS: [usize; 6] = [512, 37, 1024, 1, 256, 129];

pub fn process_blocks(l: &mut [f32], r: &mut [f32], mut f: impl FnMut(&mut [f32], &mut [f32])) {
    let mut pos = 0;
    let mut k = 0;
    while pos < l.len() {
        let len = BLOCKS[k % BLOCKS.len()].min(l.len() - pos);
        f(&mut l[pos..pos + len], &mut r[pos..pos + len]);
        pos += len;
        k += 1;
    }
}

/// Runs the chain in place over `l`/`r` with the latency tail appended (the vectors grow by
/// the chain latency so nothing is cut off).
pub fn run_chain(sr: f32, c: &Chain, l: &mut Vec<f32>, r: &mut Vec<f32>) -> ChainResult {
    let mut lim = Limiter::new(sr, 1024);
    let mut safety = Limiter::tp_safety(sr, 1024);
    let mut dither = Dither::new(sr);
    let p = c.limiter_params(sr);
    lim.set_params(&p);
    safety.set_params(&p);
    dither.set_mode(c.dither);
    let latency = lim.latency_samples() + safety.latency_samples();
    l.resize(l.len() + latency, 0.0);
    r.resize(r.len() + latency, 0.0);
    let mut safety_gr = 0.0f32;
    process_blocks(l, r, |a, b| {
        lim.process(a, b);
        safety.process(a, b);
        safety_gr = safety_gr.max(safety.gain_reduction_db());
        dither.process(a, b);
    });
    ChainResult {
        clamp_hits: safety.clamp_count(),
        safety_gr_db: safety_gr,
        latency,
    }
}

pub fn sample_peak(x: &[f32]) -> f64 {
    x.iter().fold(0.0f64, |m, &v| m.max(f64::from(v).abs()))
}

/// Our BS.1770 true peak of a whole signal (flushes the detector latency).
pub fn bs1770_tp(x: &[f32]) -> f64 {
    let mut d = TruePeakDetector::bs1770();
    let p = d.process_block(x);
    let tail = d.process_block(&[0.0; 8]);
    f64::from(p.max(tail))
}

/// A near-exact true peak: 16x Kaiser interpolation with 64 taps per phase.
pub fn accurate_tp(x: &[f32]) -> f64 {
    let mut d = TruePeakDetector::oversampled(16, 64);
    let p = d.process_block(x);
    let tail = d.process_block(&[0.0; 40]);
    f64::from(p.max(tail))
}

/// The `ebur128` crate's true peak (max over both channels).
pub fn crate_tp(sr: f32, l: &[f32], r: &[f32]) -> f64 {
    let mut m = EbuR128::new(2, sr as u32, Mode::TRUE_PEAK).unwrap();
    let mut inter = Vec::with_capacity(2 * (l.len() + 64));
    for (a, b) in l.iter().zip(r) {
        inter.push(*a);
        inter.push(*b);
    }
    inter.resize(inter.len() + 128, 0.0);
    m.add_frames_f32(&inter).unwrap();
    m.true_peak(0).unwrap().max(m.true_peak(1).unwrap())
}
