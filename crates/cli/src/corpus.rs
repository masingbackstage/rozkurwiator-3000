//! `rk3k gen`: a deterministic synthetic test corpus (PLAN.md "Tests", decision 5).
//!
//! Every signal is stereo and built from fixed seeds, so the same sample rate and length
//! always produce bit-identical files.

use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// One corpus file.
pub struct Signal {
    pub file_name: &'static str,
    pub description: &'static str,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

/// Builds the whole corpus.
pub fn corpus(sample_rate: u32, seconds: f64) -> Vec<Signal> {
    let sr = f64::from(sample_rate);
    let len = ((seconds * sr).round() as usize).max(1);
    let ctx = Ctx { sr, len };
    vec![
        ctx.tp_fs4(),
        ctx.log_sweep(),
        ctx.square(),
        ctx.kick_bass(),
        ctx.pink_noise(),
        ctx.dnb_loop(),
        ctx.vocal(),
        ctx.reference_1k(),
    ]
}

/// SplitMix64: tiny, deterministic, good enough for noise.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in [-1, 1).
    fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
}

fn db_to_lin(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

fn to_f32(x: &[f64]) -> Vec<f32> {
    x.iter().map(|&v| v as f32).collect()
}

/// Scales both channels so the larger sample peak lands at `db` dBFS.
fn normalize_peak(l: &mut [f64], r: &mut [f64], db: f64) {
    let peak = l.iter().chain(r.iter()).fold(0.0f64, |m, v| m.max(v.abs()));
    if peak > 0.0 {
        let g = db_to_lin(db) / peak;
        l.iter_mut().chain(r.iter_mut()).for_each(|v| *v *= g);
    }
}

/// Raised-cosine fade in and out over `n` samples.
fn fade(x: &mut [f64], n: usize) {
    let n = n.min(x.len() / 2);
    let len = x.len();
    for i in 0..n {
        let g = 0.5 - 0.5 * (PI * i as f64 / n as f64).cos();
        x[i] *= g;
        x[len - 1 - i] *= g;
    }
}

/// Band-limited sawtooth (PolyBLEP).
#[derive(Default)]
struct Saw {
    phase: f64,
}

impl Saw {
    fn next(&mut self, freq: f64, sr: f64) -> f64 {
        let dt = (freq / sr).min(0.5);
        let t = self.phase;
        let mut y = 2.0 * t - 1.0;
        if t < dt {
            let x = t / dt;
            y -= x + x - x * x - 1.0;
        } else if t > 1.0 - dt {
            let x = (t - 1.0) / dt;
            y -= x * x + x + x + 1.0;
        }
        self.phase += dt;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        y
    }
}

/// RBJ band-pass (0 dB peak gain), direct form I with per-call coefficients.
#[derive(Default)]
struct BandPass {
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
    c: [f64; 5],
}

impl BandPass {
    fn set(&mut self, freq: f64, q: f64, sr: f64) {
        let w = TAU * freq / sr;
        let alpha = w.sin() / (2.0 * q);
        let a0 = 1.0 + alpha;
        self.c = [
            alpha / a0,
            0.0,
            -alpha / a0,
            -2.0 * w.cos() / a0,
            (1.0 - alpha) / a0,
        ];
    }

    fn process(&mut self, x: f64) -> f64 {
        let [b0, b1, b2, a1, a2] = self.c;
        let y = b0 * x + b1 * self.x1 + b2 * self.x2 - a1 * self.y1 - a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

struct Ctx {
    sr: f64,
    len: usize,
}

impl Ctx {
    fn stereo(
        &self,
        file_name: &'static str,
        description: &'static str,
        l: Vec<f64>,
        r: Vec<f64>,
    ) -> Signal {
        Signal {
            file_name,
            description,
            left: to_f32(&l),
            right: to_f32(&r),
        }
    }

    fn ms(&self, ms: f64) -> usize {
        (ms * self.sr / 1000.0).round() as usize
    }

    /// fs/4 sine at 45° phase, full scale: samples at -3.01 dBFS, true peak 0 dBTP.
    fn tp_fs4(&self) -> Signal {
        let mut x: Vec<f64> = (0..self.len)
            .map(|n| (FRAC_PI_2 * n as f64 + FRAC_PI_4).sin())
            .collect();
        // Fading avoids the onset's own Gibbs overshoot.
        fade(&mut x, self.ms(20.0));
        self.stereo(
            "01_tp_fs4_45deg.wav",
            "fs/4 sine at 45° phase: samples -3.01 dBFS, true peak 0 dBTP",
            x.clone(),
            x,
        )
    }

    /// Exponential sweep 20 Hz to 20 kHz (capped below Nyquist) at -6 dBFS.
    fn log_sweep(&self) -> Signal {
        let (f1, f2) = (20.0, 20_000f64.min(0.45 * self.sr));
        let dur = self.len as f64 / self.sr;
        let k = (f2 / f1).ln();
        let mut x: Vec<f64> = (0..self.len)
            .map(|n| {
                let t = n as f64 / self.sr;
                0.5 * (TAU * f1 * dur / k * ((t * k / dur).exp() - 1.0)).sin()
            })
            .collect();
        fade(&mut x, self.ms(10.0));
        self.stereo(
            "02_sweep_20_20k.wav",
            "log sweep 20 Hz-20 kHz at -6 dBFS",
            x.clone(),
            x,
        )
    }

    /// Naive (non-band-limited) 110 Hz square at -6 dBFS.
    fn square(&self) -> Signal {
        let x: Vec<f64> = (0..self.len)
            .map(|n| {
                if (110.0 * n as f64 / self.sr).fract() < 0.5 {
                    0.5
                } else {
                    -0.5
                }
            })
            .collect();
        self.stereo(
            "03_square_110hz.wav",
            "naive 110 Hz square at -6 dBFS",
            x.clone(),
            x,
        )
    }

    fn kick(&self, out: &mut [f64], start: usize, gain: f64, rng: &mut Rng) {
        let mut phase = 0.0;
        for (i, o) in out[start..].iter_mut().take(self.ms(450.0)).enumerate() {
            let t = i as f64 / self.sr;
            let freq = 48.0 + 130.0 * (-t / 0.028).exp();
            phase += TAU * freq / self.sr;
            let click = if t < 0.003 {
                0.3 * rng.uniform() * (1.0 - t / 0.003)
            } else {
                0.0
            };
            *o += gain * (phase.sin() * (-t / 0.2).exp() + click);
        }
    }

    /// Kick at 120 BPM over a sustained 40 Hz bass, peak -1 dBFS.
    fn kick_bass(&self) -> Signal {
        let mut rng = Rng(0x4B1C);
        let mut x = vec![0.0; self.len];
        let beat = (0.5 * self.sr) as usize;
        for start in (0..self.len).step_by(beat) {
            self.kick(&mut x, start, 0.8, &mut rng);
        }
        for (n, v) in x.iter_mut().enumerate() {
            *v += 0.4 * (TAU * 40.0 * n as f64 / self.sr).sin();
        }
        fade(&mut x, self.ms(5.0));
        let mut r = x.clone();
        normalize_peak(&mut x, &mut r, -1.0);
        self.stereo(
            "04_kick_bass40.wav",
            "kick at 120 BPM + 40 Hz sine bass, peak -1 dBFS",
            x,
            r,
        )
    }

    /// Pink noise (Paul Kellett's filter), independent channels, -18 dBFS RMS.
    fn pink_noise(&self) -> Signal {
        let channel = |seed| {
            let mut rng = Rng(seed);
            let mut b = [0.0f64; 7];
            let mut x: Vec<f64> = (0..self.len)
                .map(|_| {
                    let w = rng.uniform();
                    b[0] = 0.99886 * b[0] + w * 0.055_517_9;
                    b[1] = 0.99332 * b[1] + w * 0.075_075_9;
                    b[2] = 0.969 * b[2] + w * 0.153_852;
                    b[3] = 0.8665 * b[3] + w * 0.310_485_6;
                    b[4] = 0.55 * b[4] + w * 0.532_952_2;
                    b[5] = -0.7616 * b[5] - w * 0.016_898;
                    let y = b.iter().sum::<f64>() + w * 0.5362;
                    b[6] = w * 0.115_926;
                    y
                })
                .collect();
            let rms = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).sqrt();
            let g = db_to_lin(-18.0) / rms.max(1e-12);
            x.iter_mut().for_each(|v| *v *= g);
            fade(&mut x, self.ms(10.0));
            x
        };
        self.stereo(
            "05_pink_noise.wav",
            "pink noise, decorrelated channels, -18 dBFS RMS",
            channel(0x9141),
            channel(0x9142),
        )
    }

    /// Drum-and-bass loop at 174 BPM: kick, snare, hats, sub bass, saw chord stabs.
    /// Peak -3 dBFS, like an unmastered mix.
    fn dnb_loop(&self) -> Signal {
        let mut rng = Rng(0xD4B);
        let (mut l, mut r) = (vec![0.0; self.len], vec![0.0; self.len]);
        let step = 60.0 / 174.0 / 4.0 * self.sr;
        let steps = (self.len as f64 / step).ceil() as usize;

        // Bar-wise harmony (E minor): sub bass roots and chord voicings.
        let roots = [41.20, 41.20, 49.00, 36.71];
        let chords: [[f64; 3]; 4] = [
            [164.81, 196.00, 246.94],
            [164.81, 196.00, 246.94],
            [196.00, 246.94, 293.66],
            [146.83, 185.00, 220.00],
        ];

        let mut drums = vec![0.0; self.len];
        for s in 0..steps {
            let start = (s as f64 * step) as usize;
            if start >= self.len {
                break;
            }
            let pos = s % 16;
            if pos == 0 || pos == 10 {
                self.kick(&mut drums, start, 0.9, &mut rng);
            }
            if pos == 4 || pos == 12 || (pos == 14 && (s / 16) % 2 == 1) {
                let gain = if pos == 14 { 0.3 } else { 0.7 };
                let (mut hp, mut prev) = (0.0, 0.0);
                for (i, o) in drums[start..].iter_mut().take(self.ms(250.0)).enumerate() {
                    let t = i as f64 / self.sr;
                    let n = rng.uniform();
                    hp = 0.6 * hp + n - prev;
                    prev = n;
                    let body = 0.6 * (TAU * 185.0 * t).sin() * (-t / 0.05).exp();
                    *o += gain * (body + 0.5 * hp * (-t / 0.09).exp());
                }
            }
            if pos % 2 == 0 {
                let gain = if pos % 4 == 2 { 0.22 } else { 0.12 };
                let decay = if pos % 8 == 6 { 0.06 } else { 0.018 };
                let (mut prev, mut hp) = (0.0, 0.0);
                let pan = if pos % 4 == 2 { 0.85 } else { 1.0 };
                for i in 0..self.ms(120.0) {
                    let Some(idx) = start.checked_add(i).filter(|&k| k < self.len) else {
                        break;
                    };
                    let t = i as f64 / self.sr;
                    let n = rng.uniform();
                    let d = n - prev;
                    prev = n;
                    let y = d - hp;
                    hp = d;
                    let v = gain * y * (-t / decay).exp();
                    l[idx] += v * pan;
                    r[idx] += v * (1.85 - pan);
                }
            }
        }

        // Sub bass: sine on the bar's root, short release before each bar line.
        let bar = 16.0 * step;
        let mut phase = 0.0;
        // Chord stabs: three detuned saws per side through a one-pole low-pass.
        let mut saws_l: [Saw; 3] = Default::default();
        let mut saws_r: [Saw; 3] = Default::default();
        let (mut lp_l, mut lp_r) = (0.0, 0.0);
        let lp = 1.0 - (-TAU * 1800.0 / self.sr).exp();
        for n in 0..self.len {
            let pos_in_bar = n as f64 % bar;
            let bar_index = (n as f64 / bar) as usize % 4;
            let root = roots[bar_index];
            phase += TAU * root / self.sr;
            let tail = (bar - pos_in_bar) / self.sr;
            let env = (pos_in_bar / self.sr / 0.01).min(1.0) * (tail / 0.03).min(1.0);
            let sub = 0.55 * env * phase.sin();

            // Stabs on steps 0 and 6 of each bar, 1.5 steps long.
            let step_in_bar = pos_in_bar / step;
            let stab_t = if step_in_bar < 6.0 {
                step_in_bar
            } else {
                step_in_bar - 6.0
            };
            let stab_env = if stab_t < 1.5 {
                (stab_t * step / self.sr / 0.005).min(1.0) * (-stab_t * step / self.sr / 0.12).exp()
            } else {
                0.0
            };
            let (mut cl, mut cr) = (0.0, 0.0);
            for (i, &f) in chords[bar_index].iter().enumerate() {
                cl += saws_l[i].next(f * 1.004, self.sr);
                cr += saws_r[i].next(f * 0.996, self.sr);
            }
            lp_l += lp * (cl - lp_l);
            lp_r += lp * (cr - lp_r);
            l[n] += drums[n] + sub + 0.12 * stab_env * lp_l;
            r[n] += drums[n] + sub + 0.12 * stab_env * lp_r;
        }
        fade(&mut l, self.ms(5.0));
        fade(&mut r, self.ms(5.0));
        normalize_peak(&mut l, &mut r, -3.0);
        self.stereo(
            "06_dnb_loop_174.wav",
            "drum-and-bass loop, 174 BPM: kick, snare, hats, sub bass, saw stabs; peak -3 dBFS",
            l,
            r,
        )
    }

    /// Vocal-like source: a sung line (saw + breath noise with vibrato) through three moving
    /// formant band-passes. Peak -3 dBFS, centred.
    fn vocal(&self) -> Signal {
        let mut rng = Rng(0x0A1);
        // (f0 in Hz, vowel index) per 0.5 s note.
        let melody: [(f64, usize); 8] = [
            (110.0, 0),
            (130.81, 1),
            (146.83, 2),
            (164.81, 3),
            (146.83, 4),
            (130.81, 0),
            (110.0, 2),
            (98.0, 3),
        ];
        // Male formants F1..F3 for a, e, i, o, u.
        let vowels = [
            [700.0, 1220.0, 2600.0],
            [530.0, 1840.0, 2480.0],
            [270.0, 2290.0, 3010.0],
            [570.0, 840.0, 2410.0],
            [300.0, 870.0, 2240.0],
        ];
        let bandwidths = [80.0, 100.0, 120.0];
        let gains = [1.0, 0.6, 0.3];
        let note_len = self.ms(500.0);
        let glide = 1.0 - (-1.0 / (0.04 * self.sr)).exp();
        let morph = 1.0 - (-1.0 / (0.06 * self.sr)).exp();

        let mut saw = Saw::default();
        let mut bps: [BandPass; 3] = Default::default();
        let mut log_f0 = melody[0].0.ln();
        let mut formants = vowels[0];
        let mut x = vec![0.0; self.len];
        for (n, out) in x.iter_mut().enumerate() {
            let note = (n / note_len) % melody.len();
            let in_note = (n % note_len) as f64 / self.sr;
            let (f0, vowel) = melody[note];
            log_f0 += glide * (f0.ln() - log_f0);
            let vib_depth = 0.3 / 12.0 * (in_note / 0.2).min(1.0) * std::f64::consts::LN_2;
            let f = (log_f0 + vib_depth * (TAU * 5.5 * n as f64 / self.sr).sin()).exp();
            for (fm, target) in formants.iter_mut().zip(vowels[vowel]) {
                *fm += morph * (target - *fm);
            }
            if n % 32 == 0 {
                for ((bp, &fm), &bw) in bps.iter_mut().zip(&formants).zip(&bandwidths) {
                    bp.set(fm, fm / bw, self.sr);
                }
            }
            let source = saw.next(f, self.sr) + 0.08 * rng.uniform();
            let voiced: f64 = bps
                .iter_mut()
                .zip(gains)
                .map(|(bp, g)| g * bp.process(source))
                .sum();
            let tail = 0.5 - in_note;
            let env = (in_note / 0.03).min(1.0) * (tail / 0.08).clamp(0.0, 1.0);
            *out = voiced * env;
        }
        let mut r = x.clone();
        normalize_peak(&mut x, &mut r, -3.0);
        self.stereo(
            "07_vocal_formant.wav",
            "vocal-like: saw + breath through moving formants, vibrato; peak -3 dBFS",
            x,
            r,
        )
    }

    /// 1 kHz sine at -23 dBFS in both channels: -23.0 LUFS.
    fn reference_1k(&self) -> Signal {
        let amp = db_to_lin(-23.0);
        let x: Vec<f64> = (0..self.len)
            .map(|n| amp * (TAU * 1000.0 * n as f64 / self.sr).sin())
            .collect();
        self.stereo(
            "08_ref_1k_-23dbfs.wav",
            "1 kHz sine at -23 dBFS: -23.0 LUFS",
            x.clone(),
            x,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_in_range() {
        let a = corpus(48_000, 1.0);
        let b = corpus(48_000, 1.0);
        assert_eq!(a.len(), 8);
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.left, y.left, "{}", x.file_name);
            assert_eq!(x.right, y.right, "{}", x.file_name);
            assert_eq!(x.left.len(), 48_000);
            let peak = x
                .left
                .iter()
                .chain(&x.right)
                .fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(peak <= 1.0 && peak > 0.01, "{}: {peak}", x.file_name);
        }
    }
}
