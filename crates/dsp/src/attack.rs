//! ATTACK (#45): a slow gain ride in front of the clipper that keeps hits punchy.
//!
//! A clipper shortens the distance between a hit and what follows it: the hit is cut, the rest
//! is not. The ride turns down what follows instead, for a moment, by up to about 2.6 dB
//! ([`MAX_DUCK_DB`] less what has faded by the time the duck is in):
//!
//! - **Hit detection** ([`Band`]): in three bands, the current level against a slow average of
//!   it. A kick is found over a sustained bass or pad that hides it in the full band. The
//!   filters are only in the detector, the sound itself is never filtered.
//! - **Depth**: how far the whole signal goes over the clipper's threshold during the hit, up to
//!   [`FULL_OVER_DB`]. While it stays below the threshold it passes bit-exactly; a quiet hit over
//!   a bass that is clipped does set off a duck. The slope is below 1, so more Push is still
//!   louder.
//! - **Shape**: the duck comes in from [`WAIT_MS`] on and fades out by itself. Another hit lets
//!   go of it within a few ms, so in very fast patterns the first 1 to 3 ms of a hit are still
//!   turned down a little. Between hits it does not look at the signal, so it cannot follow the
//!   wave of a low note. Steady single notes are left alone, and held chords almost always:
//!   the notes of a low, bright one can beat hard enough to count as a hit now and then.
//!
//! The knob scales the depth and nothing else. The numbers are in PLAN.md §3b and are kept by
//! `crates/cli/tests/drums.rs`.
//!
//! Both channels get one gain. It is computed every [`STEP_MS`] on the module's own sample
//! counter, so it does not depend on the block size, and is interpolated in between. There is no
//! lookahead and no latency. The ride only turns down, so it cannot push anything over the
//! ceiling. At OFF the signal is not touched at all.

use std::f64::consts::{PI, SQRT_2};

/// Control interval, ms.
const STEP_MS: f64 = 0.5;
/// Smoothing of the knob, ms.
const KNOB_MS: f64 = 20.0;
/// Lowest level the detectors report, dB relative to the threshold.
const FLOOR_DB: f64 = -60.0;

/// Borders of the detector's bands, Hz.
const SPLITS_HZ: [f64; 2] = [150.0, 2000.0];
/// Level decay of the detectors (their attack is instant), ms.
const LEVEL_MS: f64 = 10.0;
/// The low band reports the highest of this many steps (17 ms, half a cycle of 30 Hz), so bass
/// notes have a steady level.
const LOW_HOLD: usize = 34;
/// Slow average of a band's level in dB: time constants up and down, ms.
const AVERAGE_MS: [f64; 2] = [16.0, 200.0];
/// A band this far above its average has a hit, dB. It is ready for the next one at half.
/// Lower finds more kicks over loud beds, but then the beating of held chords counts as well.
const HIT_DB: f64 = 6.0;
/// Quieter bands are ignored, dB relative to the threshold.
const HIT_FROM_DB: f64 = -10.0;

/// The peak of a hit is measured for this long, ms.
const PEAK_MS: f64 = 30.0;
/// Overshoot that gives the full duck, dB.
const FULL_OVER_DB: f64 = 4.0;
/// Scale of the duck at 100%, dB. It fades while it comes in, so about 2.6 dB are reached.
const MAX_DUCK_DB: f64 = 3.2;
/// The duck comes in this long after a hit, ms.
const WAIT_MS: f64 = 50.0;
/// Time constants, ms: coming in, fading out, and letting go at a hit.
const IN_MS: f64 = 15.0;
const FADE_MS: f64 = 200.0;
const LET_GO_MS: f64 = 2.0;

/// One detector band: its level and the average a hit has to exceed.
#[derive(Debug, Clone, Copy)]
struct Band {
    peak: f64,
    level: f64,
    average_db: f64,
    ready: bool,
}

impl Band {
    const NEW: Self = Self {
        peak: 0.0,
        level: 0.0,
        average_db: FLOOR_DB,
        ready: true,
    };
}

/// The gain ride. See the module docs.
#[derive(Debug, Clone)]
pub struct AttackRide {
    /// Samples per control step, and the position in the current one.
    step: usize,
    pos: usize,
    /// Control step, ms.
    dt: f64,
    /// Detector filters (trapezoidal SVF, Butterworth): coefficients, and state per split and
    /// channel.
    coefs: [[f64; 2]; 2],
    filters: [[[f64; 2]; 2]; 2],

    /// Knob, `0..=1`: smoothed and where it is going.
    knob: f64,
    target: f64,

    /// Something has run through since the last reset.
    used: bool,
    bands: [Band; 3],
    low_hold: [f64; LOW_HOLD],
    low_pos: usize,
    /// Peak of the whole signal in the current step.
    peak: f64,
    /// Time since the last hit, ms, how far it went over the threshold, dB, and the duck at
    /// full depth, `0..=1`.
    since_hit: f64,
    over_db: f64,
    duck: f64,

    /// Current gain, its change per sample and its value at the end of the step.
    gain: f64,
    slope: f64,
    next: f64,
    /// Current ride, dB (positive).
    ride_db: f64,
}

impl AttackRide {
    /// A ride for `sample_rate`, switched off.
    pub fn new(sample_rate: f32) -> Self {
        let fs = f64::from(sample_rate);
        let step = ((fs * STEP_MS / 1000.0).round() as usize).max(1);
        Self {
            step,
            pos: 0,
            dt: step as f64 / fs * 1000.0,
            coefs: SPLITS_HZ.map(|hz| {
                let g = (PI * hz / fs).tan();
                [g, 1.0 / (1.0 + g * (g + SQRT_2))]
            }),
            filters: [[[0.0; 2]; 2]; 2],
            knob: 0.0,
            target: 0.0,
            used: false,
            bands: [Band::NEW; 3],
            low_hold: [0.0; LOW_HOLD],
            low_pos: 0,
            peak: 0.0,
            since_hit: 1e6,
            over_db: 0.0,
            duck: 0.0,
            gain: 1.0,
            slope: 0.0,
            next: 1.0,
            ride_db: 0.0,
        }
    }

    /// Clears the state; the knob stays where it is. Real-time safe.
    pub fn reset(&mut self) {
        *self = Self {
            step: self.step,
            dt: self.dt,
            coefs: self.coefs,
            knob: self.knob,
            target: self.target,
            pos: 0,
            filters: [[[0.0; 2]; 2]; 2],
            used: false,
            bands: [Band::NEW; 3],
            low_hold: [0.0; LOW_HOLD],
            low_pos: 0,
            peak: 0.0,
            since_hit: 1e6,
            over_db: 0.0,
            duck: 0.0,
            gain: 1.0,
            slope: 0.0,
            next: 1.0,
            ride_db: 0.0,
        };
    }

    /// Sets ATTACK, percent; 0 is OFF. `snap` skips the smoothing.
    pub fn set_amount(&mut self, percent: f32, snap: bool) {
        self.target = if percent.is_finite() {
            f64::from(percent.clamp(0.0, 100.0)) / 100.0
        } else {
            0.0
        };
        if snap {
            self.knob = self.target;
        }
    }

    /// OFF and settled: the signal passes untouched.
    pub fn is_idle(&self) -> bool {
        self.target == 0.0 && self.knob == 0.0 && self.gain == 1.0 && self.next == 1.0
    }

    /// Rides `left` and `right` in place, against the clipper's (linear) `threshold`. Returns
    /// the deepest ride in the block, dB (positive).
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32], threshold: f32) -> f32 {
        if self.is_idle() {
            // Nothing is remembered while off, so switching on always starts the same way.
            if self.used {
                self.reset();
            }
            return 0.0;
        }
        self.used = true;
        let mut deepest = self.ride_db;
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            for (ch, x) in [f64::from(*l), f64::from(*r)].into_iter().enumerate() {
                self.peak = self.peak.max(x.abs());
                let mut rest = x;
                for (i, &[g, a]) in self.coefs.iter().enumerate() {
                    let s = &mut self.filters[i][ch];
                    let v3 = rest - s[1];
                    let v1 = a * (s[0] + g * v3);
                    let v2 = s[1] + g * v1;
                    *s = [2.0 * v1 - s[0], 2.0 * v2 - s[1]];
                    self.bands[i].peak = self.bands[i].peak.max(v2.abs());
                    rest -= SQRT_2 * v1 + v2;
                }
                self.bands[2].peak = self.bands[2].peak.max(rest.abs());
            }
            *l = (f64::from(*l) * self.gain) as f32;
            *r = (f64::from(*r) * self.gain) as f32;
            self.gain += self.slope;
            self.pos += 1;
            if self.pos == self.step {
                self.pos = 0;
                self.control(f64::from(threshold));
                deepest = deepest.max(self.ride_db);
            }
        }
        deepest as f32
    }

    /// One control step: looks for a hit and sets the gain to reach by the end of the next.
    fn control(&mut self, threshold: f64) {
        let dt = self.dt;
        let coef = |ms: f64| 1.0 - (-dt / ms).exp();
        let db = |x: f64| (20.0 * (x / threshold.max(1e-6)).max(1e-9).log10()).max(FLOOR_DB);

        self.knob += coef(KNOB_MS) * (self.target - self.knob);
        if (self.knob - self.target).abs() < 1e-4 {
            self.knob = self.target;
        }

        // Keeps the filters out of denormals in silence.
        for s in self.filters.iter_mut().flatten().flatten() {
            if s.abs() < 1e-15 || s.is_nan() {
                *s = 0.0;
            }
        }
        self.low_hold[self.low_pos] = self.bands[0].peak;
        self.low_pos = (self.low_pos + 1) % LOW_HOLD;
        self.bands[0].peak = self.low_hold.iter().fold(0.0, |a, &b| a.max(b));

        let mut hit = false;
        for b in &mut self.bands {
            b.level = b.peak.max(b.level * (-dt / LEVEL_MS).exp()).max(1e-12);
            b.peak = 0.0;
            let level = db(b.level);
            let rise = level - b.average_db;
            if b.ready && rise > HIT_DB && level > HIT_FROM_DB {
                hit = true;
                b.ready = false;
            } else if rise < 0.5 * HIT_DB {
                b.ready = true;
            }
            let [up, down] = AVERAGE_MS;
            b.average_db += coef(if rise > 0.0 { up } else { down }) * rise;
        }

        self.since_hit = (self.since_hit + dt).min(1e6);
        if hit {
            // The bands of one hit do not all rise at the same moment.
            if self.since_hit >= PEAK_MS {
                self.over_db = 0.0;
            }
            self.since_hit = 0.0;
        }
        let peak = db(self.peak);
        self.peak = 0.0;
        if self.since_hit < PEAK_MS {
            self.over_db = self.over_db.max(peak.min(FULL_OVER_DB));
        }

        if self.since_hit < WAIT_MS {
            self.duck -= coef(LET_GO_MS) * self.duck;
        } else {
            let fade = (-(self.since_hit - WAIT_MS) / FADE_MS).exp();
            self.duck += coef(IN_MS) * (self.over_db / FULL_OVER_DB * fade - self.duck);
        }
        if self.duck < 1e-6 {
            self.duck = 0.0;
        }

        self.ride_db = MAX_DUCK_DB * self.knob * self.duck;
        // Exact, so that rounding never adds up and OFF ends at exactly 1.
        self.gain = self.next;
        self.next = 10f64.powf(-self.ride_db / 20.0);
        self.slope = (self.next - self.gain) / self.step as f64;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FS: f32 = 48_000.0;

    /// Hits with a ringing low tone behind them, over the threshold; quieter on the right.
    fn hits(n: usize) -> [Vec<f32>; 2] {
        let l: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i % 14_400) as f32 / FS;
                4.0 * (-t / 0.2).exp() * (std::f32::consts::TAU * 90.0 * t).sin()
            })
            .collect();
        let r = l.iter().map(|x| 0.3 * x).collect();
        [l, r]
    }

    fn ride(amount: f32, x: &[Vec<f32>; 2], block: usize) -> [Vec<f32>; 2] {
        let mut a = AttackRide::new(FS);
        a.set_amount(amount, true);
        let [mut l, mut r] = x.clone();
        for (l, r) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
            a.process(l, r, 1.0);
        }
        [l, r]
    }

    #[test]
    fn off_is_bit_identical() {
        let x = hits(48_000);
        assert_eq!(ride(0.0, &x, 64), x);
        assert_eq!(ride(f32::NAN, &x, 64), x);
        // Also once it has been on and the knob has come back.
        let mut a = AttackRide::new(FS);
        a.set_amount(100.0, true);
        let [mut l, mut r] = x.clone();
        assert!(a.process(&mut l, &mut r, 1.0) > 2.0);
        a.set_amount(0.0, false);
        let [mut l, mut r] = x.clone();
        a.process(&mut l, &mut r, 1.0);
        assert!(a.is_idle());
        let [mut l, mut r] = x.clone();
        assert_eq!(a.process(&mut l, &mut r, 1.0), 0.0);
        assert_eq!([l, r], x);
    }

    #[test]
    fn does_not_depend_on_the_block_size() {
        let x = hits(48_000);
        let whole = ride(70.0, &x, x[0].len());
        assert_ne!(whole, x);
        for block in [1, 17, 512] {
            assert_eq!(ride(70.0, &x, block), whole, "{block}");
        }
    }

    /// One gain for both channels, never above 1, no deeper than the limit, and smooth, also
    /// while the knob jumps.
    #[test]
    fn gain_is_linked_smooth_and_bounded() {
        let mut a = AttackRide::new(FS);
        let [dry, _] = hits(96_000);
        let (mut l, mut r) = (dry.clone(), dry.iter().map(|x| 0.5 * x).collect::<Vec<_>>());
        for (i, (l, r)) in l.chunks_mut(480).zip(r.chunks_mut(480)).enumerate() {
            a.set_amount(if i % 14 < 7 { 0.0 } else { 100.0 }, false);
            a.process(l, r, 1.0);
        }
        // Read where the wave is large enough.
        let gain: Vec<(usize, f32)> = (0..dry.len())
            .filter(|&i| dry[i].abs() > 0.05)
            .map(|i| (i, l[i] / dry[i]))
            .collect();
        let lowest = 10f32.powf(-MAX_DUCK_DB as f32 / 20.0);
        for &(i, g) in &gain {
            assert!(g <= 1.0 && g > lowest - 1e-4, "{i}: {g}");
            assert!((r[i] / dry[i] - 0.5 * g).abs() < 1e-5, "{i}: not linked");
        }
        assert!(gain.iter().any(|&(_, g)| g < 0.8));
        for w in gain.windows(2) {
            let step = (w[1].1 - w[0].1).abs() / (w[1].0 - w[0].0) as f32;
            assert!(step < 0.005, "gain step {step} at {}", w[0].0);
        }
        let x = hits(48_000);
        let energy = |a: f32| ride(a, &x, 512)[0].iter().map(|x| x * x).sum::<f32>();
        let e = [0.0, 25.0, 50.0, 75.0, 100.0].map(energy);
        assert!(e.windows(2).all(|w| w[1] < w[0]), "{e:?}");
    }

    /// Hits that stay just under the threshold (−0.1 dB) set off nothing.
    #[test]
    fn unclipped_material_is_untouched() {
        let x = hits(48_000);
        let peak = x[0].iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let x = x.map(|c| c.iter().map(|x| 0.989 * x / peak).collect());
        assert_eq!(ride(100.0, &x, 512), x);
    }

    /// Steady low notes over the threshold, down to 30 Hz: one duck at the start, then nothing,
    /// so the gain never follows the wave.
    #[test]
    fn steady_notes_are_left_alone() {
        for hz in [30.0, 41.2, 55.0, 110.0] {
            let tone = |i: usize| 4.0 * (std::f32::consts::TAU * hz * i as f32 / FS).sin();
            let l: Vec<f32> = (0..192_000).map(tone).collect();
            let x = [l.clone(), l];
            let y = ride(100.0, &x, 512);
            assert_ne!(y, x);
            assert_eq!(y[0][150_000..], x[0][150_000..], "{hz} Hz");
        }
    }

    /// The wave of a bass note is no row of hits, at any sample rate. (If it were, every hit
    /// would let go of the duck, so the output alone does not show it.)
    #[test]
    fn bass_waves_are_not_hits() {
        for fs in [44_100.0, 48_000.0, 96_000.0, 192_000.0] {
            for hz in [30.0, 41.2, 55.0] {
                let mut a = AttackRide::new(fs);
                a.set_amount(100.0, true);
                let mut l: Vec<f32> = (0..(2.0 * fs) as usize)
                    .map(|i| 4.0 * (std::f32::consts::TAU * hz * i as f32 / fs).sin())
                    .collect();
                let mut r = l.clone();
                a.process(&mut l, &mut r, 1.0);
                let since = a.since_hit;
                assert!(since > 1500.0, "{fs} Hz, {hz} Hz: hit {since} ms ago");
            }
        }
    }

    /// The beating of a held chord hardly ever counts as a hit. At 4 dB instead of [`HIT_DB`]
    /// these chords set off up to 10 hits per second.
    #[test]
    fn held_chords_rarely_count_as_hits() {
        let chords: [&[f32]; 5] = [
            &[110.0, 138.59, 164.81],
            &[220.0, 277.18, 329.63],
            &[220.0, 261.63, 329.63],
            &[130.81, 164.81, 196.0, 246.94],
            &[110.0, 110.7, 109.4],
        ];
        for notes in chords {
            let phase = |hz: f32, i: usize| (f64::from(hz) * i as f64 / f64::from(FS)).fract();
            let saw = |j: usize, hz: f32, i: usize| {
                (1..=20)
                    .map(|k| {
                        let turns = (phase(hz, i) * f64::from(k)).fract() as f32;
                        (std::f32::consts::TAU * turns + j as f32 * k as f32).sin() / k as f32
                    })
                    .sum::<f32>()
            };
            let mut l: Vec<f32> = (0..6 * FS as usize)
                .map(|i| notes.iter().enumerate().map(|(j, &hz)| saw(j, hz, i)).sum())
                .collect();
            let peak = l.iter().fold(0.0f32, |a, x| a.max(x.abs()));
            l.iter_mut().for_each(|x| *x *= 2.8 / peak);
            let mut r = l.clone();
            let mut a = AttackRide::new(FS);
            a.set_amount(100.0, true);
            let (mut hits, mut before) = (0, 1e6);
            for (i, (l, r)) in l.chunks_mut(24).zip(r.chunks_mut(24)).enumerate() {
                a.process(l, r, 1.0);
                // The start of the chord is a hit.
                hits += usize::from(i > 2000 && a.since_hit < before);
                before = a.since_hit;
            }
            assert!(hits <= 10, "{notes:?}: {hits} hits in 5 s");
        }
    }

    /// A kick under a louder held tone moves the full band by less than [`HIT_DB`]; only the
    /// low band shows it (#54).
    #[test]
    fn finds_kicks_that_the_full_band_hides() {
        let x: Vec<f32> = (0..96_000)
            .map(|i| {
                let tone = (std::f32::consts::TAU * 440.0 * i as f32 / FS).sin();
                let t = (i % 24_000) as f32 / FS;
                1.1 * tone + 0.5 * (-t / 0.07).exp() * (std::f32::consts::TAU * 60.0 * t).sin()
            })
            .collect();
        let mut a = AttackRide::new(FS);
        a.set_amount(100.0, true);
        let (mut l, mut r) = (x.clone(), x);
        for (i, (l, r)) in l.chunks_mut(24_000).zip(r.chunks_mut(24_000)).enumerate() {
            let ride = a.process(l, r, 1.0);
            assert!(ride > 0.5, "kick {i}: {ride} dB");
        }
    }

    /// The ride takes the same time at every sample rate.
    #[test]
    fn does_not_depend_on_the_sample_rate() {
        let curve = |fs: f32| {
            let mut a = AttackRide::new(fs);
            a.set_amount(100.0, true);
            let mut l: Vec<f32> = (0..fs as usize)
                .map(|i| {
                    let t = (i as f32 / fs) % 0.3;
                    4.0 * (-t / 0.2).exp() * (std::f32::consts::TAU * 90.0 * t).sin()
                })
                .collect();
            let mut r = l.clone();
            let block = fs as usize / 100;
            l.chunks_mut(block)
                .zip(r.chunks_mut(block))
                .map(|(l, r)| {
                    a.process(l, r, 1.0);
                    a.ride_db
                })
                .collect::<Vec<_>>()
        };
        let want = curve(48_000.0);
        assert!(want.iter().any(|&x| x > 2.0));
        for fs in [44_100.0, 96_000.0, 192_000.0] {
            // The blocks before a new hit's let-go are where rounding of the step shows most.
            for (i, (a, b)) in curve(fs).iter().zip(&want).enumerate() {
                assert!((a - b).abs() < 0.2, "{fs} Hz, {} ms: {a} / {b} dB", i * 10);
            }
        }
    }

    /// A kick over a bass that is as loud as itself is found (#54): the duck comes and goes
    /// with every kick.
    #[test]
    fn finds_kicks_over_sustained_bass() {
        let n = 96_000;
        let bass = |i: usize| 0.7 * (std::f32::consts::TAU * 55.0 * i as f32 / FS).sin();
        let l: Vec<f32> = (0..n)
            .map(|i| {
                let t = (i % 24_000) as f32 / FS;
                let phase = 50.0 * t + 130.0 * 0.028 * (1.0 - (-t / 0.028).exp());
                bass(i) + 0.8 * (-t / 0.07).exp() * (std::f32::consts::TAU * phase).sin()
            })
            .collect();
        let mut a = AttackRide::new(FS);
        a.set_amount(100.0, true);
        let mut depth = Vec::new();
        let (mut l, mut r) = (l.clone(), l);
        for (l, r) in l.chunks_mut(240).zip(r.chunks_mut(240)) {
            a.process(l, r, 1.0);
            depth.push(a.ride_db);
        }
        for kick in depth.chunks(100).skip(1) {
            assert!(kick[3] < 0.1, "still down at the kick: {} dB", kick[3]);
            assert!(kick[20] > 0.5, "no duck behind the kick: {} dB", kick[20]);
        }
    }

    /// A reset starts over with the same knob, and extreme input leaves nothing behind.
    #[test]
    fn reset_and_extreme_input() {
        let x = hits(24_000);
        let mut a = AttackRide::new(FS);
        a.set_amount(60.0, true);
        for v in [1e30, -1e30, f32::MIN_POSITIVE, 0.0] {
            let (mut l, mut r) = (vec![v; 4800], vec![-v; 4800]);
            a.process(&mut l, &mut r, 1.0);
            assert!(l.iter().chain(&r).all(|x| x.is_finite()));
        }
        a.reset();
        let [mut l, mut r] = x.clone();
        a.process(&mut l, &mut r, 1.0);
        assert_eq!([l, r], ride(60.0, &x, x[0].len()));
    }
}
