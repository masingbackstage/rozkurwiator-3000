//! Saturation (M2, PLAN.md §2).
//!
//! Normalized biased tanh: `f(u) = (tanh(g·u + a) − t) / (g·(1 − t²))`, `t = tanh(a)`,
//! `u = x / T`, so `f(0) = 0` and `f'(0) = 1` ([`curve`]). Tape-style: Drive is calibrated
//! by THD at the level the signal actually reaches after Push (a sine peaking at `u = 4`):
//! 3% × drive^1.5, so 0.49% at the default 30% and 3% at 100%; Even/Odd sets
//! `t = 0.577 · EO` and the default 50% keeps the 2nd harmonic 20–50 dB above the 3rd. Tilt
//! uses exactly reciprocal pre/de-emphasis shelves ([`filters`]).
//!
//! # Signal flow
//!
//! Per channel (L/R, or M/S in mid/side mode), at the base rate unless noted:
//!
//! ```text
//! y = x·z^−L + w · De(HP5Hz(↓[ T·h(p↑/T) ])),   p = Pre(x),   h(u) = f(u) − u
//! ```
//!
//! - `↑`/`↓` is the M1 halfband cascade ([`Oversampler::process_up`] /
//!   [`Oversampler::process_down`]); `L` is its constant round-trip latency (44 samples at
//!   48 kHz, 73 at 44.1 kHz, the same for every factor). The dry signal is only delayed by `L`;
//!   it never passes the oversampling or tilt filters.
//! - Only the residual `h = f − id` is computed in the oversampled loop. Running `f` and subtracting the upsampled
//!   input (as [`Oversampler::process_residual`] does) gives the same result for one more
//!   buffer copy.
//! - ADAA1 runs inside the oversampled loop on the drive-independent shape: with
//!   `v = g·x/T` the residual is `(T/g)·ADAA1(ψ)(v)` ([`curve::Shape`], [`curve::Adaa1`]).
//!   Drive and ceiling are interpolated per oversampled sample without touching the ADAA
//!   state. The residual lags `p↑` by half an oversampled sample (1/16 of a base sample at
//!   8x, ½ at 1x); the linear part never sees that lag.
//! - `w = mix · gate`: `mix` is smoothed, `gate` is the on/off fade (below).
//! - M/S: `m = (L + R)/2`, `s = (L − R)/2`; the side channel uses `g · 10^(SideDrive/20)`; the
//!   residuals are decoded as `rL = rm + rs`, `rR = rm − rs` and added to the delayed L/R.
//!
//! # Smoothing, bypass and switching
//!
//! Audio is processed in sub-blocks of [`SUB_BLOCK`] samples. Drive (as its nominal THD),
//! side drive, Even/Odd (`t`), ceiling `T`, tilt and mix follow their targets through
//! one-pole smoothers ([`SMOOTH_MS`] time constant) updated once per sub-block; `g` is then
//! solved from the smoothed THD and `t` ([`curve::g_for_thd`]), so automating Even/Odd at a
//! fixed Drive keeps the nominal THD constant instead of passing through a mix of the old
//! and new `g`. Drive, ceiling and the wet weight `w` are interpolated linearly per sample
//! (drive and ceiling at the oversampled rate), so drive automation has no zipper steps.
//! Even/Odd and tilt step once per sub-block; a new Even/Odd re-bases the ADAA state on the
//! new antiderivative.
//!
//! The module handles its own click-free bypass: `on = false` fades `w` to 0 over
//! [`FADE_MS`] (linear), after which the wet path is skipped entirely and the output is
//! exactly the delayed input. Turning on, changing the oversampling factor and toggling M/S
//! all go through the same fade: the residual fades out, the wet state is reset and
//! reconfigured, and the residual fades back in. Whenever the wet path starts from a clean
//! state, its first `L` output samples (the filters' response to that start) stay muted and
//! the fade begins only after them. The dry path is never interrupted, so the engine does not
//! need its own crossfade for this stage. Right after [`Saturation::new`] or
//! [`Saturation::reset`] the first parameters apply instantly.
//!
//! # Constants
//!
//! | | |
//! |---|---|
//! | Drive → nominal THD at `u = 4` | `3% · drive^1.5` ([`curve::drive_thd`]), `g` from the closed-form low-order THD ([`curve::drive_to_g`]), for every Even/Odd |
//! | `g` at 10/30/50/100%, EO 50% | 0.0016 / 0.0085 / 0.0184 / 0.0518 |
//! | Even/Odd | `t = 0.577 · EO` |
//! | Tilt shelf | first order, centred on 3 kHz ([`filters::TILT_SHELF_HZ`]) |
//! | DC blocker | first-order high-pass at 5 Hz on the residual |
//! | Smoothing | 20 ms one-pole, sub-blocks of 32 samples; on/off and reconfiguration fade 10 ms |

pub mod curve;
pub mod filters;
mod math;

use crate::oversampling::{MAX_FACTOR_LOG2, Oversampler, RateFamily, latency_samples};
use crate::params::EngineParams;
use crate::util::db_to_lin;
use curve::{Adaa1, Curve, Shape};
use filters::FirstOrder;

/// Parameters are smoothed and applied once per sub-block of this many base-rate samples.
pub const SUB_BLOCK: usize = 32;

/// Time constant of the parameter smoothers, ms.
pub const SMOOTH_MS: f64 = 20.0;

/// Duration of the on/off and reconfiguration fade, ms.
pub const FADE_MS: f64 = 10.0;

/// Smallest drive used inside the oversampled loop (avoids dividing by 0 while the drive
/// ramps from or to 0; the residual there is below -180 dB).
const G_FLOOR: f64 = 1e-9;

/// Saturation parameters in plain units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SaturationParams {
    /// Module on. Off fades the residual out; the output is then the delayed input.
    pub on: bool,
    /// Drive, percent, `0..=100`. Nominal THD of a sine 12 dB over the ceiling is
    /// `3% · drive^1.5` ([`curve::drive_thd`]).
    pub drive: f32,
    /// Highs saturate less by this amount, dB, `0..=6`.
    pub tilt_db: f32,
    /// Even/odd balance, percent, `0..=100`.
    pub even_odd: f32,
    /// Dry/wet, percent, `0..=100`.
    pub mix: f32,
    /// Extra side drive in M/S mode, dB, `-12..=12`.
    pub side_db: f32,
    /// Saturate mid and side separately.
    pub mid_side: bool,
    /// Ceiling `T` in dBFS: `u = x / T`.
    pub ceiling_db: f32,
}

impl SaturationParams {
    /// The saturation part of the engine parameters.
    pub fn from_engine(p: &EngineParams) -> Self {
        Self {
            on: p.sat_on,
            drive: p.sat_amount,
            tilt_db: p.sat_tilt_db,
            even_odd: p.sat_character,
            mix: p.sat_mix,
            side_db: p.sat_side_db,
            mid_side: p.mid_side,
            ceiling_db: p.ceiling_db,
        }
    }

    /// The curve used for the mid (or both L/R) channel.
    pub fn curve(&self) -> Curve {
        Curve::from_settings(f64::from(self.drive), f64::from(self.even_odd))
    }
}

impl From<&EngineParams> for SaturationParams {
    fn from(p: &EngineParams) -> Self {
        Self::from_engine(p)
    }
}

impl Default for SaturationParams {
    fn default() -> Self {
        Self::from_engine(&EngineParams::default())
    }
}

/// The static transfer curve `x ↦ y` for the GUI's CURVE tab, in linear units: the
/// steady-state, low-frequency response of the mid (or L/R) channel, without tilt, DC
/// blocking or memory. `y = x + mix · (T·f(x/T) − x)`, or `x` when the module is off.
pub fn transfer(x: f32, p: &SaturationParams) -> f32 {
    if !p.on {
        return x;
    }
    let t_lin = f64::from(db_to_lin(p.ceiling_db));
    let x = f64::from(x);
    let mix = (f64::from(p.mix) / 100.0).clamp(0.0, 1.0);
    (x + mix * t_lin * p.curve().h(x / t_lin)) as f32
}

/// Integer delay of the dry path, in place.
#[derive(Debug, Clone)]
struct Delay {
    buf: Vec<f32>,
    pos: usize,
}

impl Delay {
    fn new(len: usize) -> Self {
        Self {
            buf: vec![0.0; len],
            pos: 0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    fn process(&mut self, block: &mut [f32]) {
        let len = self.buf.len();
        if len == 0 {
            return;
        }
        for s in block {
            std::mem::swap(s, &mut self.buf[self.pos]);
            self.pos += 1;
            if self.pos == len {
                self.pos = 0;
            }
        }
    }
}

/// Wet-path state of one channel (L, R, M or S).
#[derive(Debug, Clone)]
struct Channel {
    os: Oversampler,
    pre: FirstOrder,
    dc: FirstOrder,
    de: FirstOrder,
    adaa: Adaa1,
    shape: Shape,
    dry: Delay,
    /// Oversampled `v = g·x/T` and `Ψ(v)` of one sub-block.
    v: Vec<f64>,
    p: Vec<f64>,
}

impl Channel {
    fn reset_wet(&mut self) {
        self.os.reset();
        self.pre.reset();
        self.dc.reset();
        self.de.reset();
        self.adaa.reset();
    }
}

/// Smoothed (or target) control values.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Controls {
    /// Nominal THD of the Drive setting ([`curve::drive_thd`]).
    thd: f64,
    /// Drive of the mid / L / R curve: always `g_for_thd(thd, t)`.
    g: f64,
    /// Linear side-drive factor.
    side: f64,
    t: f64,
    /// Ceiling, linear.
    ceiling: f64,
    tilt_db: f64,
    mix: f64,
}

impl Controls {
    /// No drive, no mix; replaced by the first `set_params`.
    const NEUTRAL: Self = Self {
        thd: 0.0,
        g: 0.0,
        side: 1.0,
        t: 0.0,
        ceiling: 1.0,
        tilt_db: 0.0,
        mix: 0.0,
    };

    /// Drive of channel `index` (1 is the side in M/S mode).
    fn g(&self, index: usize, mid_side: bool) -> f64 {
        if index == 1 && mid_side {
            self.g * self.side
        } else {
            self.g
        }
    }

    /// Whether every channel's curve is the identity.
    fn is_identity(&self, mid_side: bool) -> bool {
        self.g(0, mid_side).max(self.g(1, mid_side)) < curve::MIN_G
    }

    fn smooth_towards(&mut self, target: &Controls, coef: f64) {
        fn step(v: &mut f64, target: f64, coef: f64, snap: f64) {
            let d = target - *v;
            if d.abs() <= snap {
                *v = target;
            } else {
                *v += coef * d;
            }
        }
        let (thd, t) = (self.thd, self.t);
        step(&mut self.thd, target.thd, coef, 1e-9);
        step(&mut self.side, target.side, coef, 1e-7);
        step(&mut self.t, target.t, coef, 1e-7);
        if (self.thd, self.t) == (target.thd, target.t) {
            self.g = target.g;
        } else if (self.thd, self.t) != (thd, t) {
            self.g = curve::g_for_thd(self.thd, self.t);
        }
        step(&mut self.ceiling, target.ceiling, coef, 1e-7);
        step(&mut self.tilt_db, target.tilt_db, coef, 1e-6);
        step(&mut self.mix, target.mix, coef, 1e-7);
    }
}

/// The saturation stage (stereo, in place).
///
/// Lifecycle: [`Saturation::new`] allocates everything (oversampling chains for every factor
/// up to 16x); [`Saturation::set_params`], [`Saturation::set_oversampling`],
/// [`Saturation::process`] and [`Saturation::reset`] are real-time safe.
#[derive(Debug, Clone)]
pub struct Saturation {
    sample_rate: f64,
    max_block: usize,
    latency: usize,
    ch: [Channel; 2],

    target: Controls,
    current: Controls,
    on: bool,
    /// M/S requested by the parameters, and M/S the wet state is configured for.
    mid_side_target: bool,
    mid_side: bool,
    /// Requested and active oversampling factor.
    factor_target: u32,
    factor: u32,
    /// On/off fade, `0..=1`.
    gate: f64,
    /// Whether the wet path ran in the previous sub-block (its state is live).
    wet_live: bool,
    /// True after `new`/`reset` until the first `process`: parameters apply instantly.
    fresh: bool,
    /// Samples left before a freshly started wet path produces real output.
    warmup: usize,
    /// Per-sample decay of the one-pole smoothers, and gate increment per sample.
    smooth_decay: f64,
    gate_step: f64,
    /// Cache of the (drive, Even/Odd) → (THD, g) solve.
    drive_cache: (f32, f32, f64, f64),
}

impl Saturation {
    /// Allocates a stage for `sample_rate` and blocks of up to `max_block` frames (longer
    /// blocks are handled too). The oversampling factor starts at 8x.
    pub fn new(sample_rate: f32, max_block: usize) -> Self {
        let family = RateFamily::from_sample_rate(sample_rate);
        let latency = latency_samples(family);
        let fs = f64::from(sample_rate);
        let channel = || Channel {
            os: Oversampler::new(family, MAX_FACTOR_LOG2, SUB_BLOCK),
            pre: FirstOrder::identity(),
            dc: FirstOrder::dc_blocker(fs),
            de: FirstOrder::identity(),
            adaa: Adaa1::new(),
            shape: Shape::default(),
            dry: Delay::new(latency),
            v: vec![0.0; SUB_BLOCK << MAX_FACTOR_LOG2],
            p: vec![0.0; SUB_BLOCK << MAX_FACTOR_LOG2],
        };
        let defaults = SaturationParams::default();
        let mut s = Self {
            sample_rate: fs,
            max_block: max_block.max(1),
            latency,
            ch: [channel(), channel()],
            target: Controls::NEUTRAL,
            current: Controls::NEUTRAL,
            on: false,
            mid_side_target: false,
            mid_side: false,
            factor_target: 8,
            factor: 8,
            gate: 0.0,
            wet_live: false,
            fresh: true,
            warmup: 0,
            smooth_decay: (-1.0 / (SMOOTH_MS * 1e-3 * fs)).exp(),
            gate_step: 1.0 / (FADE_MS * 1e-3 * fs),
            drive_cache: (f32::NAN, f32::NAN, 0.0, 0.0),
        };
        s.set_params(&defaults);
        s
    }

    /// The sample rate this stage was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate as f32
    }

    /// The block size passed to [`Saturation::new`].
    pub fn max_block(&self) -> usize {
        self.max_block
    }

    /// Latency in samples: the oversampling round trip, padded to 16x, so it is the same for
    /// every factor (44 at 48 kHz, 73 at 44.1 kHz).
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// The oversampling factor currently running (a requested change takes effect after the
    /// fade-out).
    pub fn oversampling(&self) -> u32 {
        self.factor
    }

    /// Sets the targets. Cheap and real-time safe: `g` is recomputed only when Drive or
    /// Even/Odd change.
    pub fn set_params(&mut self, p: &SaturationParams) {
        let finite = |v: f32, fallback: f64| {
            if v.is_finite() {
                f64::from(v)
            } else {
                fallback
            }
        };
        let t = curve::even_odd_to_t(finite(p.even_odd, 0.0));
        let (drive, eo, ..) = self.drive_cache;
        if p.drive.to_bits() != drive.to_bits() || p.even_odd.to_bits() != eo.to_bits() {
            let thd = curve::drive_thd(finite(p.drive, 0.0));
            self.drive_cache = (p.drive, p.even_odd, thd, curve::g_for_thd(thd, t));
        }
        self.target = Controls {
            thd: self.drive_cache.2,
            g: self.drive_cache.3,
            side: 10f64.powf(finite(p.side_db, 0.0).clamp(-24.0, 24.0) / 20.0),
            t,
            ceiling: 10f64.powf(finite(p.ceiling_db, 0.0).clamp(-60.0, 24.0) / 20.0),
            tilt_db: finite(p.tilt_db, 0.0).clamp(0.0, 12.0),
            mix: (finite(p.mix, 0.0) / 100.0).clamp(0.0, 1.0),
        };
        self.on = p.on;
        self.mid_side_target = p.mid_side;
        if self.fresh {
            self.snap();
        }
    }

    /// Selects the oversampling factor (1, 2, 4, 8 or 16; other values round down to a power
    /// of two, clamped to 1..=16). The factor is the effective one
    /// ([`Oversampling::effective_factor`](crate::Oversampling::effective_factor)). Real-time
    /// safe; the switch happens behind a fade (see the module docs). Latency does not change.
    pub fn set_oversampling(&mut self, factor: u32) {
        self.factor_target = 1 << factor.clamp(1, 1 << MAX_FACTOR_LOG2).ilog2();
        if self.fresh {
            self.snap();
        }
    }

    /// Clears all state. The next parameters apply without smoothing. Real-time safe.
    pub fn reset(&mut self) {
        for ch in &mut self.ch {
            ch.reset_wet();
            ch.dry.reset();
        }
        self.fresh = true;
        self.snap();
    }

    /// Jumps every smoother and the fade to its target and applies pending reconfiguration.
    fn snap(&mut self) {
        self.current = self.target;
        self.gate = if self.on { 1.0 } else { 0.0 };
        self.reconfigure();
    }

    fn reconfigure(&mut self) {
        self.factor = self.factor_target;
        self.mid_side = self.mid_side_target;
        for ch in &mut self.ch {
            ch.reset_wet();
        }
        self.wet_live = false;
        self.apply_controls();
    }

    /// Pushes the smoothed tilt and Even/Odd into the filters and shapes, re-basing ADAA when
    /// the shape changes. Drive and ceiling are applied per oversampled sample in
    /// `process_sub_block`.
    fn apply_controls(&mut self) {
        let c = self.current;
        let shape = Shape::new(c.t);
        for ch in &mut self.ch {
            ch.pre.set_shelf(-c.tilt_db, self.sample_rate);
            ch.de.set_shelf(c.tilt_db, self.sample_rate);
            if shape != ch.shape {
                ch.shape = shape;
                ch.adaa.retune(&shape);
            }
        }
    }

    /// Processes a stereo block in place. The output is delayed by
    /// [`Saturation::latency_samples`]. Slices of different lengths process the shorter
    /// length.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let mut start = 0;
        while start < n {
            let end = (start + SUB_BLOCK).min(n);
            self.process_sub_block(&mut left[start..end], &mut right[start..end]);
            start = end;
        }
        self.fresh = false;
    }

    /// Advances the fade and the smoothers by `n` samples and pushes changed controls into
    /// the wet path.
    fn advance_controls(&mut self, n: usize, gate_on: bool) {
        let step = self.gate_step * n as f64;
        self.gate = if gate_on {
            (self.gate + step).min(1.0)
        } else {
            (self.gate - step).max(0.0)
        };
        let previous = self.current;
        let coef = 1.0 - self.smooth_decay.powi(n as i32);
        self.current.smooth_towards(&self.target, coef);
        if (self.current.t, self.current.tilt_db) != (previous.t, previous.tilt_db) {
            self.apply_controls();
        }
    }

    fn process_sub_block(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len();
        debug_assert!(n <= SUB_BLOCK && right.len() == n);

        // Reconfiguration waits until the residual has faded out.
        let pending = self.factor_target != self.factor || self.mid_side_target != self.mid_side;
        if pending && self.gate == 0.0 {
            self.reconfigure();
        }
        let pending = self.factor_target != self.factor || self.mid_side_target != self.mid_side;
        let gate_on = self.on && !pending;

        let mut input = [[0.0f32; SUB_BLOCK]; 2];
        input[0][..n].copy_from_slice(left);
        input[1][..n].copy_from_slice(right);
        self.ch[0].dry.process(left);
        self.ch[1].dry.process(right);

        // Whether the residual is (or is about to be) added.
        let wanted = (gate_on || self.gate > 0.0)
            && (self.target.mix > 0.0 || self.current.mix > 0.0)
            && !(self.target.is_identity(self.mid_side) && self.current.is_identity(self.mid_side));
        if wanted && !self.wet_live {
            // Start from a clean state. The first `latency` output samples of the wet path
            // only carry the filters' response to that start, so the residual stays muted
            // and the controls stay frozen until real output arrives; then the fade starts.
            for ch in &mut self.ch {
                ch.reset_wet();
            }
            self.wet_live = true;
            self.warmup = self.latency + 1;
        }
        if !wanted {
            self.wet_live = false;
            self.warmup = 0;
        }

        let start = self.current;
        let (w0, w1) = if self.warmup > 0 {
            self.warmup = self.warmup.saturating_sub(n);
            (0.0, 0.0)
        } else {
            let w0 = self.gate * self.current.mix;
            self.advance_controls(n, gate_on);
            (w0, self.gate * self.current.mix)
        };
        let end = self.current;
        if !wanted {
            return;
        }

        if self.mid_side {
            let [l, r] = &mut input;
            for (l, r) in l.iter_mut().zip(r.iter_mut()) {
                (*l, *r) = (0.5 * (*l + *r), 0.5 * (*l - *r));
            }
        }

        let mut residual = [[0.0f32; SUB_BLOCK]; 2];
        for (c, ch) in self.ch.iter_mut().enumerate() {
            let Channel {
                os,
                pre,
                dc,
                de,
                adaa,
                shape,
                v,
                p,
                ..
            } = ch;
            let x = &mut input[c][..n];
            for s in x.iter_mut() {
                *s = pre.process(f64::from(*s)) as f32;
            }
            let up = os.process_up(x, self.factor);
            // Drive and ceiling move linearly across the sub-block, per oversampled sample:
            // v = g·x/T, residual = (T/g)·ADAA(ψ)(v).
            let (g0, g1) = (start.g(c, self.mid_side), end.g(c, self.mid_side));
            let (t0, t1) = (start.ceiling, end.ceiling);
            let m = up.len();
            let (v, p) = (&mut v[..m], &mut p[..m]);
            if g0 == g1 && t0 == t1 {
                let g = g0.max(G_FLOOR);
                let (gain_in, gain_out) = (g / t0, t0 / g);
                for (v, &s) in v.iter_mut().zip(up.iter()) {
                    *v = f64::from(s) * gain_in;
                }
                shape.big_psi_block(v, p);
                for ((s, &v), &p) in up.iter_mut().zip(v.iter()).zip(p.iter()) {
                    *s = (adaa.process_with(shape, v, p, g) * gain_out) as f32;
                }
            } else {
                let step = 1.0 / m as f64;
                let at = |i: usize| {
                    let frac = (i + 1) as f64 * step;
                    let g = (g0 + (g1 - g0) * frac).max(G_FLOOR);
                    (g, t0 + (t1 - t0) * frac)
                };
                for (i, (v, &s)) in v.iter_mut().zip(up.iter()).enumerate() {
                    let (g, ceiling) = at(i);
                    *v = f64::from(s) * g / ceiling;
                }
                shape.big_psi_block(v, p);
                for (i, ((s, &v), &p)) in up.iter_mut().zip(v.iter()).zip(p.iter()).enumerate() {
                    let (g, ceiling) = at(i);
                    *s = (adaa.process_with(shape, v, p, g) * ceiling / g) as f32;
                }
            }
            let r = &mut residual[c][..n];
            os.process_down(r);
            let dw = (w1 - w0) / n as f64;
            for (i, s) in r.iter_mut().enumerate() {
                let w = w0 + dw * (i + 1) as f64;
                *s = (w * de.process(dc.process(f64::from(*s)))) as f32;
            }
        }

        let [r0, r1] = &residual;
        let frames = left.iter_mut().zip(right.iter_mut()).zip(r0.iter().zip(r1));
        if self.mid_side {
            for ((l, r), (&a, &b)) in frames {
                *l += a + b;
                *r += a - b;
            }
        } else {
            for ((l, r), (&a, &b)) in frames {
                *l += a;
                *r += b;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Nominal THD of `(g, t)` at [`curve::DRIVE_REF_U`] (the estimate `g_for_thd` inverts).
    fn nominal_thd(g: f64, t: f64) -> f64 {
        let x = (g * curve::DRIVE_REF_U).powi(2);
        ((0.5 * t).powi(2) * x + (0.25 * (1.0 / 3.0 - t * t)).powi(2) * x * x).sqrt()
    }

    /// Automating Even/Odd at a fixed Drive keeps the nominal THD: `g` is solved from the
    /// smoothed THD and `t`, not smoothed on its own (which bumped the THD mid-transition).
    #[test]
    fn even_odd_automation_keeps_the_drive_thd() {
        let mut sat = Saturation::new(48_000.0, 512);
        let mut p = SaturationParams {
            on: true,
            drive: 100.0,
            even_odd: 0.0,
            mix: 100.0,
            ..SaturationParams::default()
        };
        sat.set_params(&p);
        let (mut l, mut r) = (vec![0.0_f32; 256], vec![0.0_f32; 256]);
        sat.process(&mut l, &mut r);
        let thd = curve::drive_thd(100.0);
        for eo in [50.0, 0.0, 100.0, 20.0] {
            p.even_odd = eo;
            sat.set_params(&p);
            let mut moved = false;
            for _ in 0..120 {
                sat.process(&mut l, &mut r);
                let c = sat.current;
                moved |= c.t != sat.target.t;
                let err = nominal_thd(c.g, c.t) / thd - 1.0;
                assert!(err.abs() < 1e-9, "EO {eo}, t {}: THD off by {err:e}", c.t);
            }
            assert!(moved);
            assert_eq!(sat.current, sat.target, "EO {eo}");
        }
    }
}
