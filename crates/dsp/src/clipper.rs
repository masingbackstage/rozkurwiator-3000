//! Detail clipper and trim (M3, PLAN.md §3).
//!
//! # Ride and reserve
//!
//! Per channel, with `T` the ceiling:
//!
//! ```text
//! L = LP(x, 1.2 kHz, linear phase), xd = delay(x), H = xd − L               (base rate)
//! ride = r·tanh(H / r),  r = ρ·T,  ρ = 0.30·DETAIL                         ┐
//! b    = xd − ride                                                          │ oversampled
//! env± = hold + box lookahead envelope of ±ride (1 ms)                      │
//! c±   = clamp(min(T − 1.06·env±, c±_sym), T/4, T)                          │
//! e    = c·g(b / c)     (g = f − identity: the clip's residual, ADAA1)      ┘
//! y1   = x_aligned + HP5Hz(↓e)  ─►  trim  ─►  out
//! ```
//!
//! Quiet highs `H` ride over the clipper inside a budget `r`; the body `b` is clipped at a
//! threshold lowered by an envelope of the ride, so `clip(b) + ride` stays under `T`. Where
//! the body is not clipped the output is exactly the delayed input. DETAIL 0% (`r = 0`) is an
//! ordinary clipper.
//!
//! - The split ([`split`]) runs at base rate. `xd` and `H` are upsampled by two
//!   [`Oversampler`]s; the ride, envelope and clip run at the oversampled rate, and only the
//!   clip's error `e` is decimated (residual form), so clean audio is only delayed.
//! - The ride's nonlinearity runs as `q(h) = h − r·tanh(h/r)` with ADAA1
//!   (`Q(h) = h²/2 − r²·ln cosh(h/r)`, from a lookup table: [`ride`]), and the clip residual
//!   with ADAA1 on its antiderivative ([`shape`]). Plain ADAA1 delays its output by half a
//!   sample, which in residual form leaves `½·Δx` of the signal unclipped (+1.5 dB peaks on
//!   a clipped 7 kHz tone at 8x). Both stages therefore average two consecutive ADAA1
//!   outputs, which is centred on the current sample (zero phase) and leaves only `¼·Δ²x`
//!   for the trim.
//! - The envelope runs at the oversampled rate, so it covers the ride exactly at every
//!   oversampled sample. Ride, body and thresholds share one delay of [`ENV_MS`].
//! - SYMMETRY gives separate positive and negative thresholds; the curve is
//!   `c₊·f(b/c₊)` for `b ≥ 0` and `c₋·f(b/c₋)` below. DC is removed from the error only
//!   (first-order high-pass at [`DC_BLOCK_HZ`]).
//! - SHAPE selects σ ([`shape::sigma_for_shape`]) and a set of [`ShapeTables`]. A change
//!   rebuilds the tables into a spare slot and crossfades the error over [`SHAPE_FADE_MS`].
//!   By default `set_params` rebuilds on the calling thread when σ moves by more than
//!   [`SHAPE_REBUILD_STEP`] (about a millisecond of CPU, no allocation). With
//!   [`DetailClipper::set_external_tables`] (the plugin) the caller builds them on a
//!   background thread and hands them in with [`DetailClipper::install_shape_tables`].
//!
//! # Trim
//!
//! [`trim::Trim`] follows the clipper: a 0.5 ms additive lookahead correction driven by the
//! BS.1770 4x true-peak detector, with a gain fallback, removes the overshoot (Gibbs ripple,
//! and the `¼·Δ²x` above) that the decimation filter leaves. Target: [`TRIM_MARGIN_DB`]
//! below `T`. Sample peaks never exceed it; the 4x true peak stays within 0.03 dB of it at
//! 2x–16x and 0.25 dB at 1x.
//!
//! # Latency
//!
//! `split (2 ms) + envelope (1 ms) + oversampling round trip + trim (0.5 ms + 5)`, constant
//! for a sample rate (any oversampling factor, any parameters): 217 samples (4.52 ms) at
//! 48 kHz, 232 (5.26 ms) at 44.1 kHz.

pub mod envelope;
pub mod ride;
pub mod shape;
mod sigma_table;
pub mod split;
pub mod trim;

pub use ride::RideTable;
pub use shape::{ShapeTables, sigma_for_shape};
pub use trim::Trim;

use crate::oversampling::{MAX_FACTOR_LOG2, Oversampler, RateFamily, latency_samples};
use crate::params::EngineParams;
use crate::util::{DelayLine, db_to_lin, flush_denormal_f64};
use envelope::HoldBox;
use split::Split;

/// ρ at DETAIL 100%: the ride budget as a fraction of the ceiling.
pub const DETAIL_RHO: f64 = 0.30;
/// Lookahead and ramp of the ride envelope, ms.
pub const ENV_MS: f64 = 1.0;
/// The body threshold is lowered by this multiple of the ride envelope.
pub const ENV_MARGIN: f64 = 1.06;
/// Lowest body threshold, as a fraction of the ceiling.
pub const MIN_THRESHOLD: f64 = 0.25;
/// SYMMETRY ±100% lowers one side's threshold by this much, dB.
pub const SYMMETRY_DB: f64 = 6.0;
/// Corner of the high-pass that removes DC from the clip error, Hz.
pub const DC_BLOCK_HZ: f64 = 5.0;
/// The trim's target sits this far below the ceiling, dB.
pub const TRIM_MARGIN_DB: f32 = 0.0001;
/// Crossfade between shape tables, ms.
pub const SHAPE_FADE_MS: f64 = 10.0;
/// σ change that triggers a table rebuild in [`DetailClipper::set_params`].
pub const SHAPE_REBUILD_STEP: f64 = 0.005;
/// Fade of the clip error when the module is switched on or off or the oversampling factor
/// changes, ms.
pub const FADE_MS: f64 = 10.0;
/// Below this step (in the signal's units) ADAA1 falls back to the midpoint value.
const ADAA_EPS: f64 = 1e-6;

/// Clipper parameters in plain units (the same as [`EngineParams`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipperParams {
    /// Module on. Off passes the input, delayed by the constant latency.
    pub on: bool,
    /// Ceiling and clip threshold `T`, dBFS.
    pub ceiling_db: f32,
    /// SHAPE, percent: 0 smoothest (erf-like), 100 hard clip.
    pub shape: f32,
    /// DETAIL, percent: 0 is an ordinary clipper.
    pub detail: f32,
    /// SYMMETRY, percent, `-100..=100`. Positive values lower the positive threshold.
    pub symmetry: f32,
}

impl ClipperParams {
    /// Picks the clipper's fields out of the engine parameters.
    pub fn from_engine(p: &EngineParams) -> Self {
        Self {
            on: p.clip_on,
            ceiling_db: p.ceiling_db,
            shape: p.clip_shape,
            detail: p.clip_detail,
            symmetry: p.clip_symmetry,
        }
    }

    /// Positive and negative thresholds from the ceiling and SYMMETRY, linear.
    pub fn symmetric_thresholds(&self) -> (f64, f64) {
        let t = f64::from(db_to_lin(self.ceiling_db));
        let a = f64::from(self.symmetry / 100.0).clamp(-1.0, 1.0);
        let lower = |amount: f64| t * 10f64.powf(-SYMMETRY_DB * amount / 20.0);
        (lower(a.max(0.0)), lower((-a).max(0.0)))
    }
}

impl Default for ClipperParams {
    fn default() -> Self {
        Self::from_engine(&EngineParams::default())
    }
}

impl From<&EngineParams> for ClipperParams {
    fn from(p: &EngineParams) -> Self {
        Self::from_engine(p)
    }
}

/// The static curve for the GUI: output for a steady input `x` (linear) with the given SHAPE,
/// SYMMETRY and ceiling. DETAIL does not change the static curve.
pub fn transfer(x: f32, p: &ClipperParams) -> f32 {
    if !p.on {
        return x;
    }
    let (cp, cn) = p.symmetric_thresholds();
    let c = if x >= 0.0 { cp } else { cn };
    (c * shape::curve(f64::from(x) / c, sigma_for_shape(p.shape))) as f32
}

/// Per-block values derived from [`ClipperParams`].
#[derive(Debug, Clone, Copy)]
struct Derived {
    t: f64,
    /// Ride budget `r = ρ·T`; 0 disables the ride.
    r: f64,
    cp_sym: f64,
    cn_sym: f64,
    trim_target: f32,
}

impl Derived {
    fn new(p: &ClipperParams) -> Self {
        let t = f64::from(db_to_lin(p.ceiling_db));
        let (cp_sym, cn_sym) = p.symmetric_thresholds();
        let detail = f64::from(p.detail / 100.0).clamp(0.0, 1.0);
        Self {
            t,
            r: DETAIL_RHO * detail * t,
            cp_sym,
            cn_sym,
            trim_target: db_to_lin(p.ceiling_db - TRIM_MARGIN_DB),
        }
    }

    #[inline]
    fn thresholds(&self, env_p: f64, env_n: f64) -> (f64, f64) {
        let lo = MIN_THRESHOLD * self.t;
        (
            (self.t - ENV_MARGIN * env_p)
                .min(self.cp_sym)
                .clamp(lo, self.t),
            (self.t - ENV_MARGIN * env_n)
                .min(self.cn_sym)
                .clamp(lo, self.t),
        )
    }
}

/// Antiderivative of the asymmetric clip residual `c·g(b/c)` (`c = c₊` for `b ≥ 0`, else
/// `c₋`). Continuous at 0 because `G(0) = 0`.
#[inline]
fn clip_antiderivative(b: f64, cp: f64, cn: f64, tab: &ShapeTables) -> f64 {
    let c = if b >= 0.0 { cp } else { cn };
    let u = b / c;
    if tab.is_hard() {
        let a = u.abs();
        if a <= 1.0 {
            0.0
        } else {
            c * c * (a - 0.5 - 0.5 * u * u)
        }
    } else {
        c * c * tab.antiderivative(u)
    }
}

/// The asymmetric clip residual `c·g(b/c)`.
#[inline]
fn clip_residual(b: f64, cp: f64, cn: f64, tab: &ShapeTables) -> f64 {
    let c = if b >= 0.0 { cp } else { cn };
    if tab.is_hard() {
        b.clamp(-c, c) - b
    } else {
        c * tab.residual(b / c)
    }
}

/// ADAA1 of the clip residual `c·g(b/c)` over the segment `[b0, b1]`, thresholds held.
///
/// The caller averages two consecutive outputs, which centres the result on the sample
/// between the segments (plain ADAA1 lags by half a sample, and in residual form that lag
/// lets `½·Δb` through unclipped). What remains is `¼·Δ²b`, which the trim takes out. A
/// first-order consistency term `(tri(b) − b)·k̄` would cancel it too, but it measured 3–10 dB
/// more aliasing (8x sweep: hard -69 vs -72 dB, SHAPE 75% DETAIL 100% -78 vs -84 dB; 1x
/// hard -16 vs -26 dB), so it is not used.
#[inline]
fn clip_adaa(b0: f64, b1: f64, cp: f64, cn: f64, tab: &ShapeTables, cache: &mut AntiCache) -> f64 {
    let d = b1 - b0;
    if d.abs() > ADAA_EPS {
        let sigma = tab.sigma();
        let g0 = if cache.key == [b0, cp, cn, sigma] {
            cache.value
        } else {
            clip_antiderivative(b0, cp, cn, tab)
        };
        let g1 = clip_antiderivative(b1, cp, cn, tab);
        *cache = AntiCache {
            key: [b1, cp, cn, sigma],
            value: g1,
        };
        (g1 - g0) / d
    } else {
        cache.key[0] = f64::NAN;
        clip_residual(0.5 * (b0 + b1), cp, cn, tab)
    }
}

/// The last clip antiderivative evaluated, keyed by `(b, c₊, c₋, σ)`: with steady
/// thresholds each oversampled sample needs one table evaluation instead of two.
#[derive(Debug, Clone, Copy)]
struct AntiCache {
    key: [f64; 4],
    value: f64,
}

impl AntiCache {
    const EMPTY: Self = Self {
        key: [f64::NAN; 4],
        value: 0.0,
    };
}

/// Crossfade state between the two shape table slots, for one block.
#[derive(Debug, Clone, Copy)]
struct Fade<'a> {
    cur: &'a ShapeTables,
    /// The table being faded in, and the fade position at the block start and per sample.
    next: Option<(&'a ShapeTables, f64, f64)>,
    cur_slot: usize,
}

/// One channel of the clipper (without the trim).
#[derive(Debug, Clone)]
struct Channel {
    split: Split,
    /// Upsamples `xd` and decimates the clip error.
    os_x: Oversampler,
    /// Upsamples `H`.
    os_h: Oversampler,
    /// Input delayed by the clipper's latency.
    dry: DelayLine,
    xd: Vec<f32>,
    high: Vec<f32>,
    err: Vec<f32>,
    // Oversampled-rate state.
    x_prev: f32,
    h_prev: f64,
    q_adaa_prev: f64,
    env_p: HoldBox,
    env_n: HoldBox,
    /// Delay of the body `b` that aligns it with the envelope.
    bdelay: Vec<f32>,
    bpos: usize,
    blen: usize,
    b_prev: f64,
    /// Previous clip ADAA1 output for each table slot.
    clip_adaa_prev: [f64; 2],
    anti_cache: [AntiCache; 2],
    /// DC blocker on the decimated error.
    hp_x1: f64,
    hp_y1: f64,
    ride_on: bool,
}

impl Channel {
    fn new(sample_rate: f32, max_block: usize, env_base: usize) -> Self {
        let family = RateFamily::from_sample_rate(sample_rate);
        let split = Split::new(sample_rate, max_block);
        let max_os = env_base << MAX_FACTOR_LOG2;
        let mut dry = DelayLine::new();
        let lat = split.delay() + env_base + latency_samples(family);
        dry.allocate(lat);
        dry.set_delay(lat);
        Self {
            split,
            os_x: Oversampler::new(family, MAX_FACTOR_LOG2, max_block),
            os_h: Oversampler::new(family, MAX_FACTOR_LOG2, max_block),
            dry,
            xd: vec![0.0; max_block],
            high: vec![0.0; max_block],
            err: vec![0.0; max_block],
            x_prev: 0.0,
            h_prev: 0.0,
            q_adaa_prev: 0.0,
            env_p: HoldBox::new(max_os + 1),
            env_n: HoldBox::new(max_os + 1),
            bdelay: vec![0.0; max_os],
            bpos: 0,
            blen: 0,
            b_prev: 0.0,
            clip_adaa_prev: [0.0; 2],
            anti_cache: [AntiCache::EMPTY; 2],
            hp_x1: 0.0,
            hp_y1: 0.0,
            ride_on: false,
        }
    }

    /// Sets the oversampled envelope window (`env_os = ENV_MS` in oversampled samples) and
    /// clears the oversampled state.
    ///
    /// Delays at the oversampled rate: the ride's averaged ADAA1 is centred one sample back,
    /// `b` is delayed by `env_os − 2`, and the clip's averaged ADAA1 one more sample, so the
    /// error lines up with the input delayed by exactly `env_os` (`ENV_MS` at base rate).
    /// The envelope (hold `env_os + 1`, box `env_os − 1`) then covers the ride at the three
    /// body samples each error sample uses.
    fn configure(&mut self, env_os: usize) {
        let env_os = env_os.max(3);
        self.env_p.set_lengths(env_os + 1, env_os - 1);
        self.env_n.set_lengths(env_os + 1, env_os - 1);
        self.blen = env_os - 2;
        self.reset_os_state();
    }

    fn reset_os_state(&mut self) {
        self.os_x.reset();
        self.os_h.reset();
        self.x_prev = 0.0;
        self.h_prev = 0.0;
        self.q_adaa_prev = 0.0;
        self.env_p.reset();
        self.env_n.reset();
        self.bdelay.fill(0.0);
        self.bpos = 0;
        self.b_prev = 0.0;
        self.clip_adaa_prev = [0.0; 2];
        self.anti_cache = [AntiCache::EMPTY; 2];
        self.hp_x1 = 0.0;
        self.hp_y1 = 0.0;
    }

    fn reset(&mut self) {
        self.split.reset();
        self.dry.reset();
        self.reset_os_state();
    }

    /// While the clipper is off: keep the split's history and the dry delay running.
    fn idle(&mut self, x: &mut [f32]) {
        self.split.push_only(x);
        for s in x {
            *s = self.dry.process(*s);
        }
    }

    /// Clips one block (at most `max_block` frames) in place.
    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        x: &mut [f32],
        factor: u32,
        d: &Derived,
        fade: Fade,
        hp_r: f64,
        rt: &RideTable,
        weights: &[f32],
    ) {
        let n = x.len();
        let ride = d.r > 0.0;
        if ride != self.ride_on {
            // The ride's state is stale (or about to be unused): start it from silence.
            self.ride_on = ride;
            self.os_h.reset();
            self.h_prev = 0.0;
            self.q_adaa_prev = 0.0;
            self.env_p.reset();
            self.env_n.reset();
        }
        let high = if ride {
            Some(&mut self.high[..n])
        } else {
            None
        };
        self.split.process(x, &mut self.xd[..n], high);

        let Self {
            os_x,
            os_h,
            xd,
            high,
            x_prev,
            h_prev,
            q_adaa_prev,
            env_p,
            env_n,
            bdelay,
            bpos,
            blen,
            b_prev,
            clip_adaa_prev,
            anti_cache,
            ..
        } = self;
        let xu = os_x.process_up(&xd[..n], factor);
        let hu: &[f32] = if ride {
            os_h.process_up(&high[..n], factor)
        } else {
            &[]
        };
        let r = d.r;
        let inv_r = if ride { 1.0 / r } else { 0.0 };
        let mut q_big_prev = if ride {
            rt.antiderivative(*h_prev, r, inv_r)
        } else {
            0.0
        };
        let blen = *blen;
        let other = 1 - fade.cur_slot;
        for j in 0..xu.len() {
            // Body and ride, centred on the previous oversampled sample.
            let (b, ride_now) = if ride {
                let h1 = f64::from(hu[j]);
                let h0 = *h_prev;
                let q_big = rt.antiderivative(h1, r, inv_r);
                let dh = h1 - h0;
                let a = if dh.abs() > ADAA_EPS {
                    (q_big - q_big_prev) / dh
                } else {
                    rt.residual(0.5 * (h0 + h1), r, inv_r)
                };
                q_big_prev = q_big;
                let q = 0.5 * (a + *q_adaa_prev);
                *q_adaa_prev = a;
                *h_prev = h1;
                let ride_now = h0 - q;
                (f64::from(*x_prev) - ride_now, ride_now)
            } else {
                (f64::from(*x_prev), 0.0)
            };
            *x_prev = xu[j];

            let (cp, cn) = if ride {
                let ep = env_p.process(ride_now.max(0.0));
                let en = env_n.process((-ride_now).max(0.0));
                d.thresholds(ep, en)
            } else {
                (d.cp_sym, d.cn_sym)
            };

            // Body delayed into line with the envelope.
            let bd = if blen == 0 {
                b
            } else {
                let out = f64::from(bdelay[*bpos]);
                bdelay[*bpos] = b as f32;
                *bpos += 1;
                if *bpos == blen {
                    *bpos = 0;
                }
                out
            };

            let a_cur = clip_adaa(*b_prev, bd, cp, cn, fade.cur, &mut anti_cache[0]);
            let e_cur = 0.5 * (a_cur + clip_adaa_prev[fade.cur_slot]);
            clip_adaa_prev[fade.cur_slot] = a_cur;
            let e = if let Some((next, start, step)) = fade.next {
                let a_next = clip_adaa(*b_prev, bd, cp, cn, next, &mut anti_cache[1]);
                let e_next = 0.5 * (a_next + clip_adaa_prev[other]);
                clip_adaa_prev[other] = a_next;
                let alpha = (start + j as f64 * step).min(1.0);
                e_cur + alpha * (e_next - e_cur)
            } else {
                clip_adaa_prev[other] = a_cur;
                e_cur
            };
            *b_prev = bd;
            xu[j] = e as f32;
        }
        self.os_x.process_down(&mut self.err[..n]);

        for ((s, &e), &w) in x.iter_mut().zip(&self.err[..n]).zip(weights) {
            let e = f64::from(e);
            let y = hp_r * (self.hp_y1 + e - self.hp_x1);
            self.hp_x1 = e;
            self.hp_y1 = flush_denormal_f64(y);
            let d = self.dry.process(*s);
            *s = if w == 1.0 {
                d + y as f32
            } else {
                d + w * y as f32
            };
        }
    }
}

/// Stereo detail clipper with trim.
///
/// Lifecycle: [`DetailClipper::new`] allocates everything (all oversampling factors up to
/// 16x, both shape table slots); [`DetailClipper::set_params`],
/// [`DetailClipper::set_oversampling`], [`DetailClipper::process`] and
/// [`DetailClipper::reset`] never allocate.
#[derive(Debug, Clone)]
pub struct DetailClipper {
    sample_rate: f32,
    max_block: usize,
    factor: u32,
    env_base: usize,
    channels: [Channel; 2],
    trims: [Trim; 2],
    /// Input delayed by the full latency, for the gain-reduction meter, and a block of it.
    meter_delay: [DelayLine; 2],
    meter_buf: [Vec<f32>; 2],
    tables: [ShapeTables; 2],
    ride_table: RideTable,
    cur: usize,
    /// Crossfade position (0..1) towards `tables[1 − cur]`, if one is running.
    fade: Option<f64>,
    pending_sigma: Option<f64>,
    params: ClipperParams,
    derived: Derived,
    /// The oversampled path is live (on, or fading out).
    running: bool,
    /// Nothing processed since `new` or `reset`: parameter changes apply without a fade.
    fresh: bool,
    trim_on: bool,
    /// Requested oversampling factor; `factor` follows it once the error has faded out.
    factor_target: u32,
    /// Weight of the clip error and of the trim's correction, `0..=1`.
    gate: f64,
    gate_step: f64,
    /// Samples left before a restarted oversampled path produces valid error.
    warmup: usize,
    warmup_len: usize,
    /// Per-sample gate values of the current chunk.
    weights: Vec<f32>,
    /// Tables are built by the caller ([`DetailClipper::set_external_tables`]).
    external_tables: bool,
    wanted_sigma: f64,
    hp_r: f64,
    latency: usize,
    gr_db: f32,
}

impl DetailClipper {
    /// Allocates a clipper for `sample_rate` and blocks of up to `max_block` frames (longer
    /// blocks are split internally). Starts with default parameters at 1x oversampling.
    pub fn new(sample_rate: f32, max_block: usize) -> Self {
        let max_block = max_block.max(1);
        let env_base = ((ENV_MS * 1e-3 * f64::from(sample_rate)).round() as usize).max(3);
        let channels = [
            Channel::new(sample_rate, max_block, env_base),
            Channel::new(sample_rate, max_block, env_base),
        ];
        let trims = [Trim::new(sample_rate), Trim::new(sample_rate)];
        let latency = channels[0].dry.delay() + trims[0].latency_samples();
        let meter_delay = std::array::from_fn(|_| {
            let mut d = DelayLine::new();
            d.allocate(latency);
            d.set_delay(latency);
            d
        });
        let params = ClipperParams::default();
        let sigma = sigma_for_shape(params.shape);
        let mut clipper = Self {
            sample_rate,
            max_block,
            factor: 1,
            env_base,
            channels,
            trims,
            meter_delay,
            meter_buf: [vec![0.0; max_block], vec![0.0; max_block]],
            tables: [ShapeTables::new(sigma), ShapeTables::new(sigma)],
            ride_table: RideTable::new(),
            cur: 0,
            fade: None,
            pending_sigma: None,
            params,
            derived: Derived::new(&params),
            running: params.on,
            fresh: true,
            trim_on: true,
            factor_target: 1,
            gate: if params.on { 1.0 } else { 0.0 },
            gate_step: 1.0 / (FADE_MS * 1e-3 * f64::from(sample_rate)),
            warmup: 0,
            // The restarted path's start-up transient reaches the output within the
            // oversampling round trip plus the envelope delay.
            warmup_len: latency_samples(RateFamily::from_sample_rate(sample_rate)) + env_base + 4,
            weights: vec![0.0; max_block],
            external_tables: false,
            wanted_sigma: sigma,
            hp_r: (-2.0 * std::f64::consts::PI * DC_BLOCK_HZ / f64::from(sample_rate)).exp(),
            latency,
            gr_db: 0.0,
        };
        clipper.configure();
        clipper
    }

    fn configure(&mut self) {
        let env_os = self.env_base * self.factor as usize;
        for ch in &mut self.channels {
            ch.configure(env_os);
        }
    }

    /// The sample rate this instance was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Updates the parameters. Never allocates. If SHAPE moved σ by more than
    /// [`SHAPE_REBUILD_STEP`] (or reached or left the hard clip), the spare table slot is
    /// rebuilt here and crossfaded in, unless tables are external
    /// ([`DetailClipper::set_external_tables`]).
    pub fn set_params(&mut self, p: &ClipperParams) {
        self.params = *p;
        self.derived = Derived::new(p);
        let sigma = sigma_for_shape(p.shape);
        if self.external_tables {
            self.wanted_sigma = sigma;
            return;
        }
        let latest = self.pending_sigma.unwrap_or(
            self.tables[if self.fade.is_some() {
                1 - self.cur
            } else {
                self.cur
            }]
            .sigma(),
        );
        let hard_change = (sigma == 0.0) != (latest == 0.0);
        if hard_change || (sigma - latest).abs() > SHAPE_REBUILD_STEP {
            self.pending_sigma = Some(sigma);
        }
        self.start_pending_fade();
    }

    fn start_pending_fade(&mut self) {
        if self.fade.is_some() {
            return;
        }
        if let Some(sigma) = self.pending_sigma.take() {
            if self.fresh {
                self.tables[self.cur].rebuild(sigma);
            } else if sigma != self.tables[self.cur].sigma() {
                self.tables[1 - self.cur].rebuild(sigma);
                self.fade = Some(0.0);
            }
        }
    }

    /// Installs tables built elsewhere (for example on a background thread) and crossfades
    /// to them. A crossfade in progress is completed first. Right after [`DetailClipper::new`]
    /// or [`DetailClipper::reset`] the tables replace the current ones without a fade.
    /// Returns the replaced tables so the caller can drop them off the audio thread. Never
    /// allocates.
    pub fn install_shape_tables(&mut self, tables: ShapeTables) -> ShapeTables {
        if self.fresh && self.fade.is_none() {
            self.pending_sigma = None;
            return std::mem::replace(&mut self.tables[self.cur], tables);
        }
        if self.fade.take().is_some() {
            self.cur = 1 - self.cur;
        }
        self.pending_sigma = None;
        let old = std::mem::replace(&mut self.tables[1 - self.cur], tables);
        self.fade = Some(0.0);
        old
    }

    /// Switches table building to the caller: [`DetailClipper::set_params`] then never
    /// rebuilds a table on the calling thread; [`DetailClipper::shape_request`] reports the σ
    /// the current SHAPE needs, and the caller builds it (`ShapeTables::new(σ)`, which
    /// allocates) and hands it in with [`DetailClipper::install_shape_tables`]. The plugin
    /// does this on a background thread. Off by default (offline use rebuilds in place).
    pub fn set_external_tables(&mut self, external: bool) {
        self.external_tables = external;
        if external {
            self.pending_sigma = None;
            self.wanted_sigma = sigma_for_shape(self.params.shape);
        }
    }

    /// Whether tables are built by the caller ([`DetailClipper::set_external_tables`]).
    pub fn external_tables(&self) -> bool {
        self.external_tables
    }

    /// With external tables: the σ that SHAPE asks for, if the tables in use (or being
    /// faded in) differ from it by more than [`SHAPE_REBUILD_STEP`] or one of them is the hard
    /// clip. `None` otherwise, and always `None` without external tables.
    pub fn shape_request(&self) -> Option<f64> {
        if !self.external_tables {
            return None;
        }
        let latest = self.sigma();
        let wanted = self.wanted_sigma;
        let hard_change = (wanted == 0.0) != (latest == 0.0);
        (hard_change || (wanted - latest).abs() > SHAPE_REBUILD_STEP).then_some(wanted)
    }

    /// σ of the curve currently in use (the target of a running crossfade).
    pub fn sigma(&self) -> f64 {
        let slot = if self.fade.is_some() {
            1 - self.cur
        } else {
            self.cur
        };
        self.pending_sigma.unwrap_or(self.tables[slot].sigma())
    }

    /// Sets the effective oversampling factor (1, 2, 4, 8 or 16; see
    /// [`Oversampling::effective_factor`](crate::Oversampling::effective_factor)). Other
    /// values round down to a power of two. A change fades the clip error out over
    /// [`FADE_MS`], restarts the oversampled path at the new factor, waits until its start-up
    /// transient has passed and fades the error back in; the dry path is never interrupted.
    /// Right after [`DetailClipper::new`] or [`DetailClipper::reset`] the factor applies at
    /// once. Latency does not change.
    pub fn set_oversampling(&mut self, factor: u32) {
        self.factor_target = 1u32 << factor.clamp(1, 1 << MAX_FACTOR_LOG2).ilog2();
        if self.fresh && self.factor_target != self.factor {
            self.factor = self.factor_target;
            self.configure();
        }
    }

    /// Enables or disables the trim stage (on by default). With the trim off, the clipper's
    /// output is only delayed by the trim's latency. For tests and analysis; the engine
    /// always runs the trim.
    pub fn set_trim_enabled(&mut self, enabled: bool) {
        self.trim_on = enabled;
    }

    /// The effective oversampling factor in use (a requested change takes effect after the
    /// fade-out).
    pub fn oversampling(&self) -> u32 {
        self.factor
    }

    /// Latency in samples: the same for every factor and parameter at this sample rate.
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// Clears all state. Real-time safe.
    pub fn reset(&mut self) {
        for ch in &mut self.channels {
            ch.reset();
        }
        for t in &mut self.trims {
            t.reset();
        }
        for d in &mut self.meter_delay {
            d.reset();
        }
        if self.fade.take().is_some() {
            self.cur = 1 - self.cur;
        }
        if self.factor_target != self.factor {
            self.factor = self.factor_target;
            self.configure();
        }
        self.fresh = true;
        self.warmup = 0;
        self.gr_db = 0.0;
    }

    /// Largest gain reduction of the last [`DetailClipper::process`] call, dB, positive: the
    /// ratio of the (aligned) input peak to the output peak per channel and chunk, where the
    /// input peak exceeds half the ceiling. Peaks rather than single samples, because the
    /// ride moves zero crossings and a per-sample ratio would explode there.
    pub fn gain_reduction_db(&self) -> f32 {
        self.gr_db
    }

    /// Clips and trims a stereo block in place. The output is delayed by
    /// [`DetailClipper::latency_samples`].
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let mut max_ratio: f32 = 1.0;
        let mut start = 0;
        while start < n {
            let end = (start + self.max_block).min(n);
            let r = self.process_chunk(&mut left[start..end], &mut right[start..end]);
            max_ratio = max_ratio.max(r);
            start = end;
        }
        self.gr_db = 20.0 * max_ratio.log10();
    }

    /// Advances the on/off and reconfiguration gate over `n` samples into `self.weights`.
    fn advance_gate(&mut self, n: usize) {
        let on = self.params.on;
        if self.fresh {
            // First block after new/reset: everything applies at once (the state is silence,
            // which is a valid history for any factor).
            self.gate = if on { 1.0 } else { 0.0 };
            self.running = on;
            self.warmup = 0;
        }
        if self.factor_target != self.factor && self.gate == 0.0 {
            self.factor = self.factor_target;
            self.configure();
            if self.running {
                self.warmup = self.warmup_len;
            }
        }
        let gate_on = on && self.factor_target == self.factor;
        if gate_on && !self.running {
            // Turning on: the oversampled path restarts from silence; its output is muted
            // until the start-up transient has passed, then the error fades in.
            for ch in &mut self.channels {
                ch.reset_os_state();
            }
            self.running = true;
            self.warmup = self.warmup_len;
        }
        for w in &mut self.weights[..n] {
            if self.warmup > 0 {
                self.warmup -= 1;
            } else if gate_on {
                self.gate = (self.gate + self.gate_step).min(1.0);
            } else {
                self.gate = (self.gate - self.gate_step).max(0.0);
            }
            *w = self.gate as f32;
        }
        if !on && self.gate == 0.0 {
            self.running = false;
        }
    }

    fn process_chunk(&mut self, left: &mut [f32], right: &mut [f32]) -> f32 {
        let n = left.len();
        self.advance_gate(n);
        // Still live while any sample of the chunk carries error (the gate may have reached 0
        // inside it) or while warming up.
        let on = self.running || self.weights[..n].iter().any(|&w| w > 0.0);
        self.start_pending_fade();
        self.fresh = false;

        let os_len = (n * self.factor as usize) as f64;
        let step = 1.0 / (SHAPE_FADE_MS * 1e-3 * f64::from(self.sample_rate) * self.factor as f64);
        let fade = Fade {
            cur: &self.tables[self.cur],
            next: self.fade.map(|pos| (&self.tables[1 - self.cur], pos, step)),
            cur_slot: self.cur,
        };
        let target = self.derived.trim_target;
        let half = 0.5 * self.derived.t as f32;
        let mut max_ratio: f32 = 1.0;
        for ((((ch, trim), meter), aligned), x) in self
            .channels
            .iter_mut()
            .zip(&mut self.trims)
            .zip(&mut self.meter_delay)
            .zip(&mut self.meter_buf)
            .zip([left, right])
        {
            for (a, &s) in aligned.iter_mut().zip(x.iter()) {
                *a = meter.process(s);
            }
            let weights = &self.weights[..n];
            if on {
                ch.process(
                    x,
                    self.factor,
                    &self.derived,
                    fade,
                    self.hp_r,
                    &self.ride_table,
                    weights,
                );
            } else {
                ch.idle(x);
            }
            let trim_on = on && self.trim_on;
            for (s, &w) in x.iter_mut().zip(weights) {
                *s = trim.process_sample_weighted(*s, target, if trim_on { w } else { 0.0 });
            }
            // Gain reduction where the input is loud enough for it to mean something.
            let in_peak = aligned[..n].iter().fold(0.0f32, |m, a| m.max(a.abs()));
            if in_peak > half {
                let out_peak = x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                max_ratio = max_ratio.max(in_peak / out_peak.max(1e-6));
            }
        }
        if let Some(pos) = self.fade {
            let pos = pos + os_len * step;
            if pos >= 1.0 {
                self.fade = None;
                self.cur = 1 - self.cur;
            } else {
                self.fade = Some(pos);
            }
        }
        max_ratio
    }
}
