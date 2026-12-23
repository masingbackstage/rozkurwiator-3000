//! Limiter and TP safety stage (M4, PLAN.md §4).
//!
//! A lookahead peak limiter that runs at base rate, never inside an oversampled block, so no
//! filter after it can bring back overshoot. The same core, configured by
//! [`Limiter::tp_safety`], is the TP safety stage that follows it.
//!
//! # Signal flow (per channel, at the sidechain sample index `n`)
//!
//! ```text
//! x ─► detector p ─► extend: max(p[n], p[n−1]) ─► peak ring ─┬─► tap (Lmax − L) ─► lane(L) ─┐
//!                                                             │   (two lanes, crossfaded)   │
//!                                                             └─► guard T/p (delay Lmax−1) ─┤
//! x ─► audio delay D = Lmax + detector latency ─────────────────────────────────► × gain ◄─┘
//! lane: r = min(1, T/p) ─► min-hold over L ─► release (auto/manual, LF hold) ─► 3 boxes, total L
//! ```
//!
//! - **Detector.** Sample peak, or with `true_peak` the sample plus the interpolated peak of
//!   [`TruePeakDetector::refined8x`] (8x Kaiser grid with parabolic refinement, plus the four
//!   BS.1770 Annex 2 phases), in both stages. Each value covers the interval `(t − 1, t]`;
//!   the extension by one sample makes the value for sample `t` cover both adjacent
//!   intervals. The BS.1770 4x detector alone reads high-frequency peaks up to 0.46 dB low,
//!   which left the TP safety stage up to 1 dB of work; the refined detector reads within
//!   0.004 dB of the true peak up to 0.45·fs and never below the BS.1770 meter. Sample mode
//!   skips the interpolation but keeps the detector's history, so switching is seamless.
//! - **Zero overshoot.** The min-hold over `L` samples followed by a smoothing stack whose
//!   support is exactly `L` samples means the gain applied to sample `m` is an average of
//!   values that are each `≤ r[m]`. Release runs between hold and smoothing and only ever
//!   lowers values below the hold, so it cannot break this. Crossfading two such gains, the
//!   stereo link (`G_c = λ·min_k G_k + (1 − λ)·G_c` in dB, which only lowers `G_c`) and
//!   switching the stage off with a ramp (which raises gain on purpose) are the only other
//!   steps. A final guard `g ≤ T/p` on the delayed peak removes rounding error from the
//!   running sums, and the target carries an 8-ulp margin for the `f32` multiply, so
//!   `|y| ≤ T` holds exactly in `f32` for sample peaks.
//! - **Lookahead.** Fixed internally at [`LOOKAHEAD_MS`] so latency never changes. The user's
//!   lookahead `L` sets the hold and smoothing lengths and moves the sidechain tap
//!   (`Lmax − L`), so the gain still lands on the right sample. A change pre-rolls a second
//!   lane from the stored peak history and crossfades to it over [`LOOKAHEAD_XFADE_MS`]; a
//!   convex mix of two safe gains is safe.
//! - **Release.** One envelope in the log domain with instant attack. Manual: a one-pole
//!   release with the user's time τ. Auto (program-dependent, #14): the release time follows
//!   the *gain-reduction density* `d`, a one-pole average ([`DENSITY_MS`]) of the duty cycle
//!   of the demand: the deepest required reduction of the last [`DENSITY_HOLD_MS`] (so the
//!   gaps between bass peaks do not count as silence), weighted by depth up to 1 at
//!   [`DENSITY_FULL_DB`]. The release time goes geometrically from [`AUTO_FAST_MS`]
//!   at `d ≤ 0.35` to [`AUTO_SLOW_MS`] at `d ≥ 0.85` (smoothstep in between):
//!   isolated hits and shallow limiting recover fast, deep sustained limiting recovers slowly
//!   and does not pump. Every bit of held reduction costs loudness that Learn buys back with
//!   Push, so the slow end is reserved for deep, continuous limiting (PLAN §4).
//!   Both ends are fixed: with AUTO on, the Release knob has no effect (and is disabled in the
//!   editor). The density decays during idle stretches too (applied lazily when the envelope wakes up).
//!   The slow release on dense material keeps the reduction on the sustain as well as the
//!   transient, which is what preserves the transient-to-sustain ratio of drums.
//! - **LF hold.** An onset is the first sample at which the hold constrains the gain (within
//!   [`CONTACT_TOLERANCE_DB`]) after at least one sample where it did not. If the interval
//!   since the previous onset is below 30 ms, the gain may not rise for `1.25 · interval`
//!   (capped at 25 ms). Bass peaks then meet a flat gain instead of a ripple that would add odd
//!   harmonics.
//! - **Ripple dead band.** With the LF hold on, the gain does not release while the demand is
//!   within [`RIPPLE_DEPTH_DB`] of it. Such dips do not count as onsets, so the LF hold misses
//!   them: the flat tops of clipped bass sag and jitter by up to 0.1 dB from cycle to cycle
//!   (the clip corners ring through the clipper's decimation filter a little differently each
//!   time, on a grid that is not the tone's period), and a gain that followed them made
//!   inharmonic lines (-87 to -93 dB at Push +24 dB, #20; up to -60 dB once the clipper left
//!   its overshoot below 0.1 dB to the limiter, #56). Deeper dips release as before, and a
//!   fading tone's gain trails its demand by at most 0.1 dB. The cost: up to 0.1 dB more gain
//!   reduction than needed while the demand keeps changing by less than that, with no time limit
//!   (unlike the old 25 ms ripple hold); measured at 0.01–0.03 LU of loudness.
//! - **Targets.** Sample target `T = ceiling − dither margin`; the dither margin is the
//!   largest `|y − x|` the dither stage can add ([`Dither::peak_error`]). With `true_peak`, the
//!   detector target is lower by `dither margin × (interpolation gain bound − 1)`, so the
//!   noise cannot lift an interpolated peak over the ceiling either, and the main limiter
//!   keeps a further [`TP_MARGIN_DB`] so the TP safety stage rarely has work to do. The TP
//!   safety stage limits to the same targets without the extra margin (only
//!   [`TP_SAFETY_MARGIN_DB`], or [`TP_SAFETY_ALONE_MARGIN_DB`] while the main limiter is not
//!   fully on), then clamps samples at the sample target and counts every clamp
//!   ([`Limiter::clamp_count`]); tests assert the count stays at zero.

use crate::dither::Dither;
use crate::params::EngineParams;
use crate::true_peak::TruePeakDetector;
use crate::util::{DelayLine, db_to_lin, lin_to_db};

/// Internal lookahead of the main limiter, ms. Sets its constant latency.
pub const LOOKAHEAD_MS: f32 = 5.0;
/// Shortest user lookahead, ms.
pub const MIN_LOOKAHEAD_MS: f32 = 0.5;
/// Lookahead of the TP safety stage, ms (fixed).
pub const TP_SAFETY_LOOKAHEAD_MS: f32 = 0.25;
/// Crossfade between lanes when the user lookahead changes, ms.
pub const LOOKAHEAD_XFADE_MS: f32 = 5.0;
/// Extra headroom of the main limiter in true-peak mode, dB. Covers the error from gain
/// changing within the interpolation filter's span (measured up to about 0.03 dB at 0.5 ms
/// lookahead and 24 dB of push), so the TP safety stage rarely has work to do.
pub const TP_MARGIN_DB: f32 = 0.03;
/// Headroom of the TP safety stage in true-peak mode, dB: the refined 8x detector reads at
/// most 0.004 dB below the true peak up to 0.45·fs.
pub const TP_SAFETY_MARGIN_DB: f32 = 0.005;
/// Headroom of the TP safety stage in true-peak mode while the main limiter is not fully on
/// (bypassed or fading, #61; [`Limiter::set_tp_safety_margin_db`]), dB. The safety stage is
/// then the only limiter, and its gain moves within the interpolation filter's span as fast
/// as its 0.25 ms lookahead allows:
/// with 0.005 dB, true peaks came out up to 0.026 dB over the ceiling (saturated white noise,
/// Push +24 dB, 44.1 kHz); with 0.1 dB the worst is 0.069 dB under it.
pub const TP_SAFETY_ALONE_MARGIN_DB: f32 = 0.1;
/// Release of the TP safety stage, ms (manual release, LF hold on).
pub const TP_SAFETY_RELEASE_MS: f32 = 20.0;
/// Glide of the TP safety stage's target when its margin changes, ms (#61).
pub const MARGIN_GLIDE_MS: f32 = 20.0;
/// Auto release after isolated peaks and under light limiting (density 0), ms. Fast enough to
/// give the level back between hits. Fixed: with AUTO on, the Release knob does nothing.
pub const AUTO_FAST_MS: f32 = 30.0;
/// Auto release under deep, continuous limiting (density 1), ms: the gain stays put instead of
/// pumping. Held reduction costs loudness, so only deep limiting gets here.
pub const AUTO_SLOW_MS: f32 = 600.0;
/// Time constant of the gain-reduction density (a one-pole average of the duty cycle), ms.
pub const DENSITY_MS: f32 = 400.0;
/// Gain-reduction demand counts for this long after it happened, ms (bridges the gaps
/// between bass peaks, so a sustained low note reads as continuous limiting).
pub const DENSITY_HOLD_MS: f32 = 30.0;
/// Demand of this much gain reduction or more counts fully towards the density, dB; less
/// counts proportionally. Limiting of a few dB (what the limiter does next to the clipper,
/// up to about 3 dB on average with BALANCE handing it work) therefore stays near the fast
/// end: it barely distorts with a fast release, and a slow one would only cost loudness.
pub const DENSITY_FULL_DB: f32 = 6.0;
/// Density up to which auto release stays at its fast time (smoothstep up to
/// [`DENSITY_HIGH`], geometric in time).
pub const DENSITY_LOW: f32 = 0.35;
/// Density from which auto release is at its slow time.
pub const DENSITY_HIGH: f32 = 0.85;
/// LF hold engages when gain-reduction onsets are closer than this, ms.
pub const LF_HOLD_MAX_INTERVAL_MS: f32 = 30.0;
/// LF hold length as a multiple of the onset interval.
pub const LF_HOLD_FACTOR: f32 = 1.25;
/// Longest LF hold, ms.
pub const LF_HOLD_CAP_MS: f32 = 25.0;
/// The hold counts as touching the gain when it is within this much above it, dB. Clearly
/// more than [`RIPPLE_DEPTH_DB`]: at the same value a slowly fading tone, whose gain trails
/// the demand by that much, lost contact again and again, each return counted as an onset
/// for the LF hold, and the gain fell in steps.
pub const CONTACT_TOLERANCE_DB: f32 = 0.15;
/// Ripple dead band: the gain does not release into a dip in the demand shallower than this,
/// dB (with the LF hold on).
pub const RIPPLE_DEPTH_DB: f32 = 0.1;
/// Ramp when the limiter is switched on or off, ms.
const ENABLE_RAMP_MS: f32 = 5.0;
/// Relative margin on every target for `f32` rounding in `x · (T / p)`.
const ROUNDING_MARGIN: f32 = 8.0 * f32::EPSILON;

/// Limiter settings in plain units. Build one with [`LimiterParams::from_engine`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LimiterParams {
    /// Limiter on. Off ramps the gain to unity over 5 ms (the TP safety stage still holds the
    /// ceiling). Ignored by the TP safety stage, which is always on.
    pub enabled: bool,
    /// Output ceiling, dBFS (dBTP with `true_peak`).
    pub ceiling_db: f32,
    /// Lookahead, ms, `0.5..=5`. Ignored by the TP safety stage.
    pub lookahead_ms: f32,
    /// Manual release, ms, `10..=500`. Ignored with `auto_release` and by the TP safety stage.
    pub release_ms: f32,
    /// Program-dependent release. Ignored by the TP safety stage.
    pub auto_release: bool,
    /// Stereo link, percent, `0..=100`.
    pub link: f32,
    /// Detect BS.1770 true peak instead of sample peak.
    pub true_peak: bool,
    /// Largest `|y − x|` the dither stage after the limiter can add, linear. See
    /// [`Dither::peak_error`].
    pub dither_margin: f32,
    /// LF-aware hold. Always on in the plugin; tests switch it off for comparison.
    pub lf_hold: bool,
}

impl Default for LimiterParams {
    fn default() -> Self {
        Self::from_engine(&EngineParams::default(), 48_000.0)
    }
}

impl LimiterParams {
    /// The limiter settings in `p`, with the dither margin for `p.dither` at `sample_rate`.
    pub fn from_engine(p: &EngineParams, sample_rate: f32) -> Self {
        Self {
            enabled: p.lim_on,
            ceiling_db: p.ceiling_db,
            lookahead_ms: p.lim_lookahead_ms,
            release_ms: p.lim_release_ms,
            auto_release: p.auto_release,
            link: p.lim_link,
            true_peak: p.true_peak,
            dither_margin: Dither::peak_error(p.dither, sample_rate),
            lf_hold: true,
        }
    }
}

/// Per-sample coefficients derived from [`LimiterParams`].
#[derive(Debug, Clone, Copy)]
struct Coefs {
    auto: bool,
    /// Manual release, per-sample pole.
    release: f32,
    /// Auto: release rate at density 0, `1 / (τ_fast · fs)`.
    rate_fast: f32,
    /// Auto: release rate at density 1, `1 / (τ_slow · fs)`.
    rate_slow: f32,
    /// Auto: `ln(τ_slow / τ_fast)`.
    ln_ratio: f32,
    /// Density one-pole: `1 − pole` and `ln(pole)` (for the decay over idle stretches).
    density_coef: f32,
    density_ln_pole: f32,
    /// Density hold, samples.
    density_hold: u32,
    /// Maps a demand in ln gain to its duty weight.
    density_scale: f32,
    /// Density range of the fast-to-slow transition: start and `1 / width`.
    density_low: f32,
    density_inv_span: f32,
    lf_hold: bool,
    hold_max_interval: u32,
    hold_cap: u32,
    /// Ripple dead band in ln gain (0 without `lf_hold`).
    ripple_max: f32,
    contact_tol: f32,
}

/// Log-domain release envelope with LF hold and program-dependent auto release, for one
/// lane and channel.
#[derive(Debug, Clone, Copy)]
struct Env {
    /// Output of the release stage, ln gain (≤ 0).
    g_ln: f32,
    /// Same, linear.
    g: f32,
    /// Release envelope, ln gain.
    f_ln: f32,
    /// Samples left in the LF hold.
    hold_left: u32,
    /// Samples since the last onset.
    age: u32,
    /// The hold constrained the gain on the previous sample.
    contact: bool,
    /// Auto release: gain-reduction density, `0..=1`.
    density: f32,
    /// Auto release: deepest demand (ln gain) of the last [`DENSITY_HOLD_MS`], and samples
    /// left before it expires.
    demand_ln: f32,
    demand_left: u32,
    /// Samples spent on the idle path (density decay applied lazily on the next active
    /// sample).
    idle: u32,
}

impl Env {
    const IDLE: Self = Self {
        g_ln: 0.0,
        g: 1.0,
        f_ln: 0.0,
        hold_left: 0,
        age: u32::MAX,
        contact: false,
        density: 0.0,
        demand_ln: 0.0,
        demand_left: 0,
        idle: 0,
    };

    /// One sample: `h` is the min-held required gain. Returns a gain `≤ h`.
    #[inline]
    fn step(&mut self, h: f32, k: &Coefs) -> f32 {
        let contact = h <= self.g * k.contact_tol;
        if contact && !self.contact {
            let interval = self.age;
            self.age = 0;
            self.hold_left = if k.lf_hold && interval < k.hold_max_interval {
                ((interval as f32 * LF_HOLD_FACTOR) as u32).min(k.hold_cap)
            } else {
                0
            };
        }
        self.contact = contact;
        self.age = self.age.saturating_add(1);
        let holding = self.hold_left > 0;
        self.hold_left = self.hold_left.saturating_sub(1);

        if h >= 1.0 && self.g_ln == 0.0 && self.f_ln == 0.0 {
            // Idle: nothing to release, nothing to limit.
            self.idle = self.idle.saturating_add(1);
            return 1.0;
        }
        let h_ln = if h >= 1.0 { 0.0 } else { h.ln() };
        if h_ln <= self.f_ln {
            // Instant attack.
            self.f_ln = h_ln;
        }
        if k.auto {
            self.track_density(h_ln, k);
        }
        // Ripple dead band: no release into dips shallower than `RIPPLE_DEPTH_DB`. Without
        // any demand, always release, so the gain gets back to exactly 1.
        let gap = h_ln - self.f_ln;
        if gap > 0.0 && !holding && (h_ln == 0.0 || gap > k.ripple_max) {
            let release = if k.auto {
                self.auto_release(k)
            } else {
                k.release
            };
            self.f_ln = snap(h_ln + (self.f_ln - h_ln) * release);
        }
        let mut g_ln = self.f_ln.min(h_ln);
        if holding {
            g_ln = g_ln.min(self.g_ln);
        }
        self.g_ln = g_ln;
        self.g = if g_ln == 0.0 { 1.0 } else { g_ln.exp().min(h) };
        self.g
    }

    /// Auto release: updates the gain-reduction density with demand `h_ln`.
    #[inline]
    fn track_density(&mut self, h_ln: f32, k: &Coefs) {
        if self.idle > 0 {
            // Catch up on the decay of the idle stretch (demand was 0 throughout).
            self.density *= (self.idle as f32 * k.density_ln_pole).exp();
            self.demand_left = self.demand_left.saturating_sub(self.idle);
            if self.demand_left == 0 {
                self.demand_ln = 0.0;
            }
            self.idle = 0;
        }
        // Deepest demand over the hold, as a peak hold that drops to the current demand when
        // it expires.
        if h_ln <= self.demand_ln {
            self.demand_ln = h_ln;
            self.demand_left = k.density_hold;
        } else if self.demand_left > 0 {
            self.demand_left -= 1;
        } else {
            self.demand_ln = h_ln;
        }
        let duty = (self.demand_ln * k.density_scale).min(1.0);
        self.density += (duty - self.density) * k.density_coef;
    }

    /// Auto release: the release pole for the current density.
    #[inline]
    fn auto_release(&self, k: &Coefs) -> f32 {
        // Release time from fast (τ_fast) to slow (τ_slow) as the density goes from
        // DENSITY_LOW to DENSITY_HIGH: smoothstep, geometric in time.
        let x = (self.density - k.density_low) * k.density_inv_span;
        let rate = if x <= 0.0 {
            k.rate_fast
        } else if x >= 1.0 {
            k.rate_slow
        } else {
            let m = x * x * (3.0 - 2.0 * x);
            k.rate_fast * (-m * k.ln_ratio).exp()
        };
        // e^(−rate) to second order: rate ≤ 1/880 at 44.1 kHz, so the error is below 3e-10.
        1.0 - rate * (1.0 - 0.5 * rate)
    }
}

/// Rounds tiny log gains to exactly 0 so the idle path is reached.
#[inline]
fn snap(x: f32) -> f32 {
    if x > -1e-7 { 0.0 } else { x }
}

/// Running mean over a fixed number of samples (`f64` sum).
#[derive(Debug, Clone)]
struct BoxMean {
    buf: Vec<f64>,
    len: usize,
    pos: usize,
    sum: f64,
    inv: f64,
}

impl BoxMean {
    fn new(capacity: usize) -> Self {
        Self {
            buf: vec![1.0; capacity],
            len: 1,
            pos: 0,
            sum: 1.0,
            inv: 1.0,
        }
    }

    /// Sets the length and fills the history with unity gain.
    fn configure(&mut self, len: usize) {
        self.len = len.clamp(1, self.buf.len());
        self.buf[..self.len].fill(1.0);
        self.pos = 0;
        self.sum = self.len as f64;
        self.inv = 1.0 / self.len as f64;
    }

    #[inline]
    fn push(&mut self, x: f64) -> f64 {
        let old = std::mem::replace(&mut self.buf[self.pos], x);
        self.sum += x - old;
        self.pos += 1;
        if self.pos == self.len {
            self.pos = 0;
        }
        self.sum * self.inv
    }
}

/// Sliding minimum over the last `len` values (monotonic deque in a ring).
#[derive(Debug, Clone)]
struct SlidingMin {
    vals: Vec<f32>,
    stamps: Vec<u64>,
    head: usize,
    count: usize,
    len: u64,
    t: u64,
}

impl SlidingMin {
    fn new(capacity: usize) -> Self {
        Self {
            vals: vec![0.0; capacity + 1],
            stamps: vec![0; capacity + 1],
            head: 0,
            count: 0,
            len: 1,
            t: 0,
        }
    }

    fn configure(&mut self, len: usize) {
        self.len = len.clamp(1, self.vals.len() - 1) as u64;
        self.head = 0;
        self.count = 0;
        self.t = 0;
    }

    #[inline]
    fn push(&mut self, x: f32) -> f32 {
        let cap = self.vals.len();
        self.t += 1;
        // Drop values from the back that can never be the minimum again.
        while self.count > 0 {
            let back = wrap(self.head + self.count - 1, cap);
            if self.vals[back] >= x {
                self.count -= 1;
            } else {
                break;
            }
        }
        let slot = wrap(self.head + self.count, cap);
        self.vals[slot] = x;
        self.stamps[slot] = self.t;
        self.count += 1;
        // Drop values that left the window [t − len + 1, t].
        while self.stamps[self.head] + self.len <= self.t {
            self.head = wrap(self.head + 1, cap);
            self.count -= 1;
        }
        self.vals[self.head]
    }
}

/// `i mod cap` for `i < 2·cap` (no integer division in the per-sample path).
#[inline(always)]
fn wrap(i: usize, cap: usize) -> usize {
    if i >= cap { i - cap } else { i }
}

/// One gain computer: hold, release and smoothing for a given lookahead.
#[derive(Debug, Clone)]
struct Lane {
    /// Lookahead in samples.
    len: usize,
    hold: SlidingMin,
    env: Env,
    boxes: [BoxMean; 3],
}

impl Lane {
    fn new(capacity: usize) -> Self {
        Self {
            len: 1,
            hold: SlidingMin::new(capacity),
            env: Env::IDLE,
            boxes: [
                BoxMean::new(capacity + 2),
                BoxMean::new(capacity + 2),
                BoxMean::new(capacity + 2),
            ],
        }
    }

    /// Sets the lookahead and clears the state (unity gain).
    fn configure(&mut self, len: usize) {
        self.len = len;
        self.hold.configure(len);
        // Three boxes whose cascade averages exactly `len` samples: a + b + c − 2 = len.
        let total = len + 2;
        let a = total / 3;
        let b = (total - a) / 2;
        let c = total - a - b;
        for (bx, l) in self.boxes.iter_mut().zip([a, b, c]) {
            bx.configure(l);
        }
        self.env = Env::IDLE;
    }

    /// One sample of required gain in, smoothed gain out (for the sample `len − 1` earlier).
    #[inline]
    fn step(&mut self, r: f32, k: &Coefs) -> f32 {
        let h = self.hold.push(r);
        let g = self.env.step(h, k);
        let [b0, b1, b2] = &mut self.boxes;
        b2.push(b1.push(b0.push(f64::from(g)))) as f32
    }
}

/// Ring of recent extended peaks; `get(0)` is the newest.
#[derive(Debug, Clone)]
struct PeakRing {
    buf: Vec<f32>,
    pos: usize,
}

impl PeakRing {
    #[inline]
    fn push(&mut self, x: f32) {
        self.pos = if self.pos == 0 {
            self.buf.len() - 1
        } else {
            self.pos - 1
        };
        self.buf[self.pos] = x;
    }

    #[inline]
    fn get(&self, delay: usize) -> f32 {
        let i = self.pos + delay;
        let len = self.buf.len();
        self.buf[if i >= len { i - len } else { i }]
    }
}

/// The detector runs ahead of the per-sample loop in pieces of this many samples (it only
/// depends on the input, and evaluating consecutive samples together is faster).
const DETECT_PIECE: usize = 64;

#[derive(Debug, Clone)]
struct Channel {
    det: TruePeakDetector,
    /// Detector values for the current piece of the block (see [`DETECT_PIECE`]).
    raw: [f32; DETECT_PIECE],
    /// Scratch for the detector's split output.
    interp: [f32; DETECT_PIECE],
    prev_raw: f32,
    peaks: PeakRing,
    audio: DelayLine,
    lanes: [Lane; 2],
}

/// Lookahead peak limiter (also the TP safety stage). See the module docs.
///
/// Allocates only in [`Limiter::new`] and [`Limiter::tp_safety`].
#[derive(Debug, Clone)]
pub struct Limiter {
    sample_rate: f32,
    safety: bool,
    /// Internal lookahead in samples.
    lmax: usize,
    latency: usize,
    params: LimiterParams,
    coefs: Coefs,
    /// Target for the detector values (`r = min(1, target / p)`).
    target: f32,
    /// Sample clamp level (TP safety only).
    clamp_level: f32,
    link: f32,
    true_peak: bool,
    ch: [Channel; 2],
    active: usize,
    /// Lookahead in samples the lanes should converge to.
    wanted_len: usize,
    xfade_pos: usize,
    xfade_len: usize,
    xfading: bool,
    /// Margin of the TP safety stage in true-peak mode, dB, and the one in `target`.
    tp_safety_margin_db: f32,
    target_margin_db: f32,
    /// A glide of `target` towards `glide_to`: samples left and change per sample.
    glide_to: f32,
    glide_step: f32,
    glide_left: u32,
    /// Nothing processed since `new` or `reset`.
    fresh: bool,
    /// 1 when the limiter is on, ramps to 0 when it is switched off.
    on: f32,
    on_step: f32,
    block_min_gain: f32,
    clamp_hits: u64,
}

impl Limiter {
    /// The main limiter: 5 ms internal lookahead, refined 8x detector in true-peak mode.
    /// Allocates. `max_block` is accepted for symmetry with the other stages; any block length
    /// works.
    pub fn new(sample_rate: f32, max_block: usize) -> Self {
        let _ = max_block;
        let lmax = ms_to_samples(LOOKAHEAD_MS, sample_rate);
        Self::build(sample_rate, false, lmax, TruePeakDetector::refined8x)
    }

    /// The TP safety stage: 0.25 ms lookahead, the same refined 8x detector (sample peak only
    /// when `true_peak` is off), fixed 20 ms manual release, followed by a sample clamp at
    /// the sample target that counts hits. Allocates.
    pub fn tp_safety(sample_rate: f32, max_block: usize) -> Self {
        let _ = max_block;
        let lmax = ms_to_samples(TP_SAFETY_LOOKAHEAD_MS, sample_rate);
        Self::build(sample_rate, true, lmax, TruePeakDetector::refined8x)
    }

    fn build(
        sample_rate: f32,
        safety: bool,
        lmax: usize,
        detector: fn() -> TruePeakDetector,
    ) -> Self {
        let det_latency = detector().latency_samples();
        // Extended peak for sample t is ready one sample after the detector's value for t.
        let e_lat = det_latency + 1;
        let latency = lmax + e_lat - 1;
        let channel = || {
            let mut audio = DelayLine::new();
            audio.allocate(latency);
            audio.set_delay(latency);
            Channel {
                det: detector(),
                raw: [0.0; DETECT_PIECE],
                interp: [0.0; DETECT_PIECE],
                prev_raw: 0.0,
                // Deepest read: a pre-roll of 2L + 2 steps behind the (Lmax − L) tap.
                peaks: PeakRing {
                    buf: vec![0.0; 2 * lmax + 4],
                    pos: 0,
                },
                audio,
                lanes: [Lane::new(lmax), Lane::new(lmax)],
            }
        };
        let params = LimiterParams::default();
        let mut lim = Self {
            sample_rate,
            safety,
            lmax,
            latency,
            params,
            coefs: Coefs {
                auto: false,
                release: 0.0,
                rate_fast: 0.0,
                rate_slow: 0.0,
                ln_ratio: 0.0,
                density_coef: 0.0,
                density_ln_pole: 0.0,
                density_hold: 0,
                density_scale: 0.0,
                density_low: 0.0,
                density_inv_span: 0.0,
                lf_hold: true,
                hold_max_interval: 0,
                hold_cap: 0,
                ripple_max: 0.0,
                contact_tol: 1.0,
            },
            target: 1.0,
            tp_safety_margin_db: TP_SAFETY_MARGIN_DB,
            target_margin_db: TP_SAFETY_MARGIN_DB,
            glide_to: 1.0,
            glide_step: 0.0,
            glide_left: 0,
            fresh: true,
            clamp_level: 1.0,
            link: 1.0,
            true_peak: true,
            ch: [channel(), channel()],
            active: 0,
            wanted_len: lmax,
            xfade_pos: 0,
            xfade_len: ms_to_samples(LOOKAHEAD_XFADE_MS, sample_rate),
            xfading: false,
            on: 1.0,
            on_step: 1.0 / ms_to_samples(ENABLE_RAMP_MS, sample_rate) as f32,
            block_min_gain: 1.0,
            clamp_hits: 0,
        };
        lim.set_params(&params);
        lim.reset();
        lim
    }

    /// Updates the settings. Real-time safe. A lookahead change crossfades over 5 ms.
    pub fn set_params(&mut self, p: &LimiterParams) {
        self.params = *p;
        let sr = self.sample_rate;
        let (release_ms, auto) = if self.safety {
            (TP_SAFETY_RELEASE_MS, false)
        } else {
            (p.release_ms.max(1.0), p.auto_release)
        };
        self.coefs = Coefs {
            auto,
            release: pole(release_ms, sr),
            rate_fast: 1.0 / (AUTO_FAST_MS * 0.001 * sr),
            rate_slow: 1.0 / (AUTO_SLOW_MS * 0.001 * sr),
            ln_ratio: (AUTO_SLOW_MS / AUTO_FAST_MS).ln(),
            density_coef: 1.0 - pole(DENSITY_MS, sr),
            density_ln_pole: -1.0 / (DENSITY_MS * 0.001 * sr),
            density_hold: (DENSITY_HOLD_MS * 0.001 * sr) as u32,
            density_scale: -20.0 / (DENSITY_FULL_DB * std::f32::consts::LN_10),
            density_low: DENSITY_LOW,
            density_inv_span: 1.0 / (DENSITY_HIGH - DENSITY_LOW),
            lf_hold: p.lf_hold,
            hold_max_interval: (LF_HOLD_MAX_INTERVAL_MS * 0.001 * sr) as u32,
            hold_cap: (LF_HOLD_CAP_MS * 0.001 * sr) as u32,
            ripple_max: if p.lf_hold {
                db_to_lin(RIPPLE_DEPTH_DB).ln()
            } else {
                0.0
            },
            contact_tol: db_to_lin(CONTACT_TOLERANCE_DB),
        };
        self.true_peak = p.true_peak;
        self.link = (p.link * 0.01).clamp(0.0, 1.0);

        // Nominal levels in f64, rounded once to f32 (within half an ulp of the true value).
        let ceiling = 10f64.powf(f64::from(p.ceiling_db.min(0.0)) / 20.0);
        let margin = f64::from(p.dither_margin.max(0.0));
        let floor = ceiling * 1e-3;
        let nominal = (ceiling - margin).max(floor) as f32;
        // Outputs stay within a few ulps under the target; the clamp sits between them and the
        // nominal level so rounding alone can never make it fire.
        self.clamp_level = nominal * (1.0 - 0.5 * ROUNDING_MARGIN);
        let sample_target = nominal * (1.0 - ROUNDING_MARGIN);
        let target = if p.true_peak {
            // Dither noise can lift an interpolated value by up to Σ|c| times its peak size.
            let bound = f64::from(self.ch[0].det.interpolation_gain_bound());
            let extra = f64::from(db_to_lin(if self.safety {
                -self.tp_safety_margin_db
            } else {
                -TP_MARGIN_DB
            }));
            ((ceiling - margin * bound).max(floor) * extra) as f32 * (1.0 - ROUNDING_MARGIN)
        } else {
            sample_target
        };
        // A change of the TP safety margin alone glides (#61); anything else applies at once.
        let margin_moved = self.target_margin_db != self.tp_safety_margin_db;
        self.target_margin_db = self.tp_safety_margin_db;
        if self.safety && p.true_peak && margin_moved && !self.fresh {
            let len = ms_to_samples(MARGIN_GLIDE_MS, self.sample_rate).max(1);
            self.glide_left = len as u32;
            self.glide_step = (target - self.target) / len as f32;
            self.glide_to = target;
        } else if self.glide_left > 0 {
            // A glide is running: keep its end time, aim it at the current target.
            self.glide_step = (target - self.target) / self.glide_left as f32;
            self.glide_to = target;
        } else {
            self.target = target;
            self.glide_to = target;
        }

        self.wanted_len = if self.safety {
            self.lmax
        } else {
            ms_to_samples(
                p.lookahead_ms.clamp(MIN_LOOKAHEAD_MS, LOOKAHEAD_MS),
                self.sample_rate,
            )
            .clamp(2, self.lmax)
        };
    }

    /// Processes a stereo block in place. Real-time safe; any block length.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        self.block_min_gain = 1.0;
        self.fresh = false;
        for i in 0..n {
            if self.glide_left > 0 {
                self.glide_left -= 1;
                self.target = if self.glide_left == 0 {
                    self.glide_to
                } else {
                    self.target + self.glide_step
                };
            }
            let k = i % DETECT_PIECE;
            if k == 0 {
                let m = (n - i).min(DETECT_PIECE);
                for (ch, x) in self.ch.iter_mut().zip([&left[i..i + m], &right[i..i + m]]) {
                    if self.true_peak {
                        ch.det
                            .process_block_split(x, &mut ch.raw[..m], &mut ch.interp[..m]);
                        for (r, &ip) in ch.raw[..m].iter_mut().zip(&ch.interp[..m]) {
                            *r = r.max(ip);
                        }
                    } else {
                        for (r, &x) in ch.raw[..m].iter_mut().zip(x) {
                            *r = ch.det.process_sample_peak_only(x);
                        }
                    }
                }
            }
            if !self.xfading && self.ch[0].lanes[self.active].len != self.wanted_len {
                self.start_crossfade();
            }
            let enabled = self.safety || self.params.enabled;
            self.on = if enabled {
                (self.on + self.on_step).min(1.0)
            } else {
                (self.on - self.on_step).max(0.0)
            };
            let w = if self.xfading {
                self.xfade_pos as f32 / self.xfade_len as f32
            } else {
                0.0
            };
            let mut g = [1.0f32; 2];
            let mut guard_peak = [0.0f32; 2];
            let mut delayed = [0.0f32; 2];
            for (c, ch) in self.ch.iter_mut().enumerate() {
                let x = if c == 0 { left[i] } else { right[i] };
                let raw = ch.raw[k];
                let pe = raw.max(ch.prev_raw);
                ch.prev_raw = raw;
                ch.peaks.push(pe);
                delayed[c] = ch.audio.process(x);
                guard_peak[c] = ch.peaks.get(self.lmax - 1);

                let a = self.active;
                let ga = lane_step(
                    &mut ch.lanes[a],
                    &ch.peaks,
                    self.lmax,
                    self.target,
                    &self.coefs,
                );
                g[c] = if self.xfading {
                    let b = 1 - a;
                    let gb = lane_step(
                        &mut ch.lanes[b],
                        &ch.peaks,
                        self.lmax,
                        self.target,
                        &self.coefs,
                    );
                    ga + (gb - ga) * w
                } else {
                    ga
                };
            }
            if self.xfading {
                self.xfade_pos += 1;
                if self.xfade_pos >= self.xfade_len {
                    self.xfading = false;
                    self.active = 1 - self.active;
                }
            }

            // Stereo link in dB: G_c = λ·min + (1 − λ)·G_c, never above G_c.
            let m = g[0].min(g[1]);
            if self.link > 0.0 && g[0] != g[1] {
                for gc in &mut g {
                    if *gc > m {
                        let linked = if self.link >= 1.0 {
                            m
                        } else {
                            (self.link * m.ln() + (1.0 - self.link) * gc.ln()).exp()
                        };
                        *gc = linked.min(*gc);
                    }
                }
            }

            for c in 0..2 {
                let mut gc = g[c];
                if guard_peak[c] > self.target {
                    gc = gc.min(self.target / guard_peak[c]);
                }
                if self.on < 1.0 {
                    // An S-curve: a straight fade's corners are heard on a limited signal (#61).
                    let w = self.on * self.on * (3.0 - 2.0 * self.on);
                    gc = 1.0 - w * (1.0 - gc);
                }
                self.block_min_gain = self.block_min_gain.min(gc);
                let mut y = delayed[c] * gc;
                if self.safety && y.abs() > self.clamp_level {
                    self.clamp_hits += 1;
                    y = self.clamp_level.copysign(y);
                }
                if c == 0 {
                    left[i] = y;
                } else {
                    right[i] = y;
                }
            }
        }
    }

    /// Configures the inactive lane for the wanted lookahead, pre-rolls it from the peak
    /// history and starts the crossfade.
    fn start_crossfade(&mut self) {
        let a = self.active;
        let b = 1 - a;
        let len = self.wanted_len;
        for ch in &mut self.ch {
            let env = ch.lanes[a].env;
            let lane = &mut ch.lanes[b];
            lane.configure(len);
            lane.env = env;
            // Hold (len) plus boxes (len + 2) samples fill the lane's whole state.
            let steps = 2 * len + 2;
            let tap = self.lmax - len;
            for d in (0..steps).rev() {
                let p = ch.peaks.get(tap + d);
                let r = required_gain(p, self.target);
                lane.step(r, &self.coefs);
            }
        }
        self.xfading = true;
        self.xfade_pos = 0;
    }

    /// Constant latency in samples.
    pub fn latency_samples(&self) -> usize {
        self.latency
    }

    /// Clears all state (audio, detectors, envelopes, clamp counter). Real-time safe.
    pub fn reset(&mut self) {
        let len = self.wanted_len;
        for ch in &mut self.ch {
            ch.det.reset();
            ch.prev_raw = 0.0;
            ch.peaks.buf.fill(0.0);
            ch.peaks.pos = 0;
            ch.audio.reset();
            for lane in &mut ch.lanes {
                lane.configure(len);
            }
        }
        self.active = 0;
        self.xfading = false;
        self.xfade_pos = 0;
        self.on = if self.safety || self.params.enabled {
            1.0
        } else {
            0.0
        };
        self.block_min_gain = 1.0;
        self.clamp_hits = 0;
        self.fresh = true;
        self.target = self.glide_to;
        self.glide_left = 0;
    }

    /// Sets the TP safety stage's true-peak headroom, dB ([`TP_SAFETY_MARGIN_DB`] by
    /// default, [`TP_SAFETY_ALONE_MARGIN_DB`] while the main limiter is not fully on). Takes
    /// effect with the next [`Limiter::set_params`]; once the stage has run, a change glides
    /// over [`MARGIN_GLIDE_MS`]. Ignored by the main limiter.
    pub fn set_tp_safety_margin_db(&mut self, margin_db: f32) {
        self.tp_safety_margin_db = margin_db;
    }

    /// Whether the target has reached the last margin set (no glide running).
    pub fn margin_settled(&self) -> bool {
        self.glide_left == 0 && self.target_margin_db == self.tp_safety_margin_db
    }

    /// Whether the limiter is on and not fading in or out.
    pub fn is_fully_on(&self) -> bool {
        self.params.enabled && self.on >= 1.0
    }

    /// Largest gain reduction in the last processed block, dB (positive, 0 when idle).
    pub fn gain_reduction_db(&self) -> f32 {
        -lin_to_db(self.block_min_gain).min(0.0)
    }

    /// Number of samples the TP safety clamp has changed since the last reset. Always 0 for
    /// the main limiter.
    pub fn clamp_count(&self) -> u64 {
        self.clamp_hits
    }

    /// Current detector target (linear): sample-peak target, or the true-peak target in
    /// true-peak mode. For tests and meters.
    pub fn target(&self) -> f32 {
        self.target
    }

    /// The sample clamp level of the TP safety stage (linear): `ceiling − dither margin`,
    /// lowered by 4 ulps.
    pub fn clamp_level(&self) -> f32 {
        self.clamp_level
    }
}

#[inline]
fn required_gain(p: f32, target: f32) -> f32 {
    if p > target { target / p } else { 1.0 }
}

#[inline]
fn lane_step(lane: &mut Lane, peaks: &PeakRing, lmax: usize, target: f32, k: &Coefs) -> f32 {
    let p = peaks.get(lmax - lane.len);
    lane.step(required_gain(p, target), k)
}

/// Milliseconds to whole samples, at least 1.
fn ms_to_samples(ms: f32, sample_rate: f32) -> usize {
    ((ms * 0.001 * sample_rate).round() as usize).max(1)
}

/// One-pole coefficient for time constant `ms`.
fn pole(ms: f32, sample_rate: f32) -> f32 {
    (-1.0 / (ms * 0.001 * sample_rate)).exp()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sliding_min_matches_naive() {
        let mut s = SlidingMin::new(16);
        s.configure(5);
        let x: Vec<f32> = (0..200).map(|i| ((i * 37 % 23) as f32).sin()).collect();
        for n in 0..x.len() {
            let got = s.push(x[n]);
            let want = x[n.saturating_sub(4)..=n]
                .iter()
                .fold(f32::INFINITY, |m, &v| m.min(v));
            assert_eq!(got, want, "{n}");
        }
    }

    #[test]
    fn boxes_average_exactly_len_samples() {
        for len in [2usize, 3, 7, 22, 240] {
            let mut lane = Lane::new(len);
            lane.configure(len);
            let k = Coefs {
                auto: false,
                release: 0.0,
                rate_fast: 0.0,
                rate_slow: 0.0,
                ln_ratio: 0.0,
                density_coef: 0.0,
                density_ln_pole: 0.0,
                density_hold: 0,
                density_scale: 0.0,
                density_low: 0.0,
                density_inv_span: 0.0,
                lf_hold: false,
                hold_max_interval: 0,
                hold_cap: 0,
                ripple_max: 0.0,
                contact_tol: 1.0,
            };
            // One dip of required gain: the smoothed gain reaches the dip exactly `len − 1`
            // samples later and nowhere else.
            let out: Vec<f32> = (0..4 * len + 10)
                .map(|n| lane.step(if n == len { 0.5 } else { 1.0 }, &k))
                .collect();
            let at = 2 * len - 1;
            assert!((out[at] - 0.5).abs() < 1e-6, "{len}: {}", out[at]);
            assert!(out.iter().all(|&g| g >= 0.5 - 1e-6));
            assert!(out[at - 1] > 0.5 && out[at + 1] > 0.5);
        }
    }
}
