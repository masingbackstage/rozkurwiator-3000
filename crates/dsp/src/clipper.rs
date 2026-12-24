//! Detail clipper and trim (M3, PLAN.md §3).
//!
//! # Ride and reserve
//!
//! Per channel, with `T` the ceiling:
//!
//! ```text
//! g = needle gain (isolated needles only, else 1; 2x and above)            (base rate)
//! L = LP(g·x, 1.2 kHz, linear phase), xd = delay(g·x), H = xd − L
//! ride = r·tanh(H / r),  r = ρ·T,  ρ = 0.30·DETAIL                         ┐
//! b    = xd − ride                                                          │ oversampled
//! env± = hold + box lookahead envelope of ±ride (1 ms)                      │
//! c±   = clamp(min(T − 1.06·env±, c±_sym), T/4, T)                          │
//! e    = c·g(b / c)     (g = f − identity: the clip's residual, ADAA1)      ┘
//!        (at 1x ride and e sample by sample, without ADAA: a memoryless clipper)
//! y1   = x_aligned + ↓e − DC(↓e)  ─►  trim (sample peaks at 1x)  ─►  out
//! ```
//!
//! Quiet highs `H` ride over the clipper inside a budget `r`; the body `b` is clipped at a
//! threshold lowered by an envelope of the ride, so `clip(b) + ride` stays under `T`. Where
//! the body is not clipped the output is exactly the delayed input. DETAIL 0% (`r = 0`) is an
//! ordinary clipper.
//!
//! - At 1x nothing in the clipper is anti-aliased (#57). That is the effective factor,
//!   which counts from 48 kHz: OS 1x, and also OS 2x at 88.2/96 kHz and OS 2x and 4x at
//!   176.4/192 kHz. The ride is `r·tanh(H/r)` and the clip error `c·g(b/c)` of the same
//!   sample, and the trim reads sample peaks only, which a memoryless clip never puts over
//!   its target, so it passes the signal unchanged (true peak is left to the limiter and
//!   HARD LIMIT; a plain clip reads +1 to +6 dB between samples). DETAIL 0% with SYMMETRY 0%
//!   is then exactly a plain memoryless clipper (`y = c·f(x/c)`, to `f32` rounding; with
//!   SYMMETRY the error's DC is removed, which moves the output off the curve by that DC)
//!   and a one-sample impulse leaves as one sample. With DETAIL the ride lowers the
//!   threshold around the impulse, and the impulse's low band (the split's pre- and
//!   post-ringing, about `0.2·level` next to it) rides the neighbours; a soft SHAPE already
//!   bends there, so it clips them a little. That is the limit: SHAPE ≤ 50% with DETAIL ≥ 50%
//!   at high levels (SHAPE 0% DETAIL 100%: 0.46 dB of spread at +12 dB, 1.7 dB at +18 dB,
//!   −3.4 to +0.2 dB at +24 dB; SHAPE 50% DETAIL 100% 0.6 dB at +24 dB). The hard clip and
//!   every DETAIL 0% stay at one sample; SHAPE 75% within 0.05 dB (`linear_analysis.rs`).
//!   Latency, alignment (both evaluate at the sample the averaged ADAA1 is centred on) and
//!   the oversampling switch are the same as at the other factors. Saturation keeps its
//!   ADAA1 at 1x. Until alpha.4, 1x ran the averaged ADAA1 below, which turned a
//!   needle of 4.07 into −0.58 / 2.91 / −0.58; the trim then spread a correction over 49
//!   samples and DETAIL's averaged ride deepened it near 1.2 kHz (the tester's setting:
//!   −1.9 dB lows, −16 to −20 dB at 1.2 kHz, +2.8 dB at 20 kHz).
//! - The needle stage ([`needle`], #57) turns a sample that stands alone far over the
//!   threshold (a linear analyser's impulse) down to the threshold with a 0.1 ms gain ride,
//!   so it leaves as a scaled impulse: the anti-aliased clip below cannot take the top off a
//!   needle one sample wide, and used to tilt the impulse response (−3 dB lows, +2 dB at
//!   20 kHz at +12 dB). Only a sample 8 dB above everything within ±1 ms counts, so tones,
//!   sweeps, noise and drums never reach it (`g = 1` exactly), only clicks do. It looks
//!   ahead inside the split's delay. It runs at 2x and above; at 1x the memoryless clip
//!   does not need it. Along a switch between 1x and a higher factor it runs for the whole
//!   switch, and a switch up from 1x waits until the needles it did not ride have left the
//!   clipper before the new path's error comes in (see `NeedleUse`).
//! - The split ([`split`]) runs at base rate. `xd` and `H` are upsampled by two
//!   [`Oversampler`]s; the ride, envelope and clip run at the oversampled rate, and only the
//!   clip's error `e` is decimated (residual form), so clean audio is only delayed.
//! - At 2x and above, the ride's nonlinearity runs as `q(h) = h − r·tanh(h/r)` with ADAA1
//!   (`Q(h) = h²/2 − r²·ln cosh(h/r)`, from a lookup table: [`ride`]), and the clip residual
//!   with ADAA1 on its antiderivative ([`shape`]). Plain ADAA1 delays its output by half a
//!   sample, which in residual form leaves `½·Δx` of the signal unclipped (+1.5 dB peaks on
//!   a clipped 7 kHz tone at 8x). Both stages therefore average two consecutive ADAA1
//!   outputs, which is centred on the current sample (zero phase) and leaves only `¼·Δ²x`
//!   for the trim.
//! - The envelope runs at the oversampled rate, so it covers the ride exactly at every
//!   oversampled sample. Ride, body and thresholds share one delay of [`ENV_MS`].
//! - SYMMETRY gives separate positive and negative thresholds; the curve is
//!   `c₊·f(b/c₊)` for `b ≥ 0` and `c₋·f(b/c₋)` below. Asymmetric clipping puts DC into the
//!   error; it is removed from the error only, and only while SYMMETRY ≠ 0 (#21): the DC
//!   estimate is the error through two one-pole low-passes at [`DC_BLOCK_HZ`] (≈ 0.6 s
//!   average), faded in and out over [`DC_FADE_MS`]. Symmetric clipping is never
//!   high-passed, so a clipped bass note keeps flat tops. (A 5 Hz high-pass used to let
//!   the error decay within each half-wave and tilt the plateau.)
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
//! and the `¼·Δ²x` above) that the decimation filter leaves. Target: [`TRIM_HEADROOM_DB`]
//! above `T`. The overshoot below that is left to the limiter on purpose (#56): it varies a
//! little from cycle to cycle on a clipped tone (the hard clip's corners ring through the
//! decimation filter differently each time), and a correction that followed it turned that
//! jitter into inharmonic lines up to -60 dB re full scale on a bass tone at Push +20 dB. The
//! limiter takes a steady gain instead. Sample peaks never exceed the target; the 4x true
//! peak stays close to it at 2x and above. At 1x the trim reads sample peaks only
//! ([`trim::Reading`]), which makes it an exact no-op after the memoryless clip; along a
//! switch between 1x and a higher factor the two readings are blended with the crossfade.
//!
//! # Oversampling switch
//!
//! Each channel has two oversampled paths. One runs; a change of the factor restarts the
//! other one at the new factor and runs both until the new one's start-up transient is over,
//! then crossfades their errors. Split, dry delay and trim are shared and never stop, so the
//! signal stays clipped and the limiter does not see the switch (#42). A switch up from 1x
//! waits [`DetailClipper`]'s dry delay longer (about 4 ms) before the crossfade, for the
//! needle stage.
//!
//! # Latency
//!
//! `split (2 ms) + envelope (1 ms) + oversampling round trip + trim (0.5 ms + 5)`, constant
//! for a sample rate (any oversampling factor, any parameters): 217 samples (4.52 ms) at
//! 48 kHz, 232 (5.26 ms) at 44.1 kHz.

pub mod envelope;
pub mod needle;
pub mod ride;
pub mod shape;
mod sigma_table;
pub mod split;
pub mod transparent;
pub mod trim;

pub use ride::RideTable;
pub use shape::{ShapeTables, sigma_for_shape};
pub use trim::{Reading, Trim};

use crate::oversampling::{MAX_FACTOR_LOG2, Oversampler, RateFamily, latency_samples};
use crate::params::{ClipMode, EngineParams};
use crate::util::{DelayLine, db_to_lin, flush_denormal_f64};
use envelope::HoldBox;
use needle::Needle;
use shape::{clip_antiderivative, clip_residual};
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
/// Corner of each of the two one-pole low-passes that estimate the clip error's DC, Hz. Low
/// enough that a 20 Hz half-wave's plateau moves by < 0.01 dB, high enough that the DC of
/// asymmetric clipping is below -60 dBFS after 2 s.
pub const DC_BLOCK_HZ: f64 = 0.5;
/// Fade of the DC removal when SYMMETRY leaves or reaches 0, ms.
pub const DC_FADE_MS: f64 = 50.0;
/// The trim's target sits this far above the ceiling, dB: smaller overshoot goes to the
/// limiter (#56).
pub const TRIM_HEADROOM_DB: f32 = 0.1;
/// The trim's headroom while the clipper runs without the limiter (#61), dB. Nothing after the
/// trim takes the overshoot with a steady gain then, so the trim leaves all of it below HARD
/// LIMIT's target: a hard clip's overshoot reads up to 0.107 dB (4x true peak) at 8x driven
/// 24 dB over the threshold, and a trim that corrected that made inharmonic lines at
/// -82 dB on a bass tone.
pub const CLIP_ALONE_TRIM_HEADROOM_DB: f32 = 0.2;
/// Crossfade between shape tables, ms.
pub const SHAPE_FADE_MS: f64 = 10.0;
/// σ change that triggers a table rebuild in [`DetailClipper::set_params`].
pub const SHAPE_REBUILD_STEP: f64 = 0.005;
/// Fade of the clip error when the module is switched on or off (an S-curve), and crossfade
/// between the old and the new path when the oversampling factor changes, ms.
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
            on: p.clip_on && p.clip_mode == ClipMode::Clip,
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
    fn new(p: &ClipperParams, trim_headroom_db: f32) -> Self {
        let t = f64::from(db_to_lin(p.ceiling_db));
        let (cp_sym, cn_sym) = p.symmetric_thresholds();
        let detail = f64::from(p.detail / 100.0).clamp(0.0, 1.0);
        Self {
            t,
            r: DETAIL_RHO * detail * t,
            cp_sym,
            cn_sym,
            trim_target: db_to_lin(p.ceiling_db + trim_headroom_db),
        }
    }

    /// Threshold of one polarity: `clamp(min(T − ENV_MARGIN·env, c_sym), T/4, T)`.
    #[inline(always)]
    fn threshold(&self, env: f64, c_sym: f64) -> f64 {
        threshold(self.t, env, c_sym)
    }

    /// Whether the clip thresholds differ from `other`'s.
    fn thresholds_differ(&self, other: &Derived) -> bool {
        self.t != other.t || self.cp_sym != other.cp_sym || self.cn_sym != other.cn_sym
    }
}

/// Weight of the trim's true-peak reading at the effective `factor`: 0 after the memoryless
/// 1x clip (sample peaks only, so the trim is an exact no-op there), else 1.
fn trim_tp_weight(factor: u32) -> f32 {
    if factor > 1 { 1.0 } else { 0.0 }
}

/// Threshold of one polarity at ceiling `t`: `clamp(min(t − ENV_MARGIN·env, c_sym), t/4, t)`.
#[inline(always)]
fn threshold(t: f64, env: f64, c_sym: f64) -> f64 {
    // `max` then `min` is `clamp(lo, t)` for `lo ≤ t`, and vectorizes.
    (t - ENV_MARGIN * env)
        .min(c_sym)
        .max(MIN_THRESHOLD * t)
        .min(t)
}

/// A threshold change spread over one block: the thresholds move linearly from `from`'s to
/// the current ones, reaching them at the block's last oversampled sample (#61). Without it,
/// a threshold that glides in steps from block to block steps the clip error of every
/// clipped sample, which is heard as a burst of high-frequency noise.
#[derive(Debug, Clone, Copy)]
struct ThresholdRamp {
    from: Derived,
    /// Weight of the new thresholds per oversampled sample (the first sample has `step`).
    step: f64,
}

impl ThresholdRamp {
    /// `(t, cp_sym, cn_sym)` at oversampled sample `j` of the block.
    #[inline(always)]
    fn at(&self, d: &Derived, j: usize) -> (f64, f64, f64) {
        let a = ((j + 1) as f64 * self.step).min(1.0);
        let f = &self.from;
        (
            f.t + a * (d.t - f.t),
            f.cp_sym + a * (d.cp_sym - f.cp_sym),
            f.cn_sym + a * (d.cn_sym - f.cn_sym),
        )
    }
}

/// Oversampled samples per pass of [`Channel::process`]: the ride, envelope, delay and clip
/// run as separate passes over chunks of this length, so the table lookups and ADAA
/// quotients vectorize.
const CHUNK: usize = 256;

/// ADAA1 quotients `a[j] = (hi[j] − lo[j]) / (x[j + 1] − x[j])` for every `j`. Returns
/// whether any segment has `|x[j + 1] − x[j]| ≤ ADAA_EPS` (those need the midpoint fallback
/// instead).
fn quotients(x: &[f64], hi: &[f64], lo: &[f64], a: &mut [f64]) -> bool {
    let m = a.len();
    let (x, hi, lo) = (&x[..=m], &hi[..m], &lo[..m]);
    #[cfg(target_arch = "x86_64")]
    if crate::simd::avx2() {
        // SAFETY: AVX2 is available (runtime check).
        return unsafe { quotients_avx2(x, hi, lo, a) };
    }
    let mut small = false;
    for (j, a) in a.iter_mut().enumerate() {
        let d = x[j + 1] - x[j];
        *a = (hi[j] - lo[j]) / d;
        small |= needs_fallback(d);
    }
    small
}

/// Whether ADAA1 uses the midpoint fallback for the step `d` (also for NaN).
#[inline(always)]
#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn needs_fallback(d: f64) -> bool {
    !(d.abs() > ADAA_EPS)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn quotients_avx2(x: &[f64], hi: &[f64], lo: &[f64], a: &mut [f64]) -> bool {
    use std::arch::x86_64::*;
    let m = a.len();
    assert!(x.len() > m && hi.len() >= m && lo.len() >= m);
    let sign = _mm256_set1_pd(-0.0);
    let eps = _mm256_set1_pd(ADAA_EPS);
    let mut small = _mm256_setzero_pd();
    let mut j = 0;
    while j + 4 <= m {
        // SAFETY: `j + 4 <= m`, and `x` has `m + 1` elements.
        unsafe {
            let d = _mm256_sub_pd(
                _mm256_loadu_pd(x.as_ptr().add(j + 1)),
                _mm256_loadu_pd(x.as_ptr().add(j)),
            );
            let q = _mm256_div_pd(
                _mm256_sub_pd(
                    _mm256_loadu_pd(hi.as_ptr().add(j)),
                    _mm256_loadu_pd(lo.as_ptr().add(j)),
                ),
                d,
            );
            small = _mm256_or_pd(
                small,
                _mm256_cmp_pd::<_CMP_NGT_UQ>(_mm256_andnot_pd(sign, d), eps),
            );
            _mm256_storeu_pd(a.as_mut_ptr().add(j), q);
        }
        j += 4;
    }
    let mut any = _mm256_movemask_pd(small) != 0;
    for k in j..m {
        let d = x[k + 1] - x[k];
        a[k] = (hi[k] - lo[k]) / d;
        any |= needs_fallback(d);
    }
    any
}

/// Per-chunk scratch of one channel (allocated in `OsPath::new`). Arrays marked "+1" hold
/// the previous chunk's last value at index 0.
#[derive(Debug, Clone)]
struct Scratch {
    /// Oversampled input `xd↑` (+1).
    xs: Vec<f32>,
    /// Ride input `h` (+1).
    h: Vec<f64>,
    /// Ride antiderivative (+1).
    big: Vec<f64>,
    /// ADAA1 outputs (+1), of the ride and then of the clip.
    a: Vec<f64>,
    /// Body before the delay, and the thresholds.
    b: Vec<f64>,
    cp: Vec<f64>,
    cn: Vec<f64>,
    /// Delayed body (+1).
    bd: Vec<f64>,
    /// Clip antiderivative at the segment's end and start (envelope inputs before that).
    g1: Vec<f64>,
    g0: Vec<f64>,
    /// Error of the current table.
    e: Vec<f64>,
}

impl Scratch {
    fn new() -> Self {
        let v = |len| vec![0.0; len];
        Self {
            xs: vec![0.0; CHUNK + 1],
            h: v(CHUNK + 1),
            big: v(CHUNK + 1),
            a: v(CHUNK + 1),
            b: v(CHUNK),
            cp: v(CHUNK),
            cn: v(CHUNK),
            bd: v(CHUNK + 1),
            g1: v(CHUNK),
            g0: v(CHUNK),
            e: v(CHUNK),
        }
    }
}

/// ADAA1 of the clip residual for one chunk and one table, into `sc.a[1..=m]`: the segment
/// `[bd[j], bd[j + 1]]` with thresholds `cp[j]`, `cn[j]` held. With `steady` thresholds the
/// segment's start value is the previous segment's end value.
///
/// The caller averages two consecutive outputs, which centres the result on the sample
/// between the segments (plain ADAA1 lags by half a sample, and in residual form that lag
/// lets `½·Δb` through unclipped). What remains is `¼·Δ²b`, which the trim takes out. A
/// first-order consistency term `(tri(b) − b)·k̄` would cancel it too, but it measured 3–10 dB
/// more aliasing (8x sweep: hard -69 vs -72 dB, SHAPE 75% DETAIL 100% -78 vs -84 dB; 1x
/// hard -16 vs -26 dB), so it is not used.
#[inline(always)]
fn clip_quotients(sc: &mut Scratch, m: usize, tab: &ShapeTables, steady: bool) {
    let Scratch {
        a,
        cp,
        cn,
        bd,
        g1,
        g0,
        ..
    } = sc;
    let (cp, cn, bd) = (&cp[..m], &cn[..m], &bd[..=m]);
    tab.clip_antiderivative_block(&bd[1..], cp, cn, &mut g1[..m]);
    if steady {
        g0[0] = clip_antiderivative(bd[0], cp[0], cn[0], tab);
        g0.copy_within(..m - 1, 1);
        g0[1..m].copy_from_slice(&g1[..m - 1]);
    } else {
        tab.clip_antiderivative_block(&bd[..m], cp, cn, &mut g0[..m]);
    }
    let a = &mut a[1..=m];
    if quotients(bd, &g1[..m], &g0[..m], a) {
        for (j, a) in a.iter_mut().enumerate() {
            if needs_fallback(bd[j + 1] - bd[j]) {
                *a = clip_residual(0.5 * (bd[j] + bd[j + 1]), cp[j], cn[j], tab);
            }
        }
    }
}

/// Crossfade state between the two shape table slots, for one block.
#[derive(Debug, Clone, Copy)]
struct Fade<'a> {
    cur: &'a ShapeTables,
    /// The table being faded in, and the fade position at the block start and per sample.
    next: Option<(&'a ShapeTables, f64, f64)>,
    cur_slot: usize,
}

/// Whether the needle stage's gain applies in a block: not at 1x, at 2x and above, and for
/// the whole of a switch between 1x and a higher factor.
///
/// There is no ramp along that switch on purpose. A gain ramp `1 − w·(1 − g)` with `w`
/// following the crossfade (tried first) lags the crossfade: the gain applies at the input,
/// the crossfade to the error `dry.delay()` samples later, and at a partial `w` the
/// oversampled path still sees most of the needle and spreads its error. Needles in the
/// crossfade left neighbours up to 0.65·T (1x → 2x, hard clip). Its low-band correction was
/// also only approximate (`w·LP((1 − g)·x)` in place of `LP(w·(1 − g)·x)`). With the stage
/// fully on during the switch the needle reaches both paths at the threshold, and the 1x
/// path reads it like 2x does (−0.7 dB at SHAPE 75%) for the 10 ms of the switch only.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NeedleUse {
    Off,
    On,
}

/// The oversampled-rate part of one channel: ride, envelope, body delay and clip.
#[derive(Debug, Clone)]
struct OsPath {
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
    /// The path runs at 1x: ride and clip are evaluated sample by sample, without ADAA.
    memoryless: bool,
    sc: Scratch,
}

impl OsPath {
    fn new(max_os: usize) -> Self {
        Self {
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
            memoryless: true,
            sc: Scratch::new(),
        }
    }

    /// See [`Channel::configure`].
    fn configure(&mut self, env_os: usize, memoryless: bool) {
        self.memoryless = memoryless;
        let env_os = env_os.max(3);
        self.env_p.set_lengths(env_os + 1, env_os - 1);
        self.env_n.set_lengths(env_os + 1, env_os - 1);
        self.blen = env_os - 2;
        self.reset();
    }

    fn reset(&mut self) {
        self.x_prev = 0.0;
        self.reset_ride();
        self.bdelay.fill(0.0);
        self.bpos = 0;
        self.b_prev = 0.0;
        self.clip_adaa_prev = [0.0; 2];
    }

    fn reset_ride(&mut self) {
        self.h_prev = 0.0;
        self.q_adaa_prev = 0.0;
        self.env_p.reset();
        self.env_n.reset();
    }

    /// Replaces the oversampled body `xu` by the clip error. `hu` is the oversampled high
    /// band (empty when the ride is off).
    fn run(
        &mut self,
        xu: &mut [f32],
        hu: &[f32],
        d: &Derived,
        from: Option<Derived>,
        fade: Fade,
        rt: &RideTable,
    ) {
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2() {
            // SAFETY: AVX2 is available (runtime check).
            unsafe { self.run_avx2(xu, hu, d, from, fade, rt) };
            return;
        }
        self.run_generic(xu, hu, d, from, fade, rt);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn run_avx2(
        &mut self,
        xu: &mut [f32],
        hu: &[f32],
        d: &Derived,
        from: Option<Derived>,
        fade: Fade,
        rt: &RideTable,
    ) {
        self.run_generic(xu, hu, d, from, fade, rt);
    }

    #[inline(always)]
    fn run_generic(
        &mut self,
        xu: &mut [f32],
        hu: &[f32],
        d: &Derived,
        from: Option<Derived>,
        fade: Fade,
        rt: &RideTable,
    ) {
        let total = xu.len();
        let ride = d.r > 0.0;
        let ramp = from.map(|from| ThresholdRamp {
            from,
            step: 1.0 / total as f64,
        });
        let mut j0 = 0;
        while j0 < total {
            let m = CHUNK.min(total - j0);
            let hu = if ride { &hu[j0..j0 + m] } else { &[][..] };
            self.chunk(&mut xu[j0..j0 + m], hu, j0, d, ramp, fade, rt);
            j0 += m;
        }
    }

    /// One chunk of at most [`CHUNK`] samples; `j0` is its offset in the block (for the
    /// table crossfade and the threshold ramp).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn chunk(
        &mut self,
        xu: &mut [f32],
        hu: &[f32],
        j0: usize,
        d: &Derived,
        ramp: Option<ThresholdRamp>,
        fade: Fade,
        rt: &RideTable,
    ) {
        let m = xu.len();
        let ride = d.r > 0.0;
        let sc = &mut self.sc;
        sc.xs[0] = self.x_prev;
        sc.xs[1..=m].copy_from_slice(xu);
        self.x_prev = sc.xs[m];

        // Ride and body, centred on the previous oversampled sample, then the thresholds.
        if ride {
            let (r, inv_r) = (d.r, 1.0 / d.r);
            sc.h[0] = self.h_prev;
            for (h, &v) in sc.h[1..=m].iter_mut().zip(hu) {
                *h = f64::from(v);
            }
            let (h, xs) = (&sc.h[..=m], &sc.xs[..=m]);
            let (b, ep_in, en_in) = (&mut sc.b[..m], &mut sc.g1[..m], &mut sc.g0[..m]);
            if self.memoryless {
                // 1x: `r·tanh(h/r)` of the same sample, as the averaged ADAA1 below is
                // centred on it.
                for j in 0..m {
                    let ride_now = r * rt.tanh(h[j] * inv_r);
                    b[j] = f64::from(xs[j]) - ride_now;
                    ep_in[j] = ride_now.max(0.0);
                    en_in[j] = (-ride_now).max(0.0);
                }
            } else {
                sc.big[0] = rt.antiderivative(self.h_prev, r, inv_r);
                rt.antiderivative_block(&sc.h[1..=m], r, inv_r, &mut sc.big[1..=m]);
                sc.a[0] = self.q_adaa_prev;
                rt.adaa_block(&sc.h, &sc.big, r, inv_r, ADAA_EPS, &mut sc.a[1..=m]);
                let a = &sc.a[..=m];
                for j in 0..m {
                    let q = 0.5 * (a[j + 1] + a[j]);
                    let ride_now = h[j] - q;
                    b[j] = f64::from(xs[j]) - ride_now;
                    ep_in[j] = ride_now.max(0.0);
                    en_in[j] = (-ride_now).max(0.0);
                }
                self.q_adaa_prev = sc.a[m];
            }
            self.h_prev = sc.h[m];
            self.env_p.process_block(&sc.g1[..m], &mut sc.cp[..m]);
            self.env_n.process_block(&sc.g0[..m], &mut sc.cn[..m]);
            if let Some(ramp) = ramp {
                for (j, (cp, cn)) in sc.cp[..m].iter_mut().zip(&mut sc.cn[..m]).enumerate() {
                    let (t, cp_sym, cn_sym) = ramp.at(d, j0 + j);
                    *cp = threshold(t, *cp, cp_sym);
                    *cn = threshold(t, *cn, cn_sym);
                }
            } else {
                for cp in &mut sc.cp[..m] {
                    *cp = d.threshold(*cp, d.cp_sym);
                }
                for cn in &mut sc.cn[..m] {
                    *cn = d.threshold(*cn, d.cn_sym);
                }
            }
        } else {
            for (b, &x) in sc.b[..m].iter_mut().zip(&sc.xs[..m]) {
                *b = f64::from(x);
            }
            if let Some(ramp) = ramp {
                for (j, (cp, cn)) in sc.cp[..m].iter_mut().zip(&mut sc.cn[..m]).enumerate() {
                    let (_, cp_sym, cn_sym) = ramp.at(d, j0 + j);
                    *cp = cp_sym;
                    *cn = cn_sym;
                }
            } else {
                sc.cp[..m].fill(d.cp_sym);
                sc.cn[..m].fill(d.cn_sym);
            }
        }
        // Thresholds held over the chunk let the clip reuse each segment's end value.
        let steady = !ride && ramp.is_none();

        // Body delayed into line with the envelope.
        sc.bd[0] = self.b_prev;
        let blen = self.blen;
        if blen == 0 {
            sc.bd[1..=m].copy_from_slice(&sc.b[..m]);
        } else {
            let mut k = 0;
            while k < m {
                let pos = self.bpos;
                let len = (blen - pos).min(m - k);
                let ring = &mut self.bdelay[pos..pos + len];
                for ((bd, b), slot) in sc.bd[k + 1..k + 1 + len]
                    .iter_mut()
                    .zip(&sc.b[k..k + len])
                    .zip(ring)
                {
                    *bd = f64::from(*slot);
                    *slot = *b as f32;
                }
                self.bpos = if pos + len == blen { 0 } else { pos + len };
                k += len;
            }
        }
        self.b_prev = sc.bd[m];

        if self.memoryless {
            // 1x: the residual of the curve at each body sample, centred where the averaged
            // ADAA1 is (`bd[j]`, thresholds `cp[j]`, `cn[j]`).
            let (bd, cp, cn) = (&sc.bd[..m], &sc.cp[..m], &sc.cn[..m]);
            let body = bd.iter().zip(cp.iter().zip(cn));
            if let Some((next, start, step)) = fade.next {
                for (j, (y, (&b, (&cp, &cn)))) in xu.iter_mut().zip(body).enumerate() {
                    let e_cur = clip_residual(b, cp, cn, fade.cur);
                    let e_next = clip_residual(b, cp, cn, next);
                    let alpha = (start + (j0 + j) as f64 * step).min(1.0);
                    *y = (e_cur + alpha * (e_next - e_cur)) as f32;
                }
            } else {
                for (y, (&b, (&cp, &cn))) in xu.iter_mut().zip(body) {
                    *y = clip_residual(b, cp, cn, fade.cur) as f32;
                }
            }
            return;
        }

        // Clip, averaging two consecutive ADAA1 outputs.
        let cur = fade.cur_slot;
        let other = 1 - cur;
        sc.a[0] = self.clip_adaa_prev[cur];
        clip_quotients(sc, m, fade.cur, steady);
        for (e, a) in sc.e[..m].iter_mut().zip(sc.a[..=m].windows(2)) {
            *e = 0.5 * (a[1] + a[0]);
        }
        self.clip_adaa_prev[cur] = sc.a[m];
        if let Some((next, start, step)) = fade.next {
            sc.a[0] = self.clip_adaa_prev[other];
            clip_quotients(sc, m, next, steady);
            for (j, (y, (&e_cur, a))) in xu
                .iter_mut()
                .zip(sc.e[..m].iter().zip(sc.a[..=m].windows(2)))
                .enumerate()
            {
                let e_next = 0.5 * (a[1] + a[0]);
                let alpha = (start + (j0 + j) as f64 * step).min(1.0);
                *y = (e_cur + alpha * (e_next - e_cur)) as f32;
            }
            self.clip_adaa_prev[other] = sc.a[m];
        } else {
            self.clip_adaa_prev[other] = self.clip_adaa_prev[cur];
            for (y, &e) in xu.iter_mut().zip(&sc.e[..m]) {
                *y = e as f32;
            }
        }
    }
}

/// DC removal settings for [`Channel::process`].
#[derive(Debug, Clone, Copy)]
struct DcBlock {
    /// One-pole coefficient of the DC estimate.
    a: f64,
    /// Weight the estimate is subtracted with: 1 while SYMMETRY ≠ 0, else 0.
    target: f64,
    /// Weight change per sample.
    step: f64,
}

/// One oversampled path of a channel: resamplers and the clip between them. Two exist per
/// channel, so an oversampling switch can run the old and the new factor side by side.
#[derive(Debug, Clone)]
struct Wet {
    /// Upsamples `xd` and decimates the clip error.
    os_x: Oversampler,
    /// Upsamples `H`.
    os_h: Oversampler,
    os: OsPath,
    err: Vec<f32>,
}

impl Wet {
    fn reset(&mut self) {
        self.os_x.reset();
        self.os_h.reset();
        self.os.reset();
    }

    /// Clips one block of the delayed input and its high band (empty when the ride is off)
    /// at `factor`; the decimated error goes to `err`.
    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        xd: &[f32],
        high: &[f32],
        factor: u32,
        d: &Derived,
        from: Option<Derived>,
        fade: Fade,
        rt: &RideTable,
    ) {
        let xu = self.os_x.process_up(xd, factor);
        let hu: &[f32] = if high.is_empty() {
            &[]
        } else {
            self.os_h.process_up(high, factor)
        };
        self.os.run(xu, hu, d, from, fade, rt);
        self.os_x.process_down(&mut self.err[..xd.len()]);
    }
}

/// An oversampled path to run: slot, factor and the table crossfade at that factor.
type PathRun<'a> = (usize, u32, Fade<'a>);

/// One channel of the clipper (without the trim).
#[derive(Debug, Clone)]
struct Channel {
    split: Split,
    wet: [Wet; 2],
    /// Input delayed by the clipper's latency.
    dry: DelayLine,
    xd: Vec<f32>,
    high: Vec<f32>,
    /// DC estimate of the decimated error (two one-pole low-passes) and the weight it is
    /// subtracted with.
    dc: [f64; 2],
    dc_w: f64,
    ride_on: bool,
    /// The needle stage (#57), its gains and low-band corrections for the block (lined up
    /// with `xd`), and the gains' delay to the dry path.
    needle: Needle,
    gain: Vec<f32>,
    low: Vec<f32>,
    gain_delay: DelayLine,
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
        // The needle's gains apply to `xd` (the split's delay after the input) and, with the
        // rest of the latency on top, to the dry path.
        let needle = Needle::new(sample_rate, &split);
        let mut gain_delay = DelayLine::new();
        gain_delay.allocate(lat - split.delay());
        gain_delay.set_delay(lat - split.delay());
        let wet = || Wet {
            os_x: Oversampler::new(family, MAX_FACTOR_LOG2, max_block),
            os_h: Oversampler::new(family, MAX_FACTOR_LOG2, max_block),
            os: OsPath::new(max_os),
            err: vec![0.0; max_block],
        };
        Self {
            split,
            wet: [wet(), wet()],
            dry,
            xd: vec![0.0; max_block],
            high: vec![0.0; max_block],
            dc: [0.0; 2],
            dc_w: 0.0,
            ride_on: false,
            needle,
            gain: vec![1.0; max_block],
            low: vec![0.0; max_block],
            gain_delay,
        }
    }

    /// Sets the oversampled envelope window (`env_os = ENV_MS` in oversampled samples) of path
    /// `slot` and clears its state.
    ///
    /// Delays at the oversampled rate: the ride's averaged ADAA1 is centred one sample back,
    /// `b` is delayed by `env_os − 2`, and the clip's averaged ADAA1 one more sample, so the
    /// error lines up with the input delayed by exactly `env_os` (`ENV_MS` at base rate).
    /// The envelope (hold `env_os + 1`, box `env_os − 1`) then covers the ride at the three
    /// body samples each error sample uses. At `factor` 1 ride and clip are evaluated at the
    /// sample the averages are centred on, so the delays stay the same.
    fn configure(&mut self, slot: usize, env_os: usize, factor: u32) {
        self.wet[slot].os.configure(env_os, factor == 1);
        self.wet[slot].reset();
    }

    /// Runs the needle stage over `x` into `self.gain` and `self.low` and applies `using` to
    /// them. Returns whether any gain is below 1 or any correction is not 0.
    fn needle(&mut self, x: &[f32], d: &Derived, using: NeedleUse) -> bool {
        let n = x.len();
        let (gain, low) = (&mut self.gain[..n], &mut self.low[..n]);
        // The stage runs at every factor, so its state is current when a switch brings it in.
        if !self.needle.process(x, d.cp_sym, d.cn_sym, gain, low) {
            return false;
        }
        match using {
            NeedleUse::On => true,
            NeedleUse::Off => {
                gain.fill(1.0);
                low.fill(0.0);
                false
            }
        }
    }

    fn reset_os_state(&mut self) {
        self.wet.iter_mut().for_each(Wet::reset);
        self.dc = [0.0; 2];
    }

    fn reset(&mut self) {
        self.split.reset();
        self.dry.reset();
        self.needle.reset();
        self.gain_delay.reset();
        self.reset_os_state();
    }

    /// While the clipper is off: keep the needle stage, the split's history and the dry delay
    /// running.
    fn idle(&mut self, x: &mut [f32], d: &Derived, needle: NeedleUse) {
        let n = x.len();
        self.needle(x, d, needle);
        for &g in &self.gain[..n] {
            self.gain_delay.process(g);
        }
        self.split.push_only(x);
        for s in x {
            *s = self.dry.process(*s);
        }
    }

    /// Clips one block (at most `max_block` frames) in place on path `run`. During an
    /// oversampling switch `next` is the path at the new factor and its weight per sample.
    #[allow(clippy::too_many_arguments)]
    fn process(
        &mut self,
        x: &mut [f32],
        run: PathRun,
        next: Option<(PathRun, &[f32])>,
        d: &Derived,
        from: Option<Derived>,
        dc: DcBlock,
        rt: &RideTable,
        weights: &[f32],
        needle: NeedleUse,
    ) {
        let n = x.len();
        let ride = d.r > 0.0;
        if ride != self.ride_on {
            // The ride's state is stale (or about to be unused): start it from silence.
            self.ride_on = ride;
            for wet in &mut self.wet {
                wet.os_h.reset();
                wet.os.reset_ride();
            }
        }
        // The needle stage turns the signal in front of the curve down: `xd` by its gain, and
        // the high band to `H' = g·xd − L'` with `L' = L − LP((1 − g)·x)`. The dry path below
        // gets the same gain, delayed. Not at 1x, where the curve itself takes a needle down
        // to the threshold.
        let needle = self.needle(x, d, needle);
        let high = if ride {
            Some(&mut self.high[..n])
        } else {
            None
        };
        self.split.process(x, &mut self.xd[..n], high);
        if needle {
            let (xd, gain) = (&mut self.xd[..n], &self.gain[..n]);
            if ride {
                let h = self.high[..n].iter_mut().zip(&self.low[..n]);
                for ((h, &low), (&xd, &g)) in h.zip(xd.iter().zip(gain)) {
                    *h += low - (1.0 - g) * xd;
                }
            }
            for (v, &g) in xd.iter_mut().zip(gain) {
                *v *= g;
            }
        }

        let xd = &self.xd[..n];
        let high = if ride { &self.high[..n] } else { &[][..] };
        let (slot, factor, fade) = run;
        self.wet[slot].process(xd, high, factor, d, from, fade, rt);
        if let Some(((next, factor, fade), mix)) = next {
            self.wet[next].process(xd, high, factor, d, from, fade, rt);
            let [a, b] = &mut self.wet;
            let (cur, new) = if slot == 0 { (a, b) } else { (b, a) };
            for ((e, &e_new), &m) in cur.err[..n].iter_mut().zip(&new.err).zip(mix) {
                *e += m * (e_new - *e);
            }
        }

        for (((s, &e), &w), &g) in x
            .iter_mut()
            .zip(&self.wet[slot].err[..n])
            .zip(weights)
            .zip(&self.gain[..n])
        {
            let g = self.gain_delay.process(g);
            let e = f64::from(e);
            self.dc[0] = flush_denormal_f64(self.dc[0] + dc.a * (e - self.dc[0]));
            self.dc[1] = flush_denormal_f64(self.dc[1] + dc.a * (self.dc[0] - self.dc[1]));
            if self.dc_w != dc.target {
                self.dc_w = if self.dc_w < dc.target {
                    (self.dc_w + dc.step).min(dc.target)
                } else {
                    (self.dc_w - dc.step).max(dc.target)
                };
            }
            let d = self.dry.process(*s);
            // `g·d + e`: the needle's gain on the dry path (exactly `e` while `g = 1`).
            let y = e - self.dc_w * self.dc[1] + f64::from(d) * f64::from(g - 1.0);
            *s = if w == 1.0 {
                d + y as f32
            } else {
                d + w * y as f32
            };
        }
    }
}

/// A running change of the oversampling factor: the spare path has been restarted at `factor`
/// and runs next to the active one. Once its start-up transient has passed, the clip error
/// crossfades to it over [`FADE_MS`].
#[derive(Debug, Clone, Copy)]
struct OsSwitch {
    factor: u32,
    /// Samples left before the new path's error is valid.
    warmup: usize,
    /// Weight of the new path, `0..=1`.
    mix: f64,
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
    /// Factor and slot of the active oversampled path.
    factor: u32,
    path: usize,
    switch: Option<OsSwitch>,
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
    /// The values the last processed sample was clipped with: a threshold change ramps from
    /// them over the next block ([`ThresholdRamp`]).
    applied: Derived,
    /// The trim's target above the threshold, dB ([`DetailClipper::set_trim_headroom_db`]).
    trim_headroom_db: f32,
    /// The oversampled path is live (on, or fading out).
    running: bool,
    /// Nothing processed since `new` or `reset`: parameter changes apply without a fade.
    fresh: bool,
    trim_on: bool,
    /// Requested oversampling factor; `factor` follows it at the end of the [`OsSwitch`].
    factor_target: u32,
    /// Weight of the clip error and of the trim's correction, `0..=1`.
    gate: f64,
    gate_step: f64,
    /// Samples left before a restarted oversampled path produces valid error.
    warmup: usize,
    warmup_len: usize,
    /// Extra warm-up of a switch from 1x to a higher factor: the needle stage turns on when
    /// the switch starts, and the new path's error waits until every sample the stage did not
    /// ride has left the clipper (the dry delay, input to error).
    needle_lead: usize,
    /// Per-sample gate values and [`OsSwitch`] weights of the current chunk.
    weights: Vec<f32>,
    switch_mix: Vec<f32>,
    /// Weight of the trim's true-peak reading along a 1x ↔ higher switch, per sample.
    trim_mix: Vec<f32>,
    /// The needle stage may run (at 2x and above; [`DetailClipper::set_needle_enabled`]).
    needle_on: bool,
    /// Tables are built by the caller ([`DetailClipper::set_external_tables`]).
    external_tables: bool,
    wanted_sigma: f64,
    /// One-pole coefficient of the DC estimate and the DC weight's change per sample.
    dc_a: f64,
    dc_step: f64,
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
        let needle_lead = channels[0].dry.delay();
        let latency = needle_lead + trims[0].latency_samples();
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
            path: 0,
            switch: None,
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
            derived: Derived::new(&params, TRIM_HEADROOM_DB),
            applied: Derived::new(&params, TRIM_HEADROOM_DB),
            trim_headroom_db: TRIM_HEADROOM_DB,
            running: params.on,
            fresh: true,
            trim_on: true,
            factor_target: 1,
            gate: if params.on { 1.0 } else { 0.0 },
            gate_step: 1.0 / (FADE_MS * 1e-3 * f64::from(sample_rate)),
            warmup: 0,
            // The restarted path sees a step at its input. That is over at the output after the
            // whole impulse response of the oversampling round trip (twice its latency) plus
            // the envelope delay.
            warmup_len: 2 * latency_samples(RateFamily::from_sample_rate(sample_rate))
                + env_base
                + 4,
            weights: vec![0.0; max_block],
            switch_mix: vec![0.0; max_block],
            needle_lead,
            trim_mix: vec![0.0; max_block],
            needle_on: true,
            external_tables: false,
            wanted_sigma: sigma,
            dc_a: 1.0 - (-2.0 * std::f64::consts::PI * DC_BLOCK_HZ / f64::from(sample_rate)).exp(),
            dc_step: 1.0 / (DC_FADE_MS * 1e-3 * f64::from(sample_rate)),
            latency,
            gr_db: 0.0,
        };
        clipper.configure(0, 1);
        clipper
    }

    /// Restarts path `slot` at `factor`.
    fn configure(&mut self, slot: usize, factor: u32) {
        let env_os = self.env_base * factor as usize;
        for ch in &mut self.channels {
            ch.configure(slot, env_os, factor);
        }
    }

    /// Whether the needle stage runs at `factor`: not at 1x, where the clip is memoryless and
    /// takes a needle down to the threshold by itself.
    fn needle_runs(&self, factor: u32) -> bool {
        self.needle_on && factor > 1
    }

    /// Applies the requested factor at once (while nothing is heard of the oversampled path).
    fn apply_factor(&mut self) {
        self.switch = None;
        if self.factor_target != self.factor {
            self.factor = self.factor_target;
            self.configure(self.path, self.factor);
        }
    }

    /// Advances the oversampling switch over `n` samples into `self.switch_mix`. Returns
    /// whether the new path runs in this chunk.
    fn advance_switch(&mut self, n: usize) -> bool {
        if self.switch.is_none() && self.factor_target != self.factor {
            self.configure(1 - self.path, self.factor_target);
            let lead = if self.factor == 1 && self.factor_target > 1 {
                self.needle_lead
            } else {
                0
            };
            self.switch = Some(OsSwitch {
                factor: self.factor_target,
                warmup: self.warmup_len + lead,
                mix: 0.0,
            });
        }
        let Some(sw) = &mut self.switch else {
            return false;
        };
        for m in &mut self.switch_mix[..n] {
            if sw.warmup > 0 {
                sw.warmup -= 1;
            } else {
                sw.mix = (sw.mix + self.gate_step).min(1.0);
            }
            *m = sw.mix as f32;
        }
        true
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
        self.derived = Derived::new(p, self.trim_headroom_db);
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
    /// values round down to a power of two. A change runs the old and the new factor side by
    /// side until the new path's start-up transient has passed, then crossfades their errors
    /// over [`FADE_MS`], so the signal stays clipped throughout (#42). A further change waits
    /// for the running one.
    /// Right after [`DetailClipper::new`] or [`DetailClipper::reset`] the factor applies at
    /// once. Latency does not change.
    pub fn set_oversampling(&mut self, factor: u32) {
        self.factor_target = 1u32 << factor.clamp(1, 1 << MAX_FACTOR_LOG2).ilog2();
        if self.fresh {
            self.apply_factor();
        }
    }

    /// Enables or disables the trim stage (on by default). With the trim off, the clipper's
    /// output is only delayed by the trim's latency. For tests and analysis; the engine
    /// always runs the trim.
    pub fn set_trim_enabled(&mut self, enabled: bool) {
        self.trim_on = enabled;
    }

    /// Enables or disables the needle stage (on by default; it only ever runs at 2x and
    /// above). For tests and analysis: with it off, a one-sample impulse shows what the
    /// clipper itself does to it. Takes effect with the next block.
    pub fn set_needle_enabled(&mut self, enabled: bool) {
        self.needle_on = enabled;
    }

    /// Sets how far above the clip threshold the trim's target sits, dB
    /// ([`TRIM_HEADROOM_DB`] by default). Overshoot below it is left to whatever follows. Takes
    /// effect with the next [`DetailClipper::set_params`].
    pub fn set_trim_headroom_db(&mut self, headroom_db: f32) {
        self.trim_headroom_db = headroom_db;
    }

    /// The trim's headroom set last, dB.
    pub fn trim_headroom_db(&self) -> f32 {
        self.trim_headroom_db
    }

    /// The effective oversampling factor in use (a requested change takes effect at the end
    /// of the crossfade).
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
        self.apply_factor();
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

    /// Whether the clipper is on and its output is fully clipped: no start-up or fade in
    /// progress. (An oversampling switch keeps the output clipped.)
    pub(crate) fn is_settled(&self) -> bool {
        self.params.on && self.gate >= 1.0 && self.warmup == 0
    }

    /// The input of the last [`DetailClipper::process`] call, delayed to line up with its
    /// output. Only for calls of at most `max_block` frames.
    pub(crate) fn aligned_input(&self) -> [&[f32]; 2] {
        [&self.meter_buf[0], &self.meter_buf[1]]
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

    /// Advances the on/off gate over `n` samples into `self.weights`.
    fn advance_gate(&mut self, n: usize) {
        let on = self.params.on;
        if self.fresh {
            // First block after new/reset: everything applies at once (the state is silence,
            // which is a valid history for any factor).
            self.gate = if on { 1.0 } else { 0.0 };
            self.running = on;
            self.warmup = 0;
        }
        if !self.running {
            self.apply_factor();
        }
        if on && !self.running {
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
            } else if on {
                self.gate = (self.gate + self.gate_step).min(1.0);
            } else {
                self.gate = (self.gate - self.gate_step).max(0.0);
            }
            // An S-curve: a straight fade's corners put a burst of high frequencies on the
            // clip error (up to -81 dBFS above 8 kHz on a pushed 50 Hz + 1 kHz, #61).
            *w = (self.gate * self.gate * (3.0 - 2.0 * self.gate)) as f32;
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
        let switching = on && self.advance_switch(n);
        self.start_pending_fade();
        let dc = DcBlock {
            a: self.dc_a,
            target: if self.params.symmetry != 0.0 {
                1.0
            } else {
                0.0
            },
            step: self.dc_step,
        };
        let fresh = self.fresh;
        if fresh {
            for ch in &mut self.channels {
                ch.dc_w = dc.target;
            }
        }
        self.fresh = false;

        let step = 1.0 / (SHAPE_FADE_MS * 1e-3 * f64::from(self.sample_rate));
        let fade = |factor: u32| Fade {
            cur: &self.tables[self.cur],
            next: self
                .fade
                .map(|pos| (&self.tables[1 - self.cur], pos, step / f64::from(factor))),
            cur_slot: self.cur,
        };
        let run = (self.path, self.factor, fade(self.factor));
        let next = self
            .switch
            .filter(|_| switching)
            .map(|sw| (1 - self.path, sw.factor, fade(sw.factor)));
        // The thresholds the block ramps from, if they changed (#61).
        let from =
            (!fresh && self.derived.thresholds_differ(&self.applied)).then_some(self.applied);
        self.applied = self.derived;
        // The needle stage is off at 1x and on at 2x and above, and stays on for the whole of
        // a switch between the two (see `NeedleUse`).
        let runs = self.needle_runs(self.factor);
        let runs = next.map_or(runs, |(_, factor, _)| runs || self.needle_runs(factor));
        let needle = if runs { NeedleUse::On } else { NeedleUse::Off };
        // The trim reads sample peaks after the memoryless 1x clip, which makes it an exact
        // no-op there (true peak is the limiter's), and true peaks at 2x and above.
        let tp_now = trim_tp_weight(self.factor);
        let tp_next = next.map_or(tp_now, |(_, factor, _)| trim_tp_weight(factor));
        let reading = if tp_next != tp_now {
            for (w, &m) in self.trim_mix[..n].iter_mut().zip(&self.switch_mix[..n]) {
                *w = tp_now + m * (tp_next - tp_now);
            }
            Reading::Mix(&self.trim_mix[..n])
        } else if tp_now == 1.0 {
            Reading::TruePeak
        } else {
            Reading::SamplePeak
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
                    run,
                    next.map(|run| (run, &self.switch_mix[..n])),
                    &self.derived,
                    from,
                    dc,
                    &self.ride_table,
                    weights,
                    needle,
                );
            } else {
                ch.idle(x, &self.derived, needle);
            }
            let trim_on = on && self.trim_on;
            trim.process_block_reading(x, target, weights, trim_on, reading);
            // Gain reduction where the input is loud enough for it to mean something.
            let in_peak = aligned[..n].iter().fold(0.0f32, |m, a| m.max(a.abs()));
            if in_peak > half {
                let out_peak = x.iter().fold(0.0f32, |m, s| m.max(s.abs()));
                max_ratio = max_ratio.max(in_peak / out_peak.max(1e-6));
            }
        }
        if let Some(pos) = self.fade {
            let pos = pos + n as f64 * step;
            if pos >= 1.0 {
                self.fade = None;
                self.cur = 1 - self.cur;
            } else {
                self.fade = Some(pos);
            }
        }
        if let Some(sw) = self.switch.filter(|sw| sw.mix >= 1.0) {
            self.factor = sw.factor;
            self.path = 1 - self.path;
            self.switch = None;
        }
        max_ratio
    }
}
