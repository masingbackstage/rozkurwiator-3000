//! The processing engine: owns every stage and runs the signal chain (M5, PLAN.md
//! "Signal chain", §6).
//!
//! ```text
//! x ─► ×(Push/C) ─► SATURATION ─► ATTACK ─► DETAIL CLIPPER + TRIM ─► LIMITER ─┬─► TP SAFETY
//!   ─► ×C_aligned ─► clamp ─► out trim ─► dither ─► wet                        │
//!                                                                              └─► delay(TP safety) = y_pre
//! x ─► delay(latency) ─► dry_aligned
//! out = route mix of { wet · match, dry_aligned, delta = C_aligned · y_pre − Push_aligned · dry_aligned }
//! ```
//!
//! # Ceiling as a gain pair
//!
//! Every stage is scale-invariant in the ceiling `C`: saturation works on `x / T`, the clipper's
//! thresholds and ride budget are fractions of `T`, and the limiters' targets are `T` (less a
//! dither margin). So the stages run at a fixed internal ceiling of 0 dBFS, the input is scaled
//! by `Push / C` and the output by `C`. Both gains are smoothed per sample, and the output gain
//! is delayed by the total latency, so each sample leaves with exactly the `C` it entered with.
//! A ceiling move is then free of zipper noise and of overshoot: no stage ever sees its
//! threshold change, and the safety clamp level moves with the output gain. The dither margin,
//! an absolute level, is divided by `C` before it reaches the limiters.
//!
//! # Clipper and limiter share Push (BALANCE, #15)
//!
//! The clipper's threshold sits [`clip_offset_db`](crate::params::clip_offset_db) above the internal ceiling:
//! `o = (1 − BALANCE) · min(Push, 6 dB)`, and the limiter brings down what the clipper leaves
//! above it, so the harder Push goes, the more both work. Only the threshold moves; the
//! clipper stays scale-invariant (its ride budget and trim follow `T·10^(o/20)`). The offset
//! is smoothed like Push (20 ms one-pole on the linear factor) and, while it moves, the
//! clipper runs in [`CLIP_STEP`]-sample pieces with the current value; inside each piece the
//! clipper ramps its thresholds linearly from the previous value per oversampled sample, so
//! turning Push or BALANCE (or a Learn result) moves the threshold without a step.
//!
//! The clipper has two modes ([`ClipMode`]): the detail clipper, and the experimental
//! transparent clip (#27, [`crate::clipper::transparent`]), a gain ride applied to the detail
//! clipper's output while that stage is off and only delays. BALANCE, the GR meter and DELTA
//! SOLO treat both the same.
//!
//! # ATTACK (#45)
//!
//! A slow gain ride ([`crate::attack`]) right in front of the clipper, in both clip modes: hits
//! pass, what follows them is turned down for a moment. It has no latency and is measured against
//! the clipper's threshold, so it follows Push, the ceiling and BALANCE. It is part of the
//! clipper module: DELTA SOLO plays it in CLIP, the CLIP GR meter shows ride plus clipping.
//! OFF (the default) leaves every sample as it is.
//!
//! # Module bypass and HARD LIMIT (#61)
//!
//! Saturation, clipper (both modes and ATTACK) and limiter can each be bypassed
//! ([`EngineParams::sat_on`], `clip_on`, `lim_on`; the plugin's `sat_bypass`, `clip_bypass`,
//! `lim_bypass`). A bypassed stage fades out (saturation and clipper 10 ms, limiter 5 ms) and
//! then only delays, so toggling never clicks and the latency stays the same. The chain keeps
//! its order, SAT > CLIP > LIM.
//!
//! - **HARD LIMIT.** The TP safety stage and the sample clamp after it always run and cannot
//!   be bypassed. Whatever is bypassed and however hard Push goes, the output stays under the
//!   ceiling (in true peak with TRUE PEAK on). With the limiter bypassed it does the limiter's
//!   job, with 0.25 ms of lookahead and a fixed 20 ms release, so it is a safety net, not a
//!   sound. With TRUE PEAK on it then keeps 0.1 dB of headroom
//!   ([`crate::limiter::TP_SAFETY_ALONE_MARGIN_DB`]) instead of 0.005 dB: the margin glides
//!   there over [`crate::limiter::MARGIN_GLIDE_MS`] once the limiter is switched off, and back
//!   once it has faded fully back in. That holds the ceiling as BS.1770 measures true peak; a
//!   finer reference (16x, 64 taps per phase) reads up to +0.06 dB over on saturated white
//!   noise pushed 24 dB, the gain moving faster than its interpolation filter is long.
//!   After `prepare`/`reset` the output starts from silence, even when the input starts at full
//!   level (playback started in the middle of a song): what the stages put out ahead of the
//!   first input sample (their filters' pre-ringing) is silenced before HARD LIMIT, so it
//!   holds the step from silence that is heard, not the ringing that is not.
//! - **BALANCE** applies only while the clipper and the limiter both run
//!   ([`applied_clip_offset_db`]). Otherwise the one left takes the whole job: a clipper
//!   alone clips just under HARD LIMIT's target: its trim leaves 0.2 dB of overshoot alone
//!   instead of 0.1 dB, and its threshold sits that far under the target
//!   ([`crate::params::clip_alone_offset_db`]: -0.3 dB with TRUE PEAK on, -0.2 dB off). A
//!   limiter alone limits with no clipper in front. A bypassed clipper keeps the threshold it
//!   would run with, so switching it changes nothing but its own fade. When the limiter is
//!   switched, the threshold glides like a BALANCE move (see above); switched off, the limiter
//!   keeps working until the threshold has come down, then fades out.
//! - **DELTA SOLO** of a bypassed module is silent: the module changes nothing. ALL plays
//!   what the modules still running do; HARD LIMIT is never in delta (as before, #8).
//! - **COMPARE** compares the output as it is, bypassed modules and HARD LIMIT included: the
//!   match gain keeps following the wet signal while COMPARE is OFF, and a comparison freezes
//!   it as usual.
//! - **Learn** searches with the chain as it is (bypasses included), so the Push it finds is
//!   the one that reaches the target with what is heard.
//!
//! # Latency
//!
//! Every stage has a constant latency for a sample rate, whatever its settings, oversampling
//! factor or on/off state (bypassed stages keep delaying), so the total is constant:
//! saturation (oversampling round trip) + clipper (split, envelope, round trip, trim) + limiter
//! (5 ms lookahead + detector) + TP safety (0.25 ms + detector):
//!
//! | Rate | Saturation | Clipper | Limiter | TP safety | Total |
//! |---|---|---|---|---|---|
//! | 44.1 kHz | 73 | 232 | 252 | 42 | 599 (13.58 ms) |
//! | 48 kHz | 44 | 217 | 271 | 43 | 575 (11.98 ms) |
//! | 88.2 kHz | 73 | 386 | 472 | 53 | 984 (11.16 ms) |
//! | 96 kHz | 44 | 385 | 511 | 55 | 995 (10.36 ms) |
//! | 176.4 kHz | 73 | 695 | 913 | 75 | 1756 (9.95 ms) |
//! | 192 kHz | 44 | 721 | 991 | 79 | 1835 (9.56 ms) |
//!
//! # Routing
//!
//! The wet chain always runs; switching routes crossfades linearly over [`ROUTE_FADE_MS`].
//!
//! - **Wet** (normal): the processed signal after out trim and dither.
//! - **Host bypass**: the dry input delayed by the latency, at unity.
//! - **Delta**: `C_aligned·y_pre − Push_aligned·dry_aligned`, where `y_pre` is the limiter's
//!   output delayed by the TP safety's latency: what the modules (saturation, clipper,
//!   limiter) do, without the backstops (TP safety and the clamp), out trim or dither (#8). It
//!   is silent (−∞, or rounding noise near −130 dB) when the modules change nothing, however
//!   hard TP safety works.
//! - **DELTA SOLO** (#13): delta for one module. Each module's output is tapped and delayed to
//!   line up with `y_pre` (saturation by the clipper, limiter and TP safety latencies, the
//!   clipper by the limiter and TP safety latencies), so with taps `s`, `k` and `y_pre`:
//!   SAT = `C_aligned·s − Push_aligned·dry_aligned`, CLIP = `C_aligned·(k − s)`, LIM =
//!   `C_aligned·(y_pre − k)`. Each is the module's output minus its time-aligned input; they
//!   add up to ALL (to float rounding). Switching crossfades over [`ROUTE_FADE_MS`].
//! - **COMPARE** (#11, decision 2: never boost the dry signal), a three-way switch. OFF is
//!   the full wet signal. WET is the wet signal turned down to the dry loudness, DRY the
//!   aligned dry input at unity. [`LoudnessMatch`] runs all the time (K-weighted energy over
//!   10 s, gated below −50 LUFS, smoothed 1.5 s); its gain is frozen when COMPARE leaves OFF
//!   and held while switching between WET and DRY, so the comparison does not drift. The
//!   estimate is frozen only once it rests on at least 3 s of gated audio; until then (e.g.
//!   COMPARE pressed right after starting playback) the comparison follows the live estimate,
//!   which never boosts, and freezes it as soon as the 3 s are in. Until
//!   0.4 s have been measured, WET plays the dry signal, which already has the right level
//!   (delta is silent), then crossfades to the matched wet signal. After a reset or `prepare`
//!   a running comparison comes back at most at its last frozen gain. So switching the
//!   plugin on inside a comparison jumps neither up nor down (#39). The attenuation glides
//!   over 10 ms both ways; OFF always returns to the full wet signal, with nothing left
//!   over. Delta works in OFF and WET (#36): with WET it gets the same gain as the wet signal
//!   it is part of, so it plays at the level it has in the comparison. DRY has no delta and
//!   plays the input. Dither is never heard in the dry or delta
//!   routes.
//!
//! Input is sanitised before anything else sees it: non-finite samples become 0 and the rest
//! is limited to ±`INPUT_LIMIT` (+80 dBFS). The meters, the wet chain and the dry delay all
//! get the sanitised signal, so every route's output is finite; host bypass is the input
//! delayed by the latency, bit-exact for any finite sample up to +80 dBFS (non-finite input
//! comes out as 0).
//!
//! # Meters
//!
//! The input meters measure the sanitised input before Push. The output loudness (momentary,
//! short-term, integrated) and output true peak measure the processed signal after out trim
//! and dither, before route mixing and the COMPARE attenuation, so auditioning delta,
//! bypass or a comparison never changes them. The output sample peak
//! ([`MeterFrame::out_peak`], the OUT bar) is what leaves the plugin.

use crate::attack::AttackRide;
use crate::clipper::transparent::TransparentClip;
use crate::clipper::{
    CLIP_ALONE_TRIM_HEADROOM_DB, ClipperParams, DetailClipper, ShapeTables, TRIM_HEADROOM_DB,
};
use crate::dither::Dither;
use crate::limiter::{self, Limiter, LimiterParams};
use crate::loudness::LoudnessMeter;
use crate::matching::LoudnessMatch;
use crate::params::{
    ClipMode, Compare, DeltaSolo, DitherMode, EngineParams, applied_clip_offset_db,
};
use crate::saturation::{Saturation, SaturationParams};
use crate::telemetry::{Loudness, MeterFrame};
use crate::true_peak::TruePeakDetector;
use crate::util::{DelayLine, db_to_lin, lin_to_db};

/// Block size assumed by [`Engine::new`] until [`Engine::prepare`] is called.
pub const DEFAULT_MAX_BLOCK: usize = 1024;

/// Sample rate assumed by [`Engine::new`] until [`Engine::prepare`] is called.
pub const DEFAULT_SAMPLE_RATE: f32 = 48_000.0;

/// Time constant of the Push, ceiling and out-trim smoothers, ms.
pub const GAIN_SMOOTH_MS: f32 = 20.0;

/// While the clipper offset glides, the clipper runs in pieces of this many samples.
pub const CLIP_STEP: usize = 32;
/// The limiter switched off with the clipper on starts fading out once the clipper's threshold
/// is within this much of where it clips alone, dB (#61).
const HANDOVER_DB: f32 = 0.01;

/// Crossfade between routes (wet, dry, delta), ms.
pub const ROUTE_FADE_MS: f32 = 10.0;

/// Glide of the COMPARE attenuation, ms, both ways.
const MATCH_GLIDE_MS: f32 = 10.0;

/// Inputs beyond this magnitude are limited before processing (+80 dBFS); non-finite
/// samples become 0.
const INPUT_LIMIT: f32 = 1e4;

/// The complete stereo processor.
///
/// Lifecycle: [`Engine::new`] → [`Engine::prepare`] (allocates) → any number of
/// [`Engine::process`] / [`Engine::reset`] calls (real-time safe) → `prepare` again whenever
/// the sample rate, maximum block size or offline mode changes.
#[derive(Debug, Clone)]
pub struct Engine {
    sample_rate: f32,
    max_block: usize,
    offline: bool,
    latency: u32,

    saturation: Saturation,
    /// ATTACK: the gain ride in front of the clipper.
    attack: AttackRide,
    clipper: DetailClipper,
    /// The clipper's transparent mode, inside the detail clipper's latency.
    transparent: TransparentClip,
    limiter: Limiter,
    safety: Limiter,
    dither: Dither,

    /// Latency-aligned dry signal, and the gains that go with each sample.
    dry_delay: [DelayLine; 2],
    ceiling_delay: DelayLine,
    push_delay: DelayLine,
    push: Smoother,
    ceiling: Smoother,
    out_trim: Smoother,
    /// Clipper threshold above the internal ceiling, linear (≥ 1).
    clip_offset: Smoother,
    /// First of the two one-poles `clip_offset` glides through: the threshold starts and ends
    /// its glides without a kink, which a clipped signal would hear as a click (#61).
    clip_offset_in: Smoother,
    /// How far the limiter-off settings are in, 0..1 (#61): the trim's wider headroom
    /// follows it per piece, HARD LIMIT's wider true-peak margin glides alongside. 1 whenever
    /// the limiter is not fully on.
    alone: Ramp,
    alone_target: f32,
    /// Clipper settings with the threshold at the internal ceiling.
    clip_params: ClipperParams,
    /// Fresh after `prepare`/`reset`: the first parameters apply without smoothing.
    fresh: bool,
    /// Samples of the limiter's output still to silence before the TP safety after
    /// `prepare`/`reset`. They are what the stages put out ahead of the first input sample
    /// (their filters' pre-ringing), which leaves with the zero output gain the ceiling delay
    /// starts with. HARD LIMIT has to hold the start as it is heard: from silence (#61).
    start_mute: usize,

    /// The limiter's output delayed by the TP safety's latency, for delta.
    pre_safety_delay: [DelayLine; 2],
    /// DELTA SOLO taps: the saturation output delayed by the clipper, limiter and TP safety
    /// latencies, and the clipper output delayed by the limiter and TP safety latencies.
    sat_tap_delay: [DelayLine; 2],
    clip_tap_delay: [DelayLine; 2],

    /// Scratch, `max_block` each.
    dry: [Vec<f32>; 2],
    /// Limiter output aligned with the TP safety's output.
    pre_safety: [Vec<f32>; 2],
    /// Saturation and clipper outputs aligned with the TP safety's output.
    sat_tap: [Vec<f32>; 2],
    clip_tap: [Vec<f32>; 2],
    delta: [Vec<f32>; 2],
    ceiling_aligned: Vec<f32>,
    /// The last output-side ceiling gain (for the dither margin).
    last_aligned_ceiling: f32,
    push_aligned: Vec<f32>,
    trim: Vec<f32>,

    routes: RouteMix<3>,
    /// DELTA SOLO weights of the saturation, clipper and limiter deltas.
    solo: RouteMix<3>,
    matcher: LoudnessMatch,
    match_gain: Ramp,
    /// Weight of the wet signal in COMPARE WET: 0 (the dry signal plays, which has the right
    /// level) until a new comparison has been measured, then 1.
    match_ready: Ramp,
    /// Largest rise of the match gain per sample while comparing ([`MATCH_RISE_DB_S`]).
    match_rise: f32,
    /// The COMPARE setting of the last `apply_params`.
    compare: Compare,
    /// Match gain frozen for the running comparison; `None` until the matcher has measured
    /// [`crate::matching::SETTLE_S`] of gated audio (the live estimate applies meanwhile), and
    /// while COMPARE is off.
    frozen_match: Option<f32>,
    safety_clamps: u64,

    meter: MeterFrame,
    /// Meters on the input before Push and on the processed signal before routing.
    in_meters: Meters,
    out_meters: Meters,
}

/// Loudness and true-peak meters for one stereo signal.
#[derive(Debug, Clone)]
struct Meters {
    loudness: LoudnessMeter,
    true_peak: [TruePeakDetector; 2],
}

impl Meters {
    /// Allocates.
    fn new(sample_rate: f32) -> Self {
        Self {
            loudness: LoudnessMeter::new(sample_rate, 2),
            true_peak: [TruePeakDetector::bs1770(), TruePeakDetector::bs1770()],
        }
    }

    fn reset(&mut self) {
        self.loudness.reset();
        self.true_peak.iter_mut().for_each(TruePeakDetector::reset);
    }

    /// Measures a block; folds its true peak into `true_peak`.
    fn process(&mut self, left: &[f32], right: &[f32], true_peak: &mut [f32; 2]) {
        self.loudness.process(&[left, right]);
        for ((det, x), tp) in self.true_peak.iter_mut().zip([left, right]).zip(true_peak) {
            *tp = tp.max(det.process_block(x));
        }
    }

    fn readings(&self) -> Loudness {
        Loudness {
            momentary: self.loudness.momentary() as f32,
            short_term: self.loudness.short_term() as f32,
            integrated: self.loudness.integrated() as f32,
        }
    }
}

/// One-pole smoother on a linear gain, advanced per sample. Lands exactly on the target.
#[derive(Debug, Clone, Copy)]
struct Smoother {
    value: f32,
    target: f32,
    coef: f32,
}

impl Smoother {
    fn new(ms: f32, sample_rate: f32) -> Self {
        Self {
            value: 1.0,
            target: 1.0,
            coef: 1.0 - (-1.0 / (ms * 1e-3 * sample_rate)).exp(),
        }
    }

    #[inline]
    fn next(&mut self) -> f32 {
        if self.value != self.target {
            let d = self.target - self.value;
            if d.abs() <= 1e-6 * self.target.abs().max(1e-6) {
                self.value = self.target;
            } else {
                self.value += self.coef * d;
            }
        }
        self.value
    }

    fn snap(&mut self) {
        self.value = self.target;
    }
}

/// A linear glide of fixed duration towards a target: exactly at the target when it ends.
#[derive(Debug, Clone, Copy)]
struct Ramp {
    value: f32,
    target: f32,
    step: f32,
    remaining: u32,
    len: u32,
}

impl Ramp {
    fn new(ms: f32, sample_rate: f32) -> Self {
        Self {
            value: 1.0,
            target: 1.0,
            step: 0.0,
            remaining: 0,
            len: ((ms * 1e-3 * sample_rate).round() as u32).max(1),
        }
    }

    /// Advances one sample towards `target` (a new target restarts the glide).
    #[inline]
    fn next(&mut self, target: f32) -> f32 {
        if target != self.target {
            self.target = target;
            self.remaining = self.len;
            self.step = (target - self.value) / self.len as f32;
        }
        if self.remaining > 0 {
            self.remaining -= 1;
            self.value = if self.remaining == 0 {
                self.target
            } else {
                self.value + self.step
            };
        }
        self.value
    }

    fn snap(&mut self, value: f32) {
        self.value = value;
        self.target = value;
        self.remaining = 0;
    }
}

/// Which signal reaches the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// Processed signal (normal operation, or COMPARE WET at the dry loudness).
    Wet,
    /// Wet minus the pushed dry signal (with COMPARE WET, at the comparison's gain).
    Delta,
    /// Latency-aligned dry signal at unity gain (host bypass and COMPARE DRY).
    Dry,
}

impl Route {
    fn from_params(p: &EngineParams) -> Self {
        if p.bypass || p.compare == Compare::Dry {
            Route::Dry
        } else if p.delta {
            Route::Delta
        } else {
            Route::Wet
        }
    }
}

/// Linear crossfade weights over [`ROUTE_FADE_MS`]: of the three routes (wet, dry, delta), or
/// of the three module deltas (DELTA SOLO).
#[derive(Debug, Clone, Copy)]
struct RouteMix<const N: usize> {
    w: [f32; N],
    step: f32,
}

impl Route {
    /// Weights of wet, dry and delta.
    fn weights(self) -> [f32; 3] {
        match self {
            Route::Wet => [1.0, 0.0, 0.0],
            Route::Dry => [0.0, 1.0, 0.0],
            Route::Delta => [0.0, 0.0, 1.0],
        }
    }
}

impl DeltaSolo {
    /// Weights of the saturation, clipper and limiter deltas; they sum to ALL.
    fn weights(self) -> [f32; 3] {
        match self {
            DeltaSolo::All => [1.0, 1.0, 1.0],
            DeltaSolo::Sat => [1.0, 0.0, 0.0],
            DeltaSolo::Clip => [0.0, 1.0, 0.0],
            DeltaSolo::Lim => [0.0, 0.0, 1.0],
        }
    }
}

impl<const N: usize> RouteMix<N> {
    fn new(w: [f32; N], sample_rate: f32) -> Self {
        Self {
            w,
            step: 1.0 / (ROUTE_FADE_MS * 1e-3 * sample_rate),
        }
    }

    #[inline]
    fn next(&mut self, target: &[f32; N]) -> [f32; N] {
        for (w, &t) in self.w.iter_mut().zip(target) {
            *w = if *w < t {
                (*w + self.step).min(t)
            } else {
                (*w - self.step).max(t)
            };
        }
        self.w
    }
}

/// Writes `left`/`right` through the delays into `out`.
fn tap(left: &[f32], right: &[f32], out: &mut [Vec<f32>; 2], delays: &mut [DelayLine; 2]) {
    for ((x, o), delay) in [left, right].into_iter().zip(out).zip(delays) {
        for (o, &v) in o.iter_mut().zip(x) {
            *o = delay.process(v);
        }
    }
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

impl Engine {
    /// Creates an engine with default settings (48 kHz, real-time, 1024-sample blocks).
    /// Allocates; call [`Engine::prepare`] for other settings.
    pub fn new() -> Self {
        Self::build(DEFAULT_SAMPLE_RATE, DEFAULT_MAX_BLOCK, false)
    }

    fn build(sample_rate: f32, max_block: usize, offline: bool) -> Self {
        let saturation = Saturation::new(sample_rate, max_block);
        let clipper = DetailClipper::new(sample_rate, max_block);
        let transparent = TransparentClip::new(sample_rate, max_block, clipper.latency_samples());
        let limiter = Limiter::new(sample_rate, max_block);
        let safety = Limiter::tp_safety(sample_rate, max_block);
        let safety_latency = safety.latency_samples();
        let lim_tap_latency = limiter.latency_samples() + safety_latency;
        let sat_tap_latency = clipper.latency_samples() + lim_tap_latency;
        let latency = saturation.latency_samples() + sat_tap_latency;
        let delay_of = |samples: usize| {
            let mut d = DelayLine::new();
            d.allocate(samples);
            d.set_delay(samples);
            d
        };
        let delay = || delay_of(latency);
        let buf = || vec![0.0f32; max_block];
        let mut e = Self {
            sample_rate,
            max_block,
            offline,
            latency: latency as u32,
            saturation,
            attack: AttackRide::new(sample_rate),
            clipper,
            transparent,
            limiter,
            safety,
            dither: Dither::new(sample_rate),
            dry_delay: [delay(), delay()],
            pre_safety_delay: [delay_of(safety_latency), delay_of(safety_latency)],
            sat_tap_delay: [delay_of(sat_tap_latency), delay_of(sat_tap_latency)],
            clip_tap_delay: [delay_of(lim_tap_latency), delay_of(lim_tap_latency)],
            ceiling_delay: delay(),
            push_delay: delay(),
            push: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            ceiling: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            out_trim: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            clip_offset: Smoother::new(0.5 * GAIN_SMOOTH_MS, sample_rate),
            clip_offset_in: Smoother::new(0.5 * GAIN_SMOOTH_MS, sample_rate),
            alone: Ramp::new(limiter::MARGIN_GLIDE_MS, sample_rate),
            alone_target: 0.0,
            clip_params: ClipperParams {
                ceiling_db: 0.0,
                ..ClipperParams::default()
            },
            fresh: true,
            start_mute: latency - safety_latency,
            dry: [buf(), buf()],
            pre_safety: [buf(), buf()],
            sat_tap: [buf(), buf()],
            clip_tap: [buf(), buf()],
            delta: [buf(), buf()],
            ceiling_aligned: buf(),
            last_aligned_ceiling: 1.0,
            push_aligned: buf(),
            trim: buf(),
            routes: RouteMix::new(Route::Wet.weights(), sample_rate),
            solo: RouteMix::new(DeltaSolo::All.weights(), sample_rate),
            matcher: LoudnessMatch::new(sample_rate),
            match_gain: Ramp::new(MATCH_GLIDE_MS, sample_rate),
            match_ready: Ramp::new(MATCH_READY_GLIDE_MS, sample_rate),
            match_rise: db_to_lin(MATCH_RISE_DB_S / sample_rate),
            compare: Compare::Off,
            frozen_match: None,
            safety_clamps: 0,
            meter: MeterFrame::default(),
            in_meters: Meters::new(sample_rate),
            out_meters: Meters::new(sample_rate),
        };
        e.reset();
        e
    }

    /// Prepares for processing at `sample_rate` with blocks of at most `max_block` frames.
    ///
    /// `offline` is true when the host renders offline; together with
    /// [`EngineParams::offline16`] it selects 16x oversampling.
    ///
    /// This is the only method that may allocate. It also resets all state.
    pub fn prepare(&mut self, sample_rate: f32, max_block: usize, offline: bool) {
        let sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            DEFAULT_SAMPLE_RATE
        };
        let external = self.clipper.external_tables();
        let compare = self.compare;
        *self = Self::build(sample_rate, max_block.max(1), offline);
        self.compare = compare;
        self.set_external_shape_tables(external);
    }

    /// Diagnostic: switches the clipper's trim stage (on in the chain; see #20 in
    /// `docs/PLAN.md` §3). For measurements; `prepare` turns it back on.
    pub fn set_clipper_trim_enabled(&mut self, enabled: bool) {
        self.clipper.set_trim_enabled(enabled);
    }

    /// Diagnostic: switches the clipper's needle stage (#57; it only ever runs at 2x and
    /// above). For measurements of what the clipper itself does to an impulse; `prepare` turns
    /// it back on.
    pub fn set_clipper_needle_enabled(&mut self, enabled: bool) {
        self.clipper.set_needle_enabled(enabled);
    }

    /// Latency in samples that the host must compensate for.
    ///
    /// Constant for a given sample rate: it does not depend on oversampling, lookahead,
    /// module switches or offline rendering (latency policy in `docs/PLAN.md`).
    pub fn latency_samples(&self) -> u32 {
        self.latency
    }

    /// Latency in samples at `sample_rate`, without preparing an engine (allocates).
    pub fn latency_at(sample_rate: f32) -> u32 {
        Self::build(sample_rate, 64, false).latency
    }

    /// Clears all internal state (delay lines, filters, envelopes, meters, including
    /// integrated loudness, and the loudness match). A running comparison goes on, measured
    /// again. Real-time safe.
    pub fn reset(&mut self) {
        self.saturation.reset();
        self.attack.reset();
        self.clipper.reset();
        self.transparent.reset();
        self.limiter.reset();
        self.safety.reset();
        self.dither.reset();
        for d in self
            .dry_delay
            .iter_mut()
            .chain(&mut self.pre_safety_delay)
            .chain(&mut self.sat_tap_delay)
            .chain(&mut self.clip_tap_delay)
        {
            d.reset();
        }
        self.ceiling_delay.reset();
        self.push_delay.reset();
        self.last_aligned_ceiling = 1.0;
        self.fresh = true;
        self.start_mute = self.latency as usize - self.safety.latency_samples();
        self.matcher.reset();
        // Hosts reset the plugin whenever it is switched on or playback restarts. The
        // settings or the material may have changed since, so the old gain says nothing: a
        // running comparison plays dry again until it has been measured.
        self.frozen_match = None;
        self.safety_clamps = 0;
        self.in_meters.reset();
        self.out_meters.reset();
        self.meter = MeterFrame::default();
    }

    /// Resets the loudness and true-peak meters only (the GUI's RESET button). Real-time safe.
    pub fn reset_meters(&mut self) {
        self.in_meters.reset();
        self.out_meters.reset();
    }

    /// The sample rate passed to the last [`Engine::prepare`].
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// The maximum block size passed to the last [`Engine::prepare`].
    pub fn max_block(&self) -> usize {
        self.max_block
    }

    /// Whether the engine was prepared for offline rendering.
    pub fn is_offline(&self) -> bool {
        self.offline
    }

    /// The oversampling factor `params` would run at, given the prepared sample rate and
    /// offline mode.
    pub fn effective_oversampling(&self, params: &EngineParams) -> u32 {
        params
            .oversampling
            .effective_factor(self.sample_rate, self.offline && params.offline16)
    }

    /// Telemetry for the most recent [`Engine::process`] call. Peaks cover that call; the
    /// loudness readings are the running values at its end.
    pub fn meter(&self) -> MeterFrame {
        self.meter
    }

    /// Whether a COMPARE comparison (WET or DRY) is running (see the module docs).
    pub fn is_comparing(&self) -> bool {
        self.compare != Compare::Off
    }

    /// The match gain frozen for the running comparison, dB (`≤ 0`), if there is one.
    pub fn frozen_match_db(&self) -> Option<f32> {
        self.frozen_match.map(lin_to_db)
    }

    /// Hands the clipper's SHAPE tables to the caller: from now on SHAPE changes are reported
    /// by [`Engine::shape_request`] and must be built off the audio thread
    /// (`ShapeTables::new(σ)`) and installed with [`Engine::install_shape_tables`]. The plugin
    /// enables this; offline users leave it off and the tables are rebuilt in place.
    pub fn set_external_shape_tables(&mut self, external: bool) {
        self.clipper.set_external_tables(external);
    }

    /// Builds the clipper's SHAPE tables for `params` in place, so playback starts with the
    /// right curve even when tables are external. Allocates; call it after
    /// [`Engine::prepare`], off the audio thread.
    pub fn prime_shape_tables(&mut self, params: &EngineParams) {
        let external = self.clipper.external_tables();
        self.clipper.set_external_tables(false);
        self.clipper.set_params(&ClipperParams {
            ceiling_db: 0.0,
            ..ClipperParams::from_engine(params)
        });
        self.clipper.set_external_tables(external);
    }

    /// With external shape tables: the σ the current SHAPE needs, if the installed tables do
    /// not match it.
    pub fn shape_request(&self) -> Option<f64> {
        self.clipper.shape_request()
    }

    /// Installs clipper tables built elsewhere and crossfades to them. Returns the replaced
    /// tables, to be dropped off the audio thread. Real-time safe.
    pub fn install_shape_tables(&mut self, tables: ShapeTables) -> ShapeTables {
        self.clipper.install_shape_tables(tables)
    }

    /// Processes one stereo block in place. Real-time safe: no allocation, locking or I/O.
    ///
    /// `left` and `right` must have the same length; if they differ, only the common length is
    /// processed. Blocks longer than the prepared maximum are split internally, so any length
    /// is accepted. Parameters are read once per call; Push, ceiling and out trim are smoothed
    /// per sample, the stages smooth their own controls. Routing is described in the module
    /// docs.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32], params: &EngineParams) {
        debug_assert_eq!(left.len(), right.len(), "channel lengths differ");
        let len = left.len().min(right.len());
        // COMPARE is for listening: a render never contains it.
        let params = &EngineParams {
            compare: if self.offline {
                Compare::Off
            } else {
                params.compare
            },
            ..*params
        };
        self.apply_params(params);

        let mut meter = MeterFrame::default();
        let clamps_before = self.safety.clamp_count();
        for (l, r) in left[..len]
            .chunks_mut(self.max_block)
            .zip(right[..len].chunks_mut(self.max_block))
        {
            self.process_block(l, r, params, &mut meter);
        }
        self.fresh = false;
        let safety_hits = self.safety.clamp_count() - clamps_before;
        meter.clamp_count = meter
            .clamp_count
            .saturating_add(safety_hits.min(u64::from(u32::MAX)) as u32);
        meter.in_loudness = self.in_meters.readings();
        meter.out_loudness = self.out_meters.readings();
        // Negative only for a clipper without the limiter (#61); no −0.0000 from rounding. A
        // bypassed clipper has no threshold to show.
        let offset = lin_to_db(self.clip_offset.value);
        meter.clip_offset_db = if offset.abs() < 1e-4 || !params.clip_on {
            0.0
        } else {
            offset
        };
        meter.comparing = self.compare != Compare::Off;
        self.meter = meter;
    }

    /// Pushes the parameters into the stages and smoothers.
    fn apply_params(&mut self, p: &EngineParams) {
        let finite = |v: f32, fallback: f32| if v.is_finite() { v } else { fallback };
        let ceiling_db = finite(p.ceiling_db, 0.0).clamp(-24.0, 0.0);
        let ceiling = db_to_lin(ceiling_db);
        let push_db = finite(p.push_db, 0.0).clamp(-24.0, 48.0);
        self.push.target = db_to_lin(push_db);
        self.ceiling.target = ceiling;
        self.out_trim.target = db_to_lin(finite(p.out_trim_db, 0.0).clamp(-48.0, 0.0));
        // BALANCE only while the clipper and the limiter both run (#61). A bypassed clipper keeps
        // the threshold it would run with, so switching it moves nothing but its own fade.
        let balance = finite(p.balance, 100.0);
        let offset = applied_clip_offset_db(push_db, balance, true, p.lim_on, p.true_peak);
        self.clip_offset_in.target = db_to_lin(offset);
        // The limiter-off settings come in before the limiter lets go, and leave once it is
        // fully back (#61).
        let fully_on = self.limiter.is_fully_on() || (self.fresh && p.lim_on);
        self.alone_target = if p.lim_on && fully_on { 0.0 } else { 1.0 };
        if self.fresh {
            self.push.snap();
            self.ceiling.snap();
            self.out_trim.snap();
            self.clip_offset_in.snap();
            self.clip_offset.target = self.clip_offset_in.target;
            self.clip_offset.snap();
            self.alone.snap(self.alone_target);
        }

        let factor = self.effective_oversampling(p);
        let sat = SaturationParams {
            ceiling_db: 0.0,
            ..SaturationParams::from_engine(p)
        };
        self.saturation.set_params(&sat);
        self.saturation.set_oversampling(factor);
        // Switching the clip mode: the outgoing stage keeps running until the incoming one can
        // take over, then their outputs crossfade. (The very first block starts in its mode.)
        let transparent = p.clip_on && p.clip_mode == ClipMode::Transparent;
        let ride = if self.fresh {
            f32::from(u8::from(transparent))
        } else {
            self.transparent.weight()
        };
        let hold_ride = p.clip_on && ride > 0.0 && !self.clipper.is_settled();
        self.clipper.set_trim_headroom_db(self.trim_headroom_db());
        self.clip_params = ClipperParams {
            ceiling_db: lin_to_db(self.clip_offset.value),
            on: p.clip_on && (!transparent || ride < 1.0),
            ..ClipperParams::from_engine(p)
        };
        self.clipper.set_params(&self.clip_params);
        self.clipper.set_oversampling(factor);
        self.transparent
            .set_params(transparent || hold_ride, p.clip_speed);
        self.attack
            .set_amount(if p.clip_on { p.attack } else { 0.0 }, self.fresh);

        // The dither margin is absolute; inside the chain it is relative to the ceiling. Use
        // the lowest ceiling any sample in flight can leave with.
        let lowest = ceiling
            .min(self.ceiling.value)
            .min(self.last_aligned_ceiling);
        let margin = Dither::peak_error(p.dither, self.sample_rate) / lowest.max(1e-3);
        // HARD LIMIT keeps a wider true-peak margin while it is the only limiter (#61).
        self.safety
            .set_tp_safety_margin_db(if self.alone_target == 1.0 {
                limiter::TP_SAFETY_ALONE_MARGIN_DB
            } else {
                limiter::TP_SAFETY_MARGIN_DB
            });
        // The limiter switched off: it keeps working until the limiter-off settings are in and,
        // with the clipper on, the clipper's threshold has glided down to where it clips alone,
        // so HARD LIMIT never has to catch the glide (#61).
        let gliding = p.clip_on
            && self.clip_offset.value > self.clip_offset_in.target * db_to_lin(HANDOVER_DB);
        let handing_over = !p.lim_on
            && !self.fresh
            && (self.alone.value < 1.0 || !self.safety.margin_settled() || gliding);
        let lim = LimiterParams {
            enabled: p.lim_on || handing_over,
            ceiling_db: 0.0,
            dither_margin: margin,
            ..LimiterParams::from_engine(p, self.sample_rate)
        };
        self.limiter.set_params(&lim);
        self.safety.set_params(&lim);
        self.dither.set_mode(p.dither);

        // COMPARE: freeze the match gain when a comparison starts.
        if p.compare == Compare::Off {
            self.frozen_match = None;
            self.matcher.release();
        } else if self.compare == Compare::Off && self.matcher.is_settled() {
            self.frozen_match = Some(self.matcher.gain());
            self.matcher.hold();
        }
        self.compare = p.compare;
        if self.fresh {
            self.routes.w = Route::from_params(p).weights();
            self.solo.w = p.delta_solo.weights();
            // A plugin that starts inside a comparison plays the dry signal until the match has
            // been measured.
            let comparing = p.compare != Compare::Off;
            self.match_gain.snap(1.0);
            self.match_ready.snap(if comparing { 0.0 } else { 1.0 });
        }
    }

    /// The clipper trim's headroom: [`TRIM_HEADROOM_DB`] with the limiter, gliding to
    /// [`CLIP_ALONE_TRIM_HEADROOM_DB`] without it (#61).
    fn trim_headroom_db(&self) -> f32 {
        TRIM_HEADROOM_DB + (CLIP_ALONE_TRIM_HEADROOM_DB - TRIM_HEADROOM_DB) * self.alone.value
    }

    /// Runs the clipper with its threshold at the (smoothed) offset above the ceiling: in one
    /// go when the offset is steady, in [`CLIP_STEP`] pieces while it glides. ATTACK rides the
    /// gain in front of it, also in pieces: its ride and the clipping are not deepest at the
    /// same time, so the meter adds them up piece by piece.
    fn process_clipper(&mut self, left: &mut [f32], right: &mut [f32], meter: &mut MeterFrame) {
        let mut start = 0;
        let n = left.len();
        while start < n {
            let steady = self.clip_offset.value == self.clip_offset_in.target
                && self.clip_offset_in.value == self.clip_offset_in.target
                && self.alone.value == self.alone_target;
            let end = if steady && self.attack.is_idle() {
                n
            } else {
                (start + CLIP_STEP).min(n)
            };
            for _ in start..end {
                self.clip_offset.target = self.clip_offset_in.next();
                self.clip_offset.next();
                self.alone.next(self.alone_target);
            }
            let ceiling_db = lin_to_db(self.clip_offset.value);
            let headroom_db = self.trim_headroom_db();
            if ceiling_db != self.clip_params.ceiling_db
                || headroom_db != self.clipper.trim_headroom_db()
            {
                self.clip_params.ceiling_db = ceiling_db;
                self.clipper.set_trim_headroom_db(headroom_db);
                self.clipper.set_params(&self.clip_params);
            }
            let (l, r) = (&mut left[start..end], &mut right[start..end]);
            let attack_db = self.attack.process(l, r, self.clip_offset.value);
            self.transparent.gains(l, r, self.clip_offset.value);
            self.clipper.process(l, r);
            let ride_db = self.transparent.apply(l, r, self.clipper.aligned_input());
            let clip_db = if self.transparent.weight() == 1.0 {
                ride_db
            } else {
                ride_db.max(self.clipper.gain_reduction_db())
            };
            meter.clip_gr_db = meter.clip_gr_db.max(clip_db + attack_db);
            start = end;
        }
    }

    /// Processes at most `max_block` frames.
    fn process_block(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        params: &EngineParams,
        meter: &mut MeterFrame,
    ) {
        let n = left.len();
        for x in left.iter_mut().chain(right.iter_mut()) {
            *x = if x.is_finite() {
                x.clamp(-INPUT_LIMIT, INPUT_LIMIT)
            } else {
                0.0
            };
        }
        self.in_meters.process(left, right, &mut meter.in_true_peak);
        for ch in 0..2 {
            let x = if ch == 0 { &*left } else { &*right };
            meter.in_peak[ch] = x.iter().fold(meter.in_peak[ch], |m, v| m.max(v.abs()));
        }

        // Input gain Push / C, the aligned dry signal and the gains that go with it.
        {
            let [dry_l, dry_r] = &mut self.dry;
            for i in 0..n {
                let push = self.push.next();
                let ceiling = self.ceiling.next();
                self.ceiling_aligned[i] = self.ceiling_delay.process(ceiling);
                self.push_aligned[i] = self.push_delay.process(push);
                self.trim[i] = self.out_trim.next();
                dry_l[i] = self.dry_delay[0].process(left[i]);
                dry_r[i] = self.dry_delay[1].process(right[i]);
                let g = push / ceiling;
                left[i] *= g;
                right[i] *= g;
            }
        }

        // Each module's output is tapped and delayed to line up with the TP safety's output:
        // the module deltas (DELTA SOLO) are differences of neighbouring taps.
        self.saturation.process(left, right);
        tap(left, right, &mut self.sat_tap, &mut self.sat_tap_delay);
        self.process_clipper(left, right, meter);
        tap(left, right, &mut self.clip_tap, &mut self.clip_tap_delay);
        self.limiter.process(left, right);
        meter.lim_gr_db = meter.lim_gr_db.max(self.limiter.gain_reduction_db());
        // Delta is tapped here, before the backstops.
        tap(
            left,
            right,
            &mut self.pre_safety,
            &mut self.pre_safety_delay,
        );
        if self.start_mute > 0 {
            let m = self.start_mute.min(n);
            left[..m].fill(0.0);
            right[..m].fill(0.0);
            self.start_mute -= m;
        }
        self.safety.process(left, right);
        meter.safety_gr_db = meter.safety_gr_db.max(self.safety.gain_reduction_db());

        // Back to the ceiling, safety clamp, delta, out trim.
        let clamp = self.safety.clamp_level();
        let [dry_l, dry_r] = &self.dry;
        let [delta_l, delta_r] = &mut self.delta;
        let [pre_l, pre_r] = &self.pre_safety;
        let [sat_l, sat_r] = &self.sat_tap;
        let [clip_l, clip_r] = &self.clip_tap;
        let solo_target = params.delta_solo.weights();
        for i in 0..n {
            let c = self.ceiling_aligned[i];
            let level = c * clamp;
            let push = self.push_aligned[i];
            let solo = self.solo.next(&solo_target);
            for (y, d, taps, dl) in [
                (
                    &mut left[i],
                    dry_l[i],
                    [sat_l[i], clip_l[i], pre_l[i]],
                    &mut delta_l[i],
                ),
                (
                    &mut right[i],
                    dry_r[i],
                    [sat_r[i], clip_r[i], pre_r[i]],
                    &mut delta_r[i],
                ),
            ] {
                let mut z = *y * c;
                if z.abs() > level {
                    z = level.copysign(z);
                    meter.clamp_count = meter.clamp_count.saturating_add(1);
                }
                let [sat, clip, pre] = taps;
                *dl = if solo == [1.0; 3] {
                    c * pre - push * d
                } else {
                    let [ws, wc, wl] = solo;
                    ws * (c * sat - push * d) + c * (wc * (clip - sat) + wl * (pre - clip))
                };
                *y = z * self.trim[i];
            }
        }
        self.last_aligned_ceiling = self.ceiling_aligned[n - 1];
        if params.dither != DitherMode::Off {
            self.dither.process(left, right);
        }

        // Output loudness and true peak measure the processed signal (after out trim and
        // dither), whatever route is heard: auditioning delta or a bypass must not corrupt
        // integrated loudness, true peak or PLR, and COMPARE WET would otherwise read the
        // attenuated wet signal.
        self.out_meters
            .process(left, right, &mut meter.out_true_peak);

        // COMPARE and routing. The matcher always runs; a comparison holds its frozen gain.
        let target = Route::from_params(params).weights();
        let comparing = self.compare != Compare::Off;
        for i in 0..n {
            let wet = [left[i], right[i]];
            let dry = [dry_l[i], dry_r[i]];
            let m = self.matcher.process(wet, dry);
            // Until the matcher has measured enough audio, a comparison follows its live
            // estimate (never above 1), and freezes it as soon as it has.
            if comparing && self.frozen_match.is_none() && self.matcher.is_settled() {
                self.frozen_match = Some(m);
                self.matcher.hold();
            }
            // Much louder material than the gain was measured on: back to dry, measure again.
            if !self.matcher.is_ready() {
                self.frozen_match = None;
            }
            let measured = !comparing || self.matcher.is_ready();
            let gain = match self.frozen_match {
                _ if !comparing => 1.0,
                Some(frozen) => frozen,
                None if measured => m,
                // Not measured yet: hold while the output fades to the dry signal.
                None => self.match_gain.value,
            };
            let unheard = self.match_ready.value == 0.0;
            let ready = self.match_ready.next(if measured { 1.0 } else { 0.0 });
            let g = if unheard {
                // Only the dry signal plays: take the measured gain at once.
                self.match_gain.snap(gain);
                gain
            } else if comparing && gain > self.match_gain.value {
                // Up only slowly: the first estimates read high and would jump.
                self.match_gain
                    .snap((self.match_gain.value * self.match_rise).min(gain));
                self.match_gain.value
            } else {
                self.match_gain.next(gain)
            };
            let [ww, wd, wx] = self.routes.next(&target);
            if ww == 1.0 && g == 1.0 && ready == 1.0 {
                continue;
            }
            let g = ready * g;
            let wd = wd + (1.0 - ready) * ww;
            left[i] = g * (ww * wet[0] + wx * delta_l[i]) + wd * dry[0];
            right[i] = g * (ww * wet[1] + wx * delta_r[i]) + wd * dry[1];
        }
        // The attenuation the wet or delta part of the output carries (0 dB when only the dry
        // signal is heard).
        let [ww, _, wx] = self.routes.w;
        let heard =
            1.0 - self.match_ready.value * (ww + wx) * (1.0 - self.match_gain.value.min(1.0));
        meter.match_gain_db = lin_to_db(heard.max(1e-6)).min(0.0);

        // The sample peak (the OUT bar) is what is heard, like the history and scope.
        for ch in 0..2 {
            let y = if ch == 0 { &*left } else { &*right };
            meter.out_peak[ch] = y.iter().fold(meter.out_peak[ch], |m, v| m.max(v.abs()));
        }
        meter.frames = meter.frames.saturating_add(n as u32);
    }
}

/// How fast the match gain may rise during a comparison, dB per second.
const MATCH_RISE_DB_S: f32 = 12.0;

/// Crossfade from the dry to the matched wet signal once a comparison has been measured, and
/// back when one starts unmeasured, ms.
const MATCH_READY_GLIDE_MS: f32 = 20.0;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::LEGACY_DEFAULT_PUSH_DB;

    /// The defaults with the Push that was the default before #55 (+14 dB), so every stage
    /// has work to do. The tests were written for it.
    fn pushed() -> EngineParams {
        EngineParams {
            push_db: LEGACY_DEFAULT_PUSH_DB,
            ..EngineParams::default()
        }
    }

    fn quiet_params() -> EngineParams {
        EngineParams {
            ceiling_db: 0.0,
            ..pushed()
        }
    }

    fn run(e: &mut Engine, input: &[f32], p: &EngineParams) -> Vec<f32> {
        let mut l = input.to_vec();
        let mut r = input.to_vec();
        for (cl, cr) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
            e.process(cl, cr, p);
        }
        assert_eq!(l, r);
        l
    }

    #[test]
    fn latency_table() {
        for (fs, want) in [
            (44_100.0, 599),
            (48_000.0, 575),
            (88_200.0, 984),
            (96_000.0, 995),
            (176_400.0, 1756),
            (192_000.0, 1835),
        ] {
            assert_eq!(Engine::latency_at(fs), want, "{fs}");
        }
    }

    #[test]
    fn push_and_trim_apply_gain() {
        let mut e = Engine::new();
        e.prepare(48_000.0, 64, false);
        let p = EngineParams {
            push_db: 6.0,
            out_trim_db: -3.0,
            sat_on: false,
            ..quiet_params()
        };
        let x = vec![0.01_f32; 2000];
        let y = run(&mut e, &x, &p);
        let lat = e.latency_samples() as usize;
        let expected = 0.01 * db_to_lin(3.0);
        for &v in &y[lat + 10..] {
            assert!((v - expected).abs() < 1e-6, "{v}");
        }
        assert_eq!(e.meter().clamp_count, 0);
    }

    #[test]
    fn ceiling_holds_with_garbage_input() {
        let mut e = Engine::new();
        e.prepare(44_100.0, 128, false);
        for (ceiling_db, clip_detail) in [-3.0_f32, -1.0, -0.1, 0.0]
            .into_iter()
            .flat_map(|c| [(c, crate::params::DEFAULT_DETAIL), (c, 100.0)])
        {
            e.reset();
            let p = EngineParams {
                push_db: 24.0,
                clip_detail,
                ceiling_db,
                ..pushed()
            };
            let ceiling = db_to_lin(ceiling_db);
            let mut l: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.05).sin()).collect();
            let mut r: Vec<f32> = l.iter().map(|x| -x * 1.7).collect();
            l[10] = f32::NAN;
            r[20] = f32::INFINITY;
            l[30] = 1e30;
            e.process(&mut l, &mut r, &p);
            for &y in l.iter().chain(&r) {
                assert!(
                    y.is_finite() && y.abs() <= ceiling,
                    "{y} > {ceiling} at {ceiling_db} dB"
                );
            }
            assert_eq!(e.meter().clamp_count, 0);
        }
    }

    #[test]
    fn delta_is_silent_without_processing() {
        let mut e = Engine::new();
        let p = EngineParams {
            push_db: 6.0,
            delta: true,
            sat_on: false,
            ..quiet_params()
        };
        // SHAPE 75% is not exactly linear anywhere (its cubic term is tiny at low levels):
        // at -34 dBFS after Push the residual is about -135 dB.
        let x: Vec<f32> = (0..4000).map(|i| 0.01 * (i as f32 * 0.01).sin()).collect();
        let y = run(&mut e, &x, &p);
        assert!(
            y.iter().all(|&v| v.abs() < 1e-7),
            "{:?}",
            y.iter().fold(0.0f32, |m, v| m.max(v.abs()))
        );
    }

    /// Delta shows what the modules do, not the backstops (#8): with every module bypassed and
    /// the signal pushed 12 dB over the ceiling, TP safety (HARD LIMIT) does all the limiting,
    /// and delta stays silent.
    #[test]
    fn delta_excludes_tp_safety_on_loud_signals() {
        let fs = 48_000.0;
        let x: Vec<f32> = (0..24_000)
            .map(|i| 0.9 * (std::f32::consts::TAU * 220.0 * i as f32 / fs).sin())
            .collect();
        let off = EngineParams {
            push_db: 12.0,
            sat_on: false,
            clip_on: false,
            lim_on: false,
            ..quiet_params()
        };
        let mut e = Engine::new();
        e.prepare(fs, 256, false);
        let mut safety_gr = 0.0f32;
        let (mut l, mut r) = (x.clone(), x.clone());
        for (a, b) in l.chunks_mut(256).zip(r.chunks_mut(256)) {
            e.process(a, b, &off);
            safety_gr = safety_gr.max(e.meter().safety_gr_db);
        }
        let wet_peak = l.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(safety_gr > 10.0, "TP safety should limit: {safety_gr} dB");
        assert!(wet_peak <= 1.0, "{wet_peak}");

        e.reset();
        let y = run(&mut e, &x, &EngineParams { delta: true, ..off });
        let peak = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak < 1e-6, "TP safety leaks into delta: {peak}");

        // With the limiter on, delta carries its work (more than 10 dB of reduction).
        e.reset();
        let lim = EngineParams {
            delta: true,
            lim_on: true,
            ..off
        };
        let y = run(&mut e, &x, &lim);
        let peak = y.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!(peak > 2.0, "limiter work missing from delta: {peak}");
    }

    /// A dense test signal: bass, mids, highs and a decaying hit every 0.25 s.
    fn busy_signal(fs: f32, n: usize, amp: f32) -> Vec<f32> {
        use std::f32::consts::TAU;
        (0..n)
            .map(|i| {
                let t = i as f32 / fs;
                let hit = (-((i % 12_000) as f32) / 400.0).exp();
                amp * (0.5 * (TAU * 55.0 * t).sin()
                    + 0.3 * (TAU * 440.0 * t).sin()
                    + 0.2 * (TAU * 3_100.0 * t).sin()
                    + 0.6 * hit * (TAU * 180.0 * t).sin())
            })
            .collect()
    }

    fn peak(x: &[f32]) -> f32 {
        x.iter().fold(0.0f32, |m, v| m.max(v.abs()))
    }

    fn delta_of(x: &[f32], p: &EngineParams, solo: DeltaSolo) -> Vec<f32> {
        let mut e = Engine::new();
        let p = EngineParams {
            delta: true,
            delta_solo: solo,
            ..*p
        };
        run(&mut e, x, &p)
    }

    /// COMPARE WET with DELTA (#36): the normal delta at the frozen match gain, for every
    /// solo; the match does not move. DRY ignores DELTA.
    #[test]
    fn delta_plays_in_compare_wet() {
        let x = busy_signal(48_000.0, 6 * 48_000, 0.5);
        let start = 5 * 48_000 / 256;
        for solo in [
            DeltaSolo::All,
            DeltaSolo::Sat,
            DeltaSolo::Clip,
            DeltaSolo::Lim,
        ] {
            let render = |compare: Compare, delta: bool| {
                let mut e = Engine::new();
                let (mut l, mut r) = (x.clone(), x.clone());
                for (k, (a, b)) in l.chunks_mut(256).zip(r.chunks_mut(256)).enumerate() {
                    let on = k >= start;
                    let p = EngineParams {
                        compare: if on { compare } else { Compare::Off },
                        delta: on && delta,
                        delta_solo: solo,
                        ..pushed()
                    };
                    e.process(a, b, &p);
                }
                (l, e)
            };
            let (plain, _) = render(Compare::Off, true);
            let (matched, e) = render(Compare::Wet, true);
            let (_, wet) = render(Compare::Wet, false);
            let gain_db = e.frozen_match_db().expect("settled");
            assert!(gain_db < -1.0, "{gain_db}");
            assert_eq!(e.frozen_match_db(), wet.frozen_match_db());
            assert!((e.meter().match_gain_db - gain_db).abs() < 1e-3);
            let g = db_to_lin(gain_db);
            let settled = (start + 10) * 256;
            assert!(peak(&matched[settled..]) > 1e-3, "{solo:?} silent");
            for (m, p) in matched[settled..].iter().zip(&plain[settled..]) {
                assert!((m - g * p).abs() < 1e-5, "{solo:?}: {m} vs {}", g * p);
            }
            let (dry, _) = render(Compare::Dry, true);
            let (dry_plain, _) = render(Compare::Dry, false);
            assert_eq!(dry[settled..], dry_plain[settled..]);
        }
    }

    /// TRANSPARENT CLIP (#27) in the chain: the ceiling holds, latency and BALANCE are the
    /// clipper's, a pushed bass sine keeps its shape at SPEED 0, and its work is the CLIP
    /// delta.
    #[test]
    fn transparent_clip_keeps_the_wave_and_the_ceiling() {
        let w = std::f32::consts::TAU * 99.6 / 48_000.0;
        let x: Vec<f32> = (0..96_000).map(|i| (w * i as f32).sin()).collect();
        let params = |clip_mode, clip_speed| EngineParams {
            push_db: 24.0,
            sat_amount: 0.0,
            clip_mode,
            clip_speed,
            ..pushed()
        };
        let crest = |p: &EngineParams| {
            let mut e = Engine::new();
            let y = run(&mut e, &x, p);
            assert_eq!(e.meter().clamp_count, 0);
            assert!(peak(&y) <= db_to_lin(p.ceiling_db) + 1e-6);
            let tail = &y[48_000..];
            let rms = (tail.iter().map(|v| v * v).sum::<f32>() / tail.len() as f32).sqrt();
            lin_to_db(peak(tail) / rms)
        };
        let old = crest(&params(ClipMode::Clip, 0.0));
        let slow = crest(&params(ClipMode::Transparent, 0.0));
        let fast = crest(&params(ClipMode::Transparent, 100.0));
        eprintln!("99.6 Hz, Push +24: clip {old:.2}, transparent {slow:.2} / {fast:.2} dB");
        assert!(slow > 2.8, "{slow}");
        assert!(old < 0.5 && fast > old + 0.3 && fast < 2.0, "{old} {fast}");

        let y = busy_signal(48_000.0, 24_000, 0.5);
        let p = params(ClipMode::Transparent, 50.0);
        assert!(peak(&delta_of(&y, &p, DeltaSolo::Clip)) > 0.05);
        assert!(peak(&delta_of(&y, &p, DeltaSolo::Sat)) < 1e-6);
    }

    /// DELTA SOLO (#13): saturation with no drive does nothing, so its delta is silent while
    /// the clipper and limiter deltas carry the work.
    #[test]
    fn delta_solo_sat_nulls_at_drive_zero() {
        let x = busy_signal(48_000.0, 24_000, 0.5);
        let p = EngineParams {
            sat_amount: 0.0,
            ..pushed()
        };
        let sat = peak(&delta_of(&x, &p, DeltaSolo::Sat));
        let clip = peak(&delta_of(&x, &p, DeltaSolo::Clip));
        let lim = peak(&delta_of(&x, &p, DeltaSolo::Lim));
        eprintln!("drive 0: sat {sat:e} clip {clip} lim {lim}");
        assert!(sat < 1e-6, "SAT delta at drive 0: {sat:e}");
        assert!(clip > 0.05 && lim > 0.01, "clip {clip} lim {lim}");
    }

    /// DELTA SOLO (#13): below the clipper threshold the clipper does nothing (its SHAPE curve
    /// is linear to about −135 dB there) and neither does the limiter, so their deltas are
    /// silent; saturation still shows.
    #[test]
    fn delta_solo_clip_nulls_below_threshold() {
        let x = busy_signal(48_000.0, 24_000, 0.02);
        let p = EngineParams {
            push_db: 6.0,
            sat_amount: 60.0,
            ..quiet_params()
        };
        let sat = peak(&delta_of(&x, &p, DeltaSolo::Sat));
        let clip = peak(&delta_of(&x, &p, DeltaSolo::Clip));
        let lim = peak(&delta_of(&x, &p, DeltaSolo::Lim));
        eprintln!("below threshold: sat {sat:e} clip {clip:e} lim {lim:e}");
        assert!(clip < 1e-6, "CLIP delta below threshold: {clip:e}");
        assert!(lim < 1e-6, "LIM delta below threshold: {lim:e}");
        // The tape Drive (#16) is calibrated at the post-Push peak level (`u ≈ 4`); at this
        // quiet level (`u ≈ 0.04`) its residual is about −100 dBFS, still well above the
        // other two.
        assert!(sat > 4e-6, "SAT delta missing: {sat:e}");
    }

    /// DELTA SOLO (#13): the three module deltas add up to ALL, and each one carries work when
    /// every module is busy. ATTACK (#45) is in CLIP.
    #[test]
    fn delta_solos_sum_to_all() {
        for attack in [0.0, 100.0] {
            check_delta_sum(attack);
        }
    }

    fn check_delta_sum(attack: f32) {
        let x = busy_signal(48_000.0, 48_000, 0.5);
        let p = EngineParams {
            push_db: 16.0,
            sat_amount: 60.0,
            attack,
            ..pushed()
        };
        let all = delta_of(&x, &p, DeltaSolo::All);
        let parts = [DeltaSolo::Sat, DeltaSolo::Clip, DeltaSolo::Lim].map(|s| delta_of(&x, &p, s));
        let err = (0..x.len())
            .map(|i| (parts[0][i] + parts[1][i] + parts[2][i] - all[i]).abs())
            .fold(0.0f32, f32::max);
        let peaks = parts.each_ref().map(|d| peak(d));
        eprintln!("all {} parts {peaks:?} sum error {err:e}", peak(&all));
        assert!(peaks.iter().all(|&p| p > 0.01), "{peaks:?}");
        assert!(err < 1e-5, "SAT + CLIP + LIM differs from ALL by {err:e}");
    }

    /// ATTACK (#45): its delta is in CLIP alone, the CLIP GR meter shows it, and clipper off
    /// (a diagnostic) takes it along.
    #[test]
    fn attack_belongs_to_the_clipper() {
        let x = busy_signal(48_000.0, 48_000, 0.5);
        let p = |attack, clip_on| EngineParams {
            push_db: 16.0,
            attack,
            clip_on,
            ..pushed()
        };
        let solo = |attack, clip_on, s| delta_of(&x, &p(attack, clip_on), s);
        assert_eq!(
            solo(0.0, true, DeltaSolo::Sat),
            solo(80.0, true, DeltaSolo::Sat)
        );
        assert_ne!(
            solo(0.0, true, DeltaSolo::Clip),
            solo(80.0, true, DeltaSolo::Clip)
        );
        for s in [DeltaSolo::Clip, DeltaSolo::All] {
            assert_eq!(solo(0.0, false, s), solo(80.0, false, s));
        }
        let gr = |attack| {
            let mut e = Engine::new();
            e.prepare(48_000.0, 512, false);
            // Hits with gaps, where only the ride works.
            let hit = |i: usize| 0.6 * (-((i % 12_000) as f32) / 3_000.0).exp();
            let mut l: Vec<f32> = (0..x.len())
                .map(|i| hit(i) * ((i % 12_000) as f32 * 0.0131).sin())
                .collect();
            let mut r = l.clone();
            let mut sum = 0.0;
            for (l, r) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
                e.process(l, r, &p(attack, true));
                sum += e.meter().clip_gr_db;
            }
            sum / (x.len() as f32 / 512.0)
        };
        let (off, on) = (gr(0.0), gr(80.0));
        assert!(on > off + 0.2, "CLIP GR {off} -> {on} dB");
    }

    /// ATTACK (#45) works against the clipper's threshold, which BALANCE moves: what only the
    /// limiter turns down sets off nothing.
    #[test]
    fn attack_follows_balance() {
        // Peaks 4 dB over the ceiling after Push.
        let x = busy_signal(48_000.0, 48_000, 1.0);
        let gain = 10f32.powf((4.0 - 8.0) / 20.0) / peak(&x);
        let x: Vec<f32> = x.iter().map(|v| v * gain).collect();
        let out = |balance, attack| {
            let p = EngineParams {
                push_db: 8.0,
                sat_amount: 0.0,
                balance,
                attack,
                ..quiet_params()
            };
            run(&mut Engine::new(), &x, &p)
        };
        // At 0% the clipper starts 6 dB over the ceiling, at 100% at the ceiling.
        assert_eq!(out(0.0, 100.0), out(0.0, 0.0));
        assert_ne!(out(100.0, 100.0), out(100.0, 0.0));
    }

    /// An engine reset in the middle of a duck starts ATTACK over.
    #[test]
    fn reset_clears_attack() {
        let x = busy_signal(48_000.0, 24_000, 0.5);
        let p = EngineParams {
            push_db: 16.0,
            attack: 100.0,
            ..pushed()
        };
        let mut e = Engine::new();
        e.prepare(48_000.0, 512, false);
        let fresh = run(&mut e, &x, &p);
        // Ends 80 ms after a hit, while the duck is down.
        run(&mut e, &x[..15_840], &p);
        e.reset();
        assert_eq!(run(&mut e, &x, &p), fresh);
    }

    /// Changing DELTA SOLO while delta plays crossfades linearly over [`ROUTE_FADE_MS`]: the
    /// output is exactly the blend of the two solo renders, with no step at the switch.
    #[test]
    fn delta_solo_switch_crossfades() {
        let x = busy_signal(48_000.0, 24_000, 0.5);
        let p = EngineParams {
            delta: true,
            ..pushed()
        };
        let lim = delta_of(&x, &p, DeltaSolo::Lim);
        let sat = delta_of(&x, &p, DeltaSolo::Sat);

        let switch = 50 * 256;
        let mut e = Engine::new();
        let (mut l, mut r) = (x.clone(), x.clone());
        for (k, (a, b)) in l.chunks_mut(256).zip(r.chunks_mut(256)).enumerate() {
            let delta_solo = if k * 256 < switch {
                DeltaSolo::Lim
            } else {
                DeltaSolo::Sat
            };
            e.process(a, b, &EngineParams { delta_solo, ..p });
        }

        let fade = ROUTE_FADE_MS * 1e-3 * 48_000.0;
        let mut err = 0.0f32;
        let mut moved = 0.0f32;
        for i in 0..x.len() {
            let t = ((i + 1).saturating_sub(switch) as f32 / fade).min(1.0);
            let want = (1.0 - t) * lim[i] + t * sat[i];
            err = err.max((l[i] - want).abs());
            if t > 0.0 && t < 1.0 {
                moved = moved.max((sat[i] - lim[i]).abs());
            }
        }
        eprintln!("blend error {err:e}; solo deltas differ by up to {moved} during the fade");
        // The two solos differ a lot during the fade, so a hard switch would be far off.
        assert!(moved > 0.05, "{moved}");
        assert!(
            err < 1e-4,
            "not a {fade}-sample linear crossfade: error {err}"
        );
    }

    #[test]
    fn bypass_modes_pass_dry() {
        for p in [
            EngineParams {
                bypass: true,
                ..pushed()
            },
            EngineParams {
                compare: Compare::Dry,
                delta: true,
                ..pushed()
            },
        ] {
            let mut e = Engine::new();
            let input: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.3).sin() * 0.99).collect();
            let y = run(&mut e, &input, &p);
            let latency = e.latency_samples() as usize;
            assert_eq!(&y[latency..], &input[..input.len() - latency]);
        }
    }

    /// The eight combinations of the module bypasses (#61), SAT, CLIP, LIM on or off.
    fn bypass_combinations() -> impl Iterator<Item = (bool, bool, bool)> {
        (0..8).map(|k| (k & 1 == 0, k & 2 == 0, k & 4 == 0))
    }

    /// Bypassing never changes the latency: an impulse comes out after the same number of
    /// samples with every combination.
    #[test]
    fn bypass_keeps_the_latency() {
        for (sat_on, clip_on, lim_on) in bypass_combinations() {
            let p = EngineParams {
                push_db: 0.0,
                sat_on,
                clip_on,
                lim_on,
                ..quiet_params()
            };
            let mut e = Engine::new();
            let mut x = vec![0.0f32; 4000];
            x[100] = 0.25;
            let y = run(&mut e, &x, &p);
            let at = (0..y.len()).max_by(|&a, &b| y[a].abs().total_cmp(&y[b].abs()));
            let latency = e.latency_samples() as usize;
            assert_eq!(latency, Engine::latency_at(48_000.0) as usize);
            assert_eq!(at, Some(100 + latency), "{sat_on} {clip_on} {lim_on}");
        }
    }

    /// DELTA SOLO of a bypassed module is silent (it changes nothing), and the others still
    /// add up to ALL.
    #[test]
    fn bypassed_module_solo_is_silent() {
        let x = busy_signal(48_000.0, 24_000, 0.5);
        for (solo, off) in [
            (DeltaSolo::Sat, (false, true, true)),
            (DeltaSolo::Clip, (true, false, true)),
            (DeltaSolo::Lim, (true, true, false)),
        ] {
            let p = EngineParams {
                sat_on: off.0,
                clip_on: off.1,
                lim_on: off.2,
                sat_amount: 60.0,
                ..pushed()
            };
            let on = delta_of(&x, &pushed(), solo);
            assert!(peak(&on[6000..]) > 0.01, "{solo:?} does nothing when on");
            let y = delta_of(&x, &p, solo);
            assert!(peak(&y) < 1e-5, "{solo:?} bypassed: {}", peak(&y));
            let all = delta_of(&x, &p, DeltaSolo::All);
            let sum: Vec<f32> = [DeltaSolo::Sat, DeltaSolo::Clip, DeltaSolo::Lim]
                .into_iter()
                .map(|s| delta_of(&x, &p, s))
                .reduce(|a, b| a.iter().zip(&b).map(|(a, b)| a + b).collect())
                .unwrap();
            let err = all
                .iter()
                .zip(&sum)
                .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(err < 1e-5, "{solo:?} bypassed: sum off by {err}");
        }
    }

    /// BALANCE only applies while the clipper and the limiter both run (#61): with one of them
    /// bypassed every BALANCE gives the same output, and a clipper alone sits under the
    /// ceiling.
    #[test]
    fn balance_is_ignored_with_clipper_or_limiter_bypassed() {
        let x = busy_signal(48_000.0, 12_000, 0.5);
        let render = |balance, clip_on, lim_on| {
            let mut e = Engine::new();
            let p = EngineParams {
                balance,
                clip_on,
                lim_on,
                ..pushed()
            };
            let y = run(&mut e, &x, &p);
            (y, e.meter().clip_offset_db)
        };
        for (clip_on, lim_on, want) in [
            (true, false, crate::params::clip_alone_offset_db(true)),
            (false, true, 0.0),
            (false, false, 0.0),
        ] {
            let (a, offset) = render(0.0, clip_on, lim_on);
            let (b, _) = render(100.0, clip_on, lim_on);
            assert_eq!(a, b, "clip {clip_on}, lim {lim_on}");
            assert!((offset - want).abs() < 1e-4, "{offset}");
        }
        // With both on it does change the sound.
        let (a, offset) = render(0.0, true, true);
        assert_ne!(a, render(100.0, true, true).0);
        assert!(
            (offset - crate::params::MAX_CLIP_OFFSET_DB).abs() < 1e-3,
            "{offset}"
        );
    }

    /// Toggling a bypass fades (#61): the output never steps. A 50 Hz tone pushed hard into
    /// the chain, each module switched mid-way; the largest sample-to-sample move during the
    /// switch stays near that of the steady renders on either side, while the two renders
    /// differ by far more than that, so a hard switch would show as a jump.
    #[test]
    fn bypass_toggles_do_not_click() {
        let fs = 48_000.0;
        let n = 24_000;
        let switch = 12_032;
        let x: Vec<f32> = (0..n)
            .map(|i| 0.5 * (std::f32::consts::TAU * 50.0 * i as f32 / fs).sin())
            .collect();
        let step = |y: &[f32]| {
            y.windows(2)
                .skip(4000)
                .fold(0.0f32, |m, w| m.max((w[1] - w[0]).abs()))
        };
        for module in 0..3 {
            let with = |on: bool| {
                let mut p = EngineParams {
                    sat_amount: 100.0,
                    ..pushed()
                };
                match module {
                    0 => p.sat_on = on,
                    1 => p.clip_on = on,
                    _ => p.lim_on = on,
                }
                p
            };
            let steady = |on| run(&mut Engine::new(), &x, &with(on));
            let (a, b) = (steady(true), steady(false));
            let mut e = Engine::new();
            let (mut l, mut r) = (x.clone(), x.clone());
            for (k, (cl, cr)) in l.chunks_mut(256).zip(r.chunks_mut(256)).enumerate() {
                e.process(cl, cr, &with(k * 256 < switch));
            }
            let lat = e.latency_samples() as usize;
            let jump =
                (switch + lat..switch + lat + 2400).fold(0.0f32, |m, i| m.max((a[i] - b[i]).abs()));
            let limit = step(&a).max(step(&b));
            let moved = step(&l);
            assert!(
                moved <= 1.2 * limit + 1e-3,
                "module {module}: step {moved} vs steady {limit}"
            );
            assert!(
                jump > 4.0 * limit,
                "module {module}: renders differ by {jump}"
            );
        }
    }

    /// Power above 8 kHz of `y` in 1024-sample Hann frames every 256 samples, dBFS.
    fn hf_frames_db(y: &[f32], fs: f32) -> Vec<f32> {
        use rustfft::FftPlanner;
        use rustfft::num_complex::Complex;
        const N: usize = 1024;
        let w: Vec<f32> = (0..N)
            .map(|i| 0.5 - 0.5 * (std::f32::consts::TAU * i as f32 / N as f32).cos())
            .collect();
        let norm = 2.0 / w.iter().map(|v| v * v).sum::<f32>();
        let fft = FftPlanner::new().plan_fft_forward(N);
        let k0 = (8000.0 / fs * N as f32) as usize;
        y.windows(N)
            .step_by(256)
            .map(|frame| {
                let mut buf: Vec<Complex<f32>> = frame
                    .iter()
                    .zip(&w)
                    .map(|(&v, &w)| Complex::new(v * w, 0.0))
                    .collect();
                fft.process(&mut buf);
                let p: f32 = buf[k0..N / 2].iter().map(|c| c.norm_sqr()).sum();
                10.0 * (p * norm).max(1e-30).log10()
            })
            .collect()
    }

    /// Toggling a bypass adds no burst of high-frequency noise (#61): 50 Hz + 1 kHz at Push
    /// +9 dB, 8x, each module switched off and on. The energy above 8 kHz in the 250 ms after
    /// the switch stays within 3 dB of the steady level on either side (about -104 dBFS). When
    /// the limiter's switch moved the clipper's threshold in steps (one per 32 samples) it rose
    /// to -55 dBFS, and the clipper's switch to -64 dBFS.
    #[test]
    fn bypass_toggles_add_no_hf_burst() {
        let fs = 48_000.0;
        let n = 48_000;
        let switch = 19_200;
        let x: Vec<f32> = (0..n)
            .map(|i| {
                // In f64: an f32 phase would add noise at -65 dBFS above 8 kHz.
                let t = std::f64::consts::TAU * i as f64 / f64::from(fs);
                (0.3 * (50.0 * t).sin() + 0.1 * (1000.0 * t).sin()) as f32
            })
            .collect();
        for module in 0..3 {
            for turn_on in [false, true] {
                let with = |on: bool| {
                    let mut p = EngineParams {
                        push_db: 9.0,
                        oversampling: crate::params::Oversampling::X8,
                        ..EngineParams::default()
                    };
                    match module {
                        0 => p.sat_on = on,
                        1 => p.clip_on = on,
                        _ => p.lim_on = on,
                    }
                    p
                };
                let mut e = Engine::new();
                let (mut l, mut r) = (x.clone(), x.clone());
                for (k, (cl, cr)) in l.chunks_mut(256).zip(r.chunks_mut(256)).enumerate() {
                    e.process(cl, cr, &with((k * 256 < switch) != turn_on));
                }
                let at = (switch + e.latency_samples() as usize) / 256;
                let hf = hf_frames_db(&l, fs);
                let max = |r: std::ops::Range<usize>| {
                    hf[r].iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v))
                };
                let before = max(at - 48..at - 8);
                let around = max(at - 4..at + 47);
                let after = max(at + 56..hf.len());
                assert!(
                    around <= before.max(after) + 3.0,
                    "module {module} on {turn_on}: {around:.1} dBFS at the switch, steady \
                     {before:.1} / {after:.1}"
                );
            }
        }
    }

    #[test]
    fn long_blocks_are_split() {
        let mut e = Engine::new();
        e.prepare(48_000.0, 16, false);
        let p = EngineParams {
            sat_on: false,
            ..quiet_params()
        };
        let mut l = vec![0.001_f32; 3000];
        let mut r = vec![0.001_f32; 3000];
        e.process(&mut l, &mut r, &p);
        assert_eq!(e.meter().frames, 3000);
        let lat = e.latency_samples() as usize;
        assert!(
            l[lat + 1..]
                .iter()
                .all(|&y| (y - 0.001 * db_to_lin(14.0)).abs() < 1e-7)
        );
    }

    #[test]
    fn meters_read_input_and_output() {
        let mut e = Engine::new();
        e.prepare(48_000.0, 512, false);
        // 1 kHz sine at -23 dBFS in both channels reads -23 LUFS; +6 dB Push and -6 dB out
        // trim leave the output identical (saturation off: nothing else touches it).
        let p = EngineParams {
            push_db: 6.0,
            out_trim_db: -6.0,
            sat_on: false,
            ..quiet_params()
        };
        let amp = db_to_lin(-23.0);
        let mut n = 0;
        // 4 s, so the 3 s short-term window is full.
        for _ in 0..400 {
            let mut l: Vec<f32> = (n..n + 480)
                .map(|i| amp * (std::f32::consts::TAU * 1000.0 * i as f32 / 48_000.0).sin())
                .collect();
            n += 480;
            let mut r = l.clone();
            e.process(&mut l, &mut r, &p);
        }
        let m = e.meter();
        for v in [m.in_loudness, m.out_loudness] {
            assert!((v.momentary + 23.0).abs() < 0.1, "{v:?}");
            assert!((v.short_term + 23.0).abs() < 0.1, "{v:?}");
            assert!((v.integrated + 23.0).abs() < 0.1, "{v:?}");
        }
        assert!((m.in_true_peak_db() + 23.0).abs() < 0.05);
        assert!((m.out_true_peak_db() + 23.0).abs() < 0.05);

        e.reset_meters();
        let mut l = vec![0.0; 16];
        let mut r = vec![0.0; 16];
        e.process(&mut l, &mut r, &p);
        assert_eq!(e.meter().out_loudness.integrated, f32::NEG_INFINITY);
    }

    /// Auditioning delta, host bypass or COMPARE must not change the output loudness
    /// and true-peak readings: they measure the processed signal, not the monitored route.
    #[test]
    fn output_meters_ignore_monitoring_route() {
        let fs = 48_000.0;
        let normal = EngineParams {
            oversampling: crate::params::Oversampling::X2,
            ..pushed()
        };
        let route = |second: usize| match second {
            2 => EngineParams {
                delta: true,
                ..normal
            },
            3 => EngineParams {
                bypass: true,
                ..normal
            },
            4 => EngineParams {
                compare: Compare::Dry,
                ..normal
            },
            5 => EngineParams {
                compare: Compare::Wet,
                ..normal
            },
            _ => normal,
        };
        let (mut a, mut b) = (Engine::new(), Engine::new());
        a.prepare(fs, 480, false);
        b.prepare(fs, 480, false);
        let (mut tp_a, mut tp_b) = (0.0f32, 0.0f32);
        let mut n = 0usize;
        for block in 0..7 * 100 {
            let x: Vec<f32> = (n..n + 480)
                .map(|i| {
                    let t = i as f32 / fs;
                    0.3 * (std::f32::consts::TAU * 220.0 * t).sin()
                        + 0.1 * (std::f32::consts::TAU * 3_100.0 * t).sin()
                })
                .collect();
            n += 480;
            let (mut al, mut ar) = (x.clone(), x.clone());
            let (mut bl, mut br) = (x.clone(), x);
            a.process(&mut al, &mut ar, &normal);
            b.process(&mut bl, &mut br, &route(block / 100));
            tp_a = tp_a.max(a.meter().out_true_peak_db());
            tp_b = tp_b.max(b.meter().out_true_peak_db());
        }
        let (ma, mb) = (a.meter().out_loudness, b.meter().out_loudness);
        assert!(ma.integrated.is_finite());
        assert!(
            (ma.integrated - mb.integrated).abs() < 0.01,
            "integrated {} vs {} with route changes",
            ma.integrated,
            mb.integrated
        );
        assert!((ma.short_term - mb.short_term).abs() < 0.01);
        assert!((tp_a - tp_b).abs() < 0.01, "true peak {tp_a} vs {tp_b}");
        // The input meters never depended on the route.
        assert_eq!(a.meter().in_loudness, b.meter().in_loudness);
    }

    /// Non-finite or huge input never reaches the output in any route; host bypass passes
    /// finite input bit-exact and non-finite input as 0.
    #[test]
    fn every_route_is_finite_with_garbage_input() {
        for p in [
            EngineParams {
                bypass: true,
                ..pushed()
            },
            EngineParams {
                delta: true,
                ..pushed()
            },
            EngineParams {
                compare: Compare::Dry,
                ..pushed()
            },
            EngineParams {
                compare: Compare::Wet,
                delta: true,
                ..pushed()
            },
        ] {
            let mut e = Engine::new();
            e.prepare(48_000.0, 256, false);
            let mut input: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.3).sin() * 0.9).collect();
            input[100] = f32::NAN;
            input[200] = f32::INFINITY;
            input[300] = f32::NEG_INFINITY;
            let (mut l, mut r) = (input.clone(), input.clone());
            e.process(&mut l, &mut r, &p);
            assert!(l.iter().chain(&r).all(|v| v.is_finite()), "{p:?}");
            let m = e.meter();
            assert!(
                m.out_peak
                    .iter()
                    .chain(&m.out_true_peak)
                    .all(|v| v.is_finite())
            );
            if p.bypass {
                let lat = e.latency_samples() as usize;
                for (i, (&y, &x)) in l[lat..].iter().zip(&input).enumerate() {
                    let want = if x.is_finite() { x } else { 0.0 };
                    assert_eq!(y.to_bits(), want.to_bits(), "{i}");
                }
            }
        }
    }

    #[test]
    fn effective_oversampling_uses_offline_flag() {
        let mut e = Engine::new();
        let p = pushed();
        e.prepare(48_000.0, 512, false);
        assert_eq!(e.effective_oversampling(&p), 8);
        e.prepare(48_000.0, 512, true);
        assert_eq!(e.effective_oversampling(&p), 16);
        e.prepare(96_000.0, 512, true);
        assert_eq!(e.effective_oversampling(&p), 8);
    }

    fn tone_at(fs: f32, n: usize, start: usize, amp: f32) -> Vec<f32> {
        (start..start + n)
            .map(|i| amp * (std::f32::consts::TAU * 200.0 * i as f32 / fs).sin())
            .collect()
    }

    fn compare_params(compare: Compare) -> EngineParams {
        EngineParams {
            oversampling: crate::params::Oversampling::X1,
            compare,
            ..pushed()
        }
    }

    #[test]
    fn compare_wet_plays_at_dry_loudness() {
        let fs = 48_000.0;
        let mut e = Engine::new();
        e.prepare(fs, 512, false);
        let loud = |y: &[f32]| {
            let mut m = LoudnessMeter::new(fs, 2);
            m.process(&[y, y]);
            m.integrated()
        };
        let sec = 48_000;
        let wet = run(
            &mut e,
            &tone_at(fs, 4 * sec, 0, 0.1),
            &compare_params(Compare::Off),
        );
        let dry = run(
            &mut e,
            &tone_at(fs, 4 * sec, 0, 0.1),
            &compare_params(Compare::Dry),
        );
        assert!(e.is_comparing());
        let matched = run(
            &mut e,
            &tone_at(fs, 4 * sec, 0, 0.1),
            &compare_params(Compare::Wet),
        );
        assert!(e.is_comparing());
        let (lw, ld, lm) = (loud(&wet[sec..]), loud(&dry[sec..]), loud(&matched[sec..]));
        assert!(lw > ld + 6.0, "{lw} {ld}");
        assert!((lm - ld).abs() < 0.3, "matched {lm} dry {ld}");
        assert!(e.meter().match_gain_db < -6.0);
        // Changing a sound parameter does not end the comparison (COMPARE is explicit).
        let tweaked = EngineParams {
            push_db: 13.5,
            ..compare_params(Compare::Wet)
        };
        run(&mut e, &tone_at(fs, sec / 10, 0, 0.1), &tweaked);
        assert!(e.is_comparing());
        run(
            &mut e,
            &tone_at(fs, sec / 10, 0, 0.1),
            &compare_params(Compare::Off),
        );
        assert!(!e.is_comparing());
        assert_eq!(e.meter().match_gain_db, 0.0);
    }

    /// OFF restores the full wet signal: 50 ms after leaving a comparison the output is the
    /// wet signal of an engine that never compared (within 0.1 dB; in fact identical once
    /// the 10 ms glides have settled).
    #[test]
    fn compare_off_restores_full_wet() {
        let fs = 48_000.0;
        let sec = 48_000;
        let (mut a, mut b) = (Engine::new(), Engine::new());
        a.prepare(fs, 480, false);
        b.prepare(fs, 480, false);
        let schedule = |s: usize| match s {
            30..=39 => Compare::Wet,
            40..=44 => Compare::Dry,
            45..=49 => Compare::Wet,
            _ => Compare::Off,
        };
        let (mut ya, mut yb) = (Vec::new(), Vec::new());
        for block in 0..70 {
            // 100 ms blocks of a tone whose level changes, so the matcher is busy.
            let amp = if block < 20 { 0.1 } else { 0.25 };
            let x = tone_at(fs, sec / 10, block * sec / 10, amp);
            ya.extend(run(&mut a, &x, &compare_params(Compare::Off)));
            yb.extend(run(&mut b, &x, &compare_params(schedule(block))));
        }
        // OFF from 5.0 s; compare from 5.05 s.
        let from = 5 * sec + sec / 20;
        let rms = |y: &[f32]| (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt();
        let diff_db = 20.0 * (rms(&yb[from..]) / rms(&ya[from..])).log10();
        assert!(
            diff_db.abs() < 0.1,
            "level after OFF differs by {diff_db} dB"
        );
        let worst = ya[from..]
            .iter()
            .zip(&yb[from..])
            .fold(0.0f32, |m, (p, q)| m.max((p - q).abs()));
        assert!(worst < 1e-6, "OFF left something behind: {worst}");
        assert_eq!(b.meter().match_gain_db, 0.0);
    }

    /// Switching the plugin on inside COMPARE WET (host reset or re-activation) never plays at
    /// full level or at an old gain: the dry signal plays until the match has been measured.
    #[test]
    fn starting_in_compare_wet_does_not_jump_in_level() {
        let fs = 48_000.0;
        let p = compare_params(Compare::Wet);
        let x = tone_at(fs, 5 * 48_000, 0, 0.3);
        let head = 14_400;

        // First start, nothing measured yet: exactly the dry signal, then a crossfade.
        let mut e = Engine::new();
        e.prepare(fs, 480, false);
        let first = run(&mut e, &x, &p);
        let lat = e.latency_samples() as usize;
        assert_eq!(first[lat..19_000], x[..19_000 - lat]);
        let rms = |y: &[f32]| (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt();
        // Every 50 ms from the first sound on is within 1 dB of the dry level.
        for c in first[lat..].as_chunks::<2400>().0 {
            let db = lin_to_db(rms(c) / rms(&x[..2400]));
            assert!(db.abs() < 1.0, "{db} dB from the dry level");
        }
        let frozen = e.frozen_match_db().expect("settled");

        // Reset and re-activation: dry again, whatever the settings and the material were.
        let louder = EngineParams { push_db: 20.0, ..p };
        for (activate, p) in [(false, &p), (true, &p), (false, &louder), (true, &louder)] {
            if activate {
                e.prepare(fs, 480, false);
            } else {
                e.reset();
            }
            let y = run(&mut e, &x, p);
            assert_eq!(y[lat..19_000], x[..19_000 - lat]);
            for c in y[lat..].as_chunks::<2400>().0 {
                let db = lin_to_db(rms(c) / rms(&x[..2400]));
                assert!(db.abs() < 1.0, "{db} dB from the dry level");
            }
        }
        run(&mut e, &x, &p);
        e.reset();
        run(&mut e, &x, &p);
        assert!((e.frozen_match_db().expect("measured again") - frozen).abs() < 0.2);

        // Silence first: still no burst when the material enters.
        let mut e = Engine::new();
        e.prepare(fs, 480, false);
        run(&mut e, &vec![0.0; 48_000], &p);
        let y = run(&mut e, &x[..head], &p);
        assert_eq!(y[lat..], x[..head - lat]);
    }

    /// A gain measured on a quiet intro does not stick when the loud part enters, whether it was
    /// frozen already or not.
    #[test]
    fn a_quiet_intro_does_not_hold_the_loud_part_down() {
        let fs = 48_000.0;
        let rms = |y: &[f32]| (y.iter().map(|v| v * v).sum::<f32>() / y.len() as f32).sqrt();
        for push_db in [14.0, 20.0] {
            for intro in [1, 4] {
                let p = EngineParams {
                    push_db,
                    ..compare_params(Compare::Wet)
                };
                let mut e = Engine::new();
                e.prepare(fs, 480, false);
                run(&mut e, &tone_at(fs, intro * 48_000, 0, 0.02), &p);
                assert_eq!(e.frozen_match_db().is_some(), intro == 4);
                let x = tone_at(fs, 5 * 48_000, 0, 0.32);
                let y = run(&mut e, &x, &p);
                // One 100 ms block to notice, the latency and the crossfade.
                for c in y[9_600..].as_chunks::<2400>().0 {
                    let db = lin_to_db(rms(c) / rms(&x[..2400]));
                    assert!(db.abs() < 1.0, "Push {push_db}, intro {intro} s: {db} dB");
                }
            }
        }
    }

    /// COMPARE is for listening: an offline render ignores it, so it cannot end up in a file.
    #[test]
    fn offline_render_ignores_compare() {
        let x = tone_at(48_000.0, 48_000, 0, 0.3);
        let render = |compare| {
            let mut e = Engine::new();
            e.prepare(48_000.0, 480, true);
            run(&mut e, &x, &compare_params(compare))
        };
        let off = render(Compare::Off);
        assert_eq!(off, render(Compare::Wet));
        assert_eq!(off, render(Compare::Dry));
    }

    /// The match gain of a first comparison never rises in jumps, and does not overshoot.
    #[test]
    fn match_gain_rises_slowly() {
        let fs = 48_000.0;
        for push_db in [14.0, 24.0] {
            let p = EngineParams {
                push_db,
                ..compare_params(Compare::Wet)
            };
            let mut e = Engine::new();
            e.prepare(fs, 480, false);
            let x = tone_at(fs, 5 * 48_000, 0, 0.9);
            let mut gains = Vec::new();
            for c in x.chunks(480) {
                run(&mut e, c, &p);
                // From the end of the crossfade from dry on.
                if e.match_ready.value == 1.0 {
                    gains.push(e.meter().match_gain_db);
                }
            }
            let last = gains[gains.len() - 1];
            let step = gains.windows(2).fold(0.0f32, |m, w| m.max(w[1] - w[0]));
            let top = gains.iter().fold(f32::MIN, |m, &g| m.max(g));
            println!("Push {push_db}: step {step:.2} dB / 10 ms, top {top:.2}, last {last:.2}");
            assert!(step < 0.13, "{step}");
            assert!(top < last + 1.5, "{top} {last}");
        }
    }

    /// Switching the clip mode crossfades two finished signals: the limiter does not see the
    /// unclipped signal in between, so the level does not dip.
    #[test]
    fn clip_mode_switch_does_not_dip() {
        let fs = 48_000.0;
        for push_db in [14.0, 24.0] {
            for block in [64usize, 480] {
                let p = |clip_mode| EngineParams {
                    push_db,
                    clip_mode,
                    ..quiet_params()
                };
                let (a, b) = (p(ClipMode::Clip), p(ClipMode::Transparent));
                let mut e = Engine::new();
                e.prepare(fs, 480, false);
                let x = tone_at(fs, 6 * 48_000, 0, 0.9);
                let mut gr = [0.0f32; 6];
                let mut lowest = [f64::MAX; 6];
                let mut acc = 0.0;
                for (i, c) in x.chunks(block).enumerate() {
                    let sec = i * block / 48_000;
                    // Seconds 2–3 transparent, 4–5 clip again.
                    let y = run(&mut e, c, if matches!(sec, 2 | 3) { &b } else { &a });
                    if i * block % 48_000 != 0 || sec == 2 || sec == 4 {
                        gr[sec] = gr[sec].max(e.meter().lim_gr_db);
                    }
                    acc += y.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>();
                    if (i + 1) * block % 960 < block {
                        if i * block % 48_000 > 4_800 || sec == 2 || sec == 4 {
                            lowest[sec] = lowest[sec].min(10.0 * (acc / 960.0).log10());
                        }
                        acc = 0.0;
                    }
                }
                println!("Push {push_db}, {block}: limiter GR {gr:.2?}, lowest RMS {lowest:.2?}");
                for (switch, before, after) in [(2, 1, 3), (4, 3, 5)] {
                    assert!(gr[switch] < gr[before].max(gr[after]) + 1.0, "{gr:?}");
                    let floor = lowest[before].min(lowest[after]);
                    assert!(lowest[switch] > floor - 1.0, "{lowest:?}");
                }
            }
        }
    }

    /// Switching OS runs the old and the new factor side by side (#42): the clipper never lets
    /// the unclipped signal through, so the limiter's gain stays where it was, and the output
    /// has no click. Forward and back, saturation off and at its default.
    #[test]
    fn oversampling_switch_does_not_dip() {
        use crate::params::Oversampling::{X1, X2, X4, X8};
        let fs = 48_000.0;
        const BLOCK: usize = 64;
        for push_db in [14.0, 24.0] {
            for sat_amount in [0.0, pushed().sat_amount] {
                for (a, b) in [(X8, X4), (X8, X1), (X4, X2), (X2, X8), (X1, X4)] {
                    let p = |oversampling| EngineParams {
                        push_db,
                        sat_amount,
                        oversampling,
                        ..quiet_params()
                    };
                    let mut e = Engine::new();
                    e.prepare(fs, BLOCK, false);
                    let x: Vec<f32> = (0..4 * 48_000)
                        .map(|i| (std::f64::consts::TAU * 200.0 * i as f64 / 48e3).sin() as f32)
                        .collect();
                    // Second 1 is the steady state at `a`, 2 starts with the switch to `b`, 3
                    // with the switch back.
                    let mut gr = [(f32::MAX, 0.0f32); 4];
                    let mut kink = [0.0f32; 4];
                    let mut rms = [(f64::MAX, 0.0f64); 4];
                    let mut out = Vec::new();
                    for (i, c) in x.chunks(BLOCK).enumerate() {
                        let sec = i * BLOCK / 48_000;
                        out.extend(run(&mut e, c, &p(if sec == 2 { b } else { a })));
                        let g = e.meter().lim_gr_db;
                        gr[sec] = (gr[sec].0.min(g), gr[sec].1.max(g));
                        assert_eq!(e.meter().clamp_count, 0);
                    }
                    let kink_of = |from: usize, to: usize| {
                        out[from..to].array_windows::<4>().fold(0.0f32, |m, w| {
                            m.max((w[3] - 3.0 * w[2] + 3.0 * w[1] - w[0]).abs())
                        })
                    };
                    // Steady at `a` and at `b`: well away from the switches.
                    let steady = kink_of(48_000, 96_000).max(kink_of(120_000, 144_000));
                    for sec in 1..4 {
                        let y = &out[sec * 48_000..(sec + 1) * 48_000];
                        kink[sec] = kink_of(sec * 48_000, sec * 48_000 + 12_000);
                        for w in y.as_chunks::<240>().0 {
                            let ms = w.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / 240.0;
                            let db = 10.0 * ms.log10();
                            rms[sec] = (rms[sec].0.min(db), rms[sec].1.max(db));
                        }
                    }
                    println!(
                        "Push {push_db} sat {sat_amount} {a:?}->{b:?}->{a:?}: GR {:.3?} RMS {:.3?} kink {:.4?}",
                        &gr[1..],
                        &rms[1..],
                        &kink[1..]
                    );
                    for sec in [2, 3] {
                        assert!(gr[sec].1 < gr[1].1 + 0.1, "{gr:?}");
                        assert!(gr[sec].0 > gr[1].0 - 0.1, "{gr:?}");
                        assert!(rms[sec].0 > rms[1].0 - 0.1, "{rms:?}");
                        assert!(kink[sec] < 1.1 * steady, "{kink:?}");
                    }
                }
            }
        }
    }

    /// COMPARE pressed right after playback starts: the match is not frozen on the first
    /// 100 ms block. It follows the live estimate (never boosting) until 3 s of gated audio
    /// have been measured, then freezes and holds.
    #[test]
    fn compare_freezes_only_after_enough_audio() {
        let fs = 48_000.0;
        let sec = 48_000;
        let mut e = Engine::new();
        e.prepare(fs, 480, false);
        let mut n = 0;
        let mut gains = Vec::new();
        let mut frozen_at = None;
        // A quiet start (0.3 s), then the material proper: the first blocks are not
        // representative.
        for block in 0..80 {
            let amp = if block < 3 { 0.02 } else { 0.3 };
            run(
                &mut e,
                &tone_at(fs, sec / 10, n, amp),
                &compare_params(Compare::Wet),
            );
            n += sec / 10;
            let g = e.meter().match_gain_db;
            assert!(g <= 0.0, "boost {g} dB at block {block}");
            gains.push(g);
            if frozen_at.is_none() && e.frozen_match_db().is_some() {
                frozen_at = Some(block);
            }
        }
        let frozen_at = frozen_at.expect("frozen once enough audio was measured");
        let frozen = e.frozen_match_db().unwrap();
        println!(
            "first block {:.2} dB, frozen at block {frozen_at} at {frozen:.2} dB, last {:.2} dB",
            gains[1], gains[79]
        );
        // Not before 3 s of the material proper (its entry restarts the measurement).
        assert!((32..=34).contains(&frozen_at), "{frozen_at}");
        assert!(
            (gains[1] - frozen).abs() > 1.5,
            "froze on the first block: {} vs {frozen}",
            gains[1]
        );
        let drift = gains[frozen_at + 1..]
            .iter()
            .fold(0.0f32, |m, g| m.max((g - frozen).abs()));
        assert!(drift < 0.2, "{drift}");
    }

    /// The match gain is frozen while comparing: after entering WET, 30 s of material that
    /// would move the live estimate by several dB moves the applied gain by < 0.2 dB.
    #[test]
    fn compare_freezes_the_match_gain() {
        let fs = 48_000.0;
        let sec = 48_000;
        let mut e = Engine::new();
        e.prepare(fs, 480, false);
        let mut n = 0;
        let mut feed = |e: &mut Engine, secs: usize, amp: f32, c: Compare| {
            let mut out = Vec::new();
            for _ in 0..secs * 10 {
                run(e, &tone_at(fs, sec / 10, n, amp), &compare_params(c));
                n += sec / 10;
                out.push(e.meter().match_gain_db);
            }
            out
        };
        feed(&mut e, 12, 0.2, Compare::Off);
        let live_before = lin_to_db(e.matcher.gain());
        // Under 6 LU up: more would restart the measurement.
        let gains = feed(&mut e, 30, 0.38, Compare::Wet);
        let live_after = lin_to_db(e.matcher.gain());
        let frozen = e.frozen_match_db().unwrap();
        assert!((gains[0] - frozen).abs() < 0.01, "{} {frozen}", gains[0]);
        let drift = gains
            .iter()
            .fold(0.0f32, |m, g| m.max((g - gains[0]).abs()));
        println!(
            "frozen {frozen:.2} dB, drift {drift:.4} dB; live estimate {live_before:.2} -> {live_after:.2} dB"
        );
        assert!(drift < 0.2, "frozen gain drifted {drift} dB");
        assert!(
            (live_after - live_before).abs() > 2.0,
            "the material should move the live estimate: {live_before} -> {live_after}"
        );
    }
}
