//! The processing engine: owns every stage and runs the signal chain (M5, PLAN.md
//! "Signal chain", §6).
//!
//! ```text
//! x ─► ×(Push/C) ─► SATURATION ─► DETAIL CLIPPER + TRIM ─► LIMITER ─┬─► TP SAFETY ─► ×C_aligned
//!   ─► clamp ─► out trim ─► dither ─► wet                            │
//!                                                                    └─► delay(TP safety) = y_pre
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
//! The clipper's threshold sits [`clip_offset_db`] above the internal ceiling:
//! `o = min((1 − BALANCE) · Push, 6 dB)`, and the limiter brings down what the clipper leaves
//! above it, so the harder Push goes, the more both work. Only the threshold moves; the
//! clipper stays scale-invariant (its ride budget and trim follow `T·10^(o/20)`). The offset
//! is smoothed like Push (20 ms one-pole on the linear factor) and, while it moves, the
//! clipper runs in [`CLIP_STEP`]-sample pieces with the current value, so turning Push or
//! BALANCE (or a Learn result) moves the threshold without a step.
//!
//! # Latency
//!
//! Every stage has a constant latency for a sample rate, whatever its settings, oversampling
//! factor or on/off state (switched-off stages keep delaying), so the total is constant:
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
//! - **Matched bypass** (decision 2, never boost the dry signal): pressing it plays the dry
//!   input at unity and starts a *comparison*. While the comparison lasts, releasing it plays
//!   the wet signal turned down to the dry loudness ([`LoudnessMatch`]: K-weighted energy over
//!   10 s, gated below −50 LUFS, smoothed 1.5 s), so toggling the button is a loudness-fair
//!   A/B. Changing any parameter that shapes the sound (anything except Delta, Matched
//!   Bypass and host Bypass) ends the comparison, and the wet signal returns to full level
//!   with a 0.5 s glide. Dither is never heard in the dry or delta routes.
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
//! and dither, before route mixing and matched-bypass attenuation, so auditioning delta,
//! bypass or a matched comparison never changes them. The output sample peak
//! ([`MeterFrame::out_peak`], the OUT bar) is what leaves the plugin.

use crate::clipper::{ClipperParams, DetailClipper, ShapeTables};
use crate::dither::Dither;
use crate::limiter::{Limiter, LimiterParams};
use crate::loudness::LoudnessMeter;
use crate::matching::LoudnessMatch;
use crate::params::{DitherMode, EngineParams, clip_offset_db};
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

/// Crossfade between routes (wet, dry, delta), ms.
pub const ROUTE_FADE_MS: f32 = 10.0;

/// Glide of the matched-bypass attenuation, ms: towards the match while comparing, and back
/// to unity when the comparison ends.
const MATCH_ENTER_MS: f32 = 10.0;
const MATCH_LEAVE_MS: f32 = 500.0;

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
    clipper: DetailClipper,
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
    /// Clipper settings with the threshold at the internal ceiling.
    clip_params: ClipperParams,
    /// Fresh after `prepare`/`reset`: the first parameters apply without smoothing.
    fresh: bool,

    /// The limiter's output delayed by the TP safety's latency, for delta.
    pre_safety_delay: [DelayLine; 2],

    /// Scratch, `max_block` each.
    dry: [Vec<f32>; 2],
    /// Limiter output aligned with the TP safety's output.
    pre_safety: [Vec<f32>; 2],
    delta: [Vec<f32>; 2],
    ceiling_aligned: Vec<f32>,
    /// The last output-side ceiling gain (for the dither margin).
    last_aligned_ceiling: f32,
    push_aligned: Vec<f32>,
    trim: Vec<f32>,

    routes: RouteMix,
    matcher: LoudnessMatch,
    match_gain: Smoother,
    comparing: bool,
    /// Sound-shaping parameters when the comparison started (or last changed during it).
    compare_params: EngineParams,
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

    fn set_time(&mut self, ms: f32, sample_rate: f32) {
        self.coef = 1.0 - (-1.0 / (ms * 1e-3 * sample_rate)).exp();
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

/// Which signal reaches the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// Processed signal (normal operation, or the matched wet signal while comparing).
    Wet,
    /// Wet minus the pushed dry signal.
    Delta,
    /// Latency-aligned dry signal at unity gain (host bypass and matched bypass).
    Dry,
}

impl Route {
    fn from_params(p: &EngineParams) -> Self {
        if p.bypass || p.matched_bypass {
            Route::Dry
        } else if p.delta {
            Route::Delta
        } else {
            Route::Wet
        }
    }
}

/// Linear crossfade weights of the three routes.
#[derive(Debug, Clone, Copy)]
struct RouteMix {
    /// Weights of wet, dry and delta.
    w: [f32; 3],
    step: f32,
}

impl RouteMix {
    fn target(route: Route) -> [f32; 3] {
        match route {
            Route::Wet => [1.0, 0.0, 0.0],
            Route::Dry => [0.0, 1.0, 0.0],
            Route::Delta => [0.0, 0.0, 1.0],
        }
    }

    #[inline]
    fn next(&mut self, target: &[f32; 3]) -> [f32; 3] {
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

/// `p` with the monitoring switches cleared: what decides whether a comparison is still about
/// the same sound.
fn sound_params(p: &EngineParams) -> EngineParams {
    EngineParams {
        delta: false,
        matched_bypass: false,
        bypass: false,
        ..*p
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
        let limiter = Limiter::new(sample_rate, max_block);
        let safety = Limiter::tp_safety(sample_rate, max_block);
        let safety_latency = safety.latency_samples();
        let latency = saturation.latency_samples()
            + clipper.latency_samples()
            + limiter.latency_samples()
            + safety_latency;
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
            clipper,
            limiter,
            safety,
            dither: Dither::new(sample_rate),
            dry_delay: [delay(), delay()],
            pre_safety_delay: [delay_of(safety_latency), delay_of(safety_latency)],
            ceiling_delay: delay(),
            push_delay: delay(),
            push: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            ceiling: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            out_trim: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            clip_offset: Smoother::new(GAIN_SMOOTH_MS, sample_rate),
            clip_params: ClipperParams {
                ceiling_db: 0.0,
                ..ClipperParams::default()
            },
            fresh: true,
            dry: [buf(), buf()],
            pre_safety: [buf(), buf()],
            delta: [buf(), buf()],
            ceiling_aligned: buf(),
            last_aligned_ceiling: 1.0,
            push_aligned: buf(),
            trim: buf(),
            routes: RouteMix {
                w: [1.0, 0.0, 0.0],
                step: 1.0 / (ROUTE_FADE_MS * 1e-3 * sample_rate),
            },
            matcher: LoudnessMatch::new(sample_rate),
            match_gain: Smoother::new(MATCH_ENTER_MS, sample_rate),
            comparing: false,
            compare_params: EngineParams::default(),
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
        *self = Self::build(sample_rate, max_block.max(1), offline);
        self.set_external_shape_tables(external);
    }

    /// Diagnostic: switches the clipper's trim stage (on in the chain; see #20 in
    /// `docs/PLAN.md` §3). For measurements; `prepare` turns it back on.
    pub fn set_clipper_trim_enabled(&mut self, enabled: bool) {
        self.clipper.set_trim_enabled(enabled);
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
    /// integrated loudness, and the matched-bypass comparison). Real-time safe.
    pub fn reset(&mut self) {
        self.saturation.reset();
        self.clipper.reset();
        self.limiter.reset();
        self.safety.reset();
        self.dither.reset();
        for d in self.dry_delay.iter_mut().chain(&mut self.pre_safety_delay) {
            d.reset();
        }
        self.ceiling_delay.reset();
        self.push_delay.reset();
        self.last_aligned_ceiling = 1.0;
        self.fresh = true;
        self.matcher.reset();
        self.match_gain.target = 1.0;
        self.match_gain.snap();
        self.comparing = false;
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

    /// Whether a matched-bypass comparison is running (see the module docs).
    pub fn is_comparing(&self) -> bool {
        self.comparing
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
        meter.match_gain_db = lin_to_db(self.match_gain.value.min(1.0)).min(0.0);
        meter.clip_offset_db = lin_to_db(self.clip_offset.value).max(0.0);
        meter.comparing = self.comparing;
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
        self.clip_offset.target = db_to_lin(clip_offset_db(push_db, finite(p.balance, 100.0)));
        if self.fresh {
            self.push.snap();
            self.ceiling.snap();
            self.out_trim.snap();
            self.clip_offset.snap();
        }

        let factor = self.effective_oversampling(p);
        let sat = SaturationParams {
            ceiling_db: 0.0,
            ..SaturationParams::from_engine(p)
        };
        self.saturation.set_params(&sat);
        self.saturation.set_oversampling(factor);
        self.clip_params = ClipperParams {
            ceiling_db: lin_to_db(self.clip_offset.value),
            ..ClipperParams::from_engine(p)
        };
        self.clipper.set_params(&self.clip_params);
        self.clipper.set_oversampling(factor);

        // The dither margin is absolute; inside the chain it is relative to the ceiling. Use
        // the lowest ceiling any sample in flight can leave with.
        let lowest = ceiling
            .min(self.ceiling.value)
            .min(self.last_aligned_ceiling);
        let margin = Dither::peak_error(p.dither, self.sample_rate) / lowest.max(1e-3);
        let lim = LimiterParams {
            ceiling_db: 0.0,
            dither_margin: margin,
            ..LimiterParams::from_engine(p, self.sample_rate)
        };
        self.limiter.set_params(&lim);
        self.safety.set_params(&lim);
        self.dither.set_mode(p.dither);

        // Matched bypass comparison.
        let sound = sound_params(p);
        if p.matched_bypass {
            self.comparing = true;
            self.compare_params = sound;
        } else if self.comparing && sound != self.compare_params {
            self.comparing = false;
        }
        let route = Route::from_params(p);
        if self.fresh {
            self.routes.w = RouteMix::target(route);
        }
    }

    /// Runs the clipper with its threshold at the (smoothed) offset above the ceiling: in one
    /// go when the offset is steady, in [`CLIP_STEP`] pieces while it glides.
    fn process_clipper(&mut self, left: &mut [f32], right: &mut [f32], meter: &mut MeterFrame) {
        let mut start = 0;
        let n = left.len();
        while start < n {
            let end = if self.clip_offset.value == self.clip_offset.target {
                n
            } else {
                (start + CLIP_STEP).min(n)
            };
            for _ in start..end {
                self.clip_offset.next();
            }
            let ceiling_db = lin_to_db(self.clip_offset.value);
            if ceiling_db != self.clip_params.ceiling_db {
                self.clip_params.ceiling_db = ceiling_db;
                self.clipper.set_params(&self.clip_params);
            }
            self.clipper
                .process(&mut left[start..end], &mut right[start..end]);
            meter.clip_gr_db = meter.clip_gr_db.max(self.clipper.gain_reduction_db());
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

        self.saturation.process(left, right);
        self.process_clipper(left, right, meter);
        self.limiter.process(left, right);
        meter.lim_gr_db = meter.lim_gr_db.max(self.limiter.gain_reduction_db());
        // Delta is tapped here, before the backstops, aligned with the TP safety's output.
        for ((x, pre), delay) in [&*left, &*right]
            .into_iter()
            .zip(&mut self.pre_safety)
            .zip(&mut self.pre_safety_delay)
        {
            for (p, &v) in pre[..n].iter_mut().zip(x) {
                *p = delay.process(v);
            }
        }
        self.safety.process(left, right);
        meter.safety_gr_db = meter.safety_gr_db.max(self.safety.gain_reduction_db());

        // Back to the ceiling, safety clamp, delta, out trim.
        let clamp = self.safety.clamp_level();
        let [dry_l, dry_r] = &self.dry;
        let [delta_l, delta_r] = &mut self.delta;
        let [pre_l, pre_r] = &self.pre_safety;
        for i in 0..n {
            let c = self.ceiling_aligned[i];
            let level = c * clamp;
            let push = self.push_aligned[i];
            for (y, d, pre, dl) in [
                (&mut left[i], dry_l[i], pre_l[i], &mut delta_l[i]),
                (&mut right[i], dry_r[i], pre_r[i], &mut delta_r[i]),
            ] {
                let mut z = *y * c;
                if z.abs() > level {
                    z = level.copysign(z);
                    meter.clamp_count = meter.clamp_count.saturating_add(1);
                }
                *dl = c * pre - push * d;
                *y = z * self.trim[i];
            }
        }
        self.last_aligned_ceiling = self.ceiling_aligned[n - 1];
        if params.dither != DitherMode::Off {
            self.dither.process(left, right);
        }

        // Output loudness and true peak measure the processed signal (after out trim and
        // dither), whatever route is heard: auditioning delta or a bypass must not corrupt
        // integrated loudness, true peak or PLR, and matched bypass would otherwise read the
        // attenuated wet signal.
        self.out_meters
            .process(left, right, &mut meter.out_true_peak);

        // Matched bypass and routing.
        let target = RouteMix::target(Route::from_params(params));
        let match_target = if self.comparing {
            self.match_gain.set_time(MATCH_ENTER_MS, self.sample_rate);
            None
        } else {
            self.match_gain.set_time(MATCH_LEAVE_MS, self.sample_rate);
            Some(1.0)
        };
        for i in 0..n {
            let wet = [left[i], right[i]];
            let dry = [dry_l[i], dry_r[i]];
            let m = self.matcher.process(wet, dry);
            self.match_gain.target = match_target.unwrap_or(m);
            let g = self.match_gain.next();
            let [ww, wd, wx] = self.routes.next(&target);
            if ww == 1.0 && g == 1.0 {
                continue;
            }
            left[i] = ww * g * wet[0] + wd * dry[0] + wx * delta_l[i];
            right[i] = ww * g * wet[1] + wd * dry[1] + wx * delta_r[i];
        }

        // The sample peak (the OUT bar) is what is heard, like the history and scope.
        for ch in 0..2 {
            let y = if ch == 0 { &*left } else { &*right };
            meter.out_peak[ch] = y.iter().fold(meter.out_peak[ch], |m, v| m.max(v.abs()));
        }
        meter.frames = meter.frames.saturating_add(n as u32);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quiet_params() -> EngineParams {
        EngineParams {
            ceiling_db: 0.0,
            ..EngineParams::default()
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
        for ceiling_db in [-3.0_f32, -1.0, -0.1, 0.0] {
            e.reset();
            let p = EngineParams {
                push_db: 24.0,
                ceiling_db,
                ..EngineParams::default()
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

    /// Delta shows what the modules do, not the backstops (#8): with every module switched off
    /// (diagnostic switches) and the signal pushed 12 dB over the ceiling, TP safety does all
    /// the limiting, and delta stays silent.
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

    #[test]
    fn bypass_modes_pass_dry() {
        for p in [
            EngineParams {
                bypass: true,
                ..EngineParams::default()
            },
            EngineParams {
                matched_bypass: true,
                delta: true,
                ..EngineParams::default()
            },
        ] {
            let mut e = Engine::new();
            let input: Vec<f32> = (0..3000).map(|i| (i as f32 * 0.3).sin() * 0.99).collect();
            let y = run(&mut e, &input, &p);
            let latency = e.latency_samples() as usize;
            assert_eq!(&y[latency..], &input[..input.len() - latency]);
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

    /// Auditioning delta, host bypass or matched bypass must not change the output loudness
    /// and true-peak readings: they measure the processed signal, not the monitored route.
    #[test]
    fn output_meters_ignore_monitoring_route() {
        let fs = 48_000.0;
        let normal = EngineParams {
            oversampling: crate::params::Oversampling::X2,
            ..EngineParams::default()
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
                matched_bypass: true,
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
                ..EngineParams::default()
            },
            EngineParams {
                delta: true,
                ..EngineParams::default()
            },
            EngineParams {
                matched_bypass: true,
                ..EngineParams::default()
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
        let p = EngineParams::default();
        e.prepare(48_000.0, 512, false);
        assert_eq!(e.effective_oversampling(&p), 8);
        e.prepare(48_000.0, 512, true);
        assert_eq!(e.effective_oversampling(&p), 16);
        e.prepare(96_000.0, 512, true);
        assert_eq!(e.effective_oversampling(&p), 8);
    }

    #[test]
    fn matched_bypass_compares_at_dry_loudness() {
        let fs = 48_000.0;
        let mut e = Engine::new();
        e.prepare(fs, 512, false);
        let tone = |n: usize| {
            (0..n)
                .map(|i| 0.1 * (std::f32::consts::TAU * 200.0 * i as f32 / fs).sin())
                .collect::<Vec<f32>>()
        };
        let normal = EngineParams::default();
        let pressed = EngineParams {
            matched_bypass: true,
            ..normal
        };
        let loud = |y: &[f32]| {
            let mut m = LoudnessMeter::new(fs, 2);
            m.process(&[y, y]);
            m.integrated()
        };
        // Normal: loud.
        let wet = run(&mut e, &tone(4 * 48_000), &normal);
        // Pressed: dry at unity.
        let dry = run(&mut e, &tone(4 * 48_000), &pressed);
        assert!(e.is_comparing());
        // Released: the wet signal at the dry loudness.
        let matched = run(&mut e, &tone(4 * 48_000), &normal);
        assert!(e.is_comparing());
        let (lw, ld, lm) = (
            loud(&wet[48_000..]),
            loud(&dry[48_000..]),
            loud(&matched[48_000..]),
        );
        assert!(lw > ld + 6.0, "{lw} {ld}");
        assert!((lm - ld).abs() < 0.3, "matched {lm} dry {ld}");
        // Touching a sound parameter ends the comparison: full level again.
        let tweaked = EngineParams {
            push_db: 13.5,
            ..normal
        };
        let back = run(&mut e, &tone(4 * 48_000), &tweaked);
        assert!(!e.is_comparing());
        assert!(loud(&back[2 * 48_000..]) > lw - 1.0);
    }
}
