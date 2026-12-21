//! The processing engine: owns every stage and runs the signal chain.
//!
//! M0 implements only Push, the final safety clamp at the ceiling, out trim and the
//! bypass/delta routing. M1 adds loudness and true-peak meters on the input and the output. The stage modules ([`saturation`](crate::saturation),
//! [`clipper`](crate::clipper), [`limiter`](crate::limiter), ...) plug into
//! `Engine::process_frame` in the order of the signal chain.

use crate::loudness::LoudnessMeter;
use crate::params::EngineParams;
use crate::telemetry::{Loudness, MeterFrame};
use crate::true_peak::TruePeakDetector;
use crate::util::{DelayLine, db_to_lin};

/// Block size assumed by [`Engine::new`] until [`Engine::prepare`] is called.
pub const DEFAULT_MAX_BLOCK: usize = 1024;

/// Sample rate assumed by [`Engine::new`] until [`Engine::prepare`] is called.
pub const DEFAULT_SAMPLE_RATE: f32 = 48_000.0;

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
    /// Latency-aligned dry signal for bypass, matched bypass and delta.
    dry_delay: [DelayLine; 2],
    meter: MeterFrame,
    /// Meters before Push and after the whole chain.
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

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

/// Which signal reaches the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Route {
    /// Processed signal (normal operation).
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

/// Parameter values converted to the form the inner loop uses.
///
/// M0 computes these once per block. Per-sample smoothing (M5) replaces each field with a
/// smoother that is advanced once per sample in [`Engine::process_frame`]; the loop structure
/// stays the same.
#[derive(Debug, Clone, Copy)]
struct BlockGains {
    push: f32,
    ceiling: f32,
    out_trim: f32,
    route: Route,
}

impl BlockGains {
    fn from_params(p: &EngineParams) -> Self {
        Self {
            push: db_to_lin(p.push_db),
            ceiling: db_to_lin(p.ceiling_db),
            out_trim: db_to_lin(p.out_trim_db),
            route: Route::from_params(p),
        }
    }
}

impl Engine {
    /// Creates an engine with default settings (48 kHz, real-time, 1024-sample blocks).
    /// Call [`Engine::prepare`] before processing.
    pub fn new() -> Self {
        let mut engine = Self {
            sample_rate: DEFAULT_SAMPLE_RATE,
            max_block: DEFAULT_MAX_BLOCK,
            offline: false,
            latency: 0,
            dry_delay: [DelayLine::new(), DelayLine::new()],
            meter: MeterFrame::default(),
            in_meters: Meters::new(DEFAULT_SAMPLE_RATE),
            out_meters: Meters::new(DEFAULT_SAMPLE_RATE),
        };
        engine.prepare(DEFAULT_SAMPLE_RATE, DEFAULT_MAX_BLOCK, false);
        engine
    }

    /// Prepares for processing at `sample_rate` with blocks of at most `max_block` frames.
    ///
    /// `offline` is true when the host renders offline; together with
    /// [`EngineParams::offline16`] it selects 16x oversampling.
    ///
    /// This is the only method that may allocate. It also resets all state.
    pub fn prepare(&mut self, sample_rate: f32, max_block: usize, offline: bool) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            DEFAULT_SAMPLE_RATE
        };
        self.max_block = max_block.max(1);
        self.offline = offline;
        self.latency = planned_latency(self.sample_rate);

        for d in &mut self.dry_delay {
            d.allocate(self.latency as usize);
            d.set_delay(self.latency as usize);
        }
        self.in_meters = Meters::new(self.sample_rate);
        self.out_meters = Meters::new(self.sample_rate);
        self.reset();
    }

    /// Latency in samples that the host must compensate for.
    ///
    /// Constant for a given sample rate: it does not depend on oversampling, lookahead or
    /// offline rendering (latency policy in `docs/PLAN.md`).
    pub fn latency_samples(&self) -> u32 {
        self.latency
    }

    /// Clears all internal state (delay lines, filters, envelopes, meters, including
    /// integrated loudness). Real-time safe.
    pub fn reset(&mut self) {
        for d in &mut self.dry_delay {
            d.reset();
        }
        self.in_meters.reset();
        self.out_meters.reset();
        self.meter = MeterFrame::default();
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

    /// Processes one stereo block in place. Real-time safe: no allocation, locking or I/O.
    ///
    /// `left` and `right` must have the same length; if they differ, only the common length is
    /// processed. Blocks longer than the prepared maximum are split internally, so any length
    /// is accepted.
    ///
    /// Routing, in order of precedence:
    ///
    /// - `bypass` (host bypass): the dry input, delayed by [`Engine::latency_samples`].
    /// - `matched_bypass`: the same latency-aligned dry signal at unity gain. Matching never
    ///   boosts the dry signal (decision 2 in `docs/PLAN.md`); the loudness match turns the
    ///   wet signal down to the dry level instead. That gain, its 1.5 s smoothing and the
    ///   10 ms crossfade arrive in M5.
    /// - `delta`: `wet_before_out_trim − push · dry`, so it is silent when the chain changes
    ///   nothing. Out trim and dither are not applied.
    /// - otherwise the processed signal.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32], params: &EngineParams) {
        debug_assert_eq!(left.len(), right.len(), "channel lengths differ");
        let len = left.len().min(right.len());
        let gains = BlockGains::from_params(params);

        let mut meter = MeterFrame::default();
        for (l, r) in left[..len]
            .chunks_mut(self.max_block)
            .zip(right[..len].chunks_mut(self.max_block))
        {
            self.process_block(l, r, &gains, &mut meter);
        }
        meter.in_loudness = self.in_meters.readings();
        meter.out_loudness = self.out_meters.readings();
        self.meter = meter;
    }

    /// Processes at most `max_block` frames. Stages that need scratch buffers size them to
    /// `max_block` in [`Engine::prepare`].
    fn process_block(
        &mut self,
        left: &mut [f32],
        right: &mut [f32],
        gains: &BlockGains,
        meter: &mut MeterFrame,
    ) {
        self.in_meters.process(left, right, &mut meter.in_true_peak);
        for (l, r) in left.iter_mut().zip(right.iter_mut()) {
            let [out_l, out_r] = self.process_frame([*l, *r], gains, meter);
            *l = out_l;
            *r = out_r;
        }
        self.out_meters
            .process(left, right, &mut meter.out_true_peak);
        meter.frames = meter.frames.saturating_add(left.len() as u32);
    }

    /// Runs the signal chain on one stereo frame.
    #[inline]
    fn process_frame(
        &mut self,
        input: [f32; 2],
        gains: &BlockGains,
        meter: &mut MeterFrame,
    ) -> [f32; 2] {
        let dry = [
            self.dry_delay[0].process(input[0]),
            self.dry_delay[1].process(input[1]),
        ];

        let mut wet = [input[0] * gains.push, input[1] * gains.push];

        // TODO(M2): saturation (oversampled, residual form)
        // TODO(M3): detail clipper and trim
        // TODO(M4): limiter and TP safety

        // Final safety clamp. Once the limiter and TP safety exist it should never engage;
        // tests assert `clamp_count == 0`. NaN is replaced with silence.
        for s in &mut wet {
            let a = s.abs();
            if a.is_nan() {
                *s = 0.0;
                meter.clamp_count = meter.clamp_count.saturating_add(1);
            } else if a > gains.ceiling {
                *s = gains.ceiling.copysign(*s);
                meter.clamp_count = meter.clamp_count.saturating_add(1);
            }
        }

        let out = match gains.route {
            Route::Wet => {
                // TODO(M4): dither after out trim.
                [wet[0] * gains.out_trim, wet[1] * gains.out_trim]
            }
            Route::Delta => [wet[0] - gains.push * dry[0], wet[1] - gains.push * dry[1]],
            Route::Dry => dry,
        };

        for ch in 0..2 {
            meter.in_peak[ch] = meter.in_peak[ch].max(input[ch].abs());
            meter.out_peak[ch] = meter.out_peak[ch].max(out[ch].abs());
        }
        out
    }
}

/// Total latency in samples at `sample_rate`.
///
/// TODO(M5): return the constant padded budget. Planned at 48 kHz (PLAN.md §1, §3, §4):
///
/// | Stage | 48 kHz |
/// |---|---|
/// | Oversampling round trip, padded to 16x | 44 samples (73 at 44.1 kHz) |
/// | Detail clipper split and trim | ~4.3 ms ≈ 206 samples |
/// | Limiter lookahead (fixed internally) | 5 ms = 240 samples |
/// | TP safety lookahead | 0.25 ms = 12 samples |
/// | **Total** | **~500 samples ≈ 10.5 ms** |
///
/// The value depends only on the sample rate, never on oversampling, lookahead or offline
/// mode. Until the stages exist the chain adds no delay, so this returns 0.
fn planned_latency(_sample_rate: f32) -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::lin_to_db;

    fn quiet_params() -> EngineParams {
        EngineParams {
            ceiling_db: 0.0,
            ..EngineParams::default()
        }
    }

    #[test]
    fn push_and_trim_apply_gain() {
        let mut e = Engine::new();
        e.prepare(48_000.0, 64, false);
        let p = EngineParams {
            push_db: 6.0,
            out_trim_db: -3.0,
            ..quiet_params()
        };
        let mut l = vec![0.01_f32; 100];
        let mut r = vec![-0.02_f32; 100];
        e.process(&mut l, &mut r, &p);
        let expected_gain = db_to_lin(3.0);
        for (&y, x) in l.iter().zip([0.01_f32; 100]) {
            assert!((y - x * expected_gain).abs() < 1e-7, "{y}");
        }
        for (&y, x) in r.iter().zip([-0.02_f32; 100]) {
            assert!((y - x * expected_gain).abs() < 1e-7, "{y}");
        }
        assert_eq!(e.meter().frames, 100);
        assert_eq!(e.meter().clamp_count, 0);
    }

    #[test]
    fn clamp_never_exceeds_ceiling() {
        let mut e = Engine::new();
        e.prepare(44_100.0, 128, false);
        for ceiling_db in [-3.0_f32, -1.0, -0.1, 0.0] {
            let p = EngineParams {
                push_db: 24.0,
                ceiling_db,
                ..EngineParams::default()
            };
            let ceiling = db_to_lin(ceiling_db);
            let mut l: Vec<f32> = (0..1000).map(|i| (i as f32 * 0.05).sin()).collect();
            let mut r: Vec<f32> = l.iter().map(|x| -x * 1.7).collect();
            l[10] = f32::NAN;
            r[20] = f32::INFINITY;
            e.process(&mut l, &mut r, &p);
            for &y in l.iter().chain(&r) {
                assert!(y.abs() <= ceiling, "{y} > {ceiling} at {ceiling_db} dB");
            }
            assert!(e.meter().clamp_count > 0);
            assert!(lin_to_db(e.meter().out_peak[0]) <= ceiling_db + 1e-4);
        }
    }

    #[test]
    fn delta_is_silent_without_processing() {
        let mut e = Engine::new();
        let p = EngineParams {
            push_db: 6.0,
            delta: true,
            ..quiet_params()
        };
        let mut l = vec![0.1_f32; 32];
        let mut r = vec![-0.1_f32; 32];
        e.process(&mut l, &mut r, &p);
        assert!(l.iter().chain(&r).all(|&y| y.abs() < 1e-7));
    }

    #[test]
    fn bypass_modes_pass_dry() {
        let mut e = Engine::new();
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
            let input: Vec<f32> = (0..64).map(|i| (i as f32 * 0.3).sin() * 0.99).collect();
            let mut l = input.clone();
            let mut r = input.clone();
            e.process(&mut l, &mut r, &p);
            let latency = e.latency_samples() as usize;
            assert_eq!(&l[latency..], &input[..input.len() - latency]);
            assert_eq!(l, r);
        }
    }

    #[test]
    fn long_blocks_are_split() {
        let mut e = Engine::new();
        e.prepare(48_000.0, 16, false);
        let mut l = vec![0.001_f32; 1000];
        let mut r = vec![0.001_f32; 1000];
        e.process(&mut l, &mut r, &quiet_params());
        assert_eq!(e.meter().frames, 1000);
        assert!(
            l.iter()
                .all(|&y| (y - 0.001 * db_to_lin(14.0)).abs() < 1e-7)
        );
    }

    #[test]
    fn meters_read_input_and_output() {
        let mut e = Engine::new();
        e.prepare(48_000.0, 512, false);
        // 1 kHz sine at -23 dBFS in both channels reads -23 LUFS; +6 dB Push and -6 dB out
        // trim leave the output identical.
        let p = EngineParams {
            push_db: 6.0,
            out_trim_db: -6.0,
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

        e.reset();
        assert_eq!(e.meter().out_loudness.integrated, f32::NEG_INFINITY);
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
}
