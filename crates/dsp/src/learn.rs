//! Learn: find the Push that brings a passage to a target integrated loudness (PLAN.md §6).
//!
//! The search runs the whole chain offline on a copy of the material with the current
//! settings (monitoring switches off, dither off) and measures the output's integrated
//! loudness (BS.1770, gated). Loudness rises monotonically with Push, more slowly once the
//! clipper and limiter work, so the search keeps a bracket `[lo, hi]` inside
//! [`PUSH_MIN_DB`]`..=`[`PUSH_MAX_DB`] and proposes secant steps inside it, falling back to
//! bisection when a step would leave the bracket or barely move. It stops within
//! [`TOLERANCE_LU`] of the target, after [`MAX_STEPS`] evaluations, or when the target lies
//! outside what Push can reach (then it returns the nearest end).
//!
//! The first guess is `target − input loudness`, the Push the chain would need if it were
//! linear. Typical runs take 3–6 evaluations.

use crate::engine::Engine;
use crate::loudness::LoudnessMeter;
use crate::params::{Compare, DeltaSolo, DitherMode, EngineParams};

/// Lowest Push Learn sets, dB.
pub const PUSH_MIN_DB: f32 = 0.0;
/// Highest Push Learn sets, dB.
pub const PUSH_MAX_DB: f32 = 24.0;
/// Stop when the output is this close to the target, LU.
pub const TOLERANCE_LU: f64 = 0.1;
/// Most chain evaluations per search.
pub const MAX_STEPS: usize = 10;
/// Seconds of input the plugin captures for Learn.
pub const CAPTURE_SECONDS: f32 = 6.0;

/// The outcome of a search.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LearnResult {
    /// The Push to set, dB, rounded to 0.01 dB.
    pub push_db: f32,
    /// Integrated loudness of the output at that Push, LUFS.
    pub output_lufs: f64,
    /// Integrated loudness of the input, LUFS.
    pub input_lufs: f64,
    /// Number of chain evaluations.
    pub steps: usize,
    /// Whether the output is within [`TOLERANCE_LU`] of the target. `false` when the target
    /// lies beyond what Push can reach; `push_db` is then the closest end of the range.
    pub reached: bool,
}

/// Why a search could not run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LearnError {
    /// The material is silent or too short to measure (below the BS.1770 absolute gate).
    NoSignal,
    /// The search was cancelled through the progress callback.
    Cancelled,
}

/// Integrated loudness of a stereo signal, LUFS (`-inf` for silence).
pub fn integrated_lufs(left: &[f32], right: &[f32], sample_rate: f32) -> f64 {
    let mut m = LoudnessMeter::new(sample_rate, 2);
    for (l, r) in left.chunks(4096).zip(right.chunks(4096)) {
        m.process(&[l, r]);
    }
    m.integrated()
}

/// Runs `engine` over the material with `push_db` and returns the output loudness.
///
/// `engine` must be prepared for the material's sample rate; it is reset first. The output
/// is measured after the latency has passed, and the input is followed by silence for the
/// latency, so every input sample is measured once.
pub fn measure(engine: &mut Engine, left: &[f32], right: &[f32], params: &EngineParams) -> f64 {
    engine.reset();
    let latency = engine.latency_samples() as usize;
    let block = engine.max_block().clamp(1, 4096);
    let mut meter = LoudnessMeter::new(engine.sample_rate(), 2);
    let mut l = vec![0.0f32; block];
    let mut r = vec![0.0f32; block];
    let total = left.len().min(right.len()) + latency;
    let mut pos = 0;
    while pos < total {
        let n = block.min(total - pos);
        for i in 0..n {
            let k = pos + i;
            (l[i], r[i]) = if k < left.len().min(right.len()) {
                (left[k], right[k])
            } else {
                (0.0, 0.0)
            };
        }
        engine.process(&mut l[..n], &mut r[..n], params);
        // Skip the first `latency` output samples (the chain's start-up silence).
        let skip = latency.saturating_sub(pos).min(n);
        if skip < n {
            meter.process(&[&l[skip..n], &r[skip..n]]);
        }
        pos += n;
    }
    meter.integrated()
}

/// Finds the Push (dB) that makes the chain's output reach `target_lufs` on this material.
///
/// `params` are the current settings; Push is replaced, monitoring switches and dither are
/// switched off. `engine` must be prepared for the material's sample rate (any block size; a
/// real-time engine, so the oversampling matches what the user hears). `progress` is called
/// before each evaluation with the step number; returning `false` cancels.
pub fn learn_push(
    engine: &mut Engine,
    left: &[f32],
    right: &[f32],
    params: &EngineParams,
    target_lufs: f32,
    progress: &mut dyn FnMut(usize) -> bool,
) -> Result<LearnResult, LearnError> {
    let input_lufs = integrated_lufs(left, right, engine.sample_rate());
    if !input_lufs.is_finite() {
        return Err(LearnError::NoSignal);
    }
    let target = f64::from(target_lufs);
    let base = EngineParams {
        delta: false,
        delta_solo: DeltaSolo::All,
        compare: Compare::Off,
        bypass: false,
        dither: DitherMode::Off,
        ..*params
    };

    // Bracket: f(lo) < 0 < f(hi), where f = loudness − target. Ends not yet evaluated carry
    // `None`.
    let (mut lo, mut hi) = (f64::from(PUSH_MIN_DB), f64::from(PUSH_MAX_DB));
    let (mut f_lo, mut f_hi): (Option<f64>, Option<f64>) = (None, None);
    let mut best = (f64::INFINITY, 0.0f64, f64::NEG_INFINITY);
    let mut x = (target - input_lufs).clamp(lo, hi);
    let mut steps = 0;
    while steps < MAX_STEPS {
        if !progress(steps) {
            return Err(LearnError::Cancelled);
        }
        steps += 1;
        let p = EngineParams {
            push_db: x as f32,
            ..base
        };
        let out = measure(engine, left, right, &p);
        let f = out - target;
        if f.abs() < best.0 {
            best = (f.abs(), x, out);
        }
        if f.abs() <= TOLERANCE_LU {
            break;
        }
        if f < 0.0 {
            lo = x;
            f_lo = Some(f);
            if x >= f64::from(PUSH_MAX_DB) {
                break; // Even full Push stays below the target.
            }
        } else {
            hi = x;
            f_hi = Some(f);
            if x <= f64::from(PUSH_MIN_DB) {
                break; // Already above the target without Push.
            }
        }
        // Next proposal: secant inside the bracket; a one-sided step while only one end is
        // known (loudness grows at most 1 dB per dB of Push, so -f is a lower bound on the
        // needed change below the target, and a guess above it); bisection as a safeguard.
        let width = hi - lo;
        let next = match (f_lo, f_hi) {
            (Some(a), Some(b)) => lo + width * (-a / (b - a)),
            (Some(a), None) => lo - 1.5 * a + 0.25,
            (None, Some(b)) => hi - b,
            (None, None) => 0.5 * (lo + hi),
        };
        let margin = 0.05 * width;
        x = if next > lo + margin && next < hi - margin {
            next
        } else if f_lo.is_some() && f_hi.is_some() {
            0.5 * (lo + hi)
        } else {
            next.clamp(lo, hi)
        };
    }
    let (err, push, out) = best;
    Ok(LearnResult {
        push_db: ((push * 100.0).round() / 100.0) as f32,
        output_lufs: out,
        input_lufs,
        steps,
        reached: err <= TOLERANCE_LU,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(n: usize, amp: f32) -> Vec<f32> {
        let mut s = 0x1234_5678u32;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                amp * (s as f32 / u32::MAX as f32 - 0.5)
            })
            .collect()
    }

    #[test]
    fn reaches_a_moderate_target() {
        let fs = 48_000.0;
        let x = noise(3 * 48_000, 0.2);
        let mut e = Engine::new();
        e.prepare(fs, 1024, false);
        let p = EngineParams {
            oversampling: crate::Oversampling::X2,
            ..EngineParams::default()
        };
        let r = learn_push(&mut e, &x, &x, &p, -12.0, &mut |_| true).unwrap();
        assert!(r.reached, "{r:?}");
        assert!((r.output_lufs + 12.0).abs() <= TOLERANCE_LU, "{r:?}");
        assert!(r.steps <= 6, "{r:?}");
    }

    #[test]
    fn silence_and_unreachable_targets() {
        let fs = 48_000.0;
        let mut e = Engine::new();
        e.prepare(fs, 1024, false);
        let p = EngineParams::default();
        let z = vec![0.0f32; 48_000];
        assert_eq!(
            learn_push(&mut e, &z, &z, &p, -4.0, &mut |_| true),
            Err(LearnError::NoSignal)
        );
        // A very quiet signal cannot reach -4 LUFS with 24 dB of Push.
        let x = noise(48_000, 0.001);
        let r = learn_push(&mut e, &x, &x, &p, -4.0, &mut |_| true).unwrap();
        assert!(!r.reached);
        assert_eq!(r.push_db, PUSH_MAX_DB);
        assert_eq!(
            learn_push(&mut e, &x, &x, &p, -4.0, &mut |_| false),
            Err(LearnError::Cancelled)
        );
    }
}
