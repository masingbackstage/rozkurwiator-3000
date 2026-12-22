//! Offline rendering through the engine, with the statistics `rk3k process` reports.

use rozkurwiator_dsp::learn::{LearnError, LearnResult, learn_push};
use rozkurwiator_dsp::{Engine, EngineParams};

/// The output of [`render`], aligned with the input sample for sample.
pub struct Rendered {
    pub left: Vec<f32>,
    pub right: Vec<f32>,
    /// Latency the engine reported (and that was compensated), samples.
    pub latency: usize,
    /// Effective oversampling factor.
    pub oversampling: u32,
    /// Largest clipper gain reduction of any block, dB.
    pub clip_gr_max_db: f32,
    /// Largest limiter gain reduction of any block, dB.
    pub lim_gr_max_db: f32,
    /// Clipper gain reduction averaged over the render (each block's maximum, weighted by
    /// its length), dB.
    pub clip_gr_mean_db: f32,
    /// Limiter gain reduction averaged like [`Rendered::clip_gr_mean_db`], dB.
    pub lim_gr_mean_db: f32,
    /// Largest TP-safety gain reduction of any block, dB.
    pub safety_gr_max_db: f32,
    /// Samples the final clamp changed (should be 0).
    pub clamp_count: u64,
}

/// Renders `left` / `right` at `sample_rate` with `params` in `block`-frame calls.
///
/// The engine is fed `latency` frames of silence after the input and the first `latency`
/// output frames are dropped, so the output lines up with the input.
pub fn render(
    left: &[f32],
    right: &[f32],
    sample_rate: f32,
    params: &EngineParams,
    block: usize,
    offline: bool,
) -> Rendered {
    let mut engine = Engine::new();
    engine.prepare(sample_rate, block, offline);
    render_with(&mut engine, left, right, params, block)
}

/// [`render`] on an engine the caller prepared (it is reset first).
pub fn render_with(
    engine: &mut Engine,
    left: &[f32],
    right: &[f32],
    params: &EngineParams,
    block: usize,
) -> Rendered {
    engine.reset();
    let frames = left.len().min(right.len());
    let latency = engine.latency_samples() as usize;
    let mut l = left[..frames].to_vec();
    let mut r = right[..frames].to_vec();
    l.resize(frames + latency, 0.0);
    r.resize(frames + latency, 0.0);
    let (mut clip, mut lim, mut safety, mut clamps) = (0.0f32, 0.0f32, 0.0f32, 0u64);
    let (mut clip_sum, mut lim_sum) = (0.0f64, 0.0f64);
    for (cl, cr) in l.chunks_mut(block.max(1)).zip(r.chunks_mut(block.max(1))) {
        engine.process(cl, cr, params);
        let m = engine.meter();
        clip_sum += f64::from(m.clip_gr_db) * cl.len() as f64;
        lim_sum += f64::from(m.lim_gr_db) * cl.len() as f64;
        clip = clip.max(m.clip_gr_db);
        lim = lim.max(m.lim_gr_db);
        safety = safety.max(m.safety_gr_db);
        clamps += u64::from(m.clamp_count);
    }
    let total = l.len().max(1) as f64;
    l.drain(..latency);
    r.drain(..latency);
    Rendered {
        left: l,
        right: r,
        latency,
        oversampling: engine.effective_oversampling(params),
        clip_gr_max_db: clip,
        lim_gr_max_db: lim,
        clip_gr_mean_db: (clip_sum / total) as f32,
        lim_gr_mean_db: (lim_sum / total) as f32,
        safety_gr_max_db: safety,
        clamp_count: clamps,
    }
}

/// Learn on the whole of `left` / `right`: the Push that brings the output to `target_lufs`.
/// The engine is prepared like [`render`]'s, so the result holds for the same render.
pub fn learn(
    left: &[f32],
    right: &[f32],
    sample_rate: f32,
    params: &EngineParams,
    target_lufs: f32,
    block: usize,
    offline: bool,
) -> Result<LearnResult, LearnError> {
    let mut engine = Engine::new();
    engine.prepare(sample_rate, block, offline);
    learn_push(&mut engine, left, right, params, target_lufs, &mut |_| true)
}
