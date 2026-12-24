//! The WAVEFORM and SCOPE displays and the modules' small curve windows (#60), drawn into
//! art-resolution [`PixelBuf`]s.
//!
//! Ported from the mockup's `drawHist`, `drawScope` and `drawCurve`.

use egui::Color32;

use crate::curve::{CurveParams, Transfer};
use crate::host::{HistoryFrame, SCOPE_PRE_SECONDS, ScopeSnapshot, ScopeTriggerMode};
use crate::pixel::{PixelBuf, text_width};
use crate::theme;

/// What the display shows, picked in its mode dropdown (#60).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tab {
    /// WAVEFORM: the scrolling peak and gain-reduction history (HISTORY before #60).
    #[default]
    Waveform,
    /// Waveform snapshot around a transient.
    Scope,
}

impl Tab {
    /// Both modes, in dropdown order.
    pub const ALL: [Tab; 2] = [Tab::Waveform, Tab::Scope];

    /// Name in the dropdown.
    pub fn label(self) -> &'static str {
        match self {
            Tab::Waveform => "WAVEFORM",
            Tab::Scope => "SCOPE",
        }
    }

    /// Name in the plugin state.
    pub fn key(self) -> &'static str {
        match self {
            Tab::Waveform => "waveform",
            Tab::Scope => "scope",
        }
    }

    /// The mode stored under `key`, if it is one.
    pub fn from_key(key: &str) -> Option<Tab> {
        Tab::ALL.into_iter().find(|t| t.key() == key)
    }
}

/// One column of the history display.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HistoryColumn {
    /// Peak of the input after Push, dBFS.
    pub pushed_peak_db: f32,
    /// Output peak, dBFS.
    pub out_peak_db: f32,
    /// Clipper gain reduction, dB.
    pub clip_gr_db: f32,
    /// Limiter gain reduction, dB.
    pub lim_gr_db: f32,
    /// Short-term loudness, LUFS (NaN if unknown).
    pub short_term_lufs: f32,
}

impl Default for HistoryColumn {
    fn default() -> Self {
        Self {
            pushed_peak_db: -120.0,
            out_peak_db: -120.0,
            clip_gr_db: 0.0,
            lim_gr_db: 0.0,
            short_term_lufs: f32::NAN,
        }
    }
}

impl HistoryColumn {
    fn merge(&mut self, f: &HistoryFrame) {
        self.pushed_peak_db = self.pushed_peak_db.max(f.pushed_peak_db);
        self.out_peak_db = self.out_peak_db.max(f.out_peak_db);
        self.clip_gr_db = self.clip_gr_db.max(f.clip_gr_db);
        self.lim_gr_db = self.lim_gr_db.max(f.lim_gr_db);
        if f.short_term_lufs.is_finite() {
            self.short_term_lufs = f.short_term_lufs;
        }
    }
}

/// Columns kept; more than the display is wide at any zoom.
pub const HISTORY_COLUMNS: usize = 512;

/// Ring of history columns. Each column covers [`History::COLUMN_SECONDS`] of audio, so the
/// scroll speed does not depend on the sample rate or the host's block size.
#[derive(Debug, Clone)]
pub struct History {
    columns: Vec<HistoryColumn>,
    /// Number of finished columns ever written.
    written: usize,
    current: HistoryColumn,
    current_samples: u32,
}

impl Default for History {
    fn default() -> Self {
        Self {
            columns: vec![HistoryColumn::default(); HISTORY_COLUMNS],
            written: 0,
            current: HistoryColumn::default(),
            current_samples: 0,
        }
    }
}

impl History {
    /// Audio time per display column, seconds (the mockup's 2 × 800 samples at 48 kHz).
    pub const COLUMN_SECONDS: f32 = 1600.0 / 48000.0;

    /// Adds a frame from the audio thread.
    pub fn push(&mut self, frame: &HistoryFrame, sample_rate: f32) {
        self.current.merge(frame);
        self.current_samples = self.current_samples.saturating_add(frame.samples);
        let per_column = (Self::COLUMN_SECONDS * sample_rate.max(1.0)).max(1.0) as u32;
        if self.current_samples >= per_column {
            let short_term = self.current.short_term_lufs;
            self.columns[self.written % HISTORY_COLUMNS] = self.current;
            self.written += 1;
            self.current = HistoryColumn {
                short_term_lufs: short_term,
                ..HistoryColumn::default()
            };
            self.current_samples = 0;
        }
    }

    /// Number of finished columns available (at most [`HISTORY_COLUMNS`]).
    pub fn len(&self) -> usize {
        self.written.min(HISTORY_COLUMNS)
    }

    /// Whether no column was finished yet.
    pub fn is_empty(&self) -> bool {
        self.written == 0
    }

    /// The `age`-th newest column (0 = newest).
    pub fn newest(&self, age: usize) -> Option<&HistoryColumn> {
        (age < self.len()).then(|| &self.columns[(self.written - 1 - age) % HISTORY_COLUMNS])
    }

    /// Forgets everything.
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

fn shade(alpha: f32) -> Color32 {
    Color32::from_black_alpha((alpha * 255.0).round() as u8)
}

/// Draws the history display (the mockup's `drawHist`).
pub fn draw_history(buf: &mut PixelBuf, history: &History, ceiling_db: f32) {
    let (w, h) = (buf.width() as f32, buf.height() as f32);
    buf.clear(theme::WELL);
    let top = 18.0;
    let (lo, hi) = (-30.0_f32, 12.0_f32);
    let span = h - top - 1.0;
    let y = |db: f32| (top + (1.0 - (db.clamp(lo, hi) - lo) / (hi - lo)) * span).round();
    let cols = (buf.width()).min(history.len());
    for i in 0..cols {
        let Some(col) = history.newest(i) else { break };
        let x = w - 1.0 - i as f32;
        let yi = y(col.pushed_peak_db);
        let yo = y(col.out_peak_db);
        buf.rect(x, yi, 1.0, h - yi, theme::CV_HIST_IN);
        buf.rect(x, yo, 1.0, h - yo, theme::CV_HIST_OUT);
        let lane = |gr: f32| ((gr / 8.0).clamp(0.0, 1.0) * 7.0).round();
        let (ch, lh) = (lane(col.clip_gr_db), lane(col.lim_gr_db));
        if ch > 0.0 {
            buf.rect(x, 1.0, 1.0, ch, theme::CLIP);
        }
        if lh > 0.0 {
            buf.rect(x, 9.0, 1.0, lh, theme::LIM);
        }
    }
    buf.rect(0.0, 17.0, w, 1.0, theme::CV_LANE_SEP);
    for (db, label) in [
        (6.0, "+6"),
        (0.0, "0"),
        (-6.0, "-6"),
        (-12.0, "-12"),
        (-18.0, "-18"),
    ] {
        buf.hdash(y(db), shade(0.45), 1, 1);
        buf.text(label, 2.0, y(db) - 6.0, theme::CV_LABEL, Some(theme::WELL));
    }
    // The ceiling as a line over the waveform, named at its right end (#60).
    let ceil_y = y(ceiling_db);
    buf.hdash(ceil_y, theme::LIM, 3, 2);
    buf.text(
        "CEIL",
        w - text_width("CEIL") - 2.0,
        ceil_y - 7.0,
        theme::LIM,
        Some(theme::WELL),
    );
    buf.text(
        "CLIP",
        w - text_width("CLIP") - 2.0,
        2.0,
        theme::CV_LABEL,
        Some(theme::WELL),
    );
    buf.text(
        "LIM",
        w - text_width("LIM") - 2.0,
        10.0,
        theme::CV_LABEL,
        Some(theme::WELL),
    );
}

/// Time span shown by the SCOPE display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScopeZoom {
    /// 5 ms: the shape of a single clipped peak.
    Ms5,
    /// 25 ms (the mockup's view).
    #[default]
    Ms25,
    /// 100 ms: the whole capture.
    Ms100,
}

impl ScopeZoom {
    /// All zoom steps, narrowest first.
    pub const ALL: [ScopeZoom; 3] = [ScopeZoom::Ms5, ScopeZoom::Ms25, ScopeZoom::Ms100];

    /// Shown time, seconds.
    pub fn seconds(self) -> f32 {
        match self {
            ScopeZoom::Ms5 => 0.005,
            ScopeZoom::Ms25 => 0.025,
            ScopeZoom::Ms100 => 0.1,
        }
    }

    /// Label, as on the time-scale text.
    pub fn label(self) -> &'static str {
        match self {
            ScopeZoom::Ms5 => "5 MS",
            ScopeZoom::Ms25 => "25 MS",
            ScopeZoom::Ms100 => "100 MS",
        }
    }
}

/// GUI-only SCOPE state (not parameters, not saved): freeze, trigger and time zoom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ScopeView {
    /// The display keeps its snapshot and ignores new ones.
    pub frozen: bool,
    /// What starts a capture on the audio thread.
    pub trigger: ScopeTriggerMode,
    /// Freeze on the next capture triggered by the ceiling (stays armed after unfreezing).
    pub auto_freeze: bool,
    /// Shown time span.
    pub zoom: ScopeZoom,
}

impl ScopeView {
    /// Whether a newly arrived snapshot replaces the shown one. Freezes on it when auto-freeze
    /// is armed and the ceiling triggered it.
    pub fn accept(&mut self, snap: &ScopeSnapshot) -> bool {
        if self.frozen {
            return false;
        }
        if self.auto_freeze && self.trigger == ScopeTriggerMode::OverCeiling && snap.over_ceiling {
            self.frozen = true;
        }
        true
    }

    /// The sample range of `snap` shown at the current zoom: the trigger sits at the same
    /// fraction of the view as in the capture ([`SCOPE_PRE_SECONDS`] of 100 ms), clamped to the
    /// valid samples.
    pub fn visible(&self, snap: &ScopeSnapshot) -> std::ops::Range<usize> {
        let len = snap.input().len();
        let n = ((self.zoom.seconds() * snap.sample_rate.max(1.0)).round() as usize)
            .clamp(1, len.max(1));
        let pre = (n as f32 * SCOPE_PRE_SECONDS / 0.1).round() as usize;
        let start = snap.trigger.saturating_sub(pre).min(len.saturating_sub(n));
        start..(start + n).min(len)
    }
}

/// Min and max row of `samples` mapped through `map` over display column `x` of `width`. With
/// fewer samples than columns, the trace is interpolated linearly between samples.
fn column_span(samples: &[f32], x: usize, width: usize, map: impl Fn(f32) -> f32) -> (f32, f32) {
    let n = samples.len();
    if n == 0 {
        let v = map(0.0).round();
        return (v, v);
    }
    if n < width {
        // Value at the left and right edge of the column.
        let at = |px: usize| {
            let t = px as f32 / width as f32 * (n - 1) as f32;
            let i = (t.floor() as usize).min(n - 1);
            let j = (i + 1).min(n - 1);
            let f = t - i as f32;
            map(samples[i] + (samples[j] - samples[i]) * f)
        };
        let (a, b) = (at(x), at(x + 1));
        let (mut lo, mut hi) = (a.min(b), a.max(b));
        // Sample points inside the column (a narrow peak lies between the two edges).
        let first = (x * (n - 1)).div_ceil(width);
        let end = ((x + 1) * (n - 1)).div_ceil(width).min(n);
        for &s in &samples[first.min(end)..end] {
            let v = map(s);
            lo = lo.min(v);
            hi = hi.max(v);
        }
        return (lo.round(), hi.round());
    }
    let a = x * n / width;
    let b = ((x + 1) * n / width).max(a + 1);
    let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
    for &s in &samples[a.min(n - 1)..b.min(n)] {
        let v = map(s);
        lo = lo.min(v);
        hi = hi.max(v);
    }
    (lo.round(), hi.round())
}

/// Full-scale value of the scope (top edge minus margin), linear: at least 1.7 × the ceiling
/// (the mockup's range), widened in steps so the largest `peak` always fits.
pub fn scope_range(ceiling: f32, peak: f32) -> f32 {
    const STEPS: [f32; 8] = [1.7, 2.5, 4.0, 6.0, 10.0, 16.0, 25.0, 40.0];
    let need = if peak.is_finite() {
        peak / ceiling
    } else {
        0.0
    };
    for step in STEPS {
        if need <= step {
            return step * ceiling;
        }
    }
    need * ceiling
}

/// Lines and labels on the scope besides the waveforms.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScopeMarks {
    /// Output ceiling, dBFS (blue dashed lines).
    pub ceiling_db: f32,
    /// Clipper threshold above the ceiling, dB (red dashed lines when not 0).
    pub clip_offset_db: f32,
    /// Delta monitoring: the output trace is the delta signal (yellow), no input trace.
    pub delta: bool,
}

/// Draws the scope display (the mockup's `drawScope`): input after Push in grey, output in white
/// (yellow in delta mode), the ceiling as dashed lines. The vertical range grows so the
/// highest visible peak is never cut off; `view` picks the time span and shows FROZEN.
pub fn draw_scope(buf: &mut PixelBuf, scope: &ScopeSnapshot, view: &ScopeView, marks: &ScopeMarks) {
    let (wu, w, h) = (buf.width(), buf.width() as f32, buf.height() as f32);
    buf.clear(theme::WELL);
    let range = view.visible(scope);
    let input = &scope.input()[range.clone()];
    let output = &scope.output()[range.clone()];
    let ceil = 10f32.powf(marks.ceiling_db / 20.0);
    let peak_of = |s: &[f32]| s.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let in_peak = if marks.delta { 0.0 } else { peak_of(input) };
    // Scaled to the capture's ceiling (so a ceiling change while frozen only moves the guides),
    // widened to keep the live ceiling's guides and every visible peak on screen.
    let scale_ceil = if scope.ceiling > 0.0 && scope.ceiling.is_finite() {
        scope.ceiling
    } else {
        ceil
    };
    let sc = scope_range(scale_ceil, in_peak.max(peak_of(output)).max(ceil));
    let mid = (h / 2.0).floor();
    let yy = |v: f32| mid - v.clamp(-sc * 1.1, sc * 1.1) / sc * (h / 2.0 - 4.0);
    buf.hdash(mid, theme::CV_ZERO, 1, 1);
    // The clipper alone sits just under the ceiling (#61).
    let thr = ceil * 10f32.powf(marks.clip_offset_db / 20.0);
    if marks.clip_offset_db.abs() > 0.05 {
        buf.hdash(yy(thr).round(), theme::CLIP, 1, 3);
        buf.hdash(yy(-thr).round(), theme::CLIP, 1, 3);
    }
    buf.hdash(yy(ceil).round(), theme::LIM, 3, 2);
    buf.hdash(yy(-ceil).round(), theme::LIM, 3, 2);
    // Trigger position: a dotted vertical line (a tick is added after the labels).
    let trigger_x = ((range.start..range.end).contains(&scope.trigger) && scope.len > 0)
        .then(|| ((scope.trigger - range.start) as f32 / range.len() as f32 * w).floor());
    if let Some(x) = trigger_x {
        let mut y = 0.0;
        while y < h {
            buf.rect(x, y, 1.0, 1.0, theme::CV_ZERO);
            y += 2.0;
        }
    }

    let mut trace = |samples: &[f32], color: Color32| {
        let mut prev: Option<(f32, f32)> = None;
        for x in 0..wu {
            let span = column_span(samples, x, wu, yy);
            let (mut a, mut b) = span;
            if let Some((pa, pb)) = prev {
                a = a.min(pb);
                b = b.max(pa);
            }
            buf.rect(x as f32, a, 1.0, b - a + 1.0, color);
            prev = Some(span);
        }
    };
    if !marks.delta {
        trace(input, theme::CV_SCOPE_IN);
    }
    trace(
        output,
        if marks.delta {
            theme::DELTA
        } else {
            theme::CV_SCOPE_OUT
        },
    );

    // Labels: time span (bottom right), input peak over the ceiling (top right), FROZEN and
    // the trigger mode (top left).
    let label = view.zoom.label();
    buf.text(
        label,
        w - text_width(label) - 2.0,
        h - 7.0,
        theme::CV_LABEL,
        Some(theme::WELL),
    );
    if in_peak > ceil {
        let over = format!("IN +{:.1} DB OVER", 20.0 * (in_peak / ceil).log10());
        buf.text(
            &over,
            w - text_width(&over) - 2.0,
            2.0,
            theme::CLIP,
            Some(theme::WELL),
        );
    }
    let mut x = 2.0;
    if view.frozen {
        buf.text("FROZEN", x, 2.0, theme::BTN_ON_TEXT, Some(theme::DELTA));
        x += text_width("FROZEN") + 6.0;
    }
    if view.trigger == ScopeTriggerMode::OverCeiling {
        let text = if view.auto_freeze && !view.frozen {
            "TRIG OVER CEIL  ARMED"
        } else {
            "TRIG OVER CEIL"
        };
        buf.text(text, x, 2.0, theme::CV_LABEL, Some(theme::WELL));
    }
    if let Some(x) = trigger_x {
        // Red when the ceiling triggered the capture.
        let color = if scope.over_ceiling {
            theme::CLIP
        } else {
            theme::CV_LABEL
        };
        buf.rect(x - 1.0, h - 2.0, 3.0, 2.0, color);
        buf.rect(x, h - 4.0, 1.0, 2.0, color);
    }
}

/// Which module a curve window belongs to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CurveStage {
    /// SATURATION: its static curve.
    Saturation,
    /// CLIPPER: its static curve at its threshold; for TRANSPARENT CLIP the gain it rides.
    Clipper,
}

/// How far the test wave in a curve window goes over the stage's threshold, dB.
pub const CURVE_WAVE_OVER_DB: f32 = 6.0;

/// Sample values shown (±) in a curve window's transfer plot, about +6.9 dBFS: the highest
/// clip threshold (CEILING 0 dB and the largest BALANCE offset) is +6 dBFS.
const CURVE_RANGE: f32 = 2.22;

/// The output of a module for one input sample, as its curve window draws it, and the level of
/// the test wave. `wave_peak` is the test wave's peak, which TRANSPARENT CLIP's gain follows.
fn stage_out(stage: CurveStage, p: &CurveParams, t: &Transfer, x: f32, wave_peak: f32) -> f32 {
    match stage {
        CurveStage::Saturation => (t.saturation)(x, p),
        CurveStage::Clipper if p.clip_on && p.clip_transparent => {
            // No fixed curve: a steady wave this loud is turned down until its peak sits at
            // the threshold, keeping its shape.
            let (tp, _) = p.clip_thresholds();
            x * (tp / wave_peak).min(1.0)
        }
        CurveStage::Clipper => (t.clipper)(x, p),
    }
}

/// Draws a module's curve window (#60): on the left the stage's transfer curve (input sample
/// to output sample, the dotted diagonal is no change), on the right two cycles of a sine
/// [`CURVE_WAVE_OVER_DB`] over the stage's threshold before (grey) and after it (in the
/// module's colour). Blue dashes are the ceiling, red ones the clipper threshold where it
/// differs. A module that is off draws its curve straight.
pub fn draw_module_curve(
    buf: &mut PixelBuf,
    stage: CurveStage,
    params: &CurveParams,
    transfer: &Transfer,
) {
    let (w, h) = (buf.width() as f32, buf.height() as f32);
    buf.clear(theme::WELL);
    if w < 2.0 * h || h < 12.0 {
        return;
    }
    let color = match stage {
        CurveStage::Saturation => theme::SAT,
        CurveStage::Clipper => theme::CLIP,
    };
    let ceil = params.ceiling();
    let (tp, tn) = params.clip_thresholds();
    let show_thr = stage == CurveStage::Clipper && params.clip_on;
    // The level the stage starts working at: the clipper's threshold, else the ceiling the
    // saturation is calibrated to.
    let start = if show_thr { tp.max(tn) } else { ceil };
    let peak = start * 10f32.powf(CURVE_WAVE_OVER_DB / 20.0);
    let out = |x: f32| stage_out(stage, params, transfer, x, peak);

    // Transfer plot: a square on the left, uniform scale.
    let side = h;
    let (cx, cy) = ((side / 2.0).floor(), (h / 2.0).floor());
    let unit = side / 2.0 / CURVE_RANGE;
    let ys = |v: f32| cy - v * unit;
    buf.rect(0.0, cy, side, 1.0, theme::CV_AXIS);
    buf.rect(cx, 0.0, 1.0, h, theme::CV_AXIS);
    for x in (0..side as i32).step_by(2) {
        let y = ys((x as f32 - cx) / unit).round();
        buf.rect(x as f32, y, 1.0, 1.0, theme::CV_IDENTITY);
    }
    let hline = |buf: &mut PixelBuf, x0: f32, x1: f32, y: f32, c: Color32, on: i32, off: i32| {
        let y = y.round();
        let mut x = x0 as i32;
        while (x as f32) < x1 {
            let end = (x + on).min(x1 as i32);
            buf.rect(x as f32, y, (end - x) as f32, 1.0, c);
            x += on + off;
        }
    };
    if show_thr && ((tp - ceil).abs() > 1e-3 || (tn - ceil).abs() > 1e-3) {
        hline(buf, 0.0, side, ys(tp), theme::CLIP, 1, 2);
        hline(buf, 0.0, side, ys(-tn), theme::CLIP, 1, 2);
    }
    hline(buf, 0.0, side, ys(ceil), theme::LIM, 3, 2);
    hline(buf, 0.0, side, ys(-ceil), theme::LIM, 3, 2);
    let mut prev: Option<f32> = None;
    for x in 0..side as i32 {
        let v = ys(out((x as f32 - cx) / unit)).round();
        let (mut a, mut b) = (v, v);
        if let Some(p) = prev {
            a = v.min(p + if p < v { 1.0 } else { 0.0 });
            b = v.max(p - if p > v { 1.0 } else { 0.0 });
        }
        let (a, b) = (a.max(0.0), b.min(h - 1.0));
        if b >= a {
            buf.rect(x as f32, a, 1.0, b - a + 1.0, color);
        }
        prev = Some(v);
    }
    buf.rect(side, 0.0, 1.0, h, theme::CV_LANE_SEP);

    // Test wave: two cycles, scaled so its peak nearly fills the height.
    let x0 = side + 1.0;
    let ww = w - x0;
    let mid = (h / 2.0).floor();
    let scale = (h / 2.0 - 2.0) / (peak * 1.08);
    let yw = |v: f32| (mid - v * scale).round();
    hline(buf, x0, w, mid, theme::CV_ZERO, 1, 1);
    if show_thr && ((tp - ceil).abs() > 1e-3 || (tn - ceil).abs() > 1e-3) {
        hline(buf, x0, w, yw(tp), theme::CLIP, 1, 2);
        hline(buf, x0, w, yw(-tn), theme::CLIP, 1, 2);
    }
    hline(buf, x0, w, yw(ceil), theme::LIM, 3, 2);
    hline(buf, x0, w, yw(-ceil), theme::LIM, 3, 2);
    let sample = |i: f32| peak * (i / ww * 4.0 * std::f32::consts::PI).sin();
    for (f, c) in [
        (&(|v: f32| v) as &dyn Fn(f32) -> f32, theme::CV_SCOPE_IN),
        (&out as &dyn Fn(f32) -> f32, color),
    ] {
        let mut prev: Option<f32> = None;
        for i in 0..ww as i32 {
            let v = yw(f(sample(i as f32)));
            let (mut a, mut b) = (v, v);
            if let Some(p) = prev {
                a = v.min(p + if p < v { 1.0 } else { 0.0 });
                b = v.max(p - if p > v { 1.0 } else { 0.0 });
            }
            let (a, b) = (a.max(0.0), b.min(h - 1.0));
            if b >= a {
                buf.rect(x0 + i as f32, a, 1.0, b - a + 1.0, c);
            }
            prev = Some(v);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(samples: u32, peak: f32) -> HistoryFrame {
        HistoryFrame {
            samples,
            pushed_peak_db: peak,
            out_peak_db: peak - 3.0,
            clip_gr_db: 1.0,
            lim_gr_db: 0.5,
            short_term_lufs: f32::NAN,
        }
    }

    #[test]
    fn interpolated_columns_keep_narrow_peaks() {
        // 5 ms at 48 kHz across 394 columns: an isolated sample must reach its full height.
        let (n, width) = (240, 394);
        for k in [0, 1, 48, 117, 238, 239] {
            let mut samples = vec![0.0_f32; n];
            samples[k] = 1.05;
            let top = (0..width)
                .map(|x| column_span(&samples, x, width, |v| v * 100.0).1)
                .fold(f32::NEG_INFINITY, f32::max);
            assert_eq!(top, 105.0, "peak at sample {k}");
        }
    }

    #[test]
    fn history_aggregates_frames_into_columns() {
        let mut h = History::default();
        // 1600 samples per column at 48 kHz: 256-sample frames, the 7th finishes a column.
        for i in 0..6 {
            h.push(&frame(256, -10.0 + i as f32), 48000.0);
        }
        assert!(h.is_empty());
        h.push(&frame(256, -20.0), 48000.0);
        assert_eq!(h.len(), 1);
        let col = h.newest(0).unwrap();
        assert_eq!(col.pushed_peak_db, -5.0);
        assert_eq!(col.out_peak_db, -8.0);
        assert!(h.newest(1).is_none());
    }

    #[test]
    fn history_wraps() {
        let mut h = History::default();
        for i in 0..(HISTORY_COLUMNS + 10) {
            h.push(&frame(4000, i as f32), 48000.0);
        }
        assert_eq!(h.len(), HISTORY_COLUMNS);
        assert_eq!(
            h.newest(0).unwrap().pushed_peak_db,
            (HISTORY_COLUMNS + 9) as f32
        );
    }

    #[test]
    fn displays_draw_without_panicking() {
        let mut buf = PixelBuf::new(394, 197);
        let mut h = History::default();
        for i in 0..1000 {
            h.push(&frame(800, (i % 40) as f32 - 30.0), 48000.0);
        }
        draw_history(&mut buf, &h, -0.1);
        let mut scope = ScopeSnapshot {
            len: 1200,
            ..ScopeSnapshot::default()
        };
        for i in 0..1200 {
            scope.input[i] = (i as f32 * 0.05).sin() * 1.5;
            scope.output[i] = scope.input[i].clamp(-0.98, 0.98);
        }
        let marks = ScopeMarks {
            ceiling_db: -0.1,
            clip_offset_db: 0.0,
            delta: false,
        };
        let mut view = ScopeView::default();
        draw_scope(&mut buf, &scope, &view, &marks);
        for zoom in ScopeZoom::ALL {
            view.zoom = zoom;
            view.frozen = true;
            view.trigger = ScopeTriggerMode::OverCeiling;
            draw_scope(&mut buf, &scope, &view, &marks);
        }
        let delta = ScopeMarks {
            delta: true,
            clip_offset_db: 3.0,
            ..marks
        };
        draw_scope(&mut buf, &ScopeSnapshot::default(), &view, &delta);
        let params = curve_params(-0.1, 3.0, 60.0);
        let mut curve = PixelBuf::new(CURVE_SIZE.0, CURVE_SIZE.1);
        for stage in [CurveStage::Saturation, CurveStage::Clipper] {
            draw_module_curve(&mut curve, stage, &params, &Transfer::default());
        }
        // Tiny buffers must not panic either.
        let mut tiny = PixelBuf::new(2, 2);
        draw_history(&mut tiny, &h, 0.0);
        draw_scope(&mut tiny, &scope, &view, &marks);
    }

    fn curve_params(ceiling_db: f32, clip_offset_db: f32, clip_symmetry: f32) -> CurveParams {
        CurveParams {
            ceiling_db,
            sat_on: true,
            sat_amount: 30.0,
            sat_character: 20.0,
            sat_mix: 100.0,
            clip_on: true,
            clip_transparent: false,
            clip_shape: 75.0,
            clip_symmetry,
            clip_offset_db,
        }
    }

    /// The curve windows' size in the editor.
    const CURVE_SIZE: (usize, usize) = (147, 40);

    fn count(buf: &PixelBuf, c: Color32) -> usize {
        buf.pixels().iter().filter(|&&p| p == c).count()
    }

    /// Highest row (smallest y) in the wave part with `color`.
    fn wave_top(buf: &PixelBuf, color: Color32) -> i32 {
        let side = CURVE_SIZE.1 as i32;
        (0..CURVE_SIZE.1 as i32)
            .find(|&y| (side + 1..CURVE_SIZE.0 as i32).any(|x| buf.get(x, y) == Some(color)))
            .expect("drawn")
    }

    #[test]
    fn module_curves_draw_their_stage() {
        let mut buf = PixelBuf::new(CURVE_SIZE.0, CURVE_SIZE.1);
        let tr = Transfer::default();
        let p = curve_params(-0.1, 0.0, 0.0);
        draw_module_curve(&mut buf, CurveStage::Saturation, &p, &tr);
        assert!(count(&buf, theme::SAT) > 60);
        assert_eq!(count(&buf, theme::CLIP), 0);
        draw_module_curve(&mut buf, CurveStage::Clipper, &p, &tr);
        assert!(count(&buf, theme::CLIP) > 60);
        // The clipped wave stops at the ceiling; the input goes 6 dB over it.
        let clipped = wave_top(&buf, theme::CLIP);
        let input = wave_top(&buf, theme::CV_SCOPE_IN);
        assert!(clipped > input + 5, "{clipped} vs {input}");

        // TRANSPARENT CLIP keeps the wave's shape, turned down to the threshold: its top is
        // where the hard clip's top is, but it is a sine, so it has fewer pixels on the top row.
        let transparent = CurveParams {
            clip_transparent: true,
            ..p
        };
        let mut t = PixelBuf::new(CURVE_SIZE.0, CURVE_SIZE.1);
        draw_module_curve(&mut t, CurveStage::Clipper, &transparent, &tr);
        let top = wave_top(&t, theme::CLIP);
        assert!((top - clipped).abs() <= 1, "{top} vs {clipped}");
        let row = |b: &PixelBuf, y: i32| {
            (CURVE_SIZE.1 as i32 + 1..CURVE_SIZE.0 as i32)
                .filter(|&x| b.get(x, y) == Some(theme::CLIP))
                .count()
        };
        assert!(
            row(&t, top) * 2 < row(&buf, clipped),
            "{} {}",
            row(&t, top),
            row(&buf, clipped)
        );

        // Off: the curve is straight, the wave passes unchanged (drawn over the input).
        let off = CurveParams {
            clip_on: false,
            ..p
        };
        draw_module_curve(&mut buf, CurveStage::Clipper, &off, &tr);
        assert_eq!(count(&buf, theme::CV_SCOPE_IN), 0);

        // A raised threshold (BALANCE) shows red dashes above the blue ceiling.
        let raised = curve_params(-0.1, 3.0, 0.0);
        draw_module_curve(&mut buf, CurveStage::Clipper, &raised, &tr);
        let side = CURVE_SIZE.1 as i32;
        let first = |c| {
            (0..side)
                .find(|&y| (0..side / 2).any(|x| buf.get(x, y) == Some(c)))
                .unwrap()
        };
        assert!(first(theme::CLIP) < first(theme::LIM));

        // Tiny buffers draw nothing and do not panic.
        let mut tiny = PixelBuf::new(3, 3);
        draw_module_curve(&mut tiny, CurveStage::Saturation, &p, &tr);
    }

    #[test]
    fn tab_labels() {
        assert_eq!(Tab::default(), Tab::Waveform);
        assert_eq!(Tab::ALL.map(Tab::label), ["WAVEFORM", "SCOPE"]);
    }
}
