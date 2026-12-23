//! The HISTORY, SCOPE and CURVE displays, drawn into an art-resolution [`PixelBuf`].
//!
//! Ported from the mockup's `drawHist`, `drawScope` and `drawCurve`.

use egui::Color32;

use crate::curve::{CurveParams, Transfer};
use crate::host::{HistoryFrame, SCOPE_PRE_SECONDS, ScopeSnapshot, ScopeTriggerMode};
use crate::pixel::{PixelBuf, text_width};
use crate::theme;

/// Which display tab is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Tab {
    /// Scrolling peak and gain-reduction history.
    #[default]
    History,
    /// Waveform snapshot around a transient.
    Scope,
    /// Static transfer curve.
    Curve,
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
    buf.hdash(y(ceiling_db), theme::LIM, 3, 2);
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

/// Height of the CURVE display's stage strip above the plots, art pixels.
const STAGE_STRIP: f32 = 11.0;
/// Gap between the two plots of the CURVE display, art pixels.
const CURVE_GUTTER: f32 = 8.0;

/// One plot of the CURVE display: a square plot of sample values (1.0 is 0 dBFS) centred in
/// its columns. The scale is fixed, so the ceiling and threshold lines move with their knobs.
struct CurvePanel {
    /// Left column and width, art pixels.
    x0: f32,
    w: f32,
    /// Top and bottom (exclusive) rows, art pixels.
    top: f32,
    bottom: f32,
    /// Centre, art pixels.
    cx: f32,
    cy: f32,
    /// Art pixels per unit of sample value (the same on both axes).
    unit: f32,
}

impl CurvePanel {
    /// Sample values shown (±), about +6.9 dBFS: the highest clip threshold (CEILING 0 dB and
    /// the largest BALANCE offset) is at +6 dBFS, and its label needs room above the line.
    const RANGE: f32 = 2.22;

    fn new(x0: f32, w: f32, top: f32, bottom: f32) -> Self {
        let h = bottom - top;
        Self {
            x0,
            w,
            top,
            bottom,
            cx: (x0 + w / 2.0).floor(),
            cy: (top + h / 2.0).floor(),
            unit: (w.min(h) / 2.0 / Self::RANGE).max(1.0),
        }
    }

    fn x_of(&self, v: f32) -> f32 {
        self.cx + v * self.unit
    }

    fn y_of(&self, v: f32) -> f32 {
        self.cy - v * self.unit
    }

    fn x_inv(&self, px: f32) -> f32 {
        (px - self.cx) / self.unit
    }

    /// Columns of the panel.
    fn columns(&self) -> std::ops::Range<i32> {
        self.x0 as i32..(self.x0 + self.w) as i32
    }

    /// Dashed horizontal line across the panel.
    fn hdash(&self, buf: &mut PixelBuf, y: f32, color: Color32, on: i32, off: i32) {
        let y = y.round();
        for x in self.columns().step_by((on + off) as usize) {
            let end = (x + on).min(self.columns().end);
            buf.rect(x as f32, y, (end - x) as f32, 1.0, color);
        }
    }

    /// Dashed vertical line from the horizontal axis to row `y`.
    fn vdash_from_axis(&self, buf: &mut PixelBuf, x: f32, y: f32, color: Color32) {
        let (a, b) = (self.cy.min(y).round(), self.cy.max(y).round());
        for y in (a as i32..=b as i32).step_by(3) {
            buf.rect(x.round(), y as f32, 1.0, 1.0, color);
        }
    }

    /// Grid every half of full scale (0 dBFS is every second line), axes and the identity line
    /// (the mockup's curve background).
    fn background(&self, buf: &mut PixelBuf) {
        let rows = self.top..self.bottom;
        let half = self.unit / 2.0;
        let (lo, hi) = (self.x0, self.x0 + self.w - 1.0);
        let steps = (self.w / half).ceil() as i32;
        for k in -steps..=steps {
            let x = (self.cx + k as f32 * half).round();
            if (lo..=hi).contains(&x) {
                let mut y = self.top;
                while y < self.bottom {
                    buf.rect(x, y, 1.0, 1.0, theme::CV_GRID);
                    y += 2.0;
                }
            }
            let y = self.cy + k as f32 * half;
            if rows.contains(&y) {
                self.hdash(buf, y, theme::CV_GRID, 1, 1);
            }
        }
        buf.rect(self.x0, self.cy, self.w, 1.0, theme::CV_AXIS);
        buf.rect(
            self.cx,
            self.top,
            1.0,
            self.bottom - self.top,
            theme::CV_AXIS,
        );
        for x in self.columns().step_by(2) {
            let yv = self.y_of(self.x_inv(x as f32)).round();
            if rows.contains(&yv) {
                buf.rect(x as f32, yv, 1.0, 1.0, theme::CV_IDENTITY);
            }
        }
    }

    /// Plots `f` (sample values in and out) as a connected pixel line.
    fn plot(&self, buf: &mut PixelBuf, f: &dyn Fn(f32) -> f32, color: Color32) {
        let (top, last) = (self.top, self.bottom - 1.0);
        let mut prev: Option<f32> = None;
        for x in self.columns() {
            let v = self.y_of(f(self.x_inv(x as f32))).round();
            let (mut a, mut b) = (v, v);
            if let Some(p) = prev {
                a = v.min(p + if p < v { 1.0 } else { 0.0 });
                b = v.max(p - if p > v { 1.0 } else { 0.0 });
            }
            if b >= top && a <= last {
                let (a, b) = (a.max(top), b.min(last));
                buf.rect(x as f32, a, 1.0, b - a + 1.0, color);
            }
            prev = Some(v);
        }
    }
}

/// A text of the CURVE display at its top-left art pixel.
#[derive(Debug, Clone, PartialEq)]
struct CurveLabel {
    text: String,
    x: f32,
    y: f32,
    color: Color32,
}

impl CurveLabel {
    /// Label of the horizontal line at row `line`, clear of the line itself.
    fn at_line(text: String, x: f32, line: f32, above: bool, color: Color32) -> Self {
        let y = line.round() + if above { -7.0 } else { 3.0 };
        Self { text, x, y, color }
    }

    fn draw(&self, buf: &mut PixelBuf) {
        buf.text(&self.text, self.x, self.y, self.color, Some(theme::WELL));
    }
}

/// Signed level for a label; rounds first, so there is no `-0.0`.
fn signed_db(db: f32, plus: bool) -> String {
    let tenths = (db * 10.0).round() as i32;
    let sign = match tenths {
        ..0 => "-",
        _ if plus => "+",
        _ => "",
    };
    format!("{sign}{}.{} DB", tenths.abs() / 10, tenths.abs() % 10)
}

/// Where everything in the CURVE display goes.
struct CurveLayout {
    sat: CurvePanel,
    clip: CurvePanel,
}

impl CurveLayout {
    fn new(w: f32, h: f32) -> Self {
        let pw = ((w - CURVE_GUTTER) / 2.0).floor();
        Self {
            sat: CurvePanel::new(0.0, pw, STAGE_STRIP, h),
            clip: CurvePanel::new(w - pw, pw, STAGE_STRIP, h),
        }
    }

    /// The stages in signal order, SAT and CLIP centred over their curves.
    fn stages(&self) -> [CurveLabel; 5] {
        let right = self.clip.x0 + self.clip.w;
        let centred = |text: &str, cx: f32| (cx - text_width(text) / 2.0).round();
        let clip_x = centred("CLIP", self.clip.cx);
        let out_x = right - 2.0 - text_width("OUT");
        // LIMIT halfway between CLIP and OUT.
        let limit_x = centred("LIMIT", (clip_x + text_width("CLIP") + out_x) / 2.0);
        [
            ("IN", 2.0, theme::CV_LABEL),
            ("SAT", centred("SAT", self.sat.cx), theme::SAT),
            ("CLIP", clip_x, theme::CLIP),
            ("LIMIT", limit_x, theme::LIM),
            ("OUT", out_x, theme::CV_LABEL),
        ]
        .map(|(text, x, color)| CurveLabel {
            text: text.to_owned(),
            x,
            y: 2.0,
            color,
        })
    }

    /// Values of the lines in the clipper plot, in the two quadrants its curve never enters:
    /// top left for the positive half, bottom right for the negative one. Of two lines the
    /// outer one has its label outside and the inner one inside, so they never collide.
    fn line_labels(&self, params: &CurveParams) -> Vec<CurveLabel> {
        let panel = &self.clip;
        let ceil = params.ceiling();
        let (tp, tn) = params.clip_thresholds();
        // SYMMETRY can put the positive threshold below the ceiling.
        let clip_outside = !params.clip_on || tp >= ceil - 1e-6;
        let x = panel.x0 + 2.0;
        let mut labels = vec![CurveLabel::at_line(
            format!("CEILING {}", signed_db(params.ceiling_db, false)),
            x,
            panel.y_of(ceil),
            params.clip_on && !clip_outside,
            theme::LIM,
        )];
        if params.clip_on {
            // Relative to the ceiling, like the CLIP AT text under BALANCE.
            let text = |t: f32| format!("CLIP {}", signed_db(20.0 * (t / ceil).log10(), true));
            let (pos, neg) = (text(tp), text(tn));
            // The negative threshold only needs its own value when SYMMETRY sets it apart.
            if neg != pos {
                let x = panel.x0 + panel.w - 2.0 - text_width(&neg);
                let above = tn < ceil - 1e-6;
                let y = panel.y_of(-tn);
                labels.push(CurveLabel::at_line(neg, x, y, above, theme::CLIP));
            }
            let y = panel.y_of(tp);
            labels.push(CurveLabel::at_line(pos, x, y, clip_outside, theme::CLIP));
        }
        labels
    }
}

/// Draws the CURVE display: a strip naming the stages in signal order (IN, SAT, CLIP, LIMIT,
/// OUT) above two plots side by side, the saturation curve alone and the clipper fed by the
/// saturation output. Both share a fixed scale of sample values, so the ceiling (blue) moves
/// with CEILING. The clipper plot marks its thresholds in red, on both axes, and shows the
/// values of the lines. Drive changes only the first plot's curve; SHAPE and SYMMETRY only
/// the second's. The limiter depends on time and has no curve: it holds the blue line. With
/// the clipper off the second plot is the input stopped at the ceiling, in blue.
pub fn draw_curve(buf: &mut PixelBuf, params: &CurveParams, transfer: &Transfer) {
    let (w, h) = (buf.width() as f32, buf.height() as f32);
    buf.clear(theme::WELL);
    if w < 24.0 || h < 24.0 {
        return;
    }
    let layout = CurveLayout::new(w, h);
    let (sat_panel, clip_panel) = (&layout.sat, &layout.clip);
    let ceil = params.ceiling();

    for panel in [sat_panel, clip_panel] {
        panel.background(buf);
    }
    // Thresholds of the clipper: where a hard clip would start (input) and stop (output). The
    // ceiling goes on top and leaves gaps, so both show when they coincide.
    if params.clip_on {
        let (tp, tn) = params.clip_thresholds();
        for t in [tp, -tn] {
            let y = clip_panel.y_of(t);
            clip_panel.hdash(buf, y, theme::CLIP, 1, 2);
            clip_panel.vdash_from_axis(buf, clip_panel.x_of(t), y, theme::CLIP);
        }
    }
    for panel in [sat_panel, clip_panel] {
        for v in [ceil, -ceil] {
            panel.hdash(buf, panel.y_of(v), theme::LIM, 3, 2);
        }
    }
    sat_panel.plot(buf, &|x| (transfer.saturation)(x, params), theme::SAT);
    if params.clip_on {
        clip_panel.plot(buf, &|x| (transfer.clipper)(x, params), theme::CLIP);
    } else {
        // No clipper: what passes stops at the ceiling (the limiter or HARD LIMIT), in blue.
        clip_panel.plot(buf, &|x| x.clamp(-ceil, ceil), theme::LIM);
    }

    // Edges of the plots.
    let below = h - STAGE_STRIP;
    buf.rect(0.0, STAGE_STRIP - 1.0, w, 1.0, theme::CV_LANE_SEP);
    for x in [sat_panel.w, clip_panel.x0 - 1.0] {
        buf.rect(x, STAGE_STRIP, 1.0, below, theme::CV_LANE_SEP);
    }

    // Stage strip: arrows fill the space between the names.
    let stages = layout.stages();
    for pair in stages.windows(2) {
        let x0 = pair[0].x + text_width(&pair[0].text) + 3.0;
        let x1 = pair[1].x - 3.0;
        if x1 - x0 >= 5.0 {
            buf.rect(x0, 4.0, x1 - x0, 1.0, theme::CV_IDENTITY);
            for i in 0..3 {
                let fi = i as f32;
                let (x, len) = (x1 - 1.0 - fi, 1.0 + 2.0 * fi);
                buf.rect(x, 4.0 - fi, 1.0, len, theme::CV_LABEL);
            }
        }
    }
    for label in stages.iter().chain(&layout.line_labels(params)) {
        label.draw(buf);
    }
    // What the fixed scale is relative to; the ceiling is never above this line.
    let full_scale = sat_panel.y_of(1.0);
    CurveLabel::at_line("0 DBFS".into(), 2.0, full_scale, true, theme::CV_LABEL).draw(buf);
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
        let params = curve_params(-0.1, 0.0, 0.0);
        draw_curve(&mut buf, &params, &Transfer::default());
        draw_curve(
            &mut buf,
            &CurveParams {
                clip_offset_db: 3.0,
                clip_symmetry: 60.0,
                ..params
            },
            &Transfer::default(),
        );
        // Tiny buffers must not panic either.
        let mut tiny = PixelBuf::new(2, 2);
        draw_history(&mut tiny, &h, 0.0);
        draw_curve(&mut tiny, &params, &Transfer::default());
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

    /// The canvas the editor draws at every window size.
    const CURVE_SIZE: (usize, usize) = (394, 197);

    fn curve_layout() -> CurveLayout {
        CurveLayout::new(CURVE_SIZE.0 as f32, CURVE_SIZE.1 as f32)
    }

    /// First row of the clipper plot with `color` just left of the vertical axis.
    fn line_row(params: &CurveParams, color: Color32) -> i32 {
        let mut buf = PixelBuf::new(CURVE_SIZE.0, CURVE_SIZE.1);
        draw_curve(&mut buf, params, &Transfer::default());
        let axis = curve_layout().clip.cx as i32;
        (STAGE_STRIP as i32..CURVE_SIZE.1 as i32)
            .find(|&y| (axis - 5..axis).any(|x| buf.get(x, y) == Some(color)))
            .expect("line drawn")
    }

    /// #37: turning CEILING moves the blue line, and the red one stays above it by the offset.
    #[test]
    fn curve_lines_follow_the_ceiling_and_the_clip_offset() {
        let panel = curve_layout().clip;
        let mut last = 0;
        for ceiling_db in [0.0, -1.0, -2.0, -3.0] {
            let p = curve_params(ceiling_db, 3.0, 0.0);
            let (blue, red) = (line_row(&p, theme::LIM), line_row(&p, theme::CLIP));
            assert!(blue >= last + 3, "{ceiling_db}: {blue} after {last}");
            last = blue;
            let v = |db: f32| 10f32.powf(db / 20.0);
            let expected = (v(ceiling_db + 3.0) - v(ceiling_db)) * panel.unit;
            assert!(
                ((blue - red) as f32 - expected).abs() <= 1.0,
                "{ceiling_db}"
            );
        }
    }

    #[test]
    fn curve_labels_show_the_values() {
        let texts = |c, o, s| -> Vec<String> {
            let labels = curve_layout().line_labels(&curve_params(c, o, s));
            labels.into_iter().map(|l| l.text).collect()
        };
        assert_eq!(texts(-1.0, 1.0, 0.0), ["CEILING -1.0 DB", "CLIP +1.0 DB"]);
        assert_eq!(texts(-0.01, 0.0, 0.0), ["CEILING 0.0 DB", "CLIP +0.0 DB"]);
        // SYMMETRY lowers one threshold by up to 6 dB: each side shows its own.
        assert_eq!(
            texts(-0.1, 1.0, 50.0),
            ["CEILING -0.1 DB", "CLIP +1.0 DB", "CLIP -2.0 DB"]
        );
    }

    /// No text touches another text, a curve or a line, or leaves the canvas.
    #[test]
    fn curve_labels_never_overlap() {
        let layout = curve_layout();
        // Box of a label with its background: left, top, right, bottom (exclusive).
        let area = |l: &CurveLabel| {
            let w = text_width(&l.text);
            (l.x - 1.0, l.y - 1.0, l.x + w + 1.0, l.y + 6.0)
        };
        let apart = |a: (f32, f32, f32, f32), b: (f32, f32, f32, f32)| {
            a.2 <= b.0 || b.2 <= a.0 || a.3 <= b.1 || b.3 <= a.1
        };
        for ceiling_db in [0.0, -0.1, -1.0, -3.0] {
            for offset in [0.0, 0.1, 1.0, 6.0] {
                for symmetry in [-100.0, -50.0, -5.0, 0.0, 5.0, 17.0, 50.0, 100.0] {
                    let p = curve_params(ceiling_db, offset, symmetry);
                    let case = format!("{ceiling_db} {offset} {symmetry}");
                    let lines = layout.line_labels(&p);
                    let all: Vec<_> = layout.stages().iter().chain(&lines).map(area).collect();
                    for (i, a) in all.iter().enumerate() {
                        assert!(a.0 >= 0.0 && a.1 >= 0.0, "{case}: {a:?}");
                        assert!(a.2 <= CURVE_SIZE.0 as f32 && a.3 <= CURVE_SIZE.1 as f32);
                        for b in &all[i + 1..] {
                            assert!(apart(*a, *b), "{case}: {a:?} {b:?}");
                        }
                    }
                    let panel = &layout.clip;
                    let (tp, tn) = p.clip_thresholds();
                    for a in lines.iter().map(area) {
                        assert!(a.1 >= STAGE_STRIP, "{case}: {a:?} in the strip");
                        for v in [tp, -tn, p.ceiling(), -p.ceiling(), 0.0] {
                            let y = panel.y_of(v).round();
                            assert!(y < a.1 || y >= a.3, "{case}: line {v} through {a:?}");
                        }
                        // Beside the axis, on the side the curve does not enter.
                        if a.3 <= panel.cy {
                            assert!(a.2 <= panel.cx, "{case}: {a:?}");
                        } else {
                            assert!(a.0 > panel.cx, "{case}: {a:?}");
                        }
                    }
                }
            }
        }
    }
}
