//! The editor: layout, widgets and interaction, reproducing `design/ui-mockup.html`.
//!
//! The layout follows the tester's sketch (#60): title bar with presets and A/B; the big PUSH
//! knob on the left; one display (WAVEFORM or SCOPE) with the loudness readout on its right;
//! SATURATION, CLIPPER, CLIP/LIM BALANCE and LIMITER below, each module with its power switch
//! (#61) and the two shaping modules with a small curve window; oversampling, delta and
//! COMPARE in the bottom bar.
//!
//! Coordinates below are mockup CSS pixels at 100% zoom (the mockup's `.plugin` box is
//! 1100 × 710 with the hint line filled). [`Px`] scales them by the zoom factor and snaps to
//! whole pixels. Flat parts (panels, buttons, meters, text) are egui rectangles and Silkscreen
//! text; knobs and the display are art-resolution pixel buffers shown as nearest-neighbour
//! textures.

use std::collections::HashMap;
use std::path::PathBuf;

use egui::{
    Color32, Context, CursorIcon, Event, FontId, Id, Key, Modifiers, Painter, PointerButton, Pos2,
    Rect, Response, Sense, Ui, ViewportCommand, pos2, vec2,
};

use rozkurwiator_dsp::params::{MAX_CLIP_OFFSET_DB, applied_clip_offset_db};

use crate::curve::{CurveParams, Transfer};
use crate::display::{self, CurveStage, History, ScopeMarks, ScopeView, ScopeZoom, Tab};
use crate::fire::{self, Fire};
use crate::host::{
    LearnStatus, MeterReadout, ParamHost, ScopeSnapshot, ScopeTriggerMode, TelemetrySource,
};
use crate::pixel::{CachedTexture, KnobSize, PixelBuf, draw_knob};
use crate::presets::{NameCheck, PresetStore, clean_name};
use crate::spec::{Kind, ParamId};
use crate::state::{AbSlot, Snapshot, TARGET_CHOICES};
use crate::theme::{self, BASE_HEIGHT, BASE_WIDTH, U, snap_zoom, window_zoom};
use crate::undo::{Edit, UndoHistory};

/// Hint for a control that is not a parameter: name and help text.
type Hint = (&'static str, &'static str);

const HINT_LEARN: Hint = (
    "LEARN",
    "Listens for a few seconds and sets Push to reach the target loudness.",
);
const HINT_LEARN_BUSY: Hint = (
    "LEARN",
    "Learning Push for the target loudness. Click to cancel.",
);
const HINT_LEARN_OFF: Hint = (
    "LEARN",
    "Listens for a few seconds and sets Push to reach the target loudness. Start playback first.",
);
/// How long a Learn result stays in the hint line, seconds.
const LEARN_NOTE_SECONDS: f64 = 8.0;
/// HARD LIMIT gain reduction above which its tag lights, dB. With the limiter on it stays
/// under a few thousandths of a dB.
const HARD_LIMIT_LIT_DB: f32 = 0.01;
const HINT_AB: Hint = ("A/B", "Two settings slots for comparison.");
const HINT_COPY: Hint = ("COPY", "Copies the current slot to the other one.");
const HINT_PRESET: Hint = ("PRESET", "Factory and user presets.");
const HINT_SAVE: Hint = (
    "SAVE",
    "Saves the current settings as a user preset under a name you choose, or renames the loaded one.",
);
const HINT_UNDO: Hint = ("UNDO", "Undo the last change.");
const HINT_REDO: Hint = ("REDO", "Redo the last undone change.");
const HINT_RESIZE: Hint = (
    "RESIZE",
    "Drag to resize the window. Double-click resets to 100%.",
);
const HINT_TARGET: Hint = (
    "TARGET LOUDNESS",
    "Target loudness for the meters and Learn.",
);
const HINT_RESET: Hint = ("RESET", "Resets integrated loudness and true peak.");
const HINT_LATENCY: Hint = (
    "LATENCY",
    "Latency reported to the host. The host compensates for it.",
);
const HINT_TAB_WAVEFORM: Hint = (
    "WAVEFORM",
    "Peak history; pick SCOPE here for a close look. Red is what the clipper removed, the blue line the ceiling. The top lanes show clipper and limiter gain reduction.",
);
const HINT_TAB_SCOPE: Hint = (
    "SCOPE",
    "Waveform around a kick hit or a peak over the ceiling; pick WAVEFORM here for the history. Gray is the input after Push, white the output.",
);
const HINT_SCOPE_CANVAS: Hint = (
    "SCOPE",
    "Gray is the input after Push, white is the output. Click or press Space to freeze.",
);
const HINT_FREEZE: Hint = (
    "FREEZE",
    "Holds the current picture. Click the scope or press Space over it to toggle.",
);
const HINT_TRIG_TRANSIENT: Hint = (
    "TRIGGER",
    "Captures around transients, like kick hits, and at least once a second.",
);
const HINT_TRIG_OVER: Hint = (
    "TRIGGER",
    "Captures when the input after Push crosses the ceiling. Shows what the clipper did to that peak.",
);
const HINT_AUTO_FREEZE: Hint = (
    "AUTO FREEZE",
    "Freezes on the next peak over the ceiling. Stays armed after you unfreeze.",
);
const HINT_SCOPE_ZOOM: Hint = ("ZOOM", "Time shown around the trigger.");
const HINT_READOUT: Hint = (
    "LOUDNESS",
    "What the big readout shows: SHORT-TERM (3 s), INTEGRATED (since RESET), MOMENTARY (400 ms) or the TARGET (then the alarm follows SHORT-TERM).",
);
const HINT_SAT_CURVE: Hint = (
    "SATURATION CURVE",
    "Left: the curve, input to output (dotted: no change). Right: a sine 6 dB over the ceiling before (gray) and after. Blue is the ceiling.",
);
const HINT_CLIP_CURVE: Hint = (
    "CLIPPER CURVE",
    "Left: the curve, input to output (dotted: no change). Right: a sine 6 dB over the threshold before (gray) and after. Blue is the ceiling, red the threshold BALANCE puts above it.",
);
const HINT_CLIP_CURVE_TRANSPARENT: Hint = (
    "CLIPPER CURVE",
    "TRANSPARENT CLIP has no fixed curve: it turns peaks down, so the wave keeps its shape. Shown for a sine 6 dB over the threshold.",
);
const HINT_M_IN: Hint = ("IN", "Input peak level.");
const HINT_M_OUT: Hint = ("OUT", "Output peak level.");
const HINT_M_CLIP: Hint = ("CLP", "Clipper gain reduction.");
const HINT_M_LIM: Hint = ("LIM", "Limiter gain reduction.");
const HINT_BALANCE_OFF: &str = "BALANCE shares the work between the clipper and the limiter, so it works only while both are on. Switch them on in their module headers.";

/// Whether the module of a power switch (#61) runs: its bypass parameter is off.
fn module_on(host: &dyn ParamHost, bypass: ParamId) -> bool {
    !ParamId::is_on(host.normalized(bypass))
}

/// The clipper's threshold above the ceiling, dB, as the engine applies it: BALANCE counts
/// only while the clipper and the limiter both run (#61).
fn clip_offset(host: &dyn ParamHost) -> f32 {
    let plain = |id: ParamId| id.unnormalize(host.normalized(id));
    applied_clip_offset_db(
        plain(ParamId::Push),
        plain(ParamId::Balance),
        module_on(host, ParamId::ClipBypass),
        module_on(host, ParamId::LimBypass),
        ParamId::is_on(host.normalized(ParamId::TruePeak)),
    )
}

/// A power symbol, 7 × 7 art pixels, top row first.
const POWER_ICON: [&str; 7] = [
    "...#...", ".#.#.#.", "#..#..#", "#.....#", "#.....#", ".#...#.", "..###..",
];
/// A diskette (SAVE), 7 × 7 art pixels.
const DISK_ICON: [&str; 7] = [
    "######.", "#.##.##", "#.##..#", "#######", "#.....#", "#.....#", "#######",
];
/// A delta (DELTA), 7 × 7 art pixels.
const DELTA_ICON: [&str; 7] = [
    "...#...", "...#...", "..#.#..", "..#.#..", ".#...#.", ".#...#.", "#######",
];

/// Draws a 7 × 7 art-pixel icon with its top-left at (x, y).
fn draw_icon(draw: &Draw, x: f32, y: f32, icon: &[&str; 7], color: Color32) {
    for (row, line) in icon.iter().enumerate() {
        for (col, c) in line.bytes().enumerate() {
            if c == b'#' {
                draw.fill(x + col as f32 * U, y + row as f32 * U, U, U, color);
            }
        }
    }
}

// Layout (#60), mockup pixels at 100% zoom.
/// Top and height of the main row: PUSH, display, loudness.
const MAIN_TOP: f32 = 44.0;
const MAIN_H: f32 = 392.0;
const LEFT_X: f32 = 10.0;
const LEFT_W: f32 = 150.0;
const DISP_X: f32 = 168.0;
const DISP_W: f32 = 724.0;
const METER_X: f32 = 900.0;
const METER_W: f32 = 190.0;
/// Top and height of the module row.
const MOD_TOP: f32 = 444.0;
const MOD_H: f32 = 206.0;
const SAT_X: f32 = 10.0;
const SAT_W: f32 = 330.0;
const CLIP_X: f32 = 348.0;
const CLIP_W: f32 = 330.0;
const BAL_X: f32 = 686.0;
const BAL_W: f32 = 120.0;
const LIM_X: f32 = 814.0;
const LIM_W: f32 = 276.0;
/// Height of a module's curve window.
const CURVE_H: f32 = 80.0;
/// Height of a module's gain-reduction bar.
const GR_BAR_H: f32 = 160.0;
/// Gap between the PUSH value and LEARN.
const PUSH_LEARN_GAP: f32 = 14.0;
/// Extra room above PUSH for its flames: the stack sits this much lower than centred, halved.
const PUSH_FLAME_ROOM: f32 = 20.0;
/// The flame field around PUSH, art pixels, and how far it reaches above the knob.
const FIRE_SIZE: (usize, usize) = (72, 108);
const FIRE_ABOVE: f32 = 44.0;
/// The clipper's mode buttons in its title strip.
const CLIP_MODE_LABELS: [&str; 2] = ["CLIP", "TRANSPARENT"];

/// What the big loudness readout shows (#60).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Readout {
    /// Short-term loudness (3 s), the default.
    #[default]
    ShortTerm,
    /// Integrated loudness since RESET.
    Integrated,
    /// Momentary loudness (400 ms).
    Momentary,
    /// The target loudness.
    Target,
}

impl Readout {
    /// All choices, in menu order.
    pub const ALL: [Readout; 4] = [
        Readout::ShortTerm,
        Readout::Integrated,
        Readout::Momentary,
        Readout::Target,
    ];

    /// Name in the selector.
    pub fn label(self) -> &'static str {
        match self {
            Readout::ShortTerm => "SHORT-TERM",
            Readout::Integrated => "INTEGRATED",
            Readout::Momentary => "MOMENTARY",
            Readout::Target => "TARGET",
        }
    }

    /// Name in the plugin state.
    pub fn key(self) -> &'static str {
        match self {
            Readout::ShortTerm => "short-term",
            Readout::Integrated => "integrated",
            Readout::Momentary => "momentary",
            Readout::Target => "target",
        }
    }

    /// The choice stored under `key`, if it is one.
    pub fn from_key(key: &str) -> Option<Readout> {
        Readout::ALL.into_iter().find(|r| r.key() == key)
    }
}

/// The big readout's alarm (#60): it flashes red when the loudness reaches the target, then
/// stays red while it is there. It re-arms once the loudness has dropped
/// [`TargetAlarm::REARM_LU`] below the target, so hovering around it does not keep flashing.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct TargetAlarm {
    /// When the target was reached, while it holds.
    since: Option<f64>,
}

impl TargetAlarm {
    /// How long it flashes before it stays red, seconds.
    const FLASH_SECONDS: f64 = 1.5;
    /// Flashes per second.
    const FLASH_HZ: f64 = 4.0;
    const REARM_LU: f32 = 0.5;

    fn update(&mut self, lufs: f32, target: f32, now: f64) {
        let at = |level: f32| lufs.is_finite() && lufs >= level;
        match self.since {
            None if at(target) => self.since = Some(now),
            Some(_) if !at(target - Self::REARM_LU) => self.since = None,
            _ => {}
        }
    }

    /// Whether the readout is red now.
    fn red(&self, now: f64) -> bool {
        self.since.is_some_and(|t| {
            let age = (now - t).max(0.0);
            age >= Self::FLASH_SECONDS || (age * Self::FLASH_HZ).fract() < 0.5
        })
    }
}

/// Mockup-pixel to screen mapping for one frame.
#[derive(Debug, Clone, Copy)]
struct Px {
    origin: Pos2,
    /// Points per mockup pixel.
    z: f32,
    /// Physical pixels per point.
    ppp: f32,
}

impl Px {
    /// Rounds a coordinate in points to the nearest physical pixel.
    fn snap(&self, v: f32) -> f32 {
        (v * self.ppp).round() / self.ppp
    }

    fn x(&self, x: f32) -> f32 {
        self.snap(self.origin.x + x * self.z)
    }

    fn y(&self, y: f32) -> f32 {
        self.snap(self.origin.y + y * self.z)
    }

    fn rect(&self, x: f32, y: f32, w: f32, h: f32) -> Rect {
        Rect::from_min_max(
            pos2(self.x(x), self.y(y)),
            pos2(self.x(x + w), self.y(y + h)),
        )
    }

    fn font(&self, size: f32) -> FontId {
        FontId::proportional(size * self.z)
    }
}

/// Where the cap top of Silkscreen sits below the top of a CSS line box, as a fraction of the
/// font size (8 px text: cap rows 2–6 of the 8-pixel line).
const CAP_TOP: f32 = 0.25;

/// Text helpers on a painter.
struct Draw<'a> {
    painter: &'a Painter,
    px: Px,
}

impl Draw<'_> {
    fn fill(&self, x: f32, y: f32, w: f32, h: f32, color: Color32) {
        self.painter
            .rect_filled(self.px.rect(x, y, w, h), 0.0, color);
    }

    /// A box with a `border`-wide outline in `edge` and a `fill` inside (CSS border-box).
    #[allow(clippy::too_many_arguments)] // a rectangle plus its style, mirroring the CSS
    fn boxed(&self, x: f32, y: f32, w: f32, h: f32, border: f32, edge: Color32, fill: Color32) {
        self.fill(x, y, w, h, edge);
        self.fill(
            x + border,
            y + border,
            w - 2.0 * border,
            h - 2.0 * border,
            fill,
        );
    }

    /// Width of `text` at `size` in mockup pixels.
    fn text_width(&self, text: &str, size: f32) -> f32 {
        let galley =
            self.painter
                .layout_no_wrap(text.to_owned(), self.px.font(size), Color32::WHITE);
        galley.size().x / self.px.z
    }

    /// Draws `text` with the CSS line box's top-left at (x, y). Returns the width.
    fn text(&self, x: f32, y: f32, text: &str, size: f32, color: Color32) -> f32 {
        let galley = self
            .painter
            .layout_no_wrap(text.to_owned(), self.px.font(size), color);
        let width = galley.size().x / self.px.z;
        let ascent = galley
            .rows
            .first()
            .map(|r| r.row.glyphs.first().map_or(0.0, |g| g.font_ascent))
            .unwrap_or(0.0);
        // Put the baseline where the cap bottom of a CSS line box would be: cap top at
        // CAP_TOP × size, cap height 5/8 × size.
        let baseline = self.px.y(y + size * (CAP_TOP + 0.625));
        let top = baseline - ascent;
        self.painter
            .galley(pos2(self.px.x(x), self.px.snap(top)), galley, color);
        width
    }

    fn text_centered(&self, cx: f32, y: f32, text: &str, size: f32, color: Color32) {
        let w = self.text_width(text, size);
        self.text((cx - w / 2.0).round(), y, text, size, color);
    }

    fn text_right(&self, right: f32, y: f32, text: &str, size: f32, color: Color32) {
        let w = self.text_width(text, size);
        self.text(right - w, y, text, size, color);
    }
}

/// Button look.
#[derive(Debug, Clone, Copy)]
struct Look {
    /// Lit with this colour.
    on: Option<Color32>,
    enabled: bool,
}

impl Look {
    const PLAIN: Look = Look {
        on: None,
        enabled: true,
    };

    fn lit(on: bool, color: Color32) -> Look {
        Look {
            on: on.then_some(color),
            enabled: true,
        }
    }
}

/// Which dropdown is open.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Menu {
    Preset,
    Target,
    Dither,
    Display,
    Readout,
}

/// The box SAVE opens: name the preset, then save it or rename the loaded one (#49).
#[derive(Debug, Clone)]
struct SaveBox {
    /// The name being typed.
    text: String,
    /// The loaded user preset, which RENAME applies to.
    loaded: Option<String>,
    /// Just opened: give the field the keyboard and select the whole name.
    opening: bool,
    /// Why the last attempt failed.
    error: Option<String>,
}

/// What was asked for in the [`SaveBox`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SaveAction {
    Save,
    Rename,
    Cancel,
}

/// Displayed meter values with hold and decay.
#[derive(Debug, Clone, Copy)]
struct MeterDisplay {
    in_db: f32,
    out_db: f32,
    in_hold: f32,
    out_hold: f32,
    clip: f32,
    lim: f32,
    /// HARD LIMIT gain reduction, dB, decaying like `clip` and `lim`.
    safety: f32,
    readout: MeterReadout,
}

impl Default for MeterDisplay {
    fn default() -> Self {
        Self {
            in_db: -120.0,
            out_db: -120.0,
            in_hold: -120.0,
            out_hold: -120.0,
            clip: 0.0,
            lim: 0.0,
            safety: 0.0,
            readout: MeterReadout::default(),
        }
    }
}

impl MeterDisplay {
    fn update(&mut self, r: MeterReadout, dt: f32) {
        let or_floor = |v: f32| if v.is_finite() { v } else { -120.0 };
        let chunks = dt / (800.0 / 48000.0); // the mockup decays once per 800-sample chunk
        self.in_db = or_floor(r.in_peak_db).max(self.in_db - 30.0 * dt);
        self.out_db = or_floor(r.out_peak_db).max(self.out_db - 30.0 * dt);
        self.in_hold = self.in_db.max(self.in_hold - 0.25 * chunks);
        self.out_hold = self.out_db.max(self.out_hold - 0.25 * chunks);
        let decay = 0.9_f32.powf(chunks);
        self.clip = r.clip_gr_db.max(0.0).max(self.clip * decay);
        self.lim = r.lim_gr_db.max(0.0).max(self.lim * decay);
        self.safety = r.safety_now_db.max(0.0).max(self.safety * decay);
        self.readout = r;
    }
}

/// A knob's texture and the state it was drawn with.
struct KnobCache {
    buf: PixelBuf,
    texture: CachedTexture,
    drawn: Option<(u32, bool)>,
}

/// A module's curve window: its picture and the parameters it was drawn with.
struct CurveWindow {
    buf: PixelBuf,
    texture: CachedTexture,
    drawn: Option<CurveParams>,
}

impl CurveWindow {
    fn new(name: &str) -> Self {
        Self {
            buf: PixelBuf::new(1, 1),
            texture: CachedTexture::new(name),
            drawn: None,
        }
    }
}

/// The whole editor. Create once per plugin instance; it survives closing the window.
pub struct EditorUi {
    tab: Tab,
    /// What the big loudness readout shows, and its target alarm.
    readout: Readout,
    alarm: TargetAlarm,
    /// The PUSH flames (#60).
    fire: Fire,
    fire_buf: PixelBuf,
    fire_tex: CachedTexture,
    /// The SATURATION and CLIPPER curve windows, in [`CurveStage`] order.
    curves: [CurveWindow; 2],
    hint: Option<(String, String)>,
    undo: UndoHistory,
    presets: PresetStore,
    menu: Option<Menu>,
    save_box: Option<SaveBox>,
    save_anchor: Option<Rect>,
    knobs: HashMap<ParamId, KnobCache>,
    display_buf: PixelBuf,
    display_tex: CachedTexture,
    history: History,
    scope: ScopeSnapshot,
    /// Freeze, trigger and zoom of the SCOPE tab (GUI state only).
    scope_view: ScopeView,
    meters: MeterDisplay,
    transfer: Transfer,
    last_time: Option<f64>,
    zoom: Option<f32>,
    grip_start: Option<(f32, f32)>,
    drag_value: Option<(ParamId, f32)>,
    /// A parameter that was right-clicked in this frame, and where, in physical pixels.
    host_menu: Option<(ParamId, i32, i32)>,
    /// Time of the last right click on a control, seconds.
    right_clicked_at: f64,
    /// The dragged knob was drawn and is still held this frame.
    drag_alive: bool,
    menu_anchors: [Option<Rect>; 5],
    learn: LearnStatus,
    /// The last Learn result for the hint line, and when it arrived.
    learn_note: Option<(String, f64)>,
    /// Visible size of the host's parent window, physical pixels (see
    /// [`set_parent_size`](Self::set_parent_size)).
    parent_size: Option<(f32, f32)>,
}

impl EditorUi {
    /// Base window size at 100% zoom, logical pixels.
    pub const BASE_SIZE: (f32, f32) = (BASE_WIDTH, BASE_HEIGHT);

    /// A new editor. `preset_dir` is the user preset folder
    /// (usually [`presets::default_user_dir`](crate::presets::default_user_dir)).
    pub fn new(preset_dir: Option<PathBuf>) -> Self {
        let canvas = KnobSize::Large.art_pixels() as f32;
        let (fw, _) = FIRE_SIZE;
        Self {
            tab: Tab::Waveform,
            readout: Readout::default(),
            alarm: TargetAlarm::default(),
            fire: Fire::new(
                FIRE_SIZE.0,
                FIRE_SIZE.1,
                (fw as f32 - canvas) / 2.0 + (canvas - 1.0) / 2.0,
                FIRE_ABOVE + (canvas - 1.0) / 2.0,
                canvas / 2.0,
            ),
            fire_buf: PixelBuf::new(1, 1),
            fire_tex: CachedTexture::new("rk-fire"),
            curves: [
                CurveWindow::new("rk-curve-sat"),
                CurveWindow::new("rk-curve-clip"),
            ],
            hint: None,
            undo: UndoHistory::new(),
            presets: PresetStore::new(preset_dir),
            menu: None,
            save_box: None,
            save_anchor: None,
            knobs: HashMap::new(),
            display_buf: PixelBuf::new(1, 1),
            display_tex: CachedTexture::new("rk-display"),
            history: History::default(),
            scope: ScopeSnapshot::default(),
            scope_view: ScopeView::default(),
            meters: MeterDisplay::default(),
            transfer: Transfer::default(),
            last_time: None,
            zoom: None,
            grip_start: None,
            drag_value: None,
            host_menu: None,
            right_clicked_at: f64::NEG_INFINITY,
            drag_alive: false,
            menu_anchors: [None; 5],
            learn: LearnStatus::Idle,
            learn_note: None,
            parent_size: None,
        }
    }

    /// The part of the host's parent window the editor can be seen in, in physical pixels
    /// (the editor window's own pixels), or `None` where that is not known. Call it before
    /// every [`ui`](Self::ui): a host can make its window smaller than the editor's, and the
    /// editor then scales down to fit it ([`window_zoom`](crate::theme::window_zoom)).
    pub fn set_parent_size(&mut self, size: Option<(f32, f32)>) {
        self.parent_size = size;
    }

    /// Replaces the transfer functions used by the modules' curve windows.
    pub fn set_transfer(&mut self, transfer: Transfer) {
        self.transfer = transfer;
        for win in &mut self.curves {
            win.drawn = None;
        }
    }

    /// Shows `tab` in the display.
    pub fn set_tab(&mut self, tab: Tab) {
        self.tab = tab;
    }

    /// Picks what the big loudness readout shows.
    pub fn set_readout(&mut self, readout: Readout) {
        self.readout = readout;
    }

    /// Sets the SCOPE tab's freeze, trigger and zoom.
    pub fn set_scope_view(&mut self, view: ScopeView) {
        self.scope_view = view;
    }

    /// One-time egui setup when a window opens: fonts and crisp tessellation.
    pub fn setup(&mut self, ctx: &Context) {
        // Textures belong to the previous window's context.
        self.closed();
        ctx.set_fonts(crate::fonts::definitions());
        ctx.tessellation_options_mut(|o| {
            o.feathering = false;
            o.round_text_to_pixels = true;
        });
        // Re-read the persisted zoom and rescan presets each time the window opens.
        self.zoom = None;
        self.presets.reload();
    }

    /// Ends a knob drag that did not get its release, so the host's automation gesture and the
    /// undo step do not stay open. Call before [`EditorUi::closed`].
    pub fn end_drag(&mut self, host: &mut dyn ParamHost) {
        if let Some((id, v)) = self.drag_value.take() {
            host.end_edit(id);
            self.undo.end(id, v, self.last_time.unwrap_or(0.0));
        }
    }

    /// Releases textures when the window closes.
    pub fn closed(&mut self) {
        self.display_tex.clear();
        self.fire_tex.clear();
        for win in &mut self.curves {
            win.texture.clear();
        }
        self.knobs.clear();
        self.menu = None;
        self.save_box = None;
        self.drag_value = None;
        self.grip_start = None;
    }

    /// Sets the hint line text, as when the pointer is over a control.
    pub fn set_hint(&mut self, name: &str, text: &str) {
        self.hint = Some((name.to_owned(), text.to_owned()));
    }

    /// Draws one frame and handles input.
    pub fn ui(
        &mut self,
        ui: &mut Ui,
        host: &mut dyn ParamHost,
        telemetry: &mut dyn TelemetrySource,
    ) {
        let now = ui.input(|i| i.time);
        let dt = self
            .last_time
            .map_or(1.0 / 60.0, |t| (now - t).clamp(0.0, 0.5) as f32);
        self.last_time = Some(now);

        // Zoom: on the first frame after opening, apply the persisted zoom to the window, and
        // bring back the display and readout modes.
        let requested = match self.zoom {
            Some(z) => z,
            None => {
                if let Some(tab) = Tab::from_key(&host.display_mode()) {
                    self.tab = tab;
                }
                if let Some(r) = Readout::from_key(&host.readout_mode()) {
                    self.readout = r;
                }
                let z = snap_zoom(host.zoom());
                self.apply_zoom(ui, host, z);
                z
            }
        };
        // Draw at the requested zoom, or smaller if the window the host gave us, or the part
        // of it inside the host's window, is too small for it (#19): scaled down beats cropped.
        let ppp = ui.ctx().pixels_per_point();
        let area = ui.max_rect();
        let z = window_zoom(
            requested,
            (area.width(), area.height()),
            self.parent_size,
            ppp,
        );
        let px = Px {
            origin: area.min,
            z,
            ppp,
        };

        // Telemetry.
        let sample_rate = telemetry.sample_rate().unwrap_or(48000.0);
        let history = &mut self.history;
        telemetry.drain_history(&mut |frame| history.push(&frame, sample_rate));
        telemetry.set_scope_trigger(self.scope_view.trigger);
        if let Some(scope) = telemetry.new_scope()
            && self.scope_view.accept(scope)
        {
            self.scope.clone_from(scope);
        }
        self.meters.update(telemetry.read_meters(), dt);

        self.drag_alive = false;
        if self.save_box.is_none() {
            // While a name is typed, Ctrl+Z belongs to the text field.
            self.keyboard(ui, host, now);
        }

        let painter = ui.painter().clone();
        let draw = Draw {
            painter: &painter,
            px,
        };
        // Everything outside the plugin box (if the window is larger) and the box itself.
        painter.rect_filled(ui.max_rect(), 0.0, theme::EDGE);
        draw.boxed(
            0.0,
            0.0,
            BASE_WIDTH,
            BASE_HEIGHT,
            2.0,
            theme::EDGE,
            theme::BG,
        );

        self.header(ui, &draw, host, now);
        self.left_panel(ui, &draw, host, telemetry, now);
        self.display_panel(ui, &draw, host);
        self.meter_panel(ui, &draw, host, telemetry, now);
        self.modules(ui, &draw, host, now);
        self.footer(ui, &draw, host, telemetry, now);
        self.grip(ui, &draw, host);
        self.hint_line(ui, &draw);
        Self::grip_dots(&draw);
        if !self.drag_alive {
            // The dragged knob disappeared (clip mode switched) or lost the pointer.
            self.end_drag(host);
        }
        self.menus(ui, px, host, now);
        self.save_dialog(ui, px, host);
        if let Some((id, x, y)) = self.host_menu.take() {
            host.open_host_menu(id, x, y);
        }

        // Meters move continuously.
        ui.ctx().request_repaint();
    }

    // ----------------------------------------------------------------------------------------
    // Shared widgets

    fn set_hint_pair(&mut self, (name, text): Hint) {
        self.hint = Some((name.to_owned(), text.to_owned()));
    }

    fn param_hint(&mut self, id: ParamId, name: &str) {
        self.hint = Some((name.to_owned(), id.spec().hint.to_owned()));
    }

    fn interact(
        &self,
        ui: &Ui,
        draw: &Draw,
        id: &str,
        rect: (f32, f32, f32, f32),
        sense: Sense,
    ) -> Response {
        let r = draw.px.rect(rect.0, rect.1, rect.2, rect.3);
        ui.interact(r, Id::unique(("rk", id)), sense)
    }

    /// Asks for the host's own menu of `id` (#47) when its control `resp` is right-clicked. The
    /// request goes out once, at the end of the frame. Works on locked controls, too.
    fn host_menu_on_right_click(&mut self, ui: &Ui, resp: &Response, id: ParamId) {
        let clicked_at = ui.input(|i| {
            let clicked = i.pointer.secondary_clicked() && !i.pointer.primary_down();
            i.pointer.interact_pos().filter(|_| clicked)
        });
        if let Some(p) = clicked_at
            && self.drag_value.is_none()
            && resp.contains_pointer()
            // egui also counts widgets just behind the edge of an open list.
            && ui.ctx().layer_id_at(p).is_none_or(|l| l == resp.layer_id)
        {
            self.right_clicked_at = ui.input(|i| i.time);
            let px = |v: f32| (v * ui.ctx().pixels_per_point()).round() as i32;
            self.host_menu = Some((id, px(p.x), px(p.y)));
        }
    }

    /// A `.btn`: 2-px outline, 4/6 padding, upper-case 8-px label.
    fn button(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        key: &str,
        (x, y, w, h): (f32, f32, f32, f32),
        label: &str,
        look: Look,
    ) -> Response {
        let sense = if look.enabled {
            Sense::click()
        } else {
            Sense::hover()
        };
        let resp = self.interact(ui, draw, key, (x, y, w, h), sense);
        let fill = match look.on {
            Some(c) if look.enabled => c,
            _ if !look.enabled => theme::BTN_DISABLED,
            _ if resp.hovered() => theme::BTN_HOVER,
            _ => theme::BTN,
        };
        let text = if !look.enabled {
            theme::FAINT
        } else if look.on.is_some() {
            theme::BTN_ON_TEXT
        } else {
            theme::TEXT
        };
        draw.boxed(x, y, w, h, 2.0, theme::EDGE, fill);
        draw.text_centered(
            x + w / 2.0,
            y + (h - 8.0) / 2.0,
            &label.to_uppercase(),
            8.0,
            text,
        );
        if look.enabled && resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        resp
    }

    /// Button width for `label` with the standard 6-px side padding.
    fn button_width(draw: &Draw, label: &str) -> f32 {
        draw.text_width(&label.to_uppercase(), 8.0) + 16.0
    }

    /// A button with a 7 × 7 art-pixel icon instead of a label.
    fn icon_button(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        key: &str,
        (x, y, w, h): (f32, f32, f32, f32),
        icon: &[&str; 7],
        look: Look,
    ) -> Response {
        let resp = self.button(ui, draw, key, (x, y, w, h), "", look);
        let color = if !look.enabled {
            theme::FAINT
        } else if look.on.is_some() {
            theme::BTN_ON_TEXT
        } else {
            theme::TEXT
        };
        let size = 7.0 * U;
        draw_icon(
            draw,
            (x + (w - size) / 2.0).round(),
            (y + (h - size) / 2.0).round(),
            icon,
            color,
        );
        resp
    }

    /// A `<select>`: dark face, arrow icon at the right.
    #[allow(clippy::too_many_arguments)]
    fn select(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        key: &str,
        (x, y, w, h): (f32, f32, f32, f32),
        border: f32,
        pad_left: f32,
        text: &str,
    ) -> Response {
        let resp = self.interact(ui, draw, key, (x, y, w, h), Sense::click());
        let fill = if resp.hovered() {
            theme::BTN_HOVER
        } else {
            theme::SELECT
        };
        draw.boxed(x, y, w, h, border, theme::EDGE, fill);
        draw.text(
            x + border + pad_left,
            y + (h - 8.0) / 2.0,
            text,
            8.0,
            theme::TEXT,
        );
        // 10 × 6 arrow, 4 px from the right padding edge.
        let ax = x + w - border - 4.0 - 10.0;
        let ay = (y + (h - 6.0) / 2.0).round();
        draw.fill(ax, ay, 10.0, 2.0, theme::SELECT_ARROW);
        draw.fill(ax + 2.0, ay + 2.0, 6.0, 2.0, theme::SELECT_ARROW);
        draw.fill(ax + 4.0, ay + 4.0, 2.0, 2.0, theme::SELECT_ARROW);
        if resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        resp
    }

    /// Toggles a boolean parameter as one gesture, with undo where applicable.
    fn toggle_param(&mut self, host: &mut dyn ParamHost, id: ParamId, now: f64) {
        let before = host.normalized(id);
        let after = if ParamId::is_on(before) { 0.0 } else { 1.0 };
        self.set_param(host, id, after, now);
    }

    /// Sets a parameter as one gesture and records undo.
    fn set_param(&mut self, host: &mut dyn ParamHost, id: ParamId, after: f32, now: f64) {
        let before = host.normalized(id);
        if before == after {
            return;
        }
        host.set_with_gesture(id, after);
        self.undo.record_param(id, before, after, now);
    }

    /// A toggle button bound to a boolean parameter.
    fn toggle(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        id: ParamId,
        rect: (f32, f32, f32, f32),
        now: f64,
    ) -> bool {
        let spec = id.spec();
        let on = ParamId::is_on(host.normalized(id));
        let resp = self.button(
            ui,
            draw,
            spec.key,
            rect,
            spec.label,
            Look::lit(on, spec.color),
        );
        self.host_menu_on_right_click(ui, &resp, id);
        if resp.hovered() {
            self.param_hint(id, spec.label);
        }
        if resp.clicked() {
            self.toggle_param(host, id, now);
        }
        resp.hovered()
    }

    /// A row of buttons for a choice parameter, right-aligned at `right`. Returns the left
    /// edge and whether any button is hovered.
    #[allow(clippy::too_many_arguments)]
    fn segmented(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        id: ParamId,
        choices: &[&str],
        right: f32,
        (y, h): (f32, f32),
        color: Color32,
        now: f64,
    ) -> (f32, bool) {
        let current = id.unnormalize(host.normalized(id)) as usize;
        let widths: Vec<f32> = choices
            .iter()
            .map(|c| Self::button_width(draw, c))
            .collect();
        // Adjacent buttons share their 2-px edge, like the OS buttons.
        let total = widths.iter().sum::<f32>() - 2.0 * (choices.len() as f32 - 1.0);
        let mut x = right - total;
        let left = x;
        let mut hovered = false;
        for (i, (label, w)) in choices.iter().zip(widths).enumerate() {
            let key = format!("{}{i}", id.key());
            let r = self.button(
                ui,
                draw,
                &key,
                (x, y, w, h),
                label,
                Look::lit(current == i, color),
            );
            self.host_menu_on_right_click(ui, &r, id);
            hovered |= r.hovered();
            if r.clicked() {
                self.set_param(host, id, id.normalize(i as f32), now);
            }
            x += w - 2.0;
        }
        (left, hovered)
    }

    /// A pixel knob centred on `cx`, element top at `y`.
    #[allow(clippy::too_many_arguments)]
    fn knob(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        id: ParamId,
        size: KnobSize,
        cx: f32,
        y: f32,
        dim: bool,
        now: f64,
    ) {
        let spec = id.spec();
        let Kind::Float { bipolar, .. } = spec.kind else {
            return;
        };
        let label_size = if size == KnobSize::Large { 16.0 } else { 8.0 };
        let canvas = size.art_pixels() as f32 * U;
        let mut value = host.normalized(id);
        if let Some((drag_id, v)) = self.drag_value
            && drag_id == id
        {
            value = v;
        }
        // AUTO REL sets the release itself, so the knob is locked, and so is BALANCE unless the
        // clipper and the limiter both run (#61). A drag in progress finishes.
        let auto_release = id == ParamId::LimRel && host.normalized(ParamId::AutoRel) > 0.5;
        let balance_off = id == ParamId::Balance
            && !(module_on(host, ParamId::ClipBypass) && module_on(host, ParamId::LimBypass));
        let locked = (auto_release || balance_off)
            && self.drag_value.is_none_or(|(drag_id, _)| drag_id != id);
        let dim = dim || locked;
        let value_text = if locked && auto_release {
            "AUTO".to_owned()
        } else {
            id.format(value)
        };
        let width = draw
            .text_width(spec.label, label_size)
            .max(canvas)
            .max(draw.text_width(&value_text, 8.0));
        let height = label_size + 4.0 + canvas + 4.0 + 8.0;
        let x = (cx - width / 2.0).round();
        let resp = self.interact(
            ui,
            draw,
            spec.key,
            (x, y, width, height),
            if locked {
                Sense::hover()
            } else {
                Sense::click_and_drag()
            },
        );

        // Interaction.
        self.host_menu_on_right_click(ui, &resp, id);
        let z = draw.px.z;
        if locked && resp.hovered() {
            self.set_hint(
                spec.label,
                if auto_release {
                    "AUTO REL sets the release. Turn it off to set the time by hand."
                } else {
                    HINT_BALANCE_OFF
                },
            );
        } else if resp.hovered() || resp.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
            self.param_hint(id, spec.label);
        }
        let fine = ui.input(|i| i.modifiers.shift);
        // egui counts a right click and a left click as a double click, too.
        let after_right = ui.input(|i| i.time) - self.right_clicked_at
            <= ui.ctx().options(|o| o.input_options.max_double_click_delay);
        let reset = (resp.double_clicked() && !after_right)
            || (resp.clicked() && ui.input(|i| i.modifiers.alt));
        if reset {
            self.set_param(host, id, id.default_normalized(), now);
            value = host.normalized(id);
        } else if resp.drag_started_by(PointerButton::Primary) {
            self.undo.begin(id, value);
            host.begin_edit(id);
            self.drag_value = Some((id, value));
        }
        if resp.dragged()
            && let Some((drag_id, v)) = self.drag_value
            && drag_id == id
        {
            let next = knob_drag(v, resp.drag_delta().y / z, size, fine);
            if next != v {
                host.set_normalized(id, next);
            }
            self.drag_value = Some((id, next));
            self.drag_alive = true;
            value = next;
        }
        if resp.drag_stopped()
            && let Some((drag_id, v)) = self.drag_value.take()
            && drag_id == id
        {
            host.end_edit(id);
            self.undo.end(id, v, now);
        }
        if resp.hovered() && !resp.dragged() && !locked {
            let steps = wheel_steps(ui);
            if steps != 0.0 {
                let next = knob_wheel(value, steps, fine);
                self.set_param(host, id, next, now);
                value = host.normalized(id);
            }
        }

        // Drawing.
        let painter = if dim {
            let mut p = draw.painter.clone();
            p.multiply_opacity(0.4);
            p
        } else {
            draw.painter.clone()
        };
        let d = Draw {
            painter: &painter,
            px: draw.px,
        };
        let label_color = if size == KnobSize::Large {
            theme::BRIGHT
        } else if resp.hovered() || resp.dragged() {
            theme::WHITE
        } else {
            theme::DIM
        };
        d.text_centered(cx, y, spec.label, label_size, label_color);
        let cache = self.knobs.entry(id).or_insert_with(|| KnobCache {
            buf: PixelBuf::new(1, 1),
            texture: CachedTexture::new(format!("rk-knob-{}", spec.key)),
            drawn: None,
        });
        let key = (value.to_bits(), bipolar);
        if cache.drawn != Some(key) || cache.texture.texture().is_none() {
            draw_knob(
                &mut cache.buf,
                size,
                value,
                bipolar,
                spec.color,
                id.redline(),
            );
            cache.texture.upload(ui.ctx(), &cache.buf);
            cache.drawn = Some(key);
        }
        if let Some(tex) = cache.texture.texture() {
            let r = draw.px.rect(
                (cx - canvas / 2.0).round(),
                y + label_size + 4.0,
                canvas,
                canvas,
            );
            painter.image(
                tex.id(),
                r,
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        d.text_centered(
            cx,
            y + label_size + 4.0 + canvas + 4.0,
            &value_text,
            8.0,
            if id.redline().is_some_and(|red| value > red) {
                theme::KNOB_REDLINE
            } else {
                theme::TEXT
            },
        );
    }

    // ----------------------------------------------------------------------------------------
    // Regions

    fn header(&mut self, ui: &Ui, draw: &Draw, host: &mut dyn ParamHost, now: f64) {
        draw.fill(2.0, 2.0, BASE_WIDTH - 4.0, 34.0, theme::EDGE);
        draw.fill(2.0, 2.0, BASE_WIDTH - 4.0, 32.0, theme::STRIP);
        let w = draw.text(10.0, 10.0, "ROZKURWIATOR ", 16.0, theme::BRIGHT);
        draw.text(10.0 + w, 10.0, "3000", 16.0, theme::CLIP);

        // Right-aligned groups, laid out from the right edge.
        let (y, h) = (8.0, 20.0);
        let mut right = BASE_WIDTH - 10.0;
        let mut take = |w: f32, gap: f32| {
            let x = right - w;
            right = x - gap;
            x
        };
        let copy_w = Self::button_width(draw, "COPY");
        let copy_x = take(copy_w, 4.0);
        let b_w = Self::button_width(draw, "B");
        let a_w = Self::button_width(draw, "A");
        let b_x = take(b_w, -2.0);
        let a_x = take(a_w, 8.0);
        // SAVE: a diskette icon next to the preset list (#60).
        let save_w = h;
        let save_x = take(save_w, 4.0);
        let next_w = Self::button_width(draw, ">");
        let next_x = take(next_w, 4.0);
        let sel_w = self
            .presets
            .presets()
            .iter()
            .map(|p| draw.text_width(&p.name, 8.0))
            .fold(0.0, f32::max)
            + 28.0;
        let sel_x = take(sel_w, 4.0);
        let prev_w = Self::button_width(draw, "<");
        let prev_x = take(prev_w, 4.0);
        let presets_w = draw.text_width("PRESETS", 8.0);
        let presets_x = take(presets_w, 12.0);
        let redo_w = Self::button_width(draw, "REDO");
        let redo_x = take(redo_w, 4.0);
        let undo_w = Self::button_width(draw, "UNDO");
        let undo_x = take(undo_w, 0.0);

        let look = |enabled| Look { on: None, enabled };
        let r = self.button(
            ui,
            draw,
            "undo",
            (undo_x, y, undo_w, h),
            "UNDO",
            look(self.undo.can_undo()),
        );
        if r.hovered() {
            self.set_hint_pair(HINT_UNDO);
        }
        if r.clicked() {
            self.do_undo(host);
        }
        let r = self.button(
            ui,
            draw,
            "redo",
            (redo_x, y, redo_w, h),
            "REDO",
            look(self.undo.can_redo()),
        );
        if r.hovered() {
            self.set_hint_pair(HINT_REDO);
        }
        if r.clicked() {
            self.do_redo(host);
        }

        draw.text(presets_x, y + 6.0, "PRESETS", 8.0, theme::DIM);
        let r = self.button(ui, draw, "prev", (prev_x, y, prev_w, h), "<", Look::PLAIN);
        if r.hovered() {
            self.set_hint_pair(HINT_PRESET);
        }
        if r.clicked() {
            self.step_preset(host, -1, now);
        }
        // An old name, or none (a session from before #55 that never loaded a preset), shows
        // as the factory preset it means today.
        let name = host.last_preset();
        let shown = rozkurwiator_dsp::presets::current_name(&name).to_owned();
        let r = self.select(ui, draw, "preset", (sel_x, y, sel_w, h), 2.0, 6.0, &shown);
        if r.hovered() {
            self.set_hint_pair(HINT_PRESET);
        }
        self.menu_anchors[Menu::Preset as usize] = Some(r.rect);
        if r.clicked() {
            self.toggle_menu(Menu::Preset);
        }
        let r = self.button(ui, draw, "next", (next_x, y, next_w, h), ">", Look::PLAIN);
        if r.hovered() {
            self.set_hint_pair(HINT_PRESET);
        }
        if r.clicked() {
            self.step_preset(host, 1, now);
        }
        let r = self.icon_button(
            ui,
            draw,
            "save",
            (save_x, y, save_w, h),
            &DISK_ICON,
            Look::lit(self.save_box.is_some(), theme::NEUTRAL),
        );
        if r.hovered() {
            self.set_hint_pair(HINT_SAVE);
        }
        self.save_anchor = Some(r.rect);
        if r.clicked() {
            self.toggle_save_box(host);
        }

        let active = host.ab_state().active;
        for (slot, x, w, label) in [(AbSlot::A, a_x, a_w, "A"), (AbSlot::B, b_x, b_w, "B")] {
            let key = if slot == AbSlot::A { "ab-a" } else { "ab-b" };
            let r = self.button(
                ui,
                draw,
                key,
                (x, y, w, h),
                label,
                Look::lit(active == slot, theme::NEUTRAL),
            );
            if r.hovered() {
                self.set_hint_pair(HINT_AB);
            }
            if r.clicked() {
                self.switch_ab(host, slot, now);
            }
        }
        let r = self.button(
            ui,
            draw,
            "copy",
            (copy_x, y, copy_w, h),
            "COPY",
            Look::PLAIN,
        );
        if r.hovered() {
            self.set_hint_pair(HINT_COPY);
        }
        if r.clicked() {
            let current = Snapshot::capture(host).to_param_map();
            let mut ab = host.ab_state();
            ab.copy_to_other(current);
            host.set_ab_state(ab);
        }
    }

    fn panel(draw: &Draw, x: f32, y: f32, w: f32, h: f32) {
        draw.boxed(x, y, w, h, 2.0, theme::EDGE, theme::PANEL);
    }

    /// The left panel: the big PUSH knob in the middle (#60), burning from
    /// [`fire::BURN_FROM_DB`], and LEARN under it.
    fn left_panel(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        telemetry: &mut dyn TelemetrySource,
        now: f64,
    ) {
        Self::panel(draw, LEFT_X, MAIN_TOP, LEFT_W, MAIN_H);
        let cx = LEFT_X + LEFT_W / 2.0;
        // Label, knob and value, then LEARN, centred in the panel.
        let canvas = KnobSize::Large.art_pixels() as f32 * U;
        let stack = 16.0 + 4.0 + canvas + 4.0 + 8.0 + PUSH_LEARN_GAP + 20.0;
        let top = MAIN_TOP + ((MAIN_H - stack) / 2.0).round() + PUSH_FLAME_ROOM / 2.0;
        self.flames(ui, draw, host, cx, top + 20.0, now);
        if self.fire.is_alive() {
            // A name plate keeps the label readable in the flames.
            let w = (draw.text_width(ParamId::Push.spec().label, 16.0) + 12.0).round();
            let x = (cx - w / 2.0).round();
            draw.boxed(x, top - 3.0, w, 22.0, 1.0, theme::EDGE, theme::WELL);
        }
        self.knob(
            ui,
            draw,
            host,
            ParamId::Push,
            KnobSize::Large,
            cx,
            top,
            false,
            now,
        );
        match telemetry.learn_status() {
            LearnStatus::Finished {
                push_db,
                output_lufs,
                reached,
            } => {
                let id = ParamId::Push;
                self.set_param(host, id, id.normalize(push_db), now);
                let text = if reached {
                    format!(
                        "Push set to {push_db:+.1} dB: the passage now reads {output_lufs:.1} LUFS."
                    )
                } else {
                    format!(
                        "Target out of reach. Push set to {push_db:+.1} dB: the passage reads {output_lufs:.1} LUFS."
                    )
                };
                self.learn_note = Some((text, now));
                self.learn = LearnStatus::Idle;
            }
            LearnStatus::Failed(why) => {
                self.learn_note = Some((why.to_owned(), now));
                self.learn = LearnStatus::Idle;
            }
            status => self.learn = status,
        }
        let learn = telemetry.learn_available();
        let busy = matches!(
            self.learn,
            LearnStatus::Listening(_) | LearnStatus::Searching(_)
        );
        let label = match self.learn {
            LearnStatus::Listening(f) => format!("LISTEN {:.0}%", (f * 100.0).clamp(0.0, 99.0)),
            LearnStatus::Searching(n) => format!("SEARCH {}", n + 1),
            _ => "LEARN".to_owned(),
        };
        let ly = top + stack - 20.0;
        let r = self.button(
            ui,
            draw,
            "learn",
            (cx - 50.0, ly, 100.0, 20.0),
            &label,
            Look {
                on: busy.then_some(theme::LOUD),
                enabled: learn,
            },
        );
        if r.hovered() {
            self.set_hint_pair(match (learn, busy) {
                (false, _) => HINT_LEARN_OFF,
                (true, true) => HINT_LEARN_BUSY,
                (true, false) => HINT_LEARN,
            });
        }
        if r.clicked() {
            telemetry.request_learn(host.target_lufs());
        }
    }

    /// The flames around the PUSH knob (#60), whose canvas top is at `knob_top`. They are
    /// stepped at a fixed rate and only redrawn when they changed; below the burn point, once
    /// the last flame has died out, this costs nothing.
    fn flames(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &dyn ParamHost,
        cx: f32,
        knob_top: f32,
        now: f64,
    ) {
        let id = ParamId::Push;
        let value = match self.drag_value {
            Some((drag_id, v)) if drag_id == id => v,
            _ => host.normalized(id),
        };
        let heat = fire::intensity(id.unnormalize(value));
        let changed = self.fire.advance(now, heat);
        if !self.fire.is_alive() {
            return;
        }
        if changed || self.fire_tex.texture().is_none() {
            self.fire.draw(&mut self.fire_buf);
            self.fire_tex.upload(ui.ctx(), &self.fire_buf);
        }
        if let Some(tex) = self.fire_tex.texture() {
            let (fw, fh) = (FIRE_SIZE.0 as f32 * U, FIRE_SIZE.1 as f32 * U);
            let canvas = KnobSize::Large.art_pixels() as f32 * U;
            let x = (cx - canvas / 2.0).round() - (fw - canvas) / 2.0;
            let y = knob_top - FIRE_ABOVE * U;
            draw.painter.image(
                tex.id(),
                draw.px.rect(x, y, fw, fh),
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
    }

    fn display_panel(&mut self, ui: &Ui, draw: &Draw, host: &mut dyn ParamHost) {
        Self::panel(draw, DISP_X, MAIN_TOP, DISP_W, MAIN_H);
        let (x0, inner) = (DISP_X + 2.0, DISP_W - 4.0);
        let strip_y = MAIN_TOP + 2.0;
        draw.fill(x0, strip_y, inner, 24.0, theme::EDGE);
        draw.fill(x0, strip_y, inner, 22.0, theme::STRIP);
        // The mode dropdown (#60): WAVEFORM or SCOPE.
        let (y, h) = (strip_y + 2.0, 18.0);
        let sel_w = Tab::ALL
            .iter()
            .map(|t| draw.text_width(t.label(), 8.0))
            .fold(0.0, f32::max)
            + 28.0;
        let r = self.select(
            ui,
            draw,
            "display-mode",
            (x0 + 4.0, y, sel_w, h),
            2.0,
            6.0,
            self.tab.label(),
        );
        if r.hovered() {
            self.set_hint_pair(match self.tab {
                Tab::Waveform => HINT_TAB_WAVEFORM,
                Tab::Scope => HINT_TAB_SCOPE,
            });
        }
        self.menu_anchors[Menu::Display as usize] = Some(r.rect);
        if r.clicked() {
            self.toggle_menu(Menu::Display);
        }
        if self.tab == Tab::Scope {
            self.scope_strip(
                ui,
                draw,
                (x0 + 4.0 + sel_w + 12.0, x0 + inner - 4.0),
                (y, h),
            );
        }

        // Canvas: one texel per art pixel.
        let cy = strip_y + 24.0;
        let (cw, ch) = (inner, MAIN_TOP + MAIN_H - 2.0 - cy);
        let (aw, ah) = ((cw / U).floor() as usize, (ch / U).floor() as usize);
        self.display_buf.resize(aw, ah);
        let ceiling_db = ParamId::Ceiling.unnormalize(host.normalized(ParamId::Ceiling));
        match self.tab {
            Tab::Waveform => {
                display::draw_history(&mut self.display_buf, &self.history, ceiling_db);
            }
            Tab::Scope => {
                self.scope_canvas_input(ui, draw, (x0, cy, cw, ch));
                let marks = ScopeMarks {
                    ceiling_db,
                    // The threshold the engine applied to the captured audio (BALANCE).
                    clip_offset_db: self.meters.readout.clip_offset_db,
                    delta: self.scope.delta,
                };
                display::draw_scope(&mut self.display_buf, &self.scope, &self.scope_view, &marks);
            }
        }
        let tex = self.display_tex.upload(ui.ctx(), &self.display_buf);
        draw.fill(x0, cy, cw, ch, theme::WELL);
        draw.painter.image(
            tex.id(),
            draw.px.rect(x0, cy, aw as f32 * U, ah as f32 * U),
            Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
            Color32::WHITE,
        );
    }

    /// SCOPE's controls in the display strip, between `left` and `right`: FREEZE, trigger mode,
    /// auto-freeze and time zoom.
    fn scope_strip(&mut self, ui: &Ui, draw: &Draw, (left, right): (f32, f32), (y, h): (f32, f32)) {
        let mut x = left;
        let view = self.scope_view;

        let w = Self::button_width(draw, "FREEZE");
        let r = self.button(
            ui,
            draw,
            "scope-freeze",
            (x, y, w, h),
            "FREEZE",
            Look::lit(view.frozen, theme::DELTA),
        );
        if r.hovered() {
            self.set_hint_pair(HINT_FREEZE);
        }
        if r.clicked() {
            self.scope_view.frozen = !view.frozen;
        }
        x += w + 12.0;

        x += draw.text(x, y + (h - 8.0) / 2.0, "TRIG", 8.0, theme::DIM) + 4.0;
        for (mode, label, key, hint) in [
            (
                ScopeTriggerMode::Transient,
                "TRANSIENT",
                "scope-trig-t",
                HINT_TRIG_TRANSIENT,
            ),
            (
                ScopeTriggerMode::OverCeiling,
                "OVER CEILING",
                "scope-trig-o",
                HINT_TRIG_OVER,
            ),
        ] {
            let w = Self::button_width(draw, label);
            let r = self.button(
                ui,
                draw,
                key,
                (x, y, w, h),
                label,
                Look::lit(view.trigger == mode, theme::NEUTRAL),
            );
            if r.hovered() {
                self.set_hint_pair(hint);
            }
            if r.clicked() {
                self.scope_view.trigger = mode;
            }
            x += w - 2.0;
        }
        x += 2.0 + 4.0;
        let over = view.trigger == ScopeTriggerMode::OverCeiling;
        let w = Self::button_width(draw, "AUTO FREEZE");
        let r = self.button(
            ui,
            draw,
            "scope-auto",
            (x, y, w, h),
            "AUTO FREEZE",
            Look {
                on: (view.auto_freeze && over).then_some(theme::CLIP),
                enabled: over,
            },
        );
        if r.hovered() {
            self.set_hint_pair(HINT_AUTO_FREEZE);
        }
        if r.clicked() {
            self.scope_view.auto_freeze = !view.auto_freeze;
        }

        // Time zoom, from the right edge.
        let mut right = right;
        for (i, zoom) in ScopeZoom::ALL.into_iter().enumerate().rev() {
            let label = zoom.label();
            let w = Self::button_width(draw, label);
            let key = format!("scope-zoom{i}");
            let r = self.button(
                ui,
                draw,
                &key,
                (right - w, y, w, h),
                label,
                Look::lit(view.zoom == zoom, theme::NEUTRAL),
            );
            if r.hovered() {
                self.set_hint_pair(HINT_SCOPE_ZOOM);
            }
            if r.clicked() {
                self.scope_view.zoom = zoom;
            }
            right -= w - 2.0;
        }
        let lw = draw.text_width("ZOOM", 8.0);
        draw.text(
            right - 2.0 - 4.0 - lw,
            y + (h - 8.0) / 2.0,
            "ZOOM",
            8.0,
            theme::DIM,
        );
    }

    /// Click on the scope or Space while over it toggles FREEZE.
    fn scope_canvas_input(&mut self, ui: &Ui, draw: &Draw, rect: (f32, f32, f32, f32)) {
        let r = self.interact(ui, draw, "scope-canvas", rect, Sense::click());
        let space = r.hovered()
            && self.save_box.is_none()
            && ui.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Space));
        if r.hovered() {
            self.set_hint_pair(HINT_SCOPE_CANVAS);
        }
        if r.clicked() || space {
            self.scope_view.frozen = !self.scope_view.frozen;
        }
    }

    /// Right of the display: the big loudness readout with its selector (#60), the other
    /// readings, the IN and OUT meters and RESET.
    fn meter_panel(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        telemetry: &mut dyn TelemetrySource,
        now: f64,
    ) {
        Self::panel(draw, METER_X, MAIN_TOP, METER_W, MAIN_H);
        let (x, right) = (METER_X + 10.0, METER_X + METER_W - 10.0);
        let m = self.meters;
        let r = m.readout;
        let fmt = |v: f32| {
            if v.is_finite() && v >= -60.0 {
                format!("{v:.1}")
            } else {
                "-".to_owned()
            }
        };
        let target = host.target_lufs();

        // Which loudness the big readout shows.
        let resp = self.select(
            ui,
            draw,
            "readout",
            (x, MAIN_TOP + 10.0, right - x, 18.0),
            2.0,
            6.0,
            self.readout.label(),
        );
        if resp.hovered() {
            self.set_hint_pair(HINT_READOUT);
        }
        self.menu_anchors[Menu::Readout as usize] = Some(resp.rect);
        if resp.clicked() {
            self.toggle_menu(Menu::Readout);
        }

        // The big number. It flashes red when it reaches the target, then stays red while it
        // is there; TARGET shows the target and follows short-term for the alarm.
        let measured = match self.readout {
            Readout::ShortTerm | Readout::Target => r.short_term_lufs,
            Readout::Integrated => r.integrated_lufs,
            Readout::Momentary => r.momentary_lufs,
        };
        self.alarm.update(measured, target, now);
        let (big, caption) = match self.readout {
            Readout::Target => (format!("{target:.1}"), "LUFS TARGET"),
            _ => (fmt(measured), "LUFS"),
        };
        let red = self.alarm.red(now);
        let by = MAIN_TOP + 38.0;
        let big_w = draw.text(
            x,
            by,
            &big,
            32.0,
            if red { theme::CLIP } else { theme::LOUD },
        );
        // Small caption on the big text's baseline.
        draw.text(
            x + big_w + 4.0,
            by + 8.0 + 20.0 - 7.0,
            caption,
            8.0,
            theme::DIM,
        );
        let resp = self.interact(
            ui,
            draw,
            "big-lufs",
            (x, by, right - x, 40.0),
            Sense::hover(),
        );
        if resp.hovered() {
            let alarm = if self.readout == Readout::Target {
                "it flashes red when the short-term loudness gets there"
            } else {
                "the readout flashes red when it gets there"
            };
            self.hint = Some((
                self.readout.label().to_owned(),
                format!("{} Target {target:.0} LUFS: {alarm}.", HINT_READOUT.1),
            ));
        }

        let tp = if r.true_peak_db.is_finite() && r.true_peak_db >= -60.0 {
            format!(
                "{:.1} dB{}",
                r.true_peak_db,
                if r.clamp_count > 0 { "!" } else { "" }
            )
        } else {
            "-".to_owned()
        };
        let plr = if r.integrated_lufs.is_finite()
            && r.integrated_lufs > -60.0
            && r.true_peak_db.is_finite()
        {
            format!("{:.1} dB", r.true_peak_db - r.integrated_lufs)
        } else {
            "-".to_owned()
        };
        let rows = [
            ("TARGET", String::new()),
            ("SHORT-TERM", fmt(r.short_term_lufs)),
            ("MOMENTARY", fmt(r.momentary_lufs)),
            ("INTEGRATED", fmt(r.integrated_lufs)),
            ("TRUE PEAK", tp),
            ("PLR", plr),
        ];
        let rows_y = MAIN_TOP + 84.0;
        for (i, (label, value)) in rows.iter().enumerate() {
            let y = rows_y + i as f32 * 14.0;
            draw.text(x, y + 3.0, label, 8.0, theme::DIM);
            if *label == "TRUE PEAK" {
                let resp =
                    self.interact(ui, draw, "tp-row", (x, y, right - x, 14.0), Sense::hover());
                if resp.hovered() {
                    self.hint = Some((
                        "TRUE PEAK".to_owned(),
                        format!(
                            "Highest output true peak since RESET. HARD LIMIT: {:.2} dB max reduction (normally 0 with the limiter on).",
                            r.safety_gr_db
                        ),
                    ));
                }
            }
            if i == 0 {
                let text = format!("{target}");
                let w = draw.text_width(&text, 8.0) + 22.0;
                let resp = self.select(
                    ui,
                    draw,
                    "target",
                    (right - w, y + 1.0, w, 12.0),
                    1.0,
                    4.0,
                    &text,
                );
                if resp.hovered() {
                    self.set_hint_pair(HINT_TARGET);
                }
                self.menu_anchors[Menu::Target as usize] = Some(resp.rect);
                if resp.clicked() {
                    self.toggle_menu(Menu::Target);
                }
            } else {
                let color = if *label == "TRUE PEAK" && r.clamp_count > 0 {
                    theme::CLIP
                } else {
                    theme::TEXT
                };
                draw.text_right(right, y + 3.0, value, 8.0, color);
            }
        }

        // IN and OUT bars with a dB scale between them.
        let top = rows_y + rows.len() as f32 * 14.0 + 10.0;
        let reset_y = MAIN_TOP + MAIN_H - 2.0 - 8.0 - 20.0;
        let label_y = reset_y - 12.0;
        let track_h = label_y - 4.0 - top;
        let inner = track_h - 4.0;
        let pct = |db: f32| ((db + 36.0) / 36.0).clamp(0.0, 1.0) * 100.0;
        let q = |v: f32| (v / 3.0).round() * 3.0;
        let mid = (x + right) / 2.0;
        for (i, (label, hint)) in [("IN", HINT_M_IN), ("OUT", HINT_M_OUT)]
            .into_iter()
            .enumerate()
        {
            let cx = if i == 0 { mid - 40.0 } else { mid + 40.0 };
            let tx = (cx - 8.0).round();
            let resp = self.interact(
                ui,
                draw,
                label,
                (tx - 10.0, top, 36.0, track_h + 16.0),
                Sense::hover(),
            );
            if resp.hovered() {
                self.set_hint_pair(hint);
            }
            draw.boxed(tx, top, 16.0, track_h, 2.0, theme::EDGE, theme::WELL);
            let (level, hold) = if i == 0 {
                (m.in_db, m.in_hold)
            } else {
                (m.out_db, m.out_hold)
            };
            let fill_rows = (q(pct(level)) / 100.0 * inner).round() as i32;
            meter_column(
                draw,
                tx + 2.0,
                top + 2.0,
                12.0,
                inner as i32,
                fill_rows,
                None,
            );
            let d = (q(pct(hold)) / 100.0 * inner).round();
            draw.fill(
                tx + 2.0,
                top + 2.0 + inner - d - 2.0,
                12.0,
                2.0,
                theme::WHITE,
            );
            draw.text_centered(cx, label_y, label, 8.0, theme::DIM);
        }
        for db in [0.0, -6.0, -12.0, -18.0, -24.0, -30.0] {
            let y = top + 2.0 + inner * (1.0 - pct(db) / 100.0) - 4.0;
            let text = if db == 0.0 {
                "0".to_owned()
            } else {
                format!("{db:.0}")
            };
            draw.text_centered(mid, y.round(), &text, 8.0, theme::FAINT);
        }

        let r = self.button(
            ui,
            draw,
            "reset",
            (x, reset_y, right - x, 20.0),
            "RESET",
            Look::PLAIN,
        );
        if r.hovered() {
            self.set_hint_pair(HINT_RESET);
            if m.readout.clamp_count > 0 {
                self.hint = Some((
                    HINT_RESET.0.to_owned(),
                    format!(
                        "{} The safety clamp engaged on {} samples.",
                        HINT_RESET.1, m.readout.clamp_count
                    ),
                ));
            }
        }
        if r.clicked() {
            telemetry.request_reset_integrated();
            self.alarm = TargetAlarm::default();
        }
    }

    /// A module panel with its title strip and, at the top right, the module's power switch
    /// (#61): lit in the module's colour while it runs. Returns whether it runs.
    #[allow(clippy::too_many_arguments)]
    fn module_header(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        x: f32,
        w: f32,
        bypass: ParamId,
        now: f64,
    ) -> bool {
        let spec = bypass.spec();
        Self::module_panel(draw, x, w, spec.label);
        let on = module_on(host, bypass);
        let (ix, iy) = (x + w - 8.0 - 7.0 * U, MOD_TOP + 5.0);
        let resp = self.interact(
            ui,
            draw,
            spec.key,
            (ix - 3.0, MOD_TOP + 2.0, 7.0 * U + 6.0, 20.0),
            Sense::click(),
        );
        let color = match (on, resp.hovered()) {
            (true, _) => spec.color,
            (false, true) => theme::TEXT,
            (false, false) => theme::FAINT,
        };
        draw_icon(draw, ix, iy, &POWER_ICON, color);
        self.host_menu_on_right_click(ui, &resp, bypass);
        if resp.hovered() {
            let state = if on { "ON" } else { "OFF" };
            self.hint = Some((format!("{} {state}", spec.label), spec.hint.to_owned()));
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        if resp.clicked() {
            self.toggle_param(host, bypass, now);
        }
        module_on(host, bypass)
    }

    /// A module-row panel with a title strip.
    fn module_panel(draw: &Draw, x: f32, w: f32, title: &str) {
        Self::panel(draw, x, MOD_TOP, w, MOD_H);
        draw.fill(x + 2.0, MOD_TOP + 2.0, w - 4.0, 22.0, theme::EDGE);
        draw.fill(x + 2.0, MOD_TOP + 2.0, w - 4.0, 20.0, theme::STRIP);
        draw.text(x + 10.0, MOD_TOP + 8.0, title, 8.0, theme::MODULE_NAME);
    }

    /// The curve parameters of the module curve windows, from the host's values.
    fn curve_params(host: &dyn ParamHost) -> CurveParams {
        let plain = |id: ParamId| id.unnormalize(host.normalized(id));
        CurveParams {
            ceiling_db: plain(ParamId::Ceiling),
            sat_on: module_on(host, ParamId::SatBypass),
            sat_amount: plain(ParamId::SatAmt),
            sat_character: plain(ParamId::SatChar),
            sat_mix: plain(ParamId::SatMix),
            clip_on: module_on(host, ParamId::ClipBypass),
            clip_transparent: ParamId::is_on(host.normalized(ParamId::ClipMode)),
            clip_shape: plain(ParamId::ClipShape),
            clip_symmetry: plain(ParamId::ClipSym),
            // BALANCE: the same offset as the CLIP AT readout.
            clip_offset_db: clip_offset(host),
        }
    }

    /// A module's curve window (#60) at `rect`, redrawn only when its parameters change.
    fn curve_window(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        stage: CurveStage,
        params: &CurveParams,
        (x, y, w, h): (f32, f32, f32, f32),
    ) {
        let (aw, ah) = ((w / U).floor() as usize, (h / U).floor() as usize);
        let win = &mut self.curves[stage as usize];
        if win.drawn != Some(*params)
            || win.buf.width() != aw
            || win.buf.height() != ah
            || win.texture.texture().is_none()
        {
            win.buf.resize(aw, ah);
            display::draw_module_curve(&mut win.buf, stage, params, &self.transfer);
            win.texture.upload(ui.ctx(), &win.buf);
            win.drawn = Some(*params);
        }
        draw.boxed(
            x - 2.0,
            y - 2.0,
            w + 4.0,
            h + 4.0,
            2.0,
            theme::EDGE,
            theme::WELL,
        );
        if let Some(tex) = win.texture.texture() {
            draw.painter.image(
                tex.id(),
                draw.px.rect(x, y, aw as f32 * U, ah as f32 * U),
                Rect::from_min_max(pos2(0.0, 0.0), pos2(1.0, 1.0)),
                Color32::WHITE,
            );
        }
        let key = match stage {
            CurveStage::Saturation => "sat-curve",
            CurveStage::Clipper => "clip-curve",
        };
        let r = self.interact(ui, draw, key, (x, y, w, h), Sense::hover());
        if r.hovered() {
            self.set_hint_pair(match stage {
                CurveStage::Saturation => HINT_SAT_CURVE,
                CurveStage::Clipper if params.clip_transparent => HINT_CLIP_CURVE_TRANSPARENT,
                CurveStage::Clipper => HINT_CLIP_CURVE,
            });
        }
    }

    /// A vertical gain-reduction bar in a module (#60): `gr_db` from the top, 12 dB full scale.
    #[allow(clippy::too_many_arguments)]
    fn gr_bar(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        key: &str,
        (x, y, h): (f32, f32, f32),
        gr_db: f32,
        color: Color32,
        hint: Hint,
    ) {
        let resp = self.interact(ui, draw, key, (x - 4.0, y, 20.0, h + 14.0), Sense::hover());
        if resp.hovered() {
            self.hint = Some((hint.0.to_owned(), format!("{} Now: {gr_db:.1} dB.", hint.1)));
        }
        draw.boxed(x, y, 12.0, h, 2.0, theme::EDGE, theme::WELL);
        let inner = h - 4.0;
        let fill = (((gr_db / 12.0).clamp(0.0, 1.0) * 100.0 / 3.0).round() * 3.0 / 100.0 * inner)
            .round() as i32;
        meter_column(draw, x + 2.0, y + 2.0, 8.0, inner as i32, fill, Some(color));
        draw.text_centered(x + 6.0, y + h + 4.0, "GR", 8.0, color);
    }

    fn modules(&mut self, ui: &Ui, draw: &Draw, host: &mut dyn ParamHost, now: f64) {
        // A module that is off keeps its controls, at 40% (#61).
        let mut faded = draw.painter.clone();
        faded.multiply_opacity(0.4);
        let faded = Draw {
            painter: &faded,
            px: draw.px,
        };
        let body = |on: bool| if on { draw } else { &faded };
        let curve = Self::curve_params(host);
        let curve_y = MOD_TOP + 30.0;
        let knob_y = MOD_TOP + 118.0;

        // SATURATION: curve window over DRIVE, ODD/EVEN, X-OVER and MIX (#60).
        let on = self.module_header(ui, draw, host, SAT_X, SAT_W, ParamId::SatBypass, now);
        let d = body(on);
        self.curve_window(
            ui,
            d,
            CurveStage::Saturation,
            &curve,
            (SAT_X + 10.0, curve_y, SAT_W - 20.0, CURVE_H),
        );
        // Four even cells across the module.
        let cell_w = (SAT_W - 16.0) / 4.0;
        let cells: [f32; 4] = std::array::from_fn(|i| (8.0 + cell_w * (i as f32 + 0.5)).round());
        for (id, dx) in [
            ParamId::SatAmt,
            ParamId::SatChar,
            ParamId::SatFreq,
            ParamId::SatMix,
        ]
        .into_iter()
        .zip(cells)
        {
            self.knob(
                ui,
                d,
                host,
                id,
                KnobSize::Medium,
                SAT_X + dx,
                knob_y,
                false,
                now,
            );
        }
        // ODD/EVEN: what its two ends mean, in the value row either side of the value (#32),
        // at a fixed distance from the widest value ("100 %"), so they never move.
        let cx = SAT_X + cells[1];
        let canvas = KnobSize::Medium.art_pixels() as f32 * U;
        let ly = knob_y + 8.0 + 4.0 + canvas + 4.0;
        let half = (d.text_width("100 %", 8.0) / 2.0).ceil() + 6.0;
        d.text_right((cx - half).round(), ly, "ODD", 8.0, theme::DIM);
        d.text((cx + half).round(), ly, "EVEN", 8.0, theme::DIM);

        // CLIPPER: mode in the title strip, curve window and GR bar, the mode's knobs below
        // (#27, #60). ATTACK (#45) works in front of both modes and stays in place.
        let transparent = ParamId::is_on(host.normalized(ParamId::ClipMode));
        let on = self.module_header(ui, draw, host, CLIP_X, CLIP_W, ParamId::ClipBypass, now);
        let d = body(on);
        let (_, hovered) = self.segmented(
            ui,
            d,
            host,
            ParamId::ClipMode,
            &CLIP_MODE_LABELS,
            CLIP_X + CLIP_W - 8.0 - 7.0 * U - 12.0,
            (MOD_TOP + 4.0, 16.0),
            theme::CLIP,
            now,
        );
        if hovered {
            self.param_hint(ParamId::ClipMode, "CLIP MODE");
        }
        let bar_x = CLIP_X + CLIP_W - 22.0;
        self.curve_window(
            ui,
            d,
            CurveStage::Clipper,
            &curve,
            (
                CLIP_X + 10.0,
                curve_y,
                bar_x - 10.0 - CLIP_X - 10.0,
                CURVE_H,
            ),
        );
        let clip_gr = self.meters.clip;
        self.gr_bar(
            ui,
            d,
            "clip-gr",
            (bar_x, curve_y - 2.0, GR_BAR_H),
            clip_gr,
            theme::CLIP,
            HINT_M_CLIP,
        );
        let cell_w = (bar_x - 8.0 - CLIP_X - 8.0) / 4.0;
        let col = |i: usize| CLIP_X + 8.0 + cell_w * (i as f32 + 0.5);
        let knobs: &[(usize, ParamId)] = if transparent {
            &[(1, ParamId::ClipSpeed), (3, ParamId::Attack)]
        } else {
            &[
                (0, ParamId::ClipShape),
                (1, ParamId::ClipSym),
                (2, ParamId::ClipDetail),
                (3, ParamId::Attack),
            ]
        };
        for &(i, id) in knobs {
            self.knob(
                ui,
                d,
                host,
                id,
                KnobSize::Medium,
                col(i).round(),
                knob_y,
                false,
                now,
            );
        }

        self.balance_panel(ui, draw, host, now);
        self.limiter(ui, draw, &faded, host, now);
    }

    /// CLIP/LIM BALANCE between the clipper and the limiter (#60), with the resulting clipper
    /// threshold above the ceiling. Greyed out unless both run (#61).
    fn balance_panel(&mut self, ui: &Ui, draw: &Draw, host: &mut dyn ParamHost, now: f64) {
        Self::module_panel(draw, BAL_X, BAL_W, "CLIP/LIM");
        let cx = BAL_X + BAL_W / 2.0;
        let y = MOD_TOP + 44.0;
        self.knob(
            ui,
            draw,
            host,
            ParamId::Balance,
            KnobSize::Medium,
            cx,
            y,
            false,
            now,
        );
        let half = KnobSize::Medium.art_pixels() as f32 * U / 2.0;
        let mid = y + 12.0 + half - 4.0;
        let both = module_on(host, ParamId::ClipBypass) && module_on(host, ParamId::LimBypass);
        let (lim, clip) = if both {
            (theme::LIM, theme::CLIP)
        } else {
            (theme::FAINT, theme::FAINT)
        };
        draw.text_right((cx - half - 3.0).round(), mid, "LIM", 8.0, lim);
        draw.text((cx + half + 3.0).round(), mid, "CLIP", 8.0, clip);
        let offset = clip_offset(host);
        let clip_on = module_on(host, ParamId::ClipBypass);
        let ty = y + 12.0 + 2.0 * half + 4.0 + 8.0 + 14.0;
        if clip_on {
            draw.text_centered(cx, ty, "CLIP AT", 8.0, theme::DIM);
            draw.text_centered(cx, ty + 12.0, &format!("{offset:+.1} dB"), 8.0, theme::TEXT);
        } else {
            draw.text_centered(cx, ty + 6.0, "CLIPPER OFF", 8.0, theme::DIM);
        }
        let r = self.interact(
            ui,
            draw,
            "clip-thr",
            (BAL_X + 4.0, ty - 2.0, BAL_W - 8.0, 24.0),
            Sense::hover(),
        );
        if r.hovered() {
            let text = if !clip_on {
                "The clipper is off.".to_owned()
            } else if !module_on(host, ParamId::LimBypass) {
                format!(
                    "The limiter is off, so the clipper clips just under the ceiling ({offset:+.1} dB), whatever BALANCE says."
                )
            } else {
                format!(
                    "The clipper starts {offset:.1} dB above the ceiling: (100% - BALANCE) of {MAX_CLIP_OFFSET_DB:.0} dB, or of Push while that is lower. The limiter brings the rest down."
                )
            };
            self.hint = Some(("CLIP THRESHOLD".to_owned(), text));
        }
    }

    /// LIMITER (#60): LOOKAHEAD, RELEASE and LINK, then CEILING and OUTPUT TRIM (moved here
    /// from the left panel) with AUTO REL, TRUE PEAK and the HARD LIMIT tag, and a GR bar.
    /// CEILING, OUTPUT TRIM, TRUE PEAK and HARD LIMIT work whether the limiter runs or not, so
    /// they are not faded with it.
    fn limiter(&mut self, ui: &Ui, draw: &Draw, faded: &Draw, host: &mut dyn ParamHost, now: f64) {
        let on = self.module_header(ui, draw, host, LIM_X, LIM_W, ParamId::LimBypass, now);
        let d = if on { draw } else { faded };
        let bar_x = LIM_X + LIM_W - 22.0;
        let cell_w = (bar_x - 8.0 - LIM_X - 8.0) / 3.0;
        let col = |i: usize| (LIM_X + 8.0 + cell_w * (i as f32 + 0.5)).round();
        let (row1, row2) = (MOD_TOP + 30.0, MOD_TOP + 110.0);
        for (i, id) in [ParamId::LimLook, ParamId::LimRel, ParamId::LimLink]
            .into_iter()
            .enumerate()
        {
            self.knob(ui, d, host, id, KnobSize::Small, col(i), row1, false, now);
        }
        for (i, id) in [ParamId::Ceiling, ParamId::OutTrim].into_iter().enumerate() {
            self.knob(
                ui,
                draw,
                host,
                id,
                KnobSize::Small,
                col(i),
                row2,
                false,
                now,
            );
        }
        let bw = cell_w - 4.0;
        let bx = (col(2) - bw / 2.0).round();
        self.toggle(ui, d, host, ParamId::AutoRel, (bx, row2, bw, 18.0), now);
        // TRUE PEAK stays lit: HARD LIMIT follows it, too.
        self.toggle(
            ui,
            draw,
            host,
            ParamId::TruePeak,
            (bx, row2 + 22.0, bw, 18.0),
            now,
        );

        // HARD LIMIT (#61): the TP safety stage, always on, whatever is switched off. Lit
        // while it reduces gain.
        let (hx, hy, hw, hh) = (bx, row2 + 44.0, bw, 18.0);
        let working = self.meters.safety > HARD_LIMIT_LIT_DB;
        let (fill, text) = if working {
            (theme::LIM, theme::BTN_ON_TEXT)
        } else {
            (theme::BTN, theme::LIM)
        };
        draw.boxed(hx, hy, hw, hh, 2.0, theme::EDGE, fill);
        draw.text_centered(hx + hw / 2.0, hy + 5.0, "HARD LIMIT", 8.0, text);
        let r = self.interact(ui, draw, "hard-limit", (hx, hy, hw, hh), Sense::hover());
        if r.hovered() {
            self.hint = Some((
                "HARD LIMIT".to_owned(),
                format!(
                    "Always on: whatever is off and however hard PUSH goes, the output stays under the CEILING. A safety net, not a sound; lit while it holds the level down. Now: {:.1} dB. Since RESET: {:.1} dB max.",
                    self.meters.safety, self.meters.readout.safety_gr_db
                ),
            ));
        }

        let lim_gr = self.meters.lim;
        self.gr_bar(
            ui,
            d,
            "lim-gr",
            (bar_x, MOD_TOP + 28.0, GR_BAR_H),
            lim_gr,
            theme::LIM,
            HINT_M_LIM,
        );
    }

    fn footer(
        &mut self,
        ui: &Ui,
        draw: &Draw,
        host: &mut dyn ParamHost,
        telemetry: &mut dyn TelemetrySource,
        now: f64,
    ) {
        let (y, h) = (658.0, 20.0);
        draw.text(10.0, y + 6.0, "OS", 8.0, theme::DIM);
        let os = host.normalized(ParamId::Oversampling);
        let os_index = ParamId::Oversampling.unnormalize(os) as usize;
        let mut x = 10.0 + draw.text_width("OS", 8.0) + 4.0;
        for (i, label) in crate::spec::OVERSAMPLING_CHOICES.iter().enumerate() {
            let w = Self::button_width(draw, label);
            let key = format!("os{i}");
            let r = self.button(
                ui,
                draw,
                &key,
                (x, y, w, h),
                label,
                Look::lit(os_index == i, theme::NEUTRAL),
            );
            self.host_menu_on_right_click(ui, &r, ParamId::Oversampling);
            if r.hovered() {
                self.param_hint(ParamId::Oversampling, "OVERSAMPLING");
            }
            if r.clicked() {
                self.set_param(
                    host,
                    ParamId::Oversampling,
                    ParamId::Oversampling.normalize(i as f32),
                    now,
                );
            }
            x += w - 2.0;
        }
        x += 2.0 + 4.0;
        let w16 = Self::button_width(draw, ParamId::Offline16.spec().label);
        self.toggle(ui, draw, host, ParamId::Offline16, (x, y, w16, h), now);
        x += w16 + 8.0;
        let dw = draw.text(x, y + 6.0, "DITHER", 8.0, theme::DIM);
        x += dw + 4.0;
        let dither = ParamId::Dither.format(host.normalized(ParamId::Dither));
        let sel_w = crate::spec::DITHER_CHOICES
            .iter()
            .map(|c| draw.text_width(c, 8.0))
            .fold(0.0, f32::max)
            + 28.0;
        let r = self.select(ui, draw, "dither", (x, y, sel_w, h), 2.0, 6.0, &dither);
        self.host_menu_on_right_click(ui, &r, ParamId::Dither);
        if r.hovered() {
            self.param_hint(ParamId::Dither, "DITHER");
        }
        self.menu_anchors[Menu::Dither as usize] = Some(r.rect);
        if r.clicked() {
            self.toggle_menu(Menu::Dither);
        }

        // Right side, from the right edge: COMPARE, DELTA SOLO, Δ, MATCH indicator, LAT.
        let mut right = BASE_WIDTH - 10.0;
        let (cx, hovered) = self.segmented(
            ui,
            draw,
            host,
            ParamId::Compare,
            crate::spec::COMPARE_CHOICES,
            right,
            (y, h),
            theme::NEUTRAL,
            now,
        );
        let compare = ParamId::Compare.unnormalize(host.normalized(ParamId::Compare)) as usize;
        let r = self.meters.readout;
        if hovered {
            let text = match compare {
                1 => format!(
                    "Comparing: the processed signal plays {:.1} dB down, at the dry loudness. The match is frozen while you compare; OFF returns to full level.",
                    -r.match_gain_db
                ),
                2 => "Comparing: the dry input at unity. WET plays the processed signal at the dry loudness; OFF returns to full level.".to_owned(),
                _ => ParamId::Compare.spec().hint.to_owned(),
            };
            self.hint = Some(("COMPARE".to_owned(), text));
        }
        right = cx - 4.0;
        let cw = draw.text_width("COMPARE", 8.0);
        draw.text(right - cw, y + 6.0, "COMPARE", 8.0, theme::DIM);
        right -= cw + 16.0;
        // DELTA SOLO (#13): which module delta plays; yellow only while delta plays.
        let delta_on = host.normalized(ParamId::Delta) >= 0.5;
        let (sx, hovered) = self.segmented(
            ui,
            draw,
            host,
            ParamId::DeltaSolo,
            crate::spec::DELTA_SOLO_CHOICES,
            right,
            (y, h),
            if delta_on {
                theme::DELTA
            } else {
                theme::NEUTRAL
            },
            now,
        );
        if hovered {
            self.param_hint(ParamId::DeltaSolo, "DELTA SOLO");
        }
        // DELTA: a Δ button just left of its solo (#60).
        let id = ParamId::Delta;
        let dx = sx - 4.0 - h;
        let resp = self.icon_button(
            ui,
            draw,
            id.key(),
            (dx, y, h, h),
            &DELTA_ICON,
            Look::lit(delta_on, id.spec().color),
        );
        self.host_menu_on_right_click(ui, &resp, id);
        if resp.hovered() {
            self.param_hint(id, id.spec().label);
        }
        if resp.clicked() {
            self.toggle_param(host, id, now);
        }
        right = dx - 8.0;
        // Whenever the output is turned down for the comparison, say so.
        if compare == 1 && r.match_gain_db < -0.05 {
            let text = format!("MATCH {:.1} dB", r.match_gain_db);
            let tw = draw.text_width(&text, 8.0) + 12.0;
            draw.fill(right - tw, y, tw, h, theme::DELTA);
            draw.text_centered(right - tw / 2.0, y + 6.0, &text, 8.0, theme::BTN_ON_TEXT);
            let resp = self.interact(ui, draw, "match", (right - tw, y, tw, h), Sense::hover());
            if resp.hovered() {
                self.hint = Some((
                    "MATCH".to_owned(),
                    format!(
                        "The processed signal is {:.1} dB down so it is as loud as the dry input (measured once, then held).",
                        -r.match_gain_db
                    ),
                ));
            }
            right -= tw + 8.0;
        }
        let lat = match (telemetry.latency_samples(), telemetry.sample_rate()) {
            (Some(samples), Some(rate)) if rate > 0.0 => {
                format!("LAT {:.1} ms", samples as f32 / rate * 1000.0)
            }
            _ => "LAT -".to_owned(),
        };
        let lw = draw.text_width(&lat, 8.0);
        draw.text(right - lw, y + 6.0, &lat, 8.0, theme::DIM);
        let r = self.interact(
            ui,
            draw,
            "lat",
            (right - lw, y + 6.0, lw, 8.0),
            Sense::hover(),
        );
        if r.hovered() {
            self.set_hint_pair(HINT_LATENCY);
        }
    }

    fn hint_line(&mut self, ui: &Ui, draw: &Draw) {
        if ui.input(|i| i.pointer.hover_pos().is_none()) && self.grip_start.is_none() {
            self.hint = None;
        }
        draw.fill(2.0, 686.0, BASE_WIDTH - 4.0, 2.0, theme::EDGE);
        draw.fill(2.0, 688.0, BASE_WIDTH - 4.0, 20.0, theme::STRIP);
        let now = ui.input(|i| i.time);
        if self
            .learn_note
            .as_ref()
            .is_some_and(|(_, t)| now - t > LEARN_NOTE_SECONDS)
        {
            self.learn_note = None;
        }
        let note = self
            .learn_note
            .as_ref()
            .map(|(text, _)| ("LEARN".to_owned(), text.clone()));
        if let Some((name, text)) = self.hint.as_ref().or(note.as_ref()) {
            let w = draw.text(10.0, 694.0, &name.to_uppercase(), 8.0, theme::WHITE);
            draw.text(10.0 + w + 8.0, 694.0, text, 8.0, theme::DIM);
        }
    }

    /// Top left of the resize grip, mockup px.
    const GRIP_POS: (f32, f32) = (BASE_WIDTH - 16.0, BASE_HEIGHT - 16.0);

    /// The grip's dots, drawn after the hint line, which they sit on.
    fn grip_dots(draw: &Draw) {
        let (gx, gy) = Self::GRIP_POS;
        for (dx, dy) in [
            (10.0, 2.0),
            (6.0, 6.0),
            (10.0, 6.0),
            (2.0, 10.0),
            (6.0, 10.0),
            (10.0, 10.0),
        ] {
            draw.fill(gx + dx, gy + dy, 2.0, 2.0, theme::GRIP);
        }
    }

    fn grip(&mut self, ui: &Ui, draw: &Draw, host: &mut dyn ParamHost) {
        let (gx, gy) = Self::GRIP_POS;
        let r = self.interact(
            ui,
            draw,
            "grip",
            (gx, gy, 12.0, 12.0),
            Sense::click_and_drag(),
        );
        if r.hovered() || r.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeNwSe);
            self.set_hint_pair(HINT_RESIZE);
        }
        let z = self.zoom.unwrap_or(1.0);
        if r.double_clicked() {
            self.apply_zoom(ui, host, 1.0);
            return;
        }
        if r.drag_started_by(PointerButton::Primary)
            && let Some(p) = r.interact_pointer_pos()
        {
            self.grip_start = Some((z, p.x));
        }
        if r.dragged()
            && let (Some((z0, x0)), Some(p)) =
                (self.grip_start, ui.input(|i| i.pointer.latest_pos()))
        {
            let start_w = BASE_WIDTH * z0;
            let target = snap_zoom(z0 * (start_w + p.x - x0) / start_w);
            if target != z {
                self.apply_zoom(ui, host, target);
            }
        }
        if r.drag_stopped() {
            self.grip_start = None;
        }
    }

    fn apply_zoom(&mut self, ui: &Ui, host: &mut dyn ParamHost, zoom: f32) {
        let zoom = snap_zoom(zoom);
        self.zoom = Some(zoom);
        let (w, h) = ((BASE_WIDTH * zoom).round(), (BASE_HEIGHT * zoom).round());
        if (host.zoom() - zoom).abs() > f32::EPSILON {
            host.set_zoom(zoom, w as u32, h as u32);
        }
        let current = ui.ctx().content_rect().size();
        if (current.x - w).abs() > 0.5 || (current.y - h).abs() > 0.5 {
            ui.ctx()
                .send_viewport_cmd(ViewportCommand::InnerSize(vec2(w, h)));
        }
    }

    // ----------------------------------------------------------------------------------------
    // Menus

    fn toggle_menu(&mut self, menu: Menu) {
        self.menu = if self.menu == Some(menu) {
            None
        } else {
            Some(menu)
        };
    }

    fn menus(&mut self, ui: &Ui, px: Px, host: &mut dyn ParamHost, now: f64) {
        let Some(menu) = self.menu else { return };
        let Some(anchor) = self.menu_anchors[menu as usize] else {
            return;
        };
        // Items: (label, selected, is_header).
        let mut items: Vec<(String, bool, bool)> = Vec::new();
        match menu {
            Menu::Preset => {
                let current = host.last_preset();
                let current = rozkurwiator_dsp::presets::current_name(&current);
                let presets = self.presets.presets();
                items.push(("FACTORY".to_owned(), false, true));
                for p in presets.iter().filter(|p| !p.user) {
                    items.push((p.name.clone(), p.name == current, false));
                }
                if presets.iter().any(|p| p.user) {
                    items.push(("USER".to_owned(), false, true));
                    for p in presets.iter().filter(|p| p.user) {
                        items.push((p.name.clone(), p.name == current, false));
                    }
                }
            }
            Menu::Target => {
                let target = host.target_lufs();
                for t in TARGET_CHOICES {
                    items.push((format!("{t}"), t == target, false));
                }
            }
            Menu::Dither => {
                let current =
                    ParamId::Dither.unnormalize(host.normalized(ParamId::Dither)) as usize;
                for (i, c) in crate::spec::DITHER_CHOICES.iter().enumerate() {
                    items.push(((*c).to_owned(), i == current, false));
                }
            }
            Menu::Display => {
                for tab in Tab::ALL {
                    items.push((tab.label().to_owned(), tab == self.tab, false));
                }
            }
            Menu::Readout => {
                for r in Readout::ALL {
                    items.push((r.label().to_owned(), r == self.readout, false));
                }
            }
        }
        let painter = ui.painter();
        let measure = |s: &str| {
            painter
                .layout_no_wrap(s.to_owned(), px.font(8.0), Color32::WHITE)
                .size()
                .x
                / px.z
        };
        let indent = 14.0;
        let width = items
            .iter()
            .map(|(s, _, _)| measure(s))
            .fold(anchor.width() / px.z - indent - 8.0, f32::max)
            + indent
            + 8.0;
        let row = 16.0;
        let height = items.len() as f32 * row + 8.0;
        let pos = match menu {
            Menu::Preset | Menu::Display | Menu::Readout => {
                pos2(anchor.min.x, anchor.max.y + 2.0 * px.z)
            }
            Menu::Target => pos2(anchor.max.x - width * px.z, anchor.max.y + 2.0 * px.z),
            Menu::Dither => pos2(anchor.min.x, anchor.min.y - (height + 2.0) * px.z),
        };
        let area = egui::Area::new(Id::unique("rk-menu"))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .fixed_pos(pos)
            .show(ui.ctx(), |ui| {
                let (rect, _) =
                    ui.allocate_exact_size(vec2(width * px.z, height * px.z), Sense::hover());
                let local = Px {
                    origin: rect.min,
                    ..px
                };
                let painter = ui.painter().clone();
                let d = Draw {
                    painter: &painter,
                    px: local,
                };
                d.boxed(0.0, 0.0, width, height, 2.0, theme::EDGE, theme::SELECT);
                let mut chosen = None;
                for (i, (label, selected, header)) in items.iter().enumerate() {
                    let iy = 4.0 + i as f32 * row;
                    if *header {
                        d.text(6.0, iy + 4.0, label, 8.0, theme::FAINT);
                        continue;
                    }
                    let r = ui.interact(
                        local.rect(2.0, iy, width - 4.0, row),
                        Id::unique(("rk-menu-item", i)),
                        Sense::click(),
                    );
                    if r.hovered() {
                        d.fill(2.0, iy, width - 4.0, row, theme::BTN_HOVER);
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                    if *selected {
                        d.fill(6.0, iy + 7.0, 4.0, 2.0, theme::NEUTRAL);
                    }
                    let color = if *selected { theme::WHITE } else { theme::TEXT };
                    d.text(indent, iy + 4.0, label, 8.0, color);
                    if r.clicked() {
                        chosen = Some(label.clone());
                    }
                }
                chosen
            });
        if let Some(label) = area.inner {
            self.menu = None;
            match menu {
                Menu::Preset => self.load_preset(host, &label, now),
                Menu::Target => {
                    if let Ok(t) = label.parse::<f32>() {
                        host.set_target_lufs(t);
                    }
                }
                Menu::Display => {
                    if let Some(tab) = Tab::ALL.into_iter().find(|t| t.label() == label) {
                        self.tab = tab;
                        host.set_display_mode(tab.key());
                    }
                }
                Menu::Readout => {
                    if let Some(r) = Readout::ALL.into_iter().find(|r| r.label() == label) {
                        self.readout = r;
                        host.set_readout_mode(r.key());
                    }
                }
                Menu::Dither => {
                    if let Some(i) = crate::spec::DITHER_CHOICES.iter().position(|c| *c == label) {
                        self.set_param(
                            host,
                            ParamId::Dither,
                            ParamId::Dither.normalize(i as f32),
                            now,
                        );
                    }
                }
            }
            return;
        }
        // Close on a press outside the menu and its opener (the opener toggles it itself),
        // or on Escape.
        let close = ui.input(|i| {
            let outside = i.pointer.any_pressed()
                && i.pointer
                    .interact_pos()
                    .is_some_and(|p| !area.response.rect.contains(p) && !anchor.contains(p));
            outside || i.key_pressed(Key::Escape)
        });
        if close {
            self.menu = None;
        }
    }

    fn toggle_save_box(&mut self, host: &dyn ParamHost) {
        if self.save_box.take().is_some() {
            return;
        }
        self.menu = None;
        // Another plugin window may have changed the folder.
        self.presets.reload();
        let loaded = host.last_preset();
        let loaded = self
            .presets
            .position(&loaded)
            .is_some_and(|i| self.presets.presets()[i].user)
            .then_some(loaded);
        self.save_box = Some(SaveBox {
            text: loaded
                .clone()
                .unwrap_or_else(|| self.presets.next_user_name()),
            loaded,
            opening: true,
            error: None,
        });
    }

    /// The box under SAVE: a name field with SAVE (REPLACE for a name in use), RENAME and
    /// CANCEL. Enter saves, Escape or a click elsewhere closes it.
    fn save_dialog(&mut self, ui: &Ui, px: Px, host: &mut dyn ParamHost) {
        let Some(anchor) = self.save_anchor else {
            return;
        };
        let Some(mut state) = self.save_box.take() else {
            return;
        };
        let (w, h) = (252.0, 84.0);
        let pos = pos2(anchor.max.x - w * px.z, anchor.max.y + 2.0 * px.z);
        let area = egui::Area::new(Id::unique("rk-save-box"))
            .order(egui::Order::Foreground)
            .fade_in(false)
            .fixed_pos(pos)
            .show(ui.ctx(), |ui| {
                let (rect, background) =
                    ui.allocate_exact_size(vec2(w * px.z, h * px.z), Sense::click());
                let local = Px {
                    origin: rect.min,
                    ..px
                };
                let painter = ui.painter().clone();
                let d = Draw {
                    painter: &painter,
                    px: local,
                };
                d.boxed(0.0, 0.0, w, h, 2.0, theme::EDGE, theme::SELECT);
                d.text(8.0, 8.0, "PRESET NAME", 8.0, theme::DIM);

                d.boxed(8.0, 20.0, w - 16.0, 20.0, 2.0, theme::EDGE, theme::BG);
                let id = Id::unique("rk-save-name");
                let field = local.rect(14.0, 24.0, w - 28.0, 12.0);
                if background.clicked() {
                    // Keep typing after a click beside the field.
                    state.opening = true;
                }
                if state.opening && !ui.is_sizing_pass() {
                    let mut edit = egui::text_edit::TextEditState::default();
                    edit.cursor
                        .set_char_range(Some(egui::text::CCursorRange::two(
                            egui::text::CCursor::new(0),
                            egui::text::CCursor::new(state.text.chars().count()),
                        )));
                    egui::TextEdit::store_state(ui.ctx(), id, edit);
                    ui.memory_mut(|m| m.request_focus(id));
                }
                let r = ui.put(
                    field,
                    egui::TextEdit::singleline(&mut state.text)
                        .id(id)
                        .font(local.font(8.0))
                        .text_color(theme::WHITE)
                        .frame(egui::Frame::NONE)
                        .margin(egui::Margin::ZERO)
                        .desired_width(field.width()),
                );
                if state.opening {
                    // The click that opened the box counts as a click outside the field and
                    // takes the focus back at once; the first (sizing) pass takes none.
                    state.opening = ui.is_sizing_pass() || !ui.memory(|m| m.has_focus(id));
                    ui.ctx().request_repaint();
                }
                if r.changed() {
                    state.text = clean_name(&state.text);
                    state.error = None;
                }

                let check = self.presets.check_name(&state.text);
                let own = matches!(check, NameCheck::User(i)
                    if Some(&self.presets.presets()[i].name) == state.loaded.as_ref());
                let can_save = matches!(check, NameCheck::Free | NameCheck::User(_));
                let can_rename = state
                    .loaded
                    .as_ref()
                    .is_some_and(|l| l != state.text.trim())
                    && (check == NameCheck::Free || own);
                let note = match (&state.error, check) {
                    (Some(error), _) => Some(error.as_str()),
                    (None, NameCheck::Factory) => Some("Factory presets keep their names"),
                    (None, NameCheck::User(_)) => Some("Replaces the saved preset"),
                    _ => None,
                };
                if let Some(note) = note {
                    d.text(8.0, 45.0, note, 8.0, theme::KNOB_REDLINE);
                }

                let mut action = None;
                let save = if matches!(check, NameCheck::User(_)) {
                    "REPLACE"
                } else {
                    "SAVE"
                };
                let mut x = 8.0;
                for (key, label, enabled, what) in [
                    ("save-ok", save, can_save, SaveAction::Save),
                    ("save-rename", "RENAME", can_rename, SaveAction::Rename),
                    ("save-cancel", "CANCEL", true, SaveAction::Cancel),
                ] {
                    let bw = Self::button_width(&d, label);
                    let look = Look { on: None, enabled };
                    if self
                        .button(ui, &d, key, (x, 58.0, bw, 18.0), label, look)
                        .clicked()
                    {
                        action = Some(what);
                    }
                    x += bw + 4.0;
                }
                let (enter, escape) =
                    ui.input(|i| (i.key_pressed(Key::Enter), i.key_pressed(Key::Escape)));
                if escape {
                    action = Some(SaveAction::Cancel);
                } else if enter && action.is_none() {
                    // (Enter on a button reached with Tab is a click on it.)
                    if can_save {
                        action = Some(SaveAction::Save);
                    } else {
                        // Enter takes the keyboard from the field; keep typing.
                        ui.memory_mut(|m| m.request_focus(id));
                    }
                }
                (action, matches!(check, NameCheck::User(_)))
            });
        let (action, replace) = area.inner;
        let outside = ui.input(|i| {
            i.pointer.any_pressed()
                && i.pointer
                    .interact_pos()
                    .is_some_and(|p| !area.response.rect.contains(p) && !anchor.contains(p))
        });
        let result = match action {
            Some(SaveAction::Cancel) => return,
            Some(SaveAction::Save) => self
                .presets
                .save_user(&state.text, &Snapshot::capture(host), replace)
                .map(|name| (format!("Saved as {name}."), name)),
            Some(SaveAction::Rename) => {
                let from = state.loaded.clone().unwrap_or_default();
                self.presets
                    .rename_user(&from, &state.text)
                    .map(|name| (format!("Renamed {from} to {name}."), name))
            }
            None if outside => return,
            None => {
                self.save_box = Some(state);
                return;
            }
        };
        match result {
            Ok((text, name)) => {
                host.set_last_preset(&name);
                self.hint = Some(("SAVE".to_owned(), text));
            }
            Err(err) => {
                self.hint = Some((
                    "SAVE".to_owned(),
                    format!("Could not save the preset: {err}"),
                ));
                state.error = Some(
                    if err.kind() == std::io::ErrorKind::AlreadyExists {
                        "This name has just been taken"
                    } else {
                        "Could not write the file"
                    }
                    .to_owned(),
                );
                self.save_box = Some(state);
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // Actions

    fn keyboard(&mut self, ui: &Ui, host: &mut dyn ParamHost, _now: f64) {
        let (redo, undo) = ui.input_mut(|i| {
            let redo = i.consume_key(Modifiers::COMMAND | Modifiers::SHIFT, Key::Z)
                || i.consume_key(Modifiers::COMMAND, Key::Y);
            let undo = i.consume_key(Modifiers::COMMAND, Key::Z);
            (redo, undo)
        });
        if redo {
            self.do_redo(host);
        } else if undo {
            self.do_undo(host);
        }
    }

    fn do_undo(&mut self, host: &mut dyn ParamHost) {
        if let Some(edit) = self.undo.undo() {
            apply_edit(host, &edit, false);
        }
    }

    fn do_redo(&mut self, host: &mut dyn ParamHost) {
        if let Some(edit) = self.undo.redo() {
            apply_edit(host, &edit, true);
        }
    }

    fn load_preset(&mut self, host: &mut dyn ParamHost, name: &str, now: f64) {
        let Some(index) = self.presets.position(name) else {
            return;
        };
        let before = Snapshot::capture(host);
        let after = self.presets.presets()[index].snapshot(&before);
        after.apply(host);
        self.undo.record_snapshot(before, after, now);
        host.set_last_preset(name);
    }

    fn step_preset(&mut self, host: &mut dyn ParamHost, step: isize, now: f64) {
        let n = self.presets.presets().len() as isize;
        let current = self.presets.position(&host.last_preset()).unwrap_or(0) as isize;
        let next = (current + step).rem_euclid(n) as usize;
        let name = self.presets.presets()[next].name.clone();
        self.load_preset(host, &name, now);
    }

    fn switch_ab(&mut self, host: &mut dyn ParamHost, slot: AbSlot, now: f64) {
        let before = Snapshot::capture(host);
        let mut ab = host.ab_state();
        if let Some(values) = ab.switch_to(slot, before.to_param_map()) {
            let mut after = before;
            after.apply_param_map(&values);
            after.apply(host);
            self.undo.record_snapshot(before, after, now);
        }
        host.set_ab_state(ab);
    }
}

/// Applies an undo step: `before` values for undo, `after` values for redo.
fn apply_edit(host: &mut dyn ParamHost, edit: &Edit, redo: bool) {
    match edit {
        Edit::Param { id, before, after } => {
            host.set_with_gesture(*id, if redo { *after } else { *before });
        }
        Edit::Snapshot { before, after } => {
            if redo { after } else { before }.apply(host);
        }
    }
}

/// Knob value after a vertical drag of `dy` mockup pixels (down is positive). A full turn
/// takes 260 px on the large knob, 180 px on the others and 1000 px with Shift.
fn knob_drag(value: f32, dy: f32, size: KnobSize, fine: bool) -> f32 {
    let sensitivity = if fine {
        1000.0
    } else if size == KnobSize::Large {
        260.0
    } else {
        180.0
    };
    (value - dy / sensitivity).clamp(0.0, 1.0)
}

/// Knob value after `steps` wheel notches (up is positive): 2 % per notch, 0.5 % with Shift.
fn knob_wheel(value: f32, steps: f32, fine: bool) -> f32 {
    let step = if fine { 0.005 } else { 0.02 };
    (value + steps * step).clamp(0.0, 1.0)
}

/// Wheel notches in one egui event: positive turns a knob up. Pixel deltas count 50 px per
/// notch; line and page deltas count one notch per event whatever their size (high-resolution
/// wheels and Windows precision touchpads send fractions of a line).
///
/// egui's `MouseWheel::delta` says how the *content* moves: `y > 0` moves it down, which is
/// what scrolling up does. So wheel up is `y > 0` and maps to a positive step, no sign flip.
/// The whole path to egui keeps that convention (checked in baseview 0.4.2 and
/// egui-baseview 0.9.0, the versions nice-plug-egui 0.6.0 uses):
/// - X11: button 4 (wheel up) becomes `ScrollDelta::Lines { y: 1.0 }`, button 5 `y: -1.0`.
///   Touchpads arrive the same way (baseview reads core button events, not XI2 smooth
///   scrolling).
/// - Windows: `WM_MOUSEWHEEL`'s delta is positive when the wheel turns away from the user and
///   becomes `Lines { y: delta / WHEEL_DELTA }` unchanged.
/// - egui-baseview passes `y` through as `MouseWheelUnit::Line` (pixel deltas, macOS only, as
///   `Point`); it flips only `x`, and only on macOS. egui keeps raw events unchanged in
///   `InputState::events`.
fn wheel_event_steps(event: &Event) -> f32 {
    match event {
        Event::MouseWheel { unit, delta, .. } => match unit {
            egui::MouseWheelUnit::Point => delta.y / 50.0,
            _ if delta.y > 0.0 => 1.0,
            _ if delta.y < 0.0 => -1.0,
            _ => 0.0,
        },
        _ => 0.0,
    }
}

/// Wheel notches this frame over all events: positive is up.
fn wheel_steps(ui: &Ui) -> f32 {
    ui.input(|i| i.events.iter().map(wheel_event_steps).sum::<f32>())
        .round()
}

/// Draws one meter column `w` wide inside a track: `fill_rows` lit rows from the bottom (peak
/// meters, green/yellow/red bands) or from the top (`gr` colour), masked into 4-on/2-off
/// segments.
fn meter_column(
    draw: &Draw,
    x: f32,
    y: f32,
    w: f32,
    rows: i32,
    fill_rows: i32,
    gr: Option<Color32>,
) {
    let color_at = |d: i32| -> Option<Color32> {
        if d % 6 >= 4 {
            return None; // segment gap
        }
        match gr {
            Some(c) => (d >= rows - fill_rows).then_some(c),
            None => {
                if d >= fill_rows {
                    None
                } else if (d as f32) < 0.70 * rows as f32 {
                    Some(theme::METER_GREEN)
                } else if (d as f32) < 0.88 * rows as f32 {
                    Some(theme::METER_YELLOW)
                } else {
                    Some(theme::METER_RED)
                }
            }
        }
    };
    // Merge runs of equal colour into rectangles (d = distance from the bottom).
    let mut d = 0;
    while d < rows {
        let Some(c) = color_at(d) else {
            d += 1;
            continue;
        };
        let start = d;
        while d < rows && color_at(d) == Some(c) {
            d += 1;
        }
        let top = y + (rows - d) as f32;
        draw.fill(x, top, w, (d - start) as f32, c);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knob_drag_mapping() {
        // Dragging up raises the value; a full sweep takes 260 / 180 px.
        assert!((knob_drag(0.5, -26.0, KnobSize::Large, false) - 0.6).abs() < 1e-6);
        assert!((knob_drag(0.5, 18.0, KnobSize::Medium, false) - 0.4).abs() < 1e-6);
        assert!((knob_drag(0.5, 18.0, KnobSize::Small, false) - 0.4).abs() < 1e-6);
        assert_eq!(knob_drag(0.0, -260.0, KnobSize::Large, false), 1.0);
        // Shift is fine control.
        assert!((knob_drag(0.5, -10.0, KnobSize::Large, true) - 0.51).abs() < 1e-6);
        // Clamped at both ends.
        assert_eq!(knob_drag(0.9, -500.0, KnobSize::Small, false), 1.0);
        assert_eq!(knob_drag(0.1, 500.0, KnobSize::Small, false), 0.0);
    }

    #[test]
    fn knob_wheel_mapping() {
        assert!((knob_wheel(0.5, 1.0, false) - 0.52).abs() < 1e-6);
        assert!((knob_wheel(0.5, -2.0, false) - 0.46).abs() < 1e-6);
        assert!((knob_wheel(0.5, 1.0, true) - 0.505).abs() < 1e-6);
        assert_eq!(knob_wheel(0.99, 3.0, false), 1.0);
        assert_eq!(knob_wheel(0.01, -3.0, false), 0.0);
    }

    /// Wheel up (content moves down, `delta.y > 0`) turns the knob up (#10).
    #[test]
    fn wheel_up_turns_knobs_up() {
        let wheel = |unit, y: f32| Event::MouseWheel {
            unit,
            delta: vec2(0.0, y),
            phase: egui::TouchPhase::Move,
            source: egui::MouseWheelSource::Unknown,
            modifiers: Modifiers::NONE,
        };
        use egui::MouseWheelUnit::{Line, Page, Point};
        assert_eq!(wheel_event_steps(&wheel(Line, 1.0)), 1.0);
        assert_eq!(wheel_event_steps(&wheel(Line, -1.0)), -1.0);
        // Fractional lines (high-resolution wheels) still count one notch.
        assert_eq!(wheel_event_steps(&wheel(Line, 0.25)), 1.0);
        assert_eq!(wheel_event_steps(&wheel(Page, -1.0)), -1.0);
        assert_eq!(wheel_event_steps(&wheel(Line, 0.0)), 0.0);
        assert_eq!(wheel_event_steps(&wheel(Point, 50.0)), 1.0);
        assert_eq!(wheel_event_steps(&wheel(Point, -100.0)), -2.0);
        assert_eq!(wheel_event_steps(&Event::PointerGone), 0.0);
        // End to end: one notch up raises the value.
        let steps = wheel_event_steps(&wheel(Line, 1.0));
        assert!(knob_wheel(0.5, steps, false) > 0.5);
    }

    /// A host that logs gestures.
    struct LogHost {
        values: Vec<f32>,
        log: Vec<(&'static str, ParamId)>,
        preset: String,
        menus: Vec<(ParamId, i32, i32)>,
        /// Stored display and readout modes.
        modes: (String, String),
    }

    impl ParamHost for LogHost {
        fn display_mode(&self) -> String {
            self.modes.0.clone()
        }
        fn set_display_mode(&mut self, key: &str) {
            key.clone_into(&mut self.modes.0);
        }
        fn readout_mode(&self) -> String {
            self.modes.1.clone()
        }
        fn set_readout_mode(&mut self, key: &str) {
            key.clone_into(&mut self.modes.1);
        }
        fn normalized(&self, id: ParamId) -> f32 {
            self.values[id.index()]
        }
        fn begin_edit(&mut self, id: ParamId) {
            self.log.push(("begin", id));
        }
        fn set_normalized(&mut self, id: ParamId, normalized: f32) {
            self.values[id.index()] = normalized;
        }
        fn end_edit(&mut self, id: ParamId) {
            self.log.push(("end", id));
        }
        fn open_host_menu(&mut self, id: ParamId, x: i32, y: i32) {
            self.menus.push((id, x, y));
        }
        fn target_lufs(&self) -> f32 {
            -4.0
        }
        fn set_target_lufs(&mut self, _lufs: f32) {}
        fn ab_state(&self) -> crate::state::AbState {
            crate::state::AbState::default()
        }
        fn set_ab_state(&mut self, _state: crate::state::AbState) {}
        fn last_preset(&self) -> String {
            self.preset.clone()
        }
        fn set_last_preset(&mut self, name: &str) {
            self.preset = name.to_owned();
        }
        fn zoom(&self) -> f32 {
            1.0
        }
        fn set_zoom(&mut self, _zoom: f32, _width: u32, _height: u32) {}
    }

    struct NoTelemetry;

    impl TelemetrySource for NoTelemetry {
        fn read_meters(&mut self) -> crate::host::MeterReadout {
            crate::host::MeterReadout::default()
        }
        fn drain_history(&mut self, _sink: &mut dyn FnMut(crate::host::HistoryFrame)) {}
        fn new_scope(&mut self) -> Option<&crate::host::ScopeSnapshot> {
            None
        }
        fn sample_rate(&self) -> Option<f32> {
            None
        }
        fn latency_samples(&self) -> Option<u32> {
            None
        }
        fn request_reset_integrated(&mut self) {}
        fn learn_available(&self) -> bool {
            false
        }
        fn request_learn(&mut self, _target_lufs: f32) {}
        fn learn_status(&mut self) -> crate::host::LearnStatus {
            crate::host::LearnStatus::Idle
        }
    }

    /// A knob that disappears while it is dragged (the host switches the clip mode), or whose
    /// window closes, still ends its gesture, once.
    #[test]
    fn interrupted_drags_end_their_gesture() {
        for close in [false, true] {
            let ctx = Context::default();
            let mut editor = EditorUi::new(None);
            editor.setup(&ctx);
            let mut host = LogHost {
                values: ParamId::ALL.map(ParamId::default_normalized).to_vec(),
                log: Vec::new(),
                preset: String::new(),
                menus: Vec::new(),
                modes: Default::default(),
            };
            let mut frame = 0;
            let mut run = |editor: &mut EditorUi, host: &mut LogHost, events: Vec<Event>| {
                frame += 1;
                let input = egui::RawInput {
                    screen_rect: Some(Rect::from_min_size(
                        pos2(0.0, 0.0),
                        vec2(EditorUi::BASE_SIZE.0, EditorUi::BASE_SIZE.1),
                    )),
                    time: Some(f64::from(frame) / 60.0),
                    events,
                    ..Default::default()
                };
                let mut output = ctx.run_ui(input, |ui| editor.ui(ui, host, &mut NoTelemetry));
                output.textures_delta.clear();
            };
            let press = |y: f32, pressed| Event::PointerButton {
                pos: pos2(394.0, y),
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            let at = |y: f32| Event::PointerMoved(pos2(394.0, y));
            run(&mut editor, &mut host, vec![at(598.0)]);
            run(&mut editor, &mut host, vec![at(598.0)]);
            run(&mut editor, &mut host, vec![press(598.0, true)]);
            run(&mut editor, &mut host, vec![at(588.0)]);
            run(&mut editor, &mut host, vec![at(578.0)]);
            run(&mut editor, &mut host, vec![]);
            let shape = ParamId::ClipShape;
            assert_eq!(host.log, [("begin", shape)]);
            if close {
                editor.end_drag(&mut host);
                editor.closed();
            } else {
                host.values[ParamId::ClipMode.index()] = 1.0;
                run(&mut editor, &mut host, vec![]);
                run(&mut editor, &mut host, vec![press(578.0, false)]);
            }
            assert_eq!(host.log, [("begin", shape), ("end", shape)]);
            assert!(!editor.undo.is_open(shape));
            assert!(editor.drag_value.is_none());
        }
    }

    /// The power switch at the top right of each module header (#61) toggles its bypass as
    /// one gesture, with undo. BALANCE is locked unless the clipper and the limiter both run.
    #[test]
    fn module_power_switches_and_balance_lock() {
        let ctx = Context::default();
        let mut editor = EditorUi::new(None);
        editor.setup(&ctx);
        let mut host = LogHost {
            values: ParamId::ALL.map(ParamId::default_normalized).to_vec(),
            log: Vec::new(),
            preset: String::new(),
            menus: Vec::new(),
            modes: Default::default(),
        };
        let mut frame = 0;
        let mut run = |editor: &mut EditorUi, host: &mut LogHost, events: Vec<Event>| {
            frame += 1;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(EditorUi::BASE_SIZE.0, EditorUi::BASE_SIZE.1),
                )),
                time: Some(f64::from(frame) / 60.0),
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| editor.ui(ui, host, &mut NoTelemetry));
            output.textures_delta.clear();
        };
        let left = |pos, pressed| Event::PointerButton {
            pos,
            button: PointerButton::Primary,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let center = |key: &str| {
            ctx.read_response(Id::unique(("rk", key)))
                .unwrap()
                .rect
                .center()
        };
        run(&mut editor, &mut host, vec![]);
        run(&mut editor, &mut host, vec![]);
        for id in ParamId::MODULE_BYPASSES {
            let p = center(id.key());
            // In the title strip, right of the middle of the module.
            assert!((446.0..466.0).contains(&p.y), "{id:?} at {p:?}");
            for want in [1.0, 0.0] {
                run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
                run(&mut editor, &mut host, vec![left(p, true)]);
                run(&mut editor, &mut host, vec![left(p, false)]);
                assert_eq!(host.values[id.index()], want, "{id:?}");
                assert_eq!(host.log, [("begin", id), ("end", id)], "{id:?}");
                host.log.clear();
            }
            run(&mut editor, &mut host, vec![left(p, true)]);
            run(&mut editor, &mut host, vec![left(p, false)]);
            assert_eq!(host.values[id.index()], 1.0, "{id:?}");
            editor.do_undo(&mut host);
            assert_eq!(host.values[id.index()], 0.0, "{id:?} undo");
            host.log.clear();
        }

        // Drag BALANCE up with each module off, then with all on.
        let balance = ParamId::Balance.index();
        for (off, moves) in [
            (Some(ParamId::ClipBypass), false),
            (Some(ParamId::LimBypass), false),
            (Some(ParamId::SatBypass), true),
            (None, true),
        ] {
            if let Some(id) = off {
                host.values[id.index()] = 1.0;
            }
            host.values[balance] = 0.5;
            run(&mut editor, &mut host, vec![]);
            let p = center("balance");
            run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
            run(&mut editor, &mut host, vec![left(p, true)]);
            for dy in [10.0, 20.0, 30.0] {
                run(
                    &mut editor,
                    &mut host,
                    vec![Event::PointerMoved(p - vec2(0.0, dy))],
                );
            }
            run(
                &mut editor,
                &mut host,
                vec![left(p - vec2(0.0, 30.0), false)],
            );
            assert_eq!(host.values[balance] > 0.5, moves, "{off:?}");
            assert_eq!(host.log.is_empty(), !moves, "{off:?}");
            host.log.clear();
            if let Some(id) = off {
                host.values[id.index()] = 0.0;
            }
        }
    }

    /// A right click on a host parameter asks for the host's menu of that parameter (#47), at
    /// the pointer in physical pixels. It never starts a gesture or changes a value, and
    /// controls that are not host parameters ignore it.
    #[test]
    fn right_click_opens_the_host_menu() {
        const SCALE: f32 = 1.25;
        let ctx = Context::default();
        let mut editor = EditorUi::new(None);
        editor.setup(&ctx);
        let mut host = LogHost {
            values: ParamId::ALL.map(ParamId::default_normalized).to_vec(),
            log: Vec::new(),
            preset: String::new(),
            menus: Vec::new(),
            modes: Default::default(),
        };
        // The release knob is locked, but still has a menu.
        host.values[ParamId::AutoRel.index()] = 1.0;
        let mut frame = 0;
        let mut run = |editor: &mut EditorUi, host: &mut LogHost, events: Vec<Event>| {
            frame += 1;
            let mut input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(EditorUi::BASE_SIZE.0, EditorUi::BASE_SIZE.1),
                )),
                time: Some(f64::from(frame) / 60.0),
                events,
                ..Default::default()
            };
            let viewport = input.viewports.entry(egui::ViewportId::ROOT).or_default();
            viewport.native_pixels_per_point = Some(SCALE);
            let mut output = ctx.run_ui(input, |ui| editor.ui(ui, host, &mut NoTelemetry));
            output.textures_delta.clear();
        };
        let button = |pos, button, pressed| Event::PointerButton {
            pos,
            button,
            pressed,
            modifiers: Modifiers::NONE,
        };
        let right = |pos, pressed| button(pos, PointerButton::Secondary, pressed);
        let center = |key: &str| {
            let response = ctx.read_response(Id::unique(("rk", key)))?;
            Some(response.rect.center())
        };
        let mut seen = Vec::new();
        // TRANSPARENT CLIP shows other knobs than the other clip modes.
        for clip_mode in [0.0, 1.0] {
            host.values[ParamId::ClipMode.index()] = clip_mode;
            run(&mut editor, &mut host, vec![]);
            run(&mut editor, &mut host, vec![]);
            let values = host.values.clone();
            for id in ParamId::ALL {
                let key = id.key();
                let choice = if id == ParamId::Oversampling {
                    "os1".to_owned()
                } else {
                    format!("{key}1")
                };
                let Some(p) = center(key).or_else(|| center(&choice)) else {
                    continue;
                };
                seen.push(id);
                run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
                run(&mut editor, &mut host, vec![right(p, true)]);
                assert_eq!(host.menus, [], "{key}: opens on release");
                run(&mut editor, &mut host, vec![right(p, false)]);
                let px = |v: f32| (v * SCALE).round() as i32;
                assert_eq!(host.menus, [(id, px(p.x), px(p.y))], "{key}");
                host.menus.clear();

                // A right drag does nothing at all.
                run(&mut editor, &mut host, vec![right(p, true)]);
                for dy in [10.0, 20.0, 30.0] {
                    let moved = Event::PointerMoved(p - vec2(0.0, dy));
                    run(&mut editor, &mut host, vec![moved]);
                }
                let end = p - vec2(0.0, 30.0);
                run(&mut editor, &mut host, vec![right(end, false)]);
                assert_eq!(host.menus, [], "{key}: drag");
                assert_eq!(host.log, [], "{key}: gesture");
                assert_eq!(host.values, values, "{key}: value");
            }
        }
        // BYPASS has no control in the editor.
        let mut unseen = ParamId::ALL.to_vec();
        unseen.retain(|id| !seen.contains(id));
        assert_eq!(unseen, [ParamId::Bypass]);

        for key in ["undo", "preset", "save", "ab-b", "copy", "learn", "grip"] {
            let p = center(key).unwrap();
            run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
            run(&mut editor, &mut host, vec![right(p, true)]);
            run(&mut editor, &mut host, vec![right(p, false)]);
            assert_eq!(host.menus, [], "{key}");
        }
        assert_eq!(host.log, []);

        // A right click during a drag does not open a menu.
        let p = center(ParamId::Push.key()).unwrap();
        let left = |pos, pressed| button(pos, PointerButton::Primary, pressed);
        run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
        run(&mut editor, &mut host, vec![left(p, true)]);
        let p = p - vec2(0.0, 10.0);
        run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
        run(&mut editor, &mut host, vec![right(p, true)]);
        run(&mut editor, &mut host, vec![right(p, false)]);
        run(&mut editor, &mut host, vec![left(p, false)]);
        assert_eq!(host.menus, []);
        let push = ParamId::Push;
        assert_eq!(host.log, [("begin", push), ("end", push)]);
        host.log.clear();

        // A left click right after a right click is not a double click (which resets).
        for _ in 0..60 {
            run(&mut editor, &mut host, vec![]);
        }
        let p = center(push.key()).unwrap();
        run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
        for event in [
            right(p, true),
            right(p, false),
            left(p, true),
            left(p, false),
        ] {
            run(&mut editor, &mut host, vec![event]);
        }
        assert_eq!(host.log, []);
        host.menus.clear();

        // Nothing behind an open list is reached, not even at its edge.
        let dither = center("dither").unwrap();
        let mut tried = 0;
        for x in (0..60).map(|i| dither.x - 90.0 + 3.0 * i as f32) {
            for y in (0..50).map(|i| dither.y - 150.0 + 3.0 * i as f32) {
                if editor.menu.is_none() {
                    run(&mut editor, &mut host, vec![Event::PointerMoved(dither)]);
                    run(&mut editor, &mut host, vec![left(dither, true)]);
                    run(&mut editor, &mut host, vec![left(dither, false)]);
                    run(&mut editor, &mut host, vec![]);
                    run(&mut editor, &mut host, vec![]);
                    assert!(editor.menu.is_some());
                }
                let p = pos2(x, y);
                if ctx
                    .layer_id_at(p)
                    .is_none_or(|l| l.order != egui::Order::Foreground)
                {
                    continue;
                }
                tried += 1;
                run(&mut editor, &mut host, vec![Event::PointerMoved(p)]);
                run(&mut editor, &mut host, vec![right(p, true)]);
                run(&mut editor, &mut host, vec![right(p, false)]);
                assert_eq!(host.menus, [], "{p:?}");
            }
        }
        assert!(tried > 100, "{tried}");
    }

    /// SAVE asks for a name (#49): typing replaces the suggestion, Enter saves, RENAME renames
    /// the loaded preset, Escape changes nothing, and Space over the scope is only text.
    #[test]
    fn save_box_names_and_renames() {
        let dir = std::env::temp_dir().join(format!("rk-save-box-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ctx = Context::default();
        let mut editor = EditorUi::new(Some(dir.clone()));
        editor.setup(&ctx);
        editor.set_tab(Tab::Scope);
        let mut host = LogHost {
            values: ParamId::ALL.map(ParamId::default_normalized).to_vec(),
            log: Vec::new(),
            preset: String::new(),
            menus: Vec::new(),
            modes: Default::default(),
        };
        let mut frame = 0;
        let mut run = |editor: &mut EditorUi, host: &mut LogHost, events: Vec<Event>| {
            frame += 1;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(EditorUi::BASE_SIZE.0, EditorUi::BASE_SIZE.1),
                )),
                time: Some(f64::from(frame) / 60.0),
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| editor.ui(ui, host, &mut NoTelemetry));
            output.textures_delta.clear();
        };
        let click = |p: Pos2| {
            let button = |pressed| Event::PointerButton {
                pos: p,
                button: egui::PointerButton::Primary,
                pressed,
                modifiers: Modifiers::NONE,
            };
            vec![Event::PointerMoved(p), button(true), button(false)]
        };
        let key = |key| Event::Key {
            key,
            physical_key: None,
            pressed: true,
            repeat: false,
            modifiers: Modifiers::NONE,
        };
        let names = |editor: &EditorUi| -> Vec<String> {
            let user = editor.presets.presets().iter().filter(|p| p.user);
            user.map(|p| p.name.clone()).collect()
        };
        let open = |run: &mut dyn FnMut(&mut EditorUi, &mut LogHost, Vec<Event>),
                    editor: &mut EditorUi,
                    host: &mut LogHost| {
            run(editor, host, vec![]);
            let save = editor.save_anchor.unwrap().center();
            run(editor, host, click(save));
            run(editor, host, vec![]);
            // The pointer rests over the scope, where Space means FREEZE.
            run(editor, host, vec![Event::PointerMoved(pos2(300.0, 300.0))]);
            assert!(editor.save_box.is_some());
        };

        open(&mut run, &mut editor, &mut host);
        assert_eq!(editor.save_box.as_ref().unwrap().text, "User 1");
        run(&mut editor, &mut host, vec![Event::Text("Głośny".into())]);
        run(
            &mut editor,
            &mut host,
            vec![key(Key::Space), Event::Text(" ".into())],
        );
        run(&mut editor, &mut host, vec![Event::Text("mix".into())]);
        assert!(!editor.scope_view.frozen);
        run(&mut editor, &mut host, vec![key(Key::Enter)]);
        assert!(editor.save_box.is_none());
        assert_eq!(names(&editor), ["Glosny mix"]);
        assert_eq!(host.preset, "Glosny mix");

        // Escape: nothing changes.
        open(&mut run, &mut editor, &mut host);
        run(&mut editor, &mut host, vec![Event::Text("X".into())]);
        run(&mut editor, &mut host, vec![key(Key::Escape)]);
        assert!(editor.save_box.is_none());
        assert_eq!(names(&editor), ["Glosny mix"]);

        // Tab to CANCEL and Enter: a click on CANCEL, not a save.
        open(&mut run, &mut editor, &mut host);
        let file = |editor: &EditorUi| {
            let entry = std::fs::read_dir(editor.presets.dir().unwrap())
                .unwrap()
                .next();
            std::fs::read(entry.unwrap().unwrap().path()).unwrap()
        };
        let before = file(&editor);
        host.values[ParamId::Push.index()] = 0.9;
        for k in [Key::Tab, Key::Tab, Key::Enter] {
            run(&mut editor, &mut host, vec![key(k)]);
            run(&mut editor, &mut host, vec![]);
        }
        assert!(editor.save_box.is_none());
        assert_eq!(file(&editor), before);

        // RENAME, the second button.
        open(&mut run, &mut editor, &mut host);
        assert_eq!(editor.save_box.as_ref().unwrap().text, "Glosny mix");
        run(&mut editor, &mut host, vec![Event::Text("Club".into())]);
        run(&mut editor, &mut host, vec![]);
        let rename = ctx
            .read_response(Id::unique(("rk", "save-rename")))
            .unwrap()
            .rect
            .center();
        run(&mut editor, &mut host, click(rename));
        run(&mut editor, &mut host, vec![]);
        assert_eq!(names(&editor), ["Club"]);
        assert_eq!(host.preset, "Club");
        assert!(host.log.is_empty());
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn knob_drag_moves_the_displayed_value() {
        // Push: 0–24 dB linear; dragging the large knob up by 26 px adds 2.4 dB.
        let start = ParamId::Push.normalize(14.0);
        let next = knob_drag(start, -26.0, KnobSize::Large, false);
        assert_eq!(ParamId::Push.format(start), "+14.0 dB");
        assert_eq!(ParamId::Push.format(next), "+16.4 dB");
        // A new instance starts at 0 dB (#55).
        assert_eq!(
            ParamId::Push.format(ParamId::Push.default_normalized()),
            "0.0 dB"
        );
        // Release is skewed: the knob centre shows the geometric mean.
        assert_eq!(ParamId::LimRel.format(0.5), "71 ms");
    }

    /// The big readout flashes when it reaches the target, then stays red, and re-arms only
    /// once the loudness has dropped clearly below the target (#60).
    #[test]
    fn target_alarm_flashes_then_holds_then_rearms() {
        let mut alarm = TargetAlarm::default();
        alarm.update(-9.0, -6.0, 0.0);
        assert!(!alarm.red(0.0));
        alarm.update(f32::NEG_INFINITY, -6.0, 0.5);
        assert!(!alarm.red(0.5));
        alarm.update(-5.9, -6.0, 1.0);
        // Flashing: on, off, on at 4 Hz.
        assert!(alarm.red(1.0));
        assert!(!alarm.red(1.2));
        assert!(alarm.red(1.3));
        // Then steady.
        for t in [2.5, 2.6, 2.7, 3.0] {
            assert!(alarm.red(t), "{t}");
        }
        // Hovering just under the target keeps it, without a new flash.
        alarm.update(-6.3, -6.0, 3.0);
        assert!(alarm.red(3.0));
        // Clearly below: off, and the next time it flashes again.
        alarm.update(-6.6, -6.0, 4.0);
        assert!(!alarm.red(4.0));
        alarm.update(-6.0, -6.0, 5.0);
        assert!(alarm.red(5.0));
        assert!(!alarm.red(5.2));
        // NaN never fires it.
        let mut quiet = TargetAlarm::default();
        quiet.update(f32::NAN, -6.0, 0.0);
        assert!(!quiet.red(0.0));
    }

    /// The display's dropdown switches WAVEFORM and SCOPE; the readout's switches what the big
    /// number shows (#60).
    #[test]
    fn display_and_readout_dropdowns() {
        let ctx = Context::default();
        let mut editor = EditorUi::new(None);
        editor.setup(&ctx);
        let mut host = LogHost {
            values: ParamId::ALL.map(ParamId::default_normalized).to_vec(),
            log: Vec::new(),
            preset: String::new(),
            menus: Vec::new(),
            modes: Default::default(),
        };
        let mut frame = 0;
        let mut run = |editor: &mut EditorUi, host: &mut LogHost, events: Vec<Event>| {
            frame += 1;
            let input = egui::RawInput {
                screen_rect: Some(Rect::from_min_size(
                    pos2(0.0, 0.0),
                    vec2(EditorUi::BASE_SIZE.0, EditorUi::BASE_SIZE.1),
                )),
                time: Some(f64::from(frame) / 60.0),
                events,
                ..Default::default()
            };
            let mut output = ctx.run_ui(input, |ui| editor.ui(ui, host, &mut NoTelemetry));
            output.textures_delta.clear();
        };
        let click = |p: Pos2| {
            vec![
                Event::PointerMoved(p),
                Event::PointerButton {
                    pos: p,
                    button: PointerButton::Primary,
                    pressed: true,
                    modifiers: Modifiers::NONE,
                },
                Event::PointerButton {
                    pos: p,
                    button: PointerButton::Primary,
                    pressed: false,
                    modifiers: Modifiers::NONE,
                },
            ]
        };
        let center = |key: &str| {
            ctx.read_response(Id::unique(("rk", key)))
                .unwrap()
                .rect
                .center()
        };
        let item = |i: usize| {
            ctx.read_response(Id::unique(("rk-menu-item", i)))
                .unwrap()
                .rect
                .center()
        };
        run(&mut editor, &mut host, vec![]);
        run(&mut editor, &mut host, vec![]);
        assert_eq!(editor.tab, Tab::Waveform);
        assert_eq!(editor.readout, Readout::ShortTerm);
        run(&mut editor, &mut host, click(center("display-mode")));
        run(&mut editor, &mut host, vec![]);
        assert_eq!(editor.menu, Some(Menu::Display));
        run(&mut editor, &mut host, click(item(1)));
        run(&mut editor, &mut host, vec![]);
        assert_eq!(editor.tab, Tab::Scope);
        assert_eq!(editor.menu, None);
        run(&mut editor, &mut host, click(center("readout")));
        run(&mut editor, &mut host, vec![]);
        assert_eq!(editor.menu, Some(Menu::Readout));
        run(&mut editor, &mut host, click(item(1)));
        run(&mut editor, &mut host, vec![]);
        assert_eq!(editor.readout, Readout::Integrated);
        assert!(host.log.is_empty());
        // Stored in the plugin state; a new editor (window reopened) opens on them.
        assert_eq!(host.modes, ("scope".to_owned(), "integrated".to_owned()));
        let mut reopened = EditorUi::new(None);
        run(&mut reopened, &mut host, vec![]);
        assert_eq!(reopened.tab, Tab::Scope);
        assert_eq!(reopened.readout, Readout::Integrated);
    }
}
