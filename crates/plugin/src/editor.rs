//! The nice-plug-egui window around [`EditorUi`].
//!
//! [`PluginHost`] maps the editor's [`ParamHost`] calls to `ParamSetter` gestures and to the
//! persisted fields of [`RkParams`]. The window size follows the persisted zoom: the editor
//! sends a resize on its first frame, because `Plugin::editor` runs before the host restores
//! the state. If the host keeps the window smaller, the editor scales down to fit
//! ([`rozkurwiator_ui::theme::window_zoom`]).
//!
//! Display scaling (#19): hosts ask for the window size before the window exists, and
//! nice-plug-egui 0.6.0 answers with the logical size × 1.0 until baseview reports the real
//! scale (the scale a host passes through VST3 `setContentScaleFactor` / CLAP `set_scale`
//! reaches baseview, but not `EguiEditor::size`). On Windows at 150 % the host then made a
//! 1100 × 710 *physical* window while baseview drew 1650 × 1065, cropped to two thirds. So on
//! Windows the initial size is given in physical pixels at the system DPI, read before the
//! window is created; once the window has opened, nice-plug-egui keeps the size baseview
//! reports.
//!
//! That guess can still be wrong (a host on a monitor with another scale, or one that ignores
//! resizes), and then egui still sees the whole child window although the host's window
//! clips it. So on Windows every frame reads the host window's client area that the editor
//! window can be seen in ([`parent_visible_size`]) and the editor fits that. This only reads
//! window sizes: resizing baseview's window to the parent (`SetWindowPos`) would also work, but
//! baseview and nice-plug-egui would take it as a size the user chose and persist it, and a
//! host that later grows its window would find the editor stuck at the smaller size.

use std::sync::atomic::Ordering;
use std::sync::{Arc, RwLock};

use nice_plug::context::gui::GuiContext;
use nice_plug::editor::dpi::{LogicalSize, PhysicalSize, Size};
use nice_plug::prelude::*;
use nice_plug_egui::{
    EguiEditor, EguiEditorState, EguiNiceSettings, Frame, NiceEguiApp, RepaintNotifier,
    baseview::HandlerError, create_egui_editor,
};
use rozkurwiator_ui::{AbState, EditorUi, ParamHost, ParamId, egui, presets};

use crate::params::{EditorSize, RkParams};
use crate::telemetry::GuiTelemetry;

/// Runs `$body` with `$p` bound to the [`RkParams`] field of `$id`.
macro_rules! with_param {
    ($params:expr, $id:expr, |$p:ident| $body:expr) => {{
        let params: &RkParams = $params;
        match $id {
            ParamId::Push => {
                let $p = &params.push;
                $body
            }
            ParamId::Ceiling => {
                let $p = &params.ceiling;
                $body
            }
            ParamId::OutTrim => {
                let $p = &params.out_trim;
                $body
            }
            ParamId::Balance => {
                let $p = &params.balance;
                $body
            }
            ParamId::SatAmt => {
                let $p = &params.sat_amt;
                $body
            }
            ParamId::SatChar => {
                let $p = &params.sat_char;
                $body
            }
            ParamId::SatMix => {
                let $p = &params.sat_mix;
                $body
            }
            ParamId::SatFreq => {
                let $p = &params.sat_freq;
                $body
            }
            ParamId::ClipMode => {
                let $p = &params.clip_mode;
                $body
            }
            ParamId::ClipShape => {
                let $p = &params.clip_shape;
                $body
            }
            ParamId::ClipDetail => {
                let $p = &params.clip_detail;
                $body
            }
            ParamId::ClipSym => {
                let $p = &params.clip_sym;
                $body
            }
            ParamId::ClipSpeed => {
                let $p = &params.clip_speed;
                $body
            }
            ParamId::Attack => {
                let $p = &params.attack;
                $body
            }
            ParamId::LimLook => {
                let $p = &params.lim_look;
                $body
            }
            ParamId::LimRel => {
                let $p = &params.lim_rel;
                $body
            }
            ParamId::AutoRel => {
                let $p = &params.auto_rel;
                $body
            }
            ParamId::LimLink => {
                let $p = &params.lim_link;
                $body
            }
            ParamId::TruePeak => {
                let $p = &params.true_peak;
                $body
            }
            ParamId::Oversampling => {
                let $p = &params.oversampling;
                $body
            }
            ParamId::Offline16 => {
                let $p = &params.offline16;
                $body
            }
            ParamId::Dither => {
                let $p = &params.dither;
                $body
            }
            ParamId::Delta => {
                let $p = &params.delta;
                $body
            }
            ParamId::DeltaSolo => {
                let $p = &params.delta_solo;
                $body
            }
            ParamId::Compare => {
                let $p = &params.compare;
                $body
            }
            ParamId::Bypass => {
                let $p = &params.bypass;
                $body
            }
            ParamId::SatBypass => {
                let $p = &params.sat_bypass;
                $body
            }
            ParamId::ClipBypass => {
                let $p = &params.clip_bypass;
                $body
            }
            ParamId::LimBypass => {
                let $p = &params.lim_bypass;
                $body
            }
        }
    }};
}

/// Editor window state at the default zoom. The persisted zoom is applied on the first frame.
pub fn default_state() -> Arc<EguiEditorState> {
    EguiEditorState::from_size(initial_size(system_scale_factor()), 1.0)
}

/// The editor's base size: logical without a known display scale, else physical pixels at
/// `scale` (see the module docs).
fn initial_size(scale: Option<f64>) -> Size {
    let (w, h) = EditorUi::BASE_SIZE;
    let (w, h) = (f64::from(w), f64::from(h));
    match scale {
        Some(s) if s.is_finite() && s > 0.0 && (s - 1.0).abs() > 1e-3 => {
            PhysicalSize::new((w * s).round() as u32, (h * s).round() as u32).into()
        }
        _ => LogicalSize::new(w, h).into(),
    }
}

/// The system display scale (DPI / 96) as seen by the calling thread. In a host that is not
/// DPI aware this is 1.0, which matches baseview drawing at 96 DPI there.
#[cfg(windows)]
fn system_scale_factor() -> Option<f64> {
    use std::ffi::c_void;
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetDC(hwnd: *mut c_void) -> *mut c_void;
        fn ReleaseDC(hwnd: *mut c_void, hdc: *mut c_void) -> i32;
    }
    #[link(name = "gdi32")]
    unsafe extern "system" {
        fn GetDeviceCaps(hdc: *mut c_void, index: i32) -> i32;
    }
    const LOGPIXELSX: i32 = 88;
    // SAFETY: the screen DC (null window) is valid until released; it is released once.
    let dpi = unsafe {
        let dc = GetDC(std::ptr::null_mut());
        if dc.is_null() {
            return None;
        }
        let dpi = GetDeviceCaps(dc, LOGPIXELSX);
        ReleaseDC(std::ptr::null_mut(), dc);
        dpi
    };
    (dpi > 0).then(|| f64::from(dpi) / 96.0)
}

/// Other systems: baseview's scale before the window opens is fine (X11) or the size is
/// logical anyway (macOS).
#[cfg(not(windows))]
fn system_scale_factor() -> Option<f64> {
    None
}

/// The part of the host's window the editor window can be seen in: the parent's client area
/// right and below the editor window's origin, in physical pixels. Polled every frame, which is
/// three cheap user32 calls.
///
/// Both sizes are in the pixels of this thread's DPI context, which is also what baseview sizes
/// the editor window in, so the editor converts them with its own scale; the parent's DPI
/// (`GetDpiForWindow`) is not needed, and would be wrong where it differs from the scale
/// baseview draws at.
#[cfg(windows)]
fn parent_visible_size(frame: &Frame) -> Option<(f32, f32)> {
    use raw_window_handle::{HasWindowHandle, RawWindowHandle};
    use std::ffi::c_void;

    #[repr(C)]
    #[derive(Default)]
    struct Rect {
        left: i32,
        top: i32,
        right: i32,
        bottom: i32,
    }
    #[repr(C)]
    #[derive(Default)]
    struct Point {
        x: i32,
        y: i32,
    }
    #[link(name = "user32")]
    unsafe extern "system" {
        fn GetParent(hwnd: *mut c_void) -> *mut c_void;
        fn GetClientRect(hwnd: *mut c_void, rect: *mut Rect) -> i32;
        fn MapWindowPoints(from: *mut c_void, to: *mut c_void, points: *mut Point, n: u32) -> i32;
    }

    let handle = frame.baseview_window().window_handle().ok()?;
    let RawWindowHandle::Win32(win32) = handle.as_raw() else {
        return None;
    };
    let child = win32.hwnd.get() as *mut c_void;
    let mut client = Rect::default();
    let mut origin = Point::default();
    // SAFETY: `child` is baseview's live window, and the parent of a live child window is
    // alive too. The out pointers are valid for the calls.
    unsafe {
        // No parent: a standalone window, nothing clips it.
        let parent = GetParent(child);
        if parent.is_null() || GetClientRect(parent, &raw mut client) == 0 {
            return None;
        }
        // The editor window's origin in the parent's client coordinates. It is usually 0, 0,
        // which is also what is left in `origin` if the call fails.
        MapWindowPoints(child, parent, &raw mut origin, 1);
    }
    let width = client.right - client.left.max(origin.x);
    let height = client.bottom - client.top.max(origin.y);
    (width > 0 && height > 0).then_some((width as f32, height as f32))
}

/// Other systems: the editor window is not known to be clipped (X11 hosts size the parent from
/// the editor; on macOS sizes are logical).
#[cfg(not(windows))]
fn parent_visible_size(_frame: &Frame) -> Option<(f32, f32)> {
    None
}

/// Creates the editor. `telemetry` is the GUI end of the bridge.
pub fn create(
    params: Arc<RkParams>,
    state: Arc<EguiEditorState>,
    telemetry: GuiTelemetry,
) -> Option<EguiEditor<EditorApp>> {
    let app = EditorApp {
        params,
        ui: EditorUi::new(presets::default_user_dir()),
        telemetry,
        gui: None,
    };
    let settings = EguiNiceSettings::new().with_tile("Rozkurwiator 3000");
    create_egui_editor(state, RepaintNotifier::new(), settings, app)
}

/// The nice-plug-egui app: editor state that survives closing the window.
pub struct EditorApp {
    params: Arc<RkParams>,
    ui: EditorUi,
    telemetry: GuiTelemetry,
    gui: Option<GuiContext>,
}

impl NiceEguiApp for EditorApp {
    fn build(
        &mut self,
        egui_ctx: egui::Context,
        nice_gui_ctx: GuiContext,
        _frame: &mut Frame,
    ) -> Result<(), HandlerError> {
        self.ui.setup(&egui_ctx);
        self.gui = Some(nice_gui_ctx);
        Ok(())
    }

    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut Frame) {
        let Some(gui) = &self.gui else { return };
        self.ui.set_parent_size(parent_visible_size(frame));
        let mut host = PluginHost {
            params: &self.params,
            setter: gui.param_setter(),
        };
        self.ui.ui(ui, &mut host, &mut self.telemetry);
    }

    fn editor_closed(&mut self) {
        if let Some(gui) = &self.gui {
            self.ui.end_drag(&mut PluginHost {
                params: &self.params,
                setter: gui.param_setter(),
            });
        }
        self.ui.closed();
    }
}

/// [`ParamHost`] on top of nice-plug. GUI thread only.
struct PluginHost<'a> {
    params: &'a RkParams,
    setter: ParamSetter<'a>,
}

impl ParamHost for PluginHost<'_> {
    fn normalized(&self, id: ParamId) -> f32 {
        with_param!(self.params, id, |p| p.unmodulated_normalized_value())
    }

    fn begin_edit(&mut self, id: ParamId) {
        with_param!(self.params, id, |p| self.setter.begin_set_parameter(p));
    }

    fn set_normalized(&mut self, id: ParamId, normalized: f32) {
        with_param!(self.params, id, |p| self
            .setter
            .set_parameter_normalized(p, normalized));
    }

    fn end_edit(&mut self, id: ParamId) {
        with_param!(self.params, id, |p| self.setter.end_set_parameter(p));
    }

    fn open_host_menu(&mut self, id: ParamId, x: i32, y: i32) {
        with_param!(self.params, id, |p| self.setter.open_context_menu(p, x, y));
    }

    fn target_lufs(&self) -> f32 {
        self.params.target_lufs.load(Ordering::Relaxed)
    }

    fn set_target_lufs(&mut self, lufs: f32) {
        self.params.target_lufs.store(lufs, Ordering::Relaxed);
    }

    fn ab_state(&self) -> AbState {
        match self.params.ab.read() {
            Ok(ab) => ab.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn set_ab_state(&mut self, state: AbState) {
        match self.params.ab.write() {
            Ok(mut ab) => *ab = state,
            Err(poisoned) => *poisoned.into_inner() = state,
        }
    }

    fn last_preset(&self) -> String {
        read_string(&self.params.last_preset)
    }

    fn set_last_preset(&mut self, name: &str) {
        write_string(&self.params.last_preset, name);
    }

    fn zoom(&self) -> f32 {
        self.params.zoom.load(Ordering::Relaxed)
    }

    fn display_mode(&self) -> String {
        read_string(&self.params.display_mode)
    }

    fn set_display_mode(&mut self, key: &str) {
        write_string(&self.params.display_mode, key);
    }

    fn readout_mode(&self) -> String {
        read_string(&self.params.readout_mode)
    }

    fn set_readout_mode(&mut self, key: &str) {
        write_string(&self.params.readout_mode, key);
    }

    fn set_zoom(&mut self, zoom: f32, width: u32, height: u32) {
        self.params.zoom.store(zoom, Ordering::Relaxed);
        let size = Some(EditorSize { width, height });
        match self.params.editor_size.write() {
            Ok(mut current) => *current = size,
            Err(poisoned) => *poisoned.into_inner() = size,
        }
    }
}

/// Reads a persisted string, also from a poisoned lock.
fn read_string(lock: &RwLock<String>) -> String {
    match lock.read() {
        Ok(s) => s.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    }
}

/// Writes a persisted string, also into a poisoned lock.
fn write_string(lock: &RwLock<String>, value: &str) {
    match lock.write() {
        Ok(mut s) => value.clone_into(&mut s),
        Err(poisoned) => value.clone_into(&mut poisoned.into_inner()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// #19: with a known display scale the size before the window exists is in physical
    /// pixels, so the host makes the window big enough for baseview's drawing.
    #[test]
    fn initial_size_follows_the_display_scale() {
        let logical = initial_size(None);
        assert_eq!(
            logical.to_physical::<u32>(1.0),
            PhysicalSize::new(1100, 710)
        );
        assert_eq!(initial_size(Some(1.0)), logical);
        assert_eq!(initial_size(Some(f64::NAN)), logical);
        let scaled = initial_size(Some(1.5));
        assert_eq!(scaled, Size::Physical(PhysicalSize::new(1650, 1065)));
        // nice-plug-egui's size() before the first resize: scale 1.0 on the stored size.
        assert_eq!(
            scaled.to_logical::<f32>(1.0).to_physical::<u32>(1.0),
            PhysicalSize::new(1650, 1065)
        );
        assert_eq!(
            initial_size(Some(1.25)).to_physical::<u32>(1.0),
            PhysicalSize::new(1375, 888)
        );
    }

    /// The editor's parameter table must match the host parameters exactly.
    #[test]
    fn ui_spec_matches_params() {
        let params = RkParams::default();
        let map = params.param_map();
        let keys: Vec<&str> = map.iter().map(|(k, _, _)| k.as_str()).collect();
        let ui_keys: Vec<&str> = ParamId::ALL.iter().map(|id| id.key()).collect();
        assert_eq!(keys, ui_keys);

        for (id, (_, ptr, _)) in ParamId::ALL.into_iter().zip(&map) {
            let default = with_param!(&params, id, |p| p.default_normalized_value());
            assert!(
                (id.default_normalized() - default).abs() < 1e-6,
                "{id:?} default: ui {} vs plugin {default}",
                id.default_normalized()
            );
            for i in 0..=20 {
                let n = i as f32 / 20.0;
                let ui_plain = id.unnormalize(n);
                // SAFETY: `ptr` points into `params`, which outlives this loop.
                let (stepped, plain) =
                    unsafe { (ptr.step_count().is_some(), ptr.preview_plain(n)) };
                // FREQ is in octaves for the host and in Hz in the editor and the presets.
                let plain = if id == ParamId::SatFreq {
                    rozkurwiator_dsp::params::sat_freq_from_octaves(plain)
                } else {
                    plain
                };
                if !stepped {
                    assert!(
                        (ui_plain - plain).abs() <= 1e-3 * plain.abs().max(1.0),
                        "{id:?} at {n}: ui {ui_plain} vs plugin {plain}"
                    );
                }
                // Steps (bools, enums) snap to the nearest choice on both sides.
                let back = with_param!(&params, id, |p| p.preview_normalized(p.preview_plain(n)));
                assert!(
                    (id.normalize(ui_plain) - back).abs() < 1e-4,
                    "{id:?} normalize at {n}"
                );
            }
        }
    }

    #[test]
    fn ab_types_are_shared() {
        // The plugin persists the ui crate's `AbState`, so the editor reads it back unchanged.
        let p = RkParams::default();
        let mut state = AbState::default();
        state.copy_to_other(rozkurwiator_ui::ParamSnapshot::from([(
            "push".into(),
            0.25,
        )]));
        *p.ab.write().unwrap() = state.clone();
        let q = RkParams::default();
        q.deserialize_fields(&p.serialize_fields());
        assert_eq!(*q.ab.read().unwrap(), state);
    }
}
