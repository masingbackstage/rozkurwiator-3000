//! The nice-plug-egui window around [`EditorUi`].
//!
//! [`PluginHost`] maps the editor's [`ParamHost`] calls to `ParamSetter` gestures and to the
//! persisted fields of [`RkParams`]. The window size follows the persisted zoom: the editor
//! sends a resize on its first frame, because `Plugin::editor` runs before the host restores
//! the state.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use nice_plug::context::gui::GuiContext;
use nice_plug::editor::dpi::LogicalSize;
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
            ParamId::SatOn => {
                let $p = &params.sat_on;
                $body
            }
            ParamId::SatAmt => {
                let $p = &params.sat_amt;
                $body
            }
            ParamId::SatTilt => {
                let $p = &params.sat_tilt;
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
            ParamId::SatSide => {
                let $p = &params.sat_side;
                $body
            }
            ParamId::Ms => {
                let $p = &params.ms;
                $body
            }
            ParamId::ClipOn => {
                let $p = &params.clip_on;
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
            ParamId::LimOn => {
                let $p = &params.lim_on;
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
            ParamId::MatchedBypass => {
                let $p = &params.matched_bypass;
                $body
            }
            ParamId::Bypass => {
                let $p = &params.bypass;
                $body
            }
        }
    }};
}

/// Editor window state at the default zoom. The persisted zoom is applied on the first frame.
pub fn default_state() -> Arc<EguiEditorState> {
    let (w, h) = EditorUi::BASE_SIZE;
    EguiEditorState::from_size(LogicalSize::new(f64::from(w), f64::from(h)), 1.0)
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

    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut Frame) {
        let Some(gui) = &self.gui else { return };
        let mut host = PluginHost {
            params: &self.params,
            setter: gui.param_setter(),
        };
        self.ui.ui(ui, &mut host, &mut self.telemetry);
    }

    fn editor_closed(&mut self) {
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
        match self.params.last_preset.read() {
            Ok(name) => name.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    fn set_last_preset(&mut self, name: &str) {
        match self.params.last_preset.write() {
            Ok(mut current) => name.clone_into(&mut current),
            Err(poisoned) => name.clone_into(&mut poisoned.into_inner()),
        }
    }

    fn zoom(&self) -> f32 {
        self.params.zoom.load(Ordering::Relaxed)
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

#[cfg(test)]
mod tests {
    use super::*;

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
