//! Pixel-art editor for Rozkurwiator 3000 (milestone M6).
//!
//! The approved design is `design/ui-mockup.html`; this crate reproduces it in egui 0.37.
//! It has no plugin-framework dependency: the plugin implements [`ParamHost`] (parameter
//! gestures and persisted state) and [`TelemetrySource`] (meters from the audio thread) and
//! calls [`EditorUi::ui`] from its nice-plug-egui window.
//!
//! - Flat parts (panels, buttons, meters) are egui rectangles snapped to whole pixels, text is
//!   the embedded Silkscreen pixel font at multiples of 8 px.
//! - Knobs, the WAVEFORM / SCOPE display, the modules' curve windows and the PUSH flames are
//!   drawn into art-resolution pixel buffers (one art pixel = 2 mockup pixels) and shown as
//!   nearest-neighbour textures. Knob textures are only redrawn when their value changes.
//! - The window zooms in discrete steps ([`theme::ZOOM_STEPS`]); integer steps stay crisp.
//! - Undo/redo ([`undo`]), presets ([`presets`]) and A/B slots ([`state`]) are plain data
//!   structures with unit tests.

#![warn(missing_docs)]

pub mod curve;
pub mod display;
mod editor;
pub mod fire;
pub mod fonts;
pub mod host;
pub mod pixel;
pub mod presets;
pub mod spec;
pub mod state;
pub mod theme;
pub mod undo;

pub use editor::{EditorUi, Readout};
pub use host::{
    HistoryFrame, LearnStatus, MeterReadout, NO_VALUE, ParamHost, SCOPE_CAPACITY,
    SCOPE_PRE_SECONDS, SCOPE_SECONDS, ScopeSnapshot, ScopeTriggerMode, TelemetrySource,
};
pub use spec::{PARAM_COUNT, ParamId};
pub use state::{AbSlot, AbState, ParamSnapshot, Snapshot};

/// Re-export so the plugin uses the same egui version.
pub use egui;
