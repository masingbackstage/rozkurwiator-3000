//! Editor for Rozkurwiator 3000. Placeholder until milestone M6.
//!
//! Planned design (PLAN.md §7, approved mockup in `design/ui-mockup.html`):
//!
//! - `nice-plug-egui` 0.6 with egui 0.37 pinned. This crate stays framework-facing so the
//!   `dsp` crate never depends on a GUI or plugin framework.
//! - Pixel-art look: knobs, meters, history, scope and transfer curve are drawn into small
//!   RGBA buffers at art resolution (one art pixel = 2 screen pixels at 100% zoom) and shown
//!   as nearest-neighbour textures. Square corners, flat colours, segmented meters.
//! - Text uses the Silkscreen pixel font (OFL-1.1) at multiples of 8 px. If egui cannot
//!   render it crisply, a software-rendered GUI is the fallback.
//! - Hint line at the bottom shows the help text of the hovered control.
//! - Undo/redo: begin/end gestures record `{id, before, after}`, merging consecutive tweaks;
//!   preset loads and A/B switches record one snapshot.
//! - Presets: factory presets compiled in, user presets as JSON in the user data dir, loaded
//!   through `ParamSetter` gestures.
//! - Resizable window with a zoom factor persisted by the plugin.
//! - Meter data arrives from the audio thread as atomics (max since last read), an `rtrb`
//!   ring of history frames and `triple_buffer` scope snapshots. The transfer curve is
//!   computed here from parameters using the `dsp` functions. The GUI never locks anything
//!   the audio thread touches.

#![warn(missing_docs)]
