//! Colours and sizes from `design/ui-mockup.html` (`:root` CSS variables and rules).

use egui::Color32;

const fn hex(rgb: u32) -> Color32 {
    Color32::from_rgb((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8)
}

/// Window background (`--bg`).
pub const BG: Color32 = hex(0x1b1b1b);
/// Panel background (`--panel`).
pub const PANEL: Color32 = hex(0x272727);
/// Title bar, tab bar, module headers and hint line (`--strip`).
pub const STRIP: Color32 = hex(0x323232);
/// Canvas and meter wells (`--well`).
pub const WELL: Color32 = hex(0x161616);
/// Outlines (`--edge`).
pub const EDGE: Color32 = hex(0x0c0c0c);
/// Main text (`--text`).
pub const TEXT: Color32 = hex(0xcfcfcf);
/// Labels (`--dim`).
pub const DIM: Color32 = hex(0x858585);
/// Disabled text (`--faint`).
pub const FAINT: Color32 = hex(0x555555);
/// Saturation accent (`--sat`).
pub const SAT: Color32 = hex(0xffb02e);
/// Clipper accent, also used for "over" states (`--clip`).
pub const CLIP: Color32 = hex(0xff5a3c);
/// Limiter and ceiling accent (`--lim`).
pub const LIM: Color32 = hex(0x4cc3ff);
/// Loudness readouts and Learn (`--loud`).
pub const LOUD: Color32 = hex(0x7ee07e);
/// Delta listening (`--delta`).
pub const DELTA: Color32 = hex(0xffe14d);
/// Neutral accent for toggles and the selected segment (`--neutral`).
pub const NEUTRAL: Color32 = hex(0xd6d6d6);

/// Button face.
pub const BTN: Color32 = hex(0x3a3a3a);
/// Button face under the pointer.
pub const BTN_HOVER: Color32 = hex(0x454545);
/// Disabled button face.
pub const BTN_DISABLED: Color32 = hex(0x2c2c2c);
/// Text on a lit button.
pub const BTN_ON_TEXT: Color32 = hex(0x111111);
/// Dropdown face.
pub const SELECT: Color32 = hex(0x1f1f1f);
/// Dropdown arrow.
pub const SELECT_ARROW: Color32 = hex(0xaaaaaa);
/// Selected tab.
pub const TAB_ON: Color32 = hex(0x4a4a4a);
/// Bright text: logo, selected tab, hint name, module names.
pub const BRIGHT: Color32 = hex(0xe6e6e6);
/// Module names.
pub const MODULE_NAME: Color32 = hex(0xe0e0e0);
/// White (hint name, hovered knob label, peak hold).
pub const WHITE: Color32 = hex(0xffffff);
/// Resize grip dots.
pub const GRIP: Color32 = hex(0x777777);

/// Meter gradient: green, yellow and red bands.
pub const METER_GREEN: Color32 = hex(0x4fbf4f);
/// Yellow band of the peak meters.
pub const METER_YELLOW: Color32 = hex(0xe6d84a);
/// Red band of the peak meters.
pub const METER_RED: Color32 = hex(0xff5a3c);

/// Knob track (unlit part of the ring).
pub const KNOB_TRACK: Color32 = hex(0x484848);
/// Knob pointer.
pub const KNOB_POINTER: Color32 = hex(0xebebeb);

/// Canvas: label text.
pub const CV_LABEL: Color32 = hex(0x9a9a9a);
/// Canvas: pushed input peak in the history (what the clipper removed shows in this colour).
pub const CV_HIST_IN: Color32 = hex(0x7a2a1c);
/// Canvas: output peak in the history.
pub const CV_HIST_OUT: Color32 = hex(0xbfc6cc);
/// Canvas: separator under the gain-reduction lanes.
pub const CV_LANE_SEP: Color32 = hex(0x2a2a2a);
/// Canvas: scope input waveform.
pub const CV_SCOPE_IN: Color32 = hex(0x5a5f66);
/// Canvas: scope output waveform.
pub const CV_SCOPE_OUT: Color32 = hex(0xf0f0f0);
/// Canvas: scope zero line.
pub const CV_ZERO: Color32 = hex(0x2e2e2e);
/// Canvas: curve grid.
pub const CV_GRID: Color32 = hex(0x262626);
/// Canvas: curve axes.
pub const CV_AXIS: Color32 = hex(0x3a3a3a);
/// Canvas: curve identity line.
pub const CV_IDENTITY: Color32 = hex(0x444444);

/// One art pixel in mockup pixels (`const U = 2`).
pub const U: f32 = 2.0;

/// Base editor size in mockup pixels at 100% zoom.
pub const BASE_WIDTH: f32 = 1100.0;
/// Base editor height in mockup pixels at 100% zoom.
pub const BASE_HEIGHT: f32 = 710.0;

/// Discrete zoom steps offered by the resize grip. Integer steps keep every pixel crisp.
pub const ZOOM_STEPS: [f32; 3] = [1.0, 1.5, 2.0];

/// Snaps `zoom` to the nearest entry of [`ZOOM_STEPS`].
pub fn snap_zoom(zoom: f32) -> f32 {
    let mut best = ZOOM_STEPS[0];
    for step in ZOOM_STEPS {
        if (step - zoom).abs() < (best - zoom).abs() {
            best = step;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zoom_snaps_to_steps() {
        assert_eq!(snap_zoom(0.3), 1.0);
        assert_eq!(snap_zoom(1.2), 1.0);
        assert_eq!(snap_zoom(1.3), 1.5);
        assert_eq!(snap_zoom(1.8), 2.0);
        assert_eq!(snap_zoom(9.0), 2.0);
        assert_eq!(snap_zoom(f32::NAN), 1.0);
    }
}
