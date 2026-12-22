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
/// Unlit knob track past the redline.
pub const KNOB_REDLINE_TRACK: Color32 = hex(0x7a2018);
/// Knob arc past the redline.
pub const KNOB_REDLINE: Color32 = hex(0xff3b2a);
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

/// Slack, in points, before a window counts as too small for the requested zoom: hosts round
/// sizes between logical and physical pixels.
const FIT_TOLERANCE: f32 = 2.0;

/// The zoom the layout is drawn at, in points per mockup pixel, for a window of
/// `available` points (width, height) at `pixels_per_point`.
///
/// The `requested` zoom (the persisted step the window was sized for) is used whenever it fits.
/// If the window is smaller, because the host ignored a resize request or sized the window
/// before it knew the display scale (#19), the editor scales down to fit instead of being
/// cropped: the zoom becomes the largest one at which the whole editor is visible, snapped
/// down to a multiple of 0.5 *physical* pixels per mockup pixel. One art pixel (2 mockup
/// pixels) then covers a whole number of physical pixels, so knobs and the display stay
/// crisp; text is crisp at whole-number physical zooms only. Below 0.5 there is no grid left
/// to keep, and the zoom is the exact fit. The editor never draws larger than requested.
pub fn fit_zoom(requested: f32, available: (f32, f32), pixels_per_point: f32) -> f32 {
    let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };
    let (w, h) = available;
    if !(w.is_finite() && h.is_finite()) || w <= 0.0 || h <= 0.0 {
        return requested;
    }
    if w + FIT_TOLERANCE >= BASE_WIDTH * requested && h + FIT_TOLERANCE >= BASE_HEIGHT * requested {
        return requested;
    }
    let fit_physical = (w / BASE_WIDTH).min(h / BASE_HEIGHT) * ppp;
    // The epsilon keeps an exact fit (1100 physical pixels at 150 % is 733.33 points) from
    // rounding down a whole step; it overshoots by well under a pixel at most.
    let snapped = (fit_physical * 2.0 + 1e-4).floor() / 2.0;
    let physical = if snapped >= 0.5 {
        snapped
    } else {
        fit_physical
    };
    (physical / ppp).min(requested)
}

/// The zoom the editor draws at: [`fit_zoom`] against the part of the editor window that can be
/// seen.
///
/// - `child`: the editor window, in points (what egui lays out in).
/// - `parent`: the visible part of the host's parent window, in physical pixels (the same
///   pixels as the editor window's), or `None` if not known. The editor window is a child of
///   the host's window and is clipped to it: on Windows baseview creates it at the display
///   scale, so a host that sized its window before knowing the scale, or ignores the resize,
///   shows only part of it, while egui still sees the whole child (#19).
/// - `pixels_per_point`: the editor window's scale, which converts `parent` to points.
pub fn window_zoom(
    requested: f32,
    child: (f32, f32),
    parent: Option<(f32, f32)>,
    pixels_per_point: f32,
) -> f32 {
    let ppp = if pixels_per_point.is_finite() && pixels_per_point > 0.0 {
        pixels_per_point
    } else {
        1.0
    };
    let available = match parent {
        Some((w, h)) if w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0 => {
            (child.0.min(w / ppp), child.1.min(h / ppp))
        }
        _ => child,
    };
    fit_zoom(requested, available, ppp)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The review case on #19: at 150 % baseview made a 1650 × 1065 child (1100 × 710 points,
    /// which fit the requested zoom), but the host's parent is 1100 × 710 physical pixels.
    #[test]
    fn fits_the_visible_part_of_the_parent() {
        let ppp = 1.5;
        let child = (1650.0 / ppp, 1065.0 / ppp);
        // Without the parent the child seems big enough: this was the bug.
        assert_eq!(window_zoom(1.0, child, None, ppp), 1.0);
        let z = window_zoom(1.0, child, Some((1100.0, 710.0)), ppp);
        assert!((z * ppp - 1.0).abs() < 1e-6, "{z}");
        assert!(BASE_WIDTH * z * ppp <= 1100.0 + 0.5 && BASE_HEIGHT * z * ppp <= 710.0 + 0.5);
    }

    #[test]
    fn the_smaller_of_child_and_parent_wins() {
        // Parent larger than the child: the child decides.
        assert_eq!(
            window_zoom(1.0, (1100.0, 710.0), Some((3000.0, 2000.0)), 1.0),
            1.0
        );
        let small_child = window_zoom(1.0, (733.0, 473.0), Some((3000.0, 2000.0)), 1.5);
        assert_eq!(small_child, fit_zoom(1.0, (733.0, 473.0), 1.5));
        // Parent narrower than the child but tall enough: width-limited.
        let z = window_zoom(1.0, (1100.0, 710.0), Some((880.0, 2000.0)), 1.0);
        assert_eq!(z, 0.5);
        // Parent shorter only: height-limited, 1.25 physical px per mockup px available.
        let z = window_zoom(2.0, (2200.0, 1420.0), Some((4000.0, 887.5)), 1.0);
        assert_eq!(z, 1.0);
        // 125 % child at 2x zoom (2750 × 1775 physical) in a 1375 × 888 parent: 1 physical
        // pixel per mockup pixel.
        let ppp = 1.25;
        let z = window_zoom(2.0, (2200.0, 1420.0), Some((1375.0, 888.0)), ppp);
        assert!((z * ppp - 1.0).abs() < 1e-6, "{z}");
        // A parent that fits the requested zoom changes nothing.
        let z = window_zoom(1.5, (1100.0, 710.0), Some((1650.0, 1065.0)), 1.0);
        assert_eq!(z, 1.0);
        assert_eq!(
            window_zoom(1.0, (1100.0, 710.0), Some((1650.0, 1065.0)), 1.5),
            1.0
        );
    }

    #[test]
    fn bad_parent_sizes_are_ignored() {
        let child = (1100.0, 710.0);
        for parent in [
            Some((0.0, 0.0)),
            Some((f32::NAN, 500.0)),
            Some((-5.0, 700.0)),
        ] {
            assert_eq!(window_zoom(1.0, child, parent, 1.0), 1.0, "{parent:?}");
        }
        assert_eq!(
            window_zoom(1.0, child, Some((1100.0, 710.0)), f32::NAN),
            1.0
        );
    }

    #[test]
    fn requested_zoom_when_it_fits() {
        assert_eq!(fit_zoom(1.0, (1100.0, 710.0), 1.0), 1.0);
        assert_eq!(fit_zoom(1.5, (1650.0, 1065.0), 1.25), 1.5);
        // Larger windows do not enlarge the editor; rounding by a pixel is not a misfit.
        assert_eq!(fit_zoom(1.0, (2000.0, 1500.0), 1.0), 1.0);
        assert_eq!(fit_zoom(1.0, (1099.0, 709.0), 1.5), 1.0);
    }

    /// #19: at 150 % display scaling the host made a 1100 × 710 physical window, which is
    /// 733 × 473 points. The editor draws at 1 physical pixel per mockup pixel, whole.
    #[test]
    fn too_small_window_fits_on_the_physical_pixel_grid() {
        let ppp = 1.5;
        let z = fit_zoom(1.0, (1100.0 / ppp, 710.0 / ppp), ppp);
        assert!((z * ppp - 1.0).abs() < 1e-6, "{z}");
        assert!(BASE_WIDTH * z * ppp <= 1100.0 + 0.5);
        // 125 %: a 1100 × 710 physical window fits 1.0 exactly as well.
        let z = fit_zoom(1.0, (880.0, 568.0), 1.25);
        assert!((z * 1.25 - 1.0).abs() < 1e-6, "{z}");
        // A 2x zoom request in that window falls back to the same fit.
        assert_eq!(fit_zoom(2.0, (880.0, 568.0), 1.25), z);
        // Height-limited: 1600 × 710 physical at 200 %.
        let z = fit_zoom(1.0, (800.0, 355.0), 2.0);
        assert!((z * 2.0 - 1.0).abs() < 1e-6, "{z}");
    }

    #[test]
    fn fit_snaps_down_to_half_physical_pixels() {
        // 1.3 physical pixels per mockup pixel available: 1.0 is used.
        let z = fit_zoom(2.0, (1430.0, 923.0), 1.0);
        assert_eq!(z, 1.0);
        // 0.8 available at 100 %: 0.5, still on the art-pixel grid.
        assert_eq!(fit_zoom(1.0, (880.0, 568.0), 1.0), 0.5);
        // Below 0.5 the exact fit is used, so everything stays visible.
        let z = fit_zoom(1.0, (440.0, 284.0), 1.0);
        assert!((z - 0.4).abs() < 1e-6);
        assert!(BASE_WIDTH * z <= 440.0 + 1e-3 && BASE_HEIGHT * z <= 284.0 + 1e-3);
    }

    #[test]
    fn fit_ignores_bad_input() {
        assert_eq!(fit_zoom(1.5, (0.0, 0.0), 1.0), 1.5);
        assert_eq!(fit_zoom(1.0, (f32::NAN, 500.0), 1.0), 1.0);
        let z = fit_zoom(1.0, (733.0, 473.0), f32::NAN);
        assert_eq!(z, 0.5);
    }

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
