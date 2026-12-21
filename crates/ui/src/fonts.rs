//! The Silkscreen pixel font (SIL OFL 1.1, see `assets/fonts/OFL.txt`), embedded.

use egui::{FontData, FontDefinitions, FontFamily, FontTweak};

/// Silkscreen Regular, from github.com/google/fonts `ofl/silkscreen`.
pub static SILKSCREEN: &[u8] = include_bytes!("../../../assets/fonts/Silkscreen-Regular.ttf");

/// Font definitions with Silkscreen as the only font. Hinting and sub-pixel binning are off:
/// the outlines already sit on the pixel grid at multiples of 8 px.
pub fn definitions() -> FontDefinitions {
    let mut defs = FontDefinitions::empty();
    let tweak = FontTweak {
        hinting: Some(false),
        subpixel_binning: Some(false),
        ..FontTweak::default()
    };
    defs.font_data.insert(
        "silkscreen".to_owned(),
        FontData::from_static(SILKSCREEN).tweak(tweak).into(),
    );
    for family in [FontFamily::Proportional, FontFamily::Monospace] {
        defs.families.insert(family, vec!["silkscreen".to_owned()]);
    }
    defs
}
