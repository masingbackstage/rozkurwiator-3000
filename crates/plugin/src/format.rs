//! Value-to-string and string-to-value conversions for the host's generic UI.
//!
//! The unit is appended by nice-plug (`FloatParam::with_unit`), so the formatters return the
//! number only. Parsing accepts the number with or without the unit and a leading `+`.

use std::sync::Arc;

type V2s = Arc<dyn Fn(f32) -> String + Send + Sync>;
type S2v = Arc<dyn Fn(&str) -> Option<f32> + Send + Sync>;

/// Formats with `decimals` digits. `signed` adds a `+` to positive values (bipolar controls
/// and Push, as in the mockup). Never prints `-0`.
pub fn v2s(decimals: usize, signed: bool) -> V2s {
    Arc::new(move |value| format_value(value, decimals, signed))
}

/// Parses a number, ignoring surrounding whitespace, a leading `+` and a trailing `unit`.
pub fn s2v(unit: &'static str) -> S2v {
    Arc::new(move |string| parse_value(string, unit))
}

/// Whole numbers with the unit, and OFF for whatever rounds to 0. For parameters without
/// `with_unit`, so that OFF stands alone.
pub fn v2s_or_off(unit: &'static str) -> V2s {
    Arc::new(move |value| match format_value(value, 0, false) {
        s if s == "0" => "OFF".to_owned(),
        s => s + unit,
    })
}

/// Parses what [`v2s_or_off`] writes.
pub fn s2v_or_off(unit: &'static str) -> S2v {
    Arc::new(move |string| {
        if string.trim().eq_ignore_ascii_case("off") {
            Some(0.0)
        } else {
            parse_value(string, unit)
        }
    })
}

fn format_value(value: f32, decimals: usize, signed: bool) -> String {
    let scale = 10f32.powi(decimals as i32);
    let mut rounded = (value * scale).round() / scale;
    if rounded == 0.0 {
        rounded = 0.0; // drop the sign of -0.0
    }
    if signed && rounded > 0.0 {
        format!("+{rounded:.decimals$}")
    } else {
        format!("{rounded:.decimals$}")
    }
}

fn parse_value(string: &str, unit: &str) -> Option<f32> {
    let s = string.trim();
    let s = s.strip_suffix(unit.trim()).unwrap_or(s).trim();
    let s = s.strip_prefix('+').unwrap_or(s);
    s.parse().ok().filter(|v: &f32| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_like_the_mockup() {
        assert_eq!(format_value(14.0, 1, true), "+14.0");
        assert_eq!(format_value(0.0, 1, true), "0.0");
        assert_eq!(format_value(-0.04, 1, false), "0.0");
        assert_eq!(format_value(-0.1, 1, false), "-0.1");
        assert_eq!(format_value(79.6, 0, false), "80");
        assert_eq!(format_value(-35.0, 0, true), "-35");
    }

    #[test]
    fn parses_with_and_without_unit() {
        assert_eq!(parse_value("+3.5 dB", " dB"), Some(3.5));
        assert_eq!(parse_value("-0.1dB", " dB"), Some(-0.1));
        assert_eq!(parse_value(" 80 ms ", " ms"), Some(80.0));
        assert_eq!(parse_value("75%", "%"), Some(75.0));
        assert_eq!(parse_value("loud", "%"), None);
        assert_eq!(parse_value("inf", " dB"), None);
    }
}
