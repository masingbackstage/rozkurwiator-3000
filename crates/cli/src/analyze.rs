//! `rk3k analyze`: levels, true peak and loudness of audio, measured with the `dsp` meters.

use std::fmt::Write as _;

use rozkurwiator_dsp::loudness::{LoudnessMeter, SURROUND_5_1_WEIGHTS};
use rozkurwiator_dsp::true_peak::TruePeakDetector;

/// BS.1770 channel weights for audio with `channels` channels: mono, stereo, or 5.1 in the
/// WAV / SMPTE order L, R, C, LFE, Ls, Rs (LFE excluded, surrounds weighted 1.41). Other
/// layouts are refused rather than measured with wrong weights.
pub fn channel_weights(channels: usize) -> Result<&'static [f64], String> {
    match channels {
        1 => Ok(&[1.0]),
        2 => Ok(&[1.0, 1.0]),
        6 => Ok(&SURROUND_5_1_WEIGHTS),
        n => Err(format!(
            "{n}-channel audio is not supported: loudness needs BS.1770 channel weights, \
             known here for mono, stereo and 5.1 (L R C LFE Ls Rs)"
        )),
    }
}

/// Everything `analyze` reports about one signal.
pub struct Analysis {
    pub sample_rate: u32,
    pub frames: usize,
    /// Per channel, dBFS.
    pub sample_peak_db: Vec<f64>,
    /// Per channel, dBTP (BS.1770 4x).
    pub true_peak_db: Vec<f64>,
    pub integrated: f64,
    pub max_short_term: f64,
    pub max_momentary: f64,
    pub loudness_range: f64,
}

impl Analysis {
    /// Measures planar audio: mono, stereo or 5.1 ([`channel_weights`]); other channel
    /// counts are an error.
    pub fn measure(sample_rate: u32, channels: &[&[f32]]) -> Result<Self, String> {
        let weights = channel_weights(channels.len())?;
        let frames = channels.iter().map(|c| c.len()).min().unwrap_or(0);
        let mut meter = LoudnessMeter::with_weights(sample_rate as f32, weights);
        const CHUNK: usize = 4096;
        let mut start = 0;
        let mut slices: Vec<&[f32]> = Vec::with_capacity(channels.len());
        while start < frames {
            let end = (start + CHUNK).min(frames);
            slices.clear();
            slices.extend(channels.iter().map(|c| &c[start..end]));
            meter.process(&slices);
            start = end;
        }

        let true_peak_db = channels
            .iter()
            .map(|ch| {
                let mut det = TruePeakDetector::bs1770();
                let body = det.process_block(&ch[..frames]);
                // Flush the interpolator so the last samples count too.
                let tail = det.process_block(&[0.0; 16][..det.latency_samples() + 1]);
                lin_to_db(body.max(tail))
            })
            .collect();
        let sample_peak_db = channels
            .iter()
            .map(|ch| lin_to_db(ch[..frames].iter().fold(0.0, |m, s| m.max(s.abs()))))
            .collect();

        Ok(Self {
            sample_rate,
            frames,
            sample_peak_db,
            true_peak_db,
            integrated: meter.integrated(),
            max_short_term: meter.max_short_term(),
            max_momentary: meter.max_momentary(),
            loudness_range: meter.loudness_range(),
        })
    }

    pub fn duration_s(&self) -> f64 {
        self.frames as f64 / f64::from(self.sample_rate)
    }

    pub fn sample_peak(&self) -> f64 {
        max(&self.sample_peak_db)
    }

    pub fn true_peak(&self) -> f64 {
        max(&self.true_peak_db)
    }

    /// Human-readable report.
    pub fn to_text(&self, name: &str) -> String {
        let mut s = String::new();
        let mut line = |label: &str, value: String| {
            let _ = writeln!(s, "{:<16}{value}", format!("{label}:"));
        };
        line("file", name.to_owned());
        line("sample rate", format!("{} Hz", self.sample_rate));
        line("channels", self.sample_peak_db.len().to_string());
        line(
            "duration",
            format!("{:.3} s ({} frames)", self.duration_s(), self.frames),
        );
        for (i, (sp, tp)) in self
            .sample_peak_db
            .iter()
            .zip(&self.true_peak_db)
            .enumerate()
        {
            line(
                &format!("peak ch{}", i + 1),
                format!("{} dBFS, {} dBTP", fmt(*sp, 2), fmt(*tp, 2)),
            );
        }
        line(
            "sample peak",
            format!("{} dBFS", fmt(self.sample_peak(), 2)),
        );
        line("true peak", format!("{} dBTP", fmt(self.true_peak(), 2)));
        line("integrated", format!("{} LUFS", fmt(self.integrated, 2)));
        line(
            "max short-term",
            format!("{} LUFS", fmt(self.max_short_term, 2)),
        );
        line(
            "max momentary",
            format!("{} LUFS", fmt(self.max_momentary, 2)),
        );
        line(
            "loudness range",
            format!("{} LU", fmt(self.loudness_range, 2)),
        );
        s
    }

    /// One JSON object. Non-finite values (silence) are `null`.
    pub fn to_json(&self, name: &str) -> String {
        let list = |v: &[f64]| {
            let items: Vec<String> = v.iter().map(|&x| json_num(x)).collect();
            format!("[{}]", items.join(", "))
        };
        format!(
            concat!(
                "{{\"file\": {}, \"sample_rate\": {}, \"channels\": {}, \"frames\": {}, ",
                "\"duration_s\": {}, \"sample_peak_dbfs\": {}, \"true_peak_dbtp\": {}, ",
                "\"channel_sample_peak_dbfs\": {}, \"channel_true_peak_dbtp\": {}, ",
                "\"integrated_lufs\": {}, \"max_short_term_lufs\": {}, ",
                "\"max_momentary_lufs\": {}, \"loudness_range_lu\": {}}}"
            ),
            json_str(name),
            self.sample_rate,
            self.sample_peak_db.len(),
            self.frames,
            json_num(self.duration_s()),
            json_num(self.sample_peak()),
            json_num(self.true_peak()),
            list(&self.sample_peak_db),
            list(&self.true_peak_db),
            json_num(self.integrated),
            json_num(self.max_short_term),
            json_num(self.max_momentary),
            json_num(self.loudness_range),
        )
    }
}

/// Header and rows for a compact table of several files.
pub fn table_header() -> String {
    format!(
        "{:<28} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6}",
        "file", "peak dBFS", "TP dBTP", "I LUFS", "S max", "M max", "LRA"
    )
}

pub fn table_row(name: &str, a: &Analysis) -> String {
    format!(
        "{:<28} {:>9} {:>9} {:>9} {:>9} {:>9} {:>6}",
        name,
        fmt(a.sample_peak(), 2),
        fmt(a.true_peak(), 2),
        fmt(a.integrated, 2),
        fmt(a.max_short_term, 2),
        fmt(a.max_momentary, 2),
        fmt(a.loudness_range, 1),
    )
}

fn max(v: &[f64]) -> f64 {
    v.iter().copied().fold(f64::NEG_INFINITY, f64::max)
}

pub fn lin_to_db(x: f32) -> f64 {
    if x > 0.0 {
        20.0 * f64::from(x).log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// Fixed decimals, `-inf` for silence.
pub fn fmt(x: f64, decimals: usize) -> String {
    if x.is_finite() {
        format!("{x:.decimals$}")
    } else if x.is_nan() {
        "nan".to_owned()
    } else if x > 0.0 {
        "inf".to_owned()
    } else {
        "-inf".to_owned()
    }
}

fn json_num(x: f64) -> String {
    if x.is_finite() {
        format!("{}", (x * 1e4).round() / 1e4)
    } else {
        "null".to_owned()
    }
}

fn json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escapes_and_nulls() {
        assert_eq!(json_str("a\"b\\c\n"), "\"a\\\"b\\\\c\\u000a\"");
        assert_eq!(json_num(f64::NEG_INFINITY), "null");
        assert_eq!(json_num(-23.000_04), "-23");
        assert_eq!(fmt(f64::NEG_INFINITY, 2), "-inf");
    }

    #[test]
    fn only_known_layouts_are_measured() {
        let x = [0.0f32; 64];
        for n in [1, 2, 6] {
            assert!(Analysis::measure(48_000, &vec![&x[..]; n]).is_ok(), "{n}");
        }
        for n in [3, 4, 5, 7, 8] {
            let err = Analysis::measure(48_000, &vec![&x[..]; n]).err().unwrap();
            assert!(err.contains(&format!("{n}-channel")), "{err}");
        }
    }
}
