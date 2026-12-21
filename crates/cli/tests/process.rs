//! End-to-end tests of `rk3k process` and `rk3k analyze` on generated WAV files.

use std::path::{Path, PathBuf};
use std::process::Command;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

fn tmp(name: &str) -> PathBuf {
    Path::new(env!("CARGO_TARGET_TMPDIR")).join(name)
}

fn write_sine(path: &Path, channels: u16, sample_rate: u32, frames: usize, amp: f32) {
    let spec = WavSpec {
        channels,
        sample_rate,
        bits_per_sample: 24,
        sample_format: SampleFormat::Int,
    };
    let mut w = WavWriter::create(path, spec).unwrap();
    for n in 0..frames {
        let x = amp * (2.0 * std::f32::consts::PI * 997.0 * n as f32 / sample_rate as f32).sin();
        for _ in 0..channels {
            w.write_sample((x * 8_388_607.0).round() as i32).unwrap();
        }
    }
    w.finalize().unwrap();
}

fn rk3k(args: &[&str]) -> std::process::Output {
    let out = Command::new(env!("CARGO_BIN_EXE_rk3k"))
        .args(args)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "rk3k {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    out
}

fn read_f32(path: &Path) -> (WavSpec, Vec<f32>) {
    let mut r = WavReader::open(path).unwrap();
    let spec = r.spec();
    (spec, r.samples::<f32>().map(Result::unwrap).collect())
}

#[test]
fn process_stereo_respects_ceiling() {
    let input = tmp("stereo_in.wav");
    let output = tmp("stereo_out.wav");
    write_sine(&input, 2, 48_000, 4800, 0.5);

    rk3k(&[
        "process",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--push",
        "12",
        "--ceiling",
        "-1",
    ]);

    let (spec, samples) = read_f32(&output);
    assert_eq!(spec.channels, 2);
    assert_eq!(spec.sample_rate, 48_000);
    assert_eq!(samples.len(), 4800 * 2);
    let ceiling = 10f32.powf(-1.0 / 20.0);
    let peak = samples.iter().fold(0.0f32, |m, s| m.max(s.abs()));
    assert!(peak <= ceiling, "peak {peak} above ceiling {ceiling}");
    assert!(peak > 0.99 * ceiling, "signal should hit the ceiling");
}

#[test]
fn process_quiet_mono_applies_push_and_duplicates() {
    let input = tmp("mono_in.wav");
    let output = tmp("mono_out.wav");
    write_sine(&input, 1, 44_100, 1000, 0.01);

    rk3k(&[
        "process",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--push",
        "6",
        "--out-trim",
        "-6",
    ]);

    let (spec, samples) = read_f32(&output);
    assert_eq!(spec.channels, 2);
    assert_eq!(samples.len(), 2000);

    let (_, original) = {
        let mut r = WavReader::open(&input).unwrap();
        let spec = r.spec();
        let s: Vec<f32> = r
            .samples::<i32>()
            .map(|s| s.unwrap() as f32 / 8_388_608.0)
            .collect();
        (spec, s)
    };
    for (frame, &x) in samples.as_chunks::<2>().0.iter().zip(&original) {
        assert_eq!(frame[0], frame[1]);
        // +6 dB push and -6 dB trim cancel.
        assert!((frame[0] - x).abs() < 1e-6, "{} vs {x}", frame[0]);
    }
}

#[test]
fn analyze_prints_peak() {
    let input = tmp("analyze_in.wav");
    write_sine(&input, 2, 48_000, 4800, 0.5);
    let out = rk3k(&["analyze", input.to_str().unwrap()]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("sample peak: -6.02 dBFS"), "{stdout}");
}
