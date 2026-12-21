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
        // Saturation colours even quiet signals; the rest of the chain is linear here.
        "--sat",
        "off",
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
    assert!(stdout.contains("sample peak:    -6.02 dBFS"), "{stdout}");
    assert!(stdout.contains("true peak:      -6.0"), "{stdout}");
}

#[test]
fn process_prints_loudness_before_and_after() {
    let input = tmp("loud_in.wav");
    let output = tmp("loud_out.wav");
    write_sine(&input, 2, 48_000, 48_000, 0.1);
    let out = rk3k(&[
        "process",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--push",
        "6",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("before") && stderr.contains("after"),
        "{stderr}"
    );
    assert!(stderr.contains("dBTP"), "{stderr}");
}

/// `gen` writes the corpus; `analyze` reads the reference tone at -23 LUFS and the fs/4
/// sine at 0 dBTP (+3 dB over its sample peak).
#[test]
fn gen_then_analyze() {
    let dir = tmp("corpus");
    let _ = std::fs::remove_dir_all(&dir);
    rk3k(&["gen", dir.to_str().unwrap(), "--seconds", "2"]);
    let files: Vec<_> = std::fs::read_dir(&dir).unwrap().collect();
    assert_eq!(files.len(), 8);

    let reference = dir.join("08_ref_1k_-23dbfs.wav");
    let out = rk3k(&["analyze", "--json", reference.to_str().unwrap()]);
    let json = String::from_utf8_lossy(&out.stdout);
    let field = |name: &str| -> f64 {
        let start = json.find(&format!("\"{name}\": ")).unwrap() + name.len() + 4;
        let rest = &json[start..];
        rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
    };
    assert!((field("integrated_lufs") + 23.0).abs() < 0.1, "{json}");
    assert_eq!(field("sample_rate"), 48_000.0);

    let tp = dir.join("01_tp_fs4_45deg.wav");
    let out = rk3k(&["analyze", "--json", tp.to_str().unwrap()]);
    let json = String::from_utf8_lossy(&out.stdout);
    let start = json.find("\"true_peak_dbtp\": ").unwrap() + 18;
    let tp_db: f64 = json[start..start + json[start..].find(',').unwrap()]
        .parse()
        .unwrap();
    assert!(tp_db.abs() < 0.1, "{json}");

    // Several files print a table with one row each.
    let all: Vec<String> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().path().to_str().unwrap().to_owned())
        .collect();
    let mut args = vec!["analyze"];
    args.extend(all.iter().map(String::as_str));
    let out = rk3k(&args);
    assert_eq!(String::from_utf8_lossy(&out.stdout).lines().count(), 9);
}

/// `--preset` and `--target` (Learn on the whole file), and `render-corpus`.
#[test]
fn presets_learn_and_render_corpus() {
    let dir = tmp("learn_corpus");
    let out_dir = tmp("learn_corpus_out");
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let input = dir.join("tone.wav");
    write_sine(&input, 2, 48_000, 48_000, 0.05);

    let output = tmp("learn_out.wav");
    let out = rk3k(&[
        "process",
        input.to_str().unwrap(),
        output.to_str().unwrap(),
        "--preset",
        "transparent",
        "--target",
        "-14",
        "--oversampling",
        "1",
        "--realtime",
    ]);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("learn: push"), "{stderr}");
    assert!(stderr.contains("gain reduction max"), "{stderr}");

    let out = rk3k(&[
        "render-corpus",
        dir.to_str().unwrap(),
        out_dir.to_str().unwrap(),
        "--realtime",
    ]);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("tone.wav"), "{stdout}");
    assert!(out_dir.join("tone.wav").exists());

    let bad = Command::new(env!("CARGO_BIN_EXE_rk3k"))
        .args([
            "process",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--preset",
            "nope",
        ])
        .output()
        .unwrap();
    assert!(!bad.status.success());
}
