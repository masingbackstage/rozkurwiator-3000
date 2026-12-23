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

/// `bands` lines up a delayed copy, prints both tables and refuses another sample rate.
#[test]
fn bands_compares_files() {
    let (input, late, other) = (
        tmp("bands_in.wav"),
        tmp("bands_late.wav"),
        tmp("bands_44k.wav"),
    );
    // A tone with a click in it, so the delay is unambiguous.
    let x: Vec<f32> = (0..48_000)
        .map(|n| 0.1 * (n as f32 * 0.13).sin() + if n == 20_000 { 0.8 } else { 0.0 })
        .collect();
    let mut y = vec![0.0f32; 480];
    y.extend(x[..x.len() - 480].iter().map(|v| 0.5 * v));
    let write = |path: &Path, sr: u32, x: &[f32]| {
        rozkurwiator_cli::wav::write_stereo_f32(path, sr, x, x).unwrap();
    };
    write(&input, 48_000, &x);
    write(&late, 48_000, &y);
    write(&other, 44_100, &x);
    let path = |p: &PathBuf| p.to_str().unwrap().to_owned();
    let out = rk3k(&["bands", &path(&input), &path(&late), &path(&input)]);
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let rows: Vec<Vec<&str>> = stdout
        .lines()
        .filter(|l| l.starts_with("bands_"))
        .map(|l| l.split_whitespace().collect())
        .collect();
    assert_eq!(rows.len(), 4, "{stdout}");
    assert!(rows.iter().all(|r| r.len() == 8), "{stdout}");
    assert_eq!((rows[0][2], rows[1][2]), ("480", "0"), "{stdout}");
    for v in rows.iter().flat_map(|r| &r[3..]) {
        assert!(v.parse::<f64>().unwrap().abs() < 0.1, "{stdout}");
    }
    let bad = Command::new(env!("CARGO_BIN_EXE_rk3k"))
        .args(["bands", &path(&input), &path(&other)])
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("44100 Hz"));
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

/// `analyze` on a 5.1 WAV (L R C LFE Ls Rs) uses the BS.1770 channel weights: the LFE is left
/// out and the surrounds count 1.41. Checked against the `ebur128` crate with the same map.
#[test]
fn analyze_surround_uses_bs1770_weights() {
    use ebur128::{Channel, EbuR128, Mode};

    let sr = 48_000u32;
    let frames = 12 * sr as usize;
    // Different content and level per channel, a loud LFE, and level steps for LRA.
    let mut state = 0x2545_F491_4F6C_DD1Du64;
    let mut noise = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    };
    let gains = [0.2f32, 0.15, 0.25, 0.9, 0.1, 0.12];
    let freqs = [440.0f32, 660.0, 1000.0, 50.0, 2500.0, 3300.0];
    let mut planar: Vec<Vec<f32>> = (0..6).map(|_| Vec::with_capacity(frames)).collect();
    for n in 0..frames {
        let t = n as f32 / sr as f32;
        let step = [1.0f32, 0.3, 0.6, 0.15][(n / (3 * sr as usize)) % 4];
        for (ch, buf) in planar.iter_mut().enumerate() {
            let tone = (std::f32::consts::TAU * freqs[ch] * t).sin();
            buf.push(gains[ch] * step * (0.7 * tone + 0.3 * noise()));
        }
    }
    let path = tmp("surround_5_1.wav");
    let spec = WavSpec {
        channels: 6,
        sample_rate: sr,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut w = WavWriter::create(&path, spec).unwrap();
    for n in 0..frames {
        for ch in &planar {
            w.write_sample(ch[n]).unwrap();
        }
    }
    w.finalize().unwrap();

    let mut reference = EbuR128::new(6, sr, Mode::I | Mode::LRA).unwrap();
    reference
        .set_channel_map(&[
            Channel::Left,
            Channel::Right,
            Channel::Center,
            Channel::Unused,
            Channel::LeftSurround,
            Channel::RightSurround,
        ])
        .unwrap();
    let slices: Vec<&[f32]> = planar.iter().map(Vec::as_slice).collect();
    reference.add_frames_planar_f32(&slices).unwrap();
    let want_i = reference.loudness_global().unwrap();
    let want_lra = reference.loudness_range().unwrap();

    let out = rk3k(&["analyze", "--json", path.to_str().unwrap()]);
    let json = String::from_utf8_lossy(&out.stdout);
    let field = |name: &str| -> f64 {
        let start = json.find(&format!("\"{name}\": ")).unwrap() + name.len() + 4;
        let rest = &json[start..];
        rest[..rest.find([',', '}']).unwrap()].parse().unwrap()
    };
    let (got_i, got_lra) = (field("integrated_lufs"), field("loudness_range_lu"));
    eprintln!("5.1: I {got_i} vs {want_i}, LRA {got_lra} vs {want_lra}");
    assert!(
        (got_i - want_i).abs() <= 0.01,
        "integrated {got_i} vs {want_i}"
    );
    assert!(
        (got_lra - want_lra).abs() <= 0.1,
        "LRA {got_lra} vs {want_lra}"
    );
    assert_eq!(field("channels"), 6.0);
}

/// Layouts without known BS.1770 weights are refused instead of measured wrongly.
#[test]
fn analyze_refuses_unknown_layouts() {
    let input = tmp("quad.wav");
    write_sine(&input, 4, 48_000, 4800, 0.5);
    let out = Command::new(env!("CARGO_BIN_EXE_rk3k"))
        .args(["analyze", input.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("4-channel audio is not supported"),
        "{stderr}"
    );
}

/// `--sat-freq` (#34): 0, `off` and leaving it out are the same render; 2 kHz is not.
#[test]
fn sat_freq_flag() {
    let input = tmp("freq_in.wav");
    write_sine(&input, 2, 48_000, 9600, 0.5);
    let render = |name: &str, args: &[&str]| {
        let output = tmp(name);
        let mut all = vec![
            "process",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--sat-drive",
            "80",
        ];
        all.extend(args);
        rk3k(&all);
        read_f32(&output).1
    };
    let base = render("freq_base.wav", &[]);
    assert_eq!(render("freq_off.wav", &["--sat-freq", "off"]), base);
    assert_eq!(render("freq_0.wav", &["--sat-freq", "0"]), base);
    assert_ne!(render("freq_2000.wav", &["--sat-freq", "2000"]), base);
}

/// Without flags `process` adds no gain (#55), like a new plugin instance; the old default is
/// `--push 14` or the "Loud -4 LUFS" preset, whose old name still works.
#[test]
fn process_defaults_to_push_zero() {
    let input = tmp("push0_in.wav");
    write_sine(&input, 2, 48_000, 9600, 0.5);
    let render = |name: &str, args: &[&str]| {
        let output = tmp(name);
        let mut all = vec!["process", input.to_str().unwrap(), output.to_str().unwrap()];
        all.extend(args);
        rk3k(&all);
        read_f32(&output).1
    };
    let base = render("push0_base.wav", &[]);
    assert_eq!(render("push0_0.wav", &["--push", "0"]), base);
    let loud = render("push0_14.wav", &["--push", "14"]);
    assert_ne!(loud, base);
    assert_eq!(
        render("push0_loud.wav", &["--preset", "Loud -4 LUFS"]),
        loud
    );
    assert_eq!(
        render("push0_old.wav", &["--preset", "Default -4 LUFS"]),
        loud
    );
}

/// `--attack` (#45): 0 and leaving it out are the same render; 50 is not. Push +14 dB, so the
/// clipper works.
#[test]
fn attack_flag() {
    let input = tmp("attack_in.wav");
    write_sine(&input, 2, 48_000, 9600, 0.5);
    let render = |name: &str, args: &[&str]| {
        let output = tmp(name);
        let mut all = vec![
            "process",
            input.to_str().unwrap(),
            output.to_str().unwrap(),
            "--push",
            "14",
        ];
        all.extend(args);
        rk3k(&all);
        read_f32(&output).1
    };
    let base = render("attack_base.wav", &[]);
    assert_eq!(render("attack_0.wav", &["--attack", "0"]), base);
    assert_ne!(render("attack_50.wav", &["--attack", "50"]), base);
}
