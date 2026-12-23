//! `rk3k`: offline processing and analysis of WAV files with the Rozkurwiator 3000 engine.
//!
//! - `rk3k process in.wav out.wav [--preset name] [--target LUFS] [--push dB ...]` renders
//!   through the engine (optionally after Learn) and prints loudness, true peak and gain
//!   reduction before and after.
//! - `rk3k render-corpus in_dir out_dir` renders every WAV in a folder with a preset (default
//!   "Loud -4 LUFS") after Learn and prints an input/output table.
//! - `rk3k analyze file.wav...` prints sample peak, true peak, loudness and LRA.
//! - `rk3k bands in.wav out.wav...` prints how much each frequency band changed.
//! - `rk3k gen out_dir` writes the synthetic test corpus.
//! - `rk3k bench` times the engine and the oversampling cascade.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use rozkurwiator_cli::analyze::{self, Analysis};
use rozkurwiator_cli::{bands, bench, corpus, render, wav};
use rozkurwiator_dsp::params::{SAT_FREQ_MAX_HZ, SAT_FREQ_MIN_HZ, parse_sat_freq};
use rozkurwiator_dsp::{ClipMode, DeltaSolo, DitherMode, EngineParams, Oversampling, presets};

#[derive(Parser)]
#[command(name = "rk3k", version, about = "Rozkurwiator 3000 command-line tool")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Process a WAV file. Mono input is duplicated to stereo. Output is 32-bit float stereo.
    Process {
        /// Input WAV file (mono or stereo).
        input: PathBuf,
        /// Output WAV file.
        output: PathBuf,
        #[command(flatten)]
        params: ParamArgs,
        /// Block size passed to the engine.
        #[arg(long, default_value_t = 1024, value_parser = clap::value_parser!(u32).range(1..=65536))]
        block_size: u32,
        /// Process as a real-time render instead of offline (disables 16x render).
        #[arg(long)]
        realtime: bool,
    },
    /// Render every WAV file in a folder with a preset (default: Loud -4 LUFS) after Learning
    /// Push towards the preset's target, and print input and output loudness.
    RenderCorpus {
        /// Folder with WAV files.
        input_dir: PathBuf,
        /// Output folder (created if missing).
        output_dir: PathBuf,
        /// Factory preset.
        #[arg(long, default_value = presets::LOUD)]
        preset: String,
        /// Target loudness, LUFS (default: the preset's).
        #[arg(long, allow_negative_numbers = true)]
        target: Option<f32>,
        /// Render as real time instead of offline (disables 16x render).
        #[arg(long)]
        realtime: bool,
    },
    /// Print sample peak, true peak (BS.1770 4x), loudness (integrated, max short-term, max
    /// momentary) and loudness range of WAV files. Several files print as a table. Mono,
    /// stereo and 5.1 (L R C LFE Ls Rs, BS.1770 channel weights) are supported.
    Analyze {
        /// WAV files to analyze.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Print JSON (an object for one file, an array for several).
        #[arg(long)]
        json: bool,
    },
    /// Compare the level of each frequency band in one or more processed files with the input:
    /// is the master brighter or duller? The files can come from any plugin; they are lined up
    /// first (up to 1 s of delay). Match the loudness of the files you compare.
    Bands {
        /// The unprocessed WAV file (mono or stereo).
        input: PathBuf,
        /// Processed versions of it, at the same sample rate.
        #[arg(required = true)]
        outputs: Vec<PathBuf>,
    },
    /// Write the synthetic test corpus (stereo 32-bit float WAV, deterministic).
    Gen {
        /// Output directory (created if missing).
        out_dir: PathBuf,
        /// Sample rate in Hz.
        #[arg(long, default_value_t = 48_000, value_parser = parse_rate)]
        sample_rate: u32,
        /// Length of each file in seconds.
        #[arg(long, default_value_t = 10.0, value_parser = parse_seconds)]
        seconds: f64,
    },
    /// Time the engine, the oversampling cascade and the meters (build with --release).
    Bench {
        /// Sample rate in Hz.
        #[arg(long, default_value_t = 48_000)]
        sample_rate: u32,
        /// Seconds of audio per measurement.
        #[arg(long, default_value_t = 10.0, value_parser = parse_seconds)]
        seconds: f64,
        /// Block size.
        #[arg(long, default_value_t = 512, value_parser = clap::value_parser!(u32).range(1..=65536))]
        block_size: u32,
        /// Only time each stage and the engine at 1x–16x on the drum-and-bass loop.
        #[arg(long)]
        stages: bool,
    },
}

fn parse_rate(s: &str) -> Result<u32, String> {
    match s.parse::<u32>() {
        Ok(v @ (44_100 | 48_000 | 88_200 | 96_000)) => Ok(v),
        _ => Err("expected 44100, 48000, 88200 or 96000".to_owned()),
    }
}

fn parse_seconds(s: &str) -> Result<f64, String> {
    match s.parse::<f64>() {
        Ok(v) if v > 0.0 && v <= 3600.0 => Ok(v),
        _ => Err("expected seconds between 0 and 3600".to_owned()),
    }
}

/// Engine parameters: a preset (default "Default", the plugin defaults: Push 0 dB), then the
/// flags given. Ranges are the plugin's; values outside them are clamped. The old default of
/// Push +14 dB is `--push 14` or `--preset "Loud -4 LUFS"`.
#[derive(clap::Args)]
struct ParamArgs {
    /// Factory preset to start from (name or unique prefix, case-insensitive).
    #[arg(long)]
    preset: Option<String>,
    /// Learn Push on the whole file so the output reaches this integrated loudness, LUFS
    /// (overrides --push).
    #[arg(long, allow_negative_numbers = true)]
    target: Option<f32>,
    /// Push (input gain), dB, 0 to 24 (default 0).
    #[arg(long, allow_negative_numbers = true)]
    push: Option<f32>,
    /// Output ceiling, dB, -3 to 0.
    #[arg(long, allow_negative_numbers = true)]
    ceiling: Option<f32>,
    /// Output trim, dB, -12 to 0.
    #[arg(long, allow_negative_numbers = true)]
    out_trim: Option<f32>,
    /// Saturation module on or off: the plugin's SAT power switch (#61). Off, the stage only
    /// delays (the latency stays the same).
    #[arg(long)]
    sat: Option<Switch>,
    /// Saturation drive, %, 0 to 100.
    #[arg(long)]
    sat_drive: Option<f32>,
    /// Saturation ODD/EVEN, %: 0 adds odd harmonics only, 100 even only. At 50 the 2nd and 3rd
    /// are equal on peaks 12 dB over the ceiling; on quieter ones the 2nd leads (12 dB at the
    /// ceiling).
    #[arg(long)]
    sat_char: Option<f32>,
    /// Saturation mix, %, 0 to 100.
    #[arg(long)]
    sat_mix: Option<f32>,
    /// Saturate only above this frequency, Hz, 20 to 2000; 0 or "off" saturates the whole band.
    #[arg(long, value_parser = sat_freq_arg)]
    sat_freq: Option<f32>,
    /// Clipper module on or off (both modes and ATTACK): the plugin's CLIP power switch.
    #[arg(long)]
    clip: Option<Switch>,
    /// Clipper mode: the detail clipper, or the experimental transparent clip.
    #[arg(long, value_enum)]
    clip_mode: Option<ClipModeArg>,
    /// Speed of the transparent clip (0 keeps the wave, 100 densest), %.
    #[arg(long)]
    clip_speed: Option<f32>,
    /// ATTACK, %, 0 (off) to 100: keeps hits punchy by turning down what follows a clipped hit
    /// for a moment, before the clipper. 50 is a good start.
    #[arg(long)]
    attack: Option<f32>,
    /// Clipper shape (0 soft to 100 hard), %.
    #[arg(long)]
    clip_shape: Option<f32>,
    /// Clipper detail preservation, %, 0 to 100.
    #[arg(long)]
    clip_detail: Option<f32>,
    /// Clipper symmetry, %, -100 to 100.
    #[arg(long, allow_negative_numbers = true)]
    clip_sym: Option<f32>,
    /// BALANCE, %, 0 (more limiter) to 100 (the clipper does it all), about even at 50.
    #[arg(long)]
    balance: Option<f32>,
    /// Limiter module on or off: the plugin's LIM power switch. HARD LIMIT (the TP safety
    /// stage) still holds the ceiling.
    #[arg(long)]
    lim: Option<Switch>,
    /// Limiter lookahead, ms, 0.5 to 5.
    #[arg(long)]
    lim_look: Option<f32>,
    /// Limiter release, ms, 10 to 500.
    #[arg(long)]
    lim_rel: Option<f32>,
    /// Limiter auto release.
    #[arg(long)]
    auto_rel: Option<Switch>,
    /// Limiter stereo link, %, 0 to 100.
    #[arg(long)]
    lim_link: Option<f32>,
    /// True-peak limiting.
    #[arg(long)]
    true_peak: Option<Switch>,
    /// Oversampling factor (relative to 48 kHz).
    #[arg(long, value_enum)]
    oversampling: Option<OsArg>,
    /// 16x oversampling when rendering offline.
    #[arg(long)]
    offline16: Option<Switch>,
    /// Output dither.
    #[arg(long, value_enum)]
    dither: Option<DitherArg>,
    /// Output only the difference the processing makes.
    #[arg(long)]
    delta: bool,
    /// With --delta: play only one module's work (the three add up to all).
    #[arg(long, value_enum, default_value = "all")]
    delta_solo: DeltaSoloArg,
    /// Switch saturation off (same as --sat off).
    #[arg(long)]
    no_sat: bool,
    /// Switch the clipper off (same as --clip off).
    #[arg(long)]
    no_clip: bool,
    /// Switch the limiter off (same as --lim off).
    #[arg(long)]
    no_lim: bool,
}

#[derive(Clone, Copy, ValueEnum)]
enum Switch {
    On,
    Off,
}

impl Switch {
    fn on(self) -> bool {
        matches!(self, Switch::On)
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ClipModeArg {
    Clip,
    Transparent,
}

#[derive(Clone, Copy, ValueEnum)]
enum OsArg {
    #[value(name = "1")]
    X1,
    #[value(name = "2")]
    X2,
    #[value(name = "4")]
    X4,
    #[value(name = "8")]
    X8,
}

#[derive(Clone, Copy, ValueEnum)]
enum DitherArg {
    Off,
    #[value(name = "24")]
    Tpdf24,
    #[value(name = "16")]
    Tpdf16,
    #[value(name = "16-shaped")]
    Shaped16,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum DeltaSoloArg {
    All,
    Sat,
    Clip,
    Lim,
}

fn sat_freq_arg(text: &str) -> Result<f32, String> {
    let hz =
        parse_sat_freq(text).ok_or_else(|| "expected a frequency in Hz, or \"off\"".to_owned())?;
    if hz == 0.0 || (SAT_FREQ_MIN_HZ..=SAT_FREQ_MAX_HZ).contains(&hz) {
        Ok(hz)
    } else {
        Err(format!(
            "expected {SAT_FREQ_MIN_HZ} to {SAT_FREQ_MAX_HZ} Hz, or \"off\""
        ))
    }
}

impl ParamArgs {
    /// The parameters and the Learn target (from --target, else none).
    fn to_engine_params(&self) -> Result<EngineParams, String> {
        let mut p = match &self.preset {
            Some(name) => presets::find(name)
                .ok_or_else(|| {
                    let names: Vec<&str> = presets::FACTORY.iter().map(|f| f.name).collect();
                    format!("unknown preset {name:?}; presets: {}", names.join(", "))
                })?
                .params(),
            None => EngineParams::default(),
        };
        let float = |v: Option<f32>, lo: f32, hi: f32, field: &mut f32| {
            if let Some(v) = v {
                *field = v.clamp(lo, hi);
            }
        };
        float(self.push, 0.0, 24.0, &mut p.push_db);
        float(self.ceiling, -3.0, 0.0, &mut p.ceiling_db);
        float(self.out_trim, -12.0, 0.0, &mut p.out_trim_db);
        float(self.sat_drive, 0.0, 100.0, &mut p.sat_amount);
        float(self.sat_char, 0.0, 100.0, &mut p.sat_character);
        float(self.sat_mix, 0.0, 100.0, &mut p.sat_mix);
        float(self.sat_freq, 0.0, SAT_FREQ_MAX_HZ, &mut p.sat_freq_hz);
        float(self.clip_shape, 0.0, 100.0, &mut p.clip_shape);
        float(self.clip_detail, 0.0, 100.0, &mut p.clip_detail);
        float(self.clip_sym, -100.0, 100.0, &mut p.clip_symmetry);
        float(self.clip_speed, 0.0, 100.0, &mut p.clip_speed);
        float(self.attack, 0.0, 100.0, &mut p.attack);
        if let Some(mode) = self.clip_mode {
            p.clip_mode = match mode {
                ClipModeArg::Clip => ClipMode::Clip,
                ClipModeArg::Transparent => ClipMode::Transparent,
            };
        }
        float(self.balance, 0.0, 100.0, &mut p.balance);
        float(self.lim_look, 0.5, 5.0, &mut p.lim_lookahead_ms);
        float(self.lim_rel, 10.0, 500.0, &mut p.lim_release_ms);
        float(self.lim_link, 0.0, 100.0, &mut p.lim_link);
        let switch = |v: Option<Switch>, field: &mut bool| {
            if let Some(v) = v {
                *field = v.on();
            }
        };
        switch(self.sat, &mut p.sat_on);
        switch(self.clip, &mut p.clip_on);
        switch(self.lim, &mut p.lim_on);
        switch(self.auto_rel, &mut p.auto_release);
        switch(self.true_peak, &mut p.true_peak);
        switch(self.offline16, &mut p.offline16);
        if let Some(os) = self.oversampling {
            p.oversampling = match os {
                OsArg::X1 => Oversampling::X1,
                OsArg::X2 => Oversampling::X2,
                OsArg::X4 => Oversampling::X4,
                OsArg::X8 => Oversampling::X8,
            };
        }
        if let Some(d) = self.dither {
            p.dither = match d {
                DitherArg::Off => DitherMode::Off,
                DitherArg::Tpdf24 => DitherMode::Tpdf24,
                DitherArg::Tpdf16 => DitherMode::Tpdf16,
                DitherArg::Shaped16 => DitherMode::Shaped16,
            };
        }
        p.sat_on &= !self.no_sat;
        p.clip_on &= !self.no_clip;
        p.lim_on &= !self.no_lim;
        p.delta = self.delta;
        p.delta_solo = match self.delta_solo {
            DeltaSoloArg::All => DeltaSolo::All,
            DeltaSoloArg::Sat => DeltaSolo::Sat,
            DeltaSoloArg::Clip => DeltaSolo::Clip,
            DeltaSoloArg::Lim => DeltaSolo::Lim,
        };
        Ok(p)
    }
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    let result = match cli.command {
        Command::Process {
            input,
            output,
            params,
            block_size,
            realtime,
        } => params.to_engine_params().and_then(|p| {
            process(
                &input,
                &output,
                &p,
                params.target,
                block_size as usize,
                !realtime,
            )
        }),
        Command::RenderCorpus {
            input_dir,
            output_dir,
            preset,
            target,
            realtime,
        } => render_corpus(&input_dir, &output_dir, &preset, target, !realtime),
        Command::Analyze { inputs, json } => analyze(&inputs, json),
        Command::Bands { input, outputs } => bands(&input, &outputs),
        Command::Gen {
            out_dir,
            sample_rate,
            seconds,
        } => generate(&out_dir, sample_rate, seconds),
        Command::Bench {
            sample_rate,
            seconds,
            block_size,
            stages,
        } => {
            if stages {
                bench::stages(sample_rate, seconds, block_size as usize);
            } else {
                bench::run(sample_rate, seconds, block_size as usize);
            }
            Ok(())
        }
    };
    match result {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("rk3k: {e}");
            ExitCode::FAILURE
        }
    }
}

fn process(
    input: &Path,
    output: &Path,
    params: &EngineParams,
    target: Option<f32>,
    block_size: usize,
    offline: bool,
) -> Result<(), String> {
    let audio = wav::read_stereo(input)?;
    let sr = audio.sample_rate as f32;
    let frames = audio.left.len();
    let before = Analysis::measure(audio.sample_rate, &[&audio.left, &audio.right])?;

    let mut params = *params;
    if let Some(target) = target {
        let r = render::learn(
            &audio.left,
            &audio.right,
            sr,
            &params,
            target,
            block_size,
            offline,
        )
        .map_err(|e| format!("Learn failed: {e:?}"))?;
        eprintln!(
            "learn: push {:+.2} dB → {:.2} LUFS (target {target:.2}, {} steps{})",
            r.push_db,
            r.output_lufs,
            r.steps,
            if r.reached { "" } else { ", NOT REACHED" }
        );
        params.push_db = r.push_db;
    }
    let out = render::render(&audio.left, &audio.right, sr, &params, block_size, offline);
    wav::write_stereo_f32(output, audio.sample_rate, &out.left, &out.right)?;
    let after = Analysis::measure(audio.sample_rate, &[&out.left, &out.right])?;
    eprintln!(
        "{} → {}: {} frames at {} Hz, latency {} samples, oversampling {}x, push {:+.2} dB",
        input.display(),
        output.display(),
        frames,
        audio.sample_rate,
        out.latency,
        out.oversampling,
        params.push_db,
    );
    for (label, a) in [("before", &before), ("after", &after)] {
        eprintln!(
            "  {label:<7} {} LUFS integrated, {} LUFS max short-term, peak {} dBFS, true peak {} dBTP",
            analyze::fmt(a.integrated, 2),
            analyze::fmt(a.max_short_term, 2),
            analyze::fmt(a.sample_peak(), 2),
            analyze::fmt(a.true_peak(), 2),
        );
    }
    eprintln!(
        "  gain reduction max: clipper {:.2} dB, limiter {:.2} dB, TP safety {:.3} dB; clamp {} samples",
        out.clip_gr_max_db, out.lim_gr_max_db, out.safety_gr_max_db, out.clamp_count
    );
    eprintln!(
        "  gain reduction mean: clipper {:.2} dB, limiter {:.2} dB",
        out.clip_gr_mean_db, out.lim_gr_mean_db
    );
    Ok(())
}

fn render_corpus(
    input_dir: &Path,
    output_dir: &Path,
    preset: &str,
    target: Option<f32>,
    offline: bool,
) -> Result<(), String> {
    let preset = presets::find(preset).ok_or_else(|| format!("unknown preset {preset:?}"))?;
    let target = target.unwrap_or(preset.target_lufs);
    let params = preset.params();
    let mut inputs: Vec<PathBuf> = std::fs::read_dir(input_dir)
        .map_err(|e| format!("{}: {e}", input_dir.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().is_some_and(|x| x.eq_ignore_ascii_case("wav")))
        .collect();
    inputs.sort();
    if inputs.is_empty() {
        return Err(format!("no WAV files in {}", input_dir.display()));
    }
    std::fs::create_dir_all(output_dir).map_err(|e| format!("{}: {e}", output_dir.display()))?;
    println!(
        "preset {:?}, target {target:.1} LUFS, {} render",
        preset.name,
        if offline { "offline" } else { "real-time" }
    );
    println!(
        "{:<28} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8} {:>6}",
        "file",
        "push dB",
        "in LUFS",
        "in TP",
        "out LUFS",
        "out TP",
        "out pk",
        "clip GR",
        "lim GR",
        "clip avg",
        "lim avg",
        "clamp"
    );
    for input in &inputs {
        let audio = wav::read_stereo(input)?;
        let sr = audio.sample_rate as f32;
        let before = Analysis::measure(audio.sample_rate, &[&audio.left, &audio.right])?;
        let mut p = params;
        match render::learn(&audio.left, &audio.right, sr, &p, target, 1024, offline) {
            Ok(r) => p.push_db = r.push_db,
            Err(_) => p.push_db = 0.0,
        }
        let out = render::render(&audio.left, &audio.right, sr, &p, 1024, offline);
        let name = input
            .file_name()
            .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
        wav::write_stereo_f32(
            &output_dir.join(&name),
            audio.sample_rate,
            &out.left,
            &out.right,
        )?;
        let after = Analysis::measure(audio.sample_rate, &[&out.left, &out.right])?;
        println!(
            "{:<28} {:>8.2} {:>8} {:>8} {:>8} {:>8} {:>8} {:>8.2} {:>8.2} {:>8.2} {:>8.2} {:>6}",
            name,
            p.push_db,
            analyze::fmt(before.integrated, 2),
            analyze::fmt(before.true_peak(), 2),
            analyze::fmt(after.integrated, 2),
            analyze::fmt(after.true_peak(), 2),
            analyze::fmt(after.sample_peak(), 2),
            out.clip_gr_max_db,
            out.lim_gr_max_db,
            out.clip_gr_mean_db,
            out.lim_gr_mean_db,
            out.clamp_count,
        );
    }
    Ok(())
}

fn analyze(inputs: &[PathBuf], json: bool) -> Result<(), String> {
    let mut results = Vec::with_capacity(inputs.len());
    for input in inputs {
        let audio = wav::read(input)?;
        let channels: Vec<&[f32]> = audio.channels.iter().map(Vec::as_slice).collect();
        let analysis = Analysis::measure(audio.sample_rate, &channels)
            .map_err(|e| format!("{}: {e}", input.display()))?;
        results.push((input.display().to_string(), analysis));
    }
    match (json, results.as_slice()) {
        (true, [(name, a)]) => println!("{}", a.to_json(name)),
        (true, _) => {
            let items: Vec<String> = results.iter().map(|(n, a)| a.to_json(n)).collect();
            println!("[\n  {}\n]", items.join(",\n  "));
        }
        (false, [(name, a)]) => print!("{}", a.to_text(name)),
        (false, _) => {
            println!("{}", analyze::table_header());
            for (name, a) in &results {
                let short = Path::new(name)
                    .file_name()
                    .map_or(name.clone(), |f| f.to_string_lossy().into_owned());
                println!("{}", analyze::table_row(&short, a));
            }
        }
    }
    Ok(())
}

fn bands(input: &Path, outputs: &[PathBuf]) -> Result<(), String> {
    let x = wav::read_stereo(input)?;
    let mut rows = Vec::with_capacity(outputs.len());
    for path in outputs {
        let y = wav::read_stereo(path)?;
        if y.sample_rate != x.sample_rate {
            return Err(format!(
                "{}: {} Hz, but the input has {} Hz",
                path.display(),
                y.sample_rate,
                x.sample_rate
            ));
        }
        let change = bands::compare(x.sample_rate, [&x.left, &x.right], [&y.left, &y.right])
            .map_err(|e| format!("{}: {e}", path.display()))?;
        if change.correlation < bands::WEAK_MATCH {
            eprintln!(
                "warning: {} hardly matches the input (correlation {:.2}); the delay is a guess and the bands may compare different passages",
                path.display(),
                change.correlation
            );
        }
        let lufs = Analysis::measure(y.sample_rate, &[&y.left, &y.right])?.integrated;
        let name = path
            .file_name()
            .map_or_else(String::new, |f| f.to_string_lossy().into_owned());
        rows.push((name, lufs, change));
    }
    let table = |title: &str, values: fn(&bands::BandChange) -> [f64; 5]| {
        println!("{title}");
        print!("{:<28} {:>8} {:>7}", "file", "LUFS", "delay");
        for name in bands::BAND_NAMES {
            print!(" {name:>8}");
        }
        println!();
        for (name, lufs, change) in &rows {
            print!("{name:<28} {:>8} {:>7}", analyze::fmt(*lufs, 2), change.lag);
            for v in values(change) {
                print!(
                    " {:>8}",
                    if v.is_nan() {
                        "-".to_owned()
                    } else {
                        format!("{v:+.2}")
                    }
                );
            }
            println!();
        }
    };
    println!("input: {}", input.display());
    table(
        "band level change, input and output at the same RMS, dB",
        bands::BandChange::re_rms,
    );
    println!();
    table(
        "band level change relative to 0.5-2k, dB",
        bands::BandChange::re_mid,
    );
    Ok(())
}

fn generate(out_dir: &Path, sample_rate: u32, seconds: f64) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    for signal in corpus::corpus(sample_rate, seconds) {
        let path = out_dir.join(signal.file_name);
        wav::write_stereo_f32(&path, sample_rate, &signal.left, &signal.right)?;
        println!("{}  {}", path.display(), signal.description);
    }
    Ok(())
}
