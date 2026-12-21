//! `rk3k`: offline processing and analysis of WAV files with the Rozkurwiator 3000 engine.
//!
//! - `rk3k process in.wav out.wav [--push dB --ceiling dB ...]` renders through the engine
//!   and prints loudness and true peak before and after.
//! - `rk3k analyze file.wav...` prints sample peak, true peak, loudness and LRA.
//! - `rk3k gen out_dir` writes the synthetic test corpus.
//! - `rk3k bench` times the engine and the oversampling cascade.

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use rozkurwiator_dsp::{DitherMode, Engine, EngineParams, Oversampling};

mod analyze;
mod bench;
mod corpus;
mod wav;

use analyze::Analysis;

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
    /// Print sample peak, true peak (BS.1770 4x), loudness (integrated, max short-term, max
    /// momentary) and loudness range of WAV files. Several files print as a table.
    Analyze {
        /// WAV files to analyze.
        #[arg(required = true)]
        inputs: Vec<PathBuf>,
        /// Print JSON (an object for one file, an array for several).
        #[arg(long)]
        json: bool,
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

/// Engine parameters. Defaults match the plugin defaults.
#[derive(clap::Args)]
struct ParamArgs {
    /// Push (input gain), dB, 0 to 24.
    #[arg(long, allow_negative_numbers = true)]
    push: Option<f32>,
    /// Output ceiling, dB, -3 to 0.
    #[arg(long, allow_negative_numbers = true)]
    ceiling: Option<f32>,
    /// Output trim, dB, -12 to 0.
    #[arg(long, allow_negative_numbers = true)]
    out_trim: Option<f32>,
    /// Oversampling factor (relative to 48 kHz).
    #[arg(long, value_enum)]
    oversampling: Option<OsArg>,
    /// Output dither.
    #[arg(long, value_enum)]
    dither: Option<DitherArg>,
    /// Disable saturation.
    #[arg(long)]
    no_sat: bool,
    /// Disable the clipper.
    #[arg(long)]
    no_clip: bool,
    /// Disable the limiter (the ceiling still holds).
    #[arg(long)]
    no_lim: bool,
    /// Output only the difference the processing makes.
    #[arg(long)]
    delta: bool,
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

impl ParamArgs {
    fn to_engine_params(&self) -> EngineParams {
        let mut p = EngineParams::default();
        if let Some(v) = self.push {
            p.push_db = v.clamp(0.0, 24.0);
        }
        if let Some(v) = self.ceiling {
            p.ceiling_db = v.clamp(-3.0, 0.0);
        }
        if let Some(v) = self.out_trim {
            p.out_trim_db = v.clamp(-12.0, 0.0);
        }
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
        p.sat_on = !self.no_sat;
        p.clip_on = !self.no_clip;
        p.lim_on = !self.no_lim;
        p.delta = self.delta;
        p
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
        } => process(
            &input,
            &output,
            &params.to_engine_params(),
            block_size as usize,
            !realtime,
        ),
        Command::Analyze { inputs, json } => analyze(&inputs, json),
        Command::Gen {
            out_dir,
            sample_rate,
            seconds,
        } => generate(&out_dir, sample_rate, seconds),
        Command::Bench {
            sample_rate,
            seconds,
            block_size,
        } => {
            bench::run(sample_rate, seconds, block_size as usize);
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
    block_size: usize,
    offline: bool,
) -> Result<(), String> {
    let audio = wav::read_stereo(input)?;
    let frames = audio.left.len();
    let before = Analysis::measure(audio.sample_rate, &[&audio.left, &audio.right]);

    let mut engine = Engine::new();
    engine.prepare(audio.sample_rate as f32, block_size, offline);
    let latency = engine.latency_samples() as usize;

    // Feed `latency` frames of silence after the input and drop the first `latency` output
    // frames, so the output lines up with the input sample for sample.
    let mut left = audio.left;
    let mut right = audio.right;
    left.resize(frames + latency, 0.0);
    right.resize(frames + latency, 0.0);
    for (l, r) in left
        .chunks_mut(block_size)
        .zip(right.chunks_mut(block_size))
    {
        engine.process(l, r, params);
    }
    left.drain(..latency);
    right.drain(..latency);

    wav::write_stereo_f32(output, audio.sample_rate, &left, &right)?;
    let after = Analysis::measure(audio.sample_rate, &[&left, &right]);
    eprintln!(
        "{} → {}: {} frames at {} Hz, latency {} samples, oversampling {}x",
        input.display(),
        output.display(),
        frames,
        audio.sample_rate,
        latency,
        engine.effective_oversampling(params),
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
    Ok(())
}

fn analyze(inputs: &[PathBuf], json: bool) -> Result<(), String> {
    let mut results = Vec::with_capacity(inputs.len());
    for input in inputs {
        let audio = wav::read(input)?;
        let channels: Vec<&[f32]> = audio.channels.iter().map(Vec::as_slice).collect();
        results.push((
            input.display().to_string(),
            Analysis::measure(audio.sample_rate, &channels),
        ));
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

fn generate(out_dir: &Path, sample_rate: u32, seconds: f64) -> Result<(), String> {
    std::fs::create_dir_all(out_dir).map_err(|e| format!("{}: {e}", out_dir.display()))?;
    for signal in corpus::corpus(sample_rate, seconds) {
        let path = out_dir.join(signal.file_name);
        wav::write_stereo_f32(&path, sample_rate, &signal.left, &signal.right)?;
        println!("{}  {}", path.display(), signal.description);
    }
    Ok(())
}
