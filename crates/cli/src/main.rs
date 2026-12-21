//! `rk3k`: offline processing and analysis of WAV files with the Rozkurwiator 3000 engine.
//!
//! - `rk3k process in.wav out.wav [--push dB --ceiling dB ...]` renders through the engine.
//! - `rk3k analyze file.wav` prints levels (sample peak for now; LUFS and true peak in M1).

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};
use rozkurwiator_dsp::util::lin_to_db;
use rozkurwiator_dsp::{DitherMode, Engine, EngineParams, Oversampling};

mod wav;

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
    /// Print levels of a WAV file.
    Analyze {
        /// WAV file to analyze.
        input: PathBuf,
    },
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
        Command::Analyze { input } => analyze(&input),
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
    eprintln!(
        "{} → {}: {} frames at {} Hz, latency {} samples, oversampling {}x, out peak {:.2} dBFS",
        input.display(),
        output.display(),
        frames,
        audio.sample_rate,
        latency,
        engine.effective_oversampling(params),
        lin_to_db(peak(&left).max(peak(&right))),
    );
    Ok(())
}

fn analyze(input: &Path) -> Result<(), String> {
    let audio = wav::read(input)?;
    println!("file:        {}", input.display());
    println!("sample rate: {} Hz", audio.sample_rate);
    println!("channels:    {}", audio.channels.len());
    let frames = audio.channels.first().map_or(0, Vec::len);
    println!(
        "duration:    {:.3} s ({frames} frames)",
        frames as f64 / f64::from(audio.sample_rate)
    );
    for (i, ch) in audio.channels.iter().enumerate() {
        println!("peak ch{}:    {:.2} dBFS", i + 1, lin_to_db(peak(ch)));
    }
    let overall = audio.channels.iter().map(|c| peak(c)).fold(0.0, f32::max);
    println!("sample peak: {:.2} dBFS", lin_to_db(overall));
    Ok(())
}

fn peak(samples: &[f32]) -> f32 {
    samples.iter().fold(0.0, |m, s| m.max(s.abs()))
}
