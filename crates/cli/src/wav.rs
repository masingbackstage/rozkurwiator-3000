//! WAV reading and writing with `hound`, converted to `f32` channels.

use std::path::Path;

use hound::{SampleFormat, WavReader, WavSpec, WavWriter};

/// Deinterleaved audio.
pub struct Audio {
    pub sample_rate: u32,
    pub channels: Vec<Vec<f32>>,
}

/// Stereo audio. Mono files are duplicated to both channels.
pub struct Stereo {
    pub sample_rate: u32,
    pub left: Vec<f32>,
    pub right: Vec<f32>,
}

/// Reads any PCM (8–32 bit integer) or 32-bit float WAV file.
pub fn read(path: &Path) -> Result<Audio, String> {
    let err = |e: hound::Error| format!("{}: {e}", path.display());
    let mut reader = WavReader::open(path).map_err(err)?;
    let spec = reader.spec();
    let n_ch = usize::from(spec.channels);
    if n_ch == 0 {
        return Err(format!("{}: no channels", path.display()));
    }

    let interleaved: Vec<f32> = match spec.sample_format {
        SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<Result<_, _>>()
            .map_err(err)?,
        SampleFormat::Int => {
            let scale = 1.0 / (1u64 << (spec.bits_per_sample - 1)) as f32;
            reader
                .samples::<i32>()
                .map(|s| s.map(|s| s as f32 * scale))
                .collect::<Result<_, _>>()
                .map_err(err)?
        }
    };

    let frames = interleaved.len() / n_ch;
    let mut channels = vec![Vec::with_capacity(frames); n_ch];
    for frame in interleaved.chunks_exact(n_ch) {
        for (ch, &s) in channels.iter_mut().zip(frame) {
            ch.push(s);
        }
    }
    Ok(Audio {
        sample_rate: spec.sample_rate,
        channels,
    })
}

/// Reads a mono or stereo file as stereo.
pub fn read_stereo(path: &Path) -> Result<Stereo, String> {
    let audio = read(path)?;
    let sample_rate = audio.sample_rate;
    let mut channels = audio.channels.into_iter();
    match (channels.next(), channels.next(), channels.next()) {
        (Some(mono), None, None) => Ok(Stereo {
            sample_rate,
            right: mono.clone(),
            left: mono,
        }),
        (Some(left), Some(right), None) => Ok(Stereo {
            sample_rate,
            left,
            right,
        }),
        _ => Err(format!(
            "{}: only mono and stereo files are supported",
            path.display()
        )),
    }
}

/// Writes a 32-bit float stereo WAV file.
pub fn write_stereo_f32(
    path: &Path,
    sample_rate: u32,
    left: &[f32],
    right: &[f32],
) -> Result<(), String> {
    let err = |e: hound::Error| format!("{}: {e}", path.display());
    let spec = WavSpec {
        channels: 2,
        sample_rate,
        bits_per_sample: 32,
        sample_format: SampleFormat::Float,
    };
    let mut writer = WavWriter::create(path, spec).map_err(err)?;
    for (&l, &r) in left.iter().zip(right) {
        writer.write_sample(l).map_err(err)?;
        writer.write_sample(r).map_err(err)?;
    }
    writer.finalize().map_err(err)
}
