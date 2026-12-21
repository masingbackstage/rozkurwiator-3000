//! Dither (M4, PLAN.md §5).
//!
//! - **TPDF** at 24 or 16 bit: the sum of two independent uniform ±½ LSB variables (±1 LSB
//!   triangular), independent per channel, from fixed seeds so renders repeat. The output is
//!   rounded to the target grid: `y = round(x + d)`.
//! - **Shaped 16-bit** at 44.1/48 kHz: error feedback, `v = x − Σ c_k·e[n−1−k]`,
//!   `y = round(v + d)`, `e = y − v`, so the total error `e` (TPDF dither plus rounding,
//!   white with variance LSB²/4) reaches the output through `H(z) = 1 − Σ c_k z^−(k+1)`
//!   (`c_k = F_WEIGHTED[k]`, `k = 0..9`). The
//!   coefficients are SoX's 9-tap F-weighted filter ([`F_WEIGHTED`]). Like SoX, the filter is
//!   used within 5% of its 46 kHz design rate (43.7–48.3 kHz); at any other rate, including
//!   88.2 kHz and above, `Shaped16` falls back to plain 16-bit TPDF.
//! - **Off** passes audio through untouched.
//!
//! Output values lie exactly on the target grid (multiples of 2^−15 or 2^−23), which `f32`
//! represents exactly. Nothing is clipped to the integer range; the limiter keeps the signal
//! below the ceiling by [`Dither::peak_error`], the largest `|y − x|` a mode can produce, so the
//! dithered output never exceeds the ceiling either. Turning dither off in bypass and delta is
//! the engine's job.
//!
//! # Coefficient check
//!
//! [`F_WEIGHTED`] was compared with `fwe44[]` in SoX `src/dither.c` (filter table entry
//! `{46000, fir, 9, 276, fwe44, Shape_f_weighted}`): `2.412, -3.370, 3.937, -4.174, 3.353,
//! -2.205, 1.281, -.569, .0847`. SoX's loop (`src/dither.h`) computes
//! `d -= c[j] · previous_errors[j]` with `previous_errors[0]` the newest error and stores
//! `error = round(d + dither) − d`, which is the recurrence above with `c_k` multiplying
//! `e[n − 1 − k]`.

use crate::params::DitherMode;

/// SoX's 9-tap F-weighted noise-shaping filter (Wannamaker), designed for 46 kHz.
/// `F_WEIGHTED[k]` multiplies `e[n − 1 − k]`.
pub const F_WEIGHTED: [f64; 9] = [
    2.412, -3.370, 3.937, -4.174, 3.353, -2.205, 1.281, -0.569, 0.0847,
];

/// Design rate of [`F_WEIGHTED`], Hz.
pub const F_WEIGHTED_RATE: f32 = 46_000.0;

/// Largest `|e|` in LSB: ±1 LSB of TPDF plus ±½ LSB of rounding.
const MAX_ERROR_LSB: f64 = 1.5;

/// Output dither, stereo. Allocation-free.
#[derive(Debug, Clone)]
pub struct Dither {
    sample_rate: f32,
    mode: DitherMode,
    channels: [ChannelState; 2],
}

#[derive(Debug, Clone, Copy)]
struct ChannelState {
    rng: u64,
    /// `errors[0]` is the newest error `e[n − 1]`, in LSB.
    errors: [f64; 9],
}

const SEEDS: [u64; 2] = [0x9E37_79B9_7F4A_7C15, 0xD1B5_4A32_D192_ED03];

impl ChannelState {
    fn new(seed: u64) -> Self {
        Self {
            rng: seed,
            errors: [0.0; 9],
        }
    }

    /// Uniform in [−½, ½) (xorshift64*).
    #[inline]
    fn uniform(&mut self) -> f64 {
        let mut x = self.rng;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.rng = x;
        let r = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (r >> 11) as f64 * (1.0 / (1u64 << 53) as f64) - 0.5
    }

    #[inline]
    fn tpdf(&mut self) -> f64 {
        self.uniform() + self.uniform()
    }
}

/// Quantizer settings resolved from a mode and sample rate.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Kind {
    Off,
    Tpdf { scale: f64 },
    Shaped { scale: f64 },
}

fn kind(mode: DitherMode, sample_rate: f32) -> Kind {
    const S16: f64 = 32_768.0;
    const S24: f64 = 8_388_608.0;
    match mode {
        DitherMode::Off => Kind::Off,
        DitherMode::Tpdf24 => Kind::Tpdf { scale: S24 },
        DitherMode::Tpdf16 => Kind::Tpdf { scale: S16 },
        DitherMode::Shaped16 if shaping_available(sample_rate) => Kind::Shaped { scale: S16 },
        DitherMode::Shaped16 => Kind::Tpdf { scale: S16 },
    }
}

/// Whether `Shaped16` shapes at `sample_rate` (within 5% of 46 kHz, as in SoX).
pub fn shaping_available(sample_rate: f32) -> bool {
    ((sample_rate - F_WEIGHTED_RATE) / F_WEIGHTED_RATE).abs() <= 0.05
}

impl Dither {
    /// Dither for `sample_rate`, mode [`DitherMode::Off`].
    pub fn new(sample_rate: f32) -> Self {
        Self {
            sample_rate,
            mode: DitherMode::Off,
            channels: [ChannelState::new(SEEDS[0]), ChannelState::new(SEEDS[1])],
        }
    }

    /// Changes the mode. Clears the error history when the mode changes. Real-time safe.
    pub fn set_mode(&mut self, mode: DitherMode) {
        if mode != self.mode {
            self.mode = mode;
            for ch in &mut self.channels {
                ch.errors = [0.0; 9];
            }
        }
    }

    /// The current mode.
    pub fn mode(&self) -> DitherMode {
        self.mode
    }

    /// Restores the initial state (seeds and error history). Real-time safe.
    pub fn reset(&mut self) {
        self.channels = [ChannelState::new(SEEDS[0]), ChannelState::new(SEEDS[1])];
    }

    /// The largest `|y − x|` that `mode` can add at `sample_rate`, linear full scale: 1.5 LSB
    /// for TPDF, `1.5 · (1 + Σ|c_k|)` LSB when shaping (about 33.6 LSB at 16 bit, 0.0089 dB
    /// at 0 dBFS). The limiter lowers its target by this much.
    pub fn peak_error(mode: DitherMode, sample_rate: f32) -> f32 {
        let lsb_bound = |scale: f64, gain: f64| (MAX_ERROR_LSB * gain / scale) as f32;
        match kind(mode, sample_rate) {
            Kind::Off => 0.0,
            Kind::Tpdf { scale } => lsb_bound(scale, 1.0),
            Kind::Shaped { scale } => {
                let gain = 1.0 + F_WEIGHTED.iter().map(|c| c.abs()).sum::<f64>();
                lsb_bound(scale, gain)
            }
        }
    }

    /// Dithers and quantizes a stereo block in place. Real-time safe.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let k = kind(self.mode, self.sample_rate);
        for (ch, buf) in self.channels.iter_mut().zip([left, right]) {
            match k {
                Kind::Off => {}
                Kind::Tpdf { scale } => {
                    let inv = 1.0 / scale;
                    for s in buf.iter_mut() {
                        let v = f64::from(*s) * scale;
                        *s = ((v + ch.tpdf()).round() * inv) as f32;
                    }
                }
                Kind::Shaped { scale } => {
                    let inv = 1.0 / scale;
                    for s in buf.iter_mut() {
                        let fb: f64 = F_WEIGHTED.iter().zip(&ch.errors).map(|(c, e)| c * e).sum();
                        let v = f64::from(*s) * scale - fb;
                        let y = (v + ch.tpdf()).round();
                        ch.errors.copy_within(0..8, 1);
                        ch.errors[0] = y - v;
                        *s = (y * inv) as f32;
                    }
                }
            }
        }
    }
}
