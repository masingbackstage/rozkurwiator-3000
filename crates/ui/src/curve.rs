//! Static transfer curve for the CURVE display, computed in the GUI from parameters with the
//! same `dsp` functions the audio thread's stages are built on
//! ([`rozkurwiator_dsp::saturation::transfer`], [`rozkurwiator_dsp::clipper::transfer`]):
//! the steady-state, low-frequency curve of each stage (no tilt, memory or DETAIL ride),
//! composed in chain order. The display draws the ceiling, which the limiter holds, as the
//! blue lines.

use rozkurwiator_dsp::clipper::{self, ClipperParams};
use rozkurwiator_dsp::saturation::{self, SaturationParams};

/// Parameters the curve depends on, in plain units.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CurveParams {
    /// Output ceiling, dBFS.
    pub ceiling_db: f32,
    /// Saturation on.
    pub sat_on: bool,
    /// Saturation drive, 0–100 %.
    pub sat_amount: f32,
    /// Even/odd balance, 0–100 %.
    pub sat_character: f32,
    /// Saturation mix, 0–100 %.
    pub sat_mix: f32,
    /// Clipper on.
    pub clip_on: bool,
    /// Clip shape, 0–100 % (100 % is a hard clip).
    pub clip_shape: f32,
    /// Clip symmetry, -100–100 %.
    pub clip_symmetry: f32,
}

impl CurveParams {
    /// Linear ceiling.
    pub fn ceiling(&self) -> f32 {
        10f32.powf(self.ceiling_db / 20.0)
    }
}

/// A static nonlinearity: input sample (linear) to output sample.
pub type TransferFn = fn(f32, &CurveParams) -> f32;

/// The two curves the CURVE display draws.
#[derive(Debug, Clone, Copy)]
pub struct Transfer {
    /// Saturation alone.
    pub saturation: TransferFn,
    /// Clipper alone (applied after saturation).
    pub clipper: TransferFn,
}

impl Transfer {
    /// The saturation stage's static curve.
    pub const SATURATION: TransferFn = saturation_curve;
    /// The detail clipper's static curve.
    pub const CLIPPER: TransferFn = clipper_curve;

    /// Saturation followed by the clipper.
    pub fn chain(&self, x: f32, params: &CurveParams) -> f32 {
        (self.clipper)((self.saturation)(x, params), params)
    }
}

impl Default for Transfer {
    fn default() -> Self {
        Self {
            saturation: Self::SATURATION,
            clipper: Self::CLIPPER,
        }
    }
}

/// Saturation: the normalized biased tanh with dry/wet mix
/// ([`rozkurwiator_dsp::saturation::transfer`]).
pub fn saturation_curve(x: f32, p: &CurveParams) -> f32 {
    let sp = SaturationParams {
        on: p.sat_on,
        drive: p.sat_amount,
        tilt_db: 0.0,
        even_odd: p.sat_character,
        mix: p.sat_mix,
        side_db: 0.0,
        mid_side: false,
        ceiling_db: p.ceiling_db,
    };
    saturation::transfer(x, &sp)
}

/// Clipper: the SHAPE curve with SYMMETRY's thresholds ([`rozkurwiator_dsp::clipper::transfer`]).
pub fn clipper_curve(x: f32, p: &CurveParams) -> f32 {
    let cp = ClipperParams {
        on: p.clip_on,
        ceiling_db: p.ceiling_db,
        shape: p.clip_shape,
        detail: 0.0,
        symmetry: p.clip_symmetry,
    };
    clipper::transfer(x, &cp)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params() -> CurveParams {
        CurveParams {
            ceiling_db: -0.1,
            sat_on: true,
            sat_amount: 30.0,
            sat_character: 20.0,
            sat_mix: 100.0,
            clip_on: true,
            clip_shape: 75.0,
            clip_symmetry: 0.0,
        }
    }

    #[test]
    fn small_signals_pass_at_unity() {
        let p = params();
        let tr = Transfer::default();
        let y = tr.chain(1e-3, &p);
        assert!((y / 1e-3 - 1.0).abs() < 0.01, "{y}");
        assert_eq!(tr.chain(0.0, &p), 0.0);
    }

    #[test]
    fn clipper_never_exceeds_the_ceiling() {
        let p = params();
        let tr = Transfer::default();
        for i in -300..=300 {
            let x = i as f32 / 100.0;
            assert!(tr.chain(x, &p).abs() <= p.ceiling() + 1e-6, "{x}");
        }
    }

    #[test]
    fn curves_follow_the_dsp() {
        let p = params();
        // Default drive: 0.9 dB of gain reduction at the ceiling, before Even/Odd.
        let y = Transfer::SATURATION(p.ceiling(), &p);
        assert!(y < p.ceiling() && y > 0.8 * p.ceiling(), "{y}");
        let mut hard = p;
        hard.clip_shape = 100.0;
        assert!((Transfer::CLIPPER(2.0, &hard) - hard.ceiling()).abs() < 1e-6);
        assert_eq!(Transfer::CLIPPER(0.5, &hard), 0.5);
    }

    #[test]
    fn off_stages_are_identity() {
        let mut p = params();
        p.sat_on = false;
        p.clip_on = false;
        assert_eq!(Transfer::default().chain(2.5, &p), 2.5);
    }
}
