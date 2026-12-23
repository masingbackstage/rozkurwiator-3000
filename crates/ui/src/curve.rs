//! Static transfer curve for the CURVE display, computed in the GUI from parameters with the
//! same `dsp` functions the audio thread's stages are built on
//! ([`rozkurwiator_dsp::saturation::transfer`], [`rozkurwiator_dsp::clipper::transfer`]):
//! the steady-state, low-frequency curve of each stage (no emphasis, memory or DETAIL ride).
//! The display draws the stages as separate steps (saturation, then the clipper fed by the
//! saturation) and the ceiling, which the limiter holds, as the blue lines.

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
    /// ODD/EVEN, 0–100 %: odd only, equal at 50 (on peaks 12 dB over the ceiling), even only.
    pub sat_character: f32,
    /// Saturation mix, 0–100 %.
    pub sat_mix: f32,
    /// Clipper on.
    pub clip_on: bool,
    /// The transparent clip runs: steady signals stop at the threshold, whatever SHAPE and
    /// SYMMETRY say.
    pub clip_transparent: bool,
    /// Clip shape, 0–100 % (100 % is a hard clip).
    pub clip_shape: f32,
    /// Clip symmetry, -100–100 %.
    pub clip_symmetry: f32,
    /// Clipper threshold above the ceiling, dB; 0 puts it at the ceiling. The limiter catches
    /// what the clipper leaves above the ceiling.
    pub clip_offset_db: f32,
}

impl CurveParams {
    /// Linear ceiling.
    pub fn ceiling(&self) -> f32 {
        10f32.powf(self.ceiling_db / 20.0)
    }

    /// The clipper's settings for its static curve (DETAIL does not change it).
    fn clipper(&self) -> ClipperParams {
        ClipperParams {
            on: self.clip_on,
            ceiling_db: self.ceiling_db + self.clip_offset_db,
            shape: if self.clip_transparent {
                100.0
            } else {
                self.clip_shape
            },
            detail: 0.0,
            symmetry: if self.clip_transparent {
                0.0
            } else {
                self.clip_symmetry
            },
        }
    }

    /// Positive and negative clip thresholds after SYMMETRY and the offset, linear.
    pub fn clip_thresholds(&self) -> (f32, f32) {
        let (p, n) = self.clipper().symmetric_thresholds();
        (p as f32, n as f32)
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
        even_odd: p.sat_character,
        mix: p.sat_mix,
        ceiling_db: p.ceiling_db,
        // The drawn curve is the one above FREQ.
        freq_hz: 0.0,
    };
    saturation::transfer(x, &sp)
}

/// Clipper: the SHAPE curve with SYMMETRY's thresholds ([`rozkurwiator_dsp::clipper::transfer`]).
/// The threshold is the ceiling raised by [`CurveParams::clip_offset_db`].
pub fn clipper_curve(x: f32, p: &CurveParams) -> f32 {
    clipper::transfer(x, &p.clipper())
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
            clip_transparent: false,
            clip_shape: 75.0,
            clip_symmetry: 0.0,
            clip_offset_db: 0.0,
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

    /// Drive shapes only the saturation step; SHAPE and SYMMETRY only the clipper step (#17).
    #[test]
    fn each_step_depends_on_its_own_module() {
        let p = params();
        let mut driven = p;
        driven.sat_amount = 90.0;
        let mut shaped = p;
        shaped.clip_shape = 10.0;
        shaped.clip_symmetry = 50.0;
        let mut differs = (false, false);
        for i in -300..=300 {
            let x = i as f32 / 100.0;
            assert_eq!(Transfer::CLIPPER(x, &driven), Transfer::CLIPPER(x, &p));
            assert_eq!(
                Transfer::SATURATION(x, &shaped),
                Transfer::SATURATION(x, &p)
            );
            differs.0 |= Transfer::SATURATION(x, &driven) != Transfer::SATURATION(x, &p);
            differs.1 |= Transfer::CLIPPER(x, &shaped) != Transfer::CLIPPER(x, &p);
        }
        assert_eq!(differs, (true, true));
    }

    #[test]
    fn clip_offset_raises_the_threshold() {
        let mut p = params();
        p.clip_shape = 100.0;
        let (tp, tn) = p.clip_thresholds();
        assert!((tp - p.ceiling()).abs() < 1e-6 && (tn - p.ceiling()).abs() < 1e-6);
        p.clip_offset_db = 3.0;
        let t = p.ceiling() * 10f32.powf(3.0 / 20.0);
        assert!((p.clip_thresholds().0 - t).abs() < 1e-5);
        assert!((Transfer::CLIPPER(4.0, &p) - t).abs() < 1e-5);
        assert!((Transfer::CLIPPER(-4.0, &p) + t).abs() < 1e-5);
    }

    #[test]
    fn off_stages_are_identity() {
        let mut p = params();
        p.sat_on = false;
        p.clip_on = false;
        assert_eq!(Transfer::default().chain(2.5, &p), 2.5);
    }
}
