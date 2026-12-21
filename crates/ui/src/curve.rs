//! Static transfer curve for the CURVE display, computed in the GUI from parameters.
//!
//! TODO(M2/M3): the real saturation (M2) and detail-clipper (M3) curves live in `dsp`. Once they
//! exist, point [`Transfer::SATURATION`] and [`Transfer::CLIPPER`] at thin wrappers around the
//! `dsp` functions. Until then the placeholders below reproduce the mockup's simulation: a
//! normalized biased tanh for saturation and a soft-knee clip at the ceiling.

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
    /// TODO(M2): replace with the `dsp` saturation curve.
    pub const SATURATION: TransferFn = saturation_placeholder;
    /// TODO(M3): replace with the `dsp` clipper curve.
    pub const CLIPPER: TransferFn = clipper_placeholder;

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

/// Placeholder saturation: the mockup's normalized biased tanh with dry/wet mix.
pub fn saturation_placeholder(x: f32, p: &CurveParams) -> f32 {
    if !p.sat_on {
        return x;
    }
    let t = p.ceiling();
    let g = p.sat_amount / 100.0 * 1.2;
    let mix = p.sat_mix / 100.0;
    let wet = if g < 1e-4 {
        x
    } else {
        let b = p.sat_character / 100.0 * 0.35;
        let tb = (g * b).tanh();
        let n = 1.0 / (1.0 - tb * tb);
        t * ((g * (x / t + b)).tanh() - tb) / g * n
    };
    x * (1.0 - mix) + wet * mix
}

/// Placeholder clipper: soft knee starting at `shape` × ceiling, hard clip at 100 %, with a
/// symmetry bias. TODO(M3): replace with the detail clipper's static curve.
pub fn clipper_placeholder(x: f32, p: &CurveParams) -> f32 {
    if !p.clip_on {
        return x;
    }
    let t = p.ceiling();
    let k = (p.clip_shape / 100.0).min(0.999);
    let base = |u: f32| {
        let a = u.abs();
        if a <= k {
            u
        } else {
            let w = 1.0 - k;
            u.signum() * (k + w * ((a - k) / w).tanh())
        }
    };
    let bias = p.clip_symmetry / 100.0 * 0.35;
    let u = x / t;
    let y = if bias != 0.0 {
        base(u + bias) - base(bias)
    } else {
        base(u)
    };
    t * y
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
    fn off_stages_are_identity() {
        let mut p = params();
        p.sat_on = false;
        p.clip_on = false;
        assert_eq!(Transfer::default().chain(2.5, &p), 2.5);
    }
}
