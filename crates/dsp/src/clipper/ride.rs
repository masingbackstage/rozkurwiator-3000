//! Lookup table for the ride's nonlinearity `r·tanh(h/r)` and its ADAA1 antiderivative.
//!
//! `ln cosh` and `tanh` cost two transcendental calls per oversampled sample, which was the
//! largest single cost of the clipper at 8x. The table holds `L(u) = ln cosh u`, `tanh u` and
//! `sech² u` at 4097 points on `[0, 20]` and interpolates with cubic Hermite (value and
//! derivative at both nodes), so both functions are accurate to about 1e-11; above 20 the
//! closed forms `|u| − ln 2` and `±1` are exact in f64.

use super::shape::hermite;

/// Table range in `u = h/r`.
const U_MAX: f64 = 20.0;
/// Intervals in the table.
const POINTS: usize = 4096;

/// `ln cosh`, `tanh` and `sech²` at 4097 points. Allocates once in [`RideTable::new`].
#[derive(Debug, Clone)]
pub struct RideTable {
    inv_h: f64,
    h: f64,
    /// `[ln cosh u, tanh u, sech² u]`.
    nodes: Vec<[f64; 3]>,
}

impl Default for RideTable {
    fn default() -> Self {
        Self::new()
    }
}

impl RideTable {
    /// Builds the table.
    pub fn new() -> Self {
        let h = U_MAX / POINTS as f64;
        let nodes = (0..=POINTS)
            .map(|i| {
                let u = i as f64 * h;
                let t = u.tanh();
                let l = u + (-2.0 * u).exp().ln_1p() - std::f64::consts::LN_2;
                [l, t, 1.0 - t * t]
            })
            .collect();
        Self {
            inv_h: 1.0 / h,
            h,
            nodes,
        }
    }

    #[inline]
    fn locate(&self, a: f64) -> (usize, f64) {
        let x = a * self.inv_h;
        let i = (x as usize).min(POINTS - 1);
        (i, x - i as f64)
    }

    /// `ln cosh u`.
    #[inline]
    pub fn ln_cosh(&self, u: f64) -> f64 {
        let a = u.abs();
        if a >= U_MAX {
            return a - std::f64::consts::LN_2;
        }
        let (i, t) = self.locate(a);
        let [l0, t0, _] = self.nodes[i];
        let [l1, t1, _] = self.nodes[i + 1];
        hermite(l0, t0 * self.h, l1, t1 * self.h, t)
    }

    /// `tanh u`.
    #[inline]
    pub fn tanh(&self, u: f64) -> f64 {
        let a = u.abs();
        let v = if a >= U_MAX {
            1.0
        } else {
            let (i, t) = self.locate(a);
            let [_, t0, d0] = self.nodes[i];
            let [_, t1, d1] = self.nodes[i + 1];
            hermite(t0, d0 * self.h, t1, d1 * self.h, t)
        };
        if u < 0.0 { -v } else { v }
    }

    /// The ride's residual `q(h) = h − r·tanh(h/r)`, with `inv_r = 1/r`.
    #[inline]
    pub fn residual(&self, h: f64, r: f64, inv_r: f64) -> f64 {
        h - r * self.tanh(h * inv_r)
    }

    /// Antiderivative of [`RideTable::residual`]: `Q(h) = h²/2 − r²·ln cosh(h/r)`.
    #[inline]
    pub fn antiderivative(&self, h: f64, r: f64, inv_r: f64) -> f64 {
        0.5 * h * h - r * r * self.ln_cosh(h * inv_r)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln_cosh(u: f64) -> f64 {
        let a = u.abs();
        a + (-2.0 * a).exp().ln_1p() - std::f64::consts::LN_2
    }

    #[test]
    fn matches_closed_forms() {
        let t = RideTable::new();
        let (mut el, mut et) = (0.0f64, 0.0f64);
        for i in 0..200_001 {
            let u = -25.0 + 50.0 * i as f64 / 200_000.0 + 1e-7;
            el = el.max((t.ln_cosh(u) - ln_cosh(u)).abs());
            et = et.max((t.tanh(u) - u.tanh()).abs());
        }
        assert!(el < 1e-11, "ln cosh error {el:e}");
        assert!(et < 1e-10, "tanh error {et:e}");
    }

    #[test]
    fn antiderivative_differentiates_to_residual() {
        let t = RideTable::new();
        let r = 0.3;
        let d = 1e-5;
        for i in 0..2000 {
            let h = -3.0 + 6.0 * (i as f64 + 0.5) / 2000.0;
            let num = (t.antiderivative(h + d, r, 1.0 / r) - t.antiderivative(h - d, r, 1.0 / r))
                / (2.0 * d);
            assert!((num - t.residual(h, r, 1.0 / r)).abs() < 1e-7);
        }
    }
}
