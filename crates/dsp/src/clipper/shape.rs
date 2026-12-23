//! The SHAPE curve family: a hard clip convolved with a Gaussian of width σ, normalized to
//! unit slope at the origin (PLAN.md §3).
//!
//! ```text
//! F_σ(v) = clip(v) + σ·(ρ((v + 1)/σ) − ρ((v − 1)/σ)),   ρ(z) = φ(z) − |z|·Φ(−|z|)
//! f_σ(u) = F_σ(κ·u),                                    κ = 1 / erf(1 / (σ·√2))
//! ```
//!
//! `f_σ(0) = 0`, `f_σ'(0) = 1`, `|f_σ| < 1`, and `f_σ` reaches ±1 (to `f64` precision) at
//! `κ·|u| = 1 + 8σ`. σ = 0 is the hard clip; σ ≈ 0.98 (SHAPE 0%) is close to an erf curve.
//! SHAPE 100% is σ ≈ 0.049, the hardest knee, not the hard clip (#56); σ = 0 is still built
//! (for tests and references).
//!
//! The clipper runs in residual form, so it needs the residual `g(u) = f(u) − u` and, for
//! first-order antiderivative anti-aliasing (ADAA1), its antiderivative
//! `G(u) = ∫₀ᵘ g = F1(κu)/κ − u²/2 − const`, where
//!
//! ```text
//! F1(v) = C1(v) + σ²·(P((v + 1)/σ) − P((v − 1)/σ)),   C1(v) = v²/2 (|v| ≤ 1), |v| − ½ (else)
//! P(z)  = Q(z) (z ≤ 0),  ½ − Q(−z) (z > 0),           Q(z) = ((z² + 1)·Φ(z) + z·φ(z)) / 2
//! ```
//!
//! [`ShapeTables`] samples `G`, `g` and `g'` on 4097 points of `0 ≤ u ≤ (1 + 8σ)/κ` and
//! interpolates both `G` (from `G`, `g`) and `g` (from `g`, `g'`) with cubic Hermite
//! polynomials in `f64`. Beyond the table the curve is exactly ±1, and below
//! `κ·|u| = 1 − 8σ` (where the residual is under 1e-16 of the threshold) it is exactly `u`:
//! the nodes there are zero, so a signal that stays below passes bit-exactly. The hard clip
//! (σ = 0) uses closed forms instead of a table.

use super::sigma_table::SIGMA_BY_SHAPE;

/// σ below this is treated as the hard clip. At σ = 0.001 the curve differs from the hard
/// clip by at most 0.0004 (−68 dB re threshold), only right at the knee.
pub const SIGMA_MIN: f64 = 1e-3;

/// Number of table intervals. The table holds `POINTS + 1` nodes.
pub const POINTS: usize = 4096;

/// The curve is flat (±1) beyond `κ·|u| = 1 + TAIL_SIGMAS·σ`; the Gaussian tail there is
/// below 1e-15.
const TAIL_SIGMAS: f64 = 8.0;

const SQRT_2: f64 = std::f64::consts::SQRT_2;
const FRAC_1_SQRT_2PI: f64 = 0.398_942_280_401_432_7;
const FRAC_2_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;

/// σ for a SHAPE setting in percent (`0..=100`), by linear interpolation in the measured
/// table (`tools/clipper/shape_sigma.py`). Values below [`SIGMA_MIN`] return exactly 0, but
/// no SHAPE reaches the hard clip: SHAPE 100% is the hardest knee, σ ≈ 0.049 (#56). NaN reads
/// as 100, so a broken value cannot reach the output.
pub fn sigma_for_shape(shape_pct: f32) -> f64 {
    let s = if shape_pct.is_nan() {
        100.0
    } else {
        f64::from(shape_pct).clamp(0.0, 100.0)
    };
    let i = (s.floor() as usize).min(SIGMA_BY_SHAPE.len() - 2);
    let t = s - i as f64;
    let sigma = SIGMA_BY_SHAPE[i] + t * (SIGMA_BY_SHAPE[i + 1] - SIGMA_BY_SHAPE[i]);
    if sigma < SIGMA_MIN { 0.0 } else { sigma }
}

/// Complementary error function, `f64`, absolute error below about 1e-15.
///
/// `std`'s `erfc` is unstable in Rust 1.98, so this uses the positive-term series
/// `erf(x) = 2/√π · e^(−x²) · Σ (2x²)ⁿ·x / (1·3·…·(2n+1))` below 2.5 and a continued fraction
/// above. Only used off the audio thread (table builds, the GUI curve).
pub fn erfc(x: f64) -> f64 {
    if x < 0.0 {
        return 2.0 - erfc(-x);
    }
    if x < 2.5 {
        let x2 = x * x;
        let mut term = x;
        let mut sum = x;
        let mut n = 0.0;
        while term > sum * 1e-17 {
            n += 1.0;
            term *= 2.0 * x2 / (2.0 * n + 1.0);
            sum += term;
        }
        1.0 - FRAC_2_SQRT_PI * (-x2).exp() * sum
    } else {
        // erfc(x) = e^(−x²)/√π · 1/(x + (1/2)/(x + (2/2)/(x + (3/2)/(x + …))))
        let mut t = x;
        for k in (1..=60).rev() {
            t = x + 0.5 * f64::from(k) / t;
        }
        FRAC_2_SQRT_PI * 0.5 * (-x * x).exp() / t
    }
}

/// Standard normal density.
#[inline]
fn phi(z: f64) -> f64 {
    FRAC_1_SQRT_2PI * (-0.5 * z * z).exp()
}

/// Standard normal CDF.
#[inline]
fn big_phi(z: f64) -> f64 {
    0.5 * erfc(-z / SQRT_2)
}

/// `ρ(z) = φ(z) − |z|·Φ(−|z|)`: the Gaussian-smoothed ramp's excess, `E[max(z + Z, 0)] − max(z, 0)`.
fn rho(z: f64) -> f64 {
    let a = z.abs();
    phi(a) - a * big_phi(-a)
}

/// `Q(z) = ((z² + 1)·Φ(z) + z·φ(z)) / 2`, stable for `z ≤ 0`.
fn q_neg(z: f64) -> f64 {
    ((z * z + 1.0) * big_phi(z) + z * phi(z)) / 2.0
}

/// Antiderivative of [`rho`] with `P(−∞) = 0`.
fn p_anti(z: f64) -> f64 {
    if z <= 0.0 { q_neg(z) } else { 0.5 - q_neg(-z) }
}

/// `κ = 1 / erf(1 / (σ√2))`, which gives the curve unit slope at the origin.
pub fn kappa(sigma: f64) -> f64 {
    if sigma <= 0.0 {
        1.0
    } else {
        1.0 / (1.0 - erfc(1.0 / (sigma * SQRT_2)))
    }
}

/// The curve `f_σ(u)` in closed form (unit threshold). For the GUI and tests; the audio path
/// uses [`ShapeTables`].
pub fn curve(u: f64, sigma: f64) -> f64 {
    if sigma <= 0.0 {
        return u.clamp(-1.0, 1.0);
    }
    let v = kappa(sigma) * u;
    v.clamp(-1.0, 1.0) + sigma * (rho((v + 1.0) / sigma) - rho((v - 1.0) / sigma))
}

/// Values of the residual at `u ≥ 0` for σ > 0: `(G(u) + const, g(u), g'(u))`.
fn residual_closed_form(u: f64, sigma: f64, kappa: f64) -> [f64; 3] {
    let v = kappa * u;
    let a = (v + 1.0) / sigma;
    let b = (v - 1.0) / sigma;
    let f = v.clamp(-1.0, 1.0) + sigma * (rho(a) - rho(b));
    // F'(v) = Φ(a) − Φ(b), written as Φ(−b) − Φ(−a) to avoid cancellation for v ≫ 1.
    let df = big_phi(-b) - big_phi(-a);
    let c1 = if v.abs() <= 1.0 {
        0.5 * v * v
    } else {
        v.abs() - 0.5
    };
    let f1 = c1 + sigma * sigma * (p_anti(a) - p_anti(b));
    [f1 / kappa - 0.5 * u * u, f - u, kappa * df - 1.0]
}

/// Cubic Hermite interpolation on the unit interval.
#[inline]
pub(crate) fn hermite(p0: f64, m0: f64, p1: f64, m1: f64, t: f64) -> f64 {
    // Horner form of the cubic Hermite basis.
    let d = p1 - p0;
    let c2 = 3.0 * d - 2.0 * m0 - m1;
    let c3 = m0 + m1 - 2.0 * d;
    p0 + t * (m0 + t * (c2 + t * c3))
}

/// Lookup tables for one curve of the family: the residual `g(u) = f(u) − u` and its
/// antiderivative `G(u)` (`G(0) = 0`), unit threshold.
///
/// Building samples the closed forms at 4097 points (about a millisecond); do it off the
/// audio thread with [`ShapeTables::new`] and hand the result to
/// [`DetailClipper::install_shape_tables`](super::DetailClipper::install_shape_tables), or
/// rebuild an existing instance in place with [`ShapeTables::rebuild`], which does not
/// allocate.
#[derive(Debug, Clone)]
pub struct ShapeTables {
    sigma: f64,
    /// Table spacing and its inverse.
    h: f64,
    inv_h: f64,
    /// End of the table; beyond it `f = ±1`.
    u_max: f64,
    /// `G(u_max)`.
    g_tail: f64,
    /// `(G, g, g')` at `u = i·h`.
    nodes: Vec<[f64; 3]>,
}

impl ShapeTables {
    /// Builds the tables for σ (`0` or below [`SIGMA_MIN`] gives the hard clip). Allocates.
    pub fn new(sigma: f64) -> Self {
        let mut t = Self {
            sigma: 0.0,
            h: 1.0,
            inv_h: 1.0,
            u_max: 1.0,
            g_tail: 0.0,
            nodes: vec![[0.0; 3]; POINTS + 1],
        };
        t.rebuild(sigma);
        t
    }

    /// Builds the tables for a SHAPE setting in percent. Allocates.
    pub fn for_shape(shape_pct: f32) -> Self {
        Self::new(sigma_for_shape(shape_pct))
    }

    /// Rebuilds in place for a new σ. Does not allocate, but costs about 30 000 `exp`/`erfc`
    /// evaluations.
    pub fn rebuild(&mut self, sigma: f64) {
        let sigma = if sigma < SIGMA_MIN { 0.0 } else { sigma };
        self.sigma = sigma;
        if sigma == 0.0 {
            // Closed forms are used; the table is unused.
            self.u_max = 1.0;
            self.g_tail = 0.0;
            return;
        }
        let k = kappa(sigma);
        self.u_max = (1.0 + TAIL_SIGMAS * sigma) / k;
        self.h = self.u_max / POINTS as f64;
        self.inv_h = 1.0 / self.h;
        let origin = residual_closed_form(0.0, sigma, k)[0];
        // Below the lower tail the residual is under 1e-16 and `G` only rounding noise: zero
        // them, so the curve is exactly linear there.
        let u_lin = (1.0 - TAIL_SIGMAS * sigma) / k;
        for (i, node) in self.nodes.iter_mut().enumerate() {
            let u = i as f64 * self.h;
            *node = if u <= u_lin {
                [0.0; 3]
            } else {
                let [big_g, g, dg] = residual_closed_form(u, sigma, k);
                [big_g - origin, g, dg]
            };
        }
        // Make the tail exact: f = 1 from u_max on.
        let last = &mut self.nodes[POINTS];
        last[1] = 1.0 - self.u_max;
        last[2] = -1.0;
        self.g_tail = last[0];
    }

    /// σ of this curve (0 for the hard clip).
    pub fn sigma(&self) -> f64 {
        self.sigma
    }

    /// Whether this is the hard clip.
    pub fn is_hard(&self) -> bool {
        self.sigma == 0.0
    }

    #[inline]
    fn locate(&self, a: f64) -> (usize, f64) {
        let x = a * self.inv_h;
        let i = (x as usize).min(POINTS - 1);
        (i, x - i as f64)
    }

    /// Residual `g(u) = f(u) − u` at unit threshold.
    #[inline]
    pub fn residual(&self, u: f64) -> f64 {
        let a = u.abs();
        if a >= self.u_max {
            return u.signum() - u;
        }
        if self.sigma == 0.0 {
            return 0.0;
        }
        let (i, t) = self.locate(a);
        let [_, g0, d0] = self.nodes[i];
        let [_, g1, d1] = self.nodes[i + 1];
        let g = hermite(g0, d0 * self.h, g1, d1 * self.h, t);
        if u < 0.0 { -g } else { g }
    }

    /// Antiderivative `G(u)` of [`ShapeTables::residual`], `G(0) = 0`, even in `u`.
    #[inline]
    pub fn antiderivative(&self, u: f64) -> f64 {
        let a = u.abs();
        if a >= self.u_max {
            // ∫ (1 − u) du from u_max.
            let d = a - self.u_max;
            return self.g_tail + d * (1.0 - self.u_max) - 0.5 * d * d;
        }
        if self.sigma == 0.0 {
            return 0.0;
        }
        let (i, t) = self.locate(a);
        let [p0, g0, _] = self.nodes[i];
        let [p1, g1, _] = self.nodes[i + 1];
        hermite(p0, g0 * self.h, p1, g1 * self.h, t)
    }
}

impl ShapeTables {
    /// The asymmetric clip antiderivative `c²·G(b/c)` (`c = c₊` for `b ≥ 0`, else `c₋`) for
    /// every sample: `out[j]` from `b[j]`, `cp[j]`, `cn[j]`. Bit-identical to the scalar
    /// [`clip_antiderivative`] (the AVX2 path does the same operations in the same order).
    pub(crate) fn clip_antiderivative_block(
        &self,
        b: &[f64],
        cp: &[f64],
        cn: &[f64],
        out: &mut [f64],
    ) {
        let n = out.len();
        let (b, cp, cn) = (&b[..n], &cp[..n], &cn[..n]);
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2() {
            // SAFETY: AVX2 is available (runtime check).
            unsafe { self.clip_antiderivative_avx2(b, cp, cn, out) };
            return;
        }
        for (((o, &b), &cp), &cn) in out.iter_mut().zip(b).zip(cp).zip(cn) {
            *o = clip_antiderivative(b, cp, cn, self);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn clip_antiderivative_avx2(&self, b: &[f64], cp: &[f64], cn: &[f64], out: &mut [f64]) {
        use std::arch::x86_64::*;
        let n = out.len();
        assert!(b.len() >= n && cp.len() >= n && cn.len() >= n);
        assert_eq!(self.nodes.len(), POINTS + 1);
        let zero = _mm256_setzero_pd();
        let half = _mm256_set1_pd(0.5);
        let one = _mm256_set1_pd(1.0);
        let sign = _mm256_set1_pd(-0.0);
        let inv_h = _mm256_set1_pd(self.inv_h);
        let h = _mm256_set1_pd(self.h);
        let u_max = _mm256_set1_pd(self.u_max);
        let g_tail = _mm256_set1_pd(self.g_tail);
        let slope = _mm256_set1_pd(1.0 - self.u_max);
        // Clamp before the integer conversion (out-of-range lanes use the tail form).
        let big = _mm256_set1_pd(1e9);
        let last = _mm_set1_epi32((POINTS - 1) as i32);
        let base = self.nodes.as_ptr().cast::<f64>();
        let hard = self.is_hard();
        let mut j = 0;
        while j + 4 <= n {
            // SAFETY: `j + 4 <= n` and every slice is at least `n` long; gather indices are
            // clamped to `0..=3·(POINTS − 1) + 4`, inside `nodes` (`POINTS + 1` nodes of 3).
            unsafe {
                let bv = _mm256_loadu_pd(b.as_ptr().add(j));
                let ge = _mm256_cmp_pd::<_CMP_GE_OQ>(bv, zero);
                let c = _mm256_blendv_pd(
                    _mm256_loadu_pd(cn.as_ptr().add(j)),
                    _mm256_loadu_pd(cp.as_ptr().add(j)),
                    ge,
                );
                let u = _mm256_div_pd(bv, c);
                let a = _mm256_andnot_pd(sign, u);
                let cc = _mm256_mul_pd(c, c);
                let r = if hard {
                    let v = _mm256_sub_pd(
                        _mm256_sub_pd(a, half),
                        _mm256_mul_pd(_mm256_mul_pd(half, u), u),
                    );
                    let inside = _mm256_cmp_pd::<_CMP_LE_OQ>(a, one);
                    _mm256_andnot_pd(inside, _mm256_mul_pd(cc, v))
                } else {
                    let x = _mm256_mul_pd(a, inv_h);
                    let i = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_min_pd(x, big)), last);
                    let t = _mm256_sub_pd(x, _mm256_cvtepi32_pd(i));
                    let idx = _mm_add_epi32(_mm_add_epi32(i, i), i);
                    let p0 = _mm256_i32gather_pd::<8>(base, idx);
                    let g0 = _mm256_i32gather_pd::<8>(base.add(1), idx);
                    let p1 = _mm256_i32gather_pd::<8>(base.add(3), idx);
                    let g1 = _mm256_i32gather_pd::<8>(base.add(4), idx);
                    let table = hermite_avx2(p0, _mm256_mul_pd(g0, h), p1, _mm256_mul_pd(g1, h), t);
                    let d = _mm256_sub_pd(a, u_max);
                    let tail = _mm256_sub_pd(
                        _mm256_add_pd(g_tail, _mm256_mul_pd(d, slope)),
                        _mm256_mul_pd(_mm256_mul_pd(half, d), d),
                    );
                    let beyond = _mm256_cmp_pd::<_CMP_GE_OQ>(a, u_max);
                    _mm256_mul_pd(cc, _mm256_blendv_pd(table, tail, beyond))
                };
                _mm256_storeu_pd(out.as_mut_ptr().add(j), r);
            }
            j += 4;
        }
        for k in j..n {
            out[k] = clip_antiderivative(b[k], cp[k], cn[k], self);
        }
    }
}

/// The asymmetric clip residual `c·g(b/c)` (`c = c₊` for `b ≥ 0`, else `c₋`).
#[inline]
pub(crate) fn clip_residual(b: f64, cp: f64, cn: f64, tab: &ShapeTables) -> f64 {
    let c = if b >= 0.0 { cp } else { cn };
    if tab.is_hard() {
        b.clamp(-c, c) - b
    } else {
        c * tab.residual(b / c)
    }
}

/// Antiderivative of [`clip_residual`]. Continuous at 0 because `G(0) = 0`.
#[inline]
pub(crate) fn clip_antiderivative(b: f64, cp: f64, cn: f64, tab: &ShapeTables) -> f64 {
    let c = if b >= 0.0 { cp } else { cn };
    let u = b / c;
    if tab.is_hard() {
        let a = u.abs();
        if a <= 1.0 {
            0.0
        } else {
            c * c * (a - 0.5 - 0.5 * u * u)
        }
    } else {
        c * c * tab.antiderivative(u)
    }
}

/// [`hermite`] on four lanes, same operations in the same order.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn hermite_avx2(
    p0: std::arch::x86_64::__m256d,
    m0: std::arch::x86_64::__m256d,
    p1: std::arch::x86_64::__m256d,
    m1: std::arch::x86_64::__m256d,
    t: std::arch::x86_64::__m256d,
) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let two = _mm256_set1_pd(2.0);
    let three = _mm256_set1_pd(3.0);
    let d = _mm256_sub_pd(p1, p0);
    let c2 = _mm256_sub_pd(
        _mm256_sub_pd(_mm256_mul_pd(three, d), _mm256_mul_pd(two, m0)),
        m1,
    );
    let c3 = _mm256_sub_pd(_mm256_add_pd(m0, m1), _mm256_mul_pd(two, d));
    _mm256_add_pd(
        p0,
        _mm256_mul_pd(
            t,
            _mm256_add_pd(
                m0,
                _mm256_mul_pd(t, _mm256_add_pd(c2, _mm256_mul_pd(t, c3))),
            ),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(clippy::excessive_precision)]
    fn erfc_matches_reference_values() {
        // Values from mpmath.
        let cases = [
            (0.0, 1.0),
            (0.1, 0.887_537_083_981_715_1),
            (0.5, 0.479_500_122_186_953_5),
            (1.0, 0.157_299_207_050_285_13),
            (2.0, 0.004_677_734_981_047_266),
            (2.4999, 4.071_699_003_334_514e-4),
            (2.5, 4.069_520_174_449_590e-4),
            (3.0, 2.209_049_699_858_544e-5),
            (5.0, 1.537_459_794_428_035e-12),
            (-1.0, 1.842_700_792_949_715),
        ];
        for (x, want) in cases {
            let got = erfc(x);
            assert!(
                (got - want).abs() <= 1e-15_f64.max(want * 1e-13),
                "erfc({x}) = {got}, want {want}"
            );
        }
    }

    #[test]
    fn sigma_table_endpoints() {
        // SHAPE 100% is the hardest knee, not the hard clip (#56); the bend at 97% leaves
        // the lower settings as they were.
        assert!((sigma_for_shape(100.0) - 0.0486).abs() < 1e-3);
        assert_eq!(sigma_for_shape(f32::NAN), sigma_for_shape(100.0));
        assert!((sigma_for_shape(97.0) - 0.0615).abs() < 1e-3);
        assert!((sigma_for_shape(75.0) - 0.2219).abs() < 1e-3);
        assert!((sigma_for_shape(0.0) - 0.98).abs() < 0.01);
        // Monotone: smoother at lower SHAPE.
        let mut prev = f64::INFINITY;
        for s in 0..=100 {
            let sigma = sigma_for_shape(s as f32);
            assert!(sigma <= prev);
            prev = sigma;
        }
    }

    #[test]
    fn curve_has_unit_slope_and_saturates() {
        for sigma in [0.0, 0.05, 0.2219, 0.98] {
            let d = 1e-6;
            let slope = (curve(d, sigma) - curve(-d, sigma)) / (2.0 * d);
            assert!((slope - 1.0).abs() < 1e-6, "σ {sigma}: slope {slope}");
            assert!((curve(20.0, sigma) - 1.0).abs() < 1e-12);
            assert!((curve(-20.0, sigma) + 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn tables_match_closed_form() {
        for sigma in [0.002, 0.0334, 0.0486, 0.2219, 0.4, 0.98] {
            let t = ShapeTables::new(sigma);
            let k = kappa(sigma);
            let origin = residual_closed_form(0.0, sigma, k)[0];
            let mut max_g: f64 = 0.0;
            let mut max_big: f64 = 0.0;
            for i in 0..20_000 {
                let u = -3.0 + 6.0 * (i as f64 + 0.37) / 20_000.0;
                let [big, g, _] = residual_closed_form(u.abs(), sigma, k);
                let g = if u < 0.0 { -g } else { g };
                max_g = max_g.max((t.residual(u) - g).abs());
                max_big = max_big.max((t.antiderivative(u) - (big - origin)).abs());
            }
            assert!(max_g < 1e-9, "σ {sigma}: residual error {max_g:e}");
            assert!(
                max_big < 1e-12,
                "σ {sigma}: antiderivative error {max_big:e}"
            );
        }
    }

    #[test]
    fn hardest_knee_is_exactly_linear_below_its_tail() {
        // SHAPE 100%: bit-exact up to 1 − 8σ ≈ 0.61 (−4.3 dB re threshold), so a signal
        // that stays there passes unchanged.
        let sigma = sigma_for_shape(100.0);
        let t = ShapeTables::new(sigma);
        let u_lin = (1.0 - TAIL_SIGMAS * sigma) / kappa(sigma);
        assert!(u_lin > 0.6, "{u_lin}");
        let h = t.h;
        for i in 0..=1000 {
            // Up to the last zero node (the interval past it interpolates towards the knee).
            let u = (u_lin - h) * i as f64 / 1000.0;
            assert_eq!(t.residual(u), 0.0, "u {u}");
            assert_eq!(t.residual(-u), 0.0, "u {u}");
            assert_eq!(t.antiderivative(u), 0.0, "u {u}");
        }
    }

    #[test]
    fn antiderivative_differentiates_to_residual() {
        for sigma in [0.0, 0.05, 0.2219, 0.98] {
            let t = ShapeTables::new(sigma);
            let d = 1e-5;
            for i in 0..2000 {
                let u = -4.0 + 8.0 * (i as f64 + 0.5) / 2000.0;
                let num = (t.antiderivative(u + d) - t.antiderivative(u - d)) / (2.0 * d);
                assert!(
                    (num - t.residual(u)).abs() < 1e-7,
                    "σ {sigma}, u {u}: {num} vs {}",
                    t.residual(u)
                );
            }
        }
    }

    #[test]
    fn hard_clip_closed_forms() {
        let t = ShapeTables::new(0.0);
        assert!(t.is_hard());
        assert_eq!(t.residual(0.5), 0.0);
        assert_eq!(t.residual(1.5), -0.5);
        assert_eq!(t.residual(-1.5), 0.5);
        assert_eq!(t.antiderivative(0.9), 0.0);
        // |u| − ½ − u²/2 at u = 2: 2 − 0.5 − 2 = −0.5.
        assert!((t.antiderivative(2.0) + 0.5).abs() < 1e-15);
        assert!((t.antiderivative(-2.0) + 0.5).abs() < 1e-15);
    }
}
