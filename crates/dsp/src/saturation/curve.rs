//! The saturation curve, its antiderivative and first-order ADAA (PLAN.md §2).
//!
//! In normalized units (`u = x / T`, `T` = ceiling) the curve is
//!
//! ```text
//! f(u) = (tanh(g·u + a) − t) / (g·(1 − t²)),   t = tanh(a)
//!      = φ(g·u) / g,   φ(v) = tanh v / (1 + t·tanh v)   (same function, no cancellation)
//! ```
//!
//! so `f(0) = 0`, `f'(0) = 1` and, for `t > 0`, the positive half-wave compresses more than
//! the negative one (even harmonics). Its Taylor series is
//! `u − t·g·u² − (1 − 3t²)·g²·u³/3 + …`, so `t = 1/√3 ≈ 0.577` cancels the cubic term.
//!
//! The processing runs the *residual* `ψ(v) = φ(v) − v` (what the saturation adds to the
//! signal) in the `v = g·u` domain, so drive and ceiling are only gains around a fixed shape
//! ([`Shape`]). Its antiderivative is
//!
//! ```text
//! Ψ(v) = L(v) / (1 − t²) − v²/2,   L(v) = ln cosh(a + v) − ln cosh(a) − t·v
//! ```
//!
//! `L(v)` is evaluated as `ln1p(cosh v − 1 + t·sinh v) − t·v` for `|v| ≤ 20`, with the
//! argument built from one `exp_m1(|v|)` (exact at `v = 0`, no cancellation for small `v`),
//! and through the asymptotic `|v| + ln((1 ± t)/2) + ln1p(…)` form above that, so it neither
//! overflows nor loses the small differences ADAA divides. Below [`SERIES_V`] that form
//! cancels (`L ≈ t·v` minus `t·v`, then `k·L ≈ v²/2` minus `v²/2`), so `Ψ` comes from its
//! Taylor series there ([`Shape::big_psi`]). Everything here is `f64`; the
//! per-sample cost is one `exp_m1` and one `ln_1p` (the crate's own, [`super::math`], which
//! also run four lanes at a time in [`Shape::big_psi_block`]), plus one `tanh` when the
//! midpoint fallback runs.

use super::math::{exp_m1, ln_1p};

/// Reference level of the Drive calibration: a sine peaking at `u = 4`, 12 dB over the
/// ceiling. That is where a −2 dBFS sine lands at Push +14 dB (the default until #55), and the middle of
/// the `u ≈ 3–5` the peaks of dense material reach there.
pub const DRIVE_REF_U: f64 = 4.0;

/// Nominal THD at [`DRIVE_REF_U`] for 100% drive: 10%. The 3% that define a tape's maximum
/// output level are at [`REDLINE_DRIVE`](crate::params::REDLINE_DRIVE) (#30, #31).
pub const MAX_DRIVE_THD: f64 = 0.10;

/// Nominal THD follows `drive^DRIVE_EXPONENT`: 0.32 / 1.6 / 3.5 / 10% at 10 / 30 / 50 /
/// 100%, about 10 dB of THD per doubling of the knob.
pub const DRIVE_EXPONENT: f64 = 1.5;

/// Below this `g` the curve counts as the identity. The residual is at most `t·g·u²` there
/// (-125 dB at `u = 1`, -101 dB at `u = 4`); the smallest drive that maps above it is below
/// 0.1% for every Even/Odd. Down to it the anti-aliased residual stays exact (see [`SERIES_V`]).
pub const MIN_G: f64 = 1e-6;

/// Below this `|v|`, `Ψ(v)` is evaluated from its Taylor series (terms `v³` to `v¹¹`; the
/// first omitted term is below 10⁻¹⁵ of `Ψ`). The closed form loses about `ε·t·|v|` to
/// cancellation, which the ADAA quotient divides by a step that can be as small as
/// `ADAA_EPS·g`: at 0.1% drive that error came within 5 dB of the residual itself; with
/// the series it is below -190 dB of the residual at every drive.
pub const SERIES_V: f64 = 1e-2;

/// ADAA falls back to the midpoint `h((u₀ + u₁)/2)` when `|u₁ − u₀|` is below this. The
/// midpoint differs from the exact average of `h` by `h''·Δ²/24` (below -170 dB here), and
/// above it the cancellation error of `(H₁ − H₀)/Δ` stays below about `10⁻¹²·u/g`.
pub const ADAA_EPS: f64 = 1e-4;

/// Nominal THD (a fraction) of a sine at [`DRIVE_REF_U`] for a drive in percent (`0..=100`,
/// clamped): `MAX_DRIVE_THD · drive^DRIVE_EXPONENT`.
pub fn drive_thd(drive_pct: f64) -> f64 {
    let d = if drive_pct.is_nan() {
        0.0
    } else {
        (drive_pct / 100.0).clamp(0.0, 1.0)
    };
    MAX_DRIVE_THD * d.powf(DRIVE_EXPONENT)
}

/// The `g` at which a sine of amplitude [`DRIVE_REF_U`] has nominal THD `thd` with bias `t`.
///
/// Nominal THD is the low-order estimate from the Taylor series
/// `f(u) = u − t·g·u² − (1/3 − t²)·g²·u³ + …`: a sine of amplitude `A` gets `H2/H1 = t·g·A/2`
/// and `H3/H1 = (1/3 − t²)·(g·A)²/4`, so with `x = (g·A)²`,
/// `THD² = (t/2)²·x + ((1/3 − t²)/4)²·x²`, solved in closed form. With `t > 0` the 2nd
/// harmonic dominates at low drive and the estimate is within a few percent of the measured
/// THD; at `t = 0` (pure 3rd harmonic) the higher-order terms make the real THD up to about
/// 20% lower at 100% drive. Cheap enough to call per GUI curve point.
pub fn g_for_thd(thd: f64, t: f64) -> f64 {
    if thd.is_nan() || thd <= 0.0 {
        return 0.0;
    }
    let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 0.9) };
    let a2 = 0.25 * t * t;
    let b2 = (0.25 * (1.0 / 3.0 - t * t)).powi(2);
    // x = (−a² + √(a⁴ + 4b²·THD²)) / (2b²), in the form without cancellation.
    let x = 2.0 * thd * thd / (a2 + (a2 * a2 + 4.0 * b2 * thd * thd).sqrt());
    x.sqrt() / DRIVE_REF_U
}

/// Correction of the Even/Odd angle for the 5th-order term of the curve, which adds to the 3rd
/// harmonic at high drive: at 100% Even/Odd the angle goes past 90° by `4·THD³` rad, and the
/// 3rd harmonic stays at least 65 dB below the 2nd at every drive instead of 48 dB.
const ODD_CORRECTION: f64 = 4.0;

/// The Even/Odd angle at 100%.
fn even_angle(thd: f64) -> f64 {
    std::f64::consts::FRAC_PI_2 + ODD_CORRECTION * thd.powi(3)
}

/// Drive `g` and bias `t` for a nominal THD and an Even/Odd setting (`0..=1`, #32).
///
/// Even/Odd turns the mix of the two harmonics at a constant total: with
/// `φ = EO · 90°`, `H2/H1 = THD·sin φ` and `H3/H1 = THD·cos φ` at [`DRIVE_REF_U`]. So 0% is
/// the 3rd harmonic only, 50% both equal, 100% the 2nd only, and `H2/H3 = tan φ` rises over
/// the whole travel, at every Drive. Only at that level: the 3rd grows with the square of the
/// level and the 2nd linearly, so at 50% the 2nd leads by 6 dB at `u = 2` and 12 dB at `u = 1`
/// (#59). With the low-order harmonics of [`g_for_thd`],
/// `t·x/2 = THD·sin φ` and `(1/3 − t²)·x²/4 = THD·cos φ` (`x = 4g`) give
/// `x² = 12·THD·(cos φ + THD·sin² φ)` in closed form.
pub fn solve(thd: f64, even_odd: f64) -> (f64, f64) {
    let eo = if even_odd.is_nan() {
        0.0
    } else {
        even_odd.clamp(0.0, 1.0)
    };
    if thd.is_nan() || thd <= 0.0 {
        return (0.0, 0.0);
    }
    let (sin, cos) = (eo * even_angle(thd)).sin_cos();
    let x = (12.0 * thd * (cos + thd * sin * sin)).max(0.0).sqrt();
    if x == 0.0 {
        return (0.0, 0.0);
    }
    (x / DRIVE_REF_U, 2.0 * thd * sin / x)
}

/// The Even/Odd setting (`0..=1`) at which [`solve`] gives the curve with nominal THD `thd`
/// and bias `t` (`0..=1/√3`): its inverse.
pub fn even_odd_for_bias(thd: f64, t: f64) -> f64 {
    let x = g_for_thd(thd, t) * DRIVE_REF_U;
    let (h2, h3) = (0.5 * t * x, 0.25 * (1.0 / 3.0 - t * t) * x * x);
    (h2.atan2(h3) / even_angle(thd)).clamp(0.0, 1.0)
}

/// The drive-independent shape behind the curve: `φ(v) = tanh v / (1 + t·tanh v)`, so that
/// `f(u) = φ(g·u)/g`.
///
/// The processing works in this `v = g·u` domain: drive and ceiling only scale the signal
/// going into and coming out of the shape (`v = g·x/T`, residual `= (T/g)·ψ(v)`), so they can
/// change from one oversampled sample to the next without re-evaluating the antiderivative.
/// Only `t` changes the shape itself.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Shape {
    t: f64,
    /// `1 / (1 − t²)`.
    k: f64,
    /// `ln((1 + t)/2)` and `ln((1 − t)/2)` for the asymptotic form of `Φ`.
    ln_hi: f64,
    ln_lo: f64,
    /// Taylor coefficients of `Ψ`, `v³` to `v¹¹` (below [`SERIES_V`]).
    series: [f64; 9],
}

impl Default for Shape {
    fn default() -> Self {
        Self::new(0.0)
    }
}

impl Shape {
    /// The shape for bias `t` (clamped to `0..=0.9`).
    pub fn new(t: f64) -> Self {
        let t = if t.is_nan() { 0.0 } else { t.clamp(0.0, 0.9) };
        // Ψ(v) = Σ cₙ·vⁿ: ψ = tanh v / (1 + t·tanh v) − v expanded as Σ (−t)ᵏ·tanhᵏ⁺¹ v,
        // integrated term by term.
        let t2 = t * t;
        let poly = |c: &[f64]| c.iter().rev().fold(0.0, |acc, &c| acc * t2 + c);
        let series = [
            t * poly(&[-1.0 / 3.0]),
            poly(&[-1.0 / 12.0, 1.0 / 4.0]),
            t * poly(&[2.0 / 15.0, -1.0 / 5.0]),
            poly(&[1.0 / 45.0, -1.0 / 6.0, 1.0 / 6.0]),
            t * poly(&[-17.0 / 315.0, 4.0 / 21.0, -1.0 / 7.0]),
            poly(&[-17.0 / 2520.0, 11.0 / 120.0, -5.0 / 24.0, 1.0 / 8.0]),
            t * poly(&[62.0 / 2835.0, -2.0 / 15.0, 2.0 / 9.0, -1.0 / 9.0]),
            poly(&[
                31.0 / 14175.0,
                -44.0 / 945.0,
                8.0 / 45.0,
                -7.0 / 30.0,
                1.0 / 10.0,
            ]),
            t * poly(&[
                -1382.0 / 155925.0,
                848.0 / 10395.0,
                -37.0 / 165.0,
                8.0 / 33.0,
                -1.0 / 11.0,
            ]),
        ];
        Self {
            t,
            k: 1.0 / (1.0 - t * t),
            ln_hi: (0.5 * (1.0 + t)).ln(),
            ln_lo: (0.5 * (1.0 - t)).ln(),
            series,
        }
    }

    /// Bias `t = tanh(a)`.
    pub fn t(&self) -> f64 {
        self.t
    }

    /// `φ(v) = (tanh(v + a) − t)/(1 − t²) = tanh v / (1 + t·tanh v)`.
    #[inline]
    pub fn phi(&self, v: f64) -> f64 {
        let th = v.tanh();
        th / (1.0 + self.t * th)
    }

    /// The residual shape `ψ(v) = φ(v) − v`.
    #[inline]
    pub fn psi(&self, v: f64) -> f64 {
        self.phi(v) - v
    }

    /// `ln cosh(a + v) − ln cosh(a) − t·v`, exactly 0 at `v = 0`. Its derivative is
    /// `(1 − t²)·φ(v)`.
    #[inline]
    fn lncosh_part(&self, v: f64) -> f64 {
        let t = self.t;
        let a = v.abs();
        if a <= 20.0 {
            // cosh v − 1 + t·sinh v = cosh|v| − 1 + t'·sinh|v| with t' = ±t, from one exp_m1
            // of |v| (no cancellation in 1 + E): E·((1 + t')·E + 2t') / (2·(1 + E)).
            let ts = t.copysign(v);
            let e = exp_m1(a);
            ln_1p(e * ((1.0 + ts) * e + 2.0 * ts) / (2.0 + 2.0 * e)) - t * v
        } else {
            // cosh v + t sinh v = e^|v|·(1 ± t)/2 · (1 + e^(−2|v|)·(1 ∓ t)/(1 ± t))
            let (ln_main, ratio) = if v > 0.0 {
                (self.ln_hi, (1.0 - t) / (1.0 + t))
            } else {
                (self.ln_lo, (1.0 + t) / (1.0 - t))
            };
            a + ln_main + (ratio * (-2.0 * a).exp()).ln_1p() - t * v
        }
    }

    /// Antiderivative of `φ`, 0 at 0.
    #[inline]
    pub fn big_phi(&self, v: f64) -> f64 {
        self.lncosh_part(v) * self.k
    }

    /// Antiderivative of `ψ`: `Ψ(v) = Φ(v) − v²/2`, 0 at 0. Taylor series below
    /// [`SERIES_V`].
    #[inline]
    pub fn big_psi(&self, v: f64) -> f64 {
        if v.abs() < SERIES_V {
            let c = &self.series;
            let mut s = c[8];
            for &c in c[..8].iter().rev() {
                s = s * v + c;
            }
            v * v * v * s
        } else {
            self.lncosh_part(v) * self.k - 0.5 * v * v
        }
    }

    /// [`Shape::big_psi`] of every `v` into `out` (identical results, four at a time with
    /// AVX2).
    pub fn big_psi_block(&self, v: &[f64], out: &mut [f64]) {
        assert_eq!(v.len(), out.len());
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2() {
            // SAFETY: AVX2 is available (runtime check).
            unsafe { self.big_psi_block_avx2(v, out) };
            return;
        }
        for (o, &v) in out.iter_mut().zip(v) {
            *o = self.big_psi(v);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn big_psi_block_avx2(&self, v: &[f64], out: &mut [f64]) {
        use super::math::{exp_m1_avx2, ln_1p_avx2};
        use std::arch::x86_64::*;
        let n = out.len();
        assert!(v.len() >= n);
        let sign = _mm256_set1_pd(-0.0);
        let t = _mm256_set1_pd(self.t);
        let k = _mm256_set1_pd(self.k);
        let one = _mm256_set1_pd(1.0);
        let two = _mm256_set1_pd(2.0);
        let half = _mm256_set1_pd(0.5);
        let limit = _mm256_set1_pd(20.0);
        let series_v = _mm256_set1_pd(SERIES_V);
        let c = self.series.map(|c| _mm256_set1_pd(c));
        let mut j = 0;
        while j + 4 <= n {
            // SAFETY: `j + 4 <= n <= v.len()`.
            let x = unsafe { _mm256_loadu_pd(v.as_ptr().add(j)) };
            let a = _mm256_andnot_pd(sign, x);
            // The asymptotic form (and NaN) in any lane: that group in scalar code.
            if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NLE_UQ>(a, limit)) != 0 {
                for i in j..j + 4 {
                    out[i] = self.big_psi(v[i]);
                }
                j += 4;
                continue;
            }
            let ts = _mm256_or_pd(t, _mm256_and_pd(sign, x));
            let e = exp_m1_avx2(a);
            let y = _mm256_div_pd(
                _mm256_mul_pd(
                    e,
                    _mm256_add_pd(
                        _mm256_mul_pd(_mm256_add_pd(one, ts), e),
                        _mm256_mul_pd(two, ts),
                    ),
                ),
                _mm256_add_pd(two, _mm256_mul_pd(two, e)),
            );
            let l = _mm256_sub_pd(ln_1p_avx2(y), _mm256_mul_pd(t, x));
            let p = _mm256_sub_pd(
                _mm256_mul_pd(l, k),
                _mm256_mul_pd(_mm256_mul_pd(half, x), x),
            );
            // The series where |v| < SERIES_V (same operations as the scalar branch).
            let mut s = c[8];
            for &c in c[..8].iter().rev() {
                s = _mm256_add_pd(_mm256_mul_pd(s, x), c);
            }
            let ps = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(x, x), x), s);
            let p = _mm256_blendv_pd(p, ps, _mm256_cmp_pd::<_CMP_LT_OQ>(a, series_v));
            // SAFETY: as above.
            unsafe { _mm256_storeu_pd(out.as_mut_ptr().add(j), p) };
            j += 4;
        }
        for i in j..n {
            out[i] = self.big_psi(v[i]);
        }
    }
}

/// One instance of the normalized curve `f` for a given drive `g` and bias `t`.
///
/// With `t > 0` the positive half-wave is compressed and the negative one slightly expanded
/// (`f(u) ≈ u − t·g·u²` at the small `g` the Drive range uses), which is what makes the 2nd
/// harmonic. At the default drive (30%) and Even/Odd (`t ≈ 0.289`), `g ≈ 0.028`:
/// `f(±4) ≈ ±4 − 0.13`, about 3%. The DC that the asymmetry creates is removed after the
/// nonlinearity.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Curve {
    g: f64,
    shape: Shape,
    identity: bool,
}

impl Default for Curve {
    fn default() -> Self {
        Self::identity()
    }
}

impl Curve {
    /// `f(u) = u`.
    pub fn identity() -> Self {
        Self {
            g: 0.0,
            shape: Shape::new(0.0),
            identity: true,
        }
    }

    /// The curve for drive `g ≥ 0` and bias `t` (clamped to `0..=0.9`). `g` below [`MIN_G`]
    /// gives the identity.
    pub fn new(g: f64, t: f64) -> Self {
        Self {
            g,
            shape: Shape::new(t),
            identity: g.is_nan() || g < MIN_G,
        }
    }

    /// The curve for a drive and Even/Odd in percent.
    pub fn from_settings(drive_pct: f64, even_odd_pct: f64) -> Self {
        let (g, t) = solve(drive_thd(drive_pct), even_odd_pct / 100.0);
        Self::new(g, t)
    }

    /// Drive `g`.
    pub fn g(&self) -> f64 {
        self.g
    }

    /// Bias `t = tanh(a)`.
    pub fn t(&self) -> f64 {
        self.shape.t
    }

    /// The drive-independent shape.
    pub fn shape(&self) -> &Shape {
        &self.shape
    }

    /// Whether this is the identity (no saturation, zero residual).
    pub fn is_identity(&self) -> bool {
        self.identity
    }

    /// `f(u) = φ(g·u)/g`.
    #[inline]
    pub fn f(&self, u: f64) -> f64 {
        if self.identity {
            return u;
        }
        self.shape.phi(self.g * u) / self.g
    }

    /// The residual `h(u) = f(u) − u`.
    #[inline]
    pub fn h(&self, u: f64) -> f64 {
        if self.identity {
            return 0.0;
        }
        self.shape.psi(self.g * u) / self.g
    }

    /// The antiderivative `F(u) = Φ(g·u)/g²` of `f`, with `F(0) = 0`.
    #[inline]
    pub fn big_f(&self, u: f64) -> f64 {
        if self.identity {
            return 0.5 * u * u;
        }
        self.shape.big_phi(self.g * u) / (self.g * self.g)
    }

    /// The antiderivative `H(u) = Ψ(g·u)/g² = F(u) − u²/2` of the residual, with `H(0) = 0`.
    #[inline]
    pub fn big_h(&self, u: f64) -> f64 {
        if self.identity {
            return 0.0;
        }
        self.shape.big_psi(self.g * u) / (self.g * self.g)
    }
}

/// First-order antiderivative anti-aliasing of the residual shape `ψ`, in the `v = g·u`
/// domain: `y[n] = (Ψ(v[n]) − Ψ(v[n−1])) / (v[n] − v[n−1])`, or `ψ` at the midpoint when
/// `|v[n] − v[n−1]| ≤ ADAA_EPS·g`. Divide the result by `g` for the residual in `u` units.
///
/// The output is the average of `ψ` over the segment between consecutive samples, so it lags
/// the input by half a sample (at the oversampled rate) and is slightly low-passed. Because
/// it only depends on the input sequence `v`, a drive or ceiling that changes from sample to
/// sample is handled exactly; only a new [`Shape`] needs [`Adaa1::retune`].
#[derive(Debug, Clone, Copy, Default)]
pub struct Adaa1 {
    v0: f64,
    p0: f64,
}

impl Adaa1 {
    /// A fresh state (previous input 0).
    pub const fn new() -> Self {
        Self { v0: 0.0, p0: 0.0 }
    }

    /// Clears the state.
    pub fn reset(&mut self) {
        *self = Self::new();
    }

    /// Call after the shape changes: recomputes the stored `Ψ(v[n−1])` with `shape`, so the
    /// next difference quotient uses one consistent antiderivative.
    pub fn retune(&mut self, shape: &Shape) {
        self.p0 = shape.big_psi(self.v0);
    }

    /// One sample: the anti-aliased `ψ` for input `v` at drive `g` (`g` only sets the
    /// fallback threshold, so that it is [`ADAA_EPS`] in `u` units).
    #[inline]
    pub fn process(&mut self, shape: &Shape, v: f64, g: f64) -> f64 {
        self.process_with(shape, v, shape.big_psi(v), g)
    }

    /// [`Adaa1::process`] with `p1 = shape.big_psi(v)` already computed (see
    /// [`Shape::big_psi_block`]).
    #[inline]
    pub fn process_with(&mut self, shape: &Shape, v: f64, p1: f64, g: f64) -> f64 {
        let d = v - self.v0;
        let y = if d.abs() > ADAA_EPS * g {
            (p1 - self.p0) / d
        } else {
            shape.psi(0.5 * (v + self.v0))
        };
        self.v0 = v;
        self.p0 = p1;
        y
    }

    /// One sample in `u` units for a fixed curve: the anti-aliased residual `h`.
    #[inline]
    pub fn process_curve(&mut self, curve: &Curve, u: f64) -> f64 {
        if curve.identity {
            return 0.0;
        }
        self.process(&curve.shape, curve.g * u, curve.g) / curve.g
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn antiderivative_matches_curve() {
        for &(g, t) in &[
            (0.58, 0.0),
            (0.58, 0.115),
            (1.16, 0.577),
            (4.6, 0.3),
            (0.01, 0.2),
        ] {
            let c = Curve::new(g, t);
            for i in -400..=400 {
                let u = i as f64 * 0.02;
                let d = 1e-4;
                let num = (c.big_h(u + d) - c.big_h(u - d)) / (2.0 * d);
                assert!(
                    (num - c.h(u)).abs() < 1e-8,
                    "g {g} t {t} u {u}: {num} vs {}",
                    c.h(u)
                );
                let num_f = (c.big_f(u + d) - c.big_f(u - d)) / (2.0 * d);
                assert!((num_f - c.f(u)).abs() < 1e-8);
            }
            // Continuity where Φ switches form.
            let v = 20.0 / g;
            if v < 1e6 {
                let lo = c.big_h(v * (1.0 - 1e-12));
                let hi = c.big_h(v * (1.0 + 1e-12));
                assert!((lo - hi).abs() < 1e-9 * (1.0 + hi.abs()), "{lo} {hi}");
            }
        }
    }

    #[test]
    fn biased_form_matches_plan_formula() {
        let (g, t) = (1.3_f64, 0.4_f64);
        let a = t.atanh();
        let c = Curve::new(g, t);
        for i in -50..=50 {
            let u = i as f64 * 0.1;
            let plan = ((g * u + a).tanh() - t) / (g * (1.0 - t * t));
            assert!((plan - c.f(u)).abs() < 1e-12);
        }
    }

    #[test]
    fn block_matches_scalar() {
        let shape = Shape::new(0.3);
        let v: Vec<f64> = (0..4001)
            .map(|i| (i as f64 - 2000.0) * 0.013)
            .chain([25.0, -30.0, 0.0, f64::NAN, 1e-9, -1e-9, 19.99, 20.01])
            .chain([
                SERIES_V,
                -SERIES_V,
                0.99 * SERIES_V,
                -0.99 * SERIES_V,
                1e-300,
            ])
            .chain((0..200).map(|i| (i as f64 - 100.0) * 1.3e-4))
            .collect();
        let mut out = vec![0.0; v.len()];
        shape.big_psi_block(&v, &mut out);
        for (&v, &o) in v.iter().zip(&out) {
            assert_eq!(o.to_bits(), shape.big_psi(v).to_bits(), "{v}");
        }
    }

    #[test]
    fn series_matches_closed_form() {
        for t in [0.0, 0.115, 0.289, 0.577, 0.9] {
            let shape = Shape::new(t);
            let closed = |v: f64| shape.lncosh_part(v) * shape.k - 0.5 * v * v;
            // Where the closed form is still accurate (its error is about ε·|v|), the two
            // agree; at the switch Ψ is continuous.
            for i in 1..=40 {
                let v = 2.5e-4 * i as f64;
                for v in [v, -v] {
                    let (s, c) = (shape.big_psi(v), closed(v));
                    assert!(
                        (s - c).abs() < 1e-15 * shape.k * v.abs(),
                        "t {t} v {v}: {s} vs {c}"
                    );
                }
            }
            for v in [SERIES_V, -SERIES_V] {
                let lo = shape.big_psi(v * (1.0 - 1e-12));
                let hi = shape.big_psi(v);
                assert!((lo - hi).abs() < 1e-9 * hi.abs(), "t {t}: {lo} {hi}");
            }
        }
    }

    /// At the lowest drives the ADAA quotient divides `Ψ` differences by steps down to
    /// `ADAA_EPS·g`: `Ψ` must stay accurate to far below `ε·v` there.
    #[test]
    fn adaa_is_accurate_at_tiny_drive() {
        let (fs, f0, amp) = (384_000.0, 997.0, 4.0);
        for g in [MIN_G, 1e-5, 1e-4, 1e-3, 1e-2] {
            let c = Curve::new(g, 0.2885);
            let mut adaa = Adaa1::new();
            let u = |n: usize| amp * (std::f64::consts::TAU * f0 * n as f64 / fs).sin();
            let (mut err, mut peak) = (0.0_f64, 0.0_f64);
            for n in 1..4000 {
                let (u0, u1) = (u(n - 1), u(n));
                if n == 1 {
                    adaa.process_curve(&c, u0);
                }
                let y = adaa.process_curve(&c, u1);
                // The exact segment average of h (Simpson; h is a near-parabola here).
                let r = (c.h(u0) + 4.0 * c.h(0.5 * (u0 + u1)) + c.h(u1)) / 6.0;
                err = err.max((y - r).abs());
                peak = peak.max(r.abs());
            }
            let rel_db = 20.0 * (err / peak).log10();
            assert!(
                rel_db < -120.0,
                "g {g}: error {rel_db:.1} dB re the residual"
            );
        }
    }

    /// `solve` meets both harmonic targets exactly in the low-order estimate, keeps the
    /// nominal THD, and `even_odd_for_bias` is its inverse.
    #[test]
    fn solve_and_its_inverse() {
        for thd in [1e-7, 1e-4, 0.0164, 0.03, 0.1] {
            for i in 0..=100 {
                let eo = f64::from(i) / 100.0;
                let (g, t) = solve(thd, eo);
                assert!((0.0..0.6).contains(&t) && g >= 0.0, "{thd} {eo}: {g} {t}");
                let x = g * DRIVE_REF_U;
                let (h2, h3) = (0.5 * t * x, 0.25 * (1.0 / 3.0 - t * t) * x * x);
                assert!((h2.hypot(h3) / thd - 1.0).abs() < 1e-9, "{thd} {eo}");
                if t <= 0.577 {
                    let back = even_odd_for_bias(thd, t);
                    assert!((back - eo).abs() < 1e-7, "{thd} {eo}: {back}");
                }
            }
        }
        for bad in [f64::NAN, -1.0, 0.0] {
            assert_eq!(solve(bad, 0.5), (0.0, 0.0));
        }
        assert_eq!(solve(0.01, f64::NAN), solve(0.01, 0.0));
    }

    #[test]
    fn huge_inputs_stay_finite() {
        let c = Curve::new(4.6, 0.577);
        for u in [-1e6, -1e3, 1e3, 1e6] {
            assert!(c.big_h(u).is_finite() && c.h(u).is_finite());
        }
    }
}
