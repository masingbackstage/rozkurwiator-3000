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

impl RideTable {
    /// [`RideTable::antiderivative`] of every `h[j]` into `out[j]`. Bit-identical to the
    /// scalar version (the AVX2 path does the same operations in the same order).
    pub(crate) fn antiderivative_block(&self, h: &[f64], r: f64, inv_r: f64, out: &mut [f64]) {
        let n = out.len();
        let h = &h[..n];
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2() {
            // SAFETY: AVX2 is available (runtime check).
            unsafe { self.antiderivative_avx2(h, r, inv_r, out) };
            return;
        }
        for (o, &h) in out.iter_mut().zip(h) {
            *o = self.antiderivative(h, r, inv_r);
        }
    }

    /// ADAA1 of the ride residual over a chunk: `a[j]` for the segment `h[j]..h[j + 1]`, from
    /// the antiderivatives `big` (both `a.len() + 1` long): `(big[j + 1] − big[j]) / Δh`, or
    /// the residual at the midpoint when `|Δh| ≤ eps`. Bit-identical on every path.
    pub(crate) fn adaa_block(
        &self,
        h: &[f64],
        big: &[f64],
        r: f64,
        inv_r: f64,
        eps: f64,
        a: &mut [f64],
    ) {
        let m = a.len();
        let (h, big) = (&h[..=m], &big[..=m]);
        #[cfg(target_arch = "x86_64")]
        if crate::simd::avx2() {
            // SAFETY: AVX2 is available (runtime check).
            unsafe { self.adaa_avx2(h, big, r, inv_r, eps, a) };
            return;
        }
        for (j, a) in a.iter_mut().enumerate() {
            *a = self.adaa_one(h[j], h[j + 1], big[j], big[j + 1], r, inv_r, eps);
        }
    }

    #[inline(always)]
    #[allow(clippy::too_many_arguments)]
    fn adaa_one(&self, h0: f64, h1: f64, b0: f64, b1: f64, r: f64, inv_r: f64, eps: f64) -> f64 {
        let dh = h1 - h0;
        if dh.abs() > eps {
            (b1 - b0) / dh
        } else {
            self.residual(0.5 * (h0 + h1), r, inv_r)
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn adaa_avx2(&self, h: &[f64], big: &[f64], r: f64, inv_r: f64, eps: f64, a: &mut [f64]) {
        use super::shape::hermite_avx2;
        use std::arch::x86_64::*;
        let m = a.len();
        assert!(h.len() > m && big.len() > m);
        assert_eq!(self.nodes.len(), POINTS + 1);
        let half = _mm256_set1_pd(0.5);
        let zero = _mm256_setzero_pd();
        let one = _mm256_set1_pd(1.0);
        let sign = _mm256_set1_pd(-0.0);
        let epsv = _mm256_set1_pd(eps);
        let rv = _mm256_set1_pd(r);
        let inv_rv = _mm256_set1_pd(inv_r);
        let inv_step = _mm256_set1_pd(self.inv_h);
        let step = _mm256_set1_pd(self.h);
        let u_max = _mm256_set1_pd(U_MAX);
        let big_x = _mm256_set1_pd(1e9);
        let last = _mm_set1_epi32((POINTS - 1) as i32);
        let base = self.nodes.as_ptr().cast::<f64>();
        let mut j = 0;
        while j + 4 <= m {
            // SAFETY: `j + 5 <= m + 1 <= h.len(), big.len()`; gather indices are clamped to
            // `0..=3·(POINTS − 1) + 5`, inside `nodes` (`POINTS + 1` nodes of 3).
            unsafe {
                let h0 = _mm256_loadu_pd(h.as_ptr().add(j));
                let h1 = _mm256_loadu_pd(h.as_ptr().add(j + 1));
                let dh = _mm256_sub_pd(h1, h0);
                let q = _mm256_div_pd(
                    _mm256_sub_pd(
                        _mm256_loadu_pd(big.as_ptr().add(j + 1)),
                        _mm256_loadu_pd(big.as_ptr().add(j)),
                    ),
                    dh,
                );
                // Lanes that need the midpoint: not |Δh| > eps.
                let small = _mm256_cmp_pd::<_CMP_NGT_UQ>(_mm256_andnot_pd(sign, dh), epsv);
                let res = if _mm256_movemask_pd(small) != 0 {
                    // residual(mid) = mid − r·tanh(mid/r)
                    let mid = _mm256_mul_pd(half, _mm256_add_pd(h0, h1));
                    let u = _mm256_mul_pd(mid, inv_rv);
                    let au = _mm256_andnot_pd(sign, u);
                    let x = _mm256_mul_pd(au, inv_step);
                    let i = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_min_pd(x, big_x)), last);
                    let t = _mm256_sub_pd(x, _mm256_cvtepi32_pd(i));
                    let idx = _mm_add_epi32(_mm_add_epi32(i, i), i);
                    let t0 = _mm256_i32gather_pd::<8>(base.add(1), idx);
                    let d0 = _mm256_i32gather_pd::<8>(base.add(2), idx);
                    let t1 = _mm256_i32gather_pd::<8>(base.add(4), idx);
                    let d1 = _mm256_i32gather_pd::<8>(base.add(5), idx);
                    let table =
                        hermite_avx2(t0, _mm256_mul_pd(d0, step), t1, _mm256_mul_pd(d1, step), t);
                    let v = _mm256_blendv_pd(table, one, _mm256_cmp_pd::<_CMP_GE_OQ>(au, u_max));
                    let v = _mm256_blendv_pd(
                        v,
                        _mm256_xor_pd(v, sign),
                        _mm256_cmp_pd::<_CMP_LT_OQ>(u, zero),
                    );
                    let res = _mm256_sub_pd(mid, _mm256_mul_pd(rv, v));
                    _mm256_blendv_pd(q, res, small)
                } else {
                    q
                };
                _mm256_storeu_pd(a.as_mut_ptr().add(j), res);
            }
            j += 4;
        }
        for k in j..m {
            a[k] = self.adaa_one(h[k], h[k + 1], big[k], big[k + 1], r, inv_r, eps);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn antiderivative_avx2(&self, h: &[f64], r: f64, inv_r: f64, out: &mut [f64]) {
        use super::shape::hermite_avx2;
        use std::arch::x86_64::*;
        let n = out.len();
        assert!(h.len() >= n);
        assert_eq!(self.nodes.len(), POINTS + 1);
        let half = _mm256_set1_pd(0.5);
        let sign = _mm256_set1_pd(-0.0);
        let rr = _mm256_set1_pd(r * r);
        let inv_rv = _mm256_set1_pd(inv_r);
        let inv_step = _mm256_set1_pd(self.inv_h);
        let step = _mm256_set1_pd(self.h);
        let u_max = _mm256_set1_pd(U_MAX);
        let ln2 = _mm256_set1_pd(std::f64::consts::LN_2);
        let big = _mm256_set1_pd(1e9);
        let last = _mm_set1_epi32((POINTS - 1) as i32);
        let base = self.nodes.as_ptr().cast::<f64>();
        let mut j = 0;
        while j + 4 <= n {
            // SAFETY: `j + 4 <= n <= h.len()`; gather indices are clamped to
            // `0..=3·(POINTS − 1) + 4`, inside `nodes` (`POINTS + 1` nodes of 3).
            unsafe {
                let hv = _mm256_loadu_pd(h.as_ptr().add(j));
                let a = _mm256_andnot_pd(sign, _mm256_mul_pd(hv, inv_rv));
                let x = _mm256_mul_pd(a, inv_step);
                let i = _mm_min_epi32(_mm256_cvttpd_epi32(_mm256_min_pd(x, big)), last);
                let t = _mm256_sub_pd(x, _mm256_cvtepi32_pd(i));
                let idx = _mm_add_epi32(_mm_add_epi32(i, i), i);
                let l0 = _mm256_i32gather_pd::<8>(base, idx);
                let t0 = _mm256_i32gather_pd::<8>(base.add(1), idx);
                let l1 = _mm256_i32gather_pd::<8>(base.add(3), idx);
                let t1 = _mm256_i32gather_pd::<8>(base.add(4), idx);
                let table =
                    hermite_avx2(l0, _mm256_mul_pd(t0, step), l1, _mm256_mul_pd(t1, step), t);
                let beyond = _mm256_cmp_pd::<_CMP_GE_OQ>(a, u_max);
                let lc = _mm256_blendv_pd(table, _mm256_sub_pd(a, ln2), beyond);
                let q = _mm256_sub_pd(
                    _mm256_mul_pd(_mm256_mul_pd(half, hv), hv),
                    _mm256_mul_pd(rr, lc),
                );
                _mm256_storeu_pd(out.as_mut_ptr().add(j), q);
            }
            j += 4;
        }
        for k in j..n {
            out[k] = self.antiderivative(h[k], r, inv_r);
        }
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
