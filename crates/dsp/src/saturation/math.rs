//! `exp_m1` and `ln_1p` for the saturation's antiderivative, as scalar and 4-lane AVX2 code
//! with the same operations in the same order (no fused multiply-add), so both give identical
//! results on every x86-64 CPU. Both are within a few ulp of the correctly rounded value
//! (tests below); the ADAA quotient only needs the antiderivative to that relative accuracy.
//!
//! - `exp_m1(x)`, `0 ≤ x ≤ 20`: `x = k·ln2 + r` (Cody–Waite, `|r| ≤ ln2/2`),
//!   `e^r − 1 = r + r²·P(r)` with the Taylor series to `r^13/13!`, then
//!   `2^k·(e^r − 1) + (2^k − 1)` (exact for `k = 0`).
//! - `ln_1p(y)`, `1 + y` normal and finite: `u = 1 + y = 2^e·m` with `m ∈ [√2/2, √2)`,
//!   `ln m = 2·atanh(s)`, `s = (m − 1)/(m + 1)`, with the series to `s^23/23`, plus the
//!   rounding error of `1 + y` divided by `u`.

/// `ln 2` split as `LN2_HI + LN2_LO`, `LN2_HI` with 21 trailing zero bits (fdlibm).
const LN2_HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LN2_LO: f64 = f64::from_bits(0x3dea_39ef_3579_3c76);
const INV_LN2: f64 = std::f64::consts::LOG2_E;
const SQRT2: f64 = std::f64::consts::SQRT_2;
/// `1.5·2⁵²`: adding it to an integer-valued `|k| < 2⁵¹` puts `k` in the low bits.
const ROUND_MAGIC: f64 = 6_755_399_441_055_744.0;
/// `2⁵² + 1023`, to read a biased exponent placed in the low bits of `2⁵²`.
const EXP_MAGIC: f64 = 4_503_599_627_371_519.0;
const EXP_MAGIC_BITS: u64 = 0x4330_0000_0000_0000;
const MANTISSA: u64 = (1 << 52) - 1;
const ONE_BITS: u64 = 0x3ff0_0000_0000_0000;

/// `1/2!, 1/3!, …, 1/13!`.
const EXP_C: [f64; 12] = {
    let mut c = [0.0; 12];
    let mut f = 1.0;
    let mut i = 0;
    while i < 12 {
        f *= (i + 2) as f64;
        c[i] = 1.0 / f;
        i += 1;
    }
    c
};

/// `1/3, 1/5, …, 1/23`.
const LOG_C: [f64; 11] = {
    let mut c = [0.0; 11];
    let mut i = 0;
    while i < 11 {
        c[i] = 1.0 / (2 * i + 3) as f64;
        i += 1;
    }
    c
};

/// `e^x − 1` for `0 ≤ x ≤ 20`.
#[inline]
pub(crate) fn exp_m1(x: f64) -> f64 {
    let k = (x * INV_LN2).round_ties_even();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let mut p = EXP_C[11];
    for &c in EXP_C[..11].iter().rev() {
        p = p * r + c;
    }
    let em = r + (r * r) * p;
    let s = f64::from_bits(((k as i64 + 1023) as u64) << 52);
    s * em + (s - 1.0)
}

/// `ln(1 + y)` for `1 + y` normal and finite.
#[inline]
pub(crate) fn ln_1p(y: f64) -> f64 {
    let u = 1.0 + y;
    let c = (y - (u - 1.0)) / u;
    let bits = u.to_bits();
    let mut e = f64::from_bits((bits >> 52) | EXP_MAGIC_BITS) - EXP_MAGIC;
    let mut m = f64::from_bits((bits & MANTISSA) | ONE_BITS);
    if m > SQRT2 {
        m *= 0.5;
        e += 1.0;
    }
    let f = m - 1.0;
    let s2 = 2.0 * (f / (2.0 + f));
    let z = 0.25 * (s2 * s2);
    let mut q = LOG_C[10];
    for &c in LOG_C[..10].iter().rev() {
        q = q * z + c;
    }
    let lm = s2 + (s2 * z) * q;
    e * LN2_HI + ((lm + c) + e * LN2_LO)
}

/// [`exp_m1`] on four lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn exp_m1_avx2(x: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let k = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(_mm256_mul_pd(
        x,
        _mm256_set1_pd(INV_LN2),
    ));
    let r = _mm256_sub_pd(
        _mm256_sub_pd(x, _mm256_mul_pd(k, _mm256_set1_pd(LN2_HI))),
        _mm256_mul_pd(k, _mm256_set1_pd(LN2_LO)),
    );
    let mut p = _mm256_set1_pd(EXP_C[11]);
    for &c in EXP_C[..11].iter().rev() {
        p = _mm256_add_pd(_mm256_mul_pd(p, r), _mm256_set1_pd(c));
    }
    let em = _mm256_add_pd(r, _mm256_mul_pd(_mm256_mul_pd(r, r), p));
    let ki = _mm256_castpd_si256(_mm256_add_pd(k, _mm256_set1_pd(ROUND_MAGIC)));
    let s = _mm256_castsi256_pd(_mm256_slli_epi64::<52>(_mm256_add_epi64(
        ki,
        _mm256_set1_epi64x(1023),
    )));
    _mm256_add_pd(_mm256_mul_pd(s, em), _mm256_sub_pd(s, _mm256_set1_pd(1.0)))
}

/// [`ln_1p`] on four lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
pub(crate) fn ln_1p_avx2(y: std::arch::x86_64::__m256d) -> std::arch::x86_64::__m256d {
    use std::arch::x86_64::*;
    let one = _mm256_set1_pd(1.0);
    let u = _mm256_add_pd(one, y);
    let c = _mm256_div_pd(_mm256_sub_pd(y, _mm256_sub_pd(u, one)), u);
    let bits = _mm256_castpd_si256(u);
    let e = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(
            _mm256_srli_epi64::<52>(bits),
            _mm256_set1_epi64x(EXP_MAGIC_BITS as i64),
        )),
        _mm256_set1_pd(EXP_MAGIC),
    );
    let m = _mm256_castsi256_pd(_mm256_or_si256(
        _mm256_and_si256(bits, _mm256_set1_epi64x(MANTISSA as i64)),
        _mm256_set1_epi64x(ONE_BITS as i64),
    ));
    let high = _mm256_cmp_pd::<_CMP_GT_OQ>(m, _mm256_set1_pd(SQRT2));
    let m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), high);
    let e = _mm256_add_pd(e, _mm256_and_pd(high, one));
    let f = _mm256_sub_pd(m, one);
    let s = _mm256_div_pd(f, _mm256_add_pd(_mm256_set1_pd(2.0), f));
    let s2 = _mm256_mul_pd(_mm256_set1_pd(2.0), s);
    let z = _mm256_mul_pd(_mm256_set1_pd(0.25), _mm256_mul_pd(s2, s2));
    let mut q = _mm256_set1_pd(LOG_C[10]);
    for &c in LOG_C[..10].iter().rev() {
        q = _mm256_add_pd(_mm256_mul_pd(q, z), _mm256_set1_pd(c));
    }
    let lm = _mm256_add_pd(s2, _mm256_mul_pd(_mm256_mul_pd(s2, z), q));
    _mm256_add_pd(
        _mm256_mul_pd(e, _mm256_set1_pd(LN2_HI)),
        _mm256_add_pd(
            _mm256_add_pd(lm, c),
            _mm256_mul_pd(e, _mm256_set1_pd(LN2_LO)),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ulps(a: f64, b: f64) -> f64 {
        (a - b).abs() / (b.abs().max(f64::MIN_POSITIVE) * f64::EPSILON)
    }

    fn points() -> impl Iterator<Item = f64> {
        (0..200_000).map(|i| {
            let x = i as f64 / 200_000.0;
            // Dense near 0, then out to 20.
            20.0 * x * x * x
        })
    }

    #[test]
    fn exp_m1_is_accurate() {
        let worst = points()
            .map(|x| ulps(exp_m1(x), x.exp_m1()))
            .fold(0.0, f64::max);
        assert!(worst < 3.0, "{worst} ulp");
        assert_eq!(exp_m1(0.0), 0.0);
    }

    #[test]
    fn ln_1p_is_accurate() {
        let worst = points()
            .flat_map(|x| [x.exp_m1(), -0.56 * x / 20.0, x * 1e-9])
            .map(|y| ulps(ln_1p(y), y.ln_1p()))
            .fold(0.0, f64::max);
        assert!(worst < 4.0, "{worst} ulp");
        assert_eq!(ln_1p(0.0), 0.0);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar() {
        use std::arch::x86_64::*;
        if !crate::simd::avx2() {
            return;
        }
        let xs: Vec<f64> = points().collect();
        for x in xs.as_chunks::<4>().0 {
            let ys = [x[0].exp_m1(), -0.5 * x[1] / 20.0, x[2] * 1e-9, x[3]];
            let (mut e, mut l) = ([0.0; 4], [0.0; 4]);
            // SAFETY: AVX2 is available (checked above); the arrays hold four lanes.
            unsafe {
                let e4 = exp_m1_avx2(_mm256_loadu_pd(x.as_ptr()));
                _mm256_storeu_pd(e.as_mut_ptr(), e4);
                let l4 = ln_1p_avx2(_mm256_loadu_pd(ys.as_ptr()));
                _mm256_storeu_pd(l.as_mut_ptr(), l4);
            }
            for i in 0..4 {
                assert_eq!(e[i].to_bits(), exp_m1(x[i]).to_bits(), "exp_m1({})", x[i]);
                assert_eq!(l[i].to_bits(), ln_1p(ys[i]).to_bits(), "ln_1p({})", ys[i]);
            }
        }
    }
}
