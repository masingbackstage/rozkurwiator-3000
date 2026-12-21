//! Runtime CPU feature detection for the SIMD kernels.
//!
//! Kernels are written once as `#[inline(always)]` generic code and compiled twice: for the
//! x86-64 baseline (SSE2) and inside a `#[target_feature(enable = "avx2")]` wrapper picked
//! at run time. Neither build uses fused multiply-add, so both give identical results.

/// Whether the CPU supports AVX2 (cached by `std` after the first call).
#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}
