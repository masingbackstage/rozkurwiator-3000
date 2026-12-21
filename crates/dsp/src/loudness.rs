//! Loudness metering (M1, PLAN.md §6).
//!
//! BS.1770 K-weighting for any sample rate (libebur128 formulas, `f64`). Momentary (400 ms)
//! and short-term (3 s) windows; integrated loudness uses a fixed 1000-bin histogram storing
//! both counts and energy, so gating never allocates on the audio thread. Also PLR and the
//! K-weighted energy ratio used by matched bypass (about 10 s, gated below -50 LUFS, smoothed
//! 1.5 s). Conformance target: EBU Tech 3341 within ±0.1 LU and the `ebur128` crate within
//! 0.01 LU at every sample rate.
