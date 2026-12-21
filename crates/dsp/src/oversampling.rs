//! Oversampling (M1, PLAN.md §1).
//!
//! Linear-phase FIR halfband cascade, 2x per stage, up to 16x. Coefficients are designed
//! offline (`tools/filters`) and committed as `const` arrays, one set for the 44.1 kHz family
//! and one for 48 kHz; 88.2 kHz and up reuse the normalized coefficients. Stage 1 has a 20 kHz
//! passband with ±0.0001 dB ripple and 100 dB stopband; later stages are short (19 → 11 taps).
//! Nonlinear stages run in residual form, `y = x + ↓(f(x↑) − x↑)`, so clean audio is only
//! delayed. The round trip is padded to the 16x latency (73 samples at 44.1k, 44 at 48k) so
//! every factor has the same latency. All chains (1–16x) are allocated in `prepare`; switching
//! factor crossfades over 20 ms from a pre-rolled state. The factor is relative to 48 kHz
//! ([`Oversampling::effective_factor`](crate::Oversampling::effective_factor)). This module
//! also provides the "equivalent filter" the dry path uses so delta nulls exactly.
