//! Dither (M4, PLAN.md §5).
//!
//! TPDF at 24 or 16 bit: two uniform ±½ LSB variables, independent per channel, fixed seed so
//! renders repeat. 16-bit shaped uses error feedback, `v = x − Σ c_k·e[n−k]`,
//! `y = round(v + d)`, `e = y − v`, with Wannamaker 9-tap F-weighted coefficients at
//! 44.1/48 kHz (to be checked against SoX `dither.c`) and plain TPDF at 88.2 kHz and above.
//! The limiter ceiling is lowered by a dither margin of about 0.01 dB. Dither is off in bypass
//! and delta.
