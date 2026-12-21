//! Limiter (M4, PLAN.md §4).
//!
//! Lookahead peak limiter at base rate (never inside an oversampled block). Gain computer:
//! min-hold over the lookahead, release between hold and smoothing, then a 3-box smoothing
//! stack, which guarantees zero sample overshoot. Lookahead is fixed internally at 5 ms; the
//! user's lookahead moves a pre-delay tap, crossfaded over 5 ms, so latency never changes. Auto
//! release uses a dual envelope `G = min(h, max(F, S))` (fast: instant attack, release
//! `clamp(τ/4, 5, 60)` ms; slow: 80 ms attack, `min(4τ, 2 s)` release). An LF-aware hold bridges
//! bass periods (hold `1.25 · interval` below 30 ms, capped at 25 ms) so gain does not ripple.
//! Stereo link in dB: `G_c = λ·min_k(G_k) + (1 − λ)·G_c`. Target is `ceiling − dither margin`,
//! minus a further 0.03 dB in TP mode. The same limiter with a 0.25 ms lookahead and 8x
//! detector serves as the TP safety stage before the final clamp.
