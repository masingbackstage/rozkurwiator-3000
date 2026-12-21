//! Saturation (M2, PLAN.md §2).
//!
//! Normalized biased tanh: `f(u) = (tanh(g·u + a) − t) / (g·(1 − t²))`, `t = tanh(a)`,
//! `u = x / T`, so `f(0) = 0` and `f'(0) = 1`. Drive sets `g` from a target gain reduction at
//! `u = 1` (about 3 dB at 100%, 0.9 dB at the default 30%); Even/Odd sets `t = 0.577 · EO`.
//! Tilt uses exact reciprocal pre/de-emphasis shelves. Runs in residual form inside the
//! oversampled loop with first-order ADAA:
//! `y = x + mix · De(HP5Hz(↓[f(p↑) − p↑]))`, `p = Pre(x)`, so dry audio never passes through
//! the oversampling or tilt filters. Optional M/S mode drives the side channel by
//! `g · 10^(SideDrive/20)`.
