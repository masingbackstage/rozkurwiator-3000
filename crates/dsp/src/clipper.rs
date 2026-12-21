//! Detail clipper and trim (M3, PLAN.md §3).
//!
//! "Ride-and-reserve": a linear-phase split at 1.2 kHz; quiet highs `H` ride over the clipper
//! inside a budget `r = ρ(DETAIL) · T` (`ride = r · tanh(H / r)`), and the body's threshold is
//! lowered locally by a 1 ms hold+box lookahead envelope of the ride so the sum stays under the
//! ceiling. DETAIL 0% is exactly an ordinary clipper. SHAPE selects a Gaussian-smoothed hard
//! clip (hard at 100%, erf at 0%) through 4096-point tables of f, F1 and F2 for ADAA, rebuilt
//! off the audio thread and crossfaded. SYMMETRY sets separate positive and negative
//! thresholds; DC is removed from the error signal only. The clip error is computed in the
//! oversampled loop and added back at base rate. Trim follows: an additive 0.5 ms lookahead
//! correction driven by a 4x true-peak detector that removes the Gibbs overshoot left by
//! decimation. About 4.3 ms latency at 48k for clipper and trim.
