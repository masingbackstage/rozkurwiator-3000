//! True-peak detection (M1/M4, PLAN.md §4 and §6).
//!
//! BS.1770 Annex 2 interpolating detector. Per channel the detector output is the maximum of
//! the sample and the three interpolated phases (4x), extended by one sample to cover both
//! sides of each inter-sample interval. The limiter uses the 4x detector; TP safety uses an
//! 8x variant. The meter reports true-peak max for the GUI and the CLI `analyze` command.
