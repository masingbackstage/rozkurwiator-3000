//! Library side of `rk3k`: WAV I/O, analysis, the synthetic corpus, offline rendering and
//! benchmarks. The binary (`src/main.rs`) is a thin argument parser over these; the end-to-end
//! tests in `tests/` use them directly.

pub mod analyze;
pub mod bands;
pub mod bench;
pub mod corpus;
pub mod render;
pub mod wav;
