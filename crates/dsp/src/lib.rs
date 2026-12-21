//! Signal processing for Rozkurwiator 3000.
//!
//! This crate has no plugin-framework dependencies. The plugin (`crates/plugin`) and the
//! command-line tool (`crates/cli`) both drive the same [`Engine`].
//!
//! Signal chain (see `docs/PLAN.md`):
//!
//! ```text
//! in ─► Push ─► SATURATION ─► DETAIL CLIPPER ─► TRIM ─► LIMITER ─► TP SAFETY ─► clamp ─► out trim ─► dither ─► out
//!  └─ dry path (delayed by total latency) ─► matched bypass, delta
//! ```
//!
//! # Real-time rules
//!
//! - [`Engine::prepare`] is the only function that may allocate. [`Engine::process`] and
//!   [`Engine::reset`] must not allocate, lock or block. A test enforces this with
//!   `assert_no_alloc`.
//! - Audio is `f32`. Loudness sums, K-weighting and slow envelopes use `f64`.
//! - Feedback paths (filters, envelopes) flush denormals with [`util::flush_denormal`].
//!
//! # Module map
//!
//! Each stage lives in its own module so milestones M1–M4 can be built in parallel:
//! [`oversampling`], [`saturation`], [`clipper`], [`limiter`], [`true_peak`], [`loudness`],
//! [`dither`]. Shared helpers are in [`util`]; meter data for the GUI is in [`telemetry`].

#![warn(missing_docs)]

pub mod clipper;
pub mod dither;
pub mod engine;
pub mod limiter;
pub mod loudness;
pub mod oversampling;
pub mod params;
pub mod saturation;
pub mod telemetry;
pub mod true_peak;
pub mod util;

pub use engine::Engine;
pub use params::{DitherMode, EngineParams, Oversampling};
pub use telemetry::MeterFrame;
