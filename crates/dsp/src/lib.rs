//! Signal processing for Rozkurwiator 3000.
//!
//! This crate has no plugin-framework dependencies. The plugin (`crates/plugin`) and the
//! command-line tool (`crates/cli`) both drive the same [`Engine`].
//!
//! Signal chain (see `docs/PLAN.md`):
//!
//! ```text
//! in ─► Push ─► SATURATION ─► DETAIL CLIPPER ─► TRIM ─► LIMITER ─► TP SAFETY ─► clamp ─► out trim ─► dither ─► out
//!  └─ dry path (delayed by total latency) ─► COMPARE, delta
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
//! M5 adds the matched-bypass loudness match ([`matching`]), Learn ([`learn`]) and the
//! factory presets shared by the editor and the CLI ([`presets`]).

#![warn(missing_docs)]

pub mod attack;
pub mod clipper;
pub mod dither;
pub mod engine;
pub mod learn;
pub mod limiter;
pub mod loudness;
pub mod matching;
pub mod oversampling;
pub mod params;
pub mod presets;
pub mod saturation;
pub(crate) mod simd;
pub mod telemetry;
pub mod true_peak;
pub mod util;

pub use engine::Engine;
pub use params::{
    ClipMode, Compare, DEFAULT_BALANCE, DeltaSolo, DitherMode, EngineParams, LEGACY_BALANCE,
    Oversampling,
};
pub use telemetry::MeterFrame;
