//! Rozkurwiator 3000: nice-plug glue for the VST3 and CLAP builds.
//!
//! All signal processing lives in `rozkurwiator-dsp`; this crate maps host parameters to
//! [`EngineParams`](rozkurwiator_dsp::EngineParams), owns the persisted state and exports the
//! plugin. Framework-specific code stays in this crate and in `rozkurwiator-ui`, so moving away
//! from nice-plug stays cheap.

use std::sync::Arc;

use nice_plug::prelude::*;
use rozkurwiator_dsp::Engine;

mod format;
pub mod params;

pub use params::RkParams;

/// The plugin instance.
pub struct Rozkurwiator {
    params: Arc<RkParams>,
    engine: Engine,
}

impl Default for Rozkurwiator {
    fn default() -> Self {
        Self {
            params: Arc::new(RkParams::default()),
            engine: Engine::new(),
        }
    }
}

impl Plugin for Rozkurwiator {
    const NAME: &'static str = "Rozkurwiator 3000";
    const VENDOR: &'static str = "masingbackstage";
    const URL: &'static str = env!("CARGO_PKG_REPOSITORY");
    const EMAIL: &'static str = "";
    const VERSION: &'static str = env!("CARGO_PKG_VERSION");

    const AUDIO_IO_LAYOUTS: &'static [AudioIOLayout] = &[AudioIOLayout {
        main_input_channels: NonZeroU32::new(2),
        main_output_channels: NonZeroU32::new(2),
        ..AudioIOLayout::const_default()
    }];

    type SysExMessage = ();
    type BackgroundTask = ();
    // TODO(M6): pixel-art egui editor from `rozkurwiator-ui`. Until then hosts show their
    // generic parameter UI.
    type Editor = ();

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn activate(
        &mut self,
        _audio_io_layout: &AudioIOLayout,
        buffer_config: &BufferConfig,
        context: &mut impl ActivateContext<Self>,
    ) -> bool {
        // Offline mode is best effort: some hosts never report it.
        let offline = buffer_config.process_mode == ProcessMode::Offline;
        self.engine.prepare(
            buffer_config.sample_rate,
            buffer_config.max_buffer_size as usize,
            offline,
        );
        // Constant per sample rate; never changes with oversampling or lookahead.
        context.set_latency_samples(self.engine.latency_samples());
        true
    }

    fn reset(&mut self) {
        self.engine.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let params = self.params.engine_params();
        if let [left, right] = buffer.as_slice() {
            self.engine.process(left, right, &params);
        }
        // TODO(M5/M6): publish `self.engine.meter()` to the editor (atomics + rtrb ring).
        ProcessStatus::Normal
    }
}

impl ClapPlugin for Rozkurwiator {
    const CLAP_ID: &'static str = "com.github.masingbackstage.rozkurwiator-3000";
    const CLAP_DESCRIPTION: Option<&'static str> =
        Some("Mastering maximizer: saturation, detail-preserving clipper, true-peak limiter");
    const CLAP_MANUAL_URL: Option<&'static str> = Some(env!("CARGO_PKG_REPOSITORY"));
    const CLAP_SUPPORT_URL: Option<&'static str> =
        Some("https://github.com/masingbackstage/rozkurwiator-3000/issues");
    const CLAP_FEATURES: &'static [ClapFeature] = &[
        ClapFeature::AudioEffect,
        ClapFeature::Stereo,
        ClapFeature::Mastering,
        ClapFeature::Limiter,
    ];
}

impl Vst3Plugin for Rozkurwiator {
    // Never change this: hosts identify the plugin by it.
    const VST3_CLASS_ID: [u8; 16] = *b"Rozkurwiator3000";
    const VST3_SUBCATEGORIES: &'static [Vst3SubCategory] = &[
        Vst3SubCategory::Fx,
        Vst3SubCategory::Dynamics,
        Vst3SubCategory::Mastering,
    ];
}

nice_export_clap!(Rozkurwiator);
nice_export_vst3!(Rozkurwiator);
