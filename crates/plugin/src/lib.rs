//! Rozkurwiator 3000: nice-plug glue for the VST3 and CLAP builds.
//!
//! All signal processing lives in `rozkurwiator-dsp` and the editor in `rozkurwiator-ui`; this
//! crate maps host parameters to [`EngineParams`](rozkurwiator_dsp::EngineParams), owns the
//! persisted state, carries meter data to the editor ([`telemetry`]) and exports the plugin. Framework-specific code stays in this crate and in `rozkurwiator-ui`, so moving away
//! from nice-plug stays cheap.

use std::sync::Arc;

use nice_plug::prelude::*;
use nice_plug_egui::{EguiEditor, EguiEditorState};
use rozkurwiator_dsp::{Engine, MeterFrame};

mod editor;
mod format;
pub mod params;
pub mod telemetry;

pub use params::RkParams;

use crate::telemetry::{AudioTelemetry, FRAME_SAMPLES, GuiTelemetry};

/// The plugin instance.
pub struct Rozkurwiator {
    params: Arc<RkParams>,
    engine: Engine,
    editor_state: Arc<EguiEditorState>,
    telemetry: AudioTelemetry,
    /// Moved into the editor by [`Plugin::editor`].
    gui_telemetry: Option<GuiTelemetry>,
    /// Mono input after Push for the current engine call (scope and history).
    pushed: [f32; FRAME_SAMPLES],
}

impl Default for Rozkurwiator {
    fn default() -> Self {
        let (telemetry, gui_telemetry) = telemetry::channel();
        Self {
            params: Arc::new(RkParams::default()),
            engine: Engine::new(),
            editor_state: editor::default_state(),
            telemetry,
            gui_telemetry: Some(gui_telemetry),
            pushed: [0.0; FRAME_SAMPLES],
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
    type Editor = EguiEditor<editor::EditorApp>;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn editor(&mut self, _async_executor: AsyncExecutor<Self>) -> Option<Self::Editor> {
        editor::create(
            self.params.clone(),
            self.editor_state.clone(),
            self.gui_telemetry.take()?,
        )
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
        let latency = self.engine.latency_samples();
        context.set_latency_samples(latency);
        self.telemetry.prepare(buffer_config.sample_rate, latency);
        true
    }

    fn reset(&mut self) {
        self.engine.reset();
        self.telemetry.reset();
    }

    fn process(
        &mut self,
        buffer: &mut Buffer,
        _aux: &mut AuxiliaryBuffers,
        _context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let params = self.params.engine_params();
        if self.telemetry.take_reset_request() {
            // TODO(M5): reset integrated loudness and true-peak max in the engine.
        }
        let editor_open = self.editor_state.is_open();
        let push = 10f32.powf(params.push_db / 20.0);
        if let [left, right] = buffer.as_slice() {
            // Engine calls of at most FRAME_SAMPLES, so each history frame has its own meter.
            for (l, r) in left
                .chunks_mut(FRAME_SAMPLES)
                .zip(right.chunks_mut(FRAME_SAMPLES))
            {
                let pushed = &mut self.pushed[..l.len()];
                for ((p, &a), &b) in pushed.iter_mut().zip(l.iter()).zip(r.iter()) {
                    *p = 0.5 * (a + b) * push;
                }
                self.engine.process(l, r, &params);
                let meter: MeterFrame = self.engine.meter();
                self.telemetry.publish(pushed, l, r, &meter, editor_open);
            }
        }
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
