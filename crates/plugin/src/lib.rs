//! Rozkurwiator 3000: nice-plug glue for the VST3 and CLAP builds.
//!
//! All signal processing lives in `rozkurwiator-dsp` and the editor in `rozkurwiator-ui`; this
//! crate maps host parameters to [`EngineParams`](rozkurwiator_dsp::EngineParams), owns the
//! persisted state, carries meter data to the editor ([`telemetry`]) and exports the plugin. Framework-specific code stays in this crate and in `rozkurwiator-ui`, so moving away
//! from nice-plug stays cheap.

use std::sync::{Arc, Mutex, PoisonError};

use nice_plug::prelude::*;
use nice_plug_egui::{EguiEditor, EguiEditorState};
use rozkurwiator_dsp::clipper::ShapeTables;
use rozkurwiator_dsp::{Engine, MeterFrame};

mod editor;
mod format;
pub mod learn;
pub mod params;
pub mod telemetry;

pub use params::RkParams;

use crate::telemetry::{AudioTelemetry, FRAME_SAMPLES, GuiTelemetry};

/// Clipper SHAPE tables in flight between the audio thread and the background thread.
const SHAPE_RING: usize = 8;

/// Process calls after which an unanswered SHAPE build is requested again.
const SHAPE_RETRY_CALLS: u32 = 2000;

/// Work the audio thread hands to nice-plug's background thread.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Task {
    /// Build clipper SHAPE tables for this σ and send them back; also drop retired tables.
    BuildShape(f64),
}

/// The plugin instance.
pub struct Rozkurwiator {
    params: Arc<RkParams>,
    engine: Engine,
    /// SHAPE tables built on the background thread, waiting to be installed.
    shapes_ready: rtrb::Consumer<ShapeTables>,
    /// Replaced SHAPE tables, dropped on the background thread.
    shapes_retired: rtrb::Producer<ShapeTables>,
    /// The background thread's ends of both rings.
    shape_worker: Arc<Mutex<(rtrb::Producer<ShapeTables>, rtrb::Consumer<ShapeTables>)>>,
    /// A build is in flight, so it is requested once; process calls since the request.
    shape_in_flight: Option<u32>,
    editor_state: Arc<EguiEditorState>,
    telemetry: AudioTelemetry,
    /// Moved into the editor by [`Plugin::editor`].
    gui_telemetry: Option<GuiTelemetry>,
    /// Mono input after Push for the current engine call (scope and history).
    pushed: [[f32; FRAME_SAMPLES]; 2],
}

impl Default for Rozkurwiator {
    fn default() -> Self {
        let params = Arc::new(RkParams::default());
        let (telemetry, gui_telemetry) = telemetry::channel(params.clone());
        let (ready_tx, ready_rx) = rtrb::RingBuffer::new(SHAPE_RING);
        let (retired_tx, retired_rx) = rtrb::RingBuffer::new(SHAPE_RING);
        let mut engine = Engine::new();
        engine.set_external_shape_tables(true);
        Self {
            params,
            engine,
            shapes_ready: ready_rx,
            shapes_retired: retired_tx,
            shape_worker: Arc::new(Mutex::new((ready_tx, retired_rx))),
            shape_in_flight: None,
            editor_state: editor::default_state(),
            telemetry,
            gui_telemetry: Some(gui_telemetry),
            pushed: [[0.0; FRAME_SAMPLES]; 2],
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
    type BackgroundTask = Task;
    type Editor = EguiEditor<editor::EditorApp>;

    fn params(&self) -> Arc<dyn Params> {
        self.params.clone()
    }

    fn filter_state(state: &mut PluginState) {
        // Old alpha state: drop parameters that no longer exist (nice-plug would skip them
        // too, with a debug warning).
        state
            .params
            .retain(|id, _| !params::RETIRED_IDS.contains(&id.as_str()));
    }

    fn task_executor(&mut self) -> TaskExecutor<Self> {
        let worker = self.shape_worker.clone();
        Box::new(move |task| match task {
            Task::BuildShape(sigma) => {
                let tables = ShapeTables::new(sigma);
                let mut ends = worker.lock().unwrap_or_else(PoisonError::into_inner);
                let (ready, retired) = &mut *ends;
                while let Ok(old) = retired.pop() {
                    drop(old);
                }
                // A full ring means the audio thread is not running; the next request
                // rebuilds.
                let _ = ready.push(tables);
            }
        })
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
        // Start with the right SHAPE curve; later changes are built in the background.
        self.engine.prime_shape_tables(&self.params.engine_params());
        while self.shapes_ready.pop().is_ok() {}
        self.shape_in_flight = None;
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
        context: &mut impl ProcessContext<Self>,
    ) -> ProcessStatus {
        let params = self.params.engine_params();
        if self.telemetry.take_reset_request() {
            self.engine.reset_meters();
            self.telemetry.reset_meters();
        }
        self.update_shape_tables(context);
        let editor_open = self.editor_state.is_open();
        let push = 10f32.powf(params.push_db / 20.0);
        if let [left, right] = buffer.as_slice() {
            // Engine calls of at most FRAME_SAMPLES, so each history frame has its own meter.
            for (l, r) in left
                .chunks_mut(FRAME_SAMPLES)
                .zip(right.chunks_mut(FRAME_SAMPLES))
            {
                self.telemetry.capture_input(l, r);
                let n = l.len();
                let [pushed_l, pushed_r] = &mut self.pushed;
                for (p, &x) in pushed_l[..n].iter_mut().zip(l.iter()) {
                    *p = x * push;
                }
                for (p, &x) in pushed_r[..n].iter_mut().zip(r.iter()) {
                    *p = x * push;
                }
                self.engine.process(l, r, &params);
                let meter: MeterFrame = self.engine.meter();
                self.telemetry
                    .publish(&pushed_l[..n], &pushed_r[..n], l, r, &meter, editor_open);
            }
        }
        ProcessStatus::Normal
    }
}

impl Rozkurwiator {
    /// Installs SHAPE tables that arrived from the background thread and requests new ones
    /// when SHAPE moved. Real-time safe: building and freeing happen on the background thread.
    fn update_shape_tables(&mut self, context: &mut impl ProcessContext<Self>) {
        // Only install when the retired tables have somewhere to go.
        while self.shapes_retired.slots() > 0 {
            let Ok(tables) = self.shapes_ready.pop() else {
                break;
            };
            // One build at a time, so this is the one in flight.
            self.shape_in_flight = None;
            let old = self.engine.install_shape_tables(tables);
            let _ = self.shapes_retired.push(old);
        }
        // The request reflects the parameters of the previous call; one block late is fine.
        if let Some(calls) = &mut self.shape_in_flight {
            *calls += 1;
            // A task the host's queue dropped never answers: ask again after a while.
            if *calls > SHAPE_RETRY_CALLS {
                self.shape_in_flight = None;
            }
        }
        if let Some(sigma) = self.engine.shape_request()
            && self.shape_in_flight.is_none()
        {
            self.shape_in_flight = Some(0);
            context.execute_background(Task::BuildShape(sigma));
        }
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

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use nice_plug::plugin::ParamValue;

    use super::*;

    /// State saved by an alpha build (module switches, all off) loads: the retired IDs are
    /// dropped before nice-plug sees them and every remaining ID is a parameter.
    #[test]
    fn old_alpha_state_loads() {
        let mut state = PluginState {
            version: "0.1.0".into(),
            params: BTreeMap::from([
                ("push".to_owned(), ParamValue::F32(12.0)),
                ("sat_on".to_owned(), ParamValue::Bool(false)),
                ("clip_on".to_owned(), ParamValue::Bool(false)),
                ("lim_on".to_owned(), ParamValue::Bool(false)),
                ("matched_bypass".to_owned(), ParamValue::Bool(true)),
                ("true_peak".to_owned(), ParamValue::Bool(true)),
            ]),
            fields: BTreeMap::new(),
        };
        Rozkurwiator::filter_state(&mut state);
        let params = RkParams::default();
        let ids: Vec<String> = params
            .param_map()
            .into_iter()
            .map(|(id, _, _)| id)
            .collect();
        let kept: Vec<&str> = state.params.keys().map(String::as_str).collect();
        assert_eq!(kept, ["push", "true_peak"]);
        assert!(kept.iter().all(|k| ids.iter().any(|id| id == k)));
        for retired in params::RETIRED_IDS {
            assert!(!ids.iter().any(|id| id == retired), "{retired} is retired");
        }
    }
}

nice_export_clap!(Rozkurwiator);
nice_export_vst3!(Rozkurwiator);
