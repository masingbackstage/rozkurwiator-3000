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
        // Old alpha state: fill in parameters it predates, drop the ones that no longer exist.
        params::migrate_state(&mut state.params);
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

    use nice_plug::params::InternalParamMut;
    use nice_plug::plugin::ParamValue;

    use super::*;

    /// Loads `state` the way nice-plug does (`wrapper/state.rs`, `deserialize_object`):
    /// `filter_state`, then only the parameters present are set.
    fn load(params: &RkParams, state: &mut PluginState) {
        Rozkurwiator::filter_state(state);
        let map: Vec<(String, ParamPtr)> = params
            .param_map()
            .into_iter()
            .map(|(id, ptr, _)| (id, ptr))
            .collect();
        for (id, value) in &state.params {
            let (_, ptr) = map
                .iter()
                .find(|(known, _)| known == id)
                .unwrap_or_else(|| panic!("unknown parameter {id} reaches nice-plug"));
            // SAFETY: the pointers come from `params`, which outlives this loop.
            unsafe {
                match (*ptr, value) {
                    (ParamPtr::FloatParam(p), ParamValue::F32(v)) => {
                        (*p)._internal_set_plain_value(*v);
                    }
                    (ParamPtr::BoolParam(p), ParamValue::Bool(v)) => {
                        (*p)._internal_set_plain_value(*v);
                    }
                    (ParamPtr::EnumParam(p), ParamValue::String(v)) => {
                        assert!((*p).set_from_id(v), "unknown enum ID {v} for {id}");
                    }
                    (ptr, value) => panic!("{id}: {value:?} does not fit {ptr:?}"),
                }
            }
        }
    }

    /// An instance with non-default monitoring and BALANCE settings, as on a running plugin
    /// before a project or preset is recalled.
    fn busy_instance() -> RkParams {
        let params = RkParams::default();
        let mut state = PluginState {
            version: env!("CARGO_PKG_VERSION").into(),
            params: BTreeMap::from([
                ("push".to_owned(), ParamValue::F32(14.0)),
                ("balance".to_owned(), ParamValue::F32(40.0)),
                ("sat_amt".to_owned(), ParamValue::F32(55.0)),
                ("sat_freq".to_owned(), ParamValue::F32(3.0)),
                ("attack".to_owned(), ParamValue::F32(50.0)),
                ("compare".to_owned(), ParamValue::String("wet".into())),
                ("delta_solo".to_owned(), ParamValue::String("lim".into())),
                ("sat_bypass".to_owned(), ParamValue::Bool(true)),
                ("lim_bypass".to_owned(), ParamValue::Bool(true)),
            ]),
            fields: BTreeMap::new(),
        };
        load(&params, &mut state);
        assert_eq!(params.balance.value(), 40.0);
        assert!(!params.engine_params().sat_on && !params.engine_params().lim_on);
        assert_eq!(params.engine_params().sat_freq_hz, 160.0);
        assert_eq!(params.attack.value(), 50.0);
        params
    }

    /// State saved by an alpha build (module switches, before BALANCE, COMPARE and DELTA
    /// SOLO) loads into a running instance with the old behaviour: BALANCE 100 %, COMPARE
    /// OFF, DELTA SOLO ALL, saturation switched off becomes drive 0, and every module runs
    /// (no bypass, #61), whatever the instance had. Nothing retired reaches nice-plug.
    #[test]
    fn old_alpha_state_loads() {
        let params = busy_instance();
        let mut state = PluginState {
            version: "0.1.0".into(),
            params: BTreeMap::from([
                ("push".to_owned(), ParamValue::F32(12.0)),
                ("sat_on".to_owned(), ParamValue::Bool(false)),
                ("sat_amt".to_owned(), ParamValue::F32(30.0)),
                ("clip_on".to_owned(), ParamValue::Bool(false)),
                ("lim_on".to_owned(), ParamValue::Bool(false)),
                ("matched_bypass".to_owned(), ParamValue::Bool(true)),
                ("sat_tilt".to_owned(), ParamValue::F32(4.0)),
                ("sat_side".to_owned(), ParamValue::F32(6.0)),
                ("ms".to_owned(), ParamValue::Bool(true)),
                ("true_peak".to_owned(), ParamValue::Bool(true)),
            ]),
            fields: BTreeMap::new(),
        };
        load(&params, &mut state);
        for retired in params::RETIRED_IDS {
            assert!(!state.params.contains_key(*retired), "{retired} kept");
        }
        let p = params.engine_params();
        assert_eq!(p.push_db, 12.0);
        assert_eq!(p.balance, rozkurwiator_dsp::LEGACY_BALANCE);
        assert_eq!(p.balance, 100.0);
        assert_eq!(p.sat_amount, 0.0);
        assert_eq!(p.sat_freq_hz, 0.0, "FREQ is OFF, not what the instance had");
        assert_eq!(p.attack, 0.0, "ATTACK is OFF, not what the instance had");
        assert_eq!(p.compare, rozkurwiator_dsp::Compare::Off);
        assert_eq!(p.delta_solo, rozkurwiator_dsp::DeltaSolo::All);
        assert!(p.sat_on && p.clip_on && p.lim_on);
    }

    /// A new instance adds no gain (#55), and a project saved with another Push, by this
    /// version or an alpha, keeps it.
    #[test]
    fn push_starts_at_zero_and_saved_push_stays() {
        assert_eq!(RkParams::default().engine_params().push_db, 0.0);
        for version in ["0.1.0", env!("CARGO_PKG_VERSION")] {
            for push in [14.0_f32, 9.5, 0.0] {
                let params = RkParams::default();
                let mut state = PluginState {
                    version: version.into(),
                    params: BTreeMap::from([("push".to_owned(), ParamValue::F32(push))]),
                    fields: BTreeMap::new(),
                };
                load(&params, &mut state);
                assert_eq!(params.engine_params().push_db, push, "{version}");
            }
        }
    }

    /// BALANCE saved before #29 loads with the clipper offset it had at the saved Push, from
    /// both earlier generations (alpha.2 without `clip_mode`, test builds with it), and
    /// migrating again changes nothing.
    #[test]
    fn old_balance_keeps_its_clipper_offset() {
        for clip_mode in [None, Some("clip")] {
            for push in [0.0_f32, 4.0, 6.0, 10.0, 14.0, 24.0] {
                for old in [
                    None,
                    Some(100.0_f32),
                    Some(93.0),
                    Some(70.0),
                    Some(50.0),
                    Some(0.0),
                ] {
                    let mut map = BTreeMap::from([
                        ("push".to_owned(), ParamValue::F32(push)),
                        ("sat_amt".to_owned(), ParamValue::F32(20.0)),
                    ]);
                    if let Some(mode) = clip_mode {
                        map.insert("clip_mode".to_owned(), ParamValue::String(mode.into()));
                    }
                    if let Some(old) = old {
                        map.insert("balance".to_owned(), ParamValue::F32(old));
                    }
                    let mut state = PluginState {
                        version: "0.1.0".into(),
                        params: map,
                        fields: BTreeMap::new(),
                    };
                    let params = busy_instance();
                    load(&params, &mut state);
                    let once = format!("{:?}", state.params);
                    params::migrate_state(&mut state.params);
                    assert_eq!(once, format!("{:?}", state.params), "not idempotent");

                    let p = params.engine_params();
                    let was = ((1.0 - old.unwrap_or(100.0) / 100.0) * push).min(6.0);
                    let is = rozkurwiator_dsp::params::clip_offset_db(p.push_db, p.balance);
                    assert!(
                        (was - is).abs() < 1e-3,
                        "Push {push}, {old:?}: {was} {is} dB"
                    );
                }
            }
        }
    }

    /// DETAIL saved at the old default (#28) stays at 100%, from every generation of states,
    /// also when it is missing; a running instance's value never leaks in.
    #[test]
    fn old_detail_is_kept() {
        for newer in [&[][..], &["clip_mode"], &["clip_mode", "sat_freq"]] {
            for (saved, want) in [(Some(100.0_f32), 100.0), (Some(60.0), 60.0), (None, 100.0)] {
                let mut map = BTreeMap::from([("push".to_owned(), ParamValue::F32(12.0))]);
                for id in newer {
                    let value = match *id {
                        "clip_mode" => ParamValue::String("clip".into()),
                        _ => ParamValue::F32(0.0),
                    };
                    map.insert((*id).to_owned(), value);
                }
                if let Some(saved) = saved {
                    map.insert("clip_detail".to_owned(), ParamValue::F32(saved));
                }
                let mut state = PluginState {
                    version: "0.1.0".into(),
                    params: map,
                    fields: BTreeMap::new(),
                };
                let params = busy_instance();
                load(&params, &mut state);
                assert_eq!(params.clip_detail.value(), want, "{newer:?} {saved:?}");
            }
        }
    }

    /// EVEN/ODD saved before #32 loads with the saturation curve it had, from both earlier
    /// generations (DRIVE is rescaled first in the older one), also with saturation off.
    #[test]
    fn old_even_odd_keeps_its_curve() {
        use rozkurwiator_dsp::params::{legacy_drive, legacy_even_odd};
        use rozkurwiator_dsp::saturation::{SaturationParams, curve};
        for clip_mode in [None, Some("clip")] {
            for sat_on in [true, false] {
                for (drive, old) in [
                    (30.0_f32, 50.0_f32),
                    (100.0, 80.0),
                    (45.0, 0.0),
                    (0.0, 50.0),
                ] {
                    let mut map = BTreeMap::from([
                        ("push".to_owned(), ParamValue::F32(12.0)),
                        ("sat_amt".to_owned(), ParamValue::F32(drive)),
                        ("sat_char".to_owned(), ParamValue::F32(old)),
                        ("sat_on".to_owned(), ParamValue::Bool(sat_on)),
                    ]);
                    let mut now = legacy_drive(drive);
                    if let Some(mode) = clip_mode {
                        map.insert("clip_mode".to_owned(), ParamValue::String(mode.into()));
                        now = drive;
                    }
                    let mut state = PluginState {
                        version: "0.1.0".into(),
                        params: map,
                        fields: BTreeMap::new(),
                    };
                    let params = busy_instance();
                    load(&params, &mut state);
                    let once = format!("{:?}", state.params);
                    params::migrate_state(&mut state.params);
                    assert_eq!(once, format!("{:?}", state.params), "not idempotent");

                    let p = params.engine_params();
                    assert_eq!(p.sat_amount, if sat_on { now } else { 0.0 });
                    assert!((p.sat_character - legacy_even_odd(now, old)).abs() < 1e-4);
                    let is = SaturationParams::from(&p).curve();
                    if sat_on && drive > 0.0 {
                        // The mapping before #32.
                        let t = 0.577 * f64::from(old) / 100.0;
                        let g = curve::g_for_thd(curve::drive_thd(f64::from(now)), t);
                        assert!((is.g() / g - 1.0).abs() < 1e-3, "{} {g}", is.g());
                        assert!((is.t() - t).abs() < 1e-3, "{} {t}", is.t());
                    } else {
                        assert!(is.is_identity());
                    }
                }
            }
        }
    }

    /// Saturation that was on keeps its drive; current state is left alone.
    #[test]
    fn current_state_is_not_migrated() {
        let params = busy_instance();
        let mut state = PluginState {
            version: "0.1.0".into(),
            params: BTreeMap::from([
                ("push".to_owned(), ParamValue::F32(12.0)),
                ("sat_on".to_owned(), ParamValue::Bool(true)),
                ("sat_amt".to_owned(), ParamValue::F32(30.0)),
            ]),
            fields: BTreeMap::new(),
        };
        load(&params, &mut state);
        // DRIVE is rescaled to the larger range (#30) and sounds as before.
        assert_eq!(
            params.sat_amt.value(),
            rozkurwiator_dsp::params::legacy_drive(30.0)
        );

        let mut state = PluginState {
            version: env!("CARGO_PKG_VERSION").into(),
            params: BTreeMap::from([
                ("push".to_owned(), ParamValue::F32(10.0)),
                ("balance".to_owned(), ParamValue::F32(70.0)),
                ("sat_amt".to_owned(), ParamValue::F32(30.0)),
                ("sat_char".to_owned(), ParamValue::F32(50.0)),
                ("sat_freq".to_owned(), ParamValue::F32(2.0)),
                (
                    "clip_mode".to_owned(),
                    ParamValue::String("transparent".into()),
                ),
                ("clip_speed".to_owned(), ParamValue::F32(80.0)),
                ("attack".to_owned(), ParamValue::F32(65.0)),
                ("compare".to_owned(), ParamValue::String("dry".into())),
                ("delta_solo".to_owned(), ParamValue::String("clip".into())),
                ("sat_bypass".to_owned(), ParamValue::Bool(false)),
                ("clip_bypass".to_owned(), ParamValue::Bool(true)),
                ("lim_bypass".to_owned(), ParamValue::Bool(false)),
            ]),
            fields: BTreeMap::new(),
        };
        load(&params, &mut state);
        let p = params.engine_params();
        assert_eq!(p.balance, 70.0);
        assert_eq!((p.sat_on, p.clip_on, p.lim_on), (true, false, true));
        assert_eq!(p.sat_amount, 30.0);
        assert_eq!(p.sat_character, 50.0);
        assert_eq!(p.sat_freq_hz, 80.0);
        assert_eq!(p.clip_mode, rozkurwiator_dsp::ClipMode::Transparent);
        assert_eq!(p.clip_speed, 80.0);
        assert_eq!(p.attack, 65.0);
        assert_eq!(p.compare, rozkurwiator_dsp::Compare::Dry);
        assert_eq!(p.delta_solo, rozkurwiator_dsp::DeltaSolo::Clip);
    }
}

nice_export_clap!(Rozkurwiator);
nice_export_vst3!(Rozkurwiator);
