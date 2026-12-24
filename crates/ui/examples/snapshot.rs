//! Renders the editor offscreen to PNG files, without a window or GPU.
//!
//! ```sh
//! cargo run -p rozkurwiator-ui --example snapshot -- <output-dir>
//! ```
//!
//! A demo host holds the parameters and a small simulation (a port of the mockup's) feeds the
//! meters, WAVEFORM and SCOPE. egui's tessellated output is rasterized on the CPU, so the PNGs
//! show the same triangles a GPU would draw.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use rozkurwiator_ui::display::{ScopeView, ScopeZoom, Tab};
use rozkurwiator_ui::egui::{
    self, ColorImage, Context, Event, ImageData, Pos2, RawInput, Rect, TextureFilter, TextureId,
    epaint::Primitive, pos2, vec2,
};
use rozkurwiator_ui::{
    AbState, EditorUi, HistoryFrame, LearnStatus, MeterReadout, NO_VALUE, PARAM_COUNT, ParamHost,
    ParamId, Readout, ScopeSnapshot, ScopeTriggerMode, TelemetrySource,
};

// ---------------------------------------------------------------------------------------------
// Demo host

struct DemoHost {
    values: [f32; PARAM_COUNT],
    target: f32,
    ab: AbState,
    preset: String,
    zoom: f32,
}

impl DemoHost {
    fn new(zoom: f32) -> Self {
        let mut values = [0.0; PARAM_COUNT];
        for id in ParamId::ALL {
            values[id.index()] = id.default_normalized();
        }
        Self {
            values,
            target: -4.0,
            ab: AbState::default(),
            preset: "Default".to_owned(),
            zoom,
        }
    }

    fn plain(&self, id: ParamId) -> f32 {
        id.unnormalize(self.values[id.index()])
    }

    fn on(&self, id: ParamId) -> bool {
        ParamId::is_on(self.values[id.index()])
    }
}

impl ParamHost for DemoHost {
    fn normalized(&self, id: ParamId) -> f32 {
        self.values[id.index()]
    }
    fn begin_edit(&mut self, _id: ParamId) {}
    fn set_normalized(&mut self, id: ParamId, normalized: f32) {
        self.values[id.index()] = normalized;
    }
    fn end_edit(&mut self, _id: ParamId) {}
    fn target_lufs(&self) -> f32 {
        self.target
    }
    fn set_target_lufs(&mut self, lufs: f32) {
        self.target = lufs;
    }
    fn ab_state(&self) -> AbState {
        self.ab.clone()
    }
    fn set_ab_state(&mut self, state: AbState) {
        self.ab = state;
    }
    fn last_preset(&self) -> String {
        self.preset.clone()
    }
    fn set_last_preset(&mut self, name: &str) {
        name.clone_into(&mut self.preset);
    }
    fn zoom(&self) -> f32 {
        self.zoom
    }
    fn set_zoom(&mut self, zoom: f32, _width: u32, _height: u32) {
        self.zoom = zoom;
    }
}

// ---------------------------------------------------------------------------------------------
// Simulation (mono, simplified port of the mockup's)

const FS: f32 = 48000.0;
const BEAT: u64 = 22500;
const SCOPE_LEN: usize = 4800; // 100 ms
const SCOPE_PRE: usize = 960; // 20 ms before the trigger

fn db(lin: f32) -> f32 {
    20.0 * lin.max(1e-6).log10()
}

fn lin(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

#[derive(Default)]
struct Biquad {
    z: [f32; 2],
}

impl Biquad {
    fn run(&mut self, c: [f32; 5], x: f32) -> f32 {
        let y = c[0] * x + self.z[0];
        self.z[0] = c[1] * x - c[3] * y + self.z[1];
        self.z[1] = c[2] * x - c[4] * y;
        y
    }
}

const KW1: [f32; 5] = [
    1.535_124_9,
    -2.691_696_2,
    1.198_392_8,
    -1.690_659_3,
    0.732_480_8,
];
const KW2: [f32; 5] = [1.0, -2.0, 1.0, -1.990_047_5, 0.990_072_25];

struct Sim {
    n: u64,
    kph: f32,
    hat_lp: f32,
    saw: [f32; 3],
    syn_lp: f32,
    det: f32,
    g: f32,
    g_avg: f32,
    rng: u32,
    kw: [Biquad; 2],
    blk_sum: f32,
    blk_cnt: u32,
    blocks: Vec<f32>,
    gated: Vec<f32>,
    /// Ring of the last 100 ms (input after Push, output); `ring_pos` is the oldest.
    ring_in: Vec<f32>,
    ring_out: Vec<f32>,
    ring_pos: usize,
    /// While capturing: samples still to record, and whether the ceiling triggered it.
    capture: Option<(usize, bool)>,
    since_capture: usize,
    was_over: bool,
    trigger: ScopeTriggerMode,
    // Outputs.
    frames: Vec<HistoryFrame>,
    meters: MeterReadout,
    scope: ScopeSnapshot,
    scope_new: bool,
}

impl Sim {
    fn new() -> Self {
        Self {
            n: 0,
            kph: 0.0,
            hat_lp: 0.0,
            saw: [0.0, 0.3, 0.6],
            syn_lp: 0.0,
            det: 0.0,
            g: 1.0,
            g_avg: 1.0,
            rng: 0x1234_5678,
            kw: [Biquad::default(), Biquad::default()],
            blk_sum: 0.0,
            blk_cnt: 0,
            blocks: Vec::new(),
            gated: Vec::new(),
            ring_in: vec![0.0; SCOPE_LEN],
            ring_out: vec![0.0; SCOPE_LEN],
            ring_pos: 0,
            capture: None,
            since_capture: 0,
            was_over: false,
            trigger: ScopeTriggerMode::Transient,
            frames: Vec::new(),
            meters: MeterReadout::default(),
            scope: ScopeSnapshot::default(),
            scope_new: false,
        }
    }

    fn noise(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as f32 / u32::MAX as f32 * 2.0 - 1.0
    }

    fn lufs(ms: f32) -> f32 {
        -0.691 + 10.0 * (2.0 * ms).max(1e-12).log10()
    }

    /// Processes `len` samples as one history frame.
    fn chunk(&mut self, host: &DemoHost, len: u32) {
        use std::f32::consts::TAU;
        // BALANCE lifts the clipper threshold above the ceiling; the limiter does the rest.
        let curve = curve_params(host);
        self.meters.clip_offset_db = curve.clip_offset_db;
        // COMPARE WET: a plausible frozen match for the demo material.
        self.meters.comparing = host.plain(ParamId::Compare) >= 0.5;
        self.meters.match_gain_db = if host.plain(ParamId::Compare) == 1.0 {
            -8.6
        } else {
            0.0
        };
        let transfer = rozkurwiator_ui::curve::Transfer::default();
        let ceil = lin(host.plain(ParamId::Ceiling));
        let push = lin(host.plain(ParamId::Push));
        let detail = host.plain(ParamId::ClipDetail) / 100.0;
        let a_det = 1.0 - (-TAU * 1500.0 / FS).exp();
        let a_rel = 1.0 - (-1.0 / (host.plain(ParamId::LimRel) / 1000.0 * FS)).exp();
        let trim = lin(host.plain(ParamId::OutTrim));
        let on = |id: ParamId| !ParamId::is_on(host.normalized(id));
        let (clip_on, lim_on) = (on(ParamId::ClipBypass), on(ParamId::LimBypass));

        let (mut in_pk, mut out_pk, mut pre_pk, mut post_pk, mut push_pk, mut min_g) =
            (0f32, 0f32, 0f32, 0f32, 0f32, 1f32);
        for _ in 0..len {
            let n = self.n;
            self.n += 1;
            let pos = n % BEAT;
            let tk = pos as f32 / FS;
            if pos == 0 {
                self.kph = 0.0;
            }
            self.kph += TAU * (48.0 + 110.0 * (-tk * 30.0).exp()) / FS;
            let click = self.noise();
            let kick =
                self.kph.sin() * (-tk * 6.0).exp() * 0.95 + click * (-tk * 500.0).exp() * 0.35;
            let bass = 0.32 * (TAU * 55.0 * n as f32 / FS).sin() * (1.0 - (-tk * 8.0).exp());
            let p8 = n % (BEAT / 2);
            let th = p8 as f32 / FS;
            let hn = self.noise();
            self.hat_lp += 0.6 * (hn - self.hat_lp);
            let hat = (hn - self.hat_lp) * (-th * 45.0).exp() * if p8 == pos { 0.05 } else { 0.14 };
            let mut syn = 0.0;
            for (k, f) in [220.0, 277.18, 329.63].into_iter().enumerate() {
                self.saw[k] = (self.saw[k] + f / FS) % 1.0;
                syn += self.saw[k] * 2.0 - 1.0;
            }
            self.syn_lp += 0.08 * (syn - self.syn_lp);
            let synth = self.syn_lp * 0.09 * (0.6 + 0.4 * (TAU * 0.25 * n as f32 / FS).sin());
            let s = (kick + bass + hat + synth) * 0.62;

            let pushed = s * push;
            let mut x = (transfer.saturation)(pushed, &curve);
            let pre = x.abs();
            if clip_on {
                self.det += a_det * (x - self.det);
                let low = self.det;
                let high = x - low;
                x = (transfer.clipper)(low + (1.0 - detail) * high, &curve) + detail * high;
            }
            let post = x.abs();
            if lim_on {
                let a = x.abs();
                let req = if a > ceil { ceil / a } else { 1.0 };
                if req < self.g {
                    self.g = req;
                } else {
                    let rc = if host.on(ParamId::AutoRel) {
                        if self.g < self.g_avg - 0.01 {
                            a_rel * 4.0
                        } else {
                            a_rel * 0.5
                        }
                    } else {
                        a_rel
                    };
                    self.g += (1.0 - self.g) * rc;
                }
                self.g_avg += 0.0004 * (self.g - self.g_avg);
                x *= self.g;
                min_g = min_g.min(self.g);
            }
            let out = x.clamp(-ceil, ceil) * trim;
            self.scope_sample(pushed, out, pos == 0, ceil);
            in_pk = in_pk.max(s.abs());
            out_pk = out_pk.max(out.abs());
            pre_pk = pre_pk.max(pre);
            post_pk = post_pk.max(post);
            push_pk = push_pk.max(pushed.abs());

            let k1 = self.kw[0].run(KW1, out);
            let kw = self.kw[1].run(KW2, k1);
            self.blk_sum += kw * kw;
            self.blk_cnt += 1;
            if self.blk_cnt == 4800 {
                self.blocks.push(self.blk_sum / 4800.0);
                self.blk_sum = 0.0;
                self.blk_cnt = 0;
                self.new_block();
            }
        }
        let clip_gr = if clip_on {
            (db(pre_pk) - db(post_pk)).max(0.0)
        } else {
            0.0
        };
        let lim_gr = -db(min_g);
        let m = &mut self.meters;
        m.in_peak_db = m.in_peak_db.max(db(in_pk));
        m.out_peak_db = m.out_peak_db.max(db(out_pk));
        m.clip_gr_db = m.clip_gr_db.max(clip_gr);
        m.lim_gr_db = m.lim_gr_db.max(lim_gr);
        m.true_peak_db = if m.true_peak_db.is_nan() {
            db(out_pk)
        } else {
            m.true_peak_db.max(db(out_pk))
        };
        self.frames.push(HistoryFrame {
            samples: len,
            pushed_peak_db: db(push_pk),
            out_peak_db: db(out_pk),
            clip_gr_db: clip_gr,
            lim_gr_db: lim_gr,
            short_term_lufs: m.short_term_lufs,
        });
    }

    /// Records one sample pair and runs the scope trigger (like the plugin's telemetry: the
    /// kick start or the input crossing the ceiling, 20 ms before the trigger kept).
    fn scope_sample(&mut self, pushed: f32, out: f32, beat: bool, ceil: f32) {
        self.ring_in[self.ring_pos] = pushed;
        self.ring_out[self.ring_pos] = out;
        self.ring_pos = (self.ring_pos + 1) % SCOPE_LEN;
        self.since_capture += 1;
        let over = pushed.abs() > ceil;
        let rising = over && !self.was_over;
        self.was_over = over;
        if self.capture.is_none() && self.since_capture >= SCOPE_LEN {
            let start = match self.trigger {
                ScopeTriggerMode::Transient => beat.then_some(false),
                ScopeTriggerMode::OverCeiling => rising.then_some(true),
            };
            if let Some(by_ceiling) = start {
                self.capture = Some((SCOPE_LEN - SCOPE_PRE - 1, by_ceiling));
                self.since_capture = 0;
            }
        }
        match &mut self.capture {
            Some((0, by_ceiling)) => {
                let p = self.ring_pos;
                let head = SCOPE_LEN - p;
                self.scope.input[..head].copy_from_slice(&self.ring_in[p..]);
                self.scope.input[head..SCOPE_LEN].copy_from_slice(&self.ring_in[..p]);
                self.scope.output[..head].copy_from_slice(&self.ring_out[p..]);
                self.scope.output[head..SCOPE_LEN].copy_from_slice(&self.ring_out[..p]);
                self.scope.len = SCOPE_LEN;
                self.scope.trigger = SCOPE_PRE;
                self.scope.over_ceiling = *by_ceiling;
                self.scope.sample_rate = FS;
                self.scope_new = true;
                self.capture = None;
            }
            Some((left, _)) => *left -= 1,
            None => {}
        }
    }

    fn new_block(&mut self) {
        let mean = |b: &[f32], k: usize| {
            let s = &b[b.len().saturating_sub(k)..];
            s.iter().sum::<f32>() / s.len() as f32
        };
        self.meters.momentary_lufs = Self::lufs(mean(&self.blocks, 4));
        self.meters.short_term_lufs = Self::lufs(mean(&self.blocks, 30));
        if self.blocks.len() >= 4 {
            self.gated.push(mean(&self.blocks, 4));
        }
        let abs: Vec<f32> = self
            .gated
            .iter()
            .copied()
            .filter(|&e| Self::lufs(e) > -70.0)
            .collect();
        if !abs.is_empty() {
            let rel = Self::lufs(abs.iter().sum::<f32>() / abs.len() as f32) - 10.0;
            let g: Vec<f32> = abs.into_iter().filter(|&e| Self::lufs(e) > rel).collect();
            self.meters.integrated_lufs = Self::lufs(g.iter().sum::<f32>() / g.len() as f32);
        }
    }
}

fn curve_params(host: &DemoHost) -> rozkurwiator_ui::curve::CurveParams {
    rozkurwiator_ui::curve::CurveParams {
        ceiling_db: host.plain(ParamId::Ceiling),
        sat_on: !ParamId::is_on(host.normalized(ParamId::SatBypass)),
        sat_amount: host.plain(ParamId::SatAmt),
        sat_character: host.plain(ParamId::SatChar),
        sat_mix: host.plain(ParamId::SatMix),
        clip_on: !ParamId::is_on(host.normalized(ParamId::ClipBypass)),
        clip_transparent: ParamId::is_on(host.normalized(ParamId::ClipMode)),
        clip_shape: host.plain(ParamId::ClipShape),
        clip_symmetry: host.plain(ParamId::ClipSym),
        clip_offset_db: rozkurwiator_dsp::params::applied_clip_offset_db(
            host.plain(ParamId::Push),
            host.plain(ParamId::Balance),
            !ParamId::is_on(host.normalized(ParamId::ClipBypass)),
            !ParamId::is_on(host.normalized(ParamId::LimBypass)),
            ParamId::is_on(host.normalized(ParamId::TruePeak)),
        ),
    }
}

struct DemoTelemetry {
    sim: Sim,
}

impl TelemetrySource for DemoTelemetry {
    fn read_meters(&mut self) -> MeterReadout {
        let m = self.sim.meters;
        let s = &mut self.sim.meters;
        s.in_peak_db = NO_VALUE;
        s.out_peak_db = NO_VALUE;
        s.clip_gr_db = 0.0;
        s.lim_gr_db = 0.0;
        m
    }
    fn drain_history(&mut self, sink: &mut dyn FnMut(HistoryFrame)) {
        for f in self.sim.frames.drain(..) {
            sink(f);
        }
    }
    fn new_scope(&mut self) -> Option<&ScopeSnapshot> {
        std::mem::take(&mut self.sim.scope_new).then_some(&self.sim.scope)
    }
    fn sample_rate(&self) -> Option<f32> {
        Some(FS)
    }
    fn latency_samples(&self) -> Option<u32> {
        Some(575) // the real chain latency at 48 kHz
    }
    fn request_reset_integrated(&mut self) {}
    fn learn_available(&self) -> bool {
        true
    }
    fn request_learn(&mut self, _target_lufs: f32) {}
    fn learn_status(&mut self) -> LearnStatus {
        LearnStatus::Idle
    }
    fn set_scope_trigger(&mut self, mode: ScopeTriggerMode) {
        self.sim.trigger = mode;
    }
}

// ---------------------------------------------------------------------------------------------
// CPU rasterizer for egui's tessellated output

struct Texture {
    image: ColorImage,
    nearest: bool,
}

struct Canvas {
    w: usize,
    h: usize,
    px: Vec<[f32; 4]>, // premultiplied, gamma space, 0..1
}

impl Canvas {
    fn new(w: usize, h: usize) -> Self {
        Self {
            w,
            h,
            px: vec![[0.0, 0.0, 0.0, 1.0]; w * h],
        }
    }

    fn sample(tex: &Texture, uv: Pos2) -> [f32; 4] {
        let [tw, th] = tex.image.size;
        let fetch = |x: i64, y: i64| {
            let x = x.clamp(0, tw as i64 - 1) as usize;
            let y = y.clamp(0, th as i64 - 1) as usize;
            let c = tex.image.pixels[y * tw + x];
            [c.r(), c.g(), c.b(), c.a()].map(|v| f32::from(v) / 255.0)
        };
        let (fx, fy) = (uv.x * tw as f32, uv.y * th as f32);
        if tex.nearest {
            return fetch(fx.floor() as i64, fy.floor() as i64);
        }
        let (x0, y0) = ((fx - 0.5).floor(), (fy - 0.5).floor());
        let (tx, ty) = (fx - 0.5 - x0, fy - 0.5 - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let (a, b, c, d) = (
            fetch(x0, y0),
            fetch(x0 + 1, y0),
            fetch(x0, y0 + 1),
            fetch(x0 + 1, y0 + 1),
        );
        std::array::from_fn(|i| {
            (a[i] * (1.0 - tx) + b[i] * tx) * (1.0 - ty) + (c[i] * (1.0 - tx) + d[i] * tx) * ty
        })
    }

    fn triangle(&mut self, v: [&egui::epaint::Vertex; 3], clip: Rect, tex: &Texture) {
        let edge =
            |a: Pos2, b: Pos2, p: Pos2| (b.x - a.x) * (p.y - a.y) - (b.y - a.y) * (p.x - a.x);
        let (p0, p1, p2) = (v[0].pos, v[1].pos, v[2].pos);
        let area = edge(p0, p1, p2);
        if area.abs() < 1e-8 {
            return;
        }
        let min_x = p0.x.min(p1.x).min(p2.x).max(clip.min.x).max(0.0).floor() as i64;
        let max_x =
            p0.x.max(p1.x)
                .max(p2.x)
                .min(clip.max.x)
                .min(self.w as f32)
                .ceil() as i64;
        let min_y = p0.y.min(p1.y).min(p2.y).max(clip.min.y).max(0.0).floor() as i64;
        let max_y =
            p0.y.max(p1.y)
                .max(p2.y)
                .min(clip.max.y)
                .min(self.h as f32)
                .ceil() as i64;
        // Top-left rule so shared edges are drawn once.
        let top_left = |a: Pos2, b: Pos2| {
            let (dx, dy) = (b.x - a.x, b.y - a.y);
            if area > 0.0 {
                dy < 0.0 || (dy == 0.0 && dx > 0.0)
            } else {
                dy > 0.0 || (dy == 0.0 && dx < 0.0)
            }
        };
        let tl = [top_left(p1, p2), top_left(p2, p0), top_left(p0, p1)];
        for y in min_y..max_y {
            for x in min_x..max_x {
                let p = pos2(x as f32 + 0.5, y as f32 + 0.5);
                if !clip.contains(p) {
                    continue;
                }
                let w = [
                    edge(p1, p2, p) / area,
                    edge(p2, p0, p) / area,
                    edge(p0, p1, p) / area,
                ];
                let inside = (0..3).all(|i| w[i] > 0.0 || (w[i] == 0.0 && tl[i]));
                if !inside {
                    continue;
                }
                let uv = pos2(
                    w[0] * v[0].uv.x + w[1] * v[1].uv.x + w[2] * v[2].uv.x,
                    w[0] * v[0].uv.y + w[1] * v[1].uv.y + w[2] * v[2].uv.y,
                );
                let col = |i: usize| {
                    let c = |vv: &egui::epaint::Vertex| {
                        f32::from([vv.color.r(), vv.color.g(), vv.color.b(), vv.color.a()][i])
                            / 255.0
                    };
                    w[0] * c(v[0]) + w[1] * c(v[1]) + w[2] * c(v[2])
                };
                let t = Self::sample(tex, uv);
                let src: [f32; 4] = std::array::from_fn(|i| t[i] * col(i));
                let dst = &mut self.px[y as usize * self.w + x as usize];
                for i in 0..4 {
                    dst[i] = src[i] + dst[i] * (1.0 - src[3]);
                }
            }
        }
    }

    fn save(&self, path: &Path) {
        let file = std::fs::File::create(path).expect("create png");
        let mut enc =
            png::Encoder::new(std::io::BufWriter::new(file), self.w as u32, self.h as u32);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        let mut writer = enc.write_header().expect("png header");
        let data: Vec<u8> = self
            .px
            .iter()
            .flat_map(|p| [p[0], p[1], p[2]].map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8))
            .collect();
        writer.write_image_data(&data).expect("png data");
    }
}

struct Renderer {
    textures: HashMap<TextureId, Texture>,
}

impl Renderer {
    fn apply(&mut self, delta: &egui::TexturesDelta) {
        for (id, deltas) in &delta.set {
            for d in deltas {
                let ImageData::Color(image) = &d.image;
                let nearest = d.options.magnification == TextureFilter::Nearest;
                match d.pos {
                    None => {
                        let image = ColorImage::clone(image);
                        self.textures.insert(*id, Texture { image, nearest });
                    }
                    Some([px, py]) => {
                        let tex = self
                            .textures
                            .get_mut(id)
                            .expect("partial update of unknown texture");
                        let tw = tex.image.size[0];
                        for y in 0..image.size[1] {
                            for x in 0..image.size[0] {
                                tex.image.pixels[(py + y) * tw + px + x] =
                                    image.pixels[y * image.size[0] + x];
                            }
                        }
                    }
                }
            }
        }
        for id in &delta.free {
            self.textures.remove(id);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Driver

struct Shot<'a> {
    name: &'a str,
    tab: Tab,
    zoom: f32,
    hover: Option<(f32, f32)>,
    click: Option<(f32, f32)>,
    /// SCOPE freeze, trigger and zoom.
    scope: ScopeView,
    /// Parameters changed from their defaults (plain values).
    params: &'a [(ParamId, f32)],
    /// What the big loudness readout shows.
    readout: Readout,
    /// The target loudness (LUFS), if not the default.
    target: Option<f32>,
}

impl Shot<'_> {
    const DEFAULT: Shot<'static> = Shot {
        name: "",
        tab: Tab::Waveform,
        zoom: 1.0,
        hover: None,
        click: None,
        scope: ScopeView {
            frozen: false,
            trigger: ScopeTriggerMode::Transient,
            auto_freeze: false,
            zoom: ScopeZoom::Ms25,
        },
        params: &[],
        readout: Readout::ShortTerm,
        target: None,
    };
}

/// The window the host made: physical size (`None`: the requested zoom's size) and display
/// scale. The example never resizes the window, like a host that ignores resize requests.
#[derive(Clone, Copy)]
struct Display {
    window: Option<(f32, f32)>,
    pixels_per_point: f32,
}

impl Display {
    const NATIVE: Display = Display {
        window: None,
        pixels_per_point: 1.0,
    };
}

fn render(out: &Path, shot: &Shot, sim_seconds: f32, display: Display) {
    let mut host = DemoHost::new(shot.zoom);
    for &(id, plain) in shot.params {
        host.values[id.index()] = id.normalize(plain);
    }
    let mut telemetry = DemoTelemetry { sim: Sim::new() };
    telemetry.sim.trigger = shot.scope.trigger;
    // Warm up like the mockup (about 13 s), in 256-sample frames.
    let chunks = (sim_seconds * FS / 256.0) as usize;
    for _ in 0..chunks {
        telemetry.sim.chunk(&host, 256);
    }
    telemetry.read_meters();
    let preset_dir = std::env::temp_dir().join("rk-snapshot-presets-none");
    let mut editor = EditorUi::new(Some(preset_dir));
    editor.set_tab(shot.tab);
    editor.set_scope_view(shot.scope);
    editor.set_readout(shot.readout);
    if let Some(target) = shot.target {
        host.target = target;
    }
    let ctx = Context::default();
    editor.setup(&ctx);

    let ppp = display.pixels_per_point;
    // Physical canvas size, and the window in points.
    let (w, h) = display.window.unwrap_or((
        (EditorUi::BASE_SIZE.0 * shot.zoom * ppp).round(),
        (EditorUi::BASE_SIZE.1 * shot.zoom * ppp).round(),
    ));
    let points = vec2(w / ppp, h / ppp);
    let mut renderer = Renderer {
        textures: HashMap::new(),
    };
    let frames = 4;
    let mut last = None;
    for frame in 0..frames {
        let mut events = Vec::new();
        if let Some((x, y)) = shot.hover {
            events.push(Event::PointerMoved(pos2(x * shot.zoom, y * shot.zoom)));
        }
        if frame == 1
            && let Some((x, y)) = shot.click
        {
            let pos = pos2(x * shot.zoom, y * shot.zoom);
            events.push(Event::PointerMoved(pos));
            for pressed in [true, false] {
                events.push(Event::PointerButton {
                    pos,
                    button: egui::PointerButton::Primary,
                    pressed,
                    modifiers: Default::default(),
                });
            }
        }
        let mut input = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, points)),
            time: Some(frame as f64 / 60.0),
            max_texture_side: Some(8192),
            events,
            ..Default::default()
        };
        input
            .viewports
            .entry(egui::ViewportId::ROOT)
            .or_default()
            .native_pixels_per_point = Some(ppp);
        // Keep the simulation running between frames (800 samples at 60 fps).
        telemetry.sim.chunk(&host, 256);
        let mut output = ctx.run_ui(input, |ui| {
            editor.ui(ui, &mut host, &mut telemetry);
        });
        renderer.apply(&output.textures_delta);
        output.textures_delta.clear();
        last = Some(output);
    }
    let output = last.expect("at least one frame");
    let prims = ctx.tessellate(output.shapes, output.pixels_per_point);
    let mut canvas = Canvas::new(w as usize, h as usize);
    for cp in prims {
        let Primitive::Mesh(mesh) = cp.primitive else {
            continue;
        };
        let tex = renderer.textures.get(&mesh.texture_id).expect("texture");
        // Points to physical pixels.
        let clip = Rect::from_min_max(
            (cp.clip_rect.min.to_vec2() * ppp).to_pos2(),
            (cp.clip_rect.max.to_vec2() * ppp).to_pos2(),
        );
        let vertices: Vec<egui::epaint::Vertex> = mesh
            .vertices
            .iter()
            .map(|v| egui::epaint::Vertex {
                pos: (v.pos.to_vec2() * ppp).to_pos2(),
                ..*v
            })
            .collect();
        for tri in mesh.indices.as_chunks::<3>().0 {
            let v = tri.map(|i| &vertices[i as usize]);
            canvas.triangle(v, clip, tex);
        }
    }
    let path = out.join(format!("{}.png", shot.name));
    canvas.save(&path);
    println!("wrote {}", path.display());
}

fn main() {
    let out: PathBuf = std::env::args_os()
        .nth(1)
        .map_or_else(|| PathBuf::from("."), PathBuf::from);
    std::fs::create_dir_all(&out).expect("output dir");
    let over_ceiling = ScopeView {
        trigger: ScopeTriggerMode::OverCeiling,
        auto_freeze: true,
        ..ScopeView::default()
    };
    let shots = [
        // PUSH's hint.
        Shot {
            name: "waveform",
            hover: Some((85.0, 237.0)),
            ..Shot::DEFAULT
        },
        // The display's mode dropdown (#60).
        Shot {
            name: "display-menu",
            hover: Some((212.0, 57.0)),
            click: Some((212.0, 57.0)),
            ..Shot::DEFAULT
        },
        Shot {
            name: "scope",
            tab: Tab::Scope,
            ..Shot::DEFAULT
        },
        // Auto-freeze on a peak over the ceiling, pushed hard, zoomed in on the peak.
        Shot {
            name: "scope-frozen-5ms",
            tab: Tab::Scope,
            hover: Some((400.0, 250.0)),
            scope: ScopeView {
                zoom: ScopeZoom::Ms5,
                ..over_ceiling
            },
            params: &[(ParamId::Push, 22.0)],
            ..Shot::DEFAULT
        },
        Shot {
            name: "scope-frozen-100ms",
            tab: Tab::Scope,
            scope: ScopeView {
                zoom: ScopeZoom::Ms100,
                ..over_ceiling
            },
            params: &[(ParamId::Push, 22.0)],
            ..Shot::DEFAULT
        },
        // PUSH burns from +18 dB (#60): a lick at +20, a blaze at the top.
        Shot {
            name: "push-20",
            params: &[(ParamId::Push, 20.0)],
            ..Shot::DEFAULT
        },
        Shot {
            name: "push-24",
            hover: Some((85.0, 237.0)),
            params: &[(ParamId::Push, 24.0)],
            ..Shot::DEFAULT
        },
        Shot {
            name: "push-24-2x",
            zoom: 2.0,
            params: &[(ParamId::Push, 24.0)],
            ..Shot::DEFAULT
        },
        // The big readout: its selector, and red at the target.
        Shot {
            name: "readout-menu",
            hover: Some((995.0, 63.0)),
            click: Some((995.0, 63.0)),
            ..Shot::DEFAULT
        },
        Shot {
            name: "readout-target",
            hover: Some((960.0, 100.0)),
            readout: Readout::Target,
            params: &[(ParamId::Push, 12.0)],
            ..Shot::DEFAULT
        },
        Shot {
            name: "target-reached",
            readout: Readout::Integrated,
            target: Some(-9.0),
            params: &[(ParamId::Push, 18.0)],
            ..Shot::DEFAULT
        },
        // ODD/EVEN's hint, with the widest value next to its ODD and EVEN labels (#32), and
        // both curve windows driven.
        Shot {
            name: "driven",
            hover: Some((136.0, 598.0)),
            params: &[
                (ParamId::SatAmt, 90.0),
                (ParamId::SatChar, 100.0),
                (ParamId::ClipShape, 20.0),
                (ParamId::ClipSym, 40.0),
            ],
            ..Shot::DEFAULT
        },
        // The saturation curve's hint.
        Shot {
            name: "sat-curve",
            hover: Some((175.0, 512.0)),
            params: &[(ParamId::SatAmt, 60.0)],
            ..Shot::DEFAULT
        },
        // The transparent clip (#27), its curve window's hint, and DRIVE in the red (#31).
        Shot {
            name: "transparent-clip",
            hover: Some((500.0, 512.0)),
            params: &[(ParamId::ClipMode, 1.0), (ParamId::SatAmt, 70.0)],
            ..Shot::DEFAULT
        },
        Shot {
            name: "waveform-2x",
            zoom: 2.0,
            ..Shot::DEFAULT
        },
        Shot {
            name: "scope-2x",
            tab: Tab::Scope,
            zoom: 2.0,
            scope: over_ceiling,
            params: &[(ParamId::Push, 18.0)],
            ..Shot::DEFAULT
        },
        // Module power switches (#61): the clipper switched off with a click on its icon,
        // BALANCE locked (its hint shown), HARD LIMIT always lit.
        Shot {
            name: "bypass-clipper",
            click: Some((663.0, 456.0)),
            hover: Some((745.0, 522.0)),
            ..Shot::DEFAULT
        },
        // The limiter off, the HARD LIMIT hint.
        Shot {
            name: "bypass-limiter",
            hover: Some((1019.0, 607.0)),
            params: &[(ParamId::LimBypass, 1.0), (ParamId::Push, 18.0)],
            ..Shot::DEFAULT
        },
        // BALANCE 0: the clipper threshold 6 dB above the ceiling, the limiter does the rest.
        Shot {
            name: "balance-0",
            params: &[(ParamId::Balance, 0.0)],
            ..Shot::DEFAULT
        },
        // BALANCE 100: the threshold and the ceiling coincide.
        Shot {
            name: "balance-100",
            params: &[(ParamId::Balance, 100.0)],
            ..Shot::DEFAULT
        },
        // The lowest ceiling (#37), and the highest threshold the curve windows have to hold.
        Shot {
            name: "ceiling-low",
            params: &[(ParamId::Ceiling, -3.0)],
            ..Shot::DEFAULT
        },
        Shot {
            name: "curve-extreme",
            params: &[
                (ParamId::Ceiling, 0.0),
                (ParamId::Balance, 0.0),
                (ParamId::ClipSym, -100.0),
            ],
            ..Shot::DEFAULT
        },
        Shot {
            name: "compare-wet",
            hover: Some((1040.0, 668.0)),
            click: Some((1040.0, 668.0)),
            ..Shot::DEFAULT
        },
        Shot {
            name: "delta-solo",
            hover: Some((852.0, 668.0)),
            click: Some((852.0, 668.0)),
            params: &[(ParamId::Delta, 1.0), (ParamId::Compare, 1.0)],
            ..Shot::DEFAULT
        },
        // The name box under the save icon (#49).
        Shot {
            name: "save-box",
            hover: Some((985.0, 18.0)),
            click: Some((985.0, 18.0)),
            ..Shot::DEFAULT
        },
        Shot {
            name: "preset-menu",
            hover: Some((890.0, 18.0)),
            click: Some((890.0, 18.0)),
            ..Shot::DEFAULT
        },
    ];
    for shot in &shots {
        render(&out, shot, 15.0, Display::NATIVE);
    }
    // #19: Windows at 150 % (and 125 %), the host made a 1100 × 710 physical window and
    // ignores the resize request: the editor scales down to fit instead of being cropped.
    let fitted = Shot {
        name: "fit-150pct",
        ..Shot::DEFAULT
    };
    for (name, ppp) in [("fit-150pct", 1.5), ("fit-125pct", 1.25)] {
        let shot = Shot { name, ..fitted };
        let display = Display {
            window: Some((1100.0, 710.0)),
            pixels_per_point: ppp,
        };
        render(&out, &shot, 15.0, display);
    }
    // 150 % with the window at the right physical size: drawn at 1.5 physical px per mockup
    // pixel, no fitting.
    let full = Shot {
        name: "scaled-150pct",
        ..fitted
    };
    render(
        &out,
        &full,
        15.0,
        Display {
            window: None,
            pixels_per_point: 1.5,
        },
    );
    // The smallest crisp size: one physical pixel per art pixel.
    let smallest = Shot {
        name: "smallest",
        ..Shot::DEFAULT
    };
    render(
        &out,
        &smallest,
        15.0,
        Display {
            window: Some((550.0, 355.0)),
            pixels_per_point: 1.0,
        },
    );
}
