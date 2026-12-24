//! The burning PUSH knob (#60): pixel flames around the knob once PUSH reaches
//! [`BURN_FROM_DB`], hotter and taller up to the top of the range, like a combo in Balatro
//! ("the sausage on the grill").
//!
//! A small heat field in art pixels, in the classic "fire" style: the knob's disc is the heat
//! source, every step each cell takes the heat of a cell below it (with a little sideways
//! drift) minus a random cooling, and a palette turns heat into colour. Embers rise above the
//! flames at the hot end. The field steps at [`Fire::STEPS_PER_SECOND`], not per frame, so the
//! CPU cost is a few thousand cells 20 times a second, and nothing at all while PUSH is below
//! the burn point and the last flames have died out.

use egui::Color32;

use crate::pixel::PixelBuf;
use crate::theme;

/// PUSH from which the knob burns, dB (#60).
pub const BURN_FROM_DB: f32 = 18.0;
/// PUSH at which the flames are at their largest, dB (the top of the range).
pub const BURN_FULL_DB: f32 = 24.0;

/// How hot the knob burns at `push_db`: 0 below [`BURN_FROM_DB`], 1 at [`BURN_FULL_DB`]. A
/// small flame already shows right at the burn point.
pub fn intensity(push_db: f32) -> f32 {
    /// Intensity at the burn point.
    const SPARK: f32 = 0.1;
    if !push_db.is_finite() || push_db < BURN_FROM_DB {
        return 0.0;
    }
    let t = ((push_db - BURN_FROM_DB) / (BURN_FULL_DB - BURN_FROM_DB)).clamp(0.0, 1.0);
    SPARK + (1.0 - SPARK) * t
}

/// Heat of a source cell and the top of the palette.
const MAX_HEAT: f32 = 36.0;

/// The flame palette, from the coolest visible heat to the hottest: deep red to a pale yellow
/// core, in the theme's clipper and saturation hues.
const PALETTE: [Color32; 8] = [
    Color32::from_rgb(0x4a, 0x0e, 0x0a),
    Color32::from_rgb(0x7a, 0x20, 0x18),
    Color32::from_rgb(0xb8, 0x2c, 0x1c),
    theme::CLIP,
    Color32::from_rgb(0xff, 0x82, 0x2e),
    theme::SAT,
    theme::DELTA,
    Color32::from_rgb(0xff, 0xf4, 0xc0),
];

/// One rising ember.
#[derive(Debug, Clone, Copy)]
struct Ember {
    x: f32,
    y: f32,
    vx: f32,
    life: u8,
}

/// The flame field around the knob.
#[derive(Debug, Clone)]
pub struct Fire {
    width: usize,
    height: usize,
    /// Centre and radius of the knob's disc, art pixels.
    cx: f32,
    cy: f32,
    radius: f32,
    heat: Vec<f32>,
    embers: Vec<Ember>,
    rng: u32,
    /// Steps taken so far.
    steps: u64,
    /// Whether any cell or ember is still hot.
    alive: bool,
}

impl Fire {
    /// Field steps per second.
    pub const STEPS_PER_SECOND: f64 = 20.0;
    /// Steps run at once when the knob catches fire, so the flames do not grow from nothing.
    const IGNITE_STEPS: u32 = 24;
    const MAX_EMBERS: usize = 14;

    /// A cold field of `width` × `height` art pixels around a knob disc of `radius` centred at
    /// (`cx`, `cy`).
    pub fn new(width: usize, height: usize, cx: f32, cy: f32, radius: f32) -> Self {
        Self {
            width,
            height,
            cx,
            cy,
            radius,
            heat: vec![0.0; width * height],
            embers: Vec::new(),
            rng: 0x2545_f491,
            steps: 0,
            alive: false,
        }
    }

    /// Whether anything is burning (and the field needs drawing).
    pub fn is_alive(&self) -> bool {
        self.alive
    }

    fn random(&mut self) -> f32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng as f32 / u32::MAX as f32
    }

    /// Advances the field to `time` (seconds) at `intensity` (0 = no new flames). Returns
    /// whether the picture changed. Large gaps (a closed window) are not caught up.
    pub fn advance(&mut self, time: f64, intensity: f32) -> bool {
        let target = (time * Self::STEPS_PER_SECOND).floor().max(0.0) as u64;
        if intensity <= 0.0 && !self.alive {
            self.steps = target;
            return false;
        }
        let mut todo = target.saturating_sub(self.steps).min(4) as u32;
        if !self.alive && intensity > 0.0 {
            todo = todo.max(Self::IGNITE_STEPS);
        }
        self.steps = target;
        for _ in 0..todo {
            self.step(intensity);
        }
        todo > 0
    }

    /// One step of the field.
    fn step(&mut self, intensity: f32) {
        let (w, h) = (self.width, self.height);
        let burning = intensity > 0.0;
        // Flame height in art pixels: a lick at the burn point, tall at the top of the range.
        let reach = 6.0 + 28.0 * intensity;
        let cooling = MAX_HEAT / reach;
        let mut alive = false;
        for y in 0..h {
            for x in 0..w {
                let source = burning && self.in_disc(x as f32, y as f32);
                let value = if source {
                    // Flickering source: never fully cold, hotter with intensity.
                    let base = MAX_HEAT * (0.72 + 0.28 * intensity);
                    base - self.random() * 6.0
                } else if y + 1 < h {
                    // Take from below, drifting by -1, 0 or +1 column.
                    let drift = (self.random() * 3.0) as i32 - 1;
                    let sx = (x as i32 + drift).clamp(0, w as i32 - 1) as usize;
                    let below = self.heat[(y + 1) * w + sx];
                    (below - self.random() * 2.0 * cooling).max(0.0)
                } else {
                    0.0
                };
                self.heat[y * w + x] = value;
                alive |= value > 1.0 && !self.in_disc(x as f32, y as f32);
            }
        }
        // Embers at the hot end of the range.
        if burning && intensity > 0.35 && self.embers.len() < Self::MAX_EMBERS {
            let chance = (intensity - 0.35) * 0.9;
            if self.random() < chance {
                let angle = (self.random() - 0.5) * 2.2;
                let x = self.cx + angle.sin() * self.radius;
                let y = self.cy - angle.cos() * self.radius - reach * 0.6;
                let vx = (self.random() - 0.5) * 0.8;
                let life = 8 + (self.random() * 10.0) as u8;
                self.embers.push(Ember { x, y, vx, life });
            }
        }
        for e in &mut self.embers {
            e.x += e.vx;
            e.y -= 1.0;
            e.life = e.life.saturating_sub(1);
        }
        self.embers.retain(|e| e.life > 0 && e.y >= 0.0);
        self.alive = alive || !self.embers.is_empty();
    }

    fn in_disc(&self, x: f32, y: f32) -> bool {
        (x - self.cx).hypot(y - self.cy) <= self.radius
    }

    /// Draws the flames into `buf` (resized to the field), transparent where cold. The knob
    /// itself is drawn on top, so the disc is left empty.
    pub fn draw(&self, buf: &mut PixelBuf) {
        buf.resize(self.width, self.height);
        buf.clear(Color32::TRANSPARENT);
        for y in 0..self.height {
            for x in 0..self.width {
                if self.in_disc(x as f32, y as f32) {
                    continue;
                }
                if let Some(c) = heat_color(self.heat[y * self.width + x]) {
                    buf.put(x as i32, y as i32, c);
                }
            }
        }
        for e in &self.embers {
            let c = if e.life > 6 { theme::DELTA } else { theme::SAT };
            buf.put(e.x.round() as i32, e.y.round() as i32, c);
        }
    }
}

/// Colour of a heat value; `None` below the first visible step.
fn heat_color(heat: f32) -> Option<Color32> {
    let t = heat / MAX_HEAT;
    if t < 0.12 {
        return None;
    }
    let i = (((t - 0.12) / 0.88) * PALETTE.len() as f32) as usize;
    Some(PALETTE[i.min(PALETTE.len() - 1)])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(fire: &Fire) -> usize {
        let mut buf = PixelBuf::new(1, 1);
        fire.draw(&mut buf);
        buf.pixels().iter().filter(|p| p.a() > 0).count()
    }

    #[test]
    fn intensity_starts_at_the_burn_point() {
        assert_eq!(intensity(0.0), 0.0);
        assert_eq!(intensity(17.9), 0.0);
        assert!(intensity(18.0) > 0.0);
        assert!(intensity(18.5) > intensity(18.0));
        assert_eq!(intensity(24.0), 1.0);
        assert_eq!(intensity(f32::NAN), 0.0);
    }

    #[test]
    fn no_flames_below_the_burn_point() {
        let mut fire = Fire::new(64, 80, 32.0, 54.0, 25.0);
        for i in 0..100 {
            assert!(!fire.advance(f64::from(i) / 20.0, intensity(17.0)));
        }
        assert!(!fire.is_alive());
        assert_eq!(lit(&fire), 0);
    }

    #[test]
    fn hotter_push_burns_taller_and_then_dies_out() {
        let run = |push: f32| {
            let mut fire = Fire::new(64, 80, 32.0, 54.0, 25.0);
            // Catches fire on the first frame.
            assert!(fire.advance(0.0, intensity(push)));
            for i in 1..60 {
                fire.advance(f64::from(i) / 20.0, intensity(push));
            }
            fire
        };
        let low = run(18.5);
        let high = run(24.0);
        assert!(low.is_alive() && high.is_alive());
        assert!(
            lit(&high) > lit(&low) * 2,
            "{} vs {}",
            lit(&high),
            lit(&low)
        );
        // Nothing above the disc's top minus the flame reach at the low end.
        let mut buf = PixelBuf::new(1, 1);
        low.draw(&mut buf);
        let top = (0..80)
            .find(|&y| (0..64).any(|x| buf.get(x, y).is_some_and(|p| p.a() > 0)))
            .unwrap();
        assert!(top > 10, "{top}");

        // Turned back down, the flames die out and the field stops changing.
        let mut fire = high;
        let mut t = 3.0;
        while fire.is_alive() && t < 20.0 {
            fire.advance(t, 0.0);
            t += 0.05;
        }
        assert!(!fire.is_alive());
        assert!(!fire.advance(t + 1.0, 0.0));
        assert_eq!(lit(&fire), 0);
    }
}
