//! Art-resolution pixel buffers, shown as nearest-neighbour textures.
//!
//! Knobs and the display canvas are drawn here one art pixel at a time, exactly like the
//! mockup's `<canvas>` elements, then uploaded to egui and scaled up without filtering.

use egui::{Color32, ColorImage, Context, TextureHandle, TextureOptions};

/// An RGBA image at art resolution.
#[derive(Debug, Clone)]
pub struct PixelBuf {
    width: usize,
    height: usize,
    pixels: Vec<Color32>,
}

impl PixelBuf {
    /// A transparent buffer.
    pub fn new(width: usize, height: usize) -> Self {
        Self {
            width,
            height,
            pixels: vec![Color32::TRANSPARENT; width * height],
        }
    }

    /// Width in art pixels.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Height in art pixels.
    pub fn height(&self) -> usize {
        self.height
    }

    /// Resizes (and clears) the buffer. Does nothing if the size is unchanged.
    pub fn resize(&mut self, width: usize, height: usize) {
        if (width, height) != (self.width, self.height) {
            *self = Self::new(width, height);
        }
    }

    /// Fills the whole buffer.
    pub fn clear(&mut self, color: Color32) {
        self.pixels.fill(color);
    }

    /// Pixel at (x, y), if inside.
    pub fn get(&self, x: i32, y: i32) -> Option<Color32> {
        self.index(x, y).map(|i| self.pixels[i])
    }

    fn index(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || y < 0 || x as usize >= self.width || y as usize >= self.height {
            None
        } else {
            Some(y as usize * self.width + x as usize)
        }
    }

    /// Sets one pixel (opaque colours overwrite, translucent ones blend). Outside is ignored.
    pub fn put(&mut self, x: i32, y: i32, color: Color32) {
        if let Some(i) = self.index(x, y) {
            self.pixels[i] = blend(self.pixels[i], color);
        }
    }

    /// Fills a rectangle; coordinates are rounded like the mockup's `rect()`.
    pub fn rect(&mut self, x: f32, y: f32, w: f32, h: f32, color: Color32) {
        let (x0, y0) = (x.round() as i32, y.round() as i32);
        let (x1, y1) = (x0 + w.round() as i32, y0 + h.round() as i32);
        for yy in y0.max(0)..y1.min(self.height as i32) {
            for xx in x0.max(0)..x1.min(self.width as i32) {
                self.put(xx, yy, color);
            }
        }
    }

    /// Dashed horizontal line across the buffer: `on` pixels lit, `off` pixels skipped.
    pub fn hdash(&mut self, y: f32, color: Color32, on: i32, off: i32) {
        let y = y.round();
        let mut x = 0;
        while x < self.width as i32 {
            self.rect(x as f32, y, on as f32, 1.0, color);
            x += on + off;
        }
    }

    /// 5×5 pixel text (the mockup's `ptext`), with an optional background box.
    pub fn text(&mut self, text: &str, x: f32, y: f32, color: Color32, bg: Option<Color32>) {
        let (mut x, y) = (x.round() as i32, y.round() as i32);
        let len = text.chars().count() as i32;
        if let Some(bg) = bg {
            self.rect(
                (x - 1) as f32,
                (y - 1) as f32,
                (len * 6 + 1) as f32,
                7.0,
                bg,
            );
        }
        for ch in text.chars() {
            let rows = glyph(ch.to_ascii_uppercase());
            for (row, bits) in rows.iter().enumerate() {
                for col in 0..5 {
                    if bits & (0b10000 >> col) != 0 {
                        self.put(x + col, y + row as i32, color);
                    }
                }
            }
            x += 6;
        }
    }

    /// The pixels, row-major.
    pub fn pixels(&self) -> &[Color32] {
        &self.pixels
    }

    /// Converts to an egui image.
    pub fn to_image(&self) -> ColorImage {
        ColorImage {
            size: [self.width, self.height],
            source_size: egui::vec2(self.width as f32, self.height as f32),
            pixels: self.pixels.clone(),
        }
    }
}

/// Width in art pixels of `text` drawn with [`PixelBuf::text`] (the mockup's `twidth`).
pub fn text_width(text: &str) -> f32 {
    (text.chars().count() * 6) as f32 - 1.0
}

fn blend(dst: Color32, src: Color32) -> Color32 {
    match src.a() {
        255 => src,
        0 => dst,
        a => {
            let a = a as u32;
            let mix = |s: u8, d: u8| ((s as u32 * 255 + d as u32 * (255 - a)) / 255) as u8;
            // Color32 is premultiplied, so the source channels already carry alpha.
            Color32::from_rgba_premultiplied(
                mix(src.r(), dst.r()),
                mix(src.g(), dst.g()),
                mix(src.b(), dst.b()),
                (a + dst.a() as u32 * (255 - a) / 255) as u8,
            )
        }
    }
}

/// 5×5 glyphs from the mockup (`GL`), one byte per row, MSB = left column.
fn glyph(ch: char) -> [u8; 5] {
    let bits: &str = match ch {
        '0' => "0111010001100011000101110",
        '1' => "0010001100001000010001110",
        '2' => "1111000001011101000011111",
        '3' => "1111000001001100000111110",
        '4' => "1001010010111110001000010",
        '5' => "1111110000111100000111110",
        '6' => "0111010000111101000101110",
        '7' => "1111100001000100010000100",
        '8' => "0111010001011101000101110",
        '9' => "0111010001011110000101110",
        '-' => "0000000000111110000000000",
        '+' => "0000000100011100010000000",
        '.' => "0000000000000000000000100",
        '>' => "1000001000001000100010000",
        'M' => "1000111011101011000110001",
        'S' => "0111110000011100000111110",
        'D' => "1111010001100011000111110",
        'B' => "1111010001111101000111110",
        'F' => "1111110000111101000010000",
        'C' => "0111110000100001000001111",
        'L' => "1000010000100001000011111",
        'I' => "1111100100001000010011111",
        'P' => "1111010001111101000010000",
        'G' => "0111110000100111000101111",
        'R' => "1111010001111101001010001",
        'E' => "1111110000111101000011111",
        'N' => "1000111001101011001110001",
        'U' => "1000110001100011000101110",
        'T' => "1111100100001000010000100",
        'O' => "0111010001100011000101110",
        'A' => "0111010001111111000110001",
        'H' => "1000110001111111000110001",
        'K' => "1000110010111001001010001",
        'Y' => "1000101010001000010000100",
        'Z' => "1111100010001000100011111",
        'W' => "1000110001101011010101010",
        'X' => "1000101010001000101010001",
        'V' => "1000110001100010101000100",
        'J' => "0011100001000011000101110",
        'Q' => "0111010001100011001001101",
        _ => "0000000000000000000000000",
    };
    let b = bits.as_bytes();
    let mut rows = [0u8; 5];
    for (row, out) in rows.iter_mut().enumerate() {
        for col in 0..5 {
            if b[row * 5 + col] == b'1' {
                *out |= 0b10000 >> col;
            }
        }
    }
    rows
}

/// A pixel buffer and its texture, re-uploaded only when the buffer was redrawn.
pub struct CachedTexture {
    name: String,
    texture: Option<TextureHandle>,
}

impl CachedTexture {
    /// A cache with a debug name.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            texture: None,
        }
    }

    /// Uploads `buf` (call after redrawing) and returns the texture.
    pub fn upload(&mut self, ctx: &Context, buf: &PixelBuf) -> &TextureHandle {
        let image = buf.to_image();
        match &mut self.texture {
            Some(tex) if tex.size() == [buf.width(), buf.height()] => {
                tex.set(image, TextureOptions::NEAREST);
            }
            slot => {
                *slot = Some(ctx.load_texture(&self.name, image, TextureOptions::NEAREST));
            }
        }
        self.texture.as_ref().expect("just set")
    }

    /// The last uploaded texture.
    pub fn texture(&self) -> Option<&TextureHandle> {
        self.texture.as_ref()
    }

    /// Drops the texture (when the window closes).
    pub fn clear(&mut self) {
        self.texture = None;
    }
}

/// Knob size variants from the mockup: art pixels across and ring thickness.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KnobSize {
    /// Push, the big knob in the middle of the left panel (#60): 64 art pixels, 5-pixel ring.
    Large,
    /// Saturation, clipper and BALANCE: 26 art pixels.
    Medium,
    /// The limiter: 20 art pixels.
    Small,
}

impl KnobSize {
    /// Diameter in art pixels.
    pub fn art_pixels(self) -> usize {
        match self {
            KnobSize::Large => 64,
            KnobSize::Medium => 26,
            KnobSize::Small => 20,
        }
    }

    fn thickness(self) -> f32 {
        if self == KnobSize::Large { 5.0 } else { 2.0 }
    }
}

/// Knob angle in degrees for a normalized value: -135° (min) to +135° (max), 0° is up.
pub fn knob_angle(normalized: f32) -> f32 {
    -135.0 + 270.0 * normalized.clamp(0.0, 1.0)
}

/// Draws a knob ring and pointer (the mockup's `drawKnob`).
pub fn draw_knob(
    buf: &mut PixelBuf,
    size: KnobSize,
    normalized: f32,
    bipolar: bool,
    color: Color32,
    redline: Option<f32>,
) {
    let red_from = redline.map_or(f32::INFINITY, knob_angle);
    let n = size.art_pixels();
    buf.resize(n, n);
    buf.clear(Color32::TRANSPARENT);
    let a = knob_angle(normalized);
    let (a0, a1) = if bipolar {
        (a.min(0.0), a.max(0.0))
    } else {
        (-135.0, a)
    };
    let c = (n as f32 - 1.0) / 2.0;
    let big_r = n as f32 / 2.0 - 0.5;
    let r = big_r - size.thickness();
    for y in 0..n {
        for x in 0..n {
            let (dx, dy) = (x as f32 - c, y as f32 - c);
            let dist = dx.hypot(dy);
            if dist > big_r || dist <= r {
                continue;
            }
            let ang = dx.atan2(-dy).to_degrees();
            if !(-135.0..=135.0).contains(&ang) {
                continue;
            }
            let lit = ang >= a0 - 1.0 && ang <= a1 + 1.0 && a1 - a0 > 0.5;
            buf.put(
                x as i32,
                y as i32,
                match (ang >= red_from, lit) {
                    (true, true) => crate::theme::KNOB_REDLINE,
                    (true, false) => crate::theme::KNOB_REDLINE_TRACK,
                    (false, true) => color,
                    (false, false) => crate::theme::KNOB_TRACK,
                },
            );
        }
    }
    // Pointer: Bresenham from the centre to the inner edge of the ring.
    let t = a.to_radians();
    let (mut x0, mut y0) = (c.round() as i32, c.round() as i32);
    let x1 = (c + t.sin() * (r - 0.5)).round() as i32;
    let y1 = (c - t.cos() * (r - 0.5)).round() as i32;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    loop {
        buf.put(x0, y0, crate::theme::KNOB_POINTER);
        if n > 30 {
            buf.put(x0 + 1, y0, crate::theme::KNOB_POINTER);
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn knob_angles() {
        assert_eq!(knob_angle(0.0), -135.0);
        assert_eq!(knob_angle(0.5), 0.0);
        assert_eq!(knob_angle(1.0), 135.0);
        assert_eq!(knob_angle(2.0), 135.0);
    }

    #[test]
    fn redline_marks_the_track_and_the_arc() {
        let mut buf = PixelBuf::new(1, 1);
        let col = Color32::GREEN;
        let count = |b: &PixelBuf, c| b.pixels().iter().filter(|&&p| p == c).count();
        draw_knob(&mut buf, KnobSize::Medium, 0.3, false, col, Some(0.45));
        assert!(count(&buf, crate::theme::KNOB_REDLINE_TRACK) > 10);
        assert_eq!(count(&buf, crate::theme::KNOB_REDLINE), 0);
        draw_knob(&mut buf, KnobSize::Medium, 1.0, false, col, Some(0.45));
        assert_eq!(count(&buf, crate::theme::KNOB_REDLINE_TRACK), 0);
        assert!(count(&buf, crate::theme::KNOB_REDLINE) > 10);
        assert!(count(&buf, col) > 10);
    }

    #[test]
    fn knob_arc_follows_value() {
        let mut buf = PixelBuf::new(1, 1);
        let col = Color32::RED;
        draw_knob(&mut buf, KnobSize::Small, 1.0, false, col, None);
        assert_eq!(buf.width(), 20);
        // Full value: the lower-left and lower-right ends of the ring are both lit.
        let lit = |b: &PixelBuf| b.pixels().iter().filter(|&&p| p == col).count();
        let full = lit(&buf);
        draw_knob(&mut buf, KnobSize::Small, 0.0, false, col, None);
        assert_eq!(lit(&buf), 0);
        draw_knob(&mut buf, KnobSize::Small, 0.5, false, col, None);
        let half = lit(&buf);
        assert!(half > full / 3 && half < full * 2 / 3, "{half} of {full}");
        // Bipolar at the centre lights nothing.
        draw_knob(&mut buf, KnobSize::Small, 0.5, true, col, None);
        assert_eq!(lit(&buf), 0);
        // The pointer at 0.5 points straight up from the centre.
        assert_eq!(buf.get(10, 4), Some(crate::theme::KNOB_POINTER));
    }

    #[test]
    fn pixel_text_and_rects() {
        let mut buf = PixelBuf::new(20, 8);
        buf.text("1", 0.0, 0.0, Color32::WHITE, Some(Color32::BLACK));
        assert_eq!(buf.get(2, 0), Some(Color32::WHITE));
        assert_eq!(buf.get(0, 0), Some(Color32::BLACK));
        assert_eq!(text_width("CLIP"), 23.0);
        buf.rect(18.0, 6.0, 5.0, 5.0, Color32::RED);
        assert_eq!(buf.get(19, 7), Some(Color32::RED));
        assert_eq!(buf.get(17, 7), Some(Color32::TRANSPARENT));
    }
}
