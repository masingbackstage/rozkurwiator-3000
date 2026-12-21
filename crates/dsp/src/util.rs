//! Small shared helpers: gain conversion, a fixed-capacity delay line and denormal flushing.

/// Smallest linear magnitude [`lin_to_db`] distinguishes; maps to -200 dB.
pub const MIN_LINEAR: f32 = 1e-10;

/// Decibels to linear gain.
#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    10.0_f32.powf(db * 0.05)
}

/// Linear gain or magnitude to decibels. Values at or below [`MIN_LINEAR`] give -200 dB.
#[inline]
pub fn lin_to_db(lin: f32) -> f32 {
    20.0 * lin.abs().max(MIN_LINEAR).log10()
}

/// Flushes values that are close to denormal to zero.
///
/// Use this on state in feedback paths (filter memories, envelopes). Denormals cost a lot of
/// CPU on x86 when FTZ/DAZ is not set, and the CLI and tests do not set it.
#[inline]
pub fn flush_denormal(x: f32) -> f32 {
    if x.abs() < 1e-30 { 0.0 } else { x }
}

/// `f64` version of [`flush_denormal`].
#[inline]
pub fn flush_denormal_f64(x: f64) -> f64 {
    if x.abs() < 1e-300 { 0.0 } else { x }
}

/// Integer-sample delay line with a capacity fixed in [`DelayLine::allocate`].
///
/// [`DelayLine::process`] and [`DelayLine::set_delay`] never allocate. A delay of 0 passes the
/// input straight through.
#[derive(Debug, Clone, Default)]
pub struct DelayLine {
    buf: Vec<f32>,
    write: usize,
    delay: usize,
}

impl DelayLine {
    /// An empty delay line. Call [`DelayLine::allocate`] before use; until then it only
    /// supports a delay of 0.
    pub const fn new() -> Self {
        Self {
            buf: Vec::new(),
            write: 0,
            delay: 0,
        }
    }

    /// Allocates room for delays up to `max_delay` samples and clears the state. Not real-time
    /// safe.
    pub fn allocate(&mut self, max_delay: usize) {
        self.buf.clear();
        self.buf.resize(max_delay + 1, 0.0);
        self.write = 0;
        self.delay = self.delay.min(max_delay);
    }

    /// The largest delay this line supports.
    pub fn max_delay(&self) -> usize {
        self.buf.len().saturating_sub(1)
    }

    /// Sets the delay in samples, clamped to [`DelayLine::max_delay`].
    pub fn set_delay(&mut self, delay: usize) {
        self.delay = delay.min(self.max_delay());
    }

    /// The current delay in samples.
    pub fn delay(&self) -> usize {
        self.delay
    }

    /// Clears the stored samples.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    /// Pushes one sample and returns the sample from `delay` samples ago.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        if self.delay == 0 {
            return x;
        }
        let len = self.buf.len();
        self.buf[self.write] = x;
        let read = (self.write + len - self.delay) % len;
        self.write = (self.write + 1) % len;
        self.buf[read]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_roundtrip() {
        for db in [-60.0_f32, -12.0, -0.1, 0.0, 6.0, 24.0] {
            assert!((lin_to_db(db_to_lin(db)) - db).abs() < 1e-4, "{db}");
        }
        assert!((db_to_lin(-6.0206) - 0.5).abs() < 1e-5);
        assert_eq!(lin_to_db(0.0), -200.0);
    }

    #[test]
    fn delay_line_delays() {
        let mut d = DelayLine::new();
        d.allocate(8);
        d.set_delay(3);
        let out: Vec<f32> = (1..=6).map(|i| d.process(i as f32)).collect();
        assert_eq!(out, [0.0, 0.0, 0.0, 1.0, 2.0, 3.0]);

        d.set_delay(0);
        assert_eq!(d.process(7.0), 7.0);

        d.set_delay(100);
        assert_eq!(d.delay(), 8);
    }

    #[test]
    fn denormals_flush() {
        assert_eq!(flush_denormal(1e-35), 0.0);
        assert_eq!(flush_denormal(-1e-35), 0.0);
        assert_eq!(flush_denormal(1e-3), 1e-3);
        assert_eq!(flush_denormal_f64(1e-310), 0.0);
    }
}
