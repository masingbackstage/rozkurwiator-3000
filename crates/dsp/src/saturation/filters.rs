//! Base-rate filters of the saturation: the tilt pre/de-emphasis pair and the 5 Hz DC
//! blocker. All first order, bilinear transform, `f64` coefficients and state.

use crate::util::flush_denormal_f64;

/// Midpoint (geometric centre) of the tilt shelves in Hz.
///
/// The pre-emphasis is a first-order high shelf with unity gain at DC and `−TILT` dB at
/// Nyquist; its pole and zero sit at `fc·√G` and `fc/√G` (`G` the linear shelf gain). At the
/// maximum 6 dB tilt (48 kHz) the drive into the curve is -0.2 dB at 500 Hz, -0.6 dB at 1 kHz,
/// -3 dB at 3 kHz, -4.4 dB at 5 kHz and -5.6 dB at 10 kHz; at the default 2 dB it is -0.2,
/// -1.0, -1.5 and -1.9 dB at 1, 3, 5 and 10 kHz. 3 kHz keeps kick, bass and the body of
/// vocals and guitars fully driven while cymbals, air and the upper harmonics of transients
/// saturate less.
pub const TILT_SHELF_HZ: f64 = 3_000.0;

/// Cutoff of the DC blocker on the residual (PLAN.md: HP5Hz).
pub const DC_CUTOFF_HZ: f64 = 5.0;

/// A first-order IIR section `y = b0·x + b1·x[n−1] − a1·y[n−1]` (direct form 1).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct FirstOrder {
    b0: f64,
    b1: f64,
    a1: f64,
    x1: f64,
    y1: f64,
}

impl FirstOrder {
    /// A section that passes its input unchanged.
    pub const fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            a1: 0.0,
            x1: 0.0,
            y1: 0.0,
        }
    }

    /// Pre-emphasis: high shelf with gain 1 at DC and `−tilt_db` at Nyquist, centred on
    /// [`TILT_SHELF_HZ`].
    pub fn pre_emphasis(tilt_db: f64, sample_rate: f64) -> Self {
        let mut s = Self::identity();
        s.set_shelf(-tilt_db, sample_rate);
        s
    }

    /// De-emphasis: the exact reciprocal of [`FirstOrder::pre_emphasis`] (its poles are the
    /// pre-emphasis zeros and vice versa).
    pub fn de_emphasis(tilt_db: f64, sample_rate: f64) -> Self {
        let mut s = Self::identity();
        s.set_shelf(tilt_db, sample_rate);
        s
    }

    /// First-order high-pass (DC blocker) at [`DC_CUTOFF_HZ`]. Its DC gain is exactly 0.
    pub fn dc_blocker(sample_rate: f64) -> Self {
        let k = (std::f64::consts::PI * DC_CUTOFF_HZ / sample_rate).tan();
        let n = 1.0 / (1.0 + k);
        Self {
            b0: n,
            b1: -n,
            a1: (k - 1.0) * n,
            x1: 0.0,
            y1: 0.0,
        }
    }

    /// Sets the coefficients of a high shelf with gain 1 at DC and `gain_db` at Nyquist,
    /// centred on [`TILT_SHELF_HZ`] (bilinear, prewarped at the centre). Keeps the state.
    ///
    /// Analog prototype `H(s) = G·(s + ω/√G) / (s + ω·√G)`; `gain_db` and `−gain_db` give
    /// exactly reciprocal transfer functions.
    pub fn set_shelf(&mut self, gain_db: f64, sample_rate: f64) {
        let fc = TILT_SHELF_HZ.min(0.45 * sample_rate);
        let k = (std::f64::consts::PI * fc / sample_rate).tan();
        let g = 10f64.powf(gain_db / 20.0);
        let sg = g.sqrt();
        let a0 = 1.0 + k * sg;
        self.b0 = (g + k * sg) / a0;
        self.b1 = (k * sg - g) / a0;
        self.a1 = (k * sg - 1.0) / a0;
    }

    /// Clears the state.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    /// One sample.
    #[inline]
    pub fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 - self.a1 * self.y1;
        self.x1 = x;
        self.y1 = flush_denormal_f64(y);
        y
    }

    /// Magnitude response at `freq` Hz.
    pub fn magnitude(&self, freq: f64, sample_rate: f64) -> f64 {
        let w = 2.0 * std::f64::consts::PI * freq / sample_rate;
        let (s, c) = w.sin_cos();
        // z^-1 = cos w − j sin w
        let num = (self.b0 + self.b1 * c, -self.b1 * s);
        let den = (1.0 + self.a1 * c, -self.a1 * s);
        (num.0.hypot(num.1)) / (den.0.hypot(den.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shelf_gains() {
        let fs = 48_000.0;
        let pre = FirstOrder::pre_emphasis(6.0, fs);
        let db = |f: f64| 20.0 * pre.magnitude(f, fs).log10();
        assert!(db(1e-3).abs() < 1e-9);
        assert!((db(24_000.0) + 6.0).abs() < 1e-9);
        assert!((db(TILT_SHELF_HZ) + 3.0).abs() < 1e-9);
        let de = FirstOrder::de_emphasis(6.0, fs);
        for f in [10.0, 1000.0, 5000.0, 20_000.0] {
            let p = pre.magnitude(f, fs) * de.magnitude(f, fs);
            assert!((p - 1.0).abs() < 1e-12);
        }
    }

    #[test]
    fn dc_blocker_cutoff() {
        let fs = 44_100.0;
        let hp = FirstOrder::dc_blocker(fs);
        assert!(hp.magnitude(0.0, fs) < 1e-15);
        assert!((20.0 * hp.magnitude(DC_CUTOFF_HZ, fs).log10() + 3.0103).abs() < 1e-3);
        assert!((hp.magnitude(1000.0, fs) - 1.0).abs() < 1e-4);
    }
}
