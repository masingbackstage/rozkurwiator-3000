//! Linear analysis of the clipper (#57): an impulse far over the threshold leaves as a scaled
//! impulse, so an analyser that sends one sample at 0 dBFS (PluginDoctor's LinearAnalysis)
//! reads a flat response. Before the needle stage the plain clipper read −3 dB in the lows
//! and +2 dB at 20 kHz at +12 dB, at every oversampling factor; the whole chain at the
//! defaults with Push +12 dB −3.0 to +2.1 dB, and −10.8 dB around 1 kHz at 1x.
//!
//! At 1x the clipper is memoryless (no ADAA): it maps an impulse to a scaled impulse by
//! itself, and the needle stage stays off. In alpha.4 the 1x clip still ran the averaged
//! ADAA1 (a needle of 4.07 became −0.58 / 2.91 / −0.58), and the tester's setting read −1.9 dB
//! in the lows, −16 to −20 dB around 1.2 kHz and +2.8 dB at 20 kHz once the needle stage was
//! out of the way.

use rozkurwiator_dsp::clipper::{ClipperParams, DetailClipper};
use rozkurwiator_dsp::params::SAT_FREQ_OFF;
use rozkurwiator_dsp::{ClipMode, Engine, EngineParams, Oversampling};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const FS: f32 = 48_000.0;
/// Analysis window around the impulse, samples.
const WINDOW: usize = 4_096;

/// Lowest and highest magnitude (dB) from 20 Hz to 20 kHz of `y[at − W/2 .. at + W/2]`.
fn response_db(y: &[f32], at: usize, fs: f32) -> (f64, f64) {
    let seg = &y[at - WINDOW / 2..at + WINDOW / 2];
    let mut buf: Vec<Complex<f64>> = seg
        .iter()
        .map(|&v| Complex::new(f64::from(v), 0.0))
        .collect();
    FftPlanner::new().plan_fft_forward(WINDOW).process(&mut buf);
    let bin = f64::from(fs) / WINDOW as f64;
    buf.iter()
        .enumerate()
        .take(WINDOW / 2)
        .filter(|(k, _)| (20.0..=20_000.0).contains(&(*k as f64 * bin)))
        .map(|(_, c)| 20.0 * c.norm().log10())
        .fold((f64::MAX, f64::MIN), |(lo, hi), d| (lo.min(d), hi.max(d)))
}

/// The largest sample of `y`, with its sign.
fn extreme(y: &[f32]) -> f32 {
    y.iter()
        .copied()
        .fold(0.0, |m, v| if v.abs() > m.abs() { v } else { m })
}

/// The clipper alone, trim on, impulse 12 dB (and 24 dB) over the threshold, 2x and above
/// (the needle stage on): flat within ±0.5 dB from 20 Hz to 20 kHz for every SHAPE, DETAIL and
/// polarity, at most 1 dB under the threshold, and the impulse keeps its sign. Measured: hard
/// clip 0.00 dB at every factor; SHAPE 75% DETAIL 50% −0.34..−0.29 dB at 8x; SHAPE 0% (the
/// curve rounds the needle at the threshold too) −0.89..−0.69 dB at 8x. Before #57, hard clip
/// at 8x: −3.7..+2.3 dB.
///
/// At 1x the clip is memoryless and the needle stage off. A needle leaves as one sample at
/// `T − ENV_MARGIN·env + ride` wherever its neighbours stay under the curve: exactly 0 dB for
/// DETAIL 0%, a flat −0.08 dB at SHAPE 75% DETAIL 50% and −0.16 dB for the hard clip at
/// DETAIL 100%. The limit is a soft SHAPE with a high DETAIL: the needle's low band `L`
/// (±2 ms of the split's pre- and post-ringing) rides its neighbours to `≈ ρ·T`, and SHAPE 0%
/// already bends there, so part of the low band is clipped too: −0.52..−0.13 dB at +12 dB and
/// −3.36..+0.21 dB at +24 dB (SHAPE 0%, DETAIL 100%). That case gets its own bound.
#[test]
fn clipped_impulse_is_flat() {
    let len = 16_384;
    let at = 8_000;
    for factor in [1, 2, 8, 16] {
        for (shape, detail) in [(100.0, 0.0), (75.0, 50.0), (100.0, 100.0), (0.0, 100.0)] {
            for amp in [4.0f32, -4.0, 16.0] {
                let p = ClipperParams {
                    on: true,
                    ceiling_db: 0.0,
                    shape,
                    detail,
                    symmetry: 0.0,
                };
                let mut c = DetailClipper::new(FS, 512);
                c.set_params(&p);
                c.set_oversampling(factor);
                let mut l = vec![0.0f32; len];
                l[at] = amp;
                let mut r = l.clone();
                for (lc, rc) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
                    c.process(lc, rc);
                }
                let out = at + c.latency_samples();
                let (lo, hi) = response_db(&l, out, FS);
                println!(
                    "{factor}x SHAPE {shape} DETAIL {detail} impulse {amp}: {lo:+.2} .. {hi:+.2} dB"
                );
                let case = format!("{factor}x, SHAPE {shape}, DETAIL {detail}, {amp}");
                assert!(extreme(&l) * amp > 0.0, "{case}: polarity");
                if factor > 1 {
                    assert!(hi - lo < 1.0, "{case}: {lo:+.2} .. {hi:+.2} dB");
                    assert!(lo > -1.0 && hi < 0.1, "{case}: {lo:+.2} .. {hi:+.2} dB");
                } else if shape == 0.0 && detail == 100.0 {
                    // The documented limit of the memoryless clip (see above).
                    let spread = if amp.abs() > 8.0 { 3.6 } else { 0.5 };
                    assert!(hi - lo < spread, "{case}: {lo:+.2} .. {hi:+.2} dB");
                    assert!(hi < 0.25, "{case}: {lo:+.2} .. {hi:+.2} dB");
                } else {
                    // One sample out: flat. (A soft SHAPE bends a little even far below the
                    // threshold, so the ridden neighbours carry up to −112 dBFS.)
                    assert!(hi - lo < 0.01, "{case}: {lo:+.2} .. {hi:+.2} dB");
                    assert!(lo > -0.2 && hi < 0.01, "{case}: {lo:+.2} .. {hi:+.2} dB");
                    let others = (out - WINDOW / 2..out + WINDOW / 2)
                        .filter(|&i| i != out)
                        .fold(0.0f32, |m, i| m.max(l[i].abs()));
                    let bound = if shape == 100.0 { 0.0 } else { 1e-5 };
                    assert!(others <= bound, "{case}: other samples up to {others:e}");
                }
            }
        }
    }
}

/// The whole chain at the defaults, Push +12 dB, one sample at 0 dBFS (the tester's setup):
/// within ±0.5 dB of the ceiling from 20 Hz to 20 kHz, at every oversampling setting and with
/// the hard clip at DETAIL 100% (measured -0.20 .. -0.07 dBFS at the default 8x, ceiling
/// -0.1 dBFS).
#[test]
fn default_chain_reads_flat_at_push_12() {
    let base = EngineParams {
        push_db: 12.0,
        ..EngineParams::default()
    };
    let cases = [
        ("defaults", base),
        (
            "1x",
            EngineParams {
                oversampling: Oversampling::X1,
                ..base
            },
        ),
        (
            "2x",
            EngineParams {
                oversampling: Oversampling::X2,
                ..base
            },
        ),
        (
            "SHAPE 100 DETAIL 100",
            EngineParams {
                clip_shape: 100.0,
                clip_detail: 100.0,
                ..base
            },
        ),
        (
            "TRANSPARENT CLIP",
            EngineParams {
                clip_mode: ClipMode::Transparent,
                ..base
            },
        ),
        (
            "clipper only",
            EngineParams {
                sat_on: false,
                lim_on: false,
                true_peak: false,
                clip_shape: 100.0,
                clip_detail: 0.0,
                ..base
            },
        ),
    ];
    for (name, p) in cases {
        let mut e = Engine::new();
        e.prepare(FS, 1024, false);
        let len = 48_000;
        let at = 24_000;
        let mut l = vec![0.0f32; len];
        l[at] = 1.0;
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(1024).zip(r.chunks_mut(1024)) {
            e.process(lc, rc, &p);
        }
        let out = at + e.latency_samples() as usize;
        let (lo, hi) = response_db(&l, out, FS);
        let ceiling = f64::from(p.ceiling_db);
        println!("{name}: {lo:+.2} .. {hi:+.2} dBFS");
        assert!(
            lo > ceiling - 0.5 && hi < ceiling + 0.5,
            "{name}: {lo:+.2} .. {hi:+.2} dBFS"
        );
        assert!(extreme(&l) > 0.0, "{name}: polarity");
    }
}

/// The tester's setting from #57, whole chain at 1x ("no oversampling"), 44.1 and 48 kHz, one
/// sample at 0 dBFS: Push +12.2 dB, ceiling 0 dBFS, output trim 0, BALANCE 100%, DRIVE 0%,
/// MIX 0%, EVEN/ODD 100%, X-OVER off, the rest at the defaults (SHAPE 75%, DETAIL 50%, limiter,
/// TRUE PEAK and HARD LIMIT on). The needle stage is switched off here (it does not run at 1x
/// anyway), so this is the clipper itself: the impulse leaves as one sample, flat within
/// ±0.2 dB from 20 Hz to 20 kHz. Measured: one sample of 0.9910 (−0.08 dB: the body is clipped
/// at `T − 1.06·ride` and the ride sits on top); the other samples carry at most −112 dBFS
/// (SHAPE 75% bends that little where DETAIL rides the neighbours), exactly 0 with SHAPE 100%.
/// alpha.4 with the needle stage off: −2.0 dB at 50 Hz, −19.2 dB at 1.24 kHz, +2.8 dB at
/// 20 kHz, 51 samples above −100 dBFS.
#[test]
fn tester_setting_at_1x_is_a_scaled_impulse() {
    let p = EngineParams {
        push_db: 12.2,
        ceiling_db: 0.0,
        out_trim_db: 0.0,
        balance: 100.0,
        sat_amount: 0.0,
        sat_mix: 0.0,
        sat_character: 100.0,
        sat_freq_hz: SAT_FREQ_OFF,
        oversampling: Oversampling::X1,
        ..EngineParams::default()
    };
    let hard = EngineParams {
        clip_shape: 100.0,
        ..p
    };
    for fs in [44_100.0f32, 48_000.0] {
        for (p, block, amp) in [
            (&p, 1024, 1.0f32),
            (&p, 64, 1.0),
            (&p, 1024, -1.0),
            (&p, 1024, 0.5),
            (&hard, 1024, 1.0),
        ] {
            let mut e = Engine::new();
            e.prepare(fs, block, false);
            e.set_clipper_needle_enabled(false);
            let len = 2 * fs as usize;
            let at = fs as usize;
            let mut l = vec![0.0f32; len];
            l[at] = amp;
            let mut r = l.clone();
            for (lc, rc) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
                e.process(lc, rc, p);
            }
            let out = at + e.latency_samples() as usize;
            let (lo, hi) = response_db(&l, out, fs);
            let others = l
                .iter()
                .enumerate()
                .filter(|&(i, _)| i != out)
                .fold(0.0f32, |m, (_, v)| m.max(v.abs()));
            let case = format!(
                "{fs} Hz, SHAPE {}, block {block}, impulse {amp}",
                p.clip_shape
            );
            println!(
                "tester 1x {case}: {:.4} at the impulse, others up to {others:e}, {lo:+.2} .. {hi:+.2} dB",
                l[out]
            );
            assert!(l[out] * amp > 0.0, "{case}: polarity");
            let bound = if p.clip_shape == 100.0 { 0.0 } else { 1e-5 };
            assert!(others <= bound, "{case}: other samples up to {others:e}");
            let mid = 0.5 * (lo + hi);
            assert!(
                hi - mid <= 0.2 && mid - lo <= 0.2,
                "{case}: {lo:+.2} .. {hi:+.2} dB"
            );
            assert!(lo > -0.5 && hi < 0.01, "{case}: {lo:+.2} .. {hi:+.2} dB");
        }
    }
}
