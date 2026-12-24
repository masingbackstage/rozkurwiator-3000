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

/// Bounds at 1x for an impulse `level_db` over the threshold: largest spread from 20 Hz to
/// 20 kHz (dB) and largest other sample (re T). The memoryless clip leaves one sample at
/// `T − ENV_MARGIN·env + ride`, exactly, for SHAPE 100% and for DETAIL 0% (the other samples
/// are 0). With a soft SHAPE and DETAIL above 0 the needle's low band `L` (the split's ±2 ms
/// of pre- and post-ringing, about `0.2·level` next to the needle) rides the neighbours by up
/// to `ρ·T`, and a soft curve already bends there under the threshold the envelope lowered,
/// so the neighbours are clipped a little too. That grows with the level and with DETAIL and
/// is the limit of the memoryless 1x clip: SHAPE ≤ 50% with DETAIL ≥ 50% at high levels.
/// Measured worst (44.1 and 48 kHz, both polarities; spread / other samples):
///
/// | SHAPE, DETAIL | +6 dB | +12.2 dB | +18 dB | +24 dB |
/// |---|---|---|---|---|
/// | 100%, any; any, 0% | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 | 0.00 / 0 |
/// | 75%, 50% | 0.00 / 7e-7 | 0.00 / 2.5e-6 | 0.00 / 3.7e-6 | 0.00 / 3.8e-6 |
/// | 75%, 100% | 0.00 / 1.8e-6 | 0.00 / 2.1e-5 | 0.02 / 1.4e-4 | 0.05 / 2.7e-4 |
/// | 50%, 50% | 0.00 / 3.6e-5 | 0.02 / 1.1e-4 | 0.03 / 1.5e-4 | 0.05 / 1.6e-4 |
/// | 50%, 100% | 0.01 / 8.1e-5 | 0.06 / 5.3e-4 | 0.27 / 1.9e-3 | 0.60 / 2.9e-3 |
/// | 0%, 50% | 0.04 / 3.0e-4 | 0.14 / 8.7e-4 | 0.27 / 1.2e-3 | 0.38 / 1.2e-3 |
/// | 0%, 100% | 0.07 / 6.4e-4 | 0.46 / 3.5e-3 | 1.71 / 1.0e-2 | 3.55 / 1.4e-2 |
///
/// alpha.4 (averaged ADAA1 with the needle stage, which first takes the needle down to the
/// threshold, so its reading does not depend on the level): SHAPE 0% DETAIL 100% 0.82 dB,
/// DETAIL 50% 1.02 dB; SHAPE 50% DETAIL 100% 0.40 dB; SHAPE 75% DETAIL 100% 0.24 dB; SHAPE 100%
/// DETAIL 100% 0.06 dB. So the memoryless clip is flatter everywhere except a soft SHAPE with a
/// high DETAIL at +18 dB and more.
fn one_x_bound(shape: f32, detail: f32, level_db: f32) -> (f64, f32) {
    let at = |b: [f64; 4]| {
        b[if level_db <= 6.5 {
            0
        } else if level_db <= 12.5 {
            1
        } else if level_db <= 18.5 {
            2
        } else {
            3
        }]
    };
    if shape >= 100.0 || detail == 0.0 {
        (0.01, 0.0)
    } else if shape >= 75.0 {
        if detail <= 50.0 {
            (0.01, 1e-5)
        } else {
            (0.1, 5e-4)
        }
    } else if shape >= 50.0 {
        if detail <= 50.0 {
            (0.1, 5e-4)
        } else {
            (at([0.05, 0.1, 0.35, 0.7]), 5e-3)
        }
    } else if detail <= 50.0 {
        (at([0.1, 0.2, 0.35, 0.45]), 2e-3)
    } else {
        (at([0.1, 0.55, 1.8, 3.7]), 2e-2)
    }
}

/// Checks a 1x impulse response `y` with the impulse at `out` (amplitude `amp`, `level_db`
/// over T) against [`one_x_bound`]. Returns the printed summary.
fn check_one_x(
    case: &str,
    y: &[f32],
    out: usize,
    fs: f32,
    amp: f32,
    (shape, detail, level_db): (f32, f32, f32),
) -> String {
    let (lo, hi) = response_db(y, out, fs);
    let others = (out - WINDOW / 2..out + WINDOW / 2)
        .filter(|&i| i != out)
        .fold(0.0f32, |m, i| m.max(y[i].abs()));
    let (spread, bound) = one_x_bound(shape, detail, level_db);
    let summary = format!("{case}: {lo:+.2} .. {hi:+.2} dB, others up to {others:.1e}");
    assert!(y[out] * amp > 0.0, "{summary}: polarity");
    assert!(hi - lo <= spread, "{summary}: spread over {spread} dB");
    assert!(hi < 0.25, "{summary}: above the threshold");
    assert!(others <= bound, "{summary}: other samples over {bound:e}");
    summary
}

/// The clipper alone, trim on, impulse 12 dB (and 24 dB) over the threshold, 2x and above
/// (the needle stage on): flat within ±0.5 dB from 20 Hz to 20 kHz for every SHAPE, DETAIL and
/// polarity, at most 1 dB under the threshold, and the impulse keeps its sign. Measured: hard
/// clip 0.00 dB at every factor; SHAPE 75% DETAIL 50% −0.34..−0.29 dB at 8x; SHAPE 0% (the
/// curve rounds the needle at the threshold too) −0.89..−0.69 dB at 8x. Before #57, hard clip
/// at 8x: −3.7..+2.3 dB.
///
/// At 1x the clip is memoryless and the needle stage off; the whole grid of levels +6, +12.2,
/// +18 and +24 dB, SHAPE 0/50/75/100%, DETAIL 0/50/100% and both polarities, at 44.1 and
/// 48 kHz, holds the bounds of [`one_x_bound`].
#[test]
fn clipped_impulse_is_flat() {
    let len = 16_384;
    let at = 8_000;
    let run = |fs: f32, factor: u32, shape: f32, detail: f32, amp: f32| {
        let p = ClipperParams {
            on: true,
            ceiling_db: 0.0,
            shape,
            detail,
            symmetry: 0.0,
        };
        let mut c = DetailClipper::new(fs, 512);
        c.set_params(&p);
        c.set_oversampling(factor);
        let mut l = vec![0.0f32; len];
        l[at] = amp;
        let mut r = l.clone();
        for (lc, rc) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
            c.process(lc, rc);
        }
        (l, at + c.latency_samples())
    };
    for factor in [2, 8, 16] {
        for (shape, detail) in [(100.0, 0.0), (75.0, 50.0), (100.0, 100.0), (0.0, 100.0)] {
            for amp in [4.0f32, -4.0, 16.0] {
                let (l, out) = run(FS, factor, shape, detail, amp);
                let (lo, hi) = response_db(&l, out, FS);
                println!(
                    "{factor}x SHAPE {shape} DETAIL {detail} impulse {amp}: {lo:+.2} .. {hi:+.2} dB"
                );
                let case = format!("{factor}x, SHAPE {shape}, DETAIL {detail}, {amp}");
                assert!(extreme(&l) * amp > 0.0, "{case}: polarity");
                assert!(hi - lo < 1.0, "{case}: {lo:+.2} .. {hi:+.2} dB");
                assert!(lo > -1.0 && hi < 0.1, "{case}: {lo:+.2} .. {hi:+.2} dB");
            }
        }
    }
    for fs in [44_100.0f32, 48_000.0] {
        for level_db in [6.0f32, 12.2, 18.0, 24.0] {
            for detail in [0.0, 50.0, 100.0] {
                for shape in [0.0, 50.0, 75.0, 100.0] {
                    for sign in [1.0f32, -1.0] {
                        let amp = sign * 10f32.powf(level_db / 20.0);
                        let (l, out) = run(fs, 1, shape, detail, amp);
                        let case = format!(
                            "1x {fs} Hz, SHAPE {shape}, DETAIL {detail}, impulse {sign:+}{level_db} dB"
                        );
                        println!(
                            "{}",
                            check_one_x(&case, &l, out, fs, amp, (shape, detail, level_db))
                        );
                    }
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

/// The tester's setting from #57, whole chain at 1x ("no oversampling"), one sample at 0 dBFS:
/// Push +12.2 dB, ceiling 0 dBFS, output trim 0, BALANCE 100%, DRIVE 0%, MIX 0%, EVEN/ODD
/// 100%, X-OVER off, the rest at the defaults (SHAPE 75%, DETAIL 50%, limiter, TRUE PEAK and
/// HARD LIMIT on). Measured: one sample of 0.9910 (−0.08 dB: the body is clipped at
/// `T − 1.06·ride` and the ride sits on top), flat within 0.001 dB from 20 Hz to 20 kHz; the
/// other samples carry at most 2.5e-6 (−112 dBFS: SHAPE 75% bends that little where DETAIL
/// rides the neighbours), exactly 0 with SHAPE 100%. alpha.4 with the needle stage off: −2.0 dB
/// at 50 Hz, −19.2 dB at 1.24 kHz, +2.8 dB at 20 kHz, 51 samples above −100 dBFS.
///
/// Around it, at 44.1 and 48 kHz: blocks of 1024 and 64, impulses of ±1 and 0.5, and Push +6,
/// +12.2, +18 and +24 dB × SHAPE 0/50/75/100% × DETAIL 0/50/100%, against the bounds of
/// [`one_x_bound`] (the chain at 1x reads like the clipper alone: saturation is off, the
/// clipped needle sits at the ceiling, and limiter, HARD LIMIT and dither leave it alone).
///
/// The needle stage does not run at 1x, so switching it off changes nothing here; it is off
/// anyway, so that this keeps testing the clip itself should the stage ever come back at 1x.
#[test]
fn tester_setting_at_1x_is_a_scaled_impulse() {
    let tester = EngineParams {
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
    let mut cases = vec![
        (tester, 1024, 1.0f32),
        (tester, 64, 1.0),
        (tester, 1024, -1.0),
        (tester, 1024, 0.5),
    ];
    for push_db in [6.0, 12.2, 18.0, 24.0] {
        for clip_detail in [0.0, 50.0, 100.0] {
            for clip_shape in [0.0, 50.0, 75.0, 100.0] {
                let p = EngineParams {
                    push_db,
                    clip_shape,
                    clip_detail,
                    ..tester
                };
                cases.push((p, 1024, 1.0));
            }
        }
    }
    for fs in [44_100.0f32, 48_000.0] {
        for &(p, block, amp) in &cases {
            let mut e = Engine::new();
            e.prepare(fs, block, false);
            e.set_clipper_needle_enabled(false);
            let at = 8_192;
            let len = at + e.latency_samples() as usize + WINDOW;
            let mut l = vec![0.0f32; len];
            l[at] = amp;
            let mut r = l.clone();
            for (lc, rc) in l.chunks_mut(block).zip(r.chunks_mut(block)) {
                e.process(lc, rc, &p);
            }
            let out = at + e.latency_samples() as usize;
            let level_db = p.push_db + 20.0 * amp.abs().log10();
            let case = format!(
                "tester 1x {fs} Hz, Push {}, SHAPE {}, DETAIL {}, block {block}, impulse {amp}",
                p.push_db, p.clip_shape, p.clip_detail
            );
            let setting = (p.clip_shape, p.clip_detail, level_db);
            println!("{}", check_one_x(&case, &l, out, fs, amp, setting));
            // Nothing anywhere else in the output either.
            let elsewhere = l[..out - WINDOW / 2]
                .iter()
                .chain(&l[out + WINDOW / 2..])
                .fold(0.0f32, |m, v| m.max(v.abs()));
            assert!(
                elsewhere == 0.0,
                "{case}: output outside the window {elsewhere:e}"
            );
            if p.clip_shape == 75.0 && p.clip_detail == 50.0 && p.push_db == 12.2 {
                // The tester's setting itself: flat to 0.01 dB, at most −0.1 dB.
                let (lo, hi) = response_db(&l, out, fs);
                assert!(
                    hi - lo < 0.01 && lo > -0.1 && hi < 0.0,
                    "{case}: {lo:+.3} .. {hi:+.3} dB"
                );
            }
        }
    }
}
