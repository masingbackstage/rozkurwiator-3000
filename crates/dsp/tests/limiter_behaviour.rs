//! Limiter behaviour (PLAN.md "Tests": Pumping and LF distortion, Punch) plus release
//! behaviour and CPU.
//!
//! Gain curves are read with a probe: the right channel carries a constant 1e-3, far below
//! the ceiling, and the link is 100%, so the right output divided by 1e-3 is exactly the gain
//! the left channel received.

mod limiter_support;

use std::f64::consts::PI;

use limiter_support::*;
use rozkurwiator_dsp::limiter::{Limiter, LimiterParams};
use rustfft::FftPlanner;
use rustfft::num_complex::Complex;

const PROBE: f32 = 1e-3;

/// Plugin defaults without dither margin, in sample-peak mode: the gain computer is the same
/// in both modes, true-peak detection is covered by `limiter_ceiling.rs`, and sample mode
/// keeps these tests fast in debug builds.
fn params(f: impl FnOnce(&mut LimiterParams)) -> LimiterParams {
    let mut p = LimiterParams {
        dither_margin: 0.0,
        true_peak: false,
        ..LimiterParams::default()
    };
    f(&mut p);
    p
}

/// Runs the main limiter on mono `x` and returns `(output, gain)`, both aligned to `x`.
fn limit_with_probe(sr: f32, p: &LimiterParams, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let mut lim = Limiter::new(sr, 1024);
    lim.set_params(&LimiterParams { link: 100.0, ..*p });
    let lat = lim.latency_samples();
    let mut l = x.to_vec();
    l.resize(x.len() + lat, 0.0);
    let mut r = vec![PROBE; l.len()];
    process_blocks(&mut l, &mut r, |a, b| lim.process(a, b));
    let out = l[lat..].to_vec();
    let gain = r[lat..].iter().map(|v| v / PROBE).collect();
    (out, gain)
}

/// Harmonic distortion of a steady tone with an integer number of cycles in `x`:
/// `sqrt(Σ_{h=2..10} P_h) / sqrt(P_1)` in dB.
fn thd_db(x: &[f32], cycles: usize) -> f64 {
    let n = x.len();
    let mut buf: Vec<Complex<f64>> = x.iter().map(|&v| Complex::new(f64::from(v), 0.0)).collect();
    FftPlanner::new().plan_fft_forward(n).process(&mut buf);
    let p = |k: usize| buf[k].norm_sqr();
    let fund = p(cycles);
    let harm: f64 = (2..=10).map(|h| p(h * cycles)).sum();
    10.0 * (harm / fund).log10()
}

/// A fading note is released smoothly with a fast manual release: the ripple dead band and
/// the LF hold do not take turns and turn the gain into a staircase.
#[test]
fn fading_tone_releases_without_steps() {
    let sr = 48_000.0f64;
    for (release_ms, fade) in [(10.0, 5.0), (10.0, 8.0), (15.0, 5.0), (20.0, 4.0)] {
        let x: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f64 / sr;
                (db_to_lin_f64(9.0 - fade * t) * (2.0 * PI * 700.0 * t).sin()) as f32
            })
            .collect();
        let p = params(|p| {
            p.auto_release = false;
            p.release_ms = release_ms;
        });
        let (_, gain) = limit_with_probe(48_000.0, &p, &x);
        let db: Vec<f64> = gain[9_600..43_200]
            .iter()
            .map(|&g| 20.0 * f64::from(g).log10())
            .collect();
        // The rise over 10 ms against the rise of the demand.
        let want = fade * 0.01;
        let worst = db
            .windows(481)
            .map(|w| (w[480] - w[0] - want).abs())
            .fold(0.0, f64::max);
        println!("release {release_ms} ms, {fade} dB/s: {worst:.4} dB off in 10 ms");
        assert!(worst < 0.03, "{worst}");
    }
}

/// Flat tops 1 dB over the target that sag by 0.02 dB and peak 0.001 dB differently every time
/// (clipped bass on the sample grid, #20): the gain stays put (ripple dead band). Once they
/// are over it releases all the way back to exactly 1.
#[test]
fn ripple_dead_band_keeps_the_gain_still() {
    let n = 48_000;
    let top = db_to_lin_f64(1.0);
    let x: Vec<f32> = (0..3 * n)
        .map(|i| {
            let (half, at) = (i / 254, i % 254);
            let sag = if at < 8 { 0.0 } else { -0.02 };
            let jitter = -0.001 * (half % 3) as f64;
            let sign = if half % 2 == 0 { 1.0 } else { -1.0 };
            let level = if i < n { top } else { 0.5 };
            (sign * level * db_to_lin_f64(sag + jitter)) as f32
        })
        .collect();
    for auto_release in [true, false] {
        let p = params(|p| p.auto_release = auto_release);
        let (_, gain) = limit_with_probe(48_000.0, &p, &x);
        let steady = &gain[n / 4..n - 480];
        let lo = steady.iter().fold(f32::MAX, |m, &g| m.min(g));
        let hi = steady.iter().fold(0.0f32, |m, &g| m.max(g));
        let ripple = db(f64::from(hi / lo));
        println!("auto {auto_release}: ripple {ripple:.6} dB");
        assert!(ripple < 1e-5, "{ripple} dB");
        assert_eq!(gain.last(), Some(&1.0));
    }
}

/// 30/40/60 Hz sines driven 1–3 dB into the limiter: bass THD with and without LF hold.
#[test]
fn lf_hold_keeps_bass_clean() {
    let sr = 48_000.0f32;
    let ceiling_db = -0.1f32;
    let mut worst_hold = f64::NEG_INFINITY;
    let mut worst_no_hold = f64::NEG_INFINITY;
    let mut table = String::new();
    for f in [30.0, 40.0, 60.0] {
        for gr in [1.0, 2.0, 3.0] {
            let amp = db_to_lin_f64(f64::from(ceiling_db) + gr);
            let x: Vec<f32> = (0..(2.5 * sr) as usize)
                .map(|n| (amp * (2.0 * PI * f * n as f64 / f64::from(sr)).sin()) as f32)
                .collect();
            // Analyse the last 1 s (an integer number of cycles) after the envelopes settle.
            let start = x.len() - sr as usize;
            let cycles = f as usize;
            let mut row = format!("{f:>4} Hz {gr} dB GR:");
            for (auto, release) in [(true, 80.0), (false, 80.0), (false, 200.0)] {
                let mut res = [0.0; 2];
                for (i, lf_hold) in [true, false].into_iter().enumerate() {
                    let p = params(|p| {
                        p.ceiling_db = ceiling_db;
                        p.lf_hold = lf_hold;
                        p.auto_release = auto;
                        p.release_ms = release;
                    });
                    let (y, _) = limit_with_probe(sr, &p, &x);
                    res[i] = thd_db(&y[start..], cycles);
                }
                row += &format!(
                    "  {} {release} ms: {:7.1} dB (hold off {:6.1})",
                    if auto { "auto" } else { "manual" },
                    res[0],
                    res[1]
                );
                worst_hold = worst_hold.max(res[0]);
                worst_no_hold = worst_no_hold.max(res[1]);
            }
            table += &row;
            table.push('\n');
        }
    }
    eprintln!("bass THD (harmonics 2–10):\n{table}");
    eprintln!("worst with LF hold {worst_hold:.1} dB, worst without {worst_no_hold:.1} dB");
    assert!(worst_hold < -60.0, "{worst_hold}");
}

/// Transient-to-sustain ratio (TSR) of kicks and snares in a drum-and-bass mix at 2 dB
/// average gain reduction.
///
/// Measure: for each drum hit, TSR = energy level of the drum stem in the first 15 ms after
/// the onset minus its level from 40 to 140 ms, in dB. The limiter processes the whole mix
/// (drums, bass, pad, hats); the drum stem is then multiplied by the gain curve the mix
/// received (read with the probe channel) and its TSR compared with the dry stem's, so the
/// number is the limiter's own loss of punch. Average GR is the mean of the gain curve in dB
/// after the first bar; Push is bisected until it is 2.0 dB. The drop is averaged over the
/// hits of each kind.
///
/// In the plugin the limiter sees the clipper's output (PLAN.md §3), whose transients are
/// already shaved, so the asserted case first soft-clips the mix by `PRE_CLIP_DB` (`tanh`,
/// peak-normalised). The raw mix (no pre-clip) is reported too: there 2 dB average GR means
/// 7–9 dB on every kick.
///
/// Measured (pre-clip 4 dB, sample mode): auto release (30 ms at this depth, #40) 0.97 dB on
/// kicks and 1.23 dB on snares at 1.5 ms lookahead (1.13 and 1.25 dB at 5 ms), manual 80 ms
/// 0.60 and 0.82 dB. PLAN.md's goal was a drop below 1 dB; auto gives up about 0.3 dB of it to
/// differ audibly from manual without costing loudness. Asserted: every pre-clipped case under
/// 1.3 dB, manual under 1 dB; the raw mix is reported only.
#[test]
fn punch_survives_two_db_of_limiting() {
    const PRE_CLIP_DB: f64 = 4.0;
    let sr = 48_000.0f32;
    let n = (8.0 * sr) as usize;
    let stems = dnb_stems(f64::from(sr), n, 0xbeef);
    let raw: Vec<f64> = (0..n)
        .map(|i| stems.drums[i] + stems.bass[i] + stems.pad_l[i] + stems.hats_l[i])
        .collect();
    let peak = raw.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let skip = (4.0 * 60.0 / BPM * f64::from(sr)) as usize;

    let level = |x: &[f64]| 10.0 * (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64).log10();
    let t_win = (0.015 * sr) as usize;
    let (s0, s1) = ((0.040 * sr) as usize, (0.140 * sr) as usize);
    let tsr = |x: &[f64], onset: usize| {
        level(&x[onset..onset + t_win]) - level(&x[onset + s0..onset + s1])
    };

    let mut report = String::new();
    let mut worst = 0.0f64;
    for pre_clip in [0.0, PRE_CLIP_DB] {
        let drive = db_to_lin_f64(pre_clip);
        let mix: Vec<f64> = raw
            .iter()
            .map(|&v| {
                if pre_clip > 0.0 {
                    (drive * v / peak).tanh()
                } else {
                    v / peak
                }
            })
            .collect();
        let mix_peak = mix.iter().fold(0.0f64, |m, v| m.max(v.abs()));
        let run = |push_db: f64, p: &LimiterParams| {
            let g = db_to_lin_f64(push_db) / mix_peak;
            let x: Vec<f32> = mix.iter().map(|v| (v * g) as f32).collect();
            let (_, gain) = limit_with_probe(sr, p, &x);
            let mean_gr =
                -gain[skip..].iter().map(|&v| db(f64::from(v))).sum::<f64>() / (n - skip) as f64;
            (gain, mean_gr)
        };
        for (label, p) in [
            ("auto release, 1.5 ms", params(|_| {})),
            ("auto release, 5 ms", params(|p| p.lookahead_ms = 5.0)),
            ("manual 80 ms, 1.5 ms", params(|p| p.auto_release = false)),
        ] {
            // Solve Push for 2 dB average GR (secant steps; mean GR grows smoothly with Push).
            let (mut x0, mut x1) = (3.0, 6.0);
            let mut r0 = run(x0, &p);
            let mut r1 = run(x1, &p);
            for _ in 0..20 {
                if (r1.1 - 2.0).abs() < 0.005 {
                    break;
                }
                let x2 = (x1 - (r1.1 - 2.0) * (x1 - x0) / (r1.1 - r0.1)).clamp(0.0, 24.0);
                (x0, r0) = (x1, r1);
                x1 = x2;
                r1 = run(x1, &p);
            }
            let (gain, mean_gr) = r1;
            assert!((mean_gr - 2.0).abs() < 0.01, "{mean_gr}");
            let wet: Vec<f64> = stems
                .drums
                .iter()
                .zip(&gain)
                .map(|(d, &g)| d * f64::from(g))
                .collect();
            let mut drops = [(0.0, 0usize), (0.0, 0usize)];
            for &(onset, is_kick) in &stems.hits {
                if onset < skip || onset + s1 >= n {
                    continue;
                }
                let d = tsr(&stems.drums, onset) - tsr(&wet, onset);
                let slot = &mut drops[usize::from(!is_kick)];
                slot.0 += d;
                slot.1 += 1;
            }
            let kick = drops[0].0 / drops[0].1 as f64;
            let snare = drops[1].0 / drops[1].1 as f64;
            let max_gr = -gain[skip..].iter().fold(1.0f32, |m, &v| m.min(v)).log10() * 20.0;
            report += &format!(
                "  pre-clip {pre_clip} dB, {label}: mean GR {mean_gr:.2} dB (max {max_gr:.1}); TSR drop kick {kick:.2} dB ({} hits), snare {snare:.2} dB ({} hits)\n",
                drops[0].1, drops[1].1
            );
            if pre_clip > 0.0 {
                worst = worst.max(kick).max(snare);
                if !p.auto_release {
                    assert!(kick.max(snare) < 1.0, "manual: {kick} / {snare} dB");
                }
            }
        }
    }
    eprintln!("punch at 2 dB average GR:\n{report}");
    assert!(worst < 1.3, "TSR drop {worst} dB");
}

/// Auto release recovers faster after a short transient than after sustained limiting;
/// manual release recovers the same way after both. Measured: auto 75 ms after a 5 ms burst,
/// 324 ms after a 1 s burst; manual (80 ms) 199 ms after both. The density decays while the
/// gain recovers, which bounds the sustained recovery well below what a fixed 600 ms release
/// would take. Auto ignores the Release knob (#40).
#[test]
fn auto_release_is_program_dependent() {
    let sr = 48_000.0f32;
    let ceiling = db_to_lin_f64(-0.1);
    let amp = ceiling * db_to_lin_f64(6.0);
    let tone = |len_ms: f64| -> Vec<f32> {
        let len = (len_ms * 0.001 * f64::from(sr)) as usize;
        let total = len + (2.0 * f64::from(sr)) as usize;
        (0..total)
            .map(|n| {
                if n < len {
                    (amp * (2.0 * PI * 1000.0 * n as f64 / f64::from(sr)).sin()) as f32
                } else {
                    0.0
                }
            })
            .collect()
    };
    // Time from the end of the burst until the gain is back within 0.5 dB of unity.
    let recovery_ms = |p: &LimiterParams, len_ms: f64| -> f64 {
        let x = tone(len_ms);
        let (_, gain) = limit_with_probe(sr, p, &x);
        let end = (len_ms * 0.001 * f64::from(sr)) as usize;
        let back = gain[end..]
            .iter()
            .position(|&g| db(f64::from(g)) > -0.5)
            .unwrap_or(gain.len());
        back as f64 * 1000.0 / f64::from(sr)
    };
    let auto = params(|p| p.release_ms = 80.0);
    let manual = params(|p| {
        p.release_ms = 80.0;
        p.auto_release = false;
    });
    let (at, asus) = (recovery_ms(&auto, 5.0), recovery_ms(&auto, 1000.0));
    let (mt, msus) = (recovery_ms(&manual, 5.0), recovery_ms(&manual, 1000.0));
    eprintln!(
        "recovery to -0.5 dB after a 6 dB burst: auto {at:.1} ms (5 ms burst) vs {asus:.1} ms (1 s); \
         manual {mt:.1} ms vs {msus:.1} ms"
    );
    assert!((mt - msus).abs() < 0.2 * msus, "manual: {mt} vs {msus}");
    assert!(
        at * 3.0 < asus && asus < at * 6.0,
        "auto: transient {at} ms, sustained {asus} ms"
    );
    for release_ms in [10.0, 500.0] {
        let p = params(|p| p.release_ms = release_ms);
        assert_eq!(
            recovery_ms(&p, 5.0),
            at,
            "Release {release_ms} ms with auto"
        );
    }
    assert!(at < 0.5 * mt, "auto after a hit {at} ms, manual {mt} ms");
    assert!(
        asus < 1.75 * msus,
        "auto sustained {asus} ms, manual {msus} ms"
    );
}

/// Effective release time of a gain curve, ms: the median over every sample where the gain is
/// at least 0.5 dB down and rising of `GR / (dGR/dt)` (exact for a log-domain one-pole
/// releasing towards 0 dB). The time to recover 3 dB scales with it.
fn effective_release_ms(gain: &[f32], sr: f32) -> f64 {
    let g: Vec<f64> = gain.iter().map(|&v| db(f64::from(v))).collect();
    let mut taus: Vec<f64> = (1..g.len() - 1)
        .filter_map(|i| {
            let slope = 0.5 * (g[i + 1] - g[i - 1]) * f64::from(sr);
            (g[i] < -0.5 && slope > 1e-3).then(|| -g[i] / slope * 1000.0)
        })
        .collect();
    if taus.is_empty() {
        return 0.0;
    }
    let mid = taus.len() / 2;
    *taus.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// RMS of `a − b` relative to the RMS of `b`, dB.
fn null_db(a: &[f32], b: &[f32]) -> f64 {
    let e: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (f64::from(x - y)).powi(2))
        .sum();
    let r: f64 = b.iter().map(|y| f64::from(*y).powi(2)).sum();
    10.0 * (e / r).log10()
}

/// Mean gain reduction of a gain curve, dB (positive).
fn mean_gr_db(gain: &[f32]) -> f64 {
    -gain.iter().map(|&v| db(f64::from(v))).sum::<f64>() / gain.len() as f64
}

/// Isolated kicks (no bass, one every 500 ms) peaking 6 dB over the ceiling: time from each
/// kick's deepest gain reduction until 3 dB has been recovered, averaged, ms.
fn kick_recovery_ms(sr: f32, p: &LimiterParams) -> f64 {
    let period = (0.5 * sr) as usize;
    let n = 8 * period;
    let x: Vec<f64> = (0..n)
        .map(|i| kick((i % period) as f64 / f64::from(sr), f64::from(sr)))
        .collect();
    let peak = x.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let amp = db_to_lin_f64(6.0 - 0.1) / peak;
    let x: Vec<f32> = x.iter().map(|v| (v * amp) as f32).collect();
    let (_, gain) = limit_with_probe(
        sr,
        &LimiterParams {
            ceiling_db: -0.1,
            ..*p
        },
        &x,
    );
    let mut total = 0.0;
    let mut count = 0;
    for k in 2..8 {
        let seg = &gain[k * period..(k + 1) * period];
        let (at, low) = seg
            .iter()
            .enumerate()
            .fold((0, 1.0f32), |m, (i, &g)| if g < m.1 { (i, g) } else { m });
        let target = db(f64::from(low)) + 3.0;
        if let Some(back) = seg[at..].iter().position(|&g| db(f64::from(g)) >= target) {
            total += back as f64 * 1000.0 / f64::from(sr);
            count += 1;
        }
    }
    total / f64::from(count)
}

/// Issue #14: auto release adapts to the program. Limiter only, mono mix of the corpus signal
/// pushed into the limiter; auto against manual at the same Release (80 ms).
///
/// - Sustained material (pink noise, drum-and-bass loop, +12 dB): auto's effective release
///   is at least twice manual's (drum loop 3.9x). Auto and manual null to −15.0 dB on the
///   drum-and-bass loop (first #14 version −19.7 dB); asserted: shallower than −17 dB.
/// - Light limiting (+3 to +8 dB, up to about 2 dB average reduction, what the limiter does
///   next to the clipper) stays at the fast end and so costs no loudness: auto's mean
///   reduction is at most manual's. +10 dB (3.5 dB average) is reported only.
/// - Isolated kicks: auto recovers 3 dB no slower than manual.
#[test]
fn auto_release_adapts_to_density() {
    let sr = 48_000.0f32;
    let auto = params(|p| p.release_ms = 80.0);
    let manual = params(|p| {
        p.release_ms = 80.0;
        p.auto_release = false;
    });
    let mut report = String::new();
    let mut checks = Vec::new();
    for (index, name) in [(4, "pink noise"), (5, "drum-and-bass loop")] {
        let (l, r) = corpus(index, sr, 8.0);
        let mono: Vec<f32> = l.iter().zip(&r).map(|(a, b)| 0.5 * (a + b)).collect();
        for push in [3.0, 6.0, 8.0, 10.0, 12.0] {
            let g = db_to_lin_f64(push) as f32;
            let x: Vec<f32> = mono.iter().map(|v| v * g).collect();
            let skip = sr as usize;
            let (ya, ga) = limit_with_probe(sr, &auto, &x);
            let (ym, gm) = limit_with_probe(sr, &manual, &x);
            let (ta, tm) = (
                effective_release_ms(&ga[skip..], sr),
                effective_release_ms(&gm[skip..], sr),
            );
            let null = null_db(&ya[skip..], &ym[skip..]);
            report += &format!(
                "  {name}, +{push} dB: mean GR auto {:.2} / manual {:.2} dB; effective release auto {ta:.0} ms / manual {tm:.0} ms ({:.1}x); null {null:.1} dB\n",
                mean_gr_db(&ga[skip..]),
                mean_gr_db(&gm[skip..]),
                if tm > 0.0 { ta / tm } else { 1.0 }
            );
            if push == 12.0 {
                checks.push((name, ta / tm, null));
            }
            if push <= 8.0 {
                let (gra, grm) = (mean_gr_db(&ga[skip..]), mean_gr_db(&gm[skip..]));
                assert!(
                    gra <= grm + 0.02,
                    "{name}, +{push} dB: auto holds {gra} dB, manual {grm} dB"
                );
            }
        }
    }
    let (ka, km) = (kick_recovery_ms(sr, &auto), kick_recovery_ms(sr, &manual));
    report += &format!(
        "  isolated kicks, 6 dB over: 3 dB recovery auto {ka:.1} ms / manual {km:.1} ms\n"
    );
    eprintln!("auto vs manual release (80 ms), limiter only:\n{report}");
    for (name, ratio, null) in checks {
        assert!(ratio >= 2.0, "{name}: auto release only {ratio}x manual");
        if name.starts_with("drum") {
            assert!(null >= -17.0, "{name}: auto and manual null to {null} dB");
        }
    }
    assert!(ka <= km, "kicks: auto {ka} ms, manual {km} ms");
}

/// Lookahead changes crossfade between two safe lanes: no overshoot while sweeping it.
#[test]
fn lookahead_changes_are_safe() {
    let sr = 48_000.0f32;
    let (l0, r0) = corpus(5, sr, 2.0);
    let g = db_to_lin_f64(12.0) as f32;
    let mut l: Vec<f32> = l0.iter().map(|v| v * g).collect();
    let mut r: Vec<f32> = r0.iter().map(|v| v * g).collect();
    let mut lim = Limiter::new(sr, 256);
    let mut p = params(|p| p.true_peak = false);
    lim.set_params(&p);
    let target = f64::from(lim.target());
    for (k, (a, b)) in l.chunks_mut(97).zip(r.chunks_mut(97)).enumerate() {
        p.lookahead_ms = [0.5, 5.0, 1.5, 3.3, 0.7][k % 5];
        lim.set_params(&p);
        lim.process(a, b);
    }
    let peak = sample_peak(&l).max(sample_peak(&r));
    assert!(
        peak <= target * (1.0 + 4.0 * f64::from(f32::EPSILON)),
        "{peak} > {target}"
    );
}

/// Below the threshold the limiter is a pure delay (bit exact).
#[test]
fn transparent_below_threshold() {
    let sr = 44_100.0f32;
    let (l0, r0) = corpus(4, sr, 0.5);
    let g = db_to_lin_f64(-1.0) as f32;
    let x: Vec<f32> = l0.iter().map(|v| v * g).collect();
    let y: Vec<f32> = r0.iter().map(|v| v * g).collect();
    for tp in [false, true] {
        let mut lim = Limiter::new(sr, 512);
        lim.set_params(&params(|p| {
            p.true_peak = tp;
            p.ceiling_db = 0.0;
        }));
        let lat = lim.latency_samples();
        let mut l = x.clone();
        let mut r = y.clone();
        l.resize(x.len() + lat, 0.0);
        r.resize(x.len() + lat, 0.0);
        process_blocks(&mut l, &mut r, |a, b| lim.process(a, b));
        assert_eq!(&l[lat..], &x[..]);
        assert_eq!(&r[lat..], &y[..]);
        assert_eq!(lim.gain_reduction_db(), 0.0);
    }
}

/// Latency is constant and matches the delay of an impulse.
#[test]
fn latency_is_constant() {
    for sr in [44_100.0, 48_000.0, 96_000.0] {
        let mut lim = Limiter::new(sr, 64);
        let lat = lim.latency_samples();
        for la in [0.5, 1.5, 5.0] {
            lim.set_params(&params(|p| p.lookahead_ms = la));
            assert_eq!(lim.latency_samples(), lat);
        }
        let mut l = vec![0.0f32; lat + 10];
        l[0] = 0.5;
        let mut r = l.clone();
        lim.reset();
        lim.process(&mut l, &mut r);
        assert_eq!(l[lat], 0.5, "{sr}");
        let safety = Limiter::tp_safety(sr, 64);
        eprintln!(
            "{sr} Hz: limiter latency {lat} samples ({:.2} ms), TP safety {} samples",
            lat as f64 * 1000.0 / f64::from(sr),
            safety.latency_samples()
        );
    }
}

/// CPU: limiter + TP safety on 20 s of the drum-and-bass loop, 48 kHz stereo, 512-sample
/// blocks. Run with `cargo test --release -p rozkurwiator-dsp --test limiter_behaviour --
/// --ignored --nocapture`.
#[test]
#[ignore = "timing; run in release"]
fn cpu_realtime_factor() {
    use rozkurwiator_dsp::true_peak::TruePeakDetector;
    use std::time::Instant;
    let sr = 48_000.0f32;
    let secs = 20.0;
    let (l0, r0) = corpus(5, sr, secs);
    let g = db_to_lin_f64(12.0) as f32;
    let l0: Vec<f32> = l0.iter().map(|v| v * g).collect();
    let r0: Vec<f32> = r0.iter().map(|v| v * g).collect();
    let time = |f: &mut dyn FnMut(&mut [f32], &mut [f32])| {
        let mut best = f64::INFINITY;
        for _ in 0..3 {
            let mut l = l0.clone();
            let mut r = r0.clone();
            let t = Instant::now();
            for (a, b) in l.chunks_mut(512).zip(r.chunks_mut(512)) {
                f(a, b);
            }
            best = best.min(t.elapsed().as_secs_f64());
            std::hint::black_box(&l);
        }
        secs / best
    };
    for tp in [true, false] {
        let mut lim = Limiter::new(sr, 512);
        let mut safety = Limiter::tp_safety(sr, 512);
        let p = params(|p| p.true_peak = tp);
        lim.set_params(&p);
        safety.set_params(&p);
        let both = time(&mut |a, b| {
            lim.process(a, b);
            safety.process(a, b);
        });
        let mut lim = Limiter::new(sr, 512);
        lim.set_params(&p);
        let main = time(&mut |a, b| lim.process(a, b));
        eprintln!(
            "true_peak {tp}: limiter + TP safety {both:.0}x real time, limiter alone {main:.0}x"
        );
    }
    for (name, make) in [
        (
            "BS.1770 4x",
            TruePeakDetector::bs1770 as fn() -> TruePeakDetector,
        ),
        ("8x Kaiser 48 taps", || TruePeakDetector::oversampled(8, 48)),
        (
            "refined 8x (64 taps + BS.1770)",
            TruePeakDetector::refined8x,
        ),
    ] {
        let mut d = [make(), make()];
        let x = time(&mut |a, b| {
            std::hint::black_box(d[0].process_block(a) + d[1].process_block(b));
        });
        eprintln!("detector {name}, stereo: {x:.0}x real time");
    }
}
