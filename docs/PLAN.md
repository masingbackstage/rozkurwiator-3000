# Implementation plan

Status: M1 (DSP foundations), 2026-12-21. Source of truth for features: [`design/ui-mockup.html`](../design/ui-mockup.html).

## Goals

- Masters around -4 LUFS integrated at a -0.1 dBTP ceiling that keep punch and high-frequency detail.
- Output never exceeds the ceiling: sample peak exactly, BS.1770 true peak on our synthetic test corpus.
- VST3 and CLAP for Windows and Linux. No macOS, AU or iOS.

## Signal chain

```
in ─► Push ─► SATURATION ─► DETAIL CLIPPER ─► TRIM ─► LIMITER ─► TP SAFETY ─► clamp ─► out trim ─► dither ─► out
 └─ dry path (delayed by total latency, through the equivalent oversampling filter) ─► matched bypass, delta
```

| Stage | Design | Where it's specified |
|---|---|---|
| Oversampling | Linear-phase FIR halfband cascade, 2x per stage, up to 16x. Coefficients designed offline and committed as `const` arrays, one set for the 44.1k family and one for 48k. Nonlinear stages run in residual form (`y = x + ↓(f(x↑) − x↑)`), so clean audio is only delayed. | §1 |
| Saturation | Normalized biased tanh. Drive maps to dB of gain reduction at the ceiling. Even/Odd maps to the bias, where 100% cancels the cubic term. Tilt uses exact reciprocal pre/de-emphasis shelves. Optional M/S with side drive. ADAA1 inside the oversampled loop. | §2 |
| Detail clipper | "Ride-and-reserve": a linear-phase split at 1.2 kHz. Quiet highs ride over the clipper inside a budget `ρ·T`, and the body's threshold is lowered locally by a lookahead envelope of the ride, so the sum stays under the ceiling. SHAPE is a Gaussian-smoothed clip family (hard clip at 100%, erf at 0%) with closed-form antiderivatives for ADAA. SYMMETRY uses separate positive and negative thresholds. | §3 |
| Trim | Additive lookahead correction (0.5 ms) driven by a 4x true-peak detector. It removes the Gibbs overshoot left by decimation. | §3 |
| Limiter | Min-hold over the lookahead, then a 3-box smoothing stack, which guarantees zero sample overshoot. Release runs between hold and smoothing. Auto release uses a dual envelope (fast transient, slow program level). An LF-aware hold bridges bass periods so the gain does not ripple. Gain is applied at base rate, and the detector is 4x true peak per BS.1770 Annex 2. | §4 |
| TP safety | Same limiter with a 0.25 ms lookahead and an 8x detector, then a sample clamp that tests assert never fires. | §4 |
| Dither | TPDF at 24 or 16 bit. 16-bit shaped uses error-feedback FIR (Wannamaker 9-tap F-weighted at 44.1/48k, TPDF only at ≥ 88.2k). The ceiling is lowered by a dither margin of about 0.01 dB. | §5 |
| Metering | BS.1770 K-weighting for any sample rate (libebur128 formulas, f64). Momentary and short-term windows; integrated and LRA use a fixed histogram (10 000 bins of 0.01 LU) that stores both counts and energy, so the audio thread never allocates. True-peak max and PLR. | §6 |

### Latency policy

Latency is constant: the plugin always reports the worst case (16x, 5 ms lookahead, all stages). Changing oversampling, lookahead or switching to 16x for offline render never changes reported latency, because hosts handle latency changes inconsistently. Expected total is about 9–11 ms at 48 kHz. The `LAT` readout in the UI shows this fixed value.

## 1. Oversampling

- Every stage passes 0–20 kHz with ±0.0001 dB ripple and rejects what would alias into it by ≥ 100 dB (`tools/filters/design_halfbands.py`, single-band Parks-McClellan halfband trick). Taps per stage, 2x → 16x: 131/23/15/11 at 44.1k, 75/19/11/11 at 48k. The cascade's measured ripple is at most ±0.00015 dB.
- Round-trip latency, padded to 16x: 73 samples at 44.1k, 44 samples at 48k (measured by impulse, identical for 1x–16x). The padding is an integer delay at the innermost rate, so every factor's round trip is linear phase about the same sample. 88.2k and up reuse the same normalized coefficients.
- `DryEquivalent` is the idle round trip as a base-rate FIR (2·latency + 1 taps per factor, derived from the coefficients). The idle chain nulls against it at -124 to -128 dB (peak error).
- The factor is relative to 48 kHz: at 88.2/96 kHz the effective factor is halved, at 176.4/192 kHz quartered, never below 1x (`Oversampling::effective_factor`).
- Cost at 8x is 82 MAC per sample per channel for the filters up and down at 48k, 122 at 44.1k. Scalar code measures about 220x real time (stereo, 8x, 48k); SIMD later. The nonlinearities cost more than the filters.
- All chains (1–16x) are allocated in `initialize()`. Switching crossfades over 20 ms from a pre-rolled state.
- 16x RENDER: chosen in `initialize()` when `process_mode == Offline`. Best effort, since some hosts don't report offline mode.
- Halfband IIR (allpass) is a possible future low-latency mode. It is not linear phase, so it breaks the delta null and the residual mix.

## 2. Saturation

Implemented in `crates/dsp/src/saturation/` (M2).

- `f(u) = (tanh(g·u + a) − t) / (g·(1 − t²))`, `t = tanh(a)`, `u = x / T`. `f(0) = 0` and `f'(0) = 1`, so small signals pass at unity gain. Evaluated as `φ(g·u)/g` with `φ(v) = tanh v / (1 + t·tanh v)`, the same function without cancellation.
- Drive sets `g` from a target gain reduction at `u = 1` that is linear in dB: `3 dB · drive`, so 0.9 dB at the default 30% and 3 dB at 100%. `g` solves `tanh(g)/g = 10^(−GR/20)` (bisection, only when Drive changes): 0.326, 0.579, 0.766 and 1.160 at 10, 30, 50 and 100%. `g` depends on Drive only. With Even/Odd the positive half-wave compresses more and the negative less: at the defaults -1.41 and -0.37 dB at `|u| = 1`, and at EO 100% with 30% drive -3.2 dB and +2.2 dB.
- Even/Odd: `t = 0.577 · EO`.
- Tilt: first-order shelves centred on 3 kHz (bilinear, prewarped at the centre). Pre-emphasis has gain 1 at DC and `−TILT` at Nyquist; de-emphasis is the same design with `+TILT`, so the two are exact reciprocals. At 6 dB tilt the drive is -0.6 dB at 1 kHz, -3 dB at 3 kHz and -5.6 dB at 10 kHz.
- Residual form: `y = x + mix · De(HP5Hz(↓[f(p↑) − p↑]))`, with `p = Pre(x)`. Dry audio never passes through the oversampling or tilt filters; it is only delayed by the oversampling latency (44 samples at 48k, 73 at 44.1k, the same for every factor). Only `h = f − id` is computed in the oversampled loop (M1 `process_up`/`process_down`). The 5 Hz high-pass is first order and removes the DC from the even harmonics.
- ADAA1 runs in the `v = g·x/T` domain on `ψ(v) = φ(v) − v`, so the residual is `(T/g) · ADAA(ψ)(v)`. Drive and ceiling are only gains around a fixed shape and are interpolated per oversampled sample without touching the ADAA state; only Even/Odd re-bases it. The antiderivative `Ψ(v) = (ln cosh(a + v) − ln cosh a − t·v)/(1 − t²) − v²/2` is computed in `f64` from one `exp_m1` and one `ln_1p`, with an asymptotic form above `|v| = 20`. The midpoint fallback applies when `|Δu| ≤ 10⁻⁴`. The residual lags by half an oversampled sample (1/16 of a base sample at 8x).
- M/S: `m = (L + R)/2`, `s = (L − R)/2`. The side channel uses `g · 10^(SideDrive/20)`, and the residuals are decoded and added to the delayed L/R.
- Smoothing and bypass: parameters are smoothed by 20 ms one-poles updated every 32 samples, while drive, ceiling and mix are interpolated per sample. Turning the module on or off, switching the oversampling factor and toggling M/S fade the residual out and back in over 10 ms. The wet path is reset in between and its first 44 output samples are muted, so the stage handles its own bypass and the engine needs no crossfade for it. When the stage is off (or mix or drive is 0), the output is bit-exact delayed input.
- Measured at 48 kHz with default settings, fixed tones at 5–19 kHz, 6 dB over `T`: worst aliasing -37 dBc at 1x, -67 at 2x, -123.5 at 4x, -123.0 at 8x and -122.8 at 16x. A -40 dBFS 1 kHz sine deviates from the delayed input by -69 dB at the defaults (the 2nd harmonic from EO 20%), and by -99 dB at EO 0. Scalar `f64` code runs at 55x real time at 8x (stereo, Ryzen 7 5700X), 29x at 16x and 368x at 1x. The transcendental functions dominate, so they are the first SIMD target.
- Gain staging at -4 LUFS: saturation takes 1–2 dB, the clipper 3–6 dB and the limiter at most 1–2 dB.

## 3. Detail clipper

Per channel, base rate, `T = ceiling`:

```
L = LP_fir(x, 1.2 kHz, linear phase), xd = delay(x), H = xd − L
ride = r · tanh(H / r),   r = ρ(DETAIL) · T,  ρ = 0.30 · DETAIL (tune 0.20–0.35)
b = xd − ride
env± = hold+box lookahead envelope of ±ride (W = 1 ms, env ≥ ride by construction)
c± = clamp(min(T − 1.06·env±, c±_sym), 0.25T, T)
e = HP5Hz(↓[ c·gsc(b↑ / c) − b↑ ])     (ADAA1 inside the oversampled loop)
y1 = x_aligned + e  ─► trim ─► limiter
```

- DETAIL 0% is exactly an ordinary clipper.
- SHAPE: `f_σ(u) = F_σ(κu)`, a hard clip convolved with a Gaussian of width σ, normalized to unit slope. σ comes from SHAPE through a measured table (100% → 0, 75% → 0.221, 0% → 0.977). Runtime uses 4096-point lookup tables for f, F1 and F2, rebuilt off the audio thread and crossfaded when SHAPE changes.
- SYMMETRY: `c+ = T·10^(−6·max(a,0)/20)`, `c− = T·10^(−6·max(−a,0)/20)`. DC is removed from the error signal only.
- Prototype results on synthetic signals (53 Hz at +6 dB over T plus 5 kHz at -20 dB, hard shape): the 5 kHz tone inside clipped regions is at -33 dB with DETAIL 0% and -0.23 dB with DETAIL 100%. Sidebands drop from +2.8 dBc to -38 dBc. Peak stays ≤ T.
- Latency about 4.3 ms at 48k for the clipper and trim.
- Fallback if the split causes audible crossover artifacts: band-weighted iterated error projection (4 linear-phase bands, error weights from band envelopes, 2–3 passes). About 3x the CPU and 6–10 ms of latency.

## 4. Limiter and true peak

- Target `T = ceiling − dither margin`, minus a further 0.03 dB in TP mode.
- Detector per channel: max of the sample and the four BS.1770 Annex 2 interpolated phases (the 48-tap filter puts them at 1/8, 3/8, 5/8 and 7/8 of the interval), extended by one sample to cover both sides of each inter-sample interval. Its filter reads steady tones high: 0.05 dB at fs/4, 0.2 dB somewhere on a 20 Hz–20 kHz sweep. The ceiling target has to allow for that.
- TP safety's 8x detector (`TruePeakDetector::oversampled(8, 48)`, Kaiser sinc) costs 336 MAC per sample per channel and runs about 75x real time in scalar code, so it needs SIMD in M4.
- Link: `G_c = λ·min_k(G_k) + (1 − λ)·G_c` in dB. Safe for any λ.
- Lookahead is fixed internally at 5 ms. The user's lookahead moves a pre-delay tap, crossfaded over 5 ms.
- Auto release: `G = min(h, max(F, S))`. F has instant attack and a fast release (`clamp(τ/4, 5, 60) ms`). S has an 80 ms attack and a `min(4τ, 2 s)` release.
- LF hold: track the interval between new gain-reduction onsets. Below 30 ms, hold gain for `1.25 · interval` (capped at 25 ms). This stops the gain from rippling on bass, which would otherwise add odd harmonics.
- The limiter runs at base rate, never inside an oversampled block, so no filter after it can bring back overshoot.

## 5. Dither

- TPDF: two uniform ±½ LSB variables, independent per channel, fixed seed so renders repeat.
- Shaped (16-bit, 44.1/48k): `v = x − Σ c_k·e[n−k]`, `y = round(v + d)`, `e = y − v`. Coefficients to be checked against SoX `dither.c` before use.
- Dither is off in bypass and delta.

## 6. Metering, Learn, bypass and delta

- Meter values cross to the GUI as `AtomicF32` (max since last read). History frames go through an `rtrb` ring (about every 256 samples). Scope snapshots use `triple_buffer`. The transfer curve is computed in the GUI from parameters with the same `dsp` functions.
- Learn: capture 6 s of input, then a background task bisects Push (0–24 dB, about 8 steps) on a clone of the DSP chain until integrated loudness is within 0.1 LU of the target. The result is set through the GUI context, so undo and automation see it.
- Matched bypass: loudness match from K-weighted energy over about 10 s (ratio of sums, gated below -50 LUFS), smoothed 1.5 s, 10 ms crossfade. The wet chain keeps running.
- Delta: `wet_before_trim − Push · dry_eq`. `dry_eq` passes through the equivalent filter of the oversampling pair, so delta nulls exactly when nothing is processed.

## 7. Software

### Framework

- [nice-plug](https://codeberg.org/RustAudio/nice-plug) 0.4.2 from crates.io, the maintained fork of nih-plug. nih-plug has been in maintenance mode since May 2026. nice-plug uses the MIT-licensed `vst3` bindings, so GPL is no longer forced on VST3 builds.
- Features: `vst3`, `editor`, `assert_process_allocs`, `unsafe_flush_denormals`.
- GUI: `nice-plug-egui` 0.6 with egui 0.37 pinned. The pixel-art look is drawn into small RGBA buffers at art resolution and shown as nearest-neighbour textures. Text uses Silkscreen at multiples of 8 px. A software-rendered GUI is the fallback if text isn't crisp.
- Toolchain pinned to 1.98.0 with `rust-toolchain.toml`. A weekly CI job builds on current stable.
- Risk: nice-plug's maintainer announced on 2026-12-18 that they are looking for a successor. All framework code stays in the `plugin` and `ui` crates so a move stays cheap.

### Workspace

```
crates/dsp      rozkurwiator-dsp   pure DSP, no framework deps; allocates only in prepare()
crates/ui       rozkurwiator-ui    egui widgets, pixel buffers, hint line, undo history, presets
crates/plugin   rozkurwiator       nice-plug glue, params, persisted state, telemetry, CLAP/VST3 export
crates/cli      rozkurwiator-cli   `rk3k process|analyze|gen|bench` on WAV files (hound, clap); `ebur128` is a test reference in `dsp`
xtask                              nice_plug_xtask bundling
tools/filters                      offline filter design scripts and generated coefficients
```

### Plugin details

- Parameter IDs are stable forever (`#[id = "push"]` and so on).
- Host bypass is a separate parameter from Matched Bypass.
- `#[persist]` holds A/B slots, target, zoom, window size and last preset name. The audio thread never locks these.
- User presets are JSON files in the user data dir (`directories` crate), loaded with `ParamSetter` gestures. Factory presets are compiled in.
- Undo/redo lives in the GUI: begin/end gestures record `{id, before, after}`, merging consecutive tweaks. Preset loads and A/B switches record one snapshot.
- Real-time safety: `assert_no_alloc` in debug builds and in `dsp` tests; denormal guards in feedback paths; f32 audio path, f64 for loudness sums, K-weighting and slow envelopes; SIMD through the `wide` crate with runtime AVX2 dispatch.

### CI

- `ci.yml` (Ubuntu 22.04 and Windows): fmt, clippy `-D warnings`, tests, `cargo deny`, bundle, `clap-validator`, `pluginval` 1.0.4 (strictness 8, under xvfb on Linux), artifact upload.
- `release.yml` on `v*` tags: zipped VST3 and CLAP per OS with licence notices, attached to a GitHub release.
- Local Windows builds from Linux with `cargo-xwin` (untested with the xtask).

## Tests

| Area | Test | Pass |
|---|---|---|
| Ceiling | Synthetic corpus generated by `rk3k` (fs/4 sines at 45°, sweeps, squares, kick plus 40 Hz bass, noise, drum-and-bass loops), plus any WAVs in the untracked `corpus/user/` folder pushed 0–24 dB, every sample rate × OS × lookahead × link × ceiling × dither | Sample peak ≤ ceiling exactly. BS.1770 TP (ours and `ebur128`) ≤ ceiling. Safety clamp counter = 0. |
| Detail | 53 Hz at +6 dB over T plus 5 kHz at -20 dB, lock-in measured inside clipped regions | DETAIL 100% keeps the tone within 1 dB, sidebands ≤ -35 dBc. DETAIL 0% matches a reference hard clipper to -100 dB. |
| Aliasing | Log sweep and fixed tones at +6 dB, every OS and SHAPE | ≤ -90 dB at 8x for SHAPE ≤ 75%, ≤ -70 dB for hard clip |
| Transparency | Signal 1 dB below threshold | Output equals delayed input to -120 dB |
| Punch | Transient-to-sustain ratio on aligned kicks and snares at matched LUFS | Drop under 1 dB at 2 dB average limiter GR |
| Pumping and LF distortion | 30/40/60 Hz sines at 1–3 dB GR, pad plus kick envelope modulation, SMPTE IMD | Bass THD below -60 dB with LF hold |
| Loudness meter | EBU Tech 3341 test set, random signals against the `ebur128` crate at every sample rate | Within ±0.1 LU (EBU) and 0.01 LU (crate) |
| Oversampling | Measured response, idle-chain null against the dry equivalent filter, latency by impulse | Null below -120 dB, identical latency for every factor |
| Dither | PSD of quantized silence and a -100 dBFS sine against theory | Within 0.5 dB, no harmonics |
| Listening | Blind, loudness-matched comparison against Flatline 3 and Saturate on the same mixes | Done by ear, with the friend |

## Milestones

| | Milestone | Done when |
|---|---|---|
| M0 | Scaffolding: workspace, toolchain, licence, CI, passthrough plugin with every parameter and persisted state | Plugin loads in Reaper and Bitwig on Linux and Windows, validators pass |
| M1 | DSP foundations: oversampling cascade and filter design script, loudness and true-peak meters, CLI `analyze` and `process`, synthetic test corpus generator | Meter conformance and oversampling tests pass |
| M2 | Saturation | Transparency and aliasing tests pass |
| M3 | Detail clipper and trim | Detail, ceiling and aliasing tests pass |
| M4 | Limiter, TP safety, dither | Ceiling, punch, pumping and dither tests pass on the corpus |
| M5 | Plugin integration: smoothing, constant latency, 16x render, matched bypass, delta, Learn, A/B, presets, undo/redo | Full chain in a DAW reaches -4 LUFS on test mixes |
| M6 | GUI: pixel-art widgets, history, scope, curve, meters, hint line, resize | Matches the mockup, 60 fps, no audio-thread locks |
| M7 | Tuning and release: ρ, release constants, defaults, listening tests, v0.1.0 | Friend signs off on the sound |

M1 to M4 are separate modules in `dsp` and can be built in parallel once M0 exists.

## Decisions

Settled on 2026-12-21.

1. **Licence.** GPL-3.0-or-later. Full text in `LICENSE`, every crate declares `license = "GPL-3.0-or-later"`, third-party notices in `THIRD_PARTY_NOTICES.md`, and `deny.toml` only allows GPL-3.0-compatible dependency licences.
2. **Matched bypass at -4 LUFS.** The wet signal is turned down to the dry level while comparing. The dry signal is never boosted, so the monitoring path cannot clip.
3. **Oversampling at high sample rates.** The factor is relative to 48 kHz. At 88.2/96 kHz the effective factor is halved and at 176.4/192 kHz quartered, with a minimum of 1x. "8x" at 96 kHz runs 4x (384 kHz internal).
4. **Latency.** Constant padded latency of about 10 ms at 48k is accepted.
5. **Test material.** No real mixes are available. The test corpus is synthetic and generated by the CLI (M1). Users can drop their own WAVs into an untracked folder (`corpus/user/`) to include them in local runs.
