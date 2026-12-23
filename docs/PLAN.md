# Implementation plan

Status: M5 (plugin integration) done, 2026-12-21; M6 (editor) in progress; M7 technical tuning (CPU, auto release, aliasing) done, listening tests open. Source of truth for features: [`design/ui-mockup.html`](../design/ui-mockup.html).

## Goals

- Masters around -4 LUFS integrated at a -0.1 dBTP ceiling that keep punch and high-frequency detail.
- Output never exceeds the ceiling: sample peak exactly, BS.1770 true peak on our synthetic test corpus.
- VST3 and CLAP for Windows and Linux. No macOS, AU or iOS.

## Signal chain

```
in ─► ×Push/C ─► SATURATION ─► ATTACK ─► DETAIL CLIPPER ─► TRIM ─► LIMITER ─► TP SAFETY ─► ×C ─► clamp ─► out trim ─► dither ─► out
                           └─ SAT tap                          └─ CLIP tap  └─ delta tap (before the backstops, #8)
 └─ dry path (delayed by the total latency) ─► host bypass, COMPARE, delta
```

The ceiling `C` is applied as a gain pair (M5): every stage is scale-invariant in its threshold, so all of them run at an internal ceiling of 0 dBFS; the input is scaled by `Push/C` and the output by `C` delayed by the total latency. Push, `C` and out trim are smoothed per sample (20 ms one-pole); the stages smooth their own controls. A ceiling move therefore never changes a threshold inside the chain and cannot overshoot. BALANCE (#15, #29) shares the gain reduction between clipper and limiter: the clipper's threshold sits `o = (1 − BALANCE)·min(Push, 6 dB)` above the internal ceiling (smoothed like Push; the clipper runs in 32-sample pieces while it glides) and the limiter brings the rest down, so both work harder as Push rises. The dry path is a plain delay: every stage runs in residual form and passes a signal it does not touch unchanged, so the idle chain is a pure delay (bit-identical with saturation off and SHAPE 100%; at SHAPE < 100% the soft knee is never exactly linear, about -114 to -120 dB at -20 dBFS).

| Stage | Design | Where it's specified |
|---|---|---|
| Oversampling | Linear-phase FIR halfband cascade, 2x per stage, up to 16x. Coefficients designed offline and committed as `const` arrays, one set for the 44.1k family and one for 48k. Nonlinear stages run in residual form (`y = x + ↓(f(x↑) − x↑)`), so clean audio is only delayed. | §1 |
| Saturation | Normalized biased tanh, tape-style. Drive is calibrated by THD at the level the signal reaches after Push (10% at 100%, a sine 12 dB over the ceiling; the knob's redline marks the old 3% maximum, #30, #31). Odd/Even sets the ratio of the 2nd to the 3rd harmonic at that THD: odd only at 0%, equal at 50%, even only at 100% (#32); the default 96.86% keeps the 2nd well above the 3rd. Fixed 2 dB reciprocal pre/de-emphasis shelves (TILT, M/S and side drive were removed, #33). FREQ keeps the lows out of the curve (#34). ADAA1 inside the oversampled loop. | §2 |
| ATTACK | Slow, linked gain ride in front of the clipper, both clip modes. Turns down what follows a clipped hit for a moment, so hits keep more punch. No latency; the signal is never filtered. OFF by default. | §3b |
| Detail clipper | Default CLIP mode ("transparent clip", the experimental alternative, is in §3a): "Ride-and-reserve": a linear-phase split at 1.2 kHz. Quiet highs ride over the clipper inside a budget `ρ·T`, and the body's threshold is lowered locally by a lookahead envelope of the ride, so the sum stays under the ceiling. SHAPE is a Gaussian-smoothed clip family (hard clip at 100%, erf at 0%) with closed-form antiderivatives for ADAA. SYMMETRY uses separate positive and negative thresholds. | §3 |
| Trim | Additive lookahead correction (0.5 ms) driven by a 4x true-peak detector. It removes the Gibbs overshoot left by decimation. | §3 |
| Limiter | Min-hold over the lookahead, then a 3-box smoothing stack, which guarantees zero sample overshoot. Release runs between hold and smoothing. Auto release follows the depth-weighted gain-reduction density: 30 ms after hits and under light limiting, up to 600 ms under deep sustained limiting, independent of the RELEASE knob (locked while AUTO is on). An LF-aware hold bridges bass periods so the gain does not ripple. Gain is applied at base rate. The true-peak detector is 8x with parabolic refinement plus the BS.1770 Annex 2 phases. | §4 |
| TP safety | Same limiter with a 0.25 ms lookahead and the same refined 8x detector, then a sample clamp that tests assert never fires. | §4 |
| Dither | TPDF at 24 or 16 bit. 16-bit shaped uses error-feedback FIR (Wannamaker 9-tap F-weighted at 44.1/48k, TPDF at other rates). The ceiling is lowered by a dither margin of about 0.01 dB. | §5 |
| Metering | BS.1770 K-weighting for any sample rate (libebur128 formulas, f64). Momentary and short-term windows; integrated and LRA use a fixed histogram (10 000 bins of 0.01 LU) that stores both counts and energy, so the audio thread never allocates. True-peak max and PLR. | §6 |

### Latency policy

Latency is constant: the plugin always reports the worst case (16x, 5 ms lookahead, all stages). Changing oversampling, lookahead or switching to 16x for offline render never changes reported latency, because hosts handle latency changes inconsistently. Each stage keeps its full latency when switched off (diagnostic switches only, see decision 6), so no extra padding is needed. The plugin sets the value once in `activate`; the `LAT` readout in the UI shows it. Measured (impulse test at every OS setting, module switch, lookahead and offline mode):

| Rate | Saturation | Clipper + trim | Limiter | TP safety | Total |
|---|---|---|---|---|---|
| 44.1 kHz | 73 | 232 | 252 | 42 | 599 (13.58 ms) |
| 48 kHz | 44 | 217 | 271 | 43 | 575 (11.98 ms) |
| 88.2 kHz | 73 | 386 | 472 | 53 | 984 (11.16 ms) |
| 96 kHz | 44 | 385 | 511 | 55 | 995 (10.36 ms) |
| 176.4 kHz | 73 | 695 | 913 | 75 | 1756 (9.95 ms) |
| 192 kHz | 44 | 721 | 991 | 79 | 1835 (9.56 ms) |

## 1. Oversampling

- Every stage passes 0–20 kHz with ±0.0001 dB ripple and rejects what would alias into it by ≥ 100 dB (`tools/filters/design_halfbands.py`, single-band Parks-McClellan halfband trick). Taps per stage, 2x → 16x: 131/23/15/11 at 44.1k, 75/19/11/11 at 48k. The cascade's measured ripple is at most ±0.00015 dB.
- Round-trip latency, padded to 16x: 73 samples at 44.1k, 44 samples at 48k (measured by impulse, identical for 1x–16x). The padding is an integer delay at the innermost rate, so every factor's round trip is linear phase about the same sample. 88.2k and up reuse the same normalized coefficients.
- `DryEquivalent` is the idle round trip as a base-rate FIR (2·latency + 1 taps per factor, derived from the coefficients). The idle chain nulls against it at -124 to -128 dB (peak error).
- The factor is relative to 48 kHz: at 88.2/96 kHz the effective factor is halved, at 176.4/192 kHz quartered, never below 1x (`Oversampling::effective_factor`).
- Cost at 8x is 82 MAC per sample per channel for the filters up and down at 48k, 122 at 44.1k. Up+down at 8x runs 624x real time (stereo, 48k; AVX2 over 8 outputs per pass, M7) against 225x scalar. The nonlinearities cost more than the filters.
- All chains (1–16x) are allocated in `initialize()`. On a switch the clipper runs the old and the new factor side by side and crossfades (#42, §3); the saturation fades its residual out and back in (§2).
- 16x RENDER: chosen in `initialize()` when `process_mode == Offline`. Best effort, since some hosts don't report offline mode.
- Halfband IIR (allpass) is a possible future low-latency mode. It is not linear phase, so it breaks the delta null and the residual mix.

## 2. Saturation

Implemented in `crates/dsp/src/saturation/` (M2).

- `f(u) = (tanh(g·u + a) − t) / (g·(1 − t²))`, `t = tanh(a)`, `u = x / T`. `f(0) = 0` and `f'(0) = 1`, so small signals pass at unity gain. Evaluated as `φ(g·u)/g` with `φ(v) = tanh v / (1 + t·tanh v)`, the same function without cancellation.
- Drive (#16, tape-style). Saturation sits after Push, so at Push +14 dB (the default until #55) the peaks of dense material reach `u ≈ 3–5`, far above the ceiling. Drive is therefore calibrated at that level: a sine peaking at `u = 4` (a −2 dBFS sine at Push +14 dB) gets a nominal THD of `10% · drive^1.5`, i.e. 0.32 / 1.6 / 3.5 / 10% at 10 / 30 / 50 / 100%, about 10 dB of THD per doubling of the knob. Until #30/#31 the maximum was 3%, the distortion that defines a tape's maximum output level; users found the whole knob too subtle. That old maximum now sits at 44.8% (`REDLINE_DRIVE`) and is where the knob's redline starts: above it the sound is strongly coloured. The default stays 30%, now 3.3x as much THD. Presets and project state saved with the old range are converted (`legacy_drive`) and keep their sound; Drive automation in old projects is not and gets stronger. Nominal THD is the low-order estimate from the Taylor series `f(u) = u − t·g·u² − (1/3 − t²)·g²·u³ + …` (`H2/H1 = t·g·A/2`, `H3/H1 = (1/3 − t²)·(g·A)²/4`), solved in closed form, so `g` depends on Drive and Odd/Even and the same Drive gives the same THD at every Odd/Even. Drive 0% is `g = 0`, the identity; `MIN_G = 10⁻⁶` (residual about -125 dB at `u = 1`), so every drive from about 0.1% up is active. At such small `g` the antiderivative `Ψ(v) = k·L(v) − v²/2` cancels (both terms are about `v²/2`), and the ADAA quotient divides that error by steps down to `ADAA_EPS·g`; below `|v| = 0.01` `Ψ` is therefore taken from its Taylor series (`v³` to `v¹¹`), which keeps the anti-aliased residual within -190 dB of exact at every drive. Drive and Odd/Even automation is smoothed as nominal THD and Odd/Even, with `g` and `t` solved from both once per sub-block, so the THD stays at the Drive's value while Odd/Even moves. Before #16, Drive was "3 dB · drive of gain reduction at `u = 1`" (`g` = 0.58 at 30%), which at `u ≈ 3–5` meant heavy odd distortion; the useful range was the bottom 10% of the knob.
- Odd/Even (#32): the knob turns the distortion between the two harmonics at a constant nominal THD (measured: within 2.5 dB of nominal over the whole knob at every Drive; lowest at ODD and full Drive). With `φ = EO · 90°`, `H2/H1 = THD·sin φ` and `H3/H1 = THD·cos φ` at the calibration level `u = 4`, so `H2/H3 = tan φ` at every Drive. In closed form (`curve::solve`): `x² = 12·THD·(cos φ + THD·sin² φ)`, `g = x/4`, `t = 2·THD·sin φ/x`. At high Drive the 5th-order term also adds to the 3rd harmonic; going `4·THD³` rad past 90° at 100% cancels it.
  - Measured through the stage at `u = 4`, 8x. H2 − H3 at 10 / 30 / 50 / 70 / 90%: −16.5 / −6.3 / −0.4 / +5.5 / +15.8 dB at Drive 30%, −17.5 / −7.3 / −1.3 / +4.7 / +15.1 dB at Drive 100%. At 0% no H2 (below −200 dBc). At 100% the 3rd is 121 / 105 / 84 / 66 dB below the 2nd at Drive 30 / 45 / 70 / 100% (48 dB at Drive 100% before). The static THD keeps its calibration: 7.8 / 7.9 / 9.6% at Drive 100% for Odd/Even 0 / 50 / 100%.
  - The ratio holds at the calibration level only (#59). The 3rd harmonic grows with the square of the level and the 2nd linearly, so below `u = 4` the 2nd leads more. At 50%, 8x, H2 − H3 at `u` = 1 / 2 / 4: +11.8 / +5.8 / −0.4 dB at Drive 30% (H2 / H3 at `u = 1`: −50.6 / −62.4 dBc), +11.8 / +5.5 / −1.3 dB at Drive 100% (−35.0 / −46.8 dBc); test `even_odd_ratio_depends_on_level`. The ends hold at every level. The hint says so instead of the scale moving with the level: a level-dependent scale would change the sound of every saved setting.
  - Before, `t = 0.577 · EO` at every Drive. At the small `g` of the Drive range the quadratic term won almost everywhere, so the two harmonics were equal at about 11% of the knob at Drive 30% and 26% at Drive 100%, and most of the travel only changed how far the 2nd led. The old default 50% is 96.86% now.
  - `t` now moves with Drive too, which changes the shape of the curve. In a sub-block where it moves, the old and the new shape both run and the output crossfades. The largest corner in the residual is at least 60 dB below that of a hard switch for Drive and Odd/Even moves. The stage runs at 57x real time at 8x while Drive or Odd/Even moves, 110x otherwise.
  - The clipper adds odd harmonics of its own after the saturation, so the output of the whole chain is never even only. DELTA SOLO SAT plays only what the saturation adds.
- Harmonics through the stage (8x, default Odd/Even), 1 kHz sine at −14 / −6 / 0 dBFS with Push +14 dB (`u` = 1 / 2.5 / 5), THD (H2 / H3 in dBc):

  | Drive | u = 1 | u = 2.5 | u = 5 |
  |---|---|---|---|
  | 0% | 0 (identity) | 0 | 0 |
  | 10% | 0.081% (−62 / −100) | 0.20% (−54 / −84) | 0.41% (−48 / −72) |
  | 30% | 0.42% (−48 / −86) | 1.06% (−40 / −70) | 2.1% (−34 / −58) |
  | 44.8% (redline) | 0.77% (−42 / −80) | 1.9% (−34 / −64) | 3.8% (−28 / −52) |
  | 50% | 0.90% (−41 / −79) | 2.3% (−33 / −63) | 4.5% (−27 / −51) |
  | 100% | 2.6% (−32 / −71) | 6.3% (−24 / −54) | 11.8% (−19 / −42) |

- Emphasis: fixed 2 dB first-order shelves centred on 3 kHz (bilinear, prewarped at the centre). Pre-emphasis has gain 1 at DC and −2 dB at Nyquist; de-emphasis is its exact reciprocal, so the highs are driven slightly less and come back at the same level. The TILT knob that set this amount was removed in #33.
- FREQ (#34, `sat_freq`): a 12 dB/oct Butterworth high-pass (trapezoidal state-variable filter, base rate, `f64`) on the saturation's input only: `y = x + mix · residual(HP(x))`. The dry signal is never filtered, so there are no bands to recombine and no phase shift or dip in it; the filter's phase affects only the added harmonics, which is why minimum phase (no latency, no pre-ringing) is enough. OFF at the bottom of the knob (default; bit-identical to the chain without FREQ on the whole corpus, checked against the build before it), then logarithmic from 20 Hz to 2 kHz. The host value is in octaves above 20 Hz, because the framework has no logarithmic range; presets, the CLI (`--sat-freq`) and every display use Hz. Switching on or off crossfades the curve's input over 10 ms; the cutoff glides logarithmically with the 20 ms smoothing, per sample. Latency does not change.
  - Measured at 200 Hz, Drive 50%, `u = 4`: a 50 Hz tone gets 48 dB less H2 and 72 dB less H3 than at OFF; a 2 kHz tone changes by less than 0.01 dB. Drive 0% and MIX 0% stay bit-exact delayed input at every FREQ. Automation: the largest corner in the residual is 54 dB or more below that of a hard switch.
  - CPU of the stage, 48 kHz stereo: OFF 110x real time at 8x, as before; on, 101x (one branch per 32 samples when OFF).
  - The CURVE tab draws the curve above FREQ.
- Residual form: `y = x + mix · De(HP5Hz(↓[f(p↑) − p↑]))`, with `p = Pre(x)`. Dry audio never passes through the oversampling or emphasis filters; it is only delayed by the oversampling latency (44 samples at 48k, 73 at 44.1k, the same for every factor). Only `h = f − id` is computed in the oversampled loop (M1 `process_up`/`process_down`). The 5 Hz high-pass is first order and removes the DC from the even harmonics.
- ADAA1 runs in the `v = g·x/T` domain on `ψ(v) = φ(v) − v`, so the residual is `(T/g) · ADAA(ψ)(v)`. Drive and ceiling are only gains around a fixed shape and are interpolated per oversampled sample without touching the ADAA state; only a new bias `t` (Drive or Odd/Even moving) re-bases it. The antiderivative `Ψ(v) = (ln cosh(a + v) − ln cosh a − t·v)/(1 − t²) − v²/2` is computed in `f64` from one `exp_m1` and one `ln_1p`, with an asymptotic form above `|v| = 20`. The midpoint fallback applies when `|Δu| ≤ 10⁻⁴`. The residual lags by half an oversampled sample (1/16 of a base sample at 8x).
- Smoothing and bypass: parameters are smoothed by 20 ms one-poles updated every 32 samples, while drive, ceiling and mix are interpolated per sample. Turning the module on or off and switching the oversampling factor fade the residual out and back in over 10 ms. The wet path is reset in between and its first 44 output samples are muted, so the stage handles its own bypass and the engine needs no crossfade for it. When the stage is off (or mix or drive is 0), the output is bit-exact delayed input.
- Measured at 48 kHz with default settings, fixed tones at 5–19 kHz, 6 dB over `T`: worst aliasing -58 dBc at 1x, -147.9 at 2x, -145 at 4x, -144 at 8x and -144 at 16x. A -40 dBFS 1 kHz sine deviates from the delayed input by -87.4 dB at the defaults (the 2nd harmonic), by -128.6 dB at EO 0 and by -71.7 dB at drive 100%, EO 100%. M7: `exp_m1`/`ln_1p` are our own (≤ 2 ulp, scalar and AVX2 bit-identical) and the ADAA runs four lanes at a time: 474x / 277x / 168x / 86x / 49x real time at 1x / 2x / 4x / 8x / 16x (stereo, Ryzen 7 5700X; scalar `libm` was 334x / 140x / 81x / 45x / 24x).
- Gain staging at -4 LUFS: saturation colours but takes almost no level (its curve is within about 1% of the identity at `u = 4` at the default drive); the clipper does the peak reduction and the limiter at most 1–2 dB. With the old Drive the saturation took 1–2 dB; now the clipper's peak GR on the corpus is higher (Default + Learn to −4 LUFS at BALANCE 93%: drum loop 16.0 dB peak instead of 7.2, kick + bass 11.6 instead of 4.8, pink noise 7.9 instead of 4.3) and Learn lands within ±1.1 dB of the old Push. The old Drive 30% was a soft limiter taking about 7 dB off peaks at `u = 4` (over 10% THD); the new Drive is a colour control and does not take peak reduction off the clipper. At Odd/Even above 0 it even adds a little: the even-harmonic curve compresses the positive half-wave and slightly expands the negative one (`f(u) ≈ u − t·g·u²`), so negative peaks rise by about 0.2 dB on kick + bass at Drive 100%, and the clipper's peak GR there is 11.9 dB instead of 11.6 at the default Drive. BALANCE (#15) does not move it much either: Learn answers a higher clipper threshold with more Push, so at BALANCE 93% / 85% kick + bass peaks at 11.6 / 11.6 dB of clipper GR (5.3 / 5.4 dB mean; before #16 4.8 / 3.8 dB peak). The total peak reduction is unchanged; it moved from the tanh stage to the clipper, so whether it is audible is the clipper's question (#13), e.g. its default SHAPE. (The numbers in this item were measured with the #16 range, before #30/#31.)

## 3. Detail clipper

Per channel, `T = ceiling`. Code: `crates/dsp/src/clipper.rs` and `clipper/`.

```
L = LP_fir(x, 1.2 kHz, linear phase), xd = delay(x), H = xd − L           (base rate)
ride = r · tanh(H / r),   r = ρ · T,   ρ = 0.30 · DETAIL                   ┐
b = xd − ride                                                             │
env± = hold+box lookahead envelope of ±ride (W = 1 ms, env ≥ ride)        │ oversampled
c± = clamp(min(T − 1.06·env±, c±_sym), 0.25T, T)                          │
e = c·g(b / c),  g = f − identity       (ADAA1, two outputs averaged)     ┘
y1 = x_aligned + ↓e − DC(↓e)  ─► trim ─► limiter
```

- Split: Kaiser-windowed sinc (β = 6, about 63 dB stopband, ±480 Hz transition), 2 ms half-length, so 193 taps at 48k and 177 at 44.1k. `H = xd − L` is exactly complementary.
- `xd` and `H` are upsampled by two oversamplers. Ride, envelope and clip run at the oversampled rate; only the error `e` is decimated, so clean audio is only delayed. Where the body is not clipped the output equals the delayed input exactly (measured -200 dB, i.e. bit-exact, at 1 dB below T for every factor and DETAIL).
- The envelope runs at the oversampled rate (hold `W+1`, box `W−1` samples), so it covers the ride at every oversampled sample. Ride, body and thresholds share one 1 ms delay.
- ADAA1 in residual form lags half a sample, which leaves `½·Δx` unclipped (+1.5 dB peaks on a clipped 7 kHz tone at 8x). Ride and clip therefore average two consecutive ADAA1 outputs. That is zero phase and leaves `¼·Δ²x`, which the trim removes. A first-order consistency term that also cancels `¼·Δ²x` was tried and dropped: it cost 3–10 dB of aliasing.
- The ride's `ln cosh` and `tanh` come from a 4097-point Hermite table (accurate to 1e-11). It was the largest cost at 8x.
- DETAIL 0% is an ordinary clipper: it matches an independent oversampled ADAA1 hard clipper to -129…-133 dB at 1x–16x.
- SHAPE: `f_σ(u) = F_σ(κu)`, a hard clip convolved with a Gaussian of width σ, `κ = 1/erf(1/(σ√2))` (unit slope at 0). σ comes from `tools/clipper/shape_sigma.py`, which moves the knee (first 0.1 dB of gain reduction) linearly from -13.4 dB re T at 0% to the hard clip at 100%: 0% → 0.9815 (κ 1.446), 25% → 0.414, 50% → 0.318, 75% → 0.222 (κ 1.000007), 90% → 0.129, 100% → 0. The script writes the 101-entry table to `clipper/sigma_table.rs`; `--check` verifies it. The residual `g` and its antiderivative come from 4097-point cubic Hermite tables (closed forms via erfc, errors below 1e-9 and 1e-12). σ below 1e-3 uses the closed-form hard clip.
- `ShapeTables` are built with `ShapeTables::new(σ)` (allocates) and swapped in with `install_shape_tables`, which returns the old set for dropping off the audio thread. The error crossfades between the two slots over 10 ms. In the plugin (M5) the tables are external: `Engine::shape_request` reports the σ SHAPE needs, the audio thread posts a background task that builds the tables and returns them through an `rtrb` ring, the audio thread installs them and pushes the old set into a second ring that the background thread drains and drops. `activate` builds the tables for the current SHAPE directly. Offline users (CLI, Learn) leave this off and `set_params` rebuilds the spare slot in place (no allocation) when σ moves by more than 0.005.
- On/off (M5): the clip error and the trim's correction fade over 10 ms. When it turns on, the oversampled path restarts and stays muted until its start-up transient has passed (twice the round-trip latency + envelope + 4 samples). The dry path never stops, so the switch is click-free.
- Oversampling switch (#42): each channel has two oversampled paths. A change restarts the spare one at the new factor, runs both until its transient has passed (140 samples at 48k), then crossfades the two errors over 10 ms. Split, dry delay and trim are shared and never stop. The mix of two clipped signals stays clipped, so the limiter does not see the switch. Both paths run for about 13 ms (twice the clipper's CPU); outside a switch the cost is unchanged. A further change waits for the running one. Measured with a 200 Hz sine, 8x/4x/2x/1x pairs, saturation off and at 30%: limiter GR stays within 0.01 dB of its steady 1.0 dB at Push +14 and +24 dB (before: 14.0 and 24.0 dB peak, level down by 11.5 and 21 dB), no kink larger than in the steady state (`oversampling_switch_does_not_dip`).
- SYMMETRY: `c+ = T·10^(−6·max(a,0)/20)`, `c− = T·10^(−6·max(−a,0)/20)`. The curve is `c+·f(b/c+)` for `b ≥ 0` and `c−·f(b/c−)` below. DC is removed from the error signal only, and only while SYMMETRY ≠ 0 (#21): the DC estimate is the error through two one-pole low-passes at 0.5 Hz, faded in/out over 50 ms. Symmetric clipping is not high-passed at all, so clipped bass keeps flat tops (plateau flat to 0.003 dB at 30–100 Hz, +12 dB, 8x); the former 5 Hz high-pass tilted them by about 1 dB. Asymmetric DC after 2 s: −63 to −66 dBFS (SYMMETRY ±50%, 60 Hz, +12 dB).
- Trim: two lookahead envelopes per polarity (0.5 ms; plateau over the two intervals touching the sample plus one on each side) follow the 4x BS.1770 detector's excess and peak. The detector reports each interval's largest positive and largest negative interpolated value separately, because the reconstruction can cross zero between two samples of one sign. Across a sign change the larger one counts for both polarities. The trim subtracts the excess as a smooth shift. Where both polarities exceed T in one window, or the shift would push the other polarity over, a gain takes out the rest. The excess is divided by the smallest DC gain of the detector's phases (0.973), because a shift moves each phase reading by its DC gain. Sample peaks never exceed T (`T − 0.0001 dB`). Between samples, up to 0.025 dB of overshoot is left alone (`INTERP_TOLERANCE_DB`, #20); above that the tolerance closes, and from 0.05 dB on the overshoot is corrected in full. The 4x true peak is within +0.034 dB at 1x–16x on the test corpus (white noise just over the threshold: up to +0.1 dB at 1x, +0.06 dB at 2x and 8x; the limiter and TP safety hold the final output). A magnitude-only reading let +0.48 dB through at 1x: a hidden zero crossing in a deep overshoot became a peak once the shift lifted it. On steady high tones the gain follows the detector's reading as it beats against the sample grid, which adds sidebands: -38 dB re the tone on a clipped 12 kHz sine, -50 to -56 dB at 5–7 kHz. The aliasing limits below are for the clipper alone.
- Trim and aliasing on clipped bass (#20): base-rate peak control after the clipper beats against the sample grid, so its products do not fall with the oversampling factor. Two causes, both fixed for clean flat tops:
  - The BS.1770 filter's phases have DC gains up to 1.0019, so a flat top at T reads +0.018 dB. The trim corrected that on every top with a bump placed on the sample grid. It now leaves it to the limiter (tolerance above).
  - The limiter released by 0.002 dB into the slight sag of each flat top and came back at a slightly different depth each time. The ripple hold (§4) keeps the gain still.
  - Result, 94.2 Hz, default settings, saturation off, 1x / 2x / 4x / 8x / 16x at Push +24: -126.4 / -123.3 / -122.3 / -121.9 / -121.8 dB (before: -96.3 / -94.5 / -94.8 / -95.0 / -95.1); 8x at +12: -134.1 (-124.2); BALANCE 100%, +24, 8x: -121.0 (-92.6). What is left rises 1 dB per dB of Push at every factor, as `f32` rounding of the overdriven signal does, so it does not fall with the factor either.
  - Cost on the corpus (Push 6 to 24, SHAPE 75 and 100%): loudness within 0.011 LU, limiter mean GR at most +0.016 dB, punch within 0.013 dB.
  - Still open: where the edges are steep enough for real overshoot above 0.05 dB, the trim works as before and its products do not fall with the factor. 8x, Push +24: 313 Hz -55.5 dB, 997 Hz -44.1, 3 kHz -39.4; SHAPE 100% at 94.2 Hz -56.9 (-58.7 before the tolerance; at 1x -65.0, before -70.2). Hard shapes on low bass got worse, because between 0.025 and 0.05 dB the closing tolerance doubles every change of the reading: 61.3 Hz, SHAPE 100%, 8x -77.5 at Push +12 (-93.6 before) and -63.7 at +24 (-73.9); 150.7 Hz, SHAPE 90%, +24: -64.0 (-70.1). Accepted: a hard clip adds far stronger harmonics there, and the default SHAPE gains up to 35 dB. A constant tolerance would undo it at the cost of true peak. Without the trim the clipper itself reaches -122, -123 and -83 dB there, but the limiter has to take the overshoot. Leaving 0.2 dB to it (measured with an earlier variant without the closing tolerance) brings 997 Hz to -122.7 dB and costs 0.03 to 0.05 LU on drums and bass, 0.10 LU on pink noise and 0.1 to 0.2 dB more limiter GR. Not done: loudness and limiter work come first.
- Latency is constant for a sample rate: split 2 ms + envelope 1 ms + oversampling round trip + trim (0.5 ms + 5). That is 217 samples (4.52 ms) at 48k, 232 (5.26 ms) at 44.1k and 385 (4.01 ms) at 96k.

Measured (`crates/dsp/tests/clipper.rs`; the full matrices and the sweep run with `cargo test --release -p rozkurwiator-dsp --test clipper -- --ignored --nocapture`):

| Test | Result |
|---|---|
| Detail: 53 Hz at +6 dB over T plus 5 kHz at -20 dB, hard | DETAIL 100%: tone -0.24 dB, sidebands -37.7 dBc. DETAIL 0%: -30.0 dB, +2.7 dBc |
| Same at SHAPE 75% | DETAIL 100%: -0.23 dB, -38.8 dBc. DETAIL 0%: -25.0 dB, +1.8 dBc |
| Ceiling: fs/4 at 45°, square, kick and 40 Hz bass, pink noise, drum loop; +0/6/12 dB; 44.1/48/96k; 1x–16x; SHAPE 0/75/100; DETAIL 0/100; SYMMETRY -100/0/100 | Sample peak ≤ T everywhere. 4x TP worst +0.034 dB |
| Aliasing, fixed tones 997/4999/7001/12007 Hz at +6 dB, 8x, clipper | Hard -81.9 dB (DETAIL 0%), -83.6 dB (100%). SHAPE 75%: -110.8 / -95.2 dB. SHAPE 0%: -112.3 / -95.5 dB |
| Aliasing, log sweep 400 Hz–20 kHz at +6 dB, 8x, clipper | Hard -75.2 / -72.4 dB. SHAPE 75%: -106.0 / -83.8 dB. SHAPE 0%: -110.4 / -82.2 dB |
| CPU, 48k stereo, SHAPE 75%, DETAIL 60%, drum loop at +6 dB | 187x / 124x / 83x / 52x / 29x real time at 1x / 2x / 4x / 8x / 16x (AVX2; scalar M5: 69x / 45x / 29x / 18x / 10x) |

- Deviation: with DETAIL 100%, a full-scale tone above 15 kHz drives the ride's `tanh` deep into saturation (`h/r` ≈ 6.7, a near-square ride) and its ADAA1 corners fold over. Inside clipped stretches the output is `c + ride`, so the fold-over passes: -82 to -84 dB worst on the sweep at 16–19 kHz at 8x, against the -90 dB target. M7 checked the envelope: thresholds frozen at their steady value change this by < 2 dB, so only ADAA2 on the ride (or 16x: -108 dB) would reach -90. Fixed tones up to 12 kHz meet -90 dB. The sweep test holds DETAIL > 0 to -82 dB.
- CPU (M7): ride, envelopes and clip run in f64 at the oversampled rate in chunks of 256 with AVX2 kernels (table gathers, quotients, hold/box), bit-identical to the scalar path.
- Fallback, if the split causes audible crossover artifacts: band-weighted iterated error projection (4 linear-phase bands, error weights from band envelopes, 2–3 passes). About 3x the CPU and 6–10 ms of latency. Not needed so far.

## 3a. Transparent clip (experimental, #27)

`clip_mode` switches the CLIPPER section between CLIP (§3) and TRANSPARENT CLIP. Code: `crates/dsp/src/clipper/transparent.rs`. It is a very fast gain stage instead of a waveshaper: it turns the wave down instead of cutting it, so a sine stays close to a sine and few harmonics appear. No filter shapes the tone.

- `gain = 1 / max(1, peak(|L|, |R|) / T)`, linked, with instant attack and exponential release, then hold+box lookahead envelopes with 1 ms and 0.25 ms windows, blended by SPEED and aligned to the clipper's latency. The total latency is the same in both modes; switching runs both stages side by side until the incoming one is ready and then mixes their outputs over 10 ms, so the limiter never sees an unclipped gap.
- SPEED is the only control: release 120 ms at 0%, 0.25 ms at 100% (logarithmic). Default 50%. DETAIL, SHAPE and SYMMETRY belong to CLIP and are hidden.
- The threshold is the same as for CLIP (BALANCE applies). The trim belongs to CLIP and is off; the limiter and TP safety follow as usual, so the ceiling guarantee does not change.
- 99.6 Hz sine at Push +24 dB, crest factor (a sine has 3.01 dB, a square 0): CLIP 0.16 dB; TRANSPARENT 2.95 dB at SPEED 0, 1.00 dB at SPEED 100.
- Spectrum change against a limiter-only chain at a −4 LUFS target, 2–6 / 6–12 / 12–20 kHz, dB: drum & bass loop CLIP +3.5 / +3.1 / +2.8, SPEED 50 +0.4 / +0.1 / −0.3, SPEED 100 +1.6 / +1.2 / +0.7; kick + bass CLIP +3.8 / +3.9 / +3.9, SPEED 50 +0.2 / −0.3 / −0.7, SPEED 100 +1.4 / +1.2 / +0.6.
- The price is loudness. Reached at the −4 LUFS target: drum & bass loop CLIP −4.09, SPEED 100 −4.56, SPEED 50 −5.25, SPEED 0 −7.2 LUFS; kick + bass −4.03, −4.26 and −6.6 LUFS at SPEED 100, 50 and 0. A slow gain also pumps. Low mids on kick + bass still rise at SPEED 100 (+11.4 dB, CLIP +11.8, SPEED 50 +5.2): that is distortion of the bass by a gain faster than its period.

## 3b. ATTACK (#45, #46)

A clipper cuts the hit and leaves what follows it, so loud drums lose punch. ATTACK is a gain ride between the saturation tap and the clipper (`crates/dsp/src/attack.rs`) that turns down what follows a clipped hit for a moment. One promise, one direction: more is more punch. One gain for both channels, computed every 0.5 ms on its own sample counter (independent of the block size) and interpolated. No lookahead, so the latency is unchanged; it only turns down, so it cannot break the ceiling. All levels are relative to the clipper's threshold.

- **Hits** are found in three bands (borders 150 Hz and 2 kHz, detector only): the level against a slow average of it in dB (16 ms up, 200 ms down), 6 dB apart. So a kick is found over a bass or pad that hides it in the full band. The low band holds its level for 17 ms, half a cycle of 30 Hz, so bass notes do not count as hits.
- **Depth**: the hit's overshoot over the threshold in its first 30 ms, 0.8 dB per dB up to 3.2 dB at 100%. The duck already fades while it comes in, so 2.6 dB are reached (1.3 dB at 50%). The slope is below 1, so more Push is still louder and Learn works as before. The overshoot is that of the whole signal: while all of it stays below the threshold it passes bit-exactly, but quiet hats over a clipped bass do set off a duck (no audible harm found, up to 0.45 LU at 100%).
- **Shape**: from 50 ms after the hit the duck comes in with 15 ms and fades with 200 ms; the next hit lets go of it with 2 ms (16th kicks at 180 BPM lose 0.5 dB in their first 2 ms at 100%, nothing over 12 ms). Between hits it does not look at the signal, so it cannot follow the wave of a low note, and steady single notes are left alone (30 and 55 Hz sines at +9 dB: THD the same at OFF, 50 and 100%).
- **Held chords.** Notes that beat against each other can move a band like a hit does. With a hit threshold of 4 dB, held saw chords 9 dB over the clipper's threshold set off up to 10 hits per second without any drums; at 6 dB most set off none and the worst (a low A major triad) 1.6 per second. The price is kick punch over loud pads: +0.10 instead of +0.31 dB on kit A over pad + bass at 50%. A sound nobody hit should not move, so 6 dB it is. Separate thresholds per band were no better.
- The knob scales the depth only, smoothed with 20 ms. At 0 and settled the stage is skipped (32 corpus renders are bit-identical to the build without it).

Measured by `crates/cli/tests/drums.rs`: synthetic kits (kick, snare, floor toms) alone and over sustained beds, every row at −6.3 LUFS, 8x, DETAIL 50%. Punch is the level of the first 12 ms against 90–200 ms, output minus input, dB, higher is better. Distortion is the energy above 350 Hz relative to below, dB, of the toms alone at the mix's Push. The OFF columns are values, the others changes against OFF. Kit C and the groove bed (moving sub, chords, noise) were held out while ATTACK was designed; after they were measured only the overall depth (3.0 to 3.2 dB, because of kit A) and the hit threshold (4 to 6 dB, because of held chords, below) were changed.

| Kit, bed | OFF: punch K / S / T | OFF: toms >350 Hz | 50%: punch | 50%: toms | 100%: punch | 100%: toms |
|---|---|---|---|---|---|---|
| A, dry | −1.61 / −2.13 / −2.02 | −24.7 | +0.36 / +0.40 / +0.33 | +1.1 | +1.18 / +1.07 / +0.71 | +2.3 |
| A, bass | −1.56 / −2.22 / −1.16 | −28.8 | +0.27 / +0.67 / +0.47 | +1.4 | +0.79 / +1.48 / +0.91 | +3.1 |
| A, pad | −2.04 / −2.20 / −1.92 | −24.7 | +0.47 / +0.54 / +0.37 | +1.2 | +1.48 / +1.32 / +0.67 | +2.4 |
| A, pad + bass | −1.59 / −2.04 / −1.05 | −29.5 | +0.10 / +0.60 / +0.47 | +1.5 | +0.35 / +1.32 / +0.88 | +3.0 |
| A, groove (held out) | −2.12 / −2.36 / −1.59 | −25.5 | +0.28 / +0.63 / +0.36 | +1.3 | +0.93 / +1.25 / +0.70 | +2.6 |
| B, dry | −2.17 / −2.33 / −2.27 | −25.3 | +0.53 / +0.62 / +0.61 | +1.9 | +1.18 / +1.33 / +1.21 | +3.8 |
| B, bass | −1.71 / −2.00 / −2.42 | −27.5 | +0.42 / +0.41 / +0.51 | +1.5 | +1.00 / +0.93 / +1.05 | +3.3 |
| B, pad | −2.28 / −2.38 / −2.41 | −24.8 | +0.49 / +0.64 / +0.55 | +1.8 | +0.92 / +1.24 / +0.95 | +3.8 |
| B, pad + bass | −1.59 / −1.92 / −2.32 | −28.1 | +0.52 / +0.44 / +0.49 | +1.5 | +1.06 / +1.03 / +1.00 | +3.1 |
| B, groove (held out) | −2.20 / −2.60 / −2.55 | −24.7 | +0.40 / +0.54 / +0.38 | +1.7 | +0.84 / +1.17 / +0.78 | +3.4 |
| C (held out), dry | −1.07 / −0.70 / −0.64 | −33.4 | +0.36 / +0.07 / +0.11 | +0.4 | +0.73 / +0.20 / +0.21 | +1.2 |
| C (held out), bass | −1.16 / −0.94 / −0.75 | −34.6 | +0.27 / +0.27 / +0.24 | +0.7 | +0.70 / +0.70 / +0.57 | +1.7 |
| C (held out), pad | −1.14 / −0.77 / −0.67 | −33.5 | +0.08 / +0.15 / +0.19 | +0.5 | +0.24 / +0.40 / +0.41 | +1.1 |
| C (held out), pad + bass | −1.11 / −0.92 / −0.80 | −35.0 | +0.16 / +0.28 / +0.24 | +0.8 | +0.41 / +0.72 / +0.56 | +1.7 |
| C (held out), groove (held out) | −1.54 / −0.99 / −0.58 | −33.5 | +0.28 / +0.30 / +0.22 | +0.7 | +0.69 / +0.76 / +0.51 | +1.6 |

- Recommended: **50%**. On average kick, snare and toms gain 0.33 / 0.44 / 0.37 dB. The kick gains 0.1–0.5 dB, the snare 0.1–0.7 dB, the toms 0.1–0.6 dB; least on kit C, which is clipped least, and for kicks over a loud pad. At −6.3 LUFS no drum loses punch at any setting. DETAIL 100% gives the same within 0.15 dB.
- **It does not solve #46.** Toms alone get dirtier: 0.4–1.9 dB at 50%, 1.1–3.8 dB at 100%. The duck costs loudness, Push pays it back (0.2–0.7 dB at 50%) and the hits are clipped harder. In a search over the ride's parameters distortion rose by 2.5–3 dB per dB of punch; keeping it within 0.5 dB left 0.1–0.3 dB of punch. An additional ride on the sustained lows, which cleaned the toms in the first version, cost kick punch in mixes and was dropped.
- It needs clipping to work on. At −5 LUFS the gains hold (kick 0.2–0.7, toms 0.2–0.4 dB at 50%). At −9 LUFS (measured with the 4 dB hit threshold) drums lose little punch to begin with, only the toms gain, and kick or snare can lose up to 0.2 dB on kit A at 75–100%.
- Kick + bass of the corpus, Learn to −6 LUFS: Push 8.5 / 9.0 / 9.5 dB at OFF / 50 / 100%.

The ride belongs to the clipper module. The SAT tap is before it, so DELTA SOLO plays it in CLIP and the three deltas still add up to ALL (tested at 100%). The CLIP GR meter and history show ride plus clipping, added in 32-sample pieces because the two are not deepest at the same time (the ride's few ms of lead over the clipper's latency are ignored). Learn, COMPARE and the CLI (`--attack`) run the whole engine and need nothing extra. `clip_on = false` (diagnostic) also turns it off.

Nobody has listened to it yet.

## 4. Limiter and true peak

Implemented in M4: `dsp::limiter` (`Limiter::new`, `Limiter::tp_safety`, `LimiterParams::from_engine`), detectors in `dsp::true_peak`.

- **Targets.** Sample target `T = ceiling − dither margin`, where the dither margin is the largest `|y − x|` the dither mode can add (`Dither::peak_error`: 1.5 LSB for TPDF, 33.6 LSB for shaped 16-bit). In TP mode the detector target is lowered further: the margin is multiplied by the detector's interpolation gain bound (`Σ|c|` ≈ 2.02 for the BS.1770 phases), so dither noise cannot lift an interpolated peak over the ceiling either. The main limiter then keeps another 0.03 dB (`TP_MARGIN_DB`) and the TP safety stage 0.005 dB (`TP_SAFETY_MARGIN_DB`, the refined detector's worst under-read). Every target has an 8-ulp rounding margin, so `|y| ≤ T` holds exactly in `f32`.
- **Detector.** Per channel: the sample, plus with `true_peak` the interpolated peak of `TruePeakDetector::refined8x` (8x Kaiser, 64 taps per phase, parabolic refinement of the grid peaks, plus the four BS.1770 Annex 2 phases aligned to the same interval). It is extended by one sample to cover both sides of each inter-sample interval. Latency is 31 samples. *Deviation:* the plan had the 4x BS.1770 detector in the main limiter. That detector reads high-frequency peaks up to 0.46 dB low, and a plain 8x grid up to 0.14 dB low at 0.45·fs, which left the TP safety stage up to 1 dB of gain reduction. The refined detector reads within 0.004 dB of the true peak up to 0.45·fs and never below the BS.1770 meter. Its cost is acceptable once SIMD'd.
- **BS.1770 coefficients.** Checked number for number against Annex 2 Table 1 of the ITU-R BS.1770-5 (11/2023) PDF: identical. The filter's passband ripple makes BS.1770 meters read steady tones up to about 0.22 dB high. The `ebur128` crate reads up to 0.24 dB above a 16x/64-tap reference on the same output, because its Hann-windowed sinc phases are not normalised. Tests therefore assert our BS.1770 detector and the 16x reference against the ceiling exactly, and allow the crate 0.3 dB for its own error.
- **Gain computer.** `r = min(1, T/p)` ─► min-hold over the lookahead `L` ─► release ─► three box filters whose lengths sum to `L + 2` (support exactly `L`). The gain applied to each sample is an average of values that are each at or below its own requirement, so there is zero sample overshoot. A final guard `g ≤ T/p` on the delayed peak absorbs rounding in the running sums.
- **Lookahead.** Fixed internally at 5 ms, so latency is constant: 271 samples at 48 kHz (252 at 44.1k, 511 at 96k), which is 5 ms + detector latency. The user's lookahead (0.5–5 ms) sets `L` and moves the sidechain tap to `Lmax − L`. A change pre-rolls a second gain-computer lane from the stored peak history and crossfades to it over 5 ms. A convex mix of two safe gains is safe.
- **Link.** `G_c = λ·min_k(G_k) + (1 − λ)·G_c` in dB, never above `G_c`. Applied after smoothing.
- **Release.** One log-domain envelope with instant attack. Manual: a one-pole release with time τ (RELEASE). Auto (#14, #40, program-dependent): the release time follows the *gain-reduction density* `d`, a one-pole average over 400 ms of the demand's duty cycle. The demand is the deepest required reduction of the last 30 ms (so the gaps between bass peaks do not count as silence), weighted by depth, `min(1, GR / 6 dB)`. The release time goes geometrically from 30 ms at `d ≤ 0.35` to 600 ms at `d ≥ 0.85`, smoothstep in between. Both ends are fixed: with AUTO on, RELEASE has no effect and the editor locks the knob (#41). The density decays over idle stretches as well.
  - Why: the first #14 version scaled with RELEASE (0.75τ to 4τ, i.e. 60 to 320 ms at the default 80 ms) and nulled against manual 80 ms to −42…−56 dB in the default chain. Testers heard no difference (#40).
  - Default chain (BALANCE 93%), auto against manual 80 ms at equal Push, −7 to −4 LUFS: null −34 dB on the drum loop (was −42), −39…−45 on kick + bass (was −50…−56), −40…−44 on pink noise (was −49); auto is 0.03 to 0.19 LU louder. The limiter only does 0.2–2.2 dB on average there, so RELEASE itself is subtle too: manual 10 ms and 500 ms null against 80 ms to −31 and −29 dB on the drum loop. At BALANCE 60% auto nulls to −22…−27 dB on the drum loop and is 0.3–0.4 LU quieter, holding steady instead of pumping.
  - Loudness budget (test `loudness_budget`, CLI): Default + Learn to −4 LUFS needs Push 13.39 / 13.59 / 20.02 / 11.37 dB on kick + bass, pink noise, drum loop and vocal (first #14 version 13.50 / 13.63 / 20.34 / 11.40); clipper peak GR 11.62 / 7.99 / 15.25 / 7.89 dB.
  - Limiter only, auto vs manual at τ = 80 ms (test `auto_release_adapts_to_density`; effective release = median of `GR / (dGR/dt)` while releasing):

    | Signal, push | mean GR auto / manual | effective release auto / manual | null |
    |---|---|---|---|
    | drum loop +6 dB | 0.83 / 1.23 dB | 30 / 80 ms | −23.9 dB |
    | drum loop +8 dB | 1.71 / 2.18 dB | 30 / 80 ms | −22.6 dB |
    | drum loop +10 dB | 3.37 / 3.51 dB | 74 / 80 ms | −22.7 dB |
    | drum loop +12 dB | 6.24 / 5.08 dB | 317 / 82 ms | −15.0 dB |
    | pink noise +8 dB | 1.89 / 2.24 dB | 30 / 80 ms | −24.4 dB |
    | pink noise +12 dB | 7.03 / 6.00 dB | 956 / 139 ms | −17.6 dB |

  - Trade-off: punch. At 2 dB average GR auto drops the transient-to-sustain ratio by up to 1.25 dB, over the 1 dB goal (see Punch). 20 ms at the fast end differs a little more (drum loop null −33) but costs 1.34 dB of punch; 40 ms costs 1.09 dB and differs less.
- **LF hold.** An onset is the first sample where the hold constrains the gain (within 0.1 dB) after a sample where it did not. If onsets come less than 30 ms apart, the gain may not rise for `1.25 · interval` (capped at 25 ms). 30/40/60 Hz at 1–3 dB GR: bass THD −160 dB or lower with the hold. Without it the THD is −36 to −61 dB.
- **Ripple hold (#20).** Dips shallower than 0.1 dB are not onsets, so the LF hold misses them. The gain does not release into a dip shallower than 0.05 dB until the peak (within 0.0026 dB) has stayed away for 25 ms. Costs at most 0.05 dB for 25 ms (at 0.1 dB, the LF hold's contact limit, the two took turns on fading notes with a 10 to 20 ms manual release and the gain fell in steps: sidebands at -51 to -61 dBc, now below -107); keeps the gain constant on clipped bass, where 0.002 dB of movement in step with the sample grid gave inharmonic products at -87 to -93 dB.
- **Punch.** Measured as the transient-to-sustain ratio of each drum hit (stem level in 0–15 ms minus 40–140 ms after the onset; the stem gets the gain curve the full mix received). The mix is soft-clipped by 4 dB first, as the clipper would. At 2 dB average GR, kick / snare drop with auto release: 0.97 / 1.23 dB at 1.5 ms lookahead and 1.13 / 1.25 dB at 5 ms (first #14 version 0.75 / 0.95 and 0.85 / 0.91); 80 ms manual release: 0.60 / 0.82 dB. A slower release keeps the reduction on the sustain as well as on the hit, which preserves punch but costs loudness.
- **TP safety.** The same core with a 0.25 ms lookahead (43 samples latency at 48 kHz), the refined detector (sample peak only when `true_peak` is off) and a fixed 20 ms manual release. It is followed by a sample clamp at the sample target that counts hits (`Limiter::clamp_count`). In the full ceiling matrix (12 960 runs) it applied at most 0.015 dB and the clamp never fired.
- **Ceiling results** (full matrix: 3 rates × 6 signals × push 0–24 dB × lookahead 0.5/1.5/5 ms × link 0/50/100 × ceiling 0/−1 dB × TP on/off × 4 dither modes, limiter ─► safety ─► dither): worst sample peak −0.0000 dB re ceiling. Worst BS.1770 TP is −0.017 dB with our detector and −0.005 dB with the 16x reference. `ebur128` is +0.23 dB, within its 0.3 dB allowance.
- **CPU** (release, 48 kHz stereo, one core): limiter + TP safety 93x real time in TP mode and 181x in sample mode (M5: 71x / 176x). The refined 8x detector alone runs 359x stereo (M5: 246x; two samples per pass share coefficient loads), 8x/48 taps 562x and BS.1770 4x 4148x (one sample per lane). M1's scalar 8x/48 ran 75x. The kernels use explicit SSE/AVX2 intrinsics with bit-identical results on every path. The density-driven auto release (#14) costs nothing measurable: `rk3k bench --stages` limiters 109x → 111x, engine at 8x 25.8x → 26.9x (the pole's `exp` is skipped at either end of the range; loaded machine, noise about ±5%).
- The limiter runs at base rate, never inside an oversampled block, so no filter after it can bring back overshoot.

## 5. Dither

Implemented in M4: `dsp::dither`.

- TPDF: two uniform ±½ LSB variables (xorshift64*), independent per channel, fixed seeds so renders repeat. Output is `round(x + d)` on the 16- or 24-bit grid, which `f32` represents exactly. Nothing is clipped; the limiter's dither margin keeps the output under the ceiling.
- Shaped 16-bit: `v = x − Σ c_k·e[n−1−k]`, `y = round(v + d)`, `e = y − v`, so the white total error (variance LSB²/4) reaches the output through `H(z) = 1 − Σ c_k z^−(k+1)`. The coefficients are SoX's `fwe44` (Wannamaker 9-tap F-weighted: `2.412, −3.370, 3.937, −4.174, 3.353, −2.205, 1.281, −0.569, 0.0847`), checked against `src/dither.c` (table entry `{46000, fir, 9, 276, fwe44, Shape_f_weighted}`) and the update loop in `src/dither.h`. *Deviation:* like SoX, shaping is used within 5% of the filter's 46 kHz design rate (43.7–48.3 kHz). At every other rate, not only ≥ 88.2 kHz, `Shaped16` falls back to 16-bit TPDF.
- Measured: the PSD of dithered silence is within 0.3 dB of theory in every third-octave band from 250 Hz to 0.95·Nyquist (TPDF 16/24, shaped at 44.1/48k). Shaped noise is 23.8 dB below flat TPDF at 3–4.5 kHz and 23.7 dB above it at 18–20 kHz, matching `|H|²` to 0.1 dB. A −100 dBFS tone (a third of an LSB) comes through within 0.01 dB, with harmonics 2–5 at most 0.07 dB above the noise. The largest `|y − x|` is 1.49 LSB for TPDF (bound 1.5) and 18 LSB shaped (bound 33.6).
- Dither is off in bypass and delta (engine's job).

## 6. Metering, Learn, bypass and delta

- Meter values cross to the GUI as `AtomicF32` (max since last read). History frames go through an `rtrb` ring (about every 256 samples). Scope snapshots use `triple_buffer`. The transfer curve is computed in the GUI from parameters with the same `dsp` functions.
- CURVE tab (#35, #37): a strip names the stages once in signal order (IN, SAT, CLIP, LIMIT, OUT) above two plots, saturation and clipper. LIMIT has no plot because the limiter depends on time. Both plots use one fixed linear scale of sample values, ±2.22 (+6.9 dBFS), so the blue ceiling line moves with CEILING and the highest clip threshold (+6 dBFS) still fits. The lines show their values: the ceiling in dBFS, the clip threshold relative to the ceiling, like CLIP AT under BALANCE. With SYMMETRY each polarity shows its own threshold.
- Telemetry (M5): input and output sample peaks, clipper GR (input-to-output peak ratio per block), limiter GR, TP-safety GR, output momentary / short-term / integrated loudness, output true peak since RESET, PLR (true peak − integrated), safety clamp count since RESET (shown as a red `!` on TRUE PEAK; the tests require 0), TP-safety GR since RESET (in the TRUE PEAK row's hint), matched-bypass attenuation. RESET clears integrated loudness, true peak and the clamp count.
- Learn: the editor asks; the audio thread copies 6 s of input (before Push, silent blocks skipped) into an `rtrb` ring sized in `activate` (no allocation, no locks). The editor then takes the samples and starts a worker thread that runs `dsp::learn::learn_push` on its own real-time `Engine` with the settings of that moment and the persisted target: a bracketed secant search with bisection fallback over Push 0–24 dB, stopping within 0.1 LU (typically 3–5 evaluations, at most 10; the first guess is `target − input loudness`). The editor sets Push through the host (one undoable gesture). The button shows `LISTEN n%` and `SEARCH n`; clicking again cancels; the hint line reports the result. When the target is out of reach, Push goes to the nearest end and the hint says so.
- COMPARE (decision 2, #11; replaced the matched-bypass toggle): OFF / WET / DRY. OFF is the full wet signal; WET the wet signal turned down to the dry loudness; DRY the aligned dry input at unity. The match gain is `sqrt(Σ dry / Σ wet)` of K-weighted energy over the last 10 s (100 ms blocks, a block counts only when the dry signal is above -50 LUFS), clamped to [-40 dB, 0 dB] (the wet signal is never boosted), smoothed with a 1.5 s one-pole. The matcher runs all the time; its gain is frozen when COMPARE leaves OFF and held while switching WET/DRY (test: 0.0 dB drift over 30 s while the live estimate moves 2.9 dB). It is frozen only once the estimate rests on at least 3 s of gated audio: COMPARE pressed right after playback starts follows the live estimate (never boosting) and freezes when the 3 s are in (test: freezes at 3.0 s at −11.5 dB, where the first block read −14.0 dB). A comparison that is not measured yet plays the dry signal, which already has the right level, until 0.4 s have been measured, then crossfades to the matched wet signal over 20 ms (Delta stays silent meanwhile). That holds for the first start and for every host reset or re-activation: the old gain is dropped, because the settings or the section may have changed (keeping it was up to 7 dB off for 3 s). So switching the plugin on inside COMPARE WET jumps neither up nor down (#39; starting at −(Push + out trim) instead was up to 13 dB too quiet at first). Blocks more than 10 LU below the loudest of the window do not count, and a block more than 6 LU above everything the gain was measured on (a quiet intro ends) starts the measurement again, with dry meanwhile: a gain frozen on an intro 24 dB down was up to 7 dB too low for the rest of the track. An offline render ignores COMPARE, so a comparison left on cannot end up in a file. While comparing, the gain rises at most 12 dB/s. The attenuation glides linearly over 10 ms both ways, so OFF returns exactly to the full wet signal (test: identical to an engine that never compared, 50 ms after OFF). The editor shows "MATCH −x.x dB" whenever the output is turned down. Delta also works in COMPARE WET (#36): it plays with the match gain, i.e. at the level it has inside the matched wet signal; DRY takes precedence over Delta; route changes (wet, dry, delta) crossfade linearly over 10 ms. The old `matched_bypass` ID is retired.
- Delta: `C_aligned · y_pre − Push_aligned · dry_aligned`, where `y_pre` is the limiter's output delayed by the TP safety's latency (#8): it shows what the modules do and leaves out the backstops (TP safety, clamp), out trim and dither. Because the idle chain is a pure delay, delta is silent when nothing is processed (−∞ with SHAPE 100%; with the soft knee it measures the knee), however hard TP safety works (test: 11 dB of safety GR, delta < 1e-6). Where TP safety does nothing it rebuilds the wet signal to -155 dB (`delta + Push·dry = wet`).
- DELTA SOLO (#13): ALL / SAT / CLIP / LIM next to DELTA. The saturation and clipper (with its trim) outputs are tapped and delayed to line up with `y_pre` (two delay lines per channel, allocated in `prepare`); each module's delta is its output minus its time-aligned input: SAT `C·s − Push·dry`, CLIP `C·(k − s)`, LIM `C·(y_pre − k)`. The three add up to ALL (test: 4.8e-7 worst sample on a busy signal with every module working). Tests: SAT delta peak 2.4e-7 at drive 0 while CLIP and LIM carry the work; CLIP delta 2.2e-8 and LIM 0 below the clipper threshold. Switching crossfades over 10 ms. A monitoring switch like DELTA (not in presets, A/B or undo); CLI `--delta-solo`. Latency unchanged.
- Host bypass: the dry input delayed by the latency, at unity, with the same 10 ms crossfade (bit-identical to the delayed input once faded).

## 7. Software

### Framework

- [nice-plug](https://codeberg.org/RustAudio/nice-plug) 0.4.2 from crates.io, the maintained fork of nih-plug. nih-plug has been in maintenance mode since May 2026. nice-plug uses the MIT-licensed `vst3` bindings, so GPL is no longer forced on VST3 builds.
- `nice-plug` and `nice-plug-core` are vendored in `vendor/` with one small patch (#47, `[patch.crates-io]`; see `vendor/README.md`): `ParamSetter::open_context_menu` opens the host's own parameter menu through `IComponentHandler3` (VST3) or `clap.context-menu` (CLAP).
- Features: `vst3`, `editor`, `assert_process_allocs`, `unsafe_flush_denormals`.
- GUI: `nice-plug-egui` 0.6 with egui 0.37 pinned. The pixel-art look is drawn into small RGBA buffers at art resolution and shown as nearest-neighbour textures. Text uses Silkscreen at multiples of 8 px. A software-rendered GUI is the fallback if text isn't crisp.
- Toolchain pinned to 1.98.0 with `rust-toolchain.toml`. A weekly CI job builds on current stable.
- Risk: nice-plug's maintainer announced on 2026-12-18 that they are looking for a successor. All framework code stays in the `plugin` and `ui` crates so a move stays cheap.

### Workspace

```
crates/dsp      rozkurwiator-dsp   pure DSP, no framework deps; allocates only in prepare()
crates/ui       rozkurwiator-ui    egui widgets, pixel buffers, hint line, undo history, presets
crates/plugin   rozkurwiator       nice-plug glue, params, persisted state, telemetry, CLAP/VST3 export
crates/cli      rozkurwiator-cli   `rk3k process|analyze|bands|gen|bench` on WAV files (hound, clap); `ebur128` is a test reference in `dsp`
xtask                              nice_plug_xtask bundling
vendor                             patched nice-plug and nice-plug-core, not workspace members
tools/filters                      offline filter design scripts and generated coefficients
```

### Plugin details

- Parameter IDs are stable forever (`#[id = "push"]` and so on).
- Host bypass is a separate parameter from Matched Bypass.
- `#[persist]` holds A/B slots, target, zoom, window size and last preset name. The audio thread never locks these.
- User presets are JSON files in the user data dir (`directories` crate), loaded with `ParamSetter` gestures. SAVE opens a box with a name field (#49): it saves under that name, replaces a user preset that already has it, or renames the loaded one. Names are printable ASCII, at most 24 characters (the pixel font has no Polish letters, so they lose their accents); factory names are reserved. Factory presets are compiled in.
- Right click on a knob, switch or choice that is a host parameter opens the host's menu for it (#47; FL Studio: "Create automation clip"), and never edits the value. Nothing happens in hosts without such a menu. The host may run a nested event loop while the menu is open, so the request leaves the egui frame first: editor → background thread → host's main thread. The position is in physical pixels from the top left of the editor window.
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
| Tonal balance | `rk3k bands` on the Default preset at -4 LUFS (`crates/cli/tests/flatness.rs`) | Highs (mean of the bands above 2 kHz at equal RMS) at most -1.0 dB on kick and bass, +0.345 dB on pink noise, +0.2 dB on the drum loop |
| Aliasing | Log sweep and fixed tones at +6 dB, every OS and SHAPE | ≤ -90 dB at 8x for SHAPE ≤ 75%, ≤ -70 dB for hard clip |
| Transparency | Signal 1 dB below threshold | Output equals delayed input to -120 dB |
| Punch | Transient-to-sustain ratio on aligned kicks and snares at matched LUFS | Drop under 1 dB at 2 dB average limiter GR |
| ATTACK (#45, #46) | Three synthetic drum kits, dry and over four beds, at −6.3 LUFS, against ATTACK OFF | At every setting no drum loses more than 0.1 dB punch, and more ATTACK is never less punch for kick and toms. 50%: kick and toms ≥ 0.3 dB more punch dry, ≥ 0.15 dB over beds. Toms at most 2.3 dB dirtier at 50% and 4.5 dB at 100% (a bound, not a goal). More Push is louder at 100%. |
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
| M5 | Plugin integration: smoothing, constant latency, 16x render, matched bypass, delta, Learn, A/B, presets, undo/redo | Full chain in a DAW reaches -4 LUFS on test mixes. **Done** (corpus: drum-and-bass loop -4.04, pink noise -4.00, kick -4.03, vocal -3.94 LUFS after Learn; ceiling holds at 44.1/48/96k × every OS, clamp count 0) |
| M6 | GUI: pixel-art widgets, history, scope, curve, meters, hint line, resize | Matches the mockup, 60 fps, no audio-thread locks |
| M7 | Tuning and release: ρ, release constants, defaults, listening tests, v0.1.0 | Friend signs off on the sound |

M1 to M4 are separate modules in `dsp` and can be built in parallel once M0 exists.

### M5 notes and deviations

- Ceiling as a gain pair (see "Signal chain") instead of passing the ceiling to each stage.
- The dry path is a plain delay, not the oversampling pair's equivalent filter: the stages are residual-form, so the idle chain already is a pure delay.
- The clipper gained an on/off and reconfiguration gate (10 ms fades, warm-up after a restart) so OS changes and module switches are click-free; the trim fades with it.
- Factory presets moved to `dsp::presets` (shared by the editor, the CLI and the tests); `EngineParams::set_plain` maps parameter keys to values.
- Learn uses a secant search inside a bisection bracket instead of plain bisection: fewer chain evaluations for the same 0.1 LU tolerance.
- The CLI is a library plus the `rk3k` binary; `process` takes every parameter, `--preset` and `--target` (Learn on the whole file) and reports clipper, limiter and TP-safety GR and the clamp count; `render-corpus` renders a folder with a preset after Learn. End-to-end tests live in `crates/cli/tests/e2e.rs` (heavy ones are `#[ignore]`d).
- Performance at 48 kHz on a Ryzen 7 5700X, drum-and-bass loop at the Learned Push: 26x / 20x / 15x / 10.4x real time at 1x / 2x / 4x / 8x (before the M5 profiling pass 8x was 9.4x; the clipper's lookahead envelopes now use a van Herk / Gil-Werman sliding max with an inline ceiling, and the table interpolation is in Horner form). The clipper is about half of the time at 8x, saturation about a quarter.
- Open: the soft knee means delta and transparency null to about -114 to -120 dB rather than exactly at SHAPE < 100%. (The clipper's cost is addressed in M7.)

### M7 notes (technical tuning)

- CPU, engine alone (`rk3k bench --stages`, drum loop, Push 13 dB, 512-sample blocks), x real time before → after: 1x 29.8 → 48.7, 2x 22.6 → 41.7, 4x 17.0 → 32.7, 8x 11.0 → 23.5, 16x 6.5 → 14.7. At 8x per stage: saturation 53 → 97, clipper 19 → 52, limiter 75 → 100. e2e at the Learned Push: 43.5x / 38.8x / 30.2x / 22.2x at 1x / 2x / 4x / 8x. Explicit AVX2 with runtime dispatch everywhere; same operations in the same order, no FMA, so every SIMD path equals its scalar path bit for bit.
- Null against M5 over the corpus (7 files × 5 factors × 3 parameter sets): worst −126 dB, all from the saturation's own `exp_m1`/`ln_1p` (≤ 2 ulp against `libm`); every other change is bit-identical. Latency unchanged.
- Auto release was `min(h, F, S)`; replaced by the density-driven release in #14 (§4).
- Clipper sweep aliasing at DETAIL 100%, 8x stays at -82 to -84 dB (§3): the source is the ride's ADAA1, not the envelope.
- Corpus after Learn (Default, offline): drum loop -4.06 LUFS / -0.19 dBTP (Push 19.81 dB; M5 -4.04 / -0.13 at 18.46 dB), pink noise -4.00 / -0.25 (M5 -4.00 / -0.13), kick -4.06 / -0.13 (M5 -4.03 / -0.13), vocal -3.93 / -0.13. Clamp count 0.

## Decisions

Settled on 2026-12-21.

1. **Licence.** GPL-3.0-or-later. Full text in `LICENSE`, every crate declares `license = "GPL-3.0-or-later"`, third-party notices in `THIRD_PARTY_NOTICES.md`, and `deny.toml` only allows GPL-3.0-compatible dependency licences.
2. **Matched bypass at -4 LUFS** (COMPARE since #11). The wet signal is turned down to the dry level while comparing. The dry signal is never boosted, so the monitoring path cannot clip.
3. **Oversampling at high sample rates.** The factor is relative to 48 kHz. At 88.2/96 kHz the effective factor is halved and at 176.4/192 kHz quartered, with a minimum of 1x. "8x" at 96 kHz runs 4x (384 kHz internal).
4. **Latency.** Constant padded latency of about 10 ms at 48k is accepted.
5. **Test material.** No real mixes are available. The test corpus is synthetic and generated by the CLI (M1). Users can drop their own WAVs into an untracked folder (`corpus/user/`) to include them in local runs.
6. **No module switches** (#9, alpha feedback). Saturation, clipper and limiter always run; their knobs set how much each does (Drive 0% is identity, DETAIL 0% an ordinary clipper). The host parameters `sat_on`, `clip_on`, `lim_on` are retired (`RETIRED_IDS`, dropped from old state in `filter_state`). `EngineParams::{sat,clip,lim}_on` stay as diagnostic switches for tests and the CLI (`--no-sat`, `--no-clip`, `--no-lim`).
7. **BALANCE** (#15, alpha feedback). The clipper alone took everything Push added (limiter ~0.5 dB). Default 93%, tuned on the corpus with the Default preset learned to −4 LUFS: limiter mean GR 1.0 (kick+bass), 1.3 (pink), 2.0 dB (dnb), clipper 2.7 / 2.3 / 3.8 dB (with the #16 Drive, which no longer soft-limits: limiter 1.0 / 1.4 / 2.1 dB, clipper 5.3 / 4.5 / 8.3 dB mean). Learn moves Push only. Club smash 100%, Transparent 80%, Streaming 85%. (These percentages are on the scale before Decision 10.) The editor shows the resulting clipper threshold ("CLIP AT +x.x dB"); the meter frame carries it as `clip_offset_db`.
8. **Alpha.2 feedback** (#27, #30, #31, #33, #36). TRANSPARENT CLIP is experimental and off by default. Drive goes 3.3x further with a redline at the old maximum. TILT, M/S and SIDE DRIVE are gone (`sat_tilt`, `ms`, `sat_side` are in `RETIRED_IDS`). Delta works in COMPARE WET. AUTO REL no longer depends on RELEASE and locks it (#40, #41).
9. **FREQ** (#34). One split with a high-pass on the saturation's input instead of a multiband saturator: the dry signal stays untouched, which fits the transparency goal. Default OFF. More bands only if listening asks for them. A saved state or user preset without `sat_freq` loads with it OFF.
10. **BALANCE scale** (#29, alpha.2 feedback). The old offset `min((1 − BALANCE)·Push, 6 dB)` reached its limit at 57% at Push +14 and 75% at +24, so the rest of the travel did nothing. Now `o = (1 − BALANCE)·min(Push, 6 dB)`: every 10% moves the threshold by 0.6 dB from Push 6 dB up. Pink noise at Push +14, mean GR clipper / limiter: 5.80 / 0.59 dB at 100%, 2.89 / 3.30 at 50%, 0.68 / 5.74 at 0%; at +24: 15.75 / 1.30, 12.74 / 4.24, 9.74 / 7.04. The offset no longer grows with Push above 6 dB, but the limiter still works harder as Push rises (Default, the test of #15: mean 0.26 / 0.71 / 1.07 / 1.39 / 1.60 / 1.69 / 1.75 dB at Push 6 / 9 / 12 / 15 / 18 / 21 / 24), so the 6 dB limit needs no Push term. Default 83.67% (0.98 dB, the old 93% at +14); Club smash 100%, Transparent 66.67%, Warm tape 86%, Streaming 85%: the same offsets as before. Host states, A/B slots and user presets without `sat_freq` (preset format < 4) are converted to the same offset at their saved Push (`legacy_balance`). Recorded host automation of BALANCE is not converted.
11. **ODD/EVEN is a harmonic ratio** (#32, alpha.2 feedback). 0% odd only, 50% equal (on peaks 12 dB over the ceiling, #59), 100% even only at every Drive, with the same THD calibration; the ends are labelled ODD and EVEN. Default and factory presets keep their curves (Default 96.862%, Club smash 90.092%, Transparent 99.79%, Warm tape 98.306%, Streaming 99.484%), and states, A/B slots and presets without `sat_freq` are converted at their saved Drive (`legacy_even_odd`; at Drive 0 with the default Drive). Factory presets rendered over the corpus null against the build before #29/#32 to −63 dB or better. Moving Drive after loading an old setting now keeps the harmonic ratio instead of the bias, and recorded Odd/Even automation is not converted.
12. **Default DETAIL 50%, was 100%** (#28, alpha.2 feedback: the plugin must be tonally flat). High DETAIL holds the highs up while the body is clipped, so they rise against it. Measured with `rk3k bands` and `crates/cli/tests/flatness.rs` (Learn to the target, 48 kHz, 8x). Highs = mean of the bands above 2 kHz, input and output at equal RMS; punch = first 12 ms against 90-200 ms of each hit, change in dB:

    | DETAIL | Pink highs -6 / -4 LUFS | Drum loop highs -6 / -4 | Kick + bass highs -6 / -4 | Drum loop kick punch -6 / -4 | Snare -6 / -4 | Drum loop Push at -4 |
    |---|---|---|---|---|---|---|
    | 100% | +0.22 / +0.63 | 0.00 / +1.63 | -0.19 / +0.97 | -3.76 / -6.10 | -2.61 / -3.43 | 19.79 |
    | 50% | +0.12 / +0.38 | -0.25 / +0.38 | -1.20 / -0.57 | -3.12 / -4.89 | -2.27 / -3.30 | 19.03 |
    | 35% | +0.10 / +0.33 | -0.34 / +0.01 | -1.70 / -1.23 | -2.90 / -4.51 | -2.23 / -3.33 | 18.84 |
    | 25% | +0.09 / +0.30 | -0.40 / -0.23 | -2.11 / -1.70 | -2.75 / -4.27 | -2.18 / -3.35 | 18.70 |

    - Every setting reaches the same loudness, a lower one with the same or less Push. 50% is the least far from zero over the table: the mean distance of its six highs values is 0.48 dB, against 0.61 at 100% and 0.62 at 35%, which makes kick and bass and everything at -6 LUFS darker. Relative to 0.5-2 kHz instead of equal RMS the drum loop is darker than the input at any setting (-0.41 / -1.73 dB at 100%, -0.66 / -2.47 at 35%), because clipping harmonics fill the reference band. The vocal hardly reacts (+2.7 dB at -4 LUFS at any DETAIL from 25%): its highs are clipping harmonics, not detail. Equal RMS is dominated by bass, so on kick and bass compare the rows, not the distance to zero.
    - Price: the 5 kHz tone of the detail test loses 0.85 dB inside clipped bass (0.23 at 100%, 1.60 at 35%) and its sidebands rise to -27.4 dBc (-39.0, -21.7). To be confirmed by ear.
    - Limiter alone is not a loudness-matched reference: it peaks at about -6.6 to -8.2 LUFS on these files, whatever the Push. The "limiter only" rows in #28 have the same problem.
    - Oversampling matters for the top band. 12-20 kHz at -4 LUFS and equal RMS, 8x / 4x / 2x / 1x: pink noise +0.37 / +0.42 / +0.67 / +1.49 dB, drum loop -0.63 / -0.33 / +1.18 / +3.41 dB. Compare brightness at 8x.
    - Tried and rejected: letting the ride follow the body's gain reduction (prototype: ride times `1 - k*D`, `D` the body's gain reduction through the 1 ms envelope). At -4 LUFS, `k = 1` and DETAIL 35%, pink noise got flatter (highs +0.10 instead of +0.33) and the kick kept 0.75 dB more punch, but the drum loop got dull (-0.91 instead of +0.01). The bass then modulates the highs: sidebands -7.9 dBc and the tone at -7.15 dB (`k = 0.5`: -13.5 dBc, -3.94 dB). It would also need a new parameter so that old projects keep their sound.
    - Factory presets: Club smash (had 85%) and Warm tape (90%) use the default now; the drum loop's highs drop from +2.44 to +1.15 dB and from about +1.0 to +0.37 dB at their targets. Transparent and Streaming keep 100%: they clip little and are flattest there (drum loop -0.05 and +0.01 dB, kick + bass -0.46 and +0.17; at 50% -1.49 and -0.48). Init stays at 0%, an ordinary clipper.
    - Saved sounds do not change. Host states and A/B slots always stored `clip_detail`; a damaged host state without it gets 100%. User presets before format 5 that lack it load 100%.
13. **ATTACK** (#45, #46, alpha.2 feedback). One knob in CLIPPER for a gain ride in front of the clipper instead of a slower limiter: the limiter keeps its lookahead. OFF by default and in the factory presets, because it changes the sound and has not been judged by ear. New ID `attack` (percent, 0 is OFF); host states, A/B slots and user presets without it load as OFF. Presets already give missing parameters their default, so the preset format does not change. The knob only promises punch: cleaner toms (#46) pull the other way, and a first version that did both lost kick punch in mixes (§3b).
14. **Push 0 dB by default** (#55, R3 feedback). A new instance, the Default preset, Init and `rk3k process` without `--push` start at Push 0 dB, so inserting the plugin adds no gain: a signal peaking at −6 dBFS leaves at the same level (within 0.01 dB; bit-identical only with Drive 0%, SHAPE 100% and ceiling 0 dB, because Drive 30% and SHAPE 75% bend the curve a little below the threshold). The old starting point (Push +14 dB, the rest as Default) is the factory preset "Loud -4 LUFS"; the name "Default -4 LUFS" still finds it (`presets::RENAMED`). Host states keep their stored Push. User presets are format 6 now: one saved before format 6 without `push` loads +14 dB, the default when it was saved.
15. **ODD/EVEN** (#59, R3 feedback). The knob was titled EVEN/ODD with ODD on the left; it is ODD/EVEN now in the editor, the host ("Sat Odd/Even") and the CLI help. The ID stays `sat_char`, so sessions and presets are unaffected. Its hint said "50%: 3rd and 2nd equal", which is true only on peaks 12 dB over the ceiling (§2); it says that now, and that quieter signals get more 2nd. The sound is unchanged.
