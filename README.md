<img src="assets/icon.svg" width="64" height="64" alt="">

# Rozkurwiator 3000

A mastering maximizer plugin (VST3 and CLAP, Windows and Linux) for very loud masters (around -4 LUFS) that stay clear and punchy.

Signal chain: saturation → detail-preserving clipper → true-peak limiter.

## Status

M5: the full chain runs in the plugin (saturation, detail clipper and trim, limiter, true-peak safety, dither) with constant latency (12 ms at 48 kHz), click-free oversampling switches, a 16x offline render, delta, host bypass, loudness-matched bypass, Learn (sets Push for the target loudness from 6 s of playback), loudness and true-peak meters and the curve display. The pixel-art editor (M6) follows the mockup. Tuning and listening tests (M7) are next.

See [`docs/PLAN.md`](docs/PLAN.md) for the plan. The UI mockup is in [`design/ui-mockup.html`](design/ui-mockup.html). Open it in a browser. It runs a simplified signal simulation, so the knobs, meters and displays respond.

## Build

Rust 1.98.0 is pinned in `rust-toolchain.toml`. If rustup does not install it automatically, run `rustup toolchain install`.

On Linux the editor needs the X11/OpenGL development packages:

```sh
sudo apt-get install pkg-config libgl-dev libx11-xcb-dev libxcb1-dev libxcb-dri2-0-dev \
  libxcb-icccm4-dev libxcursor-dev libxkbcommon-dev libxcb-shape0-dev libxcb-xfixes0-dev
```

To render the editor to PNG files without a window (demo data, no host): `cargo run -p rozkurwiator-ui --example snapshot --release -- <output-dir>`.

Build the plugin bundles:

```sh
cargo xtask bundle rozkurwiator --release
```

The bundles land in `target/bundled/`: `Rozkurwiator 3000.vst3` and `Rozkurwiator 3000.clap`. Copy them to your plugin folders (on Linux `~/.vst3/` and `~/.clap/`).

Run the tests:

```sh
cargo test --workspace
```

## Command-line tool

`rk3k` runs the same engine on WAV files:

```sh
cargo run --release -p rozkurwiator-cli -- process in.wav out.wav --push 12 --ceiling -1
cargo run --release -p rozkurwiator-cli -- analyze out.wav
```

`process` accepts mono or stereo WAV and writes 32-bit float stereo. `--preset <name>` starts from a factory preset and `--target <LUFS>` learns Push on the whole file first. Run `rk3k process --help` for all options.

`rk3k render-corpus <dir> <out>` renders every WAV in a folder with the Loud -4 LUFS preset (or `--preset`) after Learn to its target and prints input and output loudness, true peak and gain reduction. `rk3k gen <dir>` writes the synthetic test corpus.

`rk3k bands <in> <out>...` shows whether a master got brighter or duller: how much the level of each band (0.2-0.5, 0.5-2, 2-6, 6-12 and 12-20 kHz) changed, once with input and output at the same RMS and once relative to 0.5-2 kHz. The outputs can come from any plugin; delays up to 1 s are found and removed, the sample rates must match. Compare files of the same loudness (printed in the table).

The end-to-end tests (ceiling on the corpus, Learn, real-time factor) are ignored by default:

```sh
cargo test --release -p rozkurwiator-cli --test e2e -- --ignored --nocapture --test-threads 1
```

## Licence

GPL-3.0-or-later. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
