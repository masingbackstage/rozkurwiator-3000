<img src="assets/icon.svg" width="64" height="64" alt="">

# Rozkurwiator 3000

A mastering maximizer plugin (VST3 and CLAP, Windows and Linux) for very loud masters (around -4 LUFS) that stay clear and punchy.

Signal chain: saturation → detail-preserving clipper → true-peak limiter.

## Status

M0: scaffolding. The plugin loads, exposes every parameter and saves its state, but only applies Push, a hard clamp at the ceiling and the output trim. The pixel-art editor (M6) follows the mockup; loudness readouts and Learn arrive with M5.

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

`process` accepts mono or stereo WAV and writes 32-bit float stereo. Run `rk3k process --help` for all options.

## Licence

GPL-3.0-or-later. See [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
