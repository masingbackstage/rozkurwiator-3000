<img src="assets/icon.svg" width="64" height="64" alt="">

# Rozkurwiator 3000

A mastering maximizer plugin (VST3 and CLAP, Windows and Linux) for very loud masters (around -4 LUFS) that stay clear and punchy.

Signal chain: saturation → detail-preserving clipper → true-peak limiter.

## Status

M0: scaffolding. The plugin loads, exposes every parameter and saves its state, but only applies Push, a hard clamp at the ceiling and the output trim. There is no editor yet; hosts show their generic parameter UI.

See [`docs/PLAN.md`](docs/PLAN.md) for the plan. The UI mockup is in [`design/ui-mockup.html`](design/ui-mockup.html). Open it in a browser. It runs a simplified signal simulation, so the knobs, meters and displays respond.

## Build

Rust 1.98.0 is pinned in `rust-toolchain.toml`. If rustup does not install it automatically, run `rustup toolchain install`.

On Linux no extra system packages are needed yet. The editor (M6) will need the X11/OpenGL development packages listed in `.github/workflows/ci.yml`.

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
