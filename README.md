<img src="assets/icon.svg" width="64" height="64" alt="">

# Rozkurwiator 3000

A mastering maximizer plugin (VST3 and CLAP, Windows and Linux) for very loud masters (around -4 LUFS) that stay clear and punchy.

Signal chain: saturation → detail-preserving clipper → true-peak limiter.

## Status

Planning. See [`docs/PLAN.md`](docs/PLAN.md). The UI mockup is in [`design/ui-mockup.html`](design/ui-mockup.html). Open it in a browser. It runs a simplified signal simulation, so the knobs, meters and displays respond.

## Planned stack

- Rust with [nice-plug](https://codeberg.org/RustAudio/nice-plug), the maintained fork of nih-plug, and egui for the GUI
- VST3 and CLAP builds for Windows and Linux
