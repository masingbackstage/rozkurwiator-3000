# Third-party notices

Rozkurwiator 3000 is licensed under the GNU General Public License v3.0 or later (see
[`LICENSE`](LICENSE)). It includes or links the following third-party components.

## VST 3 API

The VST3 build uses the [`vst3`](https://crates.io/crates/vst3) crate (MIT OR Apache-2.0),
Rust bindings generated from the headers of the Steinberg VST 3 SDK, which Steinberg
publishes under the MIT licence.

VST is a registered trademark of Steinberg Media Technologies GmbH.

## CLAP

The CLAP build uses [`clap-sys`](https://crates.io/crates/clap-sys) (MIT OR Apache-2.0),
bindings for the [CLAP](https://github.com/free-audio/clap) plugin API (MIT).

## nice-plug

Plugin framework: [nice-plug](https://codeberg.org/RustAudio/nice-plug) (ISC), a fork of
nih-plug. Copyright (c) 2022-2024 Robbert van der Helm. `vendor/` holds modified copies of
`nice-plug` and `nice-plug-core`; the changes are described in
[`vendor/README.md`](vendor/README.md), the licence text is in
[`vendor/nice-plug/LICENSE`](vendor/nice-plug/LICENSE).

## Silkscreen font

The editor embeds the Silkscreen pixel font (`assets/fonts/Silkscreen-Regular.ttf`, from
[google/fonts](https://github.com/google/fonts/tree/main/ofl/silkscreen)).

- Copyright 2001 The Silkscreen Project Authors (Jason Kottke)
- Licence: SIL Open Font License 1.1, full text in [`assets/fonts/OFL.txt`](assets/fonts/OFL.txt)

The font is embedded unmodified; the licence permits bundling it with software.

## Other Rust crates

The plugin and the `rk3k` tool statically link further Rust crates from crates.io under
permissive licences (MIT, Apache-2.0, ISC, BSD, Zlib, Unicode-3.0 and similar).
`cargo deny check licenses` enforces that every dependency uses a GPL-3.0-compatible licence
(allow-list in [`deny.toml`](deny.toml)); `cargo deny list` prints the full inventory.
