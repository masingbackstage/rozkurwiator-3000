# Vendored crates

`nice-plug` and `nice-plug-core` are copies of the crates.io releases **0.4.2** (upstream commit
`91ba75d20c43ca0cd21afa802d0ae8c0511f48ed` of <https://codeberg.org/RustAudio/nice-plug>) plus one
patch: [`host-context-menu.patch`](host-context-menu.patch). The root `Cargo.toml` puts them in
place of the registry versions with `[patch.crates-io]`. They are not workspace members, so our
`cargo fmt` and `cargo clippy` checks leave them alone.

Licence: ISC, see `LICENSE` in each crate. The crates.io packages do not contain the licence text;
it was added from the upstream repository. `Cargo.lock`, `Cargo.toml.orig` and dotfiles of the
packages were left out.

## The patch

nice-plug has no way to open the host's menu for a parameter (FL Studio: "Create automation
clip"). The patch adds `ParamSetter::open_context_menu(param, x, y)`:

- VST3: `IComponentHandler3::createContextMenu()`, then `IContextMenu::popup()`.
- CLAP: `clap.context-menu` (or its draft ID), `can_popup()`, then `popup()`.
- Hosts without either, and the standalone wrapper: nothing happens.

`x` and `y` are relative to the editor window, in physical pixels on Windows and Linux, which is
what both APIs expect.

The host may run a nested event loop while the menu is open and call back into the plugin, so the
menu must not be opened within an editor frame, and nothing may be borrowed or locked around it.
On the main thread `schedule_gui()` runs a task immediately, so the request takes a detour: the
editor posts `Task::RequestContextMenu` to the background thread, which posts
`Task::OpenContextMenu` to the host's main thread (Windows message, `IRunLoop` or
`request_callback()`). A VST3 host on Linux without `IRunLoop` gets no menu.

## Checking or updating

To check that these copies are the release plus the patch (nothing but the added `LICENSE` files
and the left-out files should differ):

```sh
for c in nice-plug nice-plug-core; do
  curl -L https://static.crates.io/crates/$c/$c-0.4.2.crate | tar xz
  mv $c-0.4.2 $c
done
patch -p2 < path/to/vendor/host-context-menu.patch
diff -r nice-plug path/to/vendor/nice-plug
diff -r nice-plug-core path/to/vendor/nice-plug-core
```

To update, copy the new releases here, apply the patch and refresh the versions above, in the
root `Cargo.toml` and in `Cargo.lock`. If upstream gets an equivalent function, delete this
directory and the `[patch.crates-io]` section.
