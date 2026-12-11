# Licenses

Starboard Recomp is licensed under **GPL-3.0-or-later** (`GPL-3.0.txt`).

All crates in this workspace are zero-dependency Rust (`std`-only). The binaries
built from it also contain:

| Component | License | Text |
| --- | --- | --- |
| Rust standard library | MIT or Apache-2.0 | `rust-std-MIT.txt` |
| musl (static `x86_64-unknown-linux-musl` release binaries) | MIT | `musl-COPYRIGHT.txt` |
| Fast3D default shader (`crates/starboard_kit_tools/assets/default.shader.glsl`, written into `resources.o2r` by `sm3dl-switch-setup`) from libultraship / prism | MIT | `libultraship-MIT.txt` |

Release archives also carry the Rust toolchain's full `COPYRIGHT-library.html`
(copied by `kit/build-rust-aot.sh --out-dir` in starboard-ctr).
