# `rust_aot` — Zero-Dependency ARM32 → AArch64 Direct ELF64 AOT Compiler Workspace

All crates in this workspace use **only the Rust standard library (`std`)** — zero `crates.io` dependencies, zero Capstone, zero Python, and zero GNU `as` — and are kept strictly game-agnostic so they can later be extracted into a shared `starboard-nx/starboard-aot` repository across future Nintendo 3DS → Switch ports (with Crate 1 reusable across Wii/GC/other Switch ports as well).

## Workspace Crates

| Crate | Binaries | Role |
|---|---|---|
| `crates/starboard_a64_elf` | `starboard-a64-as` | Pure-Rust AArch64 instruction encoder, programmatic `A64ObjectBuilder`, DWARF `.eh_frame` CIE/FDE writer, ELF64 relocatable `.o` writer, and GNU `as` `.S` frontend |
| `crates/starboard_arm32` | — | Pure-bitfield ARMv6/ARMv7/VFPv2/VFPv3 instruction decoder & SHA-256 |
| `crates/starboard_ctr_discover` | `starboard-ctr-discover` | 3DS ExHeader + `code.bin` CFG, switch-table, literal, and function-closure recovery + exact `aot_program.json` / `functions.json` / `inventory.csv` writers |
| `crates/starboard_arm32_to_a64` | `sm3dl-aot-gen` | Full ARM32 → AArch64 static AOT compiler emitting ELF64 `.o` shards directly in parallel (`std::thread::scope`), portable C++20 shards (`--emit-cpp`), optional `--aot-sample-profile` instrumentation, and the C++ dispatch registry & manifest |
| `crates/starboard_kit_tools` | `starboard-kit-tools` | Pure-Rust build-kit CLI (`extract-dump`, `runtime-fingerprint`, `generated-digest`, `process-manifest`, `patch-unwind`, `ninja-progress`) |

## Building & Testing

```bash
bash kit/build-rust-aot.sh --strip
cargo test --manifest-path tools/sm3dl/native_a32_runtime/rust_aot/Cargo.toml
```

Release binaries are written to `target/release/`:
- `target/release/sm3dl-aot-gen` — one-shot discover + direct ELF64 `.o` shard compiler (also supports `--emit-cpp` for portable C++20 shards and `--program`/`--selection` JSON inputs)
- `target/release/starboard-kit-tools` — pure-Rust build-kit helper CLI (dump extraction, SHA-256 fingerprinting, process manifest, libgcc unwind patching, ninja progress)
- `target/release/starboard-ctr-discover` — standalone 3DS CFG/function discovery CLI
- `target/release/starboard-a64-as` — standalone AArch64 `.S` → `.o` assembler

## Usage

### One-shot 3DS ROM → ELF64 `.o` shards
```bash
target/release/sm3dl-aot-gen \
  --code /path/to/code.bin \
  --exheader /path/to/exheader.bin \
  --profile title \
  --write-program-dir /path/to/work \
  --shards 16 \
  --out-dir /path/to/generated
```

### Portable C++20 shards (`--emit-cpp`, for desktop/Linux or comparison builds)
```bash
target/release/sm3dl-aot-gen \
  --emit-cpp \
  --code /path/to/code.bin \
  --exheader /path/to/exheader.bin \
  --profile title \
  --shards 256 \
  --out-dir /path/to/generated-cpp
```

Game-specific defaults (external override access summaries & host-written `.text` literal exclusions) live solely in the CLI preset and can be disabled for any other 3DS title via `--no-sm3dl-defaults` (with custom exclusions passed via `--exclude-literal START:LEN`).

## Build Kit Integration

`kit/build.sh` and `kit/inside.sh` compile all game code through `sm3dl-aot-gen` (either directly on native host cores when `cargo` / a host binary is available, or inside the container using `/opt/sm3dl-aot/sm3dl-aot-gen` / `$PREBUILT/bin/sm3dl-aot-gen`). `WHOLE_AOT_ASM_MODE=all` (default) emits ELF64 `.o` shards directly (`EXTERNAL_OBJECT TRUE` in `CMake/sm3dl/prebuilt_switch.cmake`, `CMake/sm3dl/native_runtime.cmake`, and `port/jitmod/link-title-plugin.sh`); `WHOLE_AOT_ASM_MODE=none` emits portable C++20 shards via `--emit-cpp`.
