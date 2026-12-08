# `rust_aot` — Zero-Dependency ARM32 → AArch64 Direct ELF64 AOT Compiler Workspace

All crates in this workspace use **only the Rust standard library (`std`)** — zero `crates.io` dependencies, zero Capstone, zero Python, and zero GNU `as` — and are kept strictly game-agnostic so they can later be extracted into a shared `starboard-nx/starboard-aot` repository across future Nintendo 3DS → Switch ports (with Crate 1 reusable across Wii/GC/other Switch ports as well).

## Workspace Crates

| Crate | Binaries | Role |
|---|---|---|
| `crates/starboard_a64_elf` | `starboard-a64-as` | Pure-Rust AArch64 instruction encoder, programmatic `A64ObjectBuilder`, DWARF `.eh_frame` CIE/FDE writer, ELF64 relocatable `.o` writer, and GNU `as` `.S` frontend |
| `crates/starboard_arm32` | — | Pure-bitfield ARMv6/ARMv7/VFPv2/VFPv3 instruction decoder & SHA-256 |
| `crates/starboard_ctr_discover` | `starboard-ctr-discover` | 3DS ExHeader + `code.bin` CFG, switch-table, literal, and function-closure recovery + exact `aot_program.json` / `functions.json` / `inventory.csv` writers |
| `crates/starboard_arm32_to_a64` | `sm3dl-aot-gen` | Full Batch-AE ARM32 → AArch64 static AOT compiler emitting ELF64 `.o` shards directly in parallel (`std::thread::scope`), plus the C++ dispatch registry & manifest |

## Building & Testing

```bash
cd tools/sm3dl/native_a32_runtime/rust_aot
cargo test --workspace
cargo build --release --workspace --all-targets
```

Release binaries are written to `target/release/`:
- `target/release/sm3dl-aot-gen` — one-shot discover + direct ELF64 `.o` shard compiler (also accepts `--program`/`--selection` JSON inputs as a drop-in replacement for `generate_whole_aot_cpp.py`)
- `target/release/starboard-ctr-discover` — standalone 3DS CFG/function discovery CLI (byte-for-byte compatible with `discover_functions.py`)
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

### Drop-in JSON mode (`aot_program.json` + `functions.json`)
```bash
target/release/sm3dl-aot-gen \
  --program /path/to/aot_program.json \
  --selection /path/to/functions.json \
  --code /path/to/code.bin \
  --shards 16 \
  --out-dir /path/to/generated
```

Game-specific defaults (external override access summaries & host-written `.text` literal exclusions) live solely in the CLI preset and can be disabled for any other 3DS title via `--no-sm3dl-defaults` (with custom exclusions passed via `--exclude-literal START:LEN`).

## Build Kit Integration

`kit/inside.sh` automatically uses a runnable `sm3dl-aot-gen` binary (checked at `$SM3DL_AOT_GEN`, `/opt/sm3dl-aot/sm3dl-aot-gen`, or `rust_aot/target/release/sm3dl-aot-gen`) whenever `WHOLE_AOT_ASM_MODE=all` (default) and `ASM_DEBUG!=1`. Pass `WHOLE_AOT_RUST=0` to fall back to the Python `.S` pipeline at any time. `CMake/sm3dl/prebuilt_switch.cmake`, `CMake/sm3dl/native_runtime.cmake`, and `port/jitmod/link-title-plugin.sh` consume pre-emitted `sm3dl_whole_aot_shard_*.o` files directly (`EXTERNAL_OBJECT TRUE`) with zero assembly step.
