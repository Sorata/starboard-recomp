//! Direct ARM32 -> AArch64 ELF64 `.o` whole-function AOT compiler (Crate 3).
//!
//! Game-agnostic library (`ExternalAccess` & `LiteralImage` excluded ranges are
//! passed in via config) so it is directly reusable across all 3DS Switch ports
//! under `starboard-nx`.

pub mod abi;
pub mod cpp_emitter;
pub mod emit_ops;
pub mod emitter;
pub mod game_config;
pub mod helpers;
pub mod ir;
pub mod json_loader;
pub mod liveness;
pub mod planner;
pub mod program_info;
pub mod registry;
pub mod shard;
