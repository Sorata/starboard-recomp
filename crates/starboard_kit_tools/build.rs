//! Build script for `starboard_kit_tools`.
//!
//! Keeps `starboard-recomp` 100% self-contained when extracted from the
//! monorepo while allowing per-title single-binary setup releases to embed a
//! specific `starboard-game.json` via `STARBOARD_GAME_CONFIG=/path/to/starboard-game.json`.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn monorepo_root(manifest_dir: &Path) -> Option<PathBuf> {
    // tools/sm3dl/native_a32_runtime/rust_aot/crates/starboard_kit_tools -> 6 parents to repo root
    let mut cur = manifest_dir;
    for _ in 0..6 {
        cur = cur.parent()?;
    }
    Some(cur.to_path_buf())
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(has_embedded_game_config)");
    println!("cargo:rustc-check-cfg=cfg(has_embedded_default_shader)");
    println!("cargo:rerun-if-env-changed=STARBOARD_GAME_CONFIG");
    println!("cargo:rerun-if-env-changed=STARBOARD_DEFAULT_SHADER_GLSL");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let repo_root = monorepo_root(&manifest_dir);

    // 1. Optional embedded starboard-game.json
    let explicit_cfg = env::var_os("STARBOARD_GAME_CONFIG")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let monorepo_cfg = repo_root
        .as_ref()
        .map(|r| r.join("kit").join("starboard-game.json"))
        .filter(|p| p.is_file());

    let chosen_cfg = explicit_cfg.or(monorepo_cfg);
    if let Some(cfg_path) = chosen_cfg {
        println!("cargo:rerun-if-changed={}", cfg_path.display());
        let data = fs::read(&cfg_path).unwrap_or_else(|e| {
            panic!(
                "failed to read STARBOARD_GAME_CONFIG {}: {e}",
                cfg_path.display()
            )
        });
        fs::write(out_dir.join("embedded_game_config.json"), data)
            .expect("write OUT_DIR/embedded_game_config.json");
        println!("cargo:rustc-cfg=has_embedded_game_config");
    }

    // 2. Default OpenGL shader template packed into resources.o2r
    let explicit_shader = env::var_os("STARBOARD_DEFAULT_SHADER_GLSL")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    let local_asset_shader = {
        let p = manifest_dir.join("assets").join("default.shader.glsl");
        if p.is_file() {
            Some(p)
        } else {
            None
        }
    };
    let monorepo_shader = repo_root
        .as_ref()
        .map(|r| {
            r.join("runtime")
                .join("three_ds_recomp")
                .join("src")
                .join("fast")
                .join("shaders")
                .join("opengl")
                .join("default.shader.glsl")
        })
        .filter(|p| p.is_file());

    let chosen_shader = explicit_shader.or(local_asset_shader).or(monorepo_shader);
    if let Some(shader_path) = chosen_shader {
        println!("cargo:rerun-if-changed={}", shader_path.display());
        let data = fs::read(&shader_path).unwrap_or_else(|e| {
            panic!(
                "failed to read default.shader.glsl {}: {e}",
                shader_path.display()
            )
        });
        fs::write(out_dir.join("default.shader.glsl"), data)
            .expect("write OUT_DIR/default.shader.glsl");
        println!("cargo:rustc-cfg=has_embedded_default_shader");
    }
}
