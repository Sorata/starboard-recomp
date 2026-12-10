//! Zero-dependency end-user Nintendo Switch SD card setup (`setup-switch` / `sm3dl-switch-setup`).
//!
//! Turns a user's own decrypted 3DS game dump + prebuilt dump-free `sm3dl.nro`
//! into a complete, ready-to-copy `switch/sm3dl/` SD card tree in ~2 seconds
//! with ZERO Docker, Podman, devkitPro, Python, CMake, or internet required:
//!   1. Extracts & verifies `game/{code.bin, exheader.bin, romfs.bin, exefs/*}`.
//!   2. Emits `game/sm3dl_native_process_manifest.json` (relative paths).
//!   3. Discovers functions + compiles & links `game/sm3dl_title_aot.so` (`ET_DYN`)
//!      directly in memory via `starboard_ctr_discover` + `starboard_arm32_to_a64`.
//!   4. Packs `resources.o2r` (embedded `default.shader.glsl`).
//!   5. Copies `sm3dl.nro` + writes `version.txt`, `logs/build-info.txt`, and
//!      default `config/*` settings (preserving any existing user config files).

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use starboard_arm32_to_a64::abi::{
    sm3dl_default_excluded_literal_ranges, sm3dl_default_external_access,
};
use starboard_arm32_to_a64::ir::build_ir_from_program;
use starboard_arm32_to_a64::shard::{compile_program_to_switch_plugin, CompileOptions};
use starboard_ctr_discover::{discover_program, parse_exheader_segments};

use crate::ctr_extract::{
    extract_dump_with_versions, load_supported_versions, parse_supported_versions_str,
};
use crate::manifest::build_process_manifest;
use crate::zip_store::build_store_zip;

const EMBEDDED_SUPPORTED_JSON: &str = include_str!("../../../../../../../kit/supported.json");
const EMBEDDED_DEFAULT_SHADER_GLSL: &[u8] = include_bytes!(
    "../../../../../../../runtime/three_ds_recomp/src/fast/shaders/opengl/default.shader.glsl"
);

const DEFAULT_CONFIG_FILES: &[(&str, &str)] = &[
    ("deko3d_swapchain_images", "4\n"),
    ("fps60", "1\n"),
    ("gpu_raw_copies", "1\n"),
    ("gx_worker", "1\n"),
    ("renderer", "deko3d\n"),
    ("resolution_scale", "3\n"),
    ("resolution_scale_docked", "4.5\n"),
    ("shader_fast", "1\n"),
    ("skip_right_eye", "1\n"),
    ("video_capture", ""),
];

pub struct SwitchSetupOptions {
    pub dump_path: PathBuf,
    pub nro_path: Option<PathBuf>,
    pub out_sd_root: PathBuf,
    pub supported_path: Option<PathBuf>,
    pub allow_any: bool,
    pub jobs: usize,
    pub sample_profile: bool,
    pub version_override: Option<String>,
}

pub struct SwitchSetupSummary {
    pub sm3dl_dir: PathBuf,
    pub plugin_path: PathBuf,
    pub plugin_bytes: usize,
    pub nro_copied: bool,
    pub total_functions: usize,
    pub elapsed_secs: f64,
}

/// Validate a Switch NRO file (`NRO0` magic at +0x10 and valid header size) and
/// optionally extract its NACP display version string if an `ASET` section is present.
pub fn inspect_nro_file(path: &Path) -> Result<Option<String>, String> {
    let data = fs::read(path).map_err(|e| format!("read NRO {}: {e}", path.display()))?;
    if data.len() < 0x80 {
        return Err(format!("{} is too small to be a Switch NRO", path.display()));
    }
    if &data[0x10..0x14] != b"NRO0" {
        return Err(format!(
            "{} is not a valid Switch NRO (missing NRO0 magic)",
            path.display()
        ));
    }
    let nro_size = u32::from_le_bytes(data[0x18..0x1C].try_into().unwrap()) as usize;
    if nro_size < 0x80 || nro_size > data.len() {
        return Err(format!(
            "{} has invalid NRO0 size {nro_size} (file size {})",
            path.display(),
            data.len()
        ));
    }
    // Extract display version from ASET -> NACP (+0x3060, 16-byte NUL-terminated string).
    if nro_size + 0x38 <= data.len() && &data[nro_size..nro_size + 4] == b"ASET" {
        let nacp_off =
            u64::from_le_bytes(data[nro_size + 0x18..nro_size + 0x20].try_into().unwrap())
                as usize;
        let nacp_sz =
            u64::from_le_bytes(data[nro_size + 0x20..nro_size + 0x28].try_into().unwrap())
                as usize;
        let abs_nacp = nro_size.saturating_add(nacp_off);
        if nacp_sz >= 0x3070 && abs_nacp.saturating_add(0x3070) <= data.len() {
            let ver_raw = &data[abs_nacp + 0x3060..abs_nacp + 0x3070];
            let end = ver_raw.iter().position(|&b| b == 0).unwrap_or(ver_raw.len());
            let ver = String::from_utf8_lossy(&ver_raw[..end]).trim().to_string();
            if !ver.is_empty() {
                return Ok(Some(ver));
            }
        }
    }
    Ok(None)
}

/// Auto-detect a single decrypted 3DS dump file (`.3ds`/`.cci`/`.cia`/`.cxi`) in `dir`.
pub fn find_single_dump_in_dir(dir: &Path) -> Result<Option<PathBuf>, String> {
    let mut matches = Vec::new();
    let entries = fs::read_dir(dir).map_err(|e| format!("read dir {}: {e}", dir.display()))?;
    for ent in entries.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let ext = p
            .extension()
            .and_then(|s| s.to_str())
            .map(|s| s.to_ascii_lowercase())
            .unwrap_or_default();
        if matches!(ext.as_str(), "3ds" | "cci" | "cia" | "cxi") {
            matches.push(p);
        }
    }
    matches.sort();
    match matches.len() {
        0 => Ok(None),
        1 => Ok(Some(matches.remove(0))),
        n => Err(format!(
            "found {n} dump files in {}; pass the dump path explicitly",
            dir.display()
        )),
    }
}

/// Resolve `sm3dl.nro` from an explicit path or next to the executable / cwd.
pub fn find_default_nro(exe_dir: Option<&Path>, cwd: &Path) -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Some(d) = exe_dir {
        candidates.push(d.join("sm3dl.nro"));
    }
    candidates.push(cwd.join("sm3dl.nro"));
    candidates.into_iter().find(|p| p.is_file())
}

pub fn run_switch_setup(opts: &SwitchSetupOptions) -> Result<SwitchSetupSummary, String> {
    let t0 = Instant::now();

    // Validate NRO upfront before touching output directory if provided.
    let nro_version = if let Some(ref nro) = opts.nro_path {
        inspect_nro_file(nro)?
    } else {
        None
    };

    let sm3dl_dir = opts.out_sd_root.join("switch").join("sm3dl");
    let game_dir = sm3dl_dir.join("game");
    let config_dir = sm3dl_dir.join("config");
    let logs_dir = sm3dl_dir.join("logs");
    let savedata_dir = sm3dl_dir.join("savedata");
    let shadercache_dir = sm3dl_dir.join("shadercache");

    // 1. Extract & verify the user's decrypted 3DS dump into switch/sm3dl/game/.
    println!("[1/4] Verifying and extracting game dump...");
    let supported = if opts.allow_any {
        None
    } else if let Some(ref sp) = opts.supported_path {
        Some(load_supported_versions(sp)?)
    } else {
        Some(parse_supported_versions_str(
            EMBEDDED_SUPPORTED_JSON,
            "embedded supported.json",
        )?)
    };
    fs::create_dir_all(&sm3dl_dir)
        .map_err(|e| format!("create {}: {e}", sm3dl_dir.display()))?;
    extract_dump_with_versions(&opts.dump_path, &game_dir, supported.as_deref())?;

    // 2. Write game/sm3dl_native_process_manifest.json (relative paths).
    println!("[2/4] Writing process manifest...");
    let code_path = game_dir.join("code.bin");
    let exheader_path = game_dir.join("exheader.bin");
    let romfs_path = game_dir.join("romfs.bin");
    let exefs_dir = game_dir.join("exefs");
    let manifest_built = build_process_manifest(
        &exheader_path,
        &code_path,
        &romfs_path,
        if exefs_dir.is_dir() {
            Some(exefs_dir.as_path())
        } else {
            None
        },
        true,
    )?;
    fs::write(
        game_dir.join("sm3dl_native_process_manifest.json"),
        manifest_built.json.as_bytes(),
    )
    .map_err(|e| format!("write sm3dl_native_process_manifest.json: {e}"))?;

    // 3. Discover functions and compile+link pure-Rust AArch64 ET_DYN Switch title plugin.
    println!("[3/4] Compiling Switch AOT plugin (sm3dl_title_aot.so)...");
    let code_bytes = fs::read(&code_path)
        .map_err(|e| format!("read {}: {e}", code_path.display()))?;
    let ex_bytes = fs::read(&exheader_path)
        .map_err(|e| format!("read {}: {e}", exheader_path.display()))?;
    let segs = parse_exheader_segments(&ex_bytes)?;
    let (disc, _) = discover_program(&code_bytes, &ex_bytes, "ctr")?;

    let closed_entries: HashSet<u32> = disc
        .functions
        .iter()
        .filter(|f| f.closed_static_cfg)
        .map(|f| f.entry)
        .collect();
    let mut ext_set: BTreeSet<u32> = BTreeSet::new();
    for f in &disc.functions {
        if f.closed_static_cfg {
            for &(_, tgt) in &f.direct_calls {
                if !closed_entries.contains(&tgt) {
                    ext_set.insert(tgt);
                }
            }
        }
    }
    let ext_entries: Vec<u32> = ext_set.into_iter().collect();
    let excluded_empty: HashSet<u32> = HashSet::new();
    let ir_funcs = build_ir_from_program(&disc, &code_bytes, None, &excluded_empty);

    let mut compile_opts = CompileOptions::default();
    compile_opts.code_base = segs.text.address;
    compile_opts.jobs = opts.jobs.max(1);
    compile_opts.emit.sample_profile = opts.sample_profile;
    compile_opts.external_access = sm3dl_default_external_access();
    compile_opts.excluded_literal_ranges = sm3dl_default_excluded_literal_ranges();

    let literal_bytes: &[u8] = if segs.text.size > 0 && segs.text.size <= code_bytes.len() {
        &code_bytes[..segs.text.size]
    } else {
        &[]
    };
    let plugin_path = game_dir.join("sm3dl_title_aot.so");
    let plugin_out = compile_program_to_switch_plugin(
        &ir_funcs,
        &ext_entries,
        literal_bytes,
        &plugin_path,
        &compile_opts,
    )?;

    // 4. Finalize SD card tree: resources.o2r, sm3dl.nro, config defaults, dirs.
    println!("[4/4] Writing Switch SD card files...");
    for dir in [&config_dir, &logs_dir, &savedata_dir, &shadercache_dir] {
        fs::create_dir_all(dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
    }

    let o2r_bytes = build_store_zip(&[
        ("shaders/", &[]),
        ("shaders/opengl/", &[]),
        (
            "shaders/opengl/default.shader.glsl",
            EMBEDDED_DEFAULT_SHADER_GLSL,
        ),
    ]);
    fs::write(sm3dl_dir.join("resources.o2r"), &o2r_bytes)
        .map_err(|e| format!("write resources.o2r: {e}"))?;

    let mut nro_copied = false;
    if let Some(ref nro) = opts.nro_path {
        let dest = sm3dl_dir.join("sm3dl.nro");
        if fs::canonicalize(nro).ok() != fs::canonicalize(&dest).ok() {
            fs::copy(nro, &dest).map_err(|e| format!("copy sm3dl.nro: {e}"))?;
        }
        nro_copied = true;
    }

    let version_str = opts
        .version_override
        .clone()
        .or(nro_version)
        .unwrap_or_else(|| "0.1.0".to_string());
    fs::write(sm3dl_dir.join("version.txt"), format!("{version_str}\n").as_bytes())
        .map_err(|e| format!("write version.txt: {e}"))?;

    let build_info = format!(
        "version: {version_str}\n\
         game code: zero-dependency Rust Switch plugin (sm3dl_title_aot.so)\n\
         functions: {}\n\
         plugin mode: 1 (pure-Rust ET_DYN, {} bytes, {} imports)\n",
        plugin_out.total_functions,
        plugin_out.elf_stats.total_bytes,
        plugin_out.elf_stats.import_count,
    );
    fs::write(logs_dir.join("build-info.txt"), build_info.as_bytes())
        .map_err(|e| format!("write logs/build-info.txt: {e}"))?;

    for &(name, contents) in DEFAULT_CONFIG_FILES {
        let cfg_path = config_dir.join(name);
        if !cfg_path.exists() {
            fs::write(&cfg_path, contents.as_bytes())
                .map_err(|e| format!("write config/{name}: {e}"))?;
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    Ok(SwitchSetupSummary {
        sm3dl_dir,
        plugin_path,
        plugin_bytes: plugin_out.elf_stats.total_bytes,
        nro_copied,
        total_functions: plugin_out.total_functions,
        elapsed_secs: elapsed,
    })
}
