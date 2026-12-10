//! `starboard-kit-tools`: Zero-dependency Rust CLI replacing all Python build-kit scripts.
//!
//! Subcommands:
//!   check-elf <ELF>
//!   patch-unwind [--self-test] [--compiler CC | --libgcc PATH] [--ar AR] [--member M] --output OUT [-- FLAGS...]
//!   runtime-fingerprint [REPO_DIR]
//!   generated-digest <GENERATED_DIR>
//!   process-manifest --exheader E --code-bin C --romfs-image R [--exefs-dir D] --output O [--expected-code-sha256 H] [--relative-paths]
//!   extract-dump [--check-only] [--supported PATH] <DUMP> [OUT_DIR]
//!   ninja-progress <LOG_FILE> -- <CMD> [ARGS...]

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use starboard_kit_tools::{ctr_extract, fingerprint, manifest, ninja, switch_setup, unwind};

fn print_usage() {
    eprintln!(
        "Usage: starboard-kit-tools <subcommand> [args...]\n\
         Subcommands:\n\
         \x20 setup-switch [DUMP] [--nro N] [--out DIR]         Zero-dep Switch SD card setup (~2s)\n\
         \x20 check-elf <ELF>                                   Verify 0 FEAT_GCS unwind insns\n\
         \x20 patch-unwind [--self-test | --compiler/--libgcc]  Strip FEAT_GCS from unwind-dw2.o\n\
         \x20 runtime-fingerprint [REPO_DIR]                    Compute Switch runtime SHA-256\n\
         \x20 generated-digest <DIR>                            Compute generated C++/H SHA-256\n\
         \x20 process-manifest --exheader ... --output ...      Build CTR process manifest JSON\n\
         \x20 extract-dump [--check-only] [--supported P] D [O] Extract decrypted 3DS dump + icon.jpg\n\
         \x20 ninja-progress <LOG_FILE> -- <CMD> [ARGS...]      Run Ninja with concise live progress"
    );
}

fn cmd_patch_unwind(args: &[String]) -> Result<i32, String> {
    let mut self_test = false;
    let mut check_elf: Option<PathBuf> = None;
    let mut compiler: Option<String> = None;
    let mut ar_tool = String::from("aarch64-none-elf-ar");
    let mut libgcc: Option<PathBuf> = None;
    let mut member = String::from("unwind-dw2.o");
    let mut output: Option<PathBuf> = None;
    let mut extra_flags: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            extra_flags.extend(args[i + 1..].iter().cloned());
            break;
        }
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--self-test" => self_test = true,
            "--check-elf" => check_elf = Some(PathBuf::from(next(&mut i, a)?)),
            "--compiler" => compiler = Some(next(&mut i, a)?),
            "--ar" => ar_tool = next(&mut i, a)?,
            "--libgcc" => libgcc = Some(PathBuf::from(next(&mut i, a)?)),
            "--member" => member = next(&mut i, a)?,
            "--output" => output = Some(PathBuf::from(next(&mut i, a)?)),
            other => extra_flags.push(other.to_string()),
        }
        i += 1;
    }

    if self_test {
        unwind::run_self_test()?;
        return Ok(0);
    }
    if let Some(elf) = check_elf {
        unwind::check_elf_file(&elf)?;
        return Ok(0);
    }
    let out_path = output.ok_or("--output is required unless --self-test or --check-elf is used")?;
    let libgcc_path = if let Some(p) = libgcc {
        p
    } else if let Some(cc) = compiler {
        unwind::resolve_libgcc(&cc, &extra_flags)?
    } else {
        return Err("either --compiler or --libgcc is required".into());
    };
    let raw = unwind::extract_ar_member(&ar_tool, &libgcc_path, &member)?;
    let (patched, mrs_n, popm_n) = unwind::patch_elf_gcs_instructions(&raw)?;
    unwind::write_if_changed(&out_path, &patched)?;
    println!(
        "patch-switch-libgcc-unwind: {}({member}) -> {} (patched {mrs_n} gcspr_el0 MRS, {popm_n} gcspopm)",
        libgcc_path.display(),
        out_path.display()
    );
    Ok(0)
}

fn cmd_process_manifest(args: &[String]) -> Result<i32, String> {
    let mut exheader: Option<PathBuf> = None;
    let mut code_bin: Option<PathBuf> = None;
    let mut romfs_image: Option<PathBuf> = None;
    let mut exefs_dir: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut expected_sha: Option<String> = None;
    let mut relative_paths = false;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--exheader" => exheader = Some(PathBuf::from(next(&mut i, a)?)),
            "--code-bin" => code_bin = Some(PathBuf::from(next(&mut i, a)?)),
            "--romfs-image" => romfs_image = Some(PathBuf::from(next(&mut i, a)?)),
            "--exefs-dir" => exefs_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--output" => output = Some(PathBuf::from(next(&mut i, a)?)),
            "--expected-code-sha256" => expected_sha = Some(next(&mut i, a)?),
            "--relative-paths" => relative_paths = true,
            other => return Err(format!("unknown argument for process-manifest: {other}")),
        }
        i += 1;
    }

    let exheader = exheader.ok_or("missing --exheader")?;
    let code_bin = code_bin.ok_or("missing --code-bin")?;
    let romfs_image = romfs_image.ok_or("missing --romfs-image")?;
    let output = output.ok_or("missing --output")?;

    let built = manifest::build_process_manifest(
        &exheader,
        &code_bin,
        &romfs_image,
        exefs_dir.as_deref(),
        relative_paths,
    )?;
    if let Some(ref exp) = expected_sha {
        if !built.code_sha256.eq_ignore_ascii_case(exp) {
            return Err(format!(
                "code.bin SHA-256 mismatch: expected {exp}, got {}",
                built.code_sha256
            ));
        }
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    fs::write(&output, built.json.as_bytes())
        .map_err(|e| format!("write {}: {e}", output.display()))?;
    println!(
        "SM3DL process manifest: entry=0x{:08x} segments={} output={}",
        built.entrypoint,
        built.segment_count,
        output.display()
    );
    Ok(0)
}

fn cmd_extract_dump(args: &[String]) -> Result<i32, String> {
    let mut check_only = false;
    let mut allow_any = false;
    let mut supported: Option<PathBuf> = None;
    let mut positional: Vec<String> = Vec::new();
    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        match a {
            "--check-only" => check_only = true,
            "--allow-any" => allow_any = true,
            "--supported" => {
                i += 1;
                supported = Some(PathBuf::from(
                    args.get(i).ok_or("missing argument for --supported")?,
                ));
            }
            other => positional.push(other.to_string()),
        }
        i += 1;
    }
    let supported_path = supported.unwrap_or_else(|| PathBuf::from("kit/supported.json"));
    if check_only {
        if positional.len() != 1 {
            return Err("usage: extract-dump --check-only [--supported PATH] <DUMP>".into());
        }
        ctr_extract::check_only_dump(Path::new(&positional[0]), &supported_path)?;
        return Ok(0);
    }
    if positional.len() != 2 {
        return Err(
            "usage: extract-dump [--supported PATH | --allow-any] <DUMP> <OUT_DIR>".into(),
        );
    }
    ctr_extract::extract_dump_opt(
        Path::new(&positional[0]),
        Path::new(&positional[1]),
        if allow_any {
            None
        } else {
            Some(supported_path.as_path())
        },
    )?;
    Ok(0)
}

fn cmd_ninja_progress(args: &[String]) -> Result<i32, String> {
    let Some(sep) = args.iter().position(|a| a == "--") else {
        eprintln!("usage: ninja-progress LOG_FILE -- ninja [args...]");
        return Ok(64);
    };
    if sep != 1 || sep + 1 >= args.len() {
        eprintln!("usage: ninja-progress LOG_FILE -- ninja [args...]");
        return Ok(64);
    }
    ninja::run_ninja_progress(Path::new(&args[0]), &args[sep + 1..])
}

fn cmd_setup_switch(args: &[String]) -> Result<i32, String> {
    let cwd = env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()));
    let mut dump_path: Option<PathBuf> = None;
    let mut nro_path: Option<PathBuf> = None;
    let mut out_dir: Option<PathBuf> = None;
    let mut supported_path: Option<PathBuf> = None;
    let mut allow_any = false;
    let mut sample_profile = false;
    let mut version_override: Option<String> = None;
    let mut jobs = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |idx: &mut usize, flag: &str| -> Result<String, String> {
            *idx += 1;
            args.get(*idx)
                .cloned()
                .ok_or_else(|| format!("missing argument for {flag}"))
        };
        match a {
            "--nro" => nro_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--out" | "-o" => out_dir = Some(PathBuf::from(next(&mut i, a)?)),
            "--supported" => supported_path = Some(PathBuf::from(next(&mut i, a)?)),
            "--allow-any" => allow_any = true,
            "--aot-sample-profile" => sample_profile = true,
            "--version" => version_override = Some(next(&mut i, a)?),
            "--jobs" | "-j" => {
                jobs = next(&mut i, a)?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --jobs: {e}"))?;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option for setup-switch: {other}"));
            }
            pos => {
                if dump_path.is_some() {
                    return Err(format!("unexpected extra argument for setup-switch: {pos}"));
                }
                dump_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let dump_path = match dump_path {
        Some(p) => p,
        None => switch_setup::find_single_dump_in_dir(&cwd)?
            .ok_or("usage: starboard-kit-tools setup-switch <DUMP> [--nro sm3dl.nro] [--out DIR]")?,
    };
    if nro_path.is_none() {
        nro_path = switch_setup::find_default_nro(exe_dir.as_deref(), &cwd);
    }
    let out_sd_root = out_dir.unwrap_or_else(|| cwd.join("sd"));
    let summary = switch_setup::run_switch_setup(&switch_setup::SwitchSetupOptions {
        dump_path,
        nro_path,
        out_sd_root,
        supported_path,
        allow_any,
        jobs,
        sample_profile,
        version_override,
    })?;
    println!(
        "setup-switch complete in {:.2}s ({} functions, {:.1} MB plugin -> {})",
        summary.elapsed_secs,
        summary.total_functions,
        summary.plugin_bytes as f64 / (1024.0 * 1024.0),
        summary.plugin_path.display()
    );
    Ok(0)
}

fn run() -> Result<i32, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_usage();
        return Ok(0);
    }
    let sub = args[0].as_str();
    let rest = &args[1..];
    match sub {
        "setup-switch" => cmd_setup_switch(rest),
        "check-elf" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools check-elf <ELF>".into());
            }
            unwind::check_elf_file(Path::new(&rest[0]))?;
            Ok(0)
        }
        "patch-unwind" => cmd_patch_unwind(rest),
        "runtime-fingerprint" => {
            let repo = rest
                .first()
                .map(PathBuf::from)
                .unwrap_or_else(|| PathBuf::from("."));
            let fp = fingerprint::compute_runtime_fingerprint(&repo)?;
            println!("{fp}");
            Ok(0)
        }
        "generated-digest" => {
            if rest.len() != 1 {
                return Err("usage: starboard-kit-tools generated-digest <DIR>".into());
            }
            let d = fingerprint::compute_generated_digest(Path::new(&rest[0]))?;
            println!("{d}");
            Ok(0)
        }
        "process-manifest" => cmd_process_manifest(rest),
        "extract-dump" => cmd_extract_dump(rest),
        "ninja-progress" => cmd_ninja_progress(rest),
        other => Err(format!("unknown subcommand: {other} (run with --help)")),
    }
}

fn main() {
    match run() {
        Ok(code) => process::exit(code),
        Err(e) => {
            eprintln!("{e}");
            process::exit(1);
        }
    }
}
