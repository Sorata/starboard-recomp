//! `sm3dl-switch-setup`: Zero-dependency ~2-second Nintendo Switch SD card setup.
//!
//! Usage:
//!   sm3dl-switch-setup [<dump.3ds|.cci|.cia|.cxi|folder>] [--nro sm3dl.nro] [--out <sd-dir>]
//!
//! If no dump path is passed, searches the current directory (and executable directory)
//! for a single `.3ds`/`.cci`/`.cia`/`.cxi` file so end users can simply drop their dump
//! next to `sm3dl-switch-setup` + `sm3dl.nro` and run it.

use std::env;
use std::path::PathBuf;
use std::process;

use starboard_kit_tools::switch_setup::{
    find_default_nro, find_single_dump_in_dir, run_switch_setup, SwitchSetupOptions,
};

fn print_usage() {
    eprintln!(
        "sm3dl-switch-setup — zero-dependency Nintendo Switch SD card setup\n\n\
         Usage:\n\
         \x20 sm3dl-switch-setup [DUMP] [--nro PATH] [--out DIR] [options]\n\n\
         Arguments:\n\
         \x20 DUMP                 Path to your decrypted .3ds, .cci, .cia, .cxi, or extracted folder\n\
         \x20                      (auto-detected if a single dump sits next to this tool)\n\n\
         Options:\n\
         \x20 --nro PATH           Path to dump-free sm3dl.nro (default: ./sm3dl.nro next to tool)\n\
         \x20 --out DIR            Output SD card root directory (default: ./sd)\n\
         \x20 --supported PATH     Override built-in supported.json hash table\n\
         \x20 --allow-any          Skip supported-version SHA-256 verification\n\
         \x20 --jobs N             Parallel worker threads (default: available CPUs)\n\
         \x20 --version STR        Override version.txt string\n\
         \x20 --aot-sample-profile Emit sampling profiler instrumentation in sm3dl_title_aot.so\n\
         \x20 -h, --help           Show this help"
    );
}

fn run() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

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
                return Err(format!("unknown option: {other} (run with --help)"));
            }
            pos => {
                if dump_path.is_some() {
                    return Err(format!("unexpected extra argument: {pos}"));
                }
                dump_path = Some(PathBuf::from(pos));
            }
        }
        i += 1;
    }

    let dump_path = match dump_path {
        Some(p) => p,
        None => {
            let found = find_single_dump_in_dir(&cwd)?.or_else(|| {
                exe_dir
                    .as_deref()
                    .and_then(|d| find_single_dump_in_dir(d).ok().flatten())
            });
            found.ok_or_else(|| {
                "no game dump supplied or found in the current folder.\n\
                 Pass your decrypted .3ds / .cci / .cia / .cxi file:\n\
                 \x20 sm3dl-switch-setup <path-to-your-dump.3ds>"
                    .to_string()
            })?
        }
    };

    if nro_path.is_none() {
        nro_path = find_default_nro(exe_dir.as_deref(), &cwd);
    }

    let out_sd_root = out_dir.unwrap_or_else(|| cwd.join("sd"));
    let summary = run_switch_setup(&SwitchSetupOptions {
        dump_path,
        nro_path,
        out_sd_root: out_sd_root.clone(),
        supported_path,
        allow_any,
        jobs,
        sample_profile,
        version_override,
    })?;

    println!(
        "\nDone in {:.2}s! Compiled {} functions -> {} ({:.1} MB).",
        summary.elapsed_secs,
        summary.total_functions,
        summary.plugin_path.display(),
        summary.plugin_bytes as f64 / (1024.0 * 1024.0),
    );
    if summary.nro_copied {
        println!(
            "Copy '{}' to the root of your Switch SD card (merge into /switch/sm3dl/).",
            out_sd_root.join("switch").display()
        );
    } else {
        println!(
            "Note: sm3dl.nro was not found next to this tool. Download sm3dl.nro from GitHub Releases\n\
             and place it at '{}', then copy '{}' to your Switch SD card.",
            summary.sm3dl_dir.join("sm3dl.nro").display(),
            out_sd_root.join("switch").display()
        );
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("sm3dl-switch-setup error: {e}");
        process::exit(1);
    }
}
