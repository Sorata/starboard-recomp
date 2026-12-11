//! `sm3dl-switch-setup`: Zero-dependency `< 1 s` Nintendo Switch SD card setup.
//!
//! Usage:
//!   sm3dl-switch-setup [<dump.3ds|.cci|.cia|.cxi|folder>] [--nro sm3dl.nro] [--out <sd-dir>]
//!
//! If no dump path is passed, searches the current directory (and executable directory)
//! for a single `.3ds`/`.cci`/`.cia`/`.cxi` file so end users can simply drop their dump
//! next to `sm3dl-switch-setup` + `sm3dl.nro` and run it.

use std::env;
use std::ffi::OsString;
use std::path::PathBuf;
use std::process;

use starboard_kit_tools::switch_setup::{
    find_default_nro_named, find_single_dump_in_dir, resolve_game_config, run_switch_setup,
    SwitchSetupOptions,
};
use starboard_kit_tools::ui::{format_count, Theme};

fn print_usage() {
    let theme = Theme::for_stderr();
    let title = resolve_game_config(None)
        .map(|c| c.display_name)
        .unwrap_or_else(|_| "Nintendo Switch Port".to_string());
    eprint!(
        "{}",
        theme.format_banner(
            &title,
            "Zero-dependency Nintendo Switch SD card setup",
        )
    );
    eprintln!(
        "\nUsage:\n\
         \x20 sm3dl-switch-setup [DUMP] [--nro PATH] [--out DIR] [options]\n\n\
         Arguments:\n\
         \x20 DUMP                 Path to your decrypted .3ds, .cci, .cia, .cxi, or extracted folder\n\
         \x20                      (auto-detected if a single dump sits next to this tool)\n\n\
         Options:\n\
         \x20 --nro PATH           Path to dump-free runtime NRO (default: ./<nro_name> next to tool)\n\
         \x20 --out DIR            Output SD card root directory (default: ./sd)\n\
         \x20 --game-config PATH   Override built-in starboard-game.json manifest\n\
         \x20 --supported PATH     Override built-in supported.json hash table\n\
         \x20 --allow-any          Skip supported-version SHA-256 verification\n\
         \x20 --jobs N             Parallel worker threads (default: available CPUs)\n\
         \x20 --version STR        Override version.txt string\n\
         \x20 --aot-sample-profile Emit sampling profiler instrumentation in title AOT plugin\n\
         \x20 -h, --help           Show this help"
    );
}

fn run(raw_args: Vec<OsString>) -> Result<(), String> {
    // Paths may be any bytes the OS allows (not only UTF-8): options are text,
    // a dump path is kept as the OS gave it.
    let args: Vec<String> = raw_args.iter().map(|a| a.to_string_lossy().into_owned()).collect();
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
    let mut game_config_path: Option<PathBuf> = None;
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
            "--game-config" => game_config_path = Some(PathBuf::from(next(&mut i, a)?)),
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
                dump_path = Some(PathBuf::from(raw_args[i].clone()));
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
        let cfg = resolve_game_config(game_config_path.as_deref())?;
        nro_path = find_default_nro_named(exe_dir.as_deref(), &cwd, &cfg.nro_name);
    }

    let out_sd_root = out_dir.unwrap_or_else(|| cwd.join("sd"));
    let summary = run_switch_setup(&SwitchSetupOptions {
        dump_path,
        nro_path,
        out_sd_root: out_sd_root.clone(),
        game_config_path,
        supported_path,
        allow_any,
        jobs,
        sample_profile,
        version_override,
    })?;

    let theme = Theme::for_stdout();
    theme.print_ready(&format!("Ready in {:.2}s", summary.elapsed_secs));
    theme.print_kv(
        "Functions",
        &format!("{} compiled", format_count(summary.total_functions)),
    );
    theme.print_kv(
        "Plugin",
        &format!(
            "{} ({:.1} MB)",
            summary.plugin_path.display(),
            summary.plugin_bytes as f64 / (1024.0 * 1024.0),
        ),
    );
    if summary.nro_copied {
        theme.print_kv(
            "Runtime",
            &format!("{} (included)", summary.sm3dl_dir.join(&summary.nro_name).display()),
        );
        theme.print_kv_accent(
            "Next step",
            &format!(
                "Copy '{}' to the root of your Switch SD card (merge into /{}/)",
                out_sd_root.join("switch").display(),
                summary.sd_dir,
            ),
        );
    } else {
        theme.print_warn(&format!(
            "{} was not found next to this tool. Download {} from GitHub Releases\n        and place it at '{}', then copy '{}' to your Switch SD card.",
            summary.nro_name,
            summary.nro_name,
            summary.sm3dl_dir.join(&summary.nro_name).display(),
            out_sd_root.join("switch").display(),
        ));
    }
    println!();
    Ok(())
}

/// Windows: a program started by a double-click (no arguments) gets its own
/// console window, which closes when the program ends: wait for Enter so the
/// result can be read.
#[cfg(windows)]
fn wait_for_enter_if_started_without_arguments(started_without_arguments: bool) {
    use std::io::{BufRead, Write};
    if started_without_arguments {
        print!("\nPress Enter to close this window.");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        let _ = std::io::stdin().lock().read_line(&mut line);
    }
}

#[cfg(not(windows))]
fn wait_for_enter_if_started_without_arguments(_started_without_arguments: bool) {}

fn main() {
    let raw_args: Vec<OsString> = env::args_os().skip(1).collect();
    let started_without_arguments = raw_args.is_empty();
    let result = run(raw_args);
    if let Err(e) = &result {
        Theme::for_stderr().eprint_err("sm3dl-switch-setup error", e);
    }
    wait_for_enter_if_started_without_arguments(started_without_arguments);
    if result.is_err() {
        process::exit(1);
    }
}
