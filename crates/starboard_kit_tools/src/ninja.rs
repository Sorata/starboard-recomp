//! Run Ninja while recording the full log and printing concise live progress.
//!
//! Pure-Rust drop-in replacement for `kit/ninja_progress.py`.

use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, Write};
use std::path::Path;
use std::process::{Command, Stdio};
use std::time::Instant;

fn fmt_elapsed(secs: f64) -> String {
    let total = secs.max(0.0) as u64;
    format!("{}m {:02}s", total / 60, total % 60)
}

fn stage_hint(desc: &str) -> &'static str {
    let lower = desc.to_ascii_lowercase();
    if lower.contains("sm3dl_native_game.nro") || lower.contains("elf2nro") {
        "packaging sm3dl.nro"
    } else if lower.contains("linking cxx executable") || lower.contains("linking c executable") {
        "linking sm3dl_native_game.elf"
    } else if lower.contains("linking cxx static library") {
        "archiving game code"
    } else if lower.contains("cmake_pch") {
        "building precompiled header"
    } else {
        ""
    }
}

fn parse_progress(line: &str) -> Option<(u64, u64, &str)> {
    let rest = line.strip_prefix('[')?;
    let slash = rest.find('/')?;
    let close = rest[slash + 1..].find(']')? + slash + 1;
    let done: u64 = rest[..slash].parse().ok()?;
    let total: u64 = rest[slash + 1..close].parse().ok()?;
    let desc = rest[close + 1..].trim_start();
    Some((done, total, desc))
}

fn is_error_line(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("fatal error:")
        || lower.contains("undefined reference")
        || lower.contains("failed:")
        || lower.contains(" error:")
        || lower.starts_with("error:")
}

fn looks_like_oom(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    lower.contains("killed signal terminated program")
        || lower.contains("virtual memory exhausted")
        || lower.contains("cannot allocate memory")
        || lower.contains("out of memory")
}

fn print_failure_excerpt(log_path: &Path, rc: i32) {
    let Ok(bytes) = fs::read(log_path) else { return };
    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let mut printed = false;
    for (idx, line) in lines.iter().enumerate() {
        if is_error_line(line) {
            let start = idx.saturating_sub(2);
            let end = (idx + 25).min(lines.len());
            for l in &lines[start..end] {
                eprintln!("{l}");
            }
            printed = true;
            break;
        }
    }
    if !printed && !lines.is_empty() {
        let start = lines.len().saturating_sub(30);
        for l in &lines[start..] {
            eprintln!("{l}");
        }
    }
    if rc == 137 || looks_like_oom(&text) {
        eprintln!(
            "\nHint: the compiler ran out of memory. Re-run with fewer parallel jobs \
             (for example JOBS=2) or raise your Docker/Podman VM memory to 8 GB+ \
             (see kit/README.md). Previously compiled files are kept."
        );
    }
}

pub fn run_ninja_progress(log_path: &Path, cmd: &[String]) -> Result<i32, String> {
    if cmd.is_empty() {
        return Err("missing command after '--'".into());
    }
    if let Some(parent) = log_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("mkdir {}: {e}", parent.display()))?;
        }
    }
    let mut log_file =
        File::create(log_path).map_err(|e| format!("create {}: {e}", log_path.display()))?;

    let mut child = Command::new(&cmd[0])
        .args(&cmd[1..])
        .env("NINJA_STATUS", "[%f/%t] ")
        .env("CLICOLOR", "0")
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("spawn {}: {e}", cmd[0]))?;

    // Drain stderr in a background thread so pipes never deadlock.
    let stderr_pipe = child.stderr.take().unwrap();
    let stderr_handle = std::thread::spawn(move || {
        let mut buf = Vec::new();
        let mut r = stderr_pipe;
        let _ = io::Read::read_to_end(&mut r, &mut buf);
        buf
    });

    let is_tty = std::io::IsTerminal::is_terminal(&io::stdout());
    let start = Instant::now();
    let mut last_print = 0.0f64;
    let mut last_bucket: i64 = -1;
    let mut last_hint = "";
    let mut printed_tty = false;
    let mut saw_progress = false;
    let mut saw_up_to_date = false;

    let stdout_pipe = child.stdout.take().unwrap();
    let mut reader = BufReader::new(stdout_pipe);
    let mut raw_buf = Vec::new();
    let mut stdout = io::stdout();

    loop {
        raw_buf.clear();
        let n = reader
            .read_until(b'\n', &mut raw_buf)
            .map_err(|e| format!("read ninja stdout: {e}"))?;
        if n == 0 {
            break;
        }
        let _ = log_file.write_all(&raw_buf);
        let line_str = String::from_utf8_lossy(&raw_buf);
        let line = line_str.trim_end_matches(['\r', '\n']);
        if line.contains("ninja: no work to do.") {
            saw_up_to_date = true;
            continue;
        }
        let Some((done, total, desc)) = parse_progress(line) else {
            continue;
        };
        if total == 0 || done == 0 {
            continue;
        }
        saw_progress = true;
        let now = start.elapsed().as_secs_f64();
        let pct = (done * 100) / total;
        let hint = stage_hint(desc);
        let elapsed = fmt_elapsed(now);
        let width = total.to_string().len();
        let msg = if hint.is_empty() {
            format!("  [{done:>width$}/{total}] {pct:3}%  {elapsed}")
        } else {
            format!("  [{done:>width$}/{total}] {pct:3}%  {elapsed} ({hint})")
        };

        if is_tty {
            if done == total || done == 1 || hint != last_hint || (now - last_print) >= 0.5 {
                let _ = write!(stdout, "\r{msg:<72}");
                let _ = stdout.flush();
                printed_tty = true;
                last_print = now;
                last_hint = hint;
            }
        } else {
            let bucket = (pct / 10) as i64;
            if done == 1
                || done == total
                || bucket > last_bucket
                || (!hint.is_empty() && hint != last_hint)
                || (now - last_print) >= 15.0
            {
                let _ = writeln!(stdout, "{msg}");
                let _ = stdout.flush();
                last_print = now;
                if bucket > last_bucket {
                    last_bucket = bucket;
                }
                last_hint = hint;
            }
        }
    }

    let stderr_bytes = stderr_handle.join().unwrap_or_default();
    if !stderr_bytes.is_empty() {
        let _ = log_file.write_all(&stderr_bytes);
    }
    let _ = log_file.flush();
    let status = child.wait().map_err(|e| format!("wait ninja: {e}"))?;
    let rc = status.code().unwrap_or(1);

    if printed_tty {
        let _ = writeln!(stdout);
        let _ = stdout.flush();
    } else if saw_up_to_date && !saw_progress {
        let _ = writeln!(stdout, "  Up to date (nothing to recompile).");
        let _ = stdout.flush();
    }

    if rc != 0 {
        print_failure_excerpt(log_path, rc);
    }
    Ok(rc)
}
