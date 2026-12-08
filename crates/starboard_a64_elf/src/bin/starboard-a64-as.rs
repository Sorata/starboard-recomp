//! Parallel AArch64 `.S` -> ELF64 `.o` assembler CLI (`starboard-a64-as`).
//!
//! Usage:
//!   starboard-a64-as [-o OUT.o] IN.S
//!   starboard-a64-as --batch PAIRS_FILE [--jobs N]
//!
//! Each line of PAIRS_FILE is `INPUT_S|OUTPUT_O`.

use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use starboard_a64_elf::assemble_gas_to_elf64;

fn assemble_one(src_path: &PathBuf, out_path: &PathBuf) -> Result<(), String> {
    let text = fs::read_to_string(src_path)
        .map_err(|e| format!("read {}: {e}", src_path.display()))?;
    let elf = assemble_gas_to_elf64(&text)
        .map_err(|e| format!("{}: {e}", src_path.display()))?;
    fs::write(out_path, &elf)
        .map_err(|e| format!("write {}: {e}", out_path.display()))?;
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("Usage: starboard-a64-as [-o OUT.o] IN.S | --batch PAIRS [--jobs N]");
        return;
    }
    let mut out_path: Option<PathBuf> = None;
    let mut in_path: Option<PathBuf> = None;
    let mut batch_path: Option<PathBuf> = None;
    let mut jobs: usize = thread::available_parallelism().map(|n| n.get()).unwrap_or(1);

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" => {
                i += 1;
                out_path = Some(PathBuf::from(args.get(i).expect("-o requires path")));
            }
            "--batch" => {
                i += 1;
                batch_path = Some(PathBuf::from(args.get(i).expect("--batch requires path")));
            }
            "-j" | "--jobs" => {
                i += 1;
                jobs = args.get(i).expect("--jobs requires N").parse().expect("invalid --jobs");
            }
            // Accept and ignore common GNU as compatibility flags (-EL, -march=..., -mabi=..., -c).
            "-EL" | "-c" => {}
            s if s.starts_with("-march=") || s.starts_with("-mabi=") => {}
            s if s.starts_with('-') => {
                eprintln!("starboard-a64-as: unknown flag '{s}'");
                process::exit(2);
            }
            s => {
                in_path = Some(PathBuf::from(s));
            }
        }
        i += 1;
    }

    if let Some(bp) = batch_path {
        let content = fs::read_to_string(&bp).unwrap_or_else(|e| {
            eprintln!("read {}: {e}", bp.display());
            process::exit(1);
        });
        let pairs: Vec<(PathBuf, PathBuf)> = content
            .lines()
            .filter_map(|line| {
                let l = line.trim();
                if l.is_empty() {
                    return None;
                }
                let (a, b) = l.split_once('|')?;
                Some((PathBuf::from(a), PathBuf::from(b)))
            })
            .collect();
        let next_idx = AtomicUsize::new(0);
        let first_err: Mutex<Option<String>> = Mutex::new(None);
        let workers = jobs.max(1).min(pairs.len().max(1));
        thread::scope(|s| {
            for _ in 0..workers {
                s.spawn(|| loop {
                    if first_err.lock().unwrap().is_some() {
                        break;
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= pairs.len() {
                        break;
                    }
                    let (ref src, ref dst) = pairs[idx];
                    if let Err(e) = assemble_one(src, dst) {
                        let mut guard = first_err.lock().unwrap();
                        if guard.is_none() {
                            *guard = Some(e);
                        }
                        break;
                    }
                });
            }
        });
        if let Some(err) = first_err.into_inner().unwrap() {
            eprintln!("starboard-a64-as: {err}");
            process::exit(1);
        }
        return;
    }

    let src = in_path.unwrap_or_else(|| {
        eprintln!("usage: starboard-a64-as [-o OUT.o] IN.S | --batch PAIRS [--jobs N]");
        process::exit(2);
    });
    let dst = out_path.unwrap_or_else(|| src.with_extension("o"));
    if let Err(e) = assemble_one(&src, &dst) {
        eprintln!("starboard-a64-as: {e}");
        process::exit(1);
    }
}
