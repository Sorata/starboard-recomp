//! Multi-shard parallel ARM32 -> AArch64 ELF64 `.o` compiler driver.
//!
//! Uses `std::thread::scope` (zero external crates) with largest-shard-first
//! scheduling, emitting `.o` files directly via `starboard_a64_elf` plus the
//! C++ dispatch registry (`sm3dl_whole_aot_generated.{h,_internal.h,.cpp}`)
//! and `whole_aot_cpp_manifest.json`.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use starboard_a64_elf::builder::A64ObjectBuilder;
use starboard_arm32::sha256::sha256_hex;

use crate::abi::{sm3dl_default_external_access, ExternalAccess};
use crate::emitter::{EmitConfig, FnEmitter, ShardContext, ShardScratch};
use crate::helpers::emit_fast_dispatch_helpers;
use crate::ir::{IrFunction, LiteralImage};
use crate::liveness::compute_interprocedural_flags;
use crate::program_info::compute_asm_program_info;
use crate::registry::{
    build_dispatch_table_data, emit_dispatch_tables_elf, render_header, render_internal_header,
    render_manifest_json, render_registry_source, DispatchTableData, ShardManifestRecord,
    HEADER_NAME, INTERNAL_HEADER_NAME, MANIFEST_NAME, SOURCE_NAME,
};

/// Exact port of `whole_aot_cpp.py::_stable_shard_index`.
#[inline]
pub fn stable_shard_index(entry: u32, shard_count: usize) -> usize {
    let mixed = ((entry >> 2) as u64).wrapping_mul(0x9E37_79B1u64) & 0xFFFF_FFFF;
    ((mixed * (shard_count as u64)) >> 32) as usize
}

/// Partition functions into `shard_count` deterministic buckets.
pub fn partition_shards(functions: &[IrFunction], shard_count: usize) -> Vec<Vec<usize>> {
    let n = shard_count.max(1);
    let mut buckets = vec![Vec::new(); n];
    for (i, f) in functions.iter().enumerate() {
        buckets[stable_shard_index(f.entry, n)].push(i);
    }
    buckets
}

/// Options controlling whole-program AOT compilation to direct ELF64 `.o` shards.
#[derive(Debug, Clone)]
pub struct CompileOptions {
    pub shard_count: usize,
    pub jobs: usize,
    pub emit: EmitConfig,
    /// Optional game-specific external function access summaries (defaults to SM3DL).
    pub external_access: HashMap<u32, ExternalAccess>,
    /// Optional `(start, length)` excluded literal ranges (e.g., host-patched text words).
    pub excluded_literal_ranges: Vec<(u32, u32)>,
    /// Code base address in guest memory (default 0x00100000 for 3DS CTR).
    pub code_base: u32,
}

impl Default for CompileOptions {
    fn default() -> Self {
        Self {
            shard_count: 16,
            jobs: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4),
            emit: EmitConfig::default(),
            external_access: sm3dl_default_external_access(),
            excluded_literal_ranges: Vec::new(),
            code_base: 0x0010_0000,
        }
    }
}

/// Result of compiling all shards + C++ dispatch registry.
#[derive(Debug)]
pub struct CompileOutput {
    pub shard_files: Vec<PathBuf>,
    pub total_functions: usize,
    pub total_instructions: usize,
    pub total_elf_bytes: usize,
    pub folded_literals: usize,
    pub fast_dispatch: bool,
}

/// Compile a single shard of functions directly into ELF64 relocatable object bytes.
pub fn compile_shard_to_elf(
    shard_idx: usize,
    functions: &[IrFunction],
    indices: &[usize],
    ctx: &ShardContext<'_>,
    emit_fast_dispatch: bool,
    dispatch_tables: Option<&DispatchTableData>,
) -> Result<(Vec<u8>, usize), String> {
    let mut obj = A64ObjectBuilder::new();
    obj.resolve_hidden_intra_section = true;
    let mut scratch = ShardScratch::new();

    for &fn_idx in indices {
        let func = &functions[fn_idx];
        let emitter = FnEmitter::new(func, ctx, &mut obj, &mut scratch);
        emitter.emit_function();
    }

    // Emit shard-local cold helpers & hi16 trampolines in the same `.text` section.
    scratch.helpers.emit_all(&mut obj);

    // On shard 0, emit fast-ABI indirect dispatch & outer-loop helpers when enabled,
    // plus the binary dispatch tables (.data.rel.ro + .rodata) so sm3dl_whole_aot_generated.cpp
    // stays ~4 KB regardless of function count.
    if shard_idx == 0 {
        if emit_fast_dispatch {
            emit_fast_dispatch_helpers(&mut obj);
        }
        if let Some(dt) = dispatch_tables {
            emit_dispatch_tables_elf(&mut obj, functions, dt, emit_fast_dispatch);
        }
    }

    let bytes = obj.finish_elf64()?;
    Ok((bytes, scratch.folded_literals.len()))
}

/// Compile an entire program into `sm3dl_whole_aot_shard_XX.o` + C++ registry + manifest.
pub fn compile_program_to_dir(
    functions: &[IrFunction],
    external_entries: &[u32],
    code_bytes: &[u8],
    program_sha256: &str,
    selection_sha256: &str,
    out_dir: &Path,
    opts: &CompileOptions,
) -> Result<CompileOutput, String> {
    fs::create_dir_all(out_dir).map_err(|e| format!("create out_dir {}: {e}", out_dir.display()))?;

    let mut cfg = opts.emit;
    let fast_dispatch = !cfg.block_entry_hooks && cfg.lean_stats && cfg.fast_indirect;
    cfg.omit_cpp_wrapper = fast_dispatch;

    let function_symbols: HashMap<u32, String> =
        functions.iter().map(|f| (f.entry, f.symbol.clone())).collect();
    let function_entries: HashSet<u32> = functions.iter().map(|f| f.entry).collect();
    let external_set: HashSet<u32> = external_entries.iter().copied().collect();

    let lit_img = if cfg.fold_literals && !code_bytes.is_empty() {
        Some(LiteralImage::with_excluded(
            opts.code_base,
            code_bytes,
            opts.excluded_literal_ranges.clone(),
        ))
    } else {
        None
    };

    // Global interprocedural flag liveness, program info, and sorted dispatch table.
    let callee_flags = compute_interprocedural_flags(functions, &external_set, cfg.block_entry_hooks);
    let program_info = compute_asm_program_info(functions, &external_set, function_entries.clone());
    let dispatch_data = build_dispatch_table_data(functions);

    let shard_ctx = ShardContext {
        cfg,
        function_symbols: &function_symbols,
        function_entries: &function_entries,
        external_entries: &external_set,
        external_access: &opts.external_access,
        literal_image: lit_img.as_ref(),
        callee_flags: Some(&callee_flags),
        program_info: Some(&program_info),
    };

    let shard_count = opts.shard_count.max(1);
    let buckets = partition_shards(functions, shard_count);

    // Schedule largest shards first for optimal load balancing across worker threads.
    let mut order: Vec<usize> = (0..shard_count).collect();
    order.sort_by(|&a, &b| {
        let wa: usize = buckets[a].iter().map(|&i| functions[i].insn_count()).sum();
        let wb: usize = buckets[b].iter().map(|&i| functions[i].insn_count()).sum();
        wb.cmp(&wa).then_with(|| a.cmp(&b))
    });

    let num_workers = opts.jobs.max(1).min(shard_count);
    let next_task = AtomicUsize::new(0);
    let mut shard_results: Vec<Option<Result<(Vec<u8>, usize), String>>> =
        (0..shard_count).map(|_| None).collect();

    if num_workers == 1 {
        for &sidx in &order {
            shard_results[sidx] = Some(compile_shard_to_elf(
                sidx,
                functions,
                &buckets[sidx],
                &shard_ctx,
                fast_dispatch,
                if sidx == 0 { Some(&dispatch_data) } else { None },
            ));
        }
    } else {
        let slot_mutexes: Vec<std::sync::Mutex<Option<Result<(Vec<u8>, usize), String>>>> =
            (0..shard_count).map(|_| std::sync::Mutex::new(None)).collect();
        std::thread::scope(|scope| {
            let order_ref = &order;
            let buckets_ref = &buckets;
            let ctx_ref = &shard_ctx;
            let dt_ref = &dispatch_data;
            let next_ref = &next_task;
            let slots_ref = &slot_mutexes;
            for _ in 0..num_workers {
                scope.spawn(move || loop {
                    let pos = next_ref.fetch_add(1, Ordering::Relaxed);
                    if pos >= order_ref.len() {
                        break;
                    }
                    let sidx = order_ref[pos];
                    let res = compile_shard_to_elf(
                        sidx,
                        functions,
                        &buckets_ref[sidx],
                        ctx_ref,
                        fast_dispatch,
                        if sidx == 0 { Some(dt_ref) } else { None },
                    );
                    *slots_ref[sidx].lock().unwrap() = Some(res);
                });
            }
        });
        for (i, m) in slot_mutexes.into_iter().enumerate() {
            shard_results[i] = m.into_inner().unwrap();
        }
    }

    // Write shard `.o` files (and remove any stale `.S` / `.cpp` shard files for same index).
    let mut file_hashes: BTreeMap<String, String> = BTreeMap::new();
    let mut shard_records: Vec<ShardManifestRecord> = Vec::with_capacity(shard_count);
    let mut shard_files: Vec<PathBuf> = Vec::with_capacity(shard_count);
    let mut total_elf_bytes = 0usize;
    let mut folded_literals = 0usize;
    let mut total_instructions = 0usize;

    for sidx in 0..shard_count {
        let (elf_bytes, folded) = shard_results[sidx]
            .take()
            .unwrap()?;
        let fname = format!("sm3dl_whole_aot_shard_{sidx:02}.o");
        let fpath = out_dir.join(&fname);
        write_if_changed(&fpath, &elf_bytes)?;
        // Clean up any stale `.S` or `.cpp` for this shard slot to avoid dual compilation in CMake.
        let stale_s = out_dir.join(format!("sm3dl_whole_aot_shard_{sidx:02}.S"));
        if stale_s.exists() {
            let _ = fs::remove_file(&stale_s);
        }
        let stale_cpp = out_dir.join(format!("sm3dl_whole_aot_shard_{sidx:02}.cpp"));
        if stale_cpp.exists() {
            let _ = fs::remove_file(&stale_cpp);
        }

        file_hashes.insert(fname.clone(), sha256_hex(&elf_bytes));
        total_elf_bytes += elf_bytes.len();
        folded_literals += folded;

        let entries: Vec<u32> = buckets[sidx].iter().map(|&i| functions[i].entry).collect();
        let insns: usize = buckets[sidx].iter().map(|&i| functions[i].insn_count()).sum();
        total_instructions += insns;
        shard_records.push(ShardManifestRecord {
            file: fname,
            entries,
            instructions: insns,
        });
        shard_files.push(fpath);
    }

    // Remove any higher-numbered stale shards from previous runs with larger shard_count.
    if let Ok(rd) = fs::read_dir(out_dir) {
        for ent in rd.flatten() {
            let name = ent.file_name();
            let Some(ns) = name.to_str() else { continue };
            if let Some(rest) = ns.strip_prefix("sm3dl_whole_aot_shard_") {
                if let Some(num_str) = rest
                    .strip_suffix(".o")
                    .or_else(|| rest.strip_suffix(".S"))
                    .or_else(|| rest.strip_suffix(".cpp"))
                {
                    if let Ok(idx) = num_str.parse::<usize>() {
                        if idx >= shard_count {
                            let _ = fs::remove_file(ent.path());
                        }
                    }
                }
            }
        }
    }

    // Emit C++ header, internal header, and constant-size dispatch registry source.
    let header_src = render_header();
    let internal_src = render_internal_header();
    let registry_src = render_registry_source(&dispatch_data, fast_dispatch, cfg.vfp_mode != 0);

    write_if_changed(&out_dir.join(HEADER_NAME), header_src.as_bytes())?;
    write_if_changed(&out_dir.join(INTERNAL_HEADER_NAME), internal_src.as_bytes())?;
    write_if_changed(&out_dir.join(SOURCE_NAME), registry_src.as_bytes())?;

    file_hashes.insert(HEADER_NAME.to_string(), sha256_hex(header_src.as_bytes()));
    file_hashes.insert(
        INTERNAL_HEADER_NAME.to_string(),
        sha256_hex(internal_src.as_bytes()),
    );
    file_hashes.insert(SOURCE_NAME.to_string(), sha256_hex(registry_src.as_bytes()));

    let code_sha256 = if code_bytes.is_empty() {
        String::new()
    } else {
        sha256_hex(code_bytes)
    };

    let manifest_json = render_manifest_json(
        program_sha256,
        selection_sha256,
        &code_sha256,
        shard_count,
        &shard_records,
        functions,
        external_entries,
        &file_hashes,
        true,
    );
    write_if_changed(&out_dir.join(MANIFEST_NAME), manifest_json.as_bytes())?;

    Ok(CompileOutput {
        shard_files,
        total_functions: functions.len(),
        total_instructions,
        total_elf_bytes,
        folded_literals,
        fast_dispatch,
    })
}

fn write_if_changed(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Ok(existing) = fs::read(path) {
        if existing == data {
            return Ok(());
        }
    }
    fs::write(path, data).map_err(|e| format!("write {}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::{EdgeKind, IrBlock, IrEdge, IrInsn};

    #[test]
    fn test_stable_shard_index_matches_python() {
        assert_eq!(stable_shard_index(0x0010_0000, 16), 14);
        assert_eq!(stable_shard_index(0x0010_0004, 16), 8);
    }

    #[test]
    fn test_compile_minimal_leaf_and_framed_to_elf() {
        let leaf = IrFunction {
            name: "fn_00100000".into(),
            symbol: "ExecuteFunction_00100000".into(),
            entry: 0x0010_0000,
            blocks: vec![IrBlock {
                pc: 0x0010_0000,
                end_pc: 0x0010_0008,
                insns: vec![
                    IrInsn { pc: 0x0010_0000, raw: 0xE280_0001 },
                    IrInsn { pc: 0x0010_0004, raw: 0xE12F_FF1E },
                ],
                successors: vec![IrEdge {
                    kind: EdgeKind::Return,
                    site: 0x0010_0004,
                    target: None,
                    has_cond: false,
                }],
            }],
            resume_entries: vec![0x0010_0000],
            dispatch_entries: vec![0x0010_0000],
            direct_calls: vec![],
        };
        let framed = IrFunction {
            name: "fn_00100010".into(),
            symbol: "ExecuteFunction_00100010".into(),
            entry: 0x0010_0010,
            blocks: vec![
                IrBlock {
                    pc: 0x0010_0010,
                    end_pc: 0x0010_0018,
                    insns: vec![
                        IrInsn { pc: 0x0010_0010, raw: 0xE350_0000 },
                        IrInsn { pc: 0x0010_0014, raw: 0x0A00_0001 },
                    ],
                    successors: vec![
                        IrEdge {
                            kind: EdgeKind::Branch,
                            site: 0x0010_0014,
                            target: Some(0x0010_0020),
                            has_cond: true,
                        },
                        IrEdge {
                            kind: EdgeKind::Fallthrough,
                            site: 0x0010_0014,
                            target: Some(0x0010_0018),
                            has_cond: false,
                        },
                    ],
                },
                IrBlock {
                    pc: 0x0010_0018,
                    end_pc: 0x0010_0020,
                    insns: vec![
                        IrInsn { pc: 0x0010_0018, raw: 0xE240_0001 },
                        IrInsn { pc: 0x0010_001C, raw: 0xEAFF_FFFB },
                    ],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Branch,
                        site: 0x0010_001C,
                        target: Some(0x0010_0010),
                        has_cond: false,
                    }],
                },
                IrBlock {
                    pc: 0x0010_0020,
                    end_pc: 0x0010_0024,
                    insns: vec![IrInsn { pc: 0x0010_0020, raw: 0xE12F_FF1E }],
                    successors: vec![IrEdge {
                        kind: EdgeKind::Return,
                        site: 0x0010_0020,
                        target: None,
                        has_cond: false,
                    }],
                },
            ],
            resume_entries: vec![0x0010_0010],
            dispatch_entries: vec![0x0010_0010],
            direct_calls: vec![],
        };
        let funcs = vec![leaf, framed];
        let ext_access = HashMap::new();
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let cf = compute_interprocedural_flags(&funcs, &ext_set, false);
        let pinfo = compute_asm_program_info(&funcs, &ext_set, fn_entries.clone());
        let ctx = ShardContext {
            cfg: EmitConfig::default(),
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let dt = build_dispatch_table_data(&funcs);
        let (elf, _) = compile_shard_to_elf(0, &funcs, &[0, 1], &ctx, true, Some(&dt)).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert!(elf.len() > 256);
        assert!(elf.windows(12).any(|w| w == b".data.rel.ro"));
        assert!(elf.windows(24).any(|w| w == b"gSm3dlAotDispatchEntries"));
        assert!(elf.windows(28).any(|w| w == b"gSm3dlAotDispatchPageOffsets"));
        assert!(elf.windows(20).any(|w| w == b"gSm3dlAotEntryPoints"));
        let reg_fast = render_registry_source(&dt, true, true);
        let reg_wrap = render_registry_source(&dt, false, true);
        assert!(reg_fast.len() < 12288 && reg_wrap.len() < 12288, "len fast={} wrap={}", reg_fast.len(), reg_wrap.len());
        assert!(reg_fast.contains("extern const DispatchEntry gSm3dlAotDispatchEntries[];"));
        assert!(reg_wrap.contains("extern const DispatchEntry gSm3dlAotDispatchEntries[];"));
    }

    #[test]
    fn test_logical_flag_liveness_masks_preserve_n_flag() {
        use crate::emitter::scan_block_nz_only_hw_pcs;
        use crate::liveness::{FLAG_C, FLAG_N, FLAG_V, FLAG_Z};

        // Block with `ands r0, r0, #1; b 0x100020` where target only needs N/Z vs needs C.
        let blk = IrBlock {
            pc: 0x0010_0000,
            end_pc: 0x0010_0008,
            insns: vec![
                IrInsn { pc: 0x0010_0000, raw: 0xE210_0001 }, // ands r0, r0, #1
                IrInsn { pc: 0x0010_0004, raw: 0xEA00_0005 }, // b 0x100020
            ],
            successors: vec![IrEdge {
                kind: EdgeKind::Branch,
                site: 0x0010_0004,
                target: Some(0x0010_0020),
                has_cond: false,
            }],
        };
        let pcs: HashSet<u32> = [0x0010_0000, 0x0010_0020].into_iter().collect();
        let mut live_nz = HashMap::new();
        live_nz.insert(0x0010_0020, FLAG_N | FLAG_Z);
        assert!(
            scan_block_nz_only_hw_pcs(&blk, &pcs, &live_nz, false, false).contains(&0x0010_0000),
            "NZ-only successor must allow nz_only_hw"
        );
        let mut live_c = HashMap::new();
        live_c.insert(0x0010_0020, FLAG_C);
        assert!(
            !scan_block_nz_only_hw_pcs(&blk, &pcs, &live_c, false, false).contains(&0x0010_0000),
            "Live C flag must block nz_only_hw"
        );
        let mut live_v = HashMap::new();
        live_v.insert(0x0010_0020, FLAG_V);
        assert!(
            !scan_block_nz_only_hw_pcs(&blk, &pcs, &live_v, false, false).contains(&0x0010_0000),
            "Live V flag must block nz_only_hw"
        );
    }
}
