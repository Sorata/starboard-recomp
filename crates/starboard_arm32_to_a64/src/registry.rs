//! C++ dispatch registry, header, internal header, and manifest generation
//! matching `whole_aot_cpp.py` 100% for both `fast_dispatch=true` (release /
//! no-hooks / lean-stats) and `fast_dispatch=false` (hooks-enabled / C++ wrapper).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use starboard_a64_elf::builder::{A64ObjectBuilder, SymId};

use crate::abi::{fast_execute_symbol, mangle_execute_symbol};
use crate::ir::IrFunction;

pub const HEADER_NAME: &str = "sm3dl_whole_aot_generated.h";
pub const INTERNAL_HEADER_NAME: &str = "sm3dl_whole_aot_generated_internal.h";
pub const SOURCE_NAME: &str = "sm3dl_whole_aot_generated.cpp";
pub const MANIFEST_NAME: &str = "whole_aot_cpp_manifest.json";

/// Precomputed sorted dispatch table & 4 KiB page index shared between
/// `emit_dispatch_tables_elf` (binary `.data.rel.ro`/`.rodata` emission)
/// and `render_registry_source` (constant-size ~4 KB C++ wrapper).
#[derive(Debug, Clone)]
pub struct DispatchTableData {
    pub entries: Vec<(u32, u32)>,
    pub page_shift: u32,
    pub base_page: u32,
    pub last_page: u32,
    pub page_offsets: Vec<u32>,
}

/// Compute deterministic `entry_pc -> owner_fn_entry` map matching
/// `whole_aot_cpp.py::_entry_owners`.
pub fn compute_entry_owners(functions: &[IrFunction]) -> BTreeMap<u32, u32> {
    let mut owners: BTreeMap<u32, u32> = BTreeMap::new();
    for f in functions {
        owners.insert(f.entry, f.entry);
    }
    for f in functions {
        for &e in f.effective_dispatch_entries() {
            owners.entry(e).or_insert(f.entry);
        }
    }
    owners
}

/// Build the sorted dispatch table & 4 KiB page directory once per program.
pub fn build_dispatch_table_data(functions: &[IrFunction]) -> DispatchTableData {
    let entry_owners = compute_entry_owners(functions);
    let entries: Vec<(u32, u32)> = entry_owners.into_iter().collect();
    let page_shift: u32 = 12;
    let base_page = entries.first().map(|&(pc, _)| pc >> page_shift).unwrap_or(0);
    let last_page = entries.last().map(|&(pc, _)| pc >> page_shift).unwrap_or(0);

    let mut page_offsets: Vec<u32> = Vec::with_capacity((last_page - base_page + 2) as usize);
    let mut cursor = 0usize;
    for page in base_page..=last_page + 1 {
        let page_start = page << page_shift;
        while cursor < entries.len() && entries[cursor].0 < page_start {
            cursor += 1;
        }
        page_offsets.push(cursor as u32);
    }

    DispatchTableData {
        entries,
        page_shift,
        base_page,
        last_page,
        page_offsets,
    }
}

/// Emit `gSm3dlAotDispatchEntries` (`.data.rel.ro`, PIC-safe `R_AARCH64_ABS64`),
/// `gSm3dlAotDispatchPageOffsets` (`.rodata`), and `gSm3dlAotEntryPoints` (`.rodata`)
/// directly into an ELF64 object builder (`sm3dl_whole_aot_shard_00.o`).
///
/// This eliminates compiling a multi-megabyte C++ initializer table in
/// `sm3dl_whole_aot_generated.cpp`, cutting C++ compilation from 2–5 s to ~0.15 s
/// regardless of program size.
pub fn emit_dispatch_tables_elf(
    obj: &mut A64ObjectBuilder,
    functions: &[IrFunction],
    data: &DispatchTableData,
    fast_dispatch: bool,
) {
    let fn_symbols: HashMap<u32, &str> = functions
        .iter()
        .map(|f| (f.entry, f.symbol.as_str()))
        .collect();

    // 1. gSm3dlAotDispatchEntries: 16 bytes/entry in .data.rel.ro (STV_HIDDEN).
    //    struct DispatchEntry { uint32_t Pc; uint32_t OwnerEntry; Function Execute; };
    obj.switch_data_rel_ro();
    obj.align(8);
    let sym_entries = obj.define_object_sym("gSm3dlAotDispatchEntries", true);
    if data.entries.is_empty() {
        obj.emit_u64(0);
        obj.emit_u64(0);
    } else {
        let mut owner_syms: HashMap<u32, SymId> = HashMap::with_capacity(functions.len());
        for &(pc, owner) in &data.entries {
            let target_sym = *owner_syms.entry(owner).or_insert_with(|| {
                let name = if fast_dispatch {
                    fast_execute_symbol(owner)
                } else {
                    mangle_execute_symbol(fn_symbols[&owner])
                };
                obj.intern_sym(&name)
            });
            obj.emit_data_u32(pc);
            obj.emit_data_u32(owner);
            obj.emit_abs64_sym(target_sym, 0);
        }
    }
    obj.end_sym_size(sym_entries);

    // 2. gSm3dlAotDispatchPageOffsets: u32[page_count + 1] in .rodata (STV_HIDDEN).
    obj.switch_rodata();
    obj.align(4);
    let sym_pages = obj.define_object_sym("gSm3dlAotDispatchPageOffsets", true);
    for &off in &data.page_offsets {
        obj.emit_data_u32(off);
    }
    obj.end_sym_size(sym_pages);

    // 3. gSm3dlAotEntryPoints: u32[entry_count] in .rodata (STV_HIDDEN).
    obj.align(4);
    let sym_ep = obj.define_object_sym("gSm3dlAotEntryPoints", true);
    if data.entries.is_empty() {
        obj.emit_data_u32(0);
    } else {
        for &(pc, _owner) in &data.entries {
            obj.emit_data_u32(pc);
        }
    }
    obj.end_sym_size(sym_ep);

    obj.switch_text();
}

pub fn render_header() -> String {
    r#"#pragma once

#include "sm3dl_native_whole_aot_runtime.h"

#include <cstdint>
#include <span>

namespace Sm3dlNativeGame {

std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept;
bool ExecuteSm3dlWholeAotFunction(
    uint32_t pc,
    sm3dl::recomp::a32::GuestState& state,
    NativeA32Memory& memory,
    sm3dl::recomp::a32::ExecutionResult* result,
    Sm3dlWholeAotStats* stats,
    Sm3dlWholeAotExternalCall externalCall,
    uint32_t blockBudget,
    uint32_t* blocksConsumed,
    sm3dl::recomp::a32::BlockEntryCallback blockEntry,
    void* blockEntryUser,
    const uint32_t* blockEntryPcs,
    size_t blockEntryPcCount,
    const Sm3dlAotBlockEntryFilter* blockEntryFilter,
    bool skipFirstBlockEntry,
    uint32_t stopPc);

} // namespace Sm3dlNativeGame
"#
    .to_string()
}

pub fn render_internal_header() -> String {
    r#"#pragma once

#include "sm3dl_whole_aot_generated.h"

namespace Sm3dlNativeGame::GeneratedWholeAot {

inline thread_local uint32_t gSm3dlWholeAotTailCallDepth = 0U;
struct Sm3dlAotTailCallScope final {
    Sm3dlAotTailCallScope() noexcept { ++gSm3dlWholeAotTailCallDepth; }
    ~Sm3dlAotTailCallScope() noexcept { --gSm3dlWholeAotTailCallDepth; }
    Sm3dlAotTailCallScope(const Sm3dlAotTailCallScope&) = delete;
    Sm3dlAotTailCallScope& operator=(const Sm3dlAotTailCallScope&) = delete;
};
SM3DL_AOT_HOT bool Sm3dlAotCanTailCall() noexcept {
    return gSm3dlWholeAotTailCallDepth < 32U;
}
SM3DL_AOT_HOT uint32_t Sm3dlAotClz(uint32_t value) noexcept {
    return static_cast<uint32_t>(std::countl_zero(value));
}
SM3DL_AOT_HOT uint32_t Sm3dlAotRev32(uint32_t source) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return __builtin_bswap32(source);
#else
    return ((source & 0x000000FFU) << 24U) | ((source & 0x0000FF00U) << 8U) |
           ((source & 0x00FF0000U) >> 8U) | ((source & 0xFF000000U) >> 24U);
#endif
}
SM3DL_AOT_HOT uint32_t Sm3dlAotRev16(uint32_t source) noexcept {
    return ((source & 0x00FF00FFU) << 8U) | ((source & 0xFF00FF00U) >> 8U);
}
SM3DL_AOT_HOT uint32_t Sm3dlAotRevSh(uint32_t source) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<uint32_t>(static_cast<int32_t>(
        static_cast<int16_t>(__builtin_bswap16(static_cast<uint16_t>(source)))));
#else
    const uint32_t half = ((source & 0xFFU) << 8U) | ((source >> 8U) & 0xFFU);
    return (half & 0x8000U) != 0U ? half | 0xFFFF0000U : half;
#endif
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state);
Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state);

} // namespace Sm3dlNativeGame::GeneratedWholeAot
"#
    .to_string()
}

pub fn render_registry_source(
    data: &DispatchTableData,
    fast_dispatch: bool,
    native_vfp: bool,
) -> String {
    let mut out = String::with_capacity(6144);
    out.push_str("#include \"sm3dl_whole_aot_generated.h\"\n");
    out.push_str("#include \"sm3dl_whole_aot_generated_internal.h\"\n");
    out.push_str("#include \"sm3dl_native_a32_memory.h\"\n\n");
    out.push_str("#include <algorithm>\n#include <atomic>\n#include <cstddef>\n#include <cstdint>\n\n");

    if fast_dispatch {
        out.push_str(
            r#"extern "C" {
__attribute__((visibility("hidden")))
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_afast_run_loop(
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t pc,
    uint32_t stopPc,
    const void* initialEntry);
__attribute__((visibility("hidden")))
Sm3dlNativeGame::Sm3dlWholeAotFlow sm3dl_afast_call_one(
    Sm3dlNativeGame::Sm3dlWholeAotFrame* frame,
    Sm3dlNativeGame::Sm3dlWholeAotContext* context,
    Sm3dlNativeGame::Sm3dlAotArchitecturalState* state,
    uint32_t pc,
    const void* entry);
}

"#,
        );
    }

    out.push_str("namespace Sm3dlNativeGame {\nnamespace a32 = sm3dl::recomp::a32;\n\nnamespace GeneratedWholeAot {\n\n");

    if fast_dispatch {
        out.push_str("using Function = void (*)();\n");
    } else {
        out.push_str(
            r#"using Function = Sm3dlWholeAotFlow (*)(
    Sm3dlWholeAotFrame&, Sm3dlWholeAotContext&,
    Sm3dlAotArchitecturalState&, uint32_t);
"#,
        );
    }

    let _ = writeln!(
        out,
        r#"struct DispatchEntry {{
    uint32_t Pc;
    uint32_t OwnerEntry;
    Function Execute;
}};
static_assert(sizeof(DispatchEntry) == 16U);
static_assert(offsetof(DispatchEntry, Pc) == 0U);
static_assert(offsetof(DispatchEntry, OwnerEntry) == 4U);
static_assert(offsetof(DispatchEntry, Execute) == 8U);

// Binary dispatch tables emitted directly into sm3dl_whole_aot_shard_00.o
// (.data.rel.ro for gSm3dlAotDispatchEntries; .rodata for page offsets & entry points).
extern "C" {{
__attribute__((visibility("hidden")))
extern const DispatchEntry gSm3dlAotDispatchEntries[];
__attribute__((visibility("hidden")))
extern const uint32_t gSm3dlAotDispatchPageOffsets[];
__attribute__((visibility("hidden")))
extern const uint32_t gSm3dlAotEntryPoints[];
}}

constexpr size_t kDispatchEntryCount = {n}U;
constexpr uint32_t kDispatchPageShift = {shift}U;
constexpr uint32_t kDispatchBasePage = 0x{base:08X}U;
constexpr uint32_t kDispatchLastPage = 0x{last:08X}U;

const DispatchEntry* SearchDispatchEntry(uint32_t pc) noexcept {{
    if (kDispatchEntryCount == 0U) {{
        return nullptr;
    }}
    const uint32_t page = pc >> kDispatchPageShift;
    if (page < kDispatchBasePage || page > kDispatchLastPage) {{
        return nullptr;
    }}
    const size_t pageIndex = page - kDispatchBasePage;
    const DispatchEntry* const begin =
        gSm3dlAotDispatchEntries + gSm3dlAotDispatchPageOffsets[pageIndex];
    const DispatchEntry* const end =
        gSm3dlAotDispatchEntries + gSm3dlAotDispatchPageOffsets[pageIndex + 1U];
    const auto found = std::lower_bound(
        begin, end, pc,
        [](const DispatchEntry& entry, uint32_t target) {{
            return entry.Pc < target;
        }});
    return found != end && found->Pc == pc
               ? found
               : nullptr;
}}

constexpr uint32_t kDispatchCacheSetBits = 11U;
struct alignas(16) DispatchCacheSet {{
    std::atomic<uint64_t> Way[2];
}};
static_assert(sizeof(DispatchCacheSet) == 16U);
extern "C" __attribute__((visibility("hidden")))
DispatchCacheSet gSm3dlAotDispatchCache[size_t{{1}} << kDispatchCacheSetBits]{{}};

const DispatchEntry* FindDispatchEntry(uint32_t pc) noexcept {{
    DispatchCacheSet& set = gSm3dlAotDispatchCache[
        static_cast<uint32_t>(pc * 0x9E3779B1U) >> (32U - kDispatchCacheSetBits)];
    const uint64_t first = set.Way[0].load(std::memory_order_relaxed);
    if (pc != 0U && static_cast<uint32_t>(first >> 32U) == pc) {{
        const uint32_t index = static_cast<uint32_t>(first);
        return index != 0U ? &gSm3dlAotDispatchEntries[index - 1U] : nullptr;
    }}
    const uint64_t second = set.Way[1].load(std::memory_order_relaxed);
    if (pc != 0U && static_cast<uint32_t>(second >> 32U) == pc) {{
        const uint32_t index = static_cast<uint32_t>(second);
        return index != 0U ? &gSm3dlAotDispatchEntries[index - 1U] : nullptr;
    }}
    const DispatchEntry* entry = SearchDispatchEntry(pc);
    const uint64_t index = entry != nullptr
        ? static_cast<uint64_t>(entry - gSm3dlAotDispatchEntries) + 1U
        : 0U;
    set.Way[1].store(first, std::memory_order_relaxed);
    set.Way[0].store((static_cast<uint64_t>(pc) << 32U) | index,
                     std::memory_order_relaxed);
    return entry;
}}
"#,
        n = data.entries.len(),
        shift = data.page_shift,
        base = data.base_page,
        last = data.last_page,
    );

    if fast_dispatch {
        out.push_str(
            r#"extern "C" __attribute__((visibility("hidden")))
DispatchCacheSet gSm3dlAotFastEntryCache[size_t{1} << kDispatchCacheSetBits]{};

extern "C" __attribute__((visibility("hidden")))
const DispatchEntry* sm3dl_afast_find_entry(uint32_t pc) noexcept {
    const DispatchEntry* const entry = FindDispatchEntry(pc);
    if (pc != 0U) {
        uint32_t lo = 0U;
        bool ok = true;
        if (entry != nullptr) {
            const intptr_t delta =
                reinterpret_cast<intptr_t>(entry->Execute) -
                reinterpret_cast<intptr_t>(gSm3dlAotFastEntryCache);
            if (delta == 0 || (delta & 3) != 0 ||
                delta < static_cast<intptr_t>(INT32_MIN) ||
                delta > static_cast<intptr_t>(INT32_MAX)) {
                ok = false;
            } else {
                lo = static_cast<uint32_t>(static_cast<int32_t>(delta));
                if (entry->OwnerEntry != pc) {
                    lo |= 1U;
                }
            }
        }
        if (ok) {
            DispatchCacheSet& fset = gSm3dlAotFastEntryCache[
                ((pc ^ (pc >> 11U)) >> 2U) & ((1U << kDispatchCacheSetBits) - 1U)];
            const uint64_t f0 = fset.Way[0].load(std::memory_order_relaxed);
            const uint64_t packed = (static_cast<uint64_t>(pc) << 32U) | lo;
            if (f0 != packed) {
                fset.Way[1].store(f0, std::memory_order_relaxed);
                fset.Way[0].store(packed, std::memory_order_relaxed);
            }
        }
    }
    return entry;
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr) {
        return Sm3dlAotCallExternal(context, pc, frame, state);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return sm3dl_afast_call_one(&frame, &context, &state, pc, entry);
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr || entry->OwnerEntry != pc) {
        return Sm3dlAotBranch(pc);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return sm3dl_afast_call_one(&frame, &context, &state, pc, entry);
}

"#,
        );
    } else {
        out.push_str(
            r#"Sm3dlWholeAotFlow ExecuteSm3dlWholeAotIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr) {
        return Sm3dlAotCallExternal(context, pc, frame, state);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return entry->Execute(frame, context, state, pc);
}

Sm3dlWholeAotFlow ExecuteSm3dlWholeAotTailIndirect(
    uint32_t pc, Sm3dlWholeAotFrame& frame,
    Sm3dlWholeAotContext& context, Sm3dlAotArchitecturalState& state) {
    const DispatchEntry* entry = FindDispatchEntry(pc);
    if (entry == nullptr || entry->OwnerEntry != pc) {
        return Sm3dlAotBranch(pc);
    }
    SM3DL_AOT_STAT(context.Stats.ResolvedIndirectCalls);
    return entry->Execute(frame, context, state, pc);
}

"#,
        );
    }

    out.push_str(
        r#"} // namespace GeneratedWholeAot

std::span<const uint32_t> Sm3dlWholeAotEntryPoints() noexcept {
    return std::span<const uint32_t>(
        GeneratedWholeAot::gSm3dlAotEntryPoints,
        GeneratedWholeAot::kDispatchEntryCount);
}

bool ExecuteSm3dlWholeAotFunction(
    uint32_t pc, a32::GuestState& state, NativeA32Memory& memory,
    a32::ExecutionResult* result, Sm3dlWholeAotStats* stats,
    Sm3dlWholeAotExternalCall externalCall, uint32_t blockBudget,
    uint32_t* blocksConsumed, a32::BlockEntryCallback blockEntry,
    void* blockEntryUser, const uint32_t* blockEntryPcs,
    size_t blockEntryPcCount,
    const Sm3dlAotBlockEntryFilter* blockEntryFilter,
    bool skipFirstBlockEntry, uint32_t stopPc) {
    if (result == nullptr || stats == nullptr || blockBudget == 0U) return false;
    if (blocksConsumed != nullptr) *blocksConsumed = 0U;
    const GeneratedWholeAot::DispatchEntry* entry =
        GeneratedWholeAot::FindDispatchEntry(pc);
    if (entry == nullptr) return false;
    Sm3dlWholeAotFrame frame(state);
    Sm3dlAotArchitecturalState promotedState(state);
    Sm3dlWholeAotContext context{
        memory, memory, *stats, externalCall, blockEntry, blockEntryUser,
        blockEntryPcs, blockEntryPcCount, blockEntryFilter,
        skipFirstBlockEntry,
        blockBudget};
    Sm3dlWholeAotFlow flow{};
    a32::GuestState observableExitState{};
    bool restoreObservableExitState = false;
    try {
        Sm3dlWholeAotExecutionScope executionScope;
"#,
    );
    if native_vfp {
        out.push_str("        Sm3dlGuestFpScope guestFpScope(state.fpscr);\n");
    }
    if fast_dispatch {
        out.push_str("        flow = sm3dl_afast_run_loop(&frame, &context, &promotedState, pc, stopPc, entry);\n");
    } else {
        out.push_str(
            r#"        flow = entry->Execute(frame, context, promotedState, pc);
        while ((flow.Kind == Sm3dlWholeAotFlowKind::Returned ||
                flow.Kind == Sm3dlWholeAotFlowKind::Branch) &&
               flow.Pc != stopPc && context.BlocksRemaining != 0U) {
            entry = GeneratedWholeAot::FindDispatchEntry(flow.Pc);
            if (entry == nullptr) break;
            flow = entry->Execute(
                frame, context, promotedState, flow.Pc);
        }
"#,
        );
    }
    out.push_str(
        r#"    } catch (const Sm3dlWholeAotObservableExit& exit) {
        restoreObservableExitState =
            Sm3dlWholeAotTakeObservableExitSnapshot(
                exit.Pc, &observableExitState);
        flow = Sm3dlAotBranch(exit.Pc);
    }
    promotedState.Flush(0x7FFFU, true);
    if (restoreObservableExitState) state = observableExitState;
    ++stats->Calls;
    state.r[15] = flow.Pc;
    if (blocksConsumed != nullptr) {
        *blocksConsumed = context.BlocksConsumed() != 0U
                              ? context.BlocksConsumed() : 1U;
    }
    switch (flow.Kind) {
    case Sm3dlWholeAotFlowKind::Returned:
    case Sm3dlWholeAotFlowKind::Branch:
        *result = {a32::ExitKind::Branch, flow.Pc,
                   a32::FallbackReason::None, 0U};
        return true;
    case Sm3dlWholeAotFlowKind::Svc:
        *result = {a32::ExitKind::Svc, flow.Pc,
                   a32::FallbackReason::None, flow.Detail};
        return true;
    case Sm3dlWholeAotFlowKind::BlockLimit:
        *result = {a32::ExitKind::BlockLimit, flow.Pc,
                   a32::FallbackReason::None, context.BlocksConsumed()};
        return true;
    case Sm3dlWholeAotFlowKind::MemoryFault:
        *result = {a32::ExitKind::MemoryFault, flow.Pc,
                   a32::FallbackReason::None, flow.Detail};
        return true;
    case Sm3dlWholeAotFlowKind::Unsupported:
        ++stats->UnsupportedExits;
        *result = {a32::ExitKind::Unsupported, flow.Pc,
                   a32::FallbackReason::Unsupported, flow.Detail};
        return true;
    }
    return false;
}

} // namespace Sm3dlNativeGame
"#,
    );
    out
}

pub struct ShardManifestRecord {
    pub file: String,
    pub entries: Vec<u32>,
    pub instructions: usize,
}

pub fn render_manifest_json(
    program_sha256: &str,
    selection_sha256: &str,
    code_sha256: &str,
    shard_count: usize,
    shards: &[ShardManifestRecord],
    functions: &[IrFunction],
    external_entries: &[u32],
    file_hashes: &BTreeMap<String, String>,
    direct_elf_objects: bool,
) -> String {
    let mut s = String::with_capacity(functions.len() * 96 + 4096);
    s.push_str("{\n");
    let _ = writeln!(s, "  \"aarch64_asm_mode\": \"all\",");
    let _ = writeln!(s, "  \"code_sha256\": \"{code_sha256}\",");
    if direct_elf_objects {
        let _ = writeln!(s, "  \"direct_elf_objects\": true,");
    }
    s.push_str("  \"external_functions\": [");
    for (i, &e) in external_entries.iter().enumerate() {
        if i > 0 {
            s.push_str(", ");
        }
        let _ = write!(s, "{e}");
    }
    s.push_str("],\n");
    s.push_str("  \"files\": {\n");
    for (i, (k, v)) in file_hashes.iter().enumerate() {
        let comma = if i + 1 < file_hashes.len() { "," } else { "" };
        let _ = writeln!(s, "    \"{k}\": \"{v}\"{comma}");
    }
    s.push_str("  },\n");
    let _ = writeln!(s, "  \"format\": \"sm3dl_whole_aot_cpp_v1\",");
    let _ = writeln!(s, "  \"functions\": [");
    for (i, f) in functions.iter().enumerate() {
        let comma = if i + 1 < functions.len() { "," } else { "" };
        let _ = write!(
            s,
            "    {{\"blocks\": {}, \"direct_calls\": {}, \"dispatch_entries\": [",
            f.blocks.len(),
            f.direct_calls.len()
        );
        for (j, &e) in f.effective_dispatch_entries().iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            let _ = write!(s, "{e}");
        }
        let _ = write!(
            s,
            "], \"entry\": {}, \"instructions\": {}, \"name\": \"{}\", \"resume_entries\": [",
            f.entry,
            f.insn_count(),
            f.name
        );
        for (j, &e) in f.resume_entries.iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            let _ = write!(s, "{e}");
        }
        let _ = writeln!(s, "]}}{comma}");
    }
    s.push_str("  ],\n");
    let _ = writeln!(s, "  \"generator\": \"starboard-arm32-to-a64\",");
    let _ = writeln!(s, "  \"literal_folding\": true,");
    let _ = writeln!(s, "  \"native_vfp_aarch64\": true,");
    let _ = writeln!(s, "  \"program_sha256\": \"{program_sha256}\",");
    let _ = writeln!(s, "  \"register_promotion\": true,");
    let _ = writeln!(s, "  \"selection_sha256\": \"{selection_sha256}\",");
    let _ = writeln!(s, "  \"shard_count\": {shard_count},");
    let _ = writeln!(s, "  \"shard_strategy\": \"stable\",");
    s.push_str("  \"shards\": [\n");
    for (i, sh) in shards.iter().enumerate() {
        let comma = if i + 1 < shards.len() { "," } else { "" };
        let _ = write!(s, "    {{\"entries\": [");
        for (j, &e) in sh.entries.iter().enumerate() {
            if j > 0 { s.push_str(", "); }
            let _ = write!(s, "{e}");
        }
        let _ = writeln!(
            s,
            "], \"file\": \"{}\", \"functions\": {}, \"instructions\": {}}}{comma}",
            sh.file,
            sh.entries.len(),
            sh.instructions
        );
    }
    s.push_str("  ]\n");
    s.push_str("}\n");
    s
}
