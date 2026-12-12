//! Runs translated VFP code on an AArch64 host and checks every result the native
//! fast path keeps against the reference model the runtime must match bit for bit
//! (starboard-ctr `upstream/recomp/a32_vfp_scalar.cpp` / `a32_vfp_binary64.cpp`: with
//! FPSCR.FZ=1, denormal operands and tiny results become +0; ARMv8 keeps the sign).
//! A result handed to `sm3dl_asm_exec_vfp` (the runtime's software model) is not
//! checked here: the stub below only counts those calls.
//!
//! Runs where the tests run on AArch64: natively on an Apple Silicon Mac, or with
//! `qemu-aarch64` and `cargo test --target aarch64-unknown-linux-musl` (linker
//! `rust-lld`, `-C link-self-contained=yes -C linker-flavor=ld.lld`).

use super::*;
use crate::abi::{OFF_CTX_BLOCKS_REM, OFF_GUEST_FPSCR, OFF_GUEST_VFP, OFF_MEM_FAST_GROUPS, OFF_MEM_FLAT_READ};
use crate::ir::{EdgeKind, IrBlock, IrEdge, IrInsn};
use starboard_a64_elf::elf64::{STB_GLOBAL, STV_DEFAULT};
use std::sync::atomic::AtomicU64;

#[cfg(target_os = "macos")]
const MAP_FLAGS: i32 = 0x0002 | 0x1000 | 0x0800; // MAP_PRIVATE | MAP_ANON | MAP_JIT
#[cfg(not(target_os = "macos"))]
const MAP_FLAGS: i32 = 0x02 | 0x20; // MAP_PRIVATE | MAP_ANONYMOUS

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn pthread_jit_write_protect_np(enabled: i32);
    fn sys_icache_invalidate(start: *mut u8, len: usize);
}

/// What the trampoline loads before `blr`: the fast-ABI registers and FPCR.
#[repr(C)]
struct CallArgs {
    target: u64,
    x19: u64,
    x20: u64,
    x21: u64,
    x22: u64,
    x23: u64,
    w4: u64,
    fpcr: u64,
}

macro_rules! trampoline {
    ($name:literal) => {
        core::arch::global_asm!(concat!(
            ".text\n.p2align 2\n.globl ", $name, "\n", $name, ":\n",
            "stp x29, x30, [sp, #-112]!\n",
            "mov x29, sp\n",
            "stp x19, x20, [sp, #16]\n",
            "stp x21, x22, [sp, #32]\n",
            "stp x23, x24, [sp, #48]\n",
            "stp x25, x26, [sp, #64]\n",
            "stp x27, x28, [sp, #80]\n",
            "mrs x9, fpcr\n",
            "str x9, [sp, #96]\n",
            "ldr x9, [x0, #56]\n",
            "msr fpcr, x9\n",
            "ldr x16, [x0, #0]\n",
            "ldr x19, [x0, #8]\n",
            "ldr x20, [x0, #16]\n",
            "ldr x21, [x0, #24]\n",
            "ldr x22, [x0, #32]\n",
            "ldr x23, [x0, #40]\n",
            "ldr w4, [x0, #48]\n",
            "mov x0, #0\n",
            "blr x16\n",
            "ldr x9, [sp, #96]\n",
            "msr fpcr, x9\n",
            "ldp x19, x20, [sp, #16]\n",
            "ldp x21, x22, [sp, #32]\n",
            "ldp x23, x24, [sp, #48]\n",
            "ldp x25, x26, [sp, #64]\n",
            "ldp x27, x28, [sp, #80]\n",
            "ldp x29, x30, [sp], #112\n",
            "ret\n"
        ));
    };
}
#[cfg(target_os = "macos")]
trampoline!("_sm3dl_vfp_exec_call");
#[cfg(not(target_os = "macos"))]
trampoline!("sm3dl_vfp_exec_call");

extern "C" {
    fn sm3dl_vfp_exec_call(args: *const CallArgs) -> u64;
}

static SLOW_CALLS: AtomicU64 = AtomicU64::new(0);

#[repr(C)]
struct Flow {
    kind_and_pc: u64,
    detail: u64,
}

/// `sm3dl_asm_exec_vfp(raw, pc, frame, context, state, mode)`: counts the call and
/// returns `Sm3dlWholeAotFlowKind::Returned` (continue). Runs under the guest FPCR,
/// so it does no floating-point work.
extern "C" fn exec_vfp_stub(_raw: u32, _pc: u32, _f: *mut u8, _c: *mut u8, _s: *mut u8, _m: u32) -> Flow {
    SLOW_CALLS.fetch_add(1, Ordering::Relaxed);
    Flow { kind_and_pc: 0, detail: 0 }
}

extern "C" fn unexpected_import() {
    eprintln!("vfp_exec_tests: translated code called an unexpected runtime import");
    std::process::abort();
}

fn le16(b: &[u8], o: usize) -> u64 {
    u16::from_le_bytes([b[o], b[o + 1]]) as u64
}
fn le32(b: &[u8], o: usize) -> u64 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64
}
fn le64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Maps the linked `ET_DYN` image, applies its relocations and returns its exports
/// (`None` when this host refuses executable memory: the test then says so and passes).
fn load_et_dyn(img: &[u8], data_import: u64) -> Option<HashMap<String, u64>> {
    let (phoff, phent, phnum) = (le64(img, 32) as usize, le16(img, 54) as usize, le16(img, 56) as usize);
    let mut span = 0u64;
    for i in 0..phnum {
        let p = phoff + i * phent;
        if le32(img, p) == 1 {
            span = span.max(le64(img, p + 16) + le64(img, p + 40));
        }
    }
    let span = ((span + 0xFFFF) & !0xFFFF) as usize;
    let base = unsafe { mmap(std::ptr::null_mut(), span, 7, MAP_FLAGS, -1, 0) };
    if base.is_null() || base as isize == -1 {
        eprintln!("vfp_exec_tests: no executable memory on this host (mmap of {span} bytes failed); skipped");
        return None;
    }
    #[cfg(target_os = "macos")]
    unsafe {
        pthread_jit_write_protect_np(0)
    };
    let mem = unsafe { std::slice::from_raw_parts_mut(base, span) };
    let mut dynamic = 0usize;
    for i in 0..phnum {
        let p = phoff + i * phent;
        let (kind, off, vaddr, filesz) =
            (le32(img, p), le64(img, p + 8) as usize, le64(img, p + 16) as usize, le64(img, p + 32) as usize);
        if kind == 1 {
            mem[vaddr..vaddr + filesz].copy_from_slice(&img[off..off + filesz]);
        } else if kind == 2 {
            dynamic = vaddr;
        }
    }
    assert!(dynamic != 0, "no PT_DYNAMIC");
    let (mut symtab, mut strtab, mut rela, mut relasz, mut jmprel, mut pltrelsz) = (0, 0, 0, 0, 0, 0);
    let mut d = dynamic;
    loop {
        let (tag, val) = (le64(mem, d), le64(mem, d + 8) as usize);
        match tag {
            0 => break,
            2 => pltrelsz = val,
            5 => strtab = val,
            6 => symtab = val,
            7 => rela = val,
            8 => relasz = val,
            23 => jmprel = val,
            _ => {}
        }
        d += 16;
    }
    let nsyms = (strtab - symtab) / 24;
    let name = |mem: &[u8], i: usize| -> String {
        let start = strtab + le32(mem, symtab + i * 24) as usize;
        let end = start + mem[start..].iter().position(|&c| c == 0).unwrap();
        String::from_utf8_lossy(&mem[start..end]).into_owned()
    };
    let resolve = |n: &str| -> u64 {
        if n == "sm3dl_asm_exec_vfp" {
            exec_vfp_stub as *const () as usize as u64
        } else if n.starts_with('g') {
            data_import
        } else {
            unexpected_import as *const () as usize as u64
        }
    };
    let mut relocs: Vec<(usize, u64, usize, i64)> = Vec::new();
    for (start, size) in [(rela, relasz), (jmprel, pltrelsz)] {
        for r in (start..start + size).step_by(24) {
            let info = le64(mem, r + 8);
            relocs.push((le64(mem, r) as usize, info & 0xFFFF_FFFF, (info >> 32) as usize, le64(mem, r + 16) as i64));
        }
    }
    for (off, kind, sym, addend) in relocs {
        let value = match kind {
            1027 => base as u64, // R_AARCH64_RELATIVE
            257 | 1025 | 1026 => {
                // R_AARCH64_ABS64 / GLOB_DAT / JUMP_SLOT
                let shndx = le16(mem, symtab + sym * 24 + 6);
                if shndx != 0 {
                    base as u64 + le64(mem, symtab + sym * 24 + 8)
                } else {
                    resolve(&name(mem, sym))
                }
            }
            other => panic!("unexpected dynamic relocation type {other}"),
        };
        mem[off..off + 8].copy_from_slice(&(value.wrapping_add(addend as u64)).to_le_bytes());
    }
    let mut exports = HashMap::new();
    for i in 1..nsyms {
        if le16(mem, symtab + i * 24 + 6) != 0 {
            exports.insert(name(mem, i), base as u64 + le64(mem, symtab + i * 24 + 8));
        }
    }
    #[cfg(target_os = "macos")]
    unsafe {
        pthread_jit_write_protect_np(1);
        sys_icache_invalidate(base, span);
    }
    #[cfg(not(target_os = "macos"))]
    for line in (0..span).step_by(64) {
        let a = base as usize + line;
        unsafe { core::arch::asm!("dc cvau, {0}", "dsb ish", "ic ivau, {0}", "dsb ish", in(reg) a) };
    }
    unsafe { core::arch::asm!("isb") };
    Some(exports)
}

fn leaf(entry: u32, op: &[u32]) -> IrFunction {
    let mut insns: Vec<IrInsn> = op.iter().enumerate().map(|(i, &raw)| IrInsn { pc: entry + 4 * i as u32, raw }).collect();
    let ret_pc = entry + 4 * op.len() as u32;
    insns.push(IrInsn { pc: ret_pc, raw: 0xE12F_FF1E }); // bx lr
    IrFunction {
        name: format!("vfp_exec_{entry:08x}"),
        symbol: format!("ExecuteFunction_{entry:08X}"),
        entry,
        blocks: vec![IrBlock {
            pc: entry,
            end_pc: ret_pc + 4,
            insns,
            successors: vec![IrEdge { kind: EdgeKind::Return, site: ret_pc, target: None, has_cond: false }],
        }],
        dispatch_entries: vec![entry],
        resume_entries: vec![],
        direct_calls: vec![],
        can_be_indirect_target: true,
    }
}

/// The same op inside a loop that runs once (`subs r0, r0, #1; bne`, r0 = 1): the
/// planner keeps the loop's VFP registers in host registers, a different code path.
fn looped(entry: u32, raw: u32) -> IrFunction {
    IrFunction {
        name: format!("vfp_exec_loop_{entry:08x}"),
        symbol: format!("ExecuteFunction_{entry:08X}"),
        entry,
        blocks: vec![
            IrBlock {
                pc: entry,
                end_pc: entry + 0x0C,
                insns: vec![
                    IrInsn { pc: entry, raw },
                    IrInsn { pc: entry + 4, raw: 0xE250_0001 }, // subs r0, r0, #1
                    IrInsn { pc: entry + 8, raw: 0x1AFF_FFFC }, // bne entry
                ],
                successors: vec![
                    IrEdge { kind: EdgeKind::Branch, target: Some(entry), site: entry + 8, has_cond: true },
                    IrEdge { kind: EdgeKind::Fallthrough, target: Some(entry + 0x0C), site: entry + 8, has_cond: true },
                ],
            },
            IrBlock {
                pc: entry + 0x0C,
                end_pc: entry + 0x10,
                insns: vec![IrInsn { pc: entry + 0x0C, raw: 0xE12F_FF1E }], // bx lr
                successors: vec![IrEdge { kind: EdgeKind::Return, target: None, site: entry + 0x0C, has_cond: false }],
            },
        ],
        dispatch_entries: vec![entry],
        resume_entries: vec![],
        direct_calls: vec![],
        can_be_indirect_target: true,
    }
}

/// Translated functions, loaded, with the guest structures the fast ABI points at.
struct Machine {
    exports: HashMap<String, u64>,
    guest: Vec<u64>,
    state: Vec<u64>,
    ctx: Vec<u64>,
    memory: Vec<u64>,
    flat: Vec<u64>,
    _data: Vec<u64>,
}

impl Machine {
    fn new(funcs: &[IrFunction], za_outline: bool) -> Option<Self> {
        let fn_syms: HashMap<u32, String> = funcs.iter().map(|f| (f.entry, f.symbol.clone())).collect();
        let fn_entries: HashSet<u32> = funcs.iter().map(|f| f.entry).collect();
        let ext_set = HashSet::new();
        let ext_access = HashMap::new();
        let cf = compute_interprocedural_flags_with_ext(funcs, &ext_set, &ext_access, false);
        let pinfo = compute_asm_program_info_with_ext(funcs, &ext_set, &ext_access, fn_entries.clone());
        let mut cfg = EmitConfig::default();
        cfg.omit_cpp_wrapper = true;
        cfg.enable_za_outline = za_outline;
        let ctx = ShardContext {
            cfg,
            function_symbols: &fn_syms,
            function_entries: &fn_entries,
            external_entries: &ext_set,
            external_access: &ext_access,
            literal_image: None,
            callee_flags: Some(&cf),
            program_info: Some(&pinfo),
        };
        let indices: Vec<usize> = (0..funcs.len()).collect();
        let (mut unit, _) = compile_shard_to_unit(1, funcs, &indices, &ctx, false, None).unwrap();
        for s in &mut unit.symbols {
            if s.name.starts_with("sm3dl_afast_") && s.sec_idx.is_some() {
                s.binding = STB_GLOBAL;
                s.visibility = STV_DEFAULT;
            }
        }
        let (img, _) = link_aarch64_et_dyn(&[unit]).unwrap();
        let data = vec![0u64; 1 << 17];
        let exports = load_et_dyn(&img, data.as_ptr() as u64)?;
        let mut m = Machine {
            exports,
            guest: vec![0; 64],
            state: vec![0; 32],
            ctx: vec![0; 32],
            memory: vec![0; 64],
            flat: vec![0; 4096],
            _data: data,
        };
        let memory_ptr = m.memory.as_ptr() as u64;
        m.ctx[0] = memory_ptr; // OFF_CTX_MEMORY
        m.memory[(OFF_MEM_FLAT_READ / 8) as usize] = m.flat.as_ptr() as u64;
        Some(m)
    }

    fn guest_words(&mut self) -> &mut [u32] {
        unsafe { std::slice::from_raw_parts_mut(self.guest.as_mut_ptr() as *mut u32, self.guest.len() * 2) }
    }

    /// Calls `entry` with guest FPSCR `fpscr` (its DN/FZ/RMode also in FPCR) and
    /// returns whether the code stayed on the native path (no runtime call).
    fn run(&mut self, entry: u32, fpscr: u32) -> bool {
        self.guest_words()[(OFF_GUEST_FPSCR / 4) as usize] = fpscr;
        {
            let state = unsafe { std::slice::from_raw_parts_mut(self.state.as_mut_ptr() as *mut u32, 64) };
            state[0] = 1; // r0: the looped variants run their loop once
            state[14] = 0x00C0_FFEE; // lr: where `bx lr` goes
        }
        let blocks_rem = (OFF_CTX_BLOCKS_REM / 4) as usize;
        unsafe { std::slice::from_raw_parts_mut(self.ctx.as_mut_ptr() as *mut u32, 64)[blocks_rem] = 1_000_000 };
        let target = *self
            .exports
            .get(&format!("sm3dl_afast_{entry:08x}"))
            .unwrap_or_else(|| panic!("no translated entry for {entry:#x}"));
        let args = CallArgs {
            target,
            x19: self.flat.as_ptr() as u64,
            x20: self.ctx.as_ptr() as u64,
            x21: self.state.as_ptr() as u64,
            x22: self.memory.as_ptr() as u64 + OFF_MEM_FAST_GROUPS as u64,
            x23: self.guest.as_ptr() as u64,
            w4: 1_000_000,
            fpcr: (fpscr & 0x03C0_0000) as u64,
        };
        let before = SLOW_CALLS.load(Ordering::Relaxed);
        let flow = unsafe { sm3dl_vfp_exec_call(&args) };
        assert_eq!(flow & 0xFF, 0, "translated {entry:#x} left with flow {flow:#x}");
        SLOW_CALLS.load(Ordering::Relaxed) == before
    }

    fn s(&mut self, i: usize) -> u32 {
        self.guest_words()[(OFF_GUEST_VFP / 4) as usize + i]
    }
    fn set_s(&mut self, i: usize, v: u32) {
        self.guest_words()[(OFF_GUEST_VFP / 4) as usize + i] = v;
    }
    fn d(&mut self, i: usize) -> u64 {
        (self.s(2 * i) as u64) | ((self.s(2 * i + 1) as u64) << 32)
    }
    fn set_d(&mut self, i: usize, v: u64) {
        self.set_s(2 * i, v as u32);
        self.set_s(2 * i + 1, (v >> 32) as u32);
    }
}

// ---- the reference model (FPSCR.FZ=1, round to nearest) ----

fn rf32(x: f32) -> f32 {
    if x.is_subnormal() { 0.0 } else { x }
}
/// Rounded `r` of exact value `exact`: tiny before rounding (or denormal) is +0.
fn res32(r: f32, exact: f64) -> f32 {
    if r.is_finite() && (r.is_subnormal() || (exact != 0.0 && exact.abs() < f32::MIN_POSITIVE as f64)) {
        0.0
    } else {
        r
    }
}
fn ref_add(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a + b, a as f64 + b as f64)
}
fn ref_mul(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a * b, a as f64 * b as f64)
}
fn ref_div(a: f32, b: f32) -> f32 {
    let (a, b) = (rf32(a), rf32(b));
    res32(a / b, a as f64 / b as f64)
}

fn values32() -> Vec<u32> {
    let mut v: Vec<u32> = vec![
        0x0000_0000, 0x0000_0001, 0x0000_0002, 0x0040_0000, 0x007F_FFFF, 0x0080_0000, 0x0080_0001, 0x00C0_0000,
        0x0100_0000, 0x0180_0000, 0x1E3C_E508, 0x0DA2_4260, 0x3F00_0000, 0x3F80_0000, 0x3FC0_0000, 0x4040_0000,
        0x4B80_0000, 0x7F00_0000, 0x7F7F_FFFF, 0x7F80_0000, 0x7FC0_0000, 0x7F80_0001, 0x2000_0000, 0x1F80_0000,
    ];
    for i in 0..v.len() {
        v.push(v[i] | 0x8000_0000);
    }
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..48 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        v.push(state as u32);
        // small exponents: products and differences near the denormal range
        v.push(((state >> 32) as u32 & 0x80FF_FFFF) | (((state >> 40) as u32 % 40) << 23));
    }
    v
}

const FZ: u32 = 1 << 24;
const DN: u32 = 1 << 25;

struct Report {
    checked: usize,
    zeros: usize,
    slow: usize,
    bad: Vec<String>,
}

impl Report {
    fn new() -> Self {
        Report { checked: 0, zeros: 0, slow: 0, bad: Vec::new() }
    }
    fn check(&mut self, what: &str, fast: bool, got: u64, want: u64, zero_mask: u64) {
        if !fast {
            self.slow += 1;
            return;
        }
        self.checked += 1;
        if got & zero_mask == 0 {
            self.zeros += 1;
        }
        if got != want && self.bad.len() < 40 {
            self.bad.push(format!("{what}: native {got:#x}, reference {want:#x}"));
        }
    }
}

#[test]
fn translated_vfp_results_match_the_reference_model() {
    let ops32: [(u32, &str); 10] = [
        (0xEE30_0A81, "vadd"),
        (0xEE30_0AC1, "vsub"),
        (0xEE20_0A81, "vmul"),
        (0xEE20_0AC1, "vnmul"),
        (0xEE80_0A81, "vdiv"),
        (0xEEB1_0AE0, "vsqrt"),
        (0xEE00_0A81, "vmla"),
        (0xEE00_0AC1, "vmls"),
        (0xEE10_0AC1, "vnmla"),
        (0xEE10_0A81, "vnmls"),
    ];
    let extra: [(u32, &[u32]); 9] = [
        (0x0010_1000, &[0xEEF4_0A41]), // vcmp.f32 s1, s2
        (0x0010_1100, &[0xEEF4_0AC1]), // vcmpe.f32 s1, s2
        (0x0010_1200, &[0xEEBD_0AE0]), // vcvt.s32.f32 s0, s1
        (0x0010_1300, &[0xEEBC_0AE0]), // vcvt.u32.f32 s0, s1
        (0x0010_1400, &[0xEEB8_0AE0]), // vcvt.f32.s32 s0, s1
        (0x0010_1500, &[0xEEB8_0A60]), // vcvt.f32.u32 s0, s1
        (0x0010_1600, &[0xEEB7_0AC1]), // vcvt.f64.f32 d0, s2
        (0x0010_1700, &[0xEEB7_0BC1]), // vcvt.f32.f64 s0, d1
        (0x0010_1800, &[0xEE31_0B02]), // vadd.f64 d0, d1, d2
    ];
    let more64: [(u32, u32); 4] = [
        (0x0010_1900, 0xEE31_0B42), // vsub.f64 d0, d1, d2
        (0x0010_1A00, 0xEE21_0B02), // vmul.f64
        (0x0010_1B00, 0xEE81_0B02), // vdiv.f64
        (0x0010_1C00, 0xEEB1_0BC1), // vsqrt.f64 d0, d1
    ];
    let mut funcs: Vec<IrFunction> =
        ops32.iter().enumerate().map(|(i, &(raw, _))| leaf(0x0010_0000 + 0x100 * i as u32, &[raw])).collect();
    funcs.extend(extra.iter().map(|&(pc, ops)| leaf(pc, ops)));
    funcs.extend(more64.iter().map(|&(pc, raw)| leaf(pc, &[raw])));
    funcs.extend(ops32.iter().enumerate().map(|(i, &(raw, _))| looped(0x0011_0000 + 0x100 * i as u32, raw)));

    let vals = values32();
    let mut report = Report::new();
    for za_outline in [true, false] {
        let Some(mut m) = Machine::new(&funcs, za_outline) else {
            return;
        };
        for fpscr in [FZ, FZ | DN] {
            for (i, &(_, name), base) in ops32
                .iter()
                .enumerate()
                .flat_map(|(i, op)| [(i, op, 0x0010_0000u32), (i, op, 0x0011_0000u32)])
            {
                let entry = base + 0x100 * i as u32;
                for (ai, &a) in vals.iter().enumerate() {
                    for &b in vals.iter().skip(ai % 3).step_by(3) {
                        let d0 = vals[(ai * 7 + b as usize) % vals.len()];
                        m.set_s(0, d0);
                        m.set_s(1, a);
                        m.set_s(2, b);
                        let fast = m.run(entry, fpscr);
                        let (fa, fb, fd) = (f32::from_bits(a), f32::from_bits(b), f32::from_bits(d0));
                        let want = match name {
                            "vadd" => ref_add(fa, fb),
                            "vsub" => ref_add(fa, -fb),
                            "vmul" => ref_mul(fa, fb),
                            "vnmul" => -ref_mul(fa, fb),
                            "vdiv" => ref_div(fa, fb),
                            "vsqrt" => rf32(fa).sqrt(),
                            "vmla" => ref_add(fd, ref_mul(fa, fb)),
                            "vmls" => ref_add(fd, -ref_mul(fa, fb)),
                            "vnmla" => ref_add(-fd, -ref_mul(fa, fb)),
                            _ => ref_add(-fd, ref_mul(fa, fb)), // vnmls
                        };
                        let got = m.s(0);
                        // NaNs never stay on the native path; flag one if it does.
                        let want_bits = if want.is_nan() { 0xFFFF_FFFF } else { want.to_bits() };
                        let what = format!("{name}@{entry:#x}(d={d0:#010x}, {a:#010x}, {b:#010x}) fpscr={fpscr:#x}");
                        report.check(&what, fast, got as u64, want_bits as u64, 0x7FFF_FFFF);
                    }
                }
            }
            for &a in &vals {
                for &b in vals.iter().step_by(2) {
                    let (fa, fb) = (f32::from_bits(a), f32::from_bits(b));
                    // VCMP/VCMPE: no operand flush in the reference; FPSCR.NZCV.
                    let nzcv = if fa.is_nan() || fb.is_nan() {
                        0x3
                    } else if fa == fb {
                        0x6
                    } else if fa < fb {
                        0x8
                    } else {
                        0x2
                    };
                    for pc in [0x0010_1000, 0x0010_1100] {
                        m.set_s(1, a);
                        m.set_s(2, b);
                        let fast = m.run(pc, fpscr);
                        let got = m.guest_words()[(OFF_GUEST_FPSCR / 4) as usize] >> 28;
                        report.check(&format!("vcmp@{pc:#x}({a:#010x}, {b:#010x})"), fast, got as u64, nzcv, u64::MAX);
                    }
                }
                let fa = f32::from_bits(a);
                let conv: [(u32, u32); 4] = [
                    (0x0010_1200, rf32(fa) as i32 as u32),
                    (0x0010_1300, rf32(fa) as u32),
                    (0x0010_1400, ((a as i32) as f32).to_bits()),
                    (0x0010_1500, (a as f32).to_bits()),
                ];
                for (pc, want) in conv {
                    m.set_s(1, a);
                    let fast = m.run(pc, fpscr);
                    let got = m.s(0);
                    report.check(&format!("vcvt@{pc:#x}({a:#010x})"), fast, got as u64, want as u64, u64::MAX);
                }
                m.set_s(2, a);
                let fast = m.run(0x0010_1600, fpscr);
                let want = if fa.is_nan() { u64::MAX } else { (rf32(fa) as f64).to_bits() };
                let got = m.d(0);
                report.check(&format!("vcvt.f64.f32({a:#010x})"), fast, got, want, 0x7FFF_FFFF_FFFF_FFFF);
            }
            // Binary64: VADD/VSUB/VMUL/VDIV/VSQRT and VCVT.F32.F64.
            let dvals: Vec<u64> = {
                let mut v: Vec<u64> = vec![
                    0, 1, 0x000F_FFFF_FFFF_FFFF, 0x0010_0000_0000_0000, 0x0010_0000_0000_0001, 0x0018_0000_0000_0000,
                    0x3FF0_0000_0000_0000, 0x4008_0000_0000_0000, 0x3800_0000_0000_0000, 0x3810_0000_0000_0000,
                    0x380F_FFFF_FFFF_FFFF, 0x47EF_FFFF_E000_0000, 0x47F0_0000_0000_0000, 0x7FF0_0000_0000_0000,
                    0x7FF8_0000_0000_0000, 0x2000_0000_0000_0000,
                ];
                for i in 0..v.len() {
                    v.push(v[i] | (1u64 << 63));
                }
                let mut st = 0x2545_F491_4F6C_DD1Du64;
                for _ in 0..24 {
                    st ^= st << 13;
                    st ^= st >> 7;
                    st ^= st << 17;
                    v.push(st);
                }
                v
            };
            let rf64 = |x: f64| if x.is_subnormal() { 0.0 } else { x };
            let res64 = |r: f64| if r.is_finite() && r.is_subnormal() { 0.0 } else { r };
            for &a in &dvals {
                for &b in &dvals {
                    let (fa, fb) = (rf64(f64::from_bits(a)), rf64(f64::from_bits(b)));
                    let cases: [(u32, f64); 5] = [
                        (0x0010_1800, fa + fb),
                        (0x0010_1900, fa - fb),
                        (0x0010_1A00, fa * fb),
                        (0x0010_1B00, fa / fb),
                        (0x0010_1C00, fa.sqrt()),
                    ];
                    for (pc, r) in cases {
                        m.set_d(1, a);
                        m.set_d(2, b);
                        let fast = m.run(pc, fpscr);
                        let r = res64(r);
                        // A result that rounded up to the smallest normal may be tiny before rounding.
                        if r.abs() == f64::MIN_POSITIVE {
                            continue;
                        }
                        let want = if r.is_nan() { u64::MAX } else { r.to_bits() };
                        let got = m.d(0);
                        report.check(&format!("f64@{pc:#x}({a:#018x}, {b:#018x})"), fast, got, want, 0x7FFF_FFFF_FFFF_FFFF);
                    }
                }
                m.set_d(1, a);
                let fast = m.run(0x0010_1700, fpscr);
                let fa = rf64(f64::from_bits(a));
                let r = fa as f32;
                let tiny = fa != 0.0 && fa.abs() < f32::MIN_POSITIVE as f64;
                let want = if r.is_nan() { u32::MAX } else if tiny || r.is_subnormal() { 0 } else { r.to_bits() };
                let got = m.s(0);
                report.check(&format!("vcvt.f32.f64({a:#018x})"), fast, got as u64, want as u64, 0x7FFF_FFFF);
            }
        }
    }
    eprintln!(
        "vfp_exec: {} native results checked ({} zeros), {} went to the runtime",
        report.checked, report.zeros, report.slow
    );
    assert!(report.bad.is_empty(), "native results differ from the reference:\n{}", report.bad.join("\n"));
    assert!(report.checked > 100_000 && report.zeros > 1_000, "too few native results checked");
}
