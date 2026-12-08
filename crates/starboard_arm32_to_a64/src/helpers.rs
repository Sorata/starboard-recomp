//! Direct AArch64 machine-code emitters for:
//! 1. Shard-local cold helpers (`rc_rd8/16/32/64`, `rd8/16/32/64`, `wr8/16/32/64`,
//!    `ldm`, `stm`, `vfp0/1/2`, `za_sqrt/mul/add/sub/div/vmla/vmls`) + hi16 trampolines.
//! 2. Fast-ABI indirect dispatch & outer-loop helpers (`sm3dl_afast_indirect`,
//!    `sm3dl_afast_tail_indirect`, `sm3dl_afast_run_loop`, `sm3dl_afast_call_one`).
//!
//! All emitted directly into `A64ObjectBuilder` with full DWARF `.cfi_*` unwinding.

use std::collections::{BTreeMap, HashMap};

use starboard_a64_elf::builder::{A64ObjectBuilder, LabelId, SymId};
use starboard_a64_elf::elf64::{SHF_ALLOC, SHF_EXECINSTR};

use crate::abi::*;
use crate::emit_ops::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ShardHelper {
    RcRd8,
    RcRd16,
    RcRd32,
    RcRd64,
    Rd8,
    Rd16,
    Rd32,
    Rd64,
    Wr8,
    Wr16,
    Wr32,
    Wr64,
    Ldm,
    Stm,
    Vfp0,
    Vfp1,
    Vfp2,
    ZaSqrt,
    ZaMul,
    ZaAdd,
    ZaSub,
    ZaDiv,
    ZaVmla,
    ZaVmls,
}

/// Tracks which shard-local helpers (and `(helper, hi16)` PC-prefix stubs) are
/// actually called by functions in the current shard, allocating stable `LabelId`s
/// on first demand.
pub struct ShardHelperTable {
    pub labels: BTreeMap<ShardHelper, LabelId>,
    pub hi16_labels: BTreeMap<(ShardHelper, u16), LabelId>,
    sym_cache: HashMap<&'static str, SymId>,
}

impl ShardHelperTable {
    pub fn new() -> Self {
        Self {
            labels: BTreeMap::new(),
            hi16_labels: BTreeMap::new(),
            sym_cache: HashMap::new(),
        }
    }

    pub fn get_or_alloc(&mut self, b: &mut A64ObjectBuilder, h: ShardHelper) -> LabelId {
        *self.labels.entry(h).or_insert_with(|| b.new_label())
    }

    pub fn get_or_alloc_hi16(&mut self, b: &mut A64ObjectBuilder, h: ShardHelper, hi16: u16) -> LabelId {
        let _ = self.get_or_alloc(b, h);
        *self.hi16_labels.entry((h, hi16)).or_insert_with(|| b.new_label())
    }

    fn sym(&mut self, b: &mut A64ObjectBuilder, name: &'static str) -> SymId {
        *self.sym_cache.entry(name).or_insert_with(|| b.intern_sym(name))
    }

    /// Emit all referenced shard-local helpers directly into the current `.text` section.
    pub fn emit_all(&mut self, b: &mut A64ObjectBuilder) {
        if self.labels.is_empty() {
            return;
        }
        b.align(4);

        let keys: Vec<(ShardHelper, LabelId)> = self.labels.iter().map(|(&k, &v)| (k, v)).collect();
        let hi16_all: Vec<((ShardHelper, u16), LabelId)> =
            self.hi16_labels.iter().map(|(&k, &v)| (k, v)).collect();

        for (h, lbl) in keys {
            // Emit any hi16 prefix trampolines right before this helper
            for &((hh, hi16), hlbl) in &hi16_all {
                if hh == h {
                    b.bind(hlbl);
                    b.movk_w(3, hi16 as u32, 16);
                    b.b_lbl(lbl);
                }
            }
            match h {
                ShardHelper::RcRd8 => emit_rc_rd(b, lbl, 1),
                ShardHelper::RcRd16 => emit_rc_rd(b, lbl, 2),
                ShardHelper::RcRd32 => emit_rc_rd(b, lbl, 4),
                ShardHelper::RcRd64 => emit_rc_rd(b, lbl, 8),
                ShardHelper::Rd8 => {
                    let s = self.sym(b, "sm3dl_asm_read8");
                    emit_rd_n(b, lbl, s);
                }
                ShardHelper::Rd16 => {
                    let s = self.sym(b, "sm3dl_asm_read16");
                    emit_rd_n(b, lbl, s);
                }
                ShardHelper::Rd32 => {
                    let s = self.sym(b, "sm3dl_asm_read32");
                    emit_rd_n(b, lbl, s);
                }
                ShardHelper::Rd64 => {
                    let s = self.sym(b, "sm3dl_asm_read64");
                    emit_rd64(b, lbl, s);
                }
                ShardHelper::Wr8 => {
                    let s = self.sym(b, "sm3dl_asm_write8");
                    emit_wr_n(b, lbl, s);
                }
                ShardHelper::Wr16 => {
                    let s = self.sym(b, "sm3dl_asm_write16");
                    emit_wr_n(b, lbl, s);
                }
                ShardHelper::Wr32 => {
                    let s = self.sym(b, "sm3dl_asm_write32");
                    emit_wr_n(b, lbl, s);
                }
                ShardHelper::Wr64 => {
                    let s = self.sym(b, "sm3dl_asm_write64");
                    emit_wr64(b, lbl, s);
                }
                ShardHelper::Ldm => {
                    let s = self.sym(b, "sm3dl_asm_ldm");
                    emit_ldm(b, lbl, s);
                }
                ShardHelper::Stm => {
                    let s = self.sym(b, "sm3dl_asm_stm");
                    emit_stm(b, lbl, s);
                }
                ShardHelper::Vfp0 => {
                    let s = self.sym(b, "sm3dl_asm_exec_vfp");
                    emit_vfp_helper(b, lbl, s, 0);
                }
                ShardHelper::Vfp1 => {
                    let s = self.sym(b, "sm3dl_asm_exec_vfp");
                    emit_vfp_helper(b, lbl, s, 1);
                }
                ShardHelper::Vfp2 => {
                    let s = self.sym(b, "sm3dl_asm_exec_vfp");
                    emit_vfp_helper(b, lbl, s, 2);
                }
                ShardHelper::ZaSqrt => emit_za_sqrt(b, lbl),
                ShardHelper::ZaMul => emit_za_mul(b, lbl),
                ShardHelper::ZaAdd => emit_za_add_sub(b, lbl, true),
                ShardHelper::ZaSub => emit_za_add_sub(b, lbl, false),
                ShardHelper::ZaDiv => emit_za_div(b, lbl),
                ShardHelper::ZaVmla => emit_za_vmla_vmls(b, lbl, true),
                ShardHelper::ZaVmls => emit_za_vmla_vmls(b, lbl, false),
            }
        }
    }
}

fn emit_rc_rd(b: &mut A64ObjectBuilder, lbl: LabelId, size: u32) {
    let miss = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.ldr_x(9, 20, OFF_CTX_MEMORY);
    b.lsr_w_imm(10, 1, 12);
    b.ldr_x(9, 9, OFF_MEM_FLAT_READ as u32);
    if size == 1 {
        b.ldr_x_reg_lsl3(11, 9, 10);
        b.cbz_lbl(1, 11, miss);
        b.ldrb_uxtw(0, 11, 1);
    } else {
        b.and_w_imm(12, 1, 0xFFF);
        b.ldr_x_reg_lsl3(11, 9, 10);
        b.cmp_w_imm(12, 4096 - size);
        b.ccmp_x_imm(11, 0, 4, CC_LS);
        b.b_cond_lbl(CC_EQ, miss);
        match size {
            2 => b.ldrh_uxtw(0, 11, 1),
            4 => b.ldr_w_uxtw(0, 11, 1),
            8 => b.ldr_x_uxtw(0, 11, 1),
            _ => unreachable!(),
        }
    }
    b.mov_w(12, WZR);
    b.ret();
    b.bind(miss);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

fn emit_fault_epilogue_block(b: &mut A64ObjectBuilder, done_lbl: LabelId) {
    b.ldr_x(9, 20, OFF_CTX_STATS);
    b.ldr_x(10, 9, OFF_STATS_MEMORY_FAULTS);
    b.add_x_imm(10, 10, 1);
    b.str_x(10, 9, OFF_STATS_MEMORY_FAULTS);
    b.movz_x(0, 4, 0);
    b.orr_x_lsl(0, 0, 1, 32);
    b.mov_w(1, 2);
    b.movz_w(12, 1, 0);
    b.b_lbl(done_lbl);
}

fn emit_rd_n(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId) {
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -32);
    b.cfi_def_cfa_offset(32);
    b.cfi_offset(FP, -32);
    b.cfi_offset(LR, -24);
    b.mov_sp(FP, SP);
    b.stp_w(14, 4, SP, 16);
    b.stp_w(1, 3, SP, 24);
    b.ldr_x(0, 20, OFF_CTX_MEMORY);
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.ldr_w(4, SP, 20);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.ldp_w(2, 1, SP, 24);
    emit_fault_epilogue_block(b, done);
    b.bind(ok);
    b.ldp_w(14, 4, SP, 16);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.bind(done);
    b.ldp_x_post(FP, LR, SP, 32);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_rd64(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId) {
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -32);
    b.cfi_def_cfa_offset(32);
    b.cfi_offset(FP, -32);
    b.cfi_offset(LR, -24);
    b.mov_sp(FP, SP);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    b.ldr_x(0, 20, OFF_CTX_MEMORY);
    b.bl_sym(c_sym);
    b.cbnz_lbl(0, 1, ok);
    b.lsr_x_imm(2, 1, 32);
    b.ldr_w(4, SP, 24);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.bind(done);
    b.ldp_x_post(FP, LR, SP, 32);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_wr_n(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId) {
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -32);
    b.cfi_def_cfa_offset(32);
    b.cfi_offset(FP, -32);
    b.cfi_offset(LR, -24);
    b.mov_sp(FP, SP);
    b.stp_w(14, 4, SP, 16);
    b.stp_w(1, 3, SP, 24);
    b.ldr_x(0, 20, OFF_CTX_MEMORY);
    b.bl_sym(c_sym);
    b.cbnz_lbl(0, 0, ok);
    b.ldr_w(4, SP, 20);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.ldp_w(2, 1, SP, 24);
    emit_fault_epilogue_block(b, done);
    b.bind(ok);
    b.ldp_w(14, 4, SP, 16);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.bind(done);
    b.ldp_x_post(FP, LR, SP, 32);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_wr64(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId) {
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -32);
    b.cfi_def_cfa_offset(32);
    b.cfi_offset(FP, -32);
    b.cfi_offset(LR, -24);
    b.mov_sp(FP, SP);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    b.ldr_x(0, 20, OFF_CTX_MEMORY);
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.mov_w(2, 0);
    b.ldr_w(4, SP, 24);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.bind(done);
    b.ldp_x_post(FP, LR, SP, 32);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_ldm(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId) {
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -32);
    b.cfi_def_cfa_offset(32);
    b.cfi_offset(FP, -32);
    b.cfi_offset(LR, -24);
    b.mov_sp(FP, SP);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    b.ldr_x(0, 20, OFF_CTX_MEMORY);
    b.mov_x(3, 21);
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.mov_w(2, 0);
    b.ldr_w(4, SP, 24);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.bind(done);
    b.ldp_x_post(FP, LR, SP, 32);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_stm(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId) {
    let ok = b.new_label();
    let done = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -32);
    b.cfi_def_cfa_offset(32);
    b.cfi_offset(FP, -32);
    b.cfi_offset(LR, -24);
    b.mov_sp(FP, SP);
    b.stp_w(14, 3, SP, 16);
    b.str_w(4, SP, 24);
    b.ldr_x(0, 20, OFF_CTX_MEMORY);
    b.add_w_imm(3, 3, 8);
    b.mov_x(4, 21);
    b.bl_sym(c_sym);
    b.tbnz_lbl(0, 32, ok);
    b.mov_w(2, 0);
    b.ldr_w(4, SP, 24);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.ldr_w(1, SP, 20);
    emit_fault_epilogue_block(b, done);
    b.bind(ok);
    b.ldr_w(14, SP, 16);
    b.ldr_w(4, SP, 24);
    b.mov_w(12, WZR);
    b.movz_w(16, 0x2000, 0);
    b.bind(done);
    b.ldp_x_post(FP, LR, SP, 32);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_vfp_helper(b: &mut A64ObjectBuilder, lbl: LabelId, c_sym: SymId, mode: u32) {
    b.bind(lbl);
    b.cfi_startproc();
    b.stp_x_pre(FP, LR, SP, -16);
    b.cfi_def_cfa_offset(16);
    b.cfi_offset(FP, -16);
    b.cfi_offset(LR, -8);
    b.mov_sp(FP, SP);
    b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
    b.mov_x(3, 20);
    b.mov_x(4, 21);
    if mode == 0 {
        b.mov_w(5, WZR);
    } else {
        b.movz_w(5, mode, 0);
    }
    b.bl_sym(c_sym);
    b.ldp_x_post(FP, LR, SP, 16);
    b.cfi_def_cfa_offset(0);
    b.ret();
    b.cfi_endproc();
}

fn emit_za_sqrt(b: &mut A64ObjectBuilder, lbl: LabelId) {
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.fmov_w_s(10, 0);
    b.tst_w_imm(10, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(slow);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

fn emit_za_mul(b: &mut A64ObjectBuilder, lbl: LabelId) {
    let l1 = b.new_label();
    let l2 = b.new_label();
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.fmov_w_s(10, 0);
    b.fmov_w_s(11, 1);
    b.and_w_imm(12, 10, 0x7FFF_FFFF);
    b.and_w_imm(13, 11, 0x7FFF_FFFF);
    b.cbz_lbl(0, 12, l1);
    b.cbnz_lbl(0, 13, slow);
    b.sub_w_imm(12, 12, 0x0080_0000);
    b.movz_w(14, 0x7F00, 16);
    b.cmp_w(12, 14);
    b.b_cond_lbl(CC_HS, slow);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(l1);
    b.cbz_lbl(0, 13, l2);
    b.sub_w_imm(13, 13, 0x0080_0000);
    b.movz_w(14, 0x7F00, 16);
    b.cmp_w(13, 14);
    b.b_cond_lbl(CC_HS, slow);
    b.bind(l2);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(slow);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

fn emit_za_add_sub(b: &mut A64ObjectBuilder, lbl: LabelId, is_add: bool) {
    let l1 = b.new_label();
    let l2 = b.new_label();
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.fmov_w_s(10, 0);
    b.fmov_w_s(11, 1);
    b.eor_w(12, 10, 11);
    if is_add {
        b.eor_w_imm(12, 12, 0x8000_0000);
    }
    b.cbz_lbl(0, 12, l1);
    b.orr_w(12, 10, 11);
    b.tst_w_imm(12, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(l1);
    b.and_w_imm(12, 10, 0x7FFF_FFFF);
    b.cbz_lbl(0, 12, l2);
    b.sub_w_imm(12, 12, 0x0080_0000);
    b.movz_w(14, 0x7F00, 16);
    b.cmp_w(12, 14);
    b.b_cond_lbl(CC_HS, slow);
    b.bind(l2);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(slow);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

fn emit_za_div(b: &mut A64ObjectBuilder, lbl: LabelId) {
    let l1 = b.new_label();
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.fmov_w_s(10, 0);
    b.fmov_w_s(11, 1);
    b.and_w_imm(12, 10, 0x7FFF_FFFF);
    b.and_w_imm(13, 11, 0x7FFF_FFFF);
    b.cbz_lbl(0, 12, l1);
    b.movz_w(14, 0x7F80, 16);
    b.cmp_w(13, 14);
    b.b_cond_lbl(CC_NE, slow);
    b.sub_w_imm(12, 12, 0x0080_0000);
    b.movz_w(14, 0x7F00, 16);
    b.cmp_w(12, 14);
    b.b_cond_lbl(CC_HS, slow);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(l1);
    b.cmp_w_imm(13, 0x0080_0000);
    b.b_cond_lbl(CC_LO, slow);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(slow);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

fn emit_za_vmla_vmls(b: &mut A64ObjectBuilder, lbl: LabelId, is_vmla: bool) {
    let l1 = b.new_label();
    let l3 = b.new_label();
    let l4 = b.new_label();
    let l5 = b.new_label();
    let slow = b.new_label();
    b.bind(lbl);
    b.cfi_startproc();
    b.tst_w_imm(9, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.fmov_w_s(10, 2);
    b.fmov_w_s(11, 3);
    b.and_w_imm(12, 11, 0x7FFF_FFFF);
    b.cbnz_lbl(0, 12, l3);
    b.fmov_w_s(13, 0);
    b.fmov_w_s(14, 1);
    b.and_w_imm(13, 13, 0x7FFF_FFFF);
    b.and_w_imm(14, 14, 0x7FFF_FFFF);
    b.cbz_lbl(0, 13, l1);
    b.cbnz_lbl(0, 14, slow);
    b.sub_w_imm(13, 13, 0x0080_0000);
    b.movz_w(12, 0x7F00, 16);
    b.cmp_w(13, 12);
    b.b_cond_lbl(CC_HS, slow);
    b.b_lbl(l3);
    b.bind(l1);
    b.cbz_lbl(0, 14, l3);
    b.sub_w_imm(14, 14, 0x0080_0000);
    b.movz_w(12, 0x7F00, 16);
    b.cmp_w(14, 12);
    b.b_cond_lbl(CC_HS, slow);
    b.bind(l3);
    b.eor_w(12, 10, 11);
    if is_vmla {
        b.eor_w_imm(12, 12, 0x8000_0000);
    }
    b.cbz_lbl(0, 12, l4);
    b.orr_w(12, 10, 11);
    b.tst_w_imm(12, 0x7FFF_FFFF);
    b.b_cond_lbl(CC_NE, slow);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(l4);
    b.and_w_imm(12, 10, 0x7FFF_FFFF);
    b.cbz_lbl(0, 12, l5);
    b.sub_w_imm(12, 12, 0x0080_0000);
    b.movz_w(14, 0x7F00, 16);
    b.cmp_w(12, 14);
    b.b_cond_lbl(CC_HS, slow);
    b.bind(l5);
    b.mov_w(12, WZR);
    b.ret();
    b.bind(slow);
    b.movz_w(12, 1, 0);
    b.ret();
    b.cfi_endproc();
}

/// Emit shard-0 fast-ABI indirect dispatch & outer-loop helpers:
/// `sm3dl_afast_indirect`, `sm3dl_afast_tail_indirect`, `sm3dl_afast_run_loop`, `sm3dl_afast_call_one`.
pub fn emit_fast_dispatch_helpers(b: &mut A64ObjectBuilder) {
    let sym_cache = b.intern_sym("gSm3dlAotDispatchCache");
    let sym_entries = b.intern_sym("gSm3dlAotDispatchEntries");
    let sym_find = b.intern_sym("sm3dl_afast_find_entry");
    let sym_ext = b.intern_sym("sm3dl_asm_call_external");

    b.switch_section(".text.sm3dl_afast_dispatch", SHF_ALLOC | SHF_EXECINSTR, 4);

    // 1. sm3dl_afast_indirect
    {
        let hit = b.new_label();
        let dispatch = b.new_label();
        let miss = b.new_label();
        let ext = b.new_label();
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_indirect", true);
        b.cfi_startproc();
        b.cbz_lbl(0, 3, miss);
        b.movz_w(9, 0x79B1, 0);
        b.movk_w(9, 0x9E37, 16);
        b.mul_w(9, 3, 9);
        b.lsr_w_imm(9, 9, 21);
        b.adrp_sym(10, sym_cache);
        b.add_lo12_sym(10, 10, sym_cache);
        b.add_x_lsl(10, 10, 9, 4);
        b.ldp_x(11, 12, 10, 0);
        b.lsr_x_imm(9, 11, 32);
        b.cmp_w(9, 3);
        b.b_cond_lbl(CC_EQ, hit);
        b.lsr_x_imm(9, 12, 32);
        b.cmp_w(9, 3);
        b.b_cond_lbl(CC_NE, miss);
        b.mov_w(11, 12);
        b.bind(hit);
        b.cbz_lbl(0, 11, ext);
        b.sub_w_imm(11, 11, 1);
        b.adrp_sym(10, sym_entries);
        b.add_lo12_sym(10, 10, sym_entries);
        b.add_x_lsl(11, 10, 11, 4);
        b.bind(dispatch);
        b.ldr_w(12, 11, 4);
        b.ldr_x(16, 11, 8);
        b.cmp_w(12, 3);
        b.orr_x_imm(13, 0, 1);
        b.csel_x(0, 0, 13, CC_EQ);
        b.br(16);
        b.bind(miss);
        b.cfi_remember_state();
        b.stp_x_pre(FP, LR, SP, -32);
        b.cfi_def_cfa_offset(32);
        b.cfi_offset(FP, -32);
        b.cfi_offset(LR, -24);
        b.mov_sp(FP, SP);
        b.str_x(0, SP, 16);
        b.stp_w(3, 4, SP, 24);
        b.mov_w(0, 3);
        b.bl_sym(sym_find);
        b.mov_x(11, 0);
        b.ldr_x(0, SP, 16);
        b.ldp_w(3, 4, SP, 24);
        b.ldp_x_post(FP, LR, SP, 32);
        b.cfi_def_cfa_offset(0);
        b.cbnz_lbl(1, 11, dispatch);
        b.cfi_restore_state();
        b.bind(ext);
        b.cfi_remember_state();
        b.stp_x_pre(FP, LR, SP, -16);
        b.cfi_def_cfa_offset(16);
        b.cfi_offset(FP, -16);
        b.cfi_offset(LR, -8);
        b.mov_sp(FP, SP);
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.mov_x(2, 0);
        b.mov_w(1, 3);
        b.mov_x(0, 20);
        b.mov_x(3, 21);
        b.bl_sym(sym_ext);
        b.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.ldp_x_post(FP, LR, SP, 16);
        b.cfi_def_cfa_offset(0);
        b.ret();
        b.cfi_restore_state();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }

    // 2. sm3dl_afast_tail_indirect
    {
        let hit = b.new_label();
        let dispatch = b.new_label();
        let miss = b.new_label();
        let branch_ret = b.new_label();
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_tail_indirect", true);
        b.cfi_startproc();
        b.cbz_lbl(0, 3, miss);
        b.movz_w(9, 0x79B1, 0);
        b.movk_w(9, 0x9E37, 16);
        b.mul_w(9, 3, 9);
        b.lsr_w_imm(9, 9, 21);
        b.adrp_sym(10, sym_cache);
        b.add_lo12_sym(10, 10, sym_cache);
        b.add_x_lsl(10, 10, 9, 4);
        b.ldp_x(11, 12, 10, 0);
        b.lsr_x_imm(9, 11, 32);
        b.cmp_w(9, 3);
        b.b_cond_lbl(CC_EQ, hit);
        b.lsr_x_imm(9, 12, 32);
        b.cmp_w(9, 3);
        b.b_cond_lbl(CC_NE, miss);
        b.mov_w(11, 12);
        b.bind(hit);
        b.cbz_lbl(0, 11, branch_ret);
        b.sub_w_imm(11, 11, 1);
        b.adrp_sym(10, sym_entries);
        b.add_lo12_sym(10, 10, sym_entries);
        b.add_x_lsl(11, 10, 11, 4);
        b.bind(dispatch);
        b.ldr_w(12, 11, 4);
        b.cmp_w(12, 3);
        b.b_cond_lbl(CC_NE, branch_ret);
        b.ldr_x(16, 11, 8);
        b.br(16);
        b.bind(miss);
        b.cfi_remember_state();
        b.stp_x_pre(FP, LR, SP, -32);
        b.cfi_def_cfa_offset(32);
        b.cfi_offset(FP, -32);
        b.cfi_offset(LR, -24);
        b.mov_sp(FP, SP);
        b.str_x(0, SP, 16);
        b.stp_w(3, 4, SP, 24);
        b.mov_w(0, 3);
        b.bl_sym(sym_find);
        b.mov_x(11, 0);
        b.ldr_x(0, SP, 16);
        b.ldp_w(3, 4, SP, 24);
        b.ldp_x_post(FP, LR, SP, 32);
        b.cfi_def_cfa_offset(0);
        b.cbnz_lbl(1, 11, dispatch);
        b.cfi_restore_state();
        b.bind(branch_ret);
        b.mov_w(9, 3);
        b.movz_x(0, 1, 0);
        b.orr_x_lsl(0, 0, 9, 32);
        b.mov_x(1, XZR);
        b.ret();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }

    // 3. sm3dl_afast_run_loop
    {
        let run_call = b.new_label();
        let hit = b.new_label();
        let miss = b.new_label();
        let done = b.new_label();
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_run_loop", true);
        b.cfi_startproc();
        b.stp_x_pre(FP, LR, SP, -80);
        b.cfi_def_cfa_offset(80);
        b.cfi_offset(FP, -80);
        b.cfi_offset(LR, -72);
        b.mov_sp(FP, SP);
        b.stp_x(19, 20, SP, 16);
        b.cfi_offset(19, -64);
        b.cfi_offset(20, -56);
        b.stp_x(21, 22, SP, 32);
        b.cfi_offset(21, -48);
        b.cfi_offset(22, -40);
        b.mov_x(19, 0);
        b.mov_x(20, 1);
        b.mov_x(21, 2);
        b.mov_w(22, 4);
        b.mov_x(11, 5);
        b.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.bind(run_call);
        b.ldr_w(12, 11, 4);
        b.ldr_x(16, 11, 8);
        b.cmp_w(12, 3);
        b.orr_x_imm(13, 19, 1);
        b.csel_x(0, 19, 13, CC_EQ);
        b.blr(16);
        b.and_w_imm(9, 0, 0xFF);
        b.cmp_w_imm(9, 1);
        b.b_cond_lbl(CC_HI, done);
        b.cbz_lbl(0, 4, done);
        b.lsr_x_imm(9, 0, 32);
        b.cmp_w(9, 22);
        b.b_cond_lbl(CC_EQ, done);
        b.mov_w(3, 9);
        b.cbz_lbl(0, 3, miss);
        b.movz_w(9, 0x79B1, 0);
        b.movk_w(9, 0x9E37, 16);
        b.mul_w(9, 3, 9);
        b.lsr_w_imm(9, 9, 21);
        b.adrp_sym(10, sym_cache);
        b.add_lo12_sym(10, 10, sym_cache);
        b.add_x_lsl(10, 10, 9, 4);
        b.ldp_x(11, 12, 10, 0);
        b.lsr_x_imm(9, 11, 32);
        b.cmp_w(9, 3);
        b.b_cond_lbl(CC_EQ, hit);
        b.lsr_x_imm(9, 12, 32);
        b.cmp_w(9, 3);
        b.b_cond_lbl(CC_NE, miss);
        b.mov_w(11, 12);
        b.bind(hit);
        b.cbz_lbl(0, 11, done);
        b.sub_w_imm(11, 11, 1);
        b.adrp_sym(10, sym_entries);
        b.add_lo12_sym(10, 10, sym_entries);
        b.add_x_lsl(11, 10, 11, 4);
        b.b_lbl(run_call);
        b.bind(miss);
        b.stp_x(0, 1, SP, 48);
        b.stp_w(3, 4, SP, 64);
        b.mov_w(0, 3);
        b.bl_sym(sym_find);
        b.mov_x(11, 0);
        b.ldp_x(0, 1, SP, 48);
        b.ldp_w(3, 4, SP, 64);
        b.cbnz_lbl(1, 11, run_call);
        b.bind(done);
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.ldp_x(21, 22, SP, 32);
        b.ldp_x(19, 20, SP, 16);
        b.ldp_x_post(FP, LR, SP, 80);
        b.cfi_def_cfa_offset(0);
        b.ret();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }

    // 4. sm3dl_afast_call_one
    {
        b.align(4);
        let sym = b.define_func_sym("sm3dl_afast_call_one", true);
        b.cfi_startproc();
        b.stp_x_pre(FP, LR, SP, -32);
        b.cfi_def_cfa_offset(32);
        b.cfi_offset(FP, -32);
        b.cfi_offset(LR, -24);
        b.mov_sp(FP, SP);
        b.stp_x(20, 21, SP, 16);
        b.cfi_offset(20, -16);
        b.cfi_offset(21, -8);
        b.mov_x(20, 1);
        b.mov_x(21, 2);
        b.ldr_w(12, 4, 4);
        b.ldr_x(16, 4, 8);
        b.cmp_w(12, 3);
        b.orr_x_imm(13, 0, 1);
        b.csel_x(0, 0, 13, CC_EQ);
        b.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.blr(16);
        b.str_w(4, 20, OFF_CTX_BLOCKS_REM);
        b.ldp_x(20, 21, SP, 16);
        b.ldp_x_post(FP, LR, SP, 32);
        b.cfi_def_cfa_offset(0);
        b.ret();
        b.cfi_endproc();
        b.end_sym_size(sym);
    }
}
