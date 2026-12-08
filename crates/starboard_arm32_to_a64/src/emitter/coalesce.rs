//! Coalesced block-copy, word-copy, same-base load/store run, and Batch AE
//! generalized RW/RMW + pure-ALU coalescing emitters.

use crate::abi::*;
use crate::emit_ops::*;
use crate::emitter::FnEmitter;
use crate::helpers::ShardHelper;
use crate::ir::IrInsn;

#[derive(Clone, Copy)]
enum InitItem {
    Ldr { pc: u32, sz: u32, rt: u8, off: i32, signed: bool },
    Str { pc: u32, sz: u32, rt: u8, off: i32 },
    Vldr { pc: u32, vt: u8, off: i32 },
    Vstr { pc: u32, vt: u8, off: i32 },
    Lit { rd: u8, val: u32, addr: u32 },
    Movwt { is_movt: bool, rd: u8, imm16: u32 },
    DpImm { opcode: u32, rd: u8, rn: u8, imm: u32 },
    DpReg { opcode: u32, rd: u8, rn: u8, rm: u8, stype: u32, amount: u32 },
}

impl InitItem {
    #[inline]
    fn is_mem(&self) -> bool {
        matches!(self, Self::Ldr { .. } | Self::Str { .. } | Self::Vldr { .. } | Self::Vstr { .. })
    }
}

fn emit_pure_alu_item<E: EmitA64 + ?Sized>(
    out: &mut E,
    it: InitItem,
    reg_map: &[Option<u8>; 15],
    state_w9: &mut [Option<u8>; 2],
) {
    let get_src = |out: &mut E, scratch: u32, r: u8, state_w9: &[Option<u8>; 2]| -> u32 {
        if let Some(h) = reg_map[r as usize] {
            return h as u32;
        }
        if state_w9[0] == Some(r) {
            return 9;
        }
        if state_w9[1] == Some(r) {
            return WZR;
        }
        out.ldr_w(scratch, 21, OFF_STATE_R + (r as u32) * 4);
        scratch
    };
    let commit = |out: &mut E, val_w: u32, rd: u8, state_w9: &mut [Option<u8>; 2]| {
        if reg_map[rd as usize].is_some() {
            if state_w9[0] == Some(rd) { state_w9[0] = None; }
            if state_w9[1] == Some(rd) { state_w9[1] = None; }
            return;
        }
        out.str_w(val_w, 21, OFF_STATE_R + (rd as u32) * 4);
        if val_w == 9 {
            state_w9[0] = Some(rd);
            if state_w9[1] == Some(rd) { state_w9[1] = None; }
        } else if val_w == WZR {
            state_w9[1] = Some(rd);
            if state_w9[0] == Some(rd) { state_w9[0] = None; }
        } else {
            if state_w9[0] == Some(rd) { state_w9[0] = None; }
            if state_w9[1] == Some(rd) { state_w9[1] = None; }
        }
    };

    match it {
        InitItem::Lit { rd, val, .. } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if val == 0 {
                if reg_map[rd as usize].is_some() {
                    out.mov_w(d, WZR);
                    commit(out, d, rd, state_w9);
                } else {
                    commit(out, WZR, rd, state_w9);
                }
            } else {
                out.load_u32(d, val);
                commit(out, d, rd, state_w9);
            }
        }
        InitItem::Movwt { is_movt, rd, imm16 } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if is_movt {
                if reg_map[rd as usize].is_none() && state_w9[0] != Some(rd) {
                    if state_w9[1] == Some(rd) {
                        out.mov_w(9, WZR);
                    } else {
                        out.ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                    }
                }
                out.movk_w(d, imm16, 16);
                commit(out, d, rd, state_w9);
            } else if imm16 == 0 {
                if reg_map[rd as usize].is_some() {
                    out.mov_w(d, WZR);
                    commit(out, d, rd, state_w9);
                } else {
                    commit(out, WZR, rd, state_w9);
                }
            } else {
                out.movz_w(d, imm16, 0);
                commit(out, d, rd, state_w9);
            }
        }
        InitItem::DpImm { opcode, rd, rn, imm } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            if opcode == 0xD {
                if imm == 0 {
                    if reg_map[rd as usize].is_some() {
                        out.mov_w(d, WZR);
                        commit(out, d, rd, state_w9);
                    } else {
                        commit(out, WZR, rd, state_w9);
                    }
                    return;
                }
                out.load_u32(d, imm);
            } else if opcode == 0xF {
                let inv = !imm;
                if inv == 0 && reg_map[rd as usize].is_none() {
                    commit(out, WZR, rd, state_w9);
                    return;
                }
                out.load_u32(d, inv);
            } else if matches!(opcode, 0x2 | 0x4) && imm <= 0xFFF {
                let sr = get_src(out, 10, rn, state_w9);
                if sr == WZR {
                    let res = if opcode == 0x4 { imm } else { 0u32.wrapping_sub(imm) };
                    if res == 0 && reg_map[rd as usize].is_none() {
                        commit(out, WZR, rd, state_w9);
                        return;
                    }
                    if res == 0 {
                        out.mov_w(d, WZR);
                    } else {
                        out.load_u32(d, res);
                    }
                } else if imm != 0 {
                    if opcode == 0x4 {
                        out.add_w_imm(d, sr, imm);
                    } else {
                        out.sub_w_imm(d, sr, imm);
                    }
                } else if d != sr {
                    out.mov_w(d, sr);
                }
            } else if matches!(opcode, 0x0 | 0x1 | 0xC) && is_a64_bitmask_imm32(imm) {
                let sr = get_src(out, 10, rn, state_w9);
                match opcode {
                    0x0 => out.and_w_imm(d, sr, imm),
                    0x1 => out.eor_w_imm(d, sr, imm),
                    _ => out.orr_w_imm(d, sr, imm),
                }
            } else if opcode == 0xE && is_a64_bitmask_imm32(!imm) {
                let sr = get_src(out, 10, rn, state_w9);
                out.and_w_imm(d, sr, !imm);
            } else {
                let sr = get_src(out, 10, rn, state_w9);
                out.load_u32(11, imm);
                match opcode {
                    0x0 => out.and_w(d, sr, 11),
                    0x1 => out.eor_w(d, sr, 11),
                    0x2 => out.sub_w(d, sr, 11),
                    0x3 => out.sub_w(d, 11, sr),
                    0x4 => out.add_w(d, sr, 11),
                    0xC => out.orr_w(d, sr, 11),
                    _ => out.bic_w(d, sr, 11),
                }
            }
            commit(out, d, rd, state_w9);
        }
        InitItem::DpReg { opcode, rd, rn, rm, stype, amount } => {
            let d = reg_map[rd as usize].map_or(9u32, |h| h as u32);
            let rm_s = get_src(out, 11, rm, state_w9);
            let (op2, has_shift, eff_amt) = if amount == 0 && stype == 1 {
                (WZR, false, 0u32)
            } else if amount == 0 && stype == 2 {
                (rm_s, true, 31u32)
            } else if amount == 0 {
                (rm_s, false, 0u32)
            } else {
                (rm_s, true, amount)
            };
            let sh = shift_from_u32(stype);
            if opcode == 0xD {
                if !has_shift {
                    if reg_map[rd as usize].is_some() {
                        if d != op2 {
                            out.mov_w(d, op2);
                        }
                        commit(out, d, rd, state_w9);
                    } else {
                        commit(out, op2, rd, state_w9);
                    }
                } else {
                    match stype {
                        0 => out.lsl_w_imm(d, op2, eff_amt),
                        1 => out.lsr_w_imm(d, op2, eff_amt),
                        2 => out.asr_w_imm(d, op2, eff_amt),
                        _ => out.ror_w_imm(d, op2, eff_amt),
                    }
                    commit(out, d, rd, state_w9);
                }
                return;
            }
            if opcode == 0xF {
                if has_shift {
                    out.mvn_w_sh(d, op2, sh, eff_amt);
                } else {
                    out.mvn_w(d, op2);
                }
                commit(out, d, rd, state_w9);
                return;
            }
            let rn_s = get_src(out, 10, rn, state_w9);
            if opcode == 0x3 {
                let op2_v = if has_shift {
                    match stype {
                        0 => out.lsl_w_imm(11, op2, eff_amt),
                        1 => out.lsr_w_imm(11, op2, eff_amt),
                        2 => out.asr_w_imm(11, op2, eff_amt),
                        _ => out.ror_w_imm(11, op2, eff_amt),
                    }
                    11
                } else {
                    op2
                };
                out.sub_w(d, op2_v, rn_s);
            } else if has_shift && stype == 3 && matches!(opcode, 0x2 | 0x4) {
                out.ror_w_imm(11, op2, eff_amt);
                if opcode == 0x4 {
                    out.add_w(d, rn_s, 11);
                } else {
                    out.sub_w(d, rn_s, 11);
                }
            } else if has_shift {
                match opcode {
                    0x0 => out.and_w_sh(d, rn_s, op2, sh, eff_amt),
                    0x1 => out.eor_w_sh(d, rn_s, op2, sh, eff_amt),
                    0x2 => out.sub_w_sh(d, rn_s, op2, sh, eff_amt),
                    0x4 => out.add_w_sh(d, rn_s, op2, sh, eff_amt),
                    0xC => out.orr_w_sh(d, rn_s, op2, sh, eff_amt),
                    _ => out.bic_w_sh(d, rn_s, op2, sh, eff_amt),
                }
            } else {
                match opcode {
                    0x0 => out.and_w(d, rn_s, op2),
                    0x1 => out.eor_w(d, rn_s, op2),
                    0x2 => out.sub_w(d, rn_s, op2),
                    0x4 => out.add_w(d, rn_s, op2),
                    0xC => out.orr_w(d, rn_s, op2),
                    _ => out.bic_w(d, rn_s, op2),
                }
            }
            commit(out, d, rd, state_w9);
        }
        _ => unreachable!(),
    }
}

impl<'a, 'b> FnEmitter<'a, 'b> {
    pub fn try_emit_coalesced_block_copy(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if start + 1 >= limit || self.in_cond_depth != 0 {
            return 0;
        }
        let raw0 = insns[start].raw;
        let raw1 = insns[start + 1].raw;
        let is_vfp: bool;
        let rn: u8;
        let rd: u8;
        let first_lane: usize;
        let words: usize;
        let mut reg_mask = 0u32;
        let mut regs = [0u8; 16];

        if (raw0 & 0xFFD0_0000) == 0xE890_0000 && (raw1 & 0xFFD0_0000) == 0xE880_0000 {
            is_vfp = false;
            reg_mask = raw0 & 0xFFFF;
            if (raw1 & 0xFFFF) != reg_mask || reg_mask == 0 || (reg_mask & (1 << 15)) != 0 {
                return 0;
            }
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            if rn == rd || rn == 15 || rd == 15 {
                return 0;
            }
            if (reg_mask & (1 << rn)) != 0 || (reg_mask & (1 << rd)) != 0 {
                return 0;
            }
            let mut cnt = 0usize;
            for r in 0..15u8 {
                if (reg_mask & (1 << r)) != 0 {
                    regs[cnt] = r;
                    cnt += 1;
                }
            }
            if cnt < 2 {
                return 0;
            }
            words = cnt;
            first_lane = regs[0] as usize;
        } else if (raw0 & 0xFF90_0E00) == 0xEC90_0A00 && (raw1 & 0xFF90_0E00) == 0xEC80_0A00 {
            is_vfp = true;
            let is_64 = (raw0 & (1 << 8)) != 0;
            if is_64 != ((raw1 & (1 << 8)) != 0) {
                return 0;
            }
            if is_64 && ((raw0 & (1 << 22)) != 0 || (raw0 & 1) != 0) {
                return 0;
            }
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            if rn == rd || rn == 15 || rd == 15 {
                return 0;
            }
            if (raw1 & 0xFFC0_FFFF) != (raw0 & 0xFFC0_FFFF) {
                return 0;
            }
            words = if is_64 { (raw0 & 0xFE) as usize } else { (raw0 & 0xFF) as usize };
            first_lane = if is_64 {
                (((raw0 >> 12) & 0xF) * 2) as usize
            } else {
                ((((raw0 >> 12) & 0xF) * 2) + ((raw0 >> 22) & 1)) as usize
            };
            if words < 2 || first_lane + words > 32 {
                return 0;
            }
        } else {
            return 0;
        }

        let chunk_bytes = (words * 4) as u32;
        if chunk_bytes > 256 {
            return 0;
        }
        let ld_wb0 = (raw0 & (1 << 21)) != 0;
        let st_wb0 = (raw1 & (1 << 21)) != 0;
        let mut pairs = vec![(raw0, insns[start].pc, ld_wb0, raw1, insns[start + 1].pc, st_wb0)];
        if ld_wb0 && st_wb0 {
            let ld_base = raw0 & !(1 << 21);
            let st_base = raw1 & !(1 << 21);
            let mut idx = start + 2;
            while idx + 1 < limit
                && pairs.len() < 8
                && ((pairs.len() + 1) as u32) * chunk_bytes <= 256
            {
                let rk0 = insns[idx].raw;
                let rk1 = insns[idx + 1].raw;
                if (rk0 & !(1 << 21)) != ld_base || (rk1 & !(1 << 21)) != st_base {
                    break;
                }
                let lwb = (rk0 & (1 << 21)) != 0;
                let swb = (rk1 & (1 << 21)) != 0;
                pairs.push((rk0, insns[idx].pc, lwb, rk1, insns[idx + 1].pc, swb));
                idx += 2;
                if !(lwb && swb) {
                    break;
                }
            }
        }

        let n_pairs = pairs.len();
        let span = (n_pairs as u32) * chunk_bytes;
        let total_words = (n_pairs * words) as u32;
        let src_advance: u32 = pairs.iter().filter(|p| p.2).count() as u32 * chunk_bytes;
        let dst_advance: u32 = pairs.iter().filter(|p| p.5).count() as u32 * chunk_bytes;
        debug_assert!(self.plan.needs_mem_reads && self.plan.needs_mem_writes);

        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;
        let can_stream_tail = if is_vfp {
            (words & 1) == 0 && (first_lane..first_lane + words).all(|s| vfp_map[s].is_none())
        } else {
            (words & 1) == 0
                && (first_lane & 1) == 0
                && (regs[words - 1] as usize) - first_lane + 1 == words
                && regs[..words].iter().all(|&r| reg_map[r as usize].is_none())
        };

        self.rcache = None;
        self.w8_has_fpscr_bad = false;
        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let fail_lbl = self.new_label();
        let pc0 = insns[start].pc;

        let src_w = self.reg_or_load(13, rn, pc0);
        let dst_w = self.reg_or_load(14, rd, pc0);
        let need_overlap_guard =
            !can_stream_tail || n_pairs >= 2 || !matches!(chunk_bytes, 8 | 16 | 32);
        if need_overlap_guard {
            self.emit_materialize_nzcv();
            self.hw_nzcv_valid = false;
            self.hw_nz_valid = false;
            self.hot().sub_w(9, dst_w, src_w);
            self.hot().add_w_imm(9, 9, span - 1);
            self.hot().cmp_w_imm(9, 2 * span - 2);
            self.emit_cold_b(CC_LS, slow_lbl);
        }

        self.emit_fast_read_check(src_w, span, slow_lbl, 12);
        self.hot().add_x_uxtw(9, 11, src_w, 0);
        let (fp_reg, ptr_reg) = self.emit_write_page_resolve(dst_w, span, slow_lbl, 0);
        self.hot().add_x_uxtw(12, ptr_reg, 10, 0);

        let tail_src_off = span - chunk_bytes;
        if can_stream_tail {
            let (state_ptr, state_imm_base) = if is_vfp {
                let sbo = OFF_GUEST_VFP + (first_lane as u32) * 4;
                self.hot().add_x_imm(11, 23, sbo);
                (11u32, 0u32)
            } else {
                let sbo = OFF_STATE_R + (first_lane as u32) * 4;
                if (sbo & 15) == 0 {
                    (21u32, sbo)
                } else {
                    self.hot().add_x_imm(11, 21, sbo);
                    (11u32, 0u32)
                }
            };
            let mut off = 0u32;
            while off + 32 <= tail_src_off {
                self.hot().ldp_q(0, 1, 9, off as i32);
                self.hot().stp_q(0, 1, 12, off as i32);
                off += 32;
            }
            while off + 16 <= tail_src_off {
                self.hot().ldr_q(0, 9, off);
                self.hot().str_q(0, 12, off);
                off += 16;
            }
            while off + 8 <= tail_src_off {
                self.hot().ldr_x(10, 9, off);
                self.hot().str_x(10, 12, off);
                off += 8;
            }
            let mut c_off = 0u32;
            while c_off + 32 <= chunk_bytes {
                let src_o = tail_src_off + c_off;
                if (src_o & 15) == 0 {
                    self.hot().ldp_q(0, 1, 9, src_o as i32);
                    self.hot().stp_q(0, 1, 12, src_o as i32);
                    self.hot().stp_q(0, 1, state_ptr, (state_imm_base + c_off) as i32);
                } else {
                    self.hot().ldur_q(0, 9, src_o as i32);
                    self.hot().ldur_q(1, 9, (src_o + 16) as i32);
                    self.hot().stur_q(0, 12, src_o as i32);
                    self.hot().stur_q(1, 12, (src_o + 16) as i32);
                    self.hot().stp_q(0, 1, state_ptr, (state_imm_base + c_off) as i32);
                }
                c_off += 32;
            }
            while c_off + 16 <= chunk_bytes {
                let src_o = tail_src_off + c_off;
                if (src_o & 15) == 0 {
                    self.hot().ldr_q(0, 9, src_o);
                    self.hot().str_q(0, 12, src_o);
                } else {
                    self.hot().ldur_q(0, 9, src_o as i32);
                    self.hot().stur_q(0, 12, src_o as i32);
                }
                self.hot().str_q(0, state_ptr, state_imm_base + c_off);
                c_off += 16;
            }
            while c_off + 8 <= chunk_bytes {
                let src_o = tail_src_off + c_off;
                self.hot().ldr_x(10, 9, src_o);
                self.hot().str_x(10, 12, src_o);
                self.hot().str_x(10, state_ptr, state_imm_base + c_off);
                c_off += 8;
            }
        } else {
            let mut off = 0u32;
            while off + 32 <= span {
                self.hot().ldp_q(0, 1, 9, off as i32);
                self.hot().stp_q(0, 1, 12, off as i32);
                off += 32;
            }
            while off + 16 <= span {
                self.hot().ldr_q(0, 9, off);
                self.hot().str_q(0, 12, off);
                off += 16;
            }
            while off + 8 <= span {
                self.hot().ldr_x(10, 9, off);
                self.hot().str_x(10, 12, off);
                off += 8;
            }
            if off + 4 <= span {
                self.hot().ldr_w(10, 9, off);
                self.hot().str_w(10, 12, off);
            }
            if is_vfp {
                let mut wi = 0usize;
                while wi + 1 < words {
                    let l0 = first_lane + wi;
                    let l1 = l0 + 1;
                    let src_o = (tail_src_off + (wi as u32) * 4) as i32;
                    let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
                    let d1 = vfp_map[l1].map_or(1u32, |s| s as u32);
                    self.hot().ldp_s(d0, d1, 9, src_o);
                    if vfp_map[l0].is_none() && vfp_map[l1].is_none() {
                        self.hot().stp_s(0, 1, 23, (OFF_GUEST_VFP + (l0 as u32) * 4) as i32);
                    } else {
                        if vfp_map[l0].is_none() {
                            self.hot().str_s(0, 23, OFF_GUEST_VFP + (l0 as u32) * 4);
                        }
                        if vfp_map[l1].is_none() {
                            self.hot().str_s(1, 23, OFF_GUEST_VFP + (l1 as u32) * 4);
                        }
                    }
                    wi += 2;
                }
                if wi < words {
                    let l0 = first_lane + wi;
                    let src_o = tail_src_off + (wi as u32) * 4;
                    let d0 = vfp_map[l0].map_or(0u32, |s| s as u32);
                    self.hot().ldr_s(d0, 9, src_o);
                    if vfp_map[l0].is_none() {
                        self.hot().str_s(0, 23, OFF_GUEST_VFP + (l0 as u32) * 4);
                    }
                }
            } else {
                let mut wi = 0usize;
                while wi + 1 < words {
                    let r0 = regs[wi];
                    let r1 = regs[wi + 1];
                    let src_o = (tail_src_off + (wi as u32) * 4) as i32;
                    let d0 = reg_map[r0 as usize].map_or(10u32, |h| h as u32);
                    let d1 = reg_map[r1 as usize].map_or(11u32, |h| h as u32);
                    self.hot().ldp_w(d0, d1, 9, src_o);
                    if reg_map[r0 as usize].is_none()
                        && reg_map[r1 as usize].is_none()
                        && r1 == r0 + 1
                    {
                        self.hot().stp_w(10, 11, 21, (OFF_STATE_R + (r0 as u32) * 4) as i32);
                    } else {
                        if reg_map[r0 as usize].is_none() {
                            self.hot().str_w(10, 21, OFF_STATE_R + (r0 as u32) * 4);
                        }
                        if reg_map[r1 as usize].is_none() {
                            self.hot().str_w(11, 21, OFF_STATE_R + (r1 as u32) * 4);
                        }
                    }
                    wi += 2;
                }
                if wi < words {
                    let r0 = regs[wi];
                    let src_o = tail_src_off + (wi as u32) * 4;
                    let d0 = reg_map[r0 as usize].map_or(10u32, |h| h as u32);
                    self.hot().ldr_w(d0, 9, src_o);
                    if reg_map[r0 as usize].is_none() {
                        self.hot().str_w(10, 21, OFF_STATE_R + (r0 as u32) * 4);
                    }
                }
            }
        }

        if src_advance != 0 {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, src_advance);
            } else {
                self.hot().add_w_imm(10, src_w, src_advance);
                self.hot().str_w(10, 21, OFF_STATE_R + (rn as u32) * 4);
            }
        }
        if dst_advance != 0 {
            if let Some(h) = reg_map[rd as usize] {
                self.hot().add_w_imm(h as u32, h as u32, dst_advance);
            } else {
                self.hot().add_w_imm(10, dst_w, dst_advance);
                self.hot().str_w(10, 21, OFF_STATE_R + (rd as u32) * 4);
            }
        }

        self.emit_write_gen_update(fp_reg, total_words, done_lbl, true);

        // Cold slow path
        let gpr_f = self.flush_promoted_gpr_items(self.written_promoted_gprs);
        let vfp_f = self.flush_promoted_vfp_items(self.written_promoted_vfp);
        let gpr_r = self.reload_promoted_gpr_items(0x7FFF);
        let vfp_r = self.flush_promoted_vfp_items(0xFFFF_FFFF);
        let fault_epi = self.fault_epilogue_label();

        self.scratch.cold.bind(slow_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_f, false);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_f, false);
        if is_vfp {
            let vfp_h = match self.ctx.cfg.vfp_mode {
                0 => ShardHelper::Vfp0,
                1 => ShardHelper::Vfp1,
                _ => ShardHelper::Vfp2,
            };
            let sh_lbl = self.scratch.helpers.get_or_alloc(self.obj, vfp_h);
            for &(ld_raw, ld_pc, _, st_raw, st_pc, _) in &pairs {
                for (raw_k, pc_k) in [(ld_raw, ld_pc), (st_raw, st_pc)] {
                    self.scratch.cold.load_u32(0, raw_k);
                    self.scratch.cold.load_u32(1, pc_k);
                    self.scratch.cold.ldr_x(2, SP, self.frame_spill_off);
                    self.scratch.cold.bl_lbl(sh_lbl);
                    self.scratch.cold.ldr_w(4, 20, OFF_CTX_BLOCKS_REM);
                    self.scratch.cold.tst_w_imm(0, 0xFF);
                    self.emit_cold_b_to_cold(CC_NE, fail_lbl);
                }
            }
            self.scratch.cold.movz_w(16, 0x2000, 0);
        } else {
            let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Ldm);
            let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Stm);
            for &(_, ld_pc, lwb, _, st_pc, swb) in &pairs {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                if lwb {
                    self.scratch.cold.mov_w(14, 1);
                }
                self.scratch.cold.load_u32(2, reg_mask);
                self.append_shard_mem_call(ShardHelper::Ldm, ld_pc, false);
                self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
                if lwb {
                    self.scratch.cold.add_w_imm(14, 14, chunk_bytes);
                    self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rd as u32) * 4);
                if swb {
                    self.scratch.cold.mov_w(14, 1);
                }
                self.scratch.cold.load_u32(2, reg_mask);
                self.append_shard_mem_call(ShardHelper::Stm, st_pc, false);
                self.emit_cold_cbnz_to_cold(0, 12, fail_lbl);
                if swb {
                    self.scratch.cold.add_w_imm(14, 14, chunk_bytes);
                    self.scratch.cold.str_w(14, 21, OFF_STATE_R + (rd as u32) * 4);
                }
            }
        }
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true);
        self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.scratch.cold.b_lbl(done_lbl);
        self.scratch.cold.bind(fail_lbl);
        Self::emit_paired_gpr_ops(&mut self.scratch.cold, &gpr_r, true);
        Self::emit_paired_vfp_ops(&mut self.scratch.cold, &vfp_r, true);
        self.scratch.cold.b_lbl(fault_epi);
        n_pairs * 2
    }

    pub fn try_emit_coalesced_copy_run(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if start + 3 >= limit || self.in_cond_depth != 0 {
            return 0;
        }
        let raw0 = insns[start].raw;
        let raw1 = insns[start + 1].raw;
        let is_vfp: bool;
        let is_post: bool;
        let rn: u8;
        let rd: u8;
        let rt0: u8;
        let s_off0: u32;
        let d_off0: u32;

        if (raw0 & 0xFFF0_0000) == 0xE590_0000 && (raw1 & 0xFFF0_0000) == 0xE580_0000 {
            is_vfp = false;
            is_post = false;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((raw0 >> 12) & 0xF) as u8;
            if rt0 != ((raw1 >> 12) & 0xF) as u8
                || rn == rd
                || rn == 15
                || rd == 15
                || rt0 == 15
                || rt0 == rn
                || rt0 == rd
            {
                return 0;
            }
            s_off0 = raw0 & 0xFFF;
            d_off0 = raw1 & 0xFFF;
        } else if (raw0 & 0xFFF0_0FFF) == 0xE490_0004 && (raw1 & 0xFFF0_0FFF) == 0xE480_0004 {
            is_vfp = false;
            is_post = true;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((raw0 >> 12) & 0xF) as u8;
            if rt0 != ((raw1 >> 12) & 0xF) as u8
                || rn == rd
                || rn == 15
                || rd == 15
                || rt0 == 15
                || rt0 == rn
                || rt0 == rd
            {
                return 0;
            }
            s_off0 = 0;
            d_off0 = 0;
        } else if (raw0 & 0xFFB0_0F00) == 0xED90_0A00 && (raw1 & 0xFFB0_0F00) == 0xED80_0A00 {
            is_vfp = true;
            is_post = false;
            rn = ((raw0 >> 16) & 0xF) as u8;
            rd = ((raw1 >> 16) & 0xF) as u8;
            rt0 = ((((raw0 >> 12) & 0xF) * 2) + ((raw0 >> 22) & 1)) as u8;
            let rt1 = ((((raw1 >> 12) & 0xF) * 2) + ((raw1 >> 22) & 1)) as u8;
            if rt0 != rt1 || rn == rd || rn == 15 || rd == 15 {
                return 0;
            }
            s_off0 = (raw0 & 0xFF) * 4;
            d_off0 = (raw1 & 0xFF) * 4;
        } else {
            return 0;
        }

        let mut pairs = vec![(insns[start].pc, insns[start + 1].pc, rt0, s_off0, d_off0)];
        let mut idx = start + 2;
        while idx + 1 < limit && pairs.len() < 16 {
            let rk0 = insns[idx].raw;
            let rk1 = insns[idx + 1].raw;
            let k = pairs.len() as u32;
            let (rtk, sk, dk) = if is_post {
                if (rk0 & 0xFFF0_0FFF) != 0xE490_0004 || (rk1 & 0xFFF0_0FFF) != 0xE480_0004 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((rk0 >> 12) & 0xF) as u8;
                if rtk != ((rk1 >> 12) & 0xF) as u8 || rtk == 15 || rtk == rn || rtk == rd {
                    break;
                }
                (rtk, k * 4, k * 4)
            } else if is_vfp {
                if (rk0 & 0xFFB0_0F00) != 0xED90_0A00 || (rk1 & 0xFFB0_0F00) != 0xED80_0A00 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((((rk0 >> 12) & 0xF) * 2) + ((rk0 >> 22) & 1)) as u8;
                if rtk != ((((rk1 >> 12) & 0xF) * 2) + ((rk1 >> 22) & 1)) as u8 {
                    break;
                }
                let sk = (rk0 & 0xFF) * 4;
                let dk = (rk1 & 0xFF) * 4;
                if sk != s_off0 + k * 4 || dk != d_off0 + k * 4 {
                    break;
                }
                (rtk, sk, dk)
            } else {
                if (rk0 & 0xFFF0_0000) != 0xE590_0000 || (rk1 & 0xFFF0_0000) != 0xE580_0000 {
                    break;
                }
                if ((rk0 >> 16) & 0xF) as u8 != rn || ((rk1 >> 16) & 0xF) as u8 != rd {
                    break;
                }
                let rtk = ((rk0 >> 12) & 0xF) as u8;
                if rtk != ((rk1 >> 12) & 0xF) as u8 || rtk == 15 || rtk == rn || rtk == rd {
                    break;
                }
                let sk = rk0 & 0xFFF;
                let dk = rk1 & 0xFFF;
                if sk != s_off0 + k * 4 || dk != d_off0 + k * 4 {
                    break;
                }
                (rtk, sk, dk)
            };
            pairs.push((insns[idx].pc, insns[idx + 1].pc, rtk, sk, dk));
            idx += 2;
        }

        let count = pairs.len();
        if count < 2 {
            return 0;
        }
        let span = (count * 4) as u32;
        debug_assert!(self.plan.needs_mem_reads && self.plan.needs_mem_writes);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Rd32);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Wr32);
        self.rcache = None;
        self.w8_has_fpscr_bad = false;

        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let pc0 = insns[start].pc;

        let src_w = if s_off0 == 0 {
            self.reg_or_load(13, rn, pc0)
        } else {
            let b = self.reg_or_load(9, rn, pc0);
            self.hot().add_w_imm(13, b, s_off0);
            13
        };
        let dst_w = if d_off0 == 0 {
            self.reg_or_load(14, rd, pc0)
        } else {
            let b = self.reg_or_load(10, rd, pc0);
            self.hot().add_w_imm(14, b, d_off0);
            14
        };

        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;
        self.hot().sub_w(9, dst_w, src_w);
        self.hot().add_w_imm(9, 9, span - 1);
        self.hot().cmp_w_imm(9, 2 * span - 2);
        self.emit_cold_b(CC_LS, slow_lbl);

        self.emit_fast_read_check(src_w, span, slow_lbl, 12);
        self.hot().add_x_uxtw(9, 11, src_w, 0);
        let (fp_reg, ptr_reg) = self.emit_write_page_resolve(dst_w, span, slow_lbl, 0);
        self.hot().add_x_uxtw(12, ptr_reg, 10, 0);

        let mut off = 0u32;
        while off + 32 <= span {
            self.hot().ldp_q(0, 1, 9, off as i32);
            self.hot().stp_q(0, 1, 12, off as i32);
            off += 32;
        }
        while off + 16 <= span {
            self.hot().ldr_q(0, 9, off);
            self.hot().str_q(0, 12, off);
            off += 16;
        }
        while off + 8 <= span {
            self.hot().ldr_x(10, 9, off);
            self.hot().str_x(10, 12, off);
            off += 8;
        }
        if off + 4 <= span {
            self.hot().ldr_w(10, 9, off);
            self.hot().str_w(10, 12, off);
        }

        // Commit only the last written word for each distinct transferred reg (in order of first appearance).
        let mut last_idx: Vec<(u8, usize)> = Vec::new();
        for (k, &(_, _, rtk, _, _)) in pairs.iter().enumerate() {
            if let Some(entry) = last_idx.iter_mut().find(|e| e.0 == rtk) {
                entry.1 = k;
            } else {
                last_idx.push((rtk, k));
            }
        }
        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;
        for (rtk, last_k) in last_idx {
            let src_o = (last_k * 4) as u32;
            if is_vfp {
                let d0 = vfp_map[rtk as usize].map_or(0u32, |s| s as u32);
                self.hot().ldr_s(d0, 9, src_o);
                if vfp_map[rtk as usize].is_none() {
                    self.hot().str_s(0, 23, OFF_GUEST_VFP + (rtk as u32) * 4);
                }
            } else {
                let d0 = reg_map[rtk as usize].map_or(10u32, |h| h as u32);
                self.hot().ldr_w(d0, 9, src_o);
                if reg_map[rtk as usize].is_none() {
                    self.hot().str_w(10, 21, OFF_STATE_R + (rtk as u32) * 4);
                }
            }
        }

        if is_post {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                self.hot().add_w_imm(10, src_w, span);
                self.hot().str_w(10, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if let Some(h) = reg_map[rd as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                self.hot().add_w_imm(10, dst_w, span);
                self.hot().str_w(10, 21, OFF_STATE_R + (rd as u32) * 4);
            }
        }

        self.emit_write_gen_update(fp_reg, count as u32, done_lbl, true);

        // Cold fallback
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        for &(ld_pc, st_pc, rtk, sk, dk) in &pairs {
            if let Some(h) = reg_map[rn as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if !is_post && sk != 0 {
                self.scratch.cold.add_w_imm(1, 1, sk);
            }
            self.append_shard_mem_call(ShardHelper::Rd32, ld_pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if is_vfp {
                if let Some(s) = vfp_map[rtk as usize] {
                    self.scratch.cold.fmov_s_w(s as u32, 0);
                } else {
                    self.scratch.cold.str_w(0, 23, OFF_GUEST_VFP + (rtk as u32) * 4);
                }
            } else if let Some(h) = reg_map[rtk as usize] {
                self.scratch.cold.mov_w(h as u32, 0);
            } else {
                self.scratch.cold.str_w(0, 21, OFF_STATE_R + (rtk as u32) * 4);
            }
            if is_post {
                if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, 4);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
            self.scratch.cold.mov_w(2, 0);
            if let Some(h) = reg_map[rd as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rd as u32) * 4);
            }
            if !is_post && dk != 0 {
                self.scratch.cold.add_w_imm(1, 1, dk);
            }
            self.append_shard_mem_call(ShardHelper::Wr32, st_pc, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if is_post {
                if let Some(h) = reg_map[rd as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, 4);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rd as u32) * 4);
                }
            }
        }
        self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.scratch.cold.b_lbl(done_lbl);
        count * 2
    }

    pub fn try_emit_coalesced_mem_run(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if start + 1 >= limit {
            return 0;
        }
        let raw0 = insns[start].raw;
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum Kind { Vldr, Vstr, Ldr, Str, PostStr, PostLdr }
        let kind = if (raw0 & 0xFF30_0F00) == 0xED10_0A00 {
            Kind::Vldr
        } else if (raw0 & 0xFF30_0F00) == 0xED00_0A00 {
            Kind::Vstr
        } else if (raw0 & 0xFF70_0000) == 0xE510_0000 {
            Kind::Ldr
        } else if (raw0 & 0xFF70_0000) == 0xE500_0000 {
            Kind::Str
        } else if (raw0 & 0xFFF0_0FFF) == 0xE480_0004 {
            Kind::PostStr
        } else if (raw0 & 0xFFF0_0FFF) == 0xE490_0004 {
            Kind::PostLdr
        } else {
            return 0;
        };

        let rn = ((raw0 >> 16) & 0xF) as u8;
        if rn == 15 {
            return 0;
        }
        let is_vfp = matches!(kind, Kind::Vldr | Kind::Vstr);
        let is_post_inc = matches!(kind, Kind::PostStr | Kind::PostLdr);
        let is_load = matches!(kind, Kind::Vldr | Kind::Ldr | Kind::PostLdr);

        let mut run: Vec<(u32, i32, u8)> = Vec::new();
        let mut min_off: i32;
        let mut max_off: i32;
        let mut rn_overwritten: bool;

        if is_post_inc {
            let pat = raw0 & 0xFFF0_0FFF;
            let mut idx = start;
            while idx < limit && run.len() < 16 {
                let rk = insns[idx].raw;
                if (rk & 0xFFF0_0FFF) != pat || ((rk >> 16) & 0xF) as u8 != rn {
                    break;
                }
                let reg_k = ((rk >> 12) & 0xF) as u8;
                if reg_k == 15 || reg_k == rn {
                    break;
                }
                run.push((insns[idx].pc, (run.len() * 4) as i32, reg_k));
                idx += 1;
            }
            if run.len() < 2 {
                return 0;
            }
            min_off = 0;
            max_off = ((run.len() - 1) * 4) as i32;
            rn_overwritten = true;
        } else {
            let mask = if is_vfp { 0xFF30_0F00 } else { 0xFF70_0000 };
            let pat = raw0 & mask;
            let decode_item = |raw: u32| -> Option<(u8, i32)> {
                if (raw & mask) != pat || ((raw >> 16) & 0xF) as u8 != rn {
                    return None;
                }
                let (reg, imm) = if is_vfp {
                    let r = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                    (r, ((raw & 0xFF) * 4) as i32)
                } else {
                    let r = ((raw >> 12) & 0xF) as u8;
                    if r == 15 {
                        return None;
                    }
                    (r, (raw & 0xFFF) as i32)
                };
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                Some((reg, off))
            };
            let Some((first_reg, first_off)) = decode_item(raw0) else { return 0 };
            run.push((insns[start].pc, first_off, first_reg));
            min_off = first_off;
            max_off = first_off;
            rn_overwritten = kind == Kind::Ldr && first_reg == rn;
            let mut idx = start + 1;
            while idx < limit && run.len() < 16 && !rn_overwritten {
                let Some((reg_k, off_k)) = decode_item(insns[idx].raw) else { break };
                if ((off_k - first_off) & 3) != 0 {
                    break;
                }
                let new_min = min_off.min(off_k);
                let new_max = max_off.max(off_k);
                if (new_max + 4) - new_min > 256 {
                    break;
                }
                run.push((insns[idx].pc, off_k, reg_k));
                min_off = new_min;
                max_off = new_max;
                if kind == Kind::Ldr && reg_k == rn {
                    rn_overwritten = true;
                }
                idx += 1;
            }
            if run.len() < 2 {
                return 0;
            }
        }

        let count = run.len();
        debug_assert!(self.needs_memory_reg);
        let had_w8 = self.w8_has_fpscr_bad;
        let mut reuse_rcache = false;
        let mut cache_base_off = min_off;
        if is_load && !is_post_inc && self.in_cond_depth == 0 {
            if let Some((rc_rn, c_off)) = self.rcache {
                if rc_rn == rn {
                    let d_min = min_off - c_off;
                    let d_max = (max_off + 4) - c_off;
                    if d_min >= 0 && d_max <= 0xFFF && (d_min & 3) == 0 && (max_off - c_off) <= 252 {
                        reuse_rcache = true;
                        cache_base_off = c_off;
                    }
                }
            }
        }
        if is_load {
            if !reuse_rcache {
                self.rcache = None;
            } else if !is_vfp {
                for &(_, _, reg_k) in &run {
                    self.invalidate_rcache_reg(reg_k);
                }
            }
        } else if is_post_inc {
            self.invalidate_rcache_reg(rn);
        }
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;

        let span = ((max_off + 4) - min_off) as u32;
        let pc0 = run[0].0;
        let addr_w = if !reuse_rcache {
            if min_off == 0 {
                self.reg_or_load(13, rn, pc0)
            } else {
                let base = self.reg_or_load(9, rn, pc0);
                if min_off > 0 {
                    self.hot().add_w_imm(13, base, min_off as u32);
                } else {
                    self.hot().sub_w_imm(13, base, (-min_off) as u32);
                }
                13
            }
        } else {
            13
        };

        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;

        if is_load {
            debug_assert!(self.plan.needs_mem_reads);
            let seed_rcache = !reuse_rcache
                && !is_post_inc
                && !rn_overwritten
                && min_off >= 0
                && self.in_cond_depth == 0
                && run.iter().any(|&(pc_k, _, _)| self.rcache_seed_pcs.contains(&pc_k));
            let base_ptr = if reuse_rcache {
                let d_max = ((max_off + 4) - cache_base_off) as u32;
                self.hot().cmp_w_imm(16, 4096 - d_max);
                self.emit_cold_b(CC_HI, slow_lbl);
                15u32
            } else {
                let off_reg = if seed_rcache { 16 } else { 12 };
                let bp = if seed_rcache { 15u32 } else { 12u32 };
                self.emit_fast_read_check(addr_w, span, slow_lbl, off_reg);
                self.hot().add_x_uxtw(bp, 11, addr_w, 0);
                bp
            };
            let mut k = 0usize;
            while k < count {
                let (_, off0, reg0) = run[k];
                let rel0 = (off0 - cache_base_off) as i32;
                let mut paired = false;
                if k + 1 < count {
                    let (_, off1, reg1) = run[k + 1];
                    let rel1 = (off1 - cache_base_off) as i32;
                    if rel1 == rel0 + 4 {
                        if is_vfp {
                            let d0 = vfp_map[reg0 as usize].map_or(0u32, |s| s as u32);
                            let d1 = vfp_map[reg1 as usize].map_or(1u32, |s| s as u32);
                            if d0 != d1 {
                                self.hot().ldp_s(d0, d1, base_ptr, rel0);
                                if vfp_map[reg0 as usize].is_none()
                                    && vfp_map[reg1 as usize].is_none()
                                    && reg1 == reg0 + 1
                                {
                                    self.hot().stp_s(0, 1, 23, (OFF_GUEST_VFP + (reg0 as u32) * 4) as i32);
                                } else {
                                    if vfp_map[reg0 as usize].is_none() {
                                        self.hot().str_s(0, 23, OFF_GUEST_VFP + (reg0 as u32) * 4);
                                    }
                                    if vfp_map[reg1 as usize].is_none() {
                                        self.hot().str_s(1, 23, OFF_GUEST_VFP + (reg1 as u32) * 4);
                                    }
                                }
                                paired = true;
                            }
                        } else {
                            let d0 = reg_map[reg0 as usize].map_or(9u32, |h| h as u32);
                            let d1 = reg_map[reg1 as usize].map_or(10u32, |h| h as u32);
                            if d0 != d1 {
                                self.hot().ldp_w(d0, d1, base_ptr, rel0);
                                if reg_map[reg0 as usize].is_none()
                                    && reg_map[reg1 as usize].is_none()
                                    && reg1 == reg0 + 1
                                {
                                    self.hot().stp_w(9, 10, 21, (OFF_STATE_R + (reg0 as u32) * 4) as i32);
                                } else {
                                    if reg_map[reg0 as usize].is_none() {
                                        self.hot().str_w(9, 21, OFF_STATE_R + (reg0 as u32) * 4);
                                    }
                                    if reg_map[reg1 as usize].is_none() {
                                        self.hot().str_w(10, 21, OFF_STATE_R + (reg1 as u32) * 4);
                                    }
                                }
                                paired = true;
                            }
                        }
                    }
                }
                if paired {
                    k += 2;
                } else {
                    if is_vfp {
                        let d0 = vfp_map[reg0 as usize].map_or(0u32, |s| s as u32);
                        self.hot().ldr_s(d0, base_ptr, rel0 as u32);
                        if vfp_map[reg0 as usize].is_none() {
                            self.hot().str_s(0, 23, OFF_GUEST_VFP + (reg0 as u32) * 4);
                        }
                    } else {
                        let d0 = reg_map[reg0 as usize].map_or(9u32, |h| h as u32);
                        self.hot().ldr_w(d0, base_ptr, rel0 as u32);
                        if reg_map[reg0 as usize].is_none() {
                            self.hot().str_w(9, 21, OFF_STATE_R + (reg0 as u32) * 4);
                        }
                    }
                    k += 1;
                }
            }
            if is_post_inc {
                if let Some(h) = reg_map[rn as usize] {
                    self.hot().add_w_imm(h as u32, h as u32, span);
                } else {
                    self.hot().add_w_imm(14, addr_w, span);
                    self.hot().str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
            self.hot().bind(done_lbl);
            if seed_rcache {
                self.rcache = Some((rn, min_off));
            } else if reuse_rcache && rn_overwritten {
                self.rcache = None;
            }

            let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Rd32);
            let fault_epi = self.fault_epilogue_label();
            self.scratch.cold.bind(slow_lbl);
            if kind == Kind::Ldr {
                if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.str_w(h as u32, SP, self.spill0_off);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.str_w(9, SP, self.spill0_off);
                }
            }
            for &(pc_k, off_k, reg_k) in &run {
                if kind == Kind::Ldr {
                    self.scratch.cold.ldr_w(1, SP, self.spill0_off);
                } else if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.mov_w(1, h as u32);
                } else {
                    self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
                }
                if !is_post_inc {
                    if off_k > 0 {
                        self.scratch.cold.add_w_imm(1, 1, off_k as u32);
                    } else if off_k < 0 {
                        self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32);
                    }
                }
                self.append_shard_mem_call(ShardHelper::Rd32, pc_k, true);
                self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                if is_vfp {
                    if let Some(s) = vfp_map[reg_k as usize] {
                        self.scratch.cold.fmov_s_w(s as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, 23, OFF_GUEST_VFP + (reg_k as u32) * 4);
                    }
                } else if let Some(h) = reg_map[reg_k as usize] {
                    self.scratch.cold.mov_w(h as u32, 0);
                } else {
                    self.scratch.cold.str_w(0, 21, OFF_STATE_R + (reg_k as u32) * 4);
                }
                if is_post_inc {
                    if let Some(h) = reg_map[rn as usize] {
                        self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                    } else {
                        self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                        self.scratch.cold.add_w_imm(9, 9, 4);
                        self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    }
                }
            }
            if had_w8 {
                self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
            }
            if self.x3_gen_valid {
                self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
            }
            self.scratch.cold.b_lbl(done_lbl);
            return count;
        }

        // Coalesced store run
        debug_assert!(self.plan.needs_mem_writes);
        let _ = self.scratch.helpers.get_or_alloc(self.obj, ShardHelper::Wr32);
        let (fp_reg, ptr_reg) = self.emit_write_page_resolve(addr_w, span, slow_lbl, 0);
        self.hot().add_x_uxtw(12, ptr_reg, 10, 0);
        let mut k = 0usize;
        while k < count {
            let (_, off0, reg0) = run[k];
            let rel0 = (off0 - min_off) as i32;
            if k + 1 < count && (run[k + 1].1 - min_off) == rel0 + 4 {
                let reg1 = run[k + 1].2;
                if is_vfp {
                    if vfp_map[reg0 as usize].is_none()
                        && vfp_map[reg1 as usize].is_none()
                        && reg1 == reg0 + 1
                    {
                        self.hot().ldp_s(0, 1, 23, (OFF_GUEST_VFP + (reg0 as u32) * 4) as i32);
                        self.hot().stp_s(0, 1, 12, rel0);
                    } else {
                        let s0 = if let Some(s) = vfp_map[reg0 as usize] {
                            s as u32
                        } else {
                            self.hot().ldr_s(0, 23, OFF_GUEST_VFP + (reg0 as u32) * 4);
                            0
                        };
                        let s1 = if reg1 == reg0 {
                            s0
                        } else if let Some(s) = vfp_map[reg1 as usize] {
                            s as u32
                        } else {
                            self.hot().ldr_s(1, 23, OFF_GUEST_VFP + (reg1 as u32) * 4);
                            1
                        };
                        self.hot().stp_s(s0, s1, 12, rel0);
                    }
                } else if reg_map[reg0 as usize].is_none()
                    && reg_map[reg1 as usize].is_none()
                    && reg1 == reg0 + 1
                {
                    self.hot().ldp_w(9, 10, 21, (OFF_STATE_R + (reg0 as u32) * 4) as i32);
                    self.hot().stp_w(9, 10, 12, rel0);
                } else {
                    let s0 = if let Some(h) = reg_map[reg0 as usize] {
                        h as u32
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (reg0 as u32) * 4);
                        9
                    };
                    let s1 = if let Some(h) = reg_map[reg1 as usize] {
                        h as u32
                    } else {
                        self.hot().ldr_w(10, 21, OFF_STATE_R + (reg1 as u32) * 4);
                        10
                    };
                    self.hot().stp_w(s0, s1, 12, rel0);
                }
                k += 2;
            } else {
                if is_vfp {
                    let s0 = if let Some(s) = vfp_map[reg0 as usize] {
                        s as u32
                    } else {
                        self.hot().ldr_s(0, 23, OFF_GUEST_VFP + (reg0 as u32) * 4);
                        0
                    };
                    self.hot().str_s(s0, 12, rel0 as u32);
                } else {
                    let s0 = if let Some(h) = reg_map[reg0 as usize] {
                        h as u32
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (reg0 as u32) * 4);
                        9
                    };
                    self.hot().str_w(s0, 12, rel0 as u32);
                }
                k += 1;
            }
        }
        let wrap_done_lbl = if is_post_inc { self.new_label() } else { done_lbl };
        self.emit_write_gen_update(fp_reg, count as u32, wrap_done_lbl, true);
        if is_post_inc {
            if let Some(h) = reg_map[rn as usize] {
                self.hot().add_w_imm(h as u32, h as u32, span);
            } else {
                self.hot().add_w_imm(14, addr_w, span);
                self.hot().str_w(14, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            self.hot().bind(done_lbl);
        }

        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        for &(pc_k, off_k, reg_k) in &run {
            if let Some(h) = reg_map[rn as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if !is_post_inc {
                if off_k > 0 {
                    self.scratch.cold.add_w_imm(1, 1, off_k as u32);
                } else if off_k < 0 {
                    self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32);
                }
            }
            if is_vfp {
                if let Some(s) = vfp_map[reg_k as usize] {
                    self.scratch.cold.fmov_w_s(2, s as u32);
                } else {
                    self.scratch.cold.ldr_w(2, 23, OFF_GUEST_VFP + (reg_k as u32) * 4);
                }
            } else if let Some(h) = reg_map[reg_k as usize] {
                self.scratch.cold.mov_w(2, h as u32);
            } else {
                self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (reg_k as u32) * 4);
            }
            self.append_shard_mem_call(ShardHelper::Wr32, pc_k, true);
            self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
            if is_post_inc {
                if let Some(h) = reg_map[rn as usize] {
                    self.scratch.cold.add_w_imm(h as u32, h as u32, 4);
                } else {
                    self.scratch.cold.ldr_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                    self.scratch.cold.add_w_imm(9, 9, 4);
                    self.scratch.cold.str_w(9, 21, OFF_STATE_R + (rn as u32) * 4);
                }
            }
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.scratch.cold.b_lbl(done_lbl);
        count
    }

    pub fn try_emit_coalesced_init_stores(
        &mut self,
        insns: &[IrInsn],
        start: usize,
        limit: usize,
    ) -> usize {
        if start + 1 >= limit || self.in_cond_depth != 0 || !self.plan.needs_mem_writes {
            return 0;
        }
        let allow_vfp = self.plan.needs_guest;
        let decode_mem = |raw: u32, pc: u32| -> Option<(InitItem, u8, i32, i32, bool)> {
            if (raw & 0xFF20_0000) == 0xE500_0000 {
                let is_load = (raw & (1 << 20)) != 0;
                let sz = if (raw & (1 << 22)) != 0 { 1u32 } else { 4u32 };
                let imm = (raw & 0xFFF) as i32;
                let rt = ((raw >> 12) & 0xF) as u8;
                let rn_s = ((raw >> 16) & 0xF) as u8;
                if rt == 15 || rn_s == 15 || (is_load && rt == rn_s) {
                    return None;
                }
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                let it = if is_load {
                    InitItem::Ldr { pc, sz, rt, off, signed: false }
                } else {
                    InitItem::Str { pc, sz, rt, off }
                };
                return Some((it, rn_s, off, off + sz as i32, !is_load));
            }
            if (raw & 0xFF60_0090) == 0xE140_0090 {
                let is_load = (raw & (1 << 20)) != 0;
                let op = (raw >> 5) & 3;
                let (sz, signed) = if !is_load {
                    if op != 1 { return None; }
                    (2u32, false)
                } else {
                    match op {
                        1 => (2u32, false),
                        2 => (1u32, true),
                        3 => (2u32, true),
                        _ => return None,
                    }
                };
                let rt = ((raw >> 12) & 0xF) as u8;
                let rn_s = ((raw >> 16) & 0xF) as u8;
                if rt == 15 || rn_s == 15 || (is_load && rt == rn_s) {
                    return None;
                }
                let imm = (((raw >> 4) & 0xF0) | (raw & 0xF)) as i32;
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                let it = if is_load {
                    InitItem::Ldr { pc, sz, rt, off, signed }
                } else {
                    InitItem::Str { pc, sz, rt, off }
                };
                return Some((it, rn_s, off, off + sz as i32, !is_load));
            }
            if allow_vfp && (raw & 0xFF20_0F00) == 0xED00_0A00 {
                let rn_s = ((raw >> 16) & 0xF) as u8;
                if rn_s == 15 {
                    return None;
                }
                let is_load = (raw & (1 << 20)) != 0;
                let vt = ((((raw >> 12) & 0xF) * 2) + ((raw >> 22) & 1)) as u8;
                let imm = ((raw & 0xFF) * 4) as i32;
                let off = if (raw & (1 << 23)) != 0 { imm } else { -imm };
                let it = if is_load {
                    InitItem::Vldr { pc, vt, off }
                } else {
                    InitItem::Vstr { pc, vt, off }
                };
                return Some((it, rn_s, off, off + 4, !is_load));
            }
            None
        };

        let Some((it0, rn, mut min_off, mut max_end, is_st0)) =
            decode_mem(insns[start].raw, insns[start].pc)
        else {
            return 0;
        };
        let mut items = vec![it0];
        let mut mem_count = 1usize;
        let mut store_count = if is_st0 { 1usize } else { 0 };
        let mut load_count = if is_st0 { 0usize } else { 1 };
        let mut alu_count = 0usize;
        let mut last_mem_len = 1usize;
        let mut last_mem_alu_count = 0usize;
        let mut alu_gap = 0usize;
        let mut idx = start + 1;
        let lit_img = if self.ctx.cfg.fold_literals { self.ctx.literal_image } else { None };

        while idx < limit && mem_count < 16 {
            let rk = insns[idx].raw;
            let pc_k = insns[idx].pc;
            if let Some((itk, rn_k, off_k, end_k, is_st)) = decode_mem(rk, pc_k) {
                if rn_k == rn {
                    let new_min = min_off.min(off_k);
                    let new_end = max_end.max(end_k);
                    if new_end - new_min > 256 {
                        break;
                    }
                    min_off = new_min;
                    max_end = new_end;
                    items.push(itk);
                    mem_count += 1;
                    if is_st { store_count += 1; } else { load_count += 1; }
                    last_mem_len = items.len();
                    last_mem_alu_count = alu_count;
                    alu_gap = 0;
                    idx += 1;
                    continue;
                }
            }
            if alu_gap >= 3 || (rk >> 28) != 0xE {
                break;
            }
            let alu_item = if (rk & 0x0FB0_0000) == 0x0300_0000 {
                let rd = ((rk >> 12) & 0xF) as u8;
                if rd != 15 && rd != rn {
                    let imm16 = ((rk >> 4) & 0xF000) | (rk & 0xFFF);
                    Some(InitItem::Movwt { is_movt: (rk & (1 << 22)) != 0, rd, imm16 })
                } else {
                    None
                }
            } else if (rk & 0x0E10_0000) == 0x0200_0000 {
                let opcode = (rk >> 21) & 0xF;
                let rd = ((rk >> 12) & 0xF) as u8;
                let rn_a = ((rk >> 16) & 0xF) as u8;
                if matches!(opcode, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
                    && rd != 15
                    && rd != rn
                    && (matches!(opcode, 0xD | 0xF) || rn_a != 15)
                {
                    let imm = (rk & 0xFF).rotate_right(((rk >> 8) & 0xF) * 2);
                    Some(InitItem::DpImm { opcode, rd, rn: rn_a, imm })
                } else {
                    None
                }
            } else if (rk & 0x0E10_0010) == 0x0000_0000 && (rk & 0x0190_0000) != 0x0100_0000 {
                let opcode = (rk >> 21) & 0xF;
                let rd = ((rk >> 12) & 0xF) as u8;
                let rn_a = ((rk >> 16) & 0xF) as u8;
                let rm_a = (rk & 0xF) as u8;
                let stype = (rk >> 5) & 3;
                let amount = (rk >> 7) & 0x1F;
                if matches!(opcode, 0x0 | 0x1 | 0x2 | 0x3 | 0x4 | 0xC | 0xD | 0xE | 0xF)
                    && !(stype == 3 && amount == 0)
                    && rd != 15
                    && rd != rn
                    && rm_a != 15
                    && (matches!(opcode, 0xD | 0xF) || rn_a != 15)
                {
                    Some(InitItem::DpReg { opcode, rd, rn: rn_a, rm: rm_a, stype, amount })
                } else {
                    None
                }
            } else if (rk & 0xFF7F_0000) == 0xE51F_0000 {
                let rd = ((rk >> 12) & 0xF) as u8;
                if rd != 15 && rd != rn {
                    if let Some(li) = lit_img {
                        let imm = rk & 0xFFF;
                        let addr = if (rk & (1 << 23)) != 0 {
                            pc_k.wrapping_add(8).wrapping_add(imm)
                        } else {
                            pc_k.wrapping_add(8).wrapping_sub(imm)
                        };
                        li.word(addr, 4).map(|v| InitItem::Lit { rd, val: v as u32, addr })
                    } else {
                        None
                    }
                } else {
                    None
                }
            } else {
                None
            };
            let Some(ai) = alu_item else { break };
            items.push(ai);
            alu_count += 1;
            alu_gap += 1;
            idx += 1;
        }

        if store_count < 1 || mem_count < 2 {
            return 0;
        }
        items.truncate(last_mem_len);
        if load_count == 0 && last_mem_alu_count == 0 {
            if items.iter().all(|it| matches!(it, InitItem::Vstr { .. })) {
                return 0;
            }
            if items.iter().all(|it| matches!(it, InitItem::Str { sz: 4, .. })) {
                return 0;
            }
        }

        debug_assert!(self.needs_memory_reg && self.plan.needs_mem_writes);
        let had_w8 = self.w8_has_fpscr_bad;
        for &it in &items {
            match it {
                InitItem::Lit { rd, addr, .. } => {
                    self.scratch.folded_literals.insert(addr);
                    self.invalidate_rcache_reg(rd);
                }
                InitItem::Movwt { rd, .. }
                | InitItem::DpImm { rd, .. }
                | InitItem::DpReg { rd, .. } => self.invalidate_rcache_reg(rd),
                InitItem::Ldr { rt, .. } => self.invalidate_rcache_reg(rt),
                _ => {}
            }
        }
        self.emit_materialize_nzcv();
        self.hw_nzcv_valid = false;
        self.hw_nz_valid = false;

        let span = (max_end - min_off) as u32;
        let pc0 = insns[start].pc;
        let addr_w = if min_off == 0 {
            self.reg_or_load(13, rn, pc0)
        } else {
            let base = self.reg_or_load(9, rn, pc0);
            if min_off > 0 {
                self.hot().add_w_imm(13, base, min_off as u32);
            } else {
                self.hot().sub_w_imm(13, base, (-min_off) as u32);
            }
            13
        };

        let slow_lbl = self.new_label();
        let done_lbl = self.new_label();
        let (fp_reg, ptr_reg) = self.emit_write_page_resolve(addr_w, span, slow_lbl, 0);
        self.hot().add_x_uxtw(12, ptr_reg, 10, 0);

        let reg_map = self.plan.reg_map;
        let vfp_map = self.plan.vfp_map;
        let mut hot_state: [Option<u8>; 2] = [None, None];
        let mut k = 0usize;
        let n_items = items.len();
        while k < n_items {
            let it = items[k];
            if !it.is_mem() {
                emit_pure_alu_item(&mut self.hot(), it, &reg_map, &mut hot_state);
                k += 1;
                continue;
            }
            match it {
                InitItem::Ldr { sz, rt, off, signed, .. } => {
                    let rel = (off - min_off) as i32;
                    let d = reg_map[rt as usize].map_or(9u32, |h| h as u32);
                    match sz {
                        1 => {
                            if signed { self.hot().ldrsb_w(d, 12, rel as u32); }
                            else { self.hot().ldrb(d, 12, rel as u32); }
                        }
                        2 => {
                            if (rel & 1) == 0 {
                                if signed { self.hot().ldrsh_w(d, 12, rel as u32); }
                                else { self.hot().ldrh(d, 12, rel as u32); }
                            } else if signed {
                                self.hot().ldursh_w(d, 12, rel);
                            } else {
                                self.hot().ldurh(d, 12, rel);
                            }
                        }
                        _ => {
                            if (rel & 3) == 0 { self.hot().ldr_w(d, 12, rel as u32); }
                            else { self.hot().ldur_w(d, 12, rel); }
                        }
                    }
                    if reg_map[rt as usize].is_some() {
                        if hot_state[0] == Some(rt) { hot_state[0] = None; }
                        if hot_state[1] == Some(rt) { hot_state[1] = None; }
                    } else {
                        self.hot().str_w(9, 21, OFF_STATE_R + (rt as u32) * 4);
                        hot_state[0] = Some(rt);
                        if hot_state[1] == Some(rt) { hot_state[1] = None; }
                    }
                    k += 1;
                }
                InitItem::Vldr { vt, off, .. } => {
                    let rel = (off - min_off) as i32;
                    let d_s = vfp_map[vt as usize].map_or(0u32, |s| s as u32);
                    if (rel & 3) == 0 { self.hot().ldr_s(d_s, 12, rel as u32); }
                    else { self.hot().ldur_s(d_s, 12, rel); }
                    if vfp_map[vt as usize].is_none() {
                        self.hot().str_s(0, 23, OFF_GUEST_VFP + (vt as u32) * 4);
                    }
                    k += 1;
                }
                InitItem::Vstr { vt: vt0, off: off0, .. } => {
                    let rel0 = (off0 - min_off) as i32;
                    if (rel0 & 3) == 0 && k + 1 < n_items {
                        if let InitItem::Vstr { vt: vt1, off: off1, .. } = items[k + 1] {
                            if (off1 - min_off) == rel0 + 4 {
                                let s0 = if let Some(s) = vfp_map[vt0 as usize] {
                                    s as u32
                                } else {
                                    self.hot().ldr_s(0, 23, OFF_GUEST_VFP + (vt0 as u32) * 4);
                                    0
                                };
                                let s1 = if vt1 == vt0 {
                                    s0
                                } else if let Some(s) = vfp_map[vt1 as usize] {
                                    s as u32
                                } else {
                                    self.hot().ldr_s(1, 23, OFF_GUEST_VFP + (vt1 as u32) * 4);
                                    1
                                };
                                self.hot().stp_s(s0, s1, 12, rel0);
                                k += 2;
                                continue;
                            }
                        }
                    }
                    let s0 = if let Some(s) = vfp_map[vt0 as usize] {
                        s as u32
                    } else {
                        self.hot().ldr_s(0, 23, OFF_GUEST_VFP + (vt0 as u32) * 4);
                        0
                    };
                    if (rel0 & 3) == 0 { self.hot().str_s(s0, 12, rel0 as u32); }
                    else { self.hot().stur_s(s0, 12, rel0); }
                    k += 1;
                }
                InitItem::Str { sz: sz0, rt: rt0, off: off0, .. } => {
                    let rel0 = (off0 - min_off) as i32;
                    if sz0 == 4 && (rel0 & 3) == 0 && k + 1 < n_items {
                        if let InitItem::Str { sz: 4, rt: rt1, off: off1, .. } = items[k + 1] {
                            if (off1 - min_off) == rel0 + 4 {
                                let s0 = if let Some(h) = reg_map[rt0 as usize] {
                                    h as u32
                                } else if hot_state[0] == Some(rt0) {
                                    9
                                } else if hot_state[1] == Some(rt0) {
                                    WZR
                                } else {
                                    self.hot().ldr_w(9, 21, OFF_STATE_R + (rt0 as u32) * 4);
                                    hot_state[0] = Some(rt0);
                                    9
                                };
                                let s1 = if rt1 == rt0 {
                                    s0
                                } else if let Some(h) = reg_map[rt1 as usize] {
                                    h as u32
                                } else if hot_state[0] == Some(rt1) {
                                    9
                                } else if hot_state[1] == Some(rt1) {
                                    WZR
                                } else {
                                    self.hot().ldr_w(10, 21, OFF_STATE_R + (rt1 as u32) * 4);
                                    10
                                };
                                self.hot().stp_w(s0, s1, 12, rel0);
                                k += 2;
                                continue;
                            }
                        }
                    }
                    let s0 = if let Some(h) = reg_map[rt0 as usize] {
                        h as u32
                    } else if hot_state[0] == Some(rt0) {
                        9
                    } else if hot_state[1] == Some(rt0) {
                        WZR
                    } else {
                        self.hot().ldr_w(9, 21, OFF_STATE_R + (rt0 as u32) * 4);
                        hot_state[0] = Some(rt0);
                        9
                    };
                    match sz0 {
                        1 => self.hot().strb(s0, 12, rel0 as u32),
                        2 => {
                            if (rel0 & 1) == 0 { self.hot().strh(s0, 12, rel0 as u32); }
                            else { self.hot().sturh(s0, 12, rel0); }
                        }
                        _ => {
                            if (rel0 & 3) == 0 { self.hot().str_w(s0, 12, rel0 as u32); }
                            else { self.hot().stur_w(s0, 12, rel0); }
                        }
                    }
                    k += 1;
                }
                _ => unreachable!(),
            }
        }

        self.emit_write_gen_update(fp_reg, store_count as u32, done_lbl, true);

        // Cold fallback
        let fault_epi = self.fault_epilogue_label();
        self.scratch.cold.bind(slow_lbl);
        let mut cold_state: [Option<u8>; 2] = [None, None];
        for &it in &items {
            if !it.is_mem() {
                emit_pure_alu_item(&mut self.scratch.cold, it, &reg_map, &mut cold_state);
                continue;
            }
            let off_k = match it {
                InitItem::Ldr { off, .. }
                | InitItem::Str { off, .. }
                | InitItem::Vldr { off, .. }
                | InitItem::Vstr { off, .. } => off,
                _ => unreachable!(),
            };
            if let Some(h) = reg_map[rn as usize] {
                self.scratch.cold.mov_w(1, h as u32);
            } else {
                self.scratch.cold.ldr_w(1, 21, OFF_STATE_R + (rn as u32) * 4);
            }
            if off_k > 0 {
                self.scratch.cold.add_w_imm(1, 1, off_k as u32);
            } else if off_k < 0 {
                self.scratch.cold.sub_w_imm(1, 1, (-off_k) as u32);
            }
            match it {
                InitItem::Ldr { pc: pc_k, sz: sz_k, rt: rt_k, signed: signed_k, .. } => {
                    let sh = match sz_k {
                        1 => ShardHelper::Rd8,
                        2 => ShardHelper::Rd16,
                        _ => ShardHelper::Rd32,
                    };
                    self.append_shard_mem_call(sh, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    if signed_k {
                        if sz_k == 1 { self.scratch.cold.sxtb_w(0, 0); }
                        else { self.scratch.cold.sxth_w(0, 0); }
                    }
                    if let Some(h) = reg_map[rt_k as usize] {
                        self.scratch.cold.mov_w(h as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, 21, OFF_STATE_R + (rt_k as u32) * 4);
                    }
                }
                InitItem::Vldr { pc: pc_k, vt: rt_k, .. } => {
                    self.append_shard_mem_call(ShardHelper::Rd32, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                    if let Some(s) = vfp_map[rt_k as usize] {
                        self.scratch.cold.fmov_s_w(s as u32, 0);
                    } else {
                        self.scratch.cold.str_w(0, 23, OFF_GUEST_VFP + (rt_k as u32) * 4);
                    }
                }
                InitItem::Vstr { pc: pc_k, vt: rt_k, .. } => {
                    if let Some(s) = vfp_map[rt_k as usize] {
                        self.scratch.cold.fmov_w_s(2, s as u32);
                    } else {
                        self.scratch.cold.ldr_w(2, 23, OFF_GUEST_VFP + (rt_k as u32) * 4);
                    }
                    self.append_shard_mem_call(ShardHelper::Wr32, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                }
                InitItem::Str { pc: pc_k, sz: sz_k, rt: rt_k, .. } => {
                    let sh = match sz_k {
                        1 => ShardHelper::Wr8,
                        2 => ShardHelper::Wr16,
                        _ => ShardHelper::Wr32,
                    };
                    if let Some(h) = reg_map[rt_k as usize] {
                        self.scratch.cold.mov_w(2, h as u32);
                    } else if cold_state[0] == Some(rt_k) {
                        self.scratch.cold.mov_w(2, 9);
                    } else if cold_state[1] == Some(rt_k) {
                        self.scratch.cold.mov_w(2, WZR);
                    } else {
                        self.scratch.cold.ldr_w(2, 21, OFF_STATE_R + (rt_k as u32) * 4);
                    }
                    self.append_shard_mem_call(sh, pc_k, true);
                    self.emit_cold_cbnz_to_cold(0, 12, fault_epi);
                }
                _ => unreachable!(),
            }
            cold_state = [None, None];
        }
        if had_w8 {
            self.scratch.cold.ldr_w(8, SP, self.fpscr_spill_off as u32);
        }
        self.scratch.cold.ldur_x(3, 22, OFF_MEM_REL_RANGE_GEN);
        self.scratch.cold.b_lbl(done_lbl);
        n_items
    }
}
