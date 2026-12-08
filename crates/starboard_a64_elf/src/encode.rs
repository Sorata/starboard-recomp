//! ARMv8-A AArch64 32-bit instruction encoder.
//!
//! Zero external dependencies. Covers the complete scalar integer, branch,
//! memory (GPR + SIMD/FP S/D/Q), scalar floating-point, SIMD-scalar convert,
//! and system register subset used by `starboard-nx` Switch ports.

#![allow(dead_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RegKind {
    W, // 32-bit GPR (0..30, 31 = wzr or wsp depending on context)
    X, // 64-bit GPR (0..30, 31 = xzr or sp depending on context)
    S, // 32-bit FP/SIMD
    D, // 64-bit FP/SIMD
    Q, // 128-bit FP/SIMD
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reg {
    pub kind: RegKind,
    pub num: u8,    // 0..31
    pub is_sp: bool, // true iff explicitly sp/wsp (not xzr/wzr)
}

impl Reg {
    #[inline]
    pub const fn is_64(self) -> bool {
        matches!(self.kind, RegKind::X | RegKind::D)
    }

    #[inline]
    pub const fn sf(self) -> u32 {
        match self.kind {
            RegKind::X => 1,
            RegKind::W => 0,
            _ => 0,
        }
    }

    #[inline]
    pub const fn num32(self) -> u32 {
        (self.num & 31) as u32
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShiftKind {
    Lsl = 0,
    Lsr = 1,
    Asr = 2,
    Ror = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExtendKind {
    Uxtb = 0,
    Uxth = 1,
    Uxtw = 2,
    Uxtx = 3,
    Sxtb = 4,
    Sxth = 5,
    Sxtw = 6,
    Sxtx = 7,
}

/// Condition codes (4-bit AArch64 encoding).
pub fn parse_cond(s: &str) -> Option<u32> {
    match s {
        "eq" => Some(0x0),
        "ne" => Some(0x1),
        "cs" | "hs" => Some(0x2),
        "cc" | "lo" => Some(0x3),
        "mi" => Some(0x4),
        "pl" => Some(0x5),
        "vs" => Some(0x6),
        "vc" => Some(0x7),
        "hi" => Some(0x8),
        "ls" => Some(0x9),
        "ge" => Some(0xA),
        "lt" => Some(0xB),
        "gt" => Some(0xC),
        "le" => Some(0xD),
        "al" => Some(0xE),
        "nv" => Some(0xF),
        _ => None,
    }
}

/// Parse an AArch64 register name (`w0..w30`, `wzr`, `wsp`, `x0..x30`, `xzr`, `sp`, `s0..s31`, `d0..d31`, `q0..q31`).
pub fn parse_reg(s: &str) -> Option<Reg> {
    let b = s.as_bytes();
    if b.len() < 2 {
        return None;
    }
    match s {
        "sp" => return Some(Reg { kind: RegKind::X, num: 31, is_sp: true }),
        "wsp" => return Some(Reg { kind: RegKind::W, num: 31, is_sp: true }),
        "xzr" => return Some(Reg { kind: RegKind::X, num: 31, is_sp: false }),
        "wzr" => return Some(Reg { kind: RegKind::W, num: 31, is_sp: false }),
        _ => {}
    }
    let kind = match b[0] {
        b'w' | b'W' => RegKind::W,
        b'x' | b'X' => RegKind::X,
        b's' | b'S' => RegKind::S,
        b'd' | b'D' => RegKind::D,
        b'q' | b'Q' => RegKind::Q,
        _ => return None,
    };
    let rest = &b[1..];
    if rest.is_empty() || rest.len() > 2 {
        return None;
    }
    let mut num: u8 = 0;
    for &c in rest {
        if !c.is_ascii_digit() {
            return None;
        }
        num = num * 10 + (c - b'0');
    }
    match kind {
        RegKind::W | RegKind::X => {
            if num <= 30 {
                Some(Reg { kind, num, is_sp: false })
            } else {
                None
            }
        }
        RegKind::S | RegKind::D | RegKind::Q => {
            if num <= 31 {
                Some(Reg { kind, num, is_sp: false })
            } else {
                None
            }
        }
    }
}

/// Encode an AArch64 logical bitmask immediate into `(N, immr, imms)`.
pub fn encode_logical_imm(raw: u64, is_64: bool) -> Option<(u32, u32, u32)> {
    let val = if is_64 { raw } else { raw & 0xFFFF_FFFF };
    let max_bits: u32 = if is_64 { 64 } else { 32 };
    if val == 0 || (is_64 && val == u64::MAX) || (!is_64 && val == 0xFFFF_FFFF) {
        return None;
    }
    // Find smallest repeating element size: 2, 4, 8, 16, 32, (64).
    let mut size: u32 = max_bits;
    let mut pattern: u64 = val;
    while size > 2 {
        let half = size >> 1;
        let mask = (1u64 << half) - 1;
        if (pattern & mask) == ((pattern >> half) & mask) {
            size = half;
            pattern &= mask;
        } else {
            break;
        }
    }
    let mask = if size == 64 { u64::MAX } else { (1u64 << size) - 1 };
    let elem = pattern & mask;
    let ones = elem.count_ones();
    if ones == 0 || ones == size {
        return None;
    }
    // Rotate right within `size` bits until bit 0 is 1 and bit (size-1) is 0.
    // Find rotation r in 0..size such that ror(elem, r, size) == (1 << ones) - 1.
    let target = (1u64 << ones) - 1;
    let mut rot_found = None;
    for r in 0..size {
        let rotated = if r == 0 {
            elem
        } else {
            ((elem >> r) | (elem << (size - r))) & mask
        };
        if rotated == target {
            rot_found = Some(r);
            break;
        }
    }
    let r = rot_found?;
    // GAS/ARM formula: rotating `target` right by `immr` yields `elem`,
    // i.e. immr = (size - r) % size.
    let n = if size == 64 { 1u32 } else { 0u32 };
    let immr = (size - r) % size;
    let imms = ((!((size << 1).wrapping_sub(1))) & 0x3F) | (ones - 1);
    Some((n, immr, imms))
}

/// Encode `ADD`/`ADDS`/`SUB`/`SUBS` immediate: `sf op S 100010 sh imm12 Rn Rd`.
pub fn enc_add_sub_imm(sf: u32, op: u32, s: u32, rd: u32, rn: u32, imm: u64, shift12: bool) -> Result<u32, String> {
    let (imm12, sh) = if !shift12 && imm <= 0xFFF {
        (imm as u32, 0u32)
    } else if shift12 && imm <= 0xFFF {
        (imm as u32, 1u32)
    } else if !shift12 && (imm & 0xFFF) == 0 && (imm >> 12) <= 0xFFF {
        ((imm >> 12) as u32, 1u32)
    } else {
        return Err(format!("add/sub immediate out of range: {imm:#x}"));
    };
    Ok((sf << 31)
        | (op << 30)
        | (s << 29)
        | (0b100010 << 23)
        | (sh << 22)
        | (imm12 << 10)
        | (rn << 5)
        | rd)
}

/// Encode `ADD`/`ADDS`/`SUB`/`SUBS` shifted register: `sf op S 01011 shift 0 Rm imm6 Rn Rd`.
pub fn enc_add_sub_shifted(
    sf: u32,
    op: u32,
    s: u32,
    rd: u32,
    rn: u32,
    rm: u32,
    shift: ShiftKind,
    amount: u32,
) -> Result<u32, String> {
    let max = if sf == 1 { 63 } else { 31 };
    if amount > max || matches!(shift, ShiftKind::Ror) {
        return Err(format!("invalid add/sub shift {:?} #{}", shift, amount));
    }
    Ok((sf << 31)
        | (op << 30)
        | (s << 29)
        | (0b01011 << 24)
        | ((shift as u32) << 22)
        | (rm << 16)
        | (amount << 10)
        | (rn << 5)
        | rd)
}

/// Encode `ADD`/`ADDS`/`SUB`/`SUBS` extended register: `sf op S 01011 00 1 Rm option imm3 Rn Rd`.
pub fn enc_add_sub_extended(
    sf: u32,
    op: u32,
    s: u32,
    rd: u32,
    rn: u32,
    rm: u32,
    ext: ExtendKind,
    amount: u32,
) -> Result<u32, String> {
    if amount > 4 {
        return Err(format!("invalid extended shift amount #{amount}"));
    }
    Ok((sf << 31)
        | (op << 30)
        | (s << 29)
        | (0b01011001 << 21)
        | (rm << 16)
        | ((ext as u32) << 13)
        | (amount << 10)
        | (rn << 5)
        | rd)
}

/// Encode logical immediate (`AND`=0, `ORR`=1, `EOR`=2, `ANDS`=3): `sf opc 100100 N immr imms Rn Rd`.
pub fn enc_logical_imm(sf: u32, opc: u32, rd: u32, rn: u32, imm: u64) -> Result<u32, String> {
    let (n, immr, imms) = encode_logical_imm(imm, sf == 1)
        .ok_or_else(|| format!("unencodable logical immediate: {imm:#x} (sf={sf})"))?;
    Ok((sf << 31)
        | (opc << 29)
        | (0b100100 << 23)
        | (n << 22)
        | (immr << 16)
        | (imms << 10)
        | (rn << 5)
        | rd)
}

/// Encode logical shifted register (`AND/BIC`=0, `ORR/ORN`=1, `EOR/EON`=2, `ANDS/BICS`=3):
/// `sf opc 01010 shift N Rm imm6 Rn Rd`.
pub fn enc_logical_shifted(
    sf: u32,
    opc: u32,
    n_inv: u32,
    rd: u32,
    rn: u32,
    rm: u32,
    shift: ShiftKind,
    amount: u32,
) -> Result<u32, String> {
    let max = if sf == 1 { 63 } else { 31 };
    if amount > max {
        return Err(format!("logical shift out of range: #{amount}"));
    }
    Ok((sf << 31)
        | (opc << 29)
        | (0b01010 << 24)
        | ((shift as u32) << 22)
        | (n_inv << 21)
        | (rm << 16)
        | (amount << 10)
        | (rn << 5)
        | rd)
}

/// Encode `MOVN`(opc=0), `MOVZ`(opc=2), `MOVK`(opc=3): `sf opc 100101 hw imm16 Rd`.
pub fn enc_move_wide(sf: u32, opc: u32, rd: u32, imm16: u64, shift: u32) -> Result<u32, String> {
    if imm16 > 0xFFFF {
        return Err(format!("move-wide imm16 out of range: {imm16:#x}"));
    }
    if (shift & 15) != 0 || (sf == 0 && shift >= 32) || (sf == 1 && shift >= 64) {
        return Err(format!("move-wide shift out of range: {shift}"));
    }
    let hw = shift >> 4;
    Ok((sf << 31) | (opc << 29) | (0b100101 << 23) | (hw << 21) | ((imm16 as u32) << 5) | rd)
}

/// Encode `MOV rd, #imm` following GAS selection rules (`MOVZ`, `MOVN`, then logical `ORR`).
pub fn enc_mov_imm(sf: u32, rd: u32, raw_imm: i64) -> Result<u32, String> {
    let val: u64 = if sf == 1 {
        raw_imm as u64
    } else {
        (raw_imm as u64) & 0xFFFF_FFFF
    };
    let n_chunks = if sf == 1 { 4 } else { 2 };
    // Try MOVZ first (zero prefers hw=0).
    if val == 0 {
        return enc_move_wide(sf, 2, rd, 0, 0);
    }
    for hw in 0..n_chunks {
        let shift = hw * 16;
        if (val & !(0xFFFFu64 << shift)) == 0 {
            return enc_move_wide(sf, 2, rd, (val >> shift) & 0xFFFF, shift);
        }
    }
    // Try MOVN (bitwise inverse fits in one 16-bit chunk).
    let inv = if sf == 1 { !val } else { (!val) & 0xFFFF_FFFF };
    for hw in 0..n_chunks {
        let shift = hw * 16;
        if (inv & !(0xFFFFu64 << shift)) == 0 {
            return enc_move_wide(sf, 0, rd, (inv >> shift) & 0xFFFF, shift);
        }
    }
    // Try logical bitmask ORR rd, xzr/wzr, #val.
    enc_logical_imm(sf, 1, rd, 31, val)
}

/// Encode bitfield `SBFM`(opc=0), `BFM`(opc=1), `UBFM`(opc=2): `sf opc 100110 N immr imms Rn Rd`.
#[inline]
pub fn enc_bitfield(sf: u32, opc: u32, rd: u32, rn: u32, immr: u32, imms: u32) -> u32 {
    (sf << 31)
        | (opc << 29)
        | (0b100110 << 23)
        | (sf << 22)
        | ((immr & 0x3F) << 16)
        | ((imms & 0x3F) << 10)
        | (rn << 5)
        | rd
}

/// Encode `EXTR`: `sf 00 100111 N 0 Rm imms Rn Rd`.
#[inline]
pub fn enc_extr(sf: u32, rd: u32, rn: u32, rm: u32, lsb: u32) -> u32 {
    (sf << 31)
        | (0b00100111 << 23)
        | (sf << 22)
        | (rm << 16)
        | ((lsb & 0x3F) << 10)
        | (rn << 5)
        | rd
}

/// Encode `ADC`/`ADCS`/`SBC`/`SBCS`: `sf op S 11010000 Rm 000000 Rn Rd`.
#[inline]
pub fn enc_adc_sbc(sf: u32, op: u32, s: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | (op << 30) | (s << 29) | (0b11010000 << 21) | (rm << 16) | (rn << 5) | rd
}

/// Encode `CCMP`/`CCMN` (reg or imm): `sf op 1 11010010 Rm/imm5 cond 0/1 0 Rn 0 nzcv`.
#[inline]
pub fn enc_ccmp_reg(sf: u32, op: u32, rn: u32, rm: u32, nzcv: u32, cond: u32) -> u32 {
    (sf << 31)
        | (op << 30)
        | (1 << 29)
        | (0b11010010 << 21)
        | (rm << 16)
        | (cond << 12)
        | (rn << 5)
        | (nzcv & 0xF)
}

#[inline]
pub fn enc_ccmp_imm(sf: u32, op: u32, rn: u32, imm5: u32, nzcv: u32, cond: u32) -> u32 {
    (sf << 31)
        | (op << 30)
        | (1 << 29)
        | (0b11010010 << 21)
        | ((imm5 & 0x1F) << 16)
        | (cond << 12)
        | (1 << 11)
        | (rn << 5)
        | (nzcv & 0xF)
}

/// Encode `CSEL`(op=0,o2=0), `CSINC`(op=0,o2=1), `CSINV`(op=1,o2=0), `CSNEG`(op=1,o2=1).
#[inline]
pub fn enc_cond_select(sf: u32, op: u32, o2: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    (sf << 31)
        | (op << 30)
        | (0b011010100 << 21)
        | (rm << 16)
        | (cond << 12)
        | (o2 << 10)
        | (rn << 5)
        | rd
}

/// Encode variable shift (`LSLV`=8, `LSRV`=9, `ASRV`=10, `RORV`=11) and `UDIV`=2, `SDIV`=3.
#[inline]
pub fn enc_dp_2src(sf: u32, opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (sf << 31) | (0b0011010110 << 21) | (rm << 16) | (opcode << 10) | (rn << 5) | rd
}

/// Encode 1-source data processing (`RBIT`=0, `REV16`=1, `REV32`=2, `REV`=3(64)/2(32), `CLZ`=4, `CLS`=5).
#[inline]
pub fn enc_dp_1src(sf: u32, opcode: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31) | (0b101101011000000 << 16) | (opcode << 10) | (rn << 5) | rd
}

/// Encode 3-source data processing (`MADD`: op31=0,o0=0; `MSUB`: op31=0,o0=1;
/// `SMADDL`: sf=1,op31=1,o0=0; `SMSUBL`: sf=1,op31=1,o0=1; `SMULH`: sf=1,op31=2,o0=0;
/// `UMADDL`: sf=1,op31=5,o0=0; `UMSUBL`: sf=1,op31=5,o0=1; `UMULH`: sf=1,op31=6,o0=0).
#[inline]
pub fn enc_dp_3src(sf: u32, op31: u32, o0: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    (sf << 31)
        | (0b0011011 << 24)
        | (op31 << 21)
        | (rm << 16)
        | (o0 << 15)
        | (ra << 10)
        | (rn << 5)
        | rd
}

/// Branch instructions.
#[inline]
pub fn enc_b(is_bl: bool, imm26: i32) -> u32 {
    let op = if is_bl { 0x9400_0000u32 } else { 0x1400_0000u32 };
    op | ((imm26 as u32) & 0x03FF_FFFF)
}

#[inline]
pub fn enc_b_cond(cond: u32, imm19: i32) -> u32 {
    0x5400_0000u32 | (((imm19 as u32) & 0x7_FFFF) << 5) | (cond & 0xF)
}

#[inline]
pub fn enc_cbz(sf: u32, nz: bool, rt: u32, imm19: i32) -> u32 {
    (sf << 31)
        | (0b011010 << 25)
        | ((nz as u32) << 24)
        | (((imm19 as u32) & 0x7_FFFF) << 5)
        | rt
}

#[inline]
pub fn enc_tbz(nz: bool, rt: u32, bit: u32, imm14: i32) -> u32 {
    let b5 = (bit >> 5) & 1;
    let b40 = bit & 0x1F;
    (b5 << 31)
        | (0b011011 << 25)
        | ((nz as u32) << 24)
        | (b40 << 19)
        | (((imm14 as u32) & 0x3FFF) << 5)
        | rt
}

#[inline]
pub fn enc_br_blr_ret(opc: u32, rn: u32) -> u32 {
    // BR: opc=0, BLR: opc=1, RET: opc=2
    0xD61F_0000u32 | (opc << 21) | (rn << 5)
}

#[inline]
pub fn enc_adr(is_adrp: bool, rd: u32, imm21: i32) -> u32 {
    let u = imm21 as u32;
    let immlo = u & 3;
    let immhi = (u >> 2) & 0x7_FFFF;
    ((is_adrp as u32) << 31) | (immlo << 29) | (0b10000 << 24) | (immhi << 5) | rd
}

/// Load/store single unsigned offset: `size 111 V 01 opc imm12 Rn Rt`.
pub fn enc_ldst_uimm(size: u32, is_fp: bool, opc: u32, rt: u32, rn: u32, byte_off: i64) -> Result<u32, String> {
    let scale = if is_fp && size == 0 && (opc & 2) != 0 {
        4u32 // Q (128-bit)
    } else {
        size
    };
    let step = 1i64 << scale;
    if byte_off < 0 || (byte_off & (step - 1)) != 0 {
        return Err(format!("unsigned load/store offset {byte_off} unaligned for scale {scale}"));
    }
    let scaled = (byte_off >> scale) as u64;
    if scaled > 0xFFF {
        return Err(format!("unsigned load/store offset {byte_off} out of range"));
    }
    Ok((size << 30)
        | (0b111 << 27)
        | ((is_fp as u32) << 26)
        | (0b01 << 24)
        | (opc << 22)
        | ((scaled as u32) << 10)
        | (rn << 5)
        | rt)
}

/// Load/store single unscaled (`LDUR`/`STUR`) or pre/post-indexed:
/// `size 111 V 00 opc 0 imm9 mode Rn Rt` (mode: 0=unscaled, 1=post, 3=pre).
pub fn enc_ldst_simm9(
    size: u32,
    is_fp: bool,
    opc: u32,
    mode: u32,
    rt: u32,
    rn: u32,
    simm9: i64,
) -> Result<u32, String> {
    if !(-256..=255).contains(&simm9) {
        return Err(format!("ldst simm9 out of range: {simm9}"));
    }
    Ok((size << 30)
        | (0b111 << 27)
        | ((is_fp as u32) << 26)
        | (opc << 22)
        | (((simm9 as u32) & 0x1FF) << 12)
        | (mode << 10)
        | (rn << 5)
        | rt)
}

/// Load/store register offset: `size 111 V 00 opc 1 Rm option S 10 Rn Rt`.
pub fn enc_ldst_reg(
    size: u32,
    is_fp: bool,
    opc: u32,
    rt: u32,
    rn: u32,
    rm: u32,
    option: u32,
    scaled: bool,
) -> u32 {
    (size << 30)
        | (0b111 << 27)
        | ((is_fp as u32) << 26)
        | (opc << 22)
        | (1 << 21)
        | (rm << 16)
        | (option << 13)
        | ((scaled as u32) << 12)
        | (0b10 << 10)
        | (rn << 5)
        | rt
}

/// Load/store pair (`LDP`/`STP`): `opc 101 V mode L imm7 Rt2 Rn Rt`.
/// mode: 0b001 = post-index, 0b010 = signed offset, 0b011 = pre-index.
pub fn enc_ldp_stp(
    opc: u32,
    is_fp: bool,
    mode: u32,
    is_load: bool,
    rt: u32,
    rt2: u32,
    rn: u32,
    byte_off: i64,
) -> Result<u32, String> {
    let scale = if is_fp {
        2 + opc // S: 2 (4B), D: 3 (8B), Q: 4 (16B)
    } else {
        2 + (opc >> 1) // W: 2 (4B), X: 3 (8B)
    };
    let step = 1i64 << scale;
    if (byte_off & (step - 1)) != 0 {
        return Err(format!("ldp/stp offset {byte_off} unaligned for scale {scale}"));
    }
    let imm7 = byte_off >> scale;
    if !(-64..=63).contains(&imm7) {
        return Err(format!("ldp/stp offset {byte_off} out of range"));
    }
    Ok((opc << 30)
        | (0b101 << 27)
        | ((is_fp as u32) << 26)
        | (mode << 23)
        | ((is_load as u32) << 22)
        | (((imm7 as u32) & 0x7F) << 15)
        | (rt2 << 10)
        | (rn << 5)
        | rt)
}

/// Scalar FP 2-source (`FMUL`=0, `FDIV`=1, `FADD`=2, `FSUB`=3, `FNMUL`=8):
/// `000 11110 ftype 1 Rm opcode 10 Rn Rd`.
#[inline]
pub fn enc_fp_2src(ftype: u32, opcode: u32, rd: u32, rn: u32, rm: u32) -> u32 {
    (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (rm << 16) | (opcode << 12) | (0b10 << 10) | (rn << 5) | rd
}

/// Scalar FP 1-source (`FMOV`=0, `FABS`=1, `FNEG`=2, `FSQRT`=3, `FCVT s<-d`=4, `FCVT d<-s`=5):
/// `000 11110 ftype 1 opcode 10000 Rn Rd`.
#[inline]
pub fn enc_fp_1src(ftype: u32, opcode: u32, rd: u32, rn: u32) -> u32 {
    (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (opcode << 15) | (0b10000 << 10) | (rn << 5) | rd
}

/// Scalar FP 3-source (`FMADD`: o1=0,o0=0; `FMSUB`: o1=0,o0=1; `FNMADD`: o1=1,o0=0; `FNMSUB`: o1=1,o0=1).
#[inline]
pub fn enc_fp_3src(ftype: u32, o1: u32, o0: u32, rd: u32, rn: u32, rm: u32, ra: u32) -> u32 {
    (0b00011111 << 24) | (ftype << 22) | (o1 << 21) | (rm << 16) | (o0 << 15) | (ra << 10) | (rn << 5) | rd
}

/// Scalar `FCMP`/`FCMPE` (`opc2`: 0=reg, 8=#0.0, +16 for FCMPE).
#[inline]
pub fn enc_fcmp(ftype: u32, rn: u32, rm: u32, opc2: u32) -> u32 {
    (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (rm << 16) | (0b001000 << 10) | (rn << 5) | opc2
}

/// Scalar `FCSEL`: `000 11110 ftype 1 Rm cond 11 Rn Rd`.
#[inline]
pub fn enc_fcsel(ftype: u32, rd: u32, rn: u32, rm: u32, cond: u32) -> u32 {
    (0b00011110 << 24) | (ftype << 22) | (1 << 21) | (rm << 16) | (cond << 12) | (0b11 << 10) | (rn << 5) | rd
}

/// FP <-> GPR conversion / move: `sf 00 11110 ftype 1 rmode opcode 000000 Rn Rd`.
/// - `FMOV gpr <- fp`: opcode=6, rmode=0
/// - `FMOV fp <- gpr`: opcode=7, rmode=0
/// - `SCVTF fp <- gpr`: opcode=2, rmode=0
/// - `UCVTF fp <- gpr`: opcode=3, rmode=0
/// - `FCVTZS gpr <- fp`: opcode=0, rmode=3
/// - `FCVTZU gpr <- fp`: opcode=1, rmode=3
#[inline]
pub fn enc_fp_int(sf: u32, ftype: u32, rmode: u32, opcode: u32, rd: u32, rn: u32) -> u32 {
    (sf << 31)
        | (0b0011110 << 24)
        | (ftype << 22)
        | (1 << 21)
        | (rmode << 19)
        | (opcode << 16)
        | (rn << 5)
        | rd
}

/// Advanced SIMD scalar float-int convert (S/D -> S/D):
/// - `SCVTF sD, sN` (sz=0): 0x5E21D800 | (rn<<5) | rd
/// - `UCVTF sD, sN` (sz=0): 0x7E21D800 | (rn<<5) | rd
/// - `FCVTZS sD, sN` (sz=0): 0x5EA1B800 | (rn<<5) | rd
/// - `FCVTZU sD, sN` (sz=0): 0x7EA1B800 | (rn<<5) | rd
#[inline]
pub fn enc_simd_scalar_fp_int(base: u32, is_d: bool, rd: u32, rn: u32) -> u32 {
    base | ((is_d as u32) << 22) | (rn << 5) | rd
}

/// System registers (`NZCV`, `FPCR`, `FPSR`).
pub fn parse_sysreg(name: &str) -> Option<u32> {
    // 15-bit sysreg encoding: op0(2):op1(3):CRn(4):CRm(4):op2(3) placed in bits [19:5] (without bit 20).
    // Standard MRS/MSR encoding has bit 19 = (op0 - 2), i.e. 0b11 -> 1:
    //   NZCV: op0=3, op1=3, CRn=4, CRm=2, op2=0 => 0xDA10 -> bits [19:5] = 0b1_011_0100_0010_000 = 0x5A10
    //   FPCR: op0=3, op1=3, CRn=4, CRm=4, op2=0 => bits [19:5] = 0b1_011_0100_0100_000 = 0x5A20
    //   FPSR: op0=3, op1=3, CRn=4, CRm=4, op2=1 => bits [19:5] = 0b1_011_0100_0100_001 = 0x5A21
    match name.to_ascii_lowercase().as_str() {
        "nzcv" => Some((1 << 14) | (3 << 11) | (4 << 7) | (2 << 3) | 0),
        "fpcr" => Some((1 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 0),
        "fpsr" => Some((1 << 14) | (3 << 11) | (4 << 7) | (4 << 3) | 1),
        _ => None,
    }
}

#[inline]
pub fn enc_mrs(rt: u32, sysreg15: u32) -> u32 {
    0xD530_0000u32 | (sysreg15 << 5) | rt
}

#[inline]
pub fn enc_msr(sysreg15: u32, rt: u32) -> u32 {
    0xD510_0000u32 | (sysreg15 << 5) | rt
}

#[inline]
pub fn enc_dmb(crm: u32) -> u32 {
    0xD503_30BFu32 | ((crm & 0xF) << 8)
}

pub const INSN_NOP: u32 = 0xD503_201F;
