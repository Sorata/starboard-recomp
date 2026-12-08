//! Fast zero-copy AArch64 GAS `.S` parser & object assembler.
//!
//! Assembles pure AArch64 assembly (zero C preprocessor directives) directly
//! into `ElfSection`s + `ElfSymbol`s + DWARF `.eh_frame`, ready for `write_elf64`.

use std::collections::HashMap;

use crate::eh_frame::{build_eh_frame, parse_cfi_reg, CfiOp, FdeRecord};
use crate::elf64::{
    ElfReloc, ElfSection, ElfSymbol, R_AARCH64_ABS64, R_AARCH64_ADD_ABS_LO12_NC,
    R_AARCH64_ADR_PREL_LO21, R_AARCH64_ADR_PREL_PG_HI21, R_AARCH64_CALL26, R_AARCH64_CONDBR19,
    R_AARCH64_JUMP26, R_AARCH64_LDST128_ABS_LO12_NC, R_AARCH64_LDST16_ABS_LO12_NC,
    R_AARCH64_LDST32_ABS_LO12_NC, R_AARCH64_LDST64_ABS_LO12_NC, R_AARCH64_LDST8_ABS_LO12_NC,
    R_AARCH64_PREL32, R_AARCH64_TSTBR14, SHF_ALLOC, SHF_EXECINSTR, SHF_WRITE, SHT_NOBITS,
    SHT_PROGBITS, STB_GLOBAL, STB_LOCAL, STT_FUNC, STT_NOTYPE, STT_OBJECT, STV_HIDDEN,
};
use crate::encode::*;

#[derive(Debug, Clone, Copy)]
enum FixupKind {
    Branch26 { is_bl: bool },
    CondBr19,
    TstBr14,
    Adr21,
    Adrp21,
    AddLo12,
    LdstLo12 { r_type: u32 },
    Abs64,
    Word32,
}

#[derive(Debug, Clone)]
enum TargetRef {
    Symbol(String, i64),
    Diff(String, String),
    NumLocal { digit: u8, forward: bool },
}

#[derive(Debug, Clone)]
struct Fixup {
    sec_idx: usize,
    offset: usize,
    kind: FixupKind,
    target: TargetRef,
    line_no: usize,
}

#[derive(Debug, Clone, Default)]
struct SymMeta {
    binding: u8,
    sym_type: u8,
    visibility: u8,
    sec_idx: Option<usize>,
    value: u64,
    size: u64,
    defined: bool,
}

struct ActiveCfi {
    sec_idx: usize,
    start_off: u32,
    ops: Vec<CfiOp>,
}

/// Parse integer literal supporting optional leading `#`, sign `-`/`+`, `0x`/`0X` hex, decimal.
fn parse_imm(s: &str) -> Result<i64, String> {
    let s = s.trim();
    let s = s.strip_prefix('#').unwrap_or(s).trim();
    if s.is_empty() {
        return Err("empty immediate".into());
    }
    let (neg, rest) = if let Some(r) = s.strip_prefix('-') {
        (true, r.trim())
    } else if let Some(r) = s.strip_prefix('+') {
        (false, r.trim())
    } else {
        (false, s)
    };
    let val = if let Some(hex) = rest.strip_prefix("0x").or_else(|| rest.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).map_err(|e| format!("bad hex imm '{s}': {e}"))?
    } else {
        rest.parse::<u64>().map_err(|e| format!("bad dec imm '{s}': {e}"))?
    };
    if neg {
        Ok((val as i64).wrapping_neg())
    } else {
        Ok(val as i64)
    }
}

/// Split comma-separated operands while respecting `[...]` brackets and `"..."` quotes.
fn split_operands(s: &str) -> Vec<&str> {
    let mut out = Vec::with_capacity(5);
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut depth = 0i32;
    let mut in_quote = false;
    for (i, &b) in bytes.iter().enumerate() {
        match b {
            b'"' => in_quote = !in_quote,
            b'[' if !in_quote => depth += 1,
            b']' if !in_quote => depth -= 1,
            b',' if !in_quote && depth == 0 => {
                out.push(s[start..i].trim());
                start = i + 1;
            }
            _ => {}
        }
    }
    let tail = s[start..].trim();
    if !tail.is_empty() {
        out.push(tail);
    }
    out
}

fn parse_target_ref(s: &str) -> TargetRef {
    let s = s.trim();
    let b = s.as_bytes();
    if b.len() == 2 && b[0].is_ascii_digit() && (b[1] == b'f' || b[1] == b'b') {
        return TargetRef::NumLocal { digit: b[0] - b'0', forward: b[1] == b'f' };
    }
    // Support `symA - symB` (jump / resume table relative word).
    if let Some(pos) = s.find(" - ") {
        let a = s[..pos].trim();
        let b = s[pos + 3..].trim();
        if !a.is_empty() && !b.is_empty() {
            return TargetRef::Diff(a.to_owned(), b.to_owned());
        }
    }
    // Support optional `sym + addend`.
    if let Some(pos) = s.find('+') {
        let sym = s[..pos].trim();
        if let Ok(add) = parse_imm(&s[pos + 1..]) {
            return TargetRef::Symbol(sym.to_owned(), add);
        }
    }
    TargetRef::Symbol(s.to_owned(), 0)
}

fn parse_shift_op(s: &str) -> Option<(ShiftKind, u32)> {
    let mut parts = s.split_whitespace();
    let op = parts.next()?;
    let amt_str = parts.next()?;
    let kind = match op {
        "lsl" | "LSL" => ShiftKind::Lsl,
        "lsr" | "LSR" => ShiftKind::Lsr,
        "asr" | "ASR" => ShiftKind::Asr,
        "ror" | "ROR" => ShiftKind::Ror,
        _ => return None,
    };
    let amt = parse_imm(amt_str).ok()? as u32;
    Some((kind, amt))
}

fn parse_extend_op(s: &str) -> Option<(ExtendKind, u32)> {
    let mut parts = s.split_whitespace();
    let op = parts.next()?;
    let ext = match op.to_ascii_lowercase().as_str() {
        "uxtb" => ExtendKind::Uxtb,
        "uxth" => ExtendKind::Uxth,
        "uxtw" => ExtendKind::Uxtw,
        "uxtx" => ExtendKind::Uxtx,
        "sxtb" => ExtendKind::Sxtb,
        "sxth" => ExtendKind::Sxth,
        "sxtw" => ExtendKind::Sxtw,
        "sxtx" => ExtendKind::Sxtx,
        _ => return None,
    };
    let amt = match parts.next() {
        Some(a) => parse_imm(a).ok()? as u32,
        None => 0,
    };
    Some((ext, amt))
}

fn strip_comment(line: &str) -> &str {
    if let Some(idx) = line.find("//") {
        &line[..idx]
    } else {
        line
    }
}

fn parse_vec_reg(s: &str) -> Option<(u32, bool)> {
    let s = s.trim();
    let (reg, arr) = s.split_once('.')?;
    let b = reg.as_bytes();
    if b.len() < 2 || (b[0] != b'v' && b[0] != b'V') {
        return None;
    }
    let num: u32 = reg[1..].parse().ok()?;
    if num > 31 {
        return None;
    }
    match arr {
        "8b" | "8B" => Some((num, false)),
        "16b" | "16B" => Some((num, true)),
        _ => None,
    }
}

fn parse_vec_reg_sized(s: &str) -> Option<(u32, bool, u32)> {
    let s = s.trim();
    let (reg, arr) = s.split_once('.')?;
    let b = reg.as_bytes();
    if b.len() < 2 || (b[0] != b'v' && b[0] != b'V') {
        return None;
    }
    let num: u32 = reg[1..].parse().ok()?;
    if num > 31 {
        return None;
    }
    match arr.to_ascii_lowercase().as_str() {
        "8b" => Some((num, false, 0)),
        "16b" => Some((num, true, 0)),
        "4h" => Some((num, false, 1)),
        "8h" => Some((num, true, 1)),
        "2s" => Some((num, false, 2)),
        "4s" => Some((num, true, 2)),
        "2d" => Some((num, true, 3)),
        _ => None,
    }
}

/// Encode an 8-bit AArch64 floating-point immediate (only common constants like #0.0, #1.0, etc. if needed).
fn encode_fp_imm8(s: &str) -> Option<u32> {
    let s = s.trim().strip_prefix('#').unwrap_or(s.trim()).trim();
    let v: f64 = s.parse().ok()?;
    let bits = v.to_bits();
    let sign = ((bits >> 63) & 1) as u32;
    let exp = ((bits >> 52) & 0x7FF) as i32 - 1023;
    let frac = bits & ((1u64 << 52) - 1);
    if !(-3..=4).contains(&exp) || (frac & ((1u64 << 48) - 1)) != 0 {
        return None;
    }
    let exp_u = ((exp + 3) as u32) ^ 0x4;
    let frac4 = (frac >> 48) as u32;
    Some((sign << 7) | (exp_u << 4) | frac4)
}

#[derive(Debug)]
enum MemOperand<'a> {
    ImmOffset { base: Reg, off: i64 },
    PreIndex { base: Reg, off: i64 },
    PostIndex { base: Reg, off: i64 },
    Lo12 { base: Reg, sym: &'a str },
    RegOffset { base: Reg, index: Reg, option: u32, shift_amt: Option<u32> },
}

fn parse_mem_operand<'a>(ops: &[&'a str], start_idx: usize) -> Result<MemOperand<'a>, String> {
    let mem = ops[start_idx].trim();
    let is_pre = mem.ends_with("]!");
    let inner_end = if is_pre {
        mem.len() - 2
    } else if mem.ends_with(']') {
        mem.len() - 1
    } else {
        return Err(format!("malformed memory operand: '{mem}'"));
    };
    if !mem.starts_with('[') {
        return Err(format!("memory operand missing '[': '{mem}'"));
    }
    let inner = &mem[1..inner_end];
    let parts = split_operands(inner);
    if parts.is_empty() {
        return Err("empty memory operand".into());
    }
    let base = parse_reg(parts[0]).ok_or_else(|| format!("bad base reg '{}'", parts[0]))?;

    // Check post-index: `[base], #imm`
    if ops.len() > start_idx + 1 {
        if is_pre || parts.len() != 1 {
            return Err(format!("invalid post-index memory operand: {:?}", &ops[start_idx..]));
        }
        let off = parse_imm(ops[start_idx + 1])?;
        return Ok(MemOperand::PostIndex { base, off });
    }

    if parts.len() == 1 {
        if is_pre {
            return Err("pre-index without offset".into());
        }
        return Ok(MemOperand::ImmOffset { base, off: 0 });
    }

    let p1 = parts[1].trim();
    if let Some(sym) = p1.strip_prefix(":lo12:") {
        if is_pre || parts.len() != 2 {
            return Err(format!("invalid :lo12: memory operand: '{mem}'"));
        }
        return Ok(MemOperand::Lo12 { base, sym: sym.trim() });
    }

    // Register offset: `[base, xM{, lsl #s | uxtw {#s} | sxtw {#s} | sxtx {#s}}]`
    if let Some(index) = parse_reg(p1) {
        if is_pre {
            return Err("pre-index cannot use register offset".into());
        }
        let (option, shift_amt) = if parts.len() == 2 {
            (0b011u32, None) // default LSL (option=011 for X index)
        } else {
            let mod_s = parts[2].trim();
            let mut mp = mod_s.split_whitespace();
            let kw = mp.next().unwrap_or("").to_ascii_lowercase();
            let amt = match mp.next() {
                Some(a) => Some(parse_imm(a)? as u32),
                None => None,
            };
            let opt = match kw.as_str() {
                "uxtw" => 0b010,
                "lsl" => 0b011,
                "sxtw" => 0b110,
                "sxtx" => 0b111,
                _ => return Err(format!("unsupported mem index modifier '{mod_s}'")),
            };
            (opt, amt)
        };
        return Ok(MemOperand::RegOffset { base, index, option, shift_amt });
    }

    let off = parse_imm(p1)?;
    if is_pre {
        Ok(MemOperand::PreIndex { base, off })
    } else {
        Ok(MemOperand::ImmOffset { base, off })
    }
}

/// Assemble an AArch64 GAS `.S` source string into ELF64 relocatable object bytes.
pub fn assemble_gas_to_elf64(src: &str) -> Result<Vec<u8>, String> {
    let mut sections: Vec<ElfSection> = Vec::with_capacity(16);
    let mut sec_map: HashMap<String, usize> = HashMap::new();
    let mut syms: HashMap<String, SymMeta> = HashMap::new();
    let mut sym_order: Vec<String> = Vec::with_capacity(256);
    let mut num_labels: Vec<Vec<(usize, u8)>> = Vec::new();
    let mut sec_map_state: Vec<u8> = Vec::with_capacity(16);
    let mut mapping_syms: Vec<(usize, u64, bool)> = Vec::with_capacity(128);
    let mut fixups: Vec<Fixup> = Vec::with_capacity(4096);
    let mut fdes: Vec<FdeRecord> = Vec::with_capacity(256);
    let mut active_cfi: Option<ActiveCfi> = None;

    let mut cur_sec: Option<usize> = None;

    let mark_mapping = |s_idx: usize,
                        is_code: bool,
                        sections: &[ElfSection],
                        sec_map_state: &mut Vec<u8>,
                        mapping_syms: &mut Vec<(usize, u64, bool)>| {
        if sec_map_state.len() <= s_idx {
            sec_map_state.resize(s_idx + 1, 0);
        }
        let want = if is_code { 1u8 } else { 2u8 };
        if sec_map_state[s_idx] != want {
            sec_map_state[s_idx] = want;
            mapping_syms.push((s_idx, sections[s_idx].data.len() as u64, is_code));
        }
    };

    let get_or_create_sec = |name: &str,
                             sh_type: u32,
                             sh_flags: u64,
                             align: u64,
                             sections: &mut Vec<ElfSection>,
                             sec_map: &mut HashMap<String, usize>,
                             num_labels: &mut Vec<Vec<(usize, u8)>>|
     -> usize {
        if let Some(&idx) = sec_map.get(name) {
            return idx;
        }
        let idx = sections.len();
        sections.push(ElfSection {
            name: name.to_owned(),
            sh_type,
            sh_flags,
            align,
            data: Vec::with_capacity(if (sh_flags & SHF_EXECINSTR) != 0 { 65536 } else { 1024 }),
            relocs: Vec::new(),
        });
        sec_map.insert(name.to_owned(), idx);
        num_labels.push(Vec::new());
        idx
    };

    let ensure_text = |cur_sec: &mut Option<usize>,
                       sections: &mut Vec<ElfSection>,
                       sec_map: &mut HashMap<String, usize>,
                       num_labels: &mut Vec<Vec<(usize, u8)>>|
     -> usize {
        if let Some(s) = *cur_sec {
            return s;
        }
        let s = get_or_create_sec(".text", SHT_PROGBITS, SHF_ALLOC | SHF_EXECINSTR, 4, sections, sec_map, num_labels);
        *cur_sec = Some(s);
        s
    };

    fn touch_sym<'a>(
        name: &str,
        syms: &'a mut HashMap<String, SymMeta>,
        sym_order: &mut Vec<String>,
    ) -> &'a mut SymMeta {
        if !syms.contains_key(name) {
            sym_order.push(name.to_owned());
            syms.insert(name.to_owned(), SymMeta::default());
        }
        syms.get_mut(name).unwrap()
    }

    for (line_idx, raw_line) in src.lines().enumerate() {
        let line_no = line_idx + 1;
        let mut line = strip_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('#') {
            return Err(format!("line {line_no}: unexpected C preprocessor directive '{line}'"));
        }

        // Handle one or more leading labels on the line (`label:` or `1:`).
        loop {
            // Find ':' that terminates a label (not inside quotes or `:lo12:`).
            let bytes = line.as_bytes();
            let mut colon_pos = None;
            for (i, &b) in bytes.iter().enumerate() {
                if b == b':' {
                    colon_pos = Some(i);
                    break;
                }
                if b.is_ascii_whitespace() || b == b',' || b == b'"' || b == b'[' {
                    break;
                }
            }
            let Some(cp) = colon_pos else { break };
            let label = &line[..cp];
            let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
            let off = sections[s_idx].data.len();
            if label.len() == 1 && label.as_bytes()[0].is_ascii_digit() {
                num_labels[s_idx].push((off, label.as_bytes()[0] - b'0'));
            } else {
                let meta = touch_sym(label, &mut syms, &mut sym_order);
                meta.sec_idx = Some(s_idx);
                meta.value = off as u64;
                meta.defined = true;
            }
            line = line[cp + 1..].trim();
            if line.is_empty() {
                break;
            }
        }
        if line.is_empty() {
            continue;
        }

        // Split first token (directive or mnemonic) and operand remainder.
        let (tok, rest) = match line.find(|c: char| c.is_ascii_whitespace()) {
            Some(pos) => (&line[..pos], line[pos..].trim()),
            None => (line, ""),
        };

        if tok.starts_with('.') {
            match tok {
                ".arch" => {}
                ".text" => {
                    cur_sec = Some(get_or_create_sec(
                        ".text",
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_EXECINSTR,
                        4,
                        &mut sections,
                        &mut sec_map,
                        &mut num_labels,
                    ));
                }
                ".rodata" => {
                    cur_sec = Some(get_or_create_sec(
                        ".rodata",
                        SHT_PROGBITS,
                        SHF_ALLOC,
                        4,
                        &mut sections,
                        &mut sec_map,
                        &mut num_labels,
                    ));
                }
                ".data" => {
                    cur_sec = Some(get_or_create_sec(
                        ".data",
                        SHT_PROGBITS,
                        SHF_ALLOC | SHF_WRITE,
                        8,
                        &mut sections,
                        &mut sec_map,
                        &mut num_labels,
                    ));
                }
                ".section" => {
                    let parts = split_operands(rest);
                    if parts.is_empty() {
                        return Err(format!("line {line_no}: empty .section"));
                    }
                    let sec_name = parts[0].trim_matches('"');
                    let mut flags = SHF_ALLOC;
                    let mut sh_type = SHT_PROGBITS;
                    if parts.len() >= 2 {
                        let fstr = parts[1].trim_matches('"');
                        flags = 0;
                        for ch in fstr.bytes() {
                            match ch {
                                b'a' => flags |= SHF_ALLOC,
                                b'w' => flags |= SHF_WRITE,
                                b'x' => flags |= SHF_EXECINSTR,
                                _ => {}
                            }
                        }
                    }
                    if parts.len() >= 3 {
                        let tstr = parts[2].trim();
                        if tstr == "@nobits" || tstr == "%nobits" {
                            sh_type = SHT_NOBITS;
                        }
                    }
                    let align = if (flags & SHF_EXECINSTR) != 0 { 4 } else { 1 };
                    cur_sec = Some(get_or_create_sec(
                        sec_name,
                        sh_type,
                        flags,
                        align,
                        &mut sections,
                        &mut sec_map,
                        &mut num_labels,
                    ));
                }
                ".align" | ".p2align" | ".balign" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    let n = parse_imm(split_operands(rest)[0])? as u32;
                    let align = if tok == ".balign" { n as usize } else { 1usize << n };
                    if align > 1 {
                        let sec = &mut sections[s_idx];
                        if (align as u64) > sec.align {
                            sec.align = align as u64;
                        }
                        let rem = sec.data.len() % align;
                        if rem != 0 {
                            let pad = align - rem;
                            if (sec.sh_flags & SHF_EXECINSTR) != 0 && (pad % 4) == 0 {
                                for _ in 0..(pad / 4) {
                                    sec.data.extend_from_slice(&INSN_NOP.to_le_bytes());
                                }
                            } else {
                                sec.data.resize(sec.data.len() + pad, 0);
                            }
                        }
                    }
                }
                ".globl" | ".global" => {
                    for name in split_operands(rest) {
                        let meta = touch_sym(name, &mut syms, &mut sym_order);
                        meta.binding = STB_GLOBAL;
                    }
                }
                ".hidden" => {
                    for name in split_operands(rest) {
                        let meta = touch_sym(name, &mut syms, &mut sym_order);
                        meta.visibility = STV_HIDDEN;
                    }
                }
                ".type" => {
                    let parts = split_operands(rest);
                    if parts.len() == 2 {
                        let meta = touch_sym(parts[0], &mut syms, &mut sym_order);
                        meta.sym_type = match parts[1] {
                            "%function" | "@function" => STT_FUNC,
                            "%object" | "@object" => STT_OBJECT,
                            _ => STT_NOTYPE,
                        };
                    }
                }
                ".size" => {
                    let parts = split_operands(rest);
                    if parts.len() == 2 {
                        let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                        let cur_off = sections[s_idx].data.len() as u64;
                        let name = parts[0];
                        let expr = parts[1].trim();
                        let sz = if let Some(sub) = expr.strip_prefix(".-") {
                            let base_val = syms.get(sub.trim()).map(|m| m.value).unwrap_or(0);
                            cur_off.saturating_sub(base_val)
                        } else {
                            parse_imm(expr)? as u64
                        };
                        let meta = touch_sym(name, &mut syms, &mut sym_order);
                        meta.size = sz;
                    }
                }
                ".word" | ".4byte" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    mark_mapping(s_idx, false, &sections, &mut sec_map_state, &mut mapping_syms);
                    for item in split_operands(rest) {
                        if let Ok(v) = parse_imm(item) {
                            sections[s_idx].data.extend_from_slice(&(v as u32).to_le_bytes());
                        } else {
                            let off = sections[s_idx].data.len();
                            sections[s_idx].data.extend_from_slice(&0u32.to_le_bytes());
                            fixups.push(Fixup {
                                sec_idx: s_idx,
                                offset: off,
                                kind: FixupKind::Word32,
                                target: parse_target_ref(item),
                                line_no,
                            });
                        }
                    }
                }
                ".xword" | ".quad" | ".8byte" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    mark_mapping(s_idx, false, &sections, &mut sec_map_state, &mut mapping_syms);
                    for item in split_operands(rest) {
                        if let Ok(v) = parse_imm(item) {
                            sections[s_idx].data.extend_from_slice(&(v as u64).to_le_bytes());
                        } else {
                            let off = sections[s_idx].data.len();
                            sections[s_idx].data.extend_from_slice(&0u64.to_le_bytes());
                            fixups.push(Fixup {
                                sec_idx: s_idx,
                                offset: off,
                                kind: FixupKind::Abs64,
                                target: parse_target_ref(item),
                                line_no,
                            });
                        }
                    }
                }
                ".byte" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    mark_mapping(s_idx, false, &sections, &mut sec_map_state, &mut mapping_syms);
                    for item in split_operands(rest) {
                        let v = parse_imm(item)?;
                        sections[s_idx].data.push(v as u8);
                    }
                }
                ".hword" | ".2byte" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    mark_mapping(s_idx, false, &sections, &mut sec_map_state, &mut mapping_syms);
                    for item in split_operands(rest) {
                        let v = parse_imm(item)?;
                        sections[s_idx].data.extend_from_slice(&(v as u16).to_le_bytes());
                    }
                }
                ".zero" | ".space" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    mark_mapping(s_idx, false, &sections, &mut sec_map_state, &mut mapping_syms);
                    let n = parse_imm(split_operands(rest)[0])? as usize;
                    let new_len = sections[s_idx].data.len() + n;
                    sections[s_idx].data.resize(new_len, 0);
                }
                ".cfi_startproc" => {
                    let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
                    active_cfi = Some(ActiveCfi {
                        sec_idx: s_idx,
                        start_off: sections[s_idx].data.len() as u32,
                        ops: Vec::with_capacity(8),
                    });
                }
                ".cfi_endproc" => {
                    if let Some(cfi) = active_cfi.take() {
                        let end_off = sections[cfi.sec_idx].data.len() as u32;
                        fdes.push(FdeRecord {
                            sec_idx: cfi.sec_idx,
                            start_off: cfi.start_off,
                            size: end_off.saturating_sub(cfi.start_off),
                            ops: cfi.ops,
                        });
                    }
                }
                ".cfi_def_cfa_offset" => {
                    if let Some(cfi) = active_cfi.as_mut() {
                        let off = sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
                        let val = parse_imm(rest)? as u32;
                        cfi.ops.push(CfiOp::DefCfaOffset { offset_in_fn: off, cfa_offset: val });
                    }
                }
                ".cfi_offset" => {
                    if let Some(cfi) = active_cfi.as_mut() {
                        let parts = split_operands(rest);
                        if parts.len() != 2 {
                            return Err(format!("line {line_no}: bad .cfi_offset '{rest}'"));
                        }
                        let reg = parse_cfi_reg(parts[0])
                            .ok_or_else(|| format!("line {line_no}: bad cfi reg '{}'", parts[0]))?;
                        let signed_offset = parse_imm(parts[1])? as i32;
                        let off = sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
                        cfi.ops.push(CfiOp::Offset { offset_in_fn: off, reg, signed_offset });
                    }
                }
                ".cfi_remember_state" => {
                    if let Some(cfi) = active_cfi.as_mut() {
                        let off = sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
                        cfi.ops.push(CfiOp::RememberState { offset_in_fn: off });
                    }
                }
                ".cfi_restore_state" => {
                    if let Some(cfi) = active_cfi.as_mut() {
                        let off = sections[cfi.sec_idx].data.len() as u32 - cfi.start_off;
                        cfi.ops.push(CfiOp::RestoreState { offset_in_fn: off });
                    }
                }
                _ => {
                    return Err(format!("line {line_no}: unsupported directive '{tok}'"));
                }
            }
            continue;
        }

        // Encode AArch64 instruction!
        let s_idx = ensure_text(&mut cur_sec, &mut sections, &mut sec_map, &mut num_labels);
        mark_mapping(s_idx, true, &sections, &mut sec_map_state, &mut mapping_syms);
        let insn_off = sections[s_idx].data.len();
        let ops = split_operands(rest);
        let (word, opt_fixup) = encode_insn(tok, &ops, line_no)
            .map_err(|e| format!("line {line_no} (`{line}`): {e}"))?;
        sections[s_idx].data.extend_from_slice(&word.to_le_bytes());
        if let Some((kind, target)) = opt_fixup {
            fixups.push(Fixup { sec_idx: s_idx, offset: insn_off, kind, target, line_no });
        }
    }

    // Resolve all fixups: intra-section local/hidden resolved directly; others emit ElfReloc.
    for fx in fixups {
        if let TargetRef::Diff(ref a, ref b) = fx.target {
            let ma = syms.get(a).ok_or_else(|| format!("line {}: undefined symbol '{a}'", fx.line_no))?;
            let mb = syms.get(b).ok_or_else(|| format!("line {}: undefined symbol '{b}'", fx.line_no))?;
            if !ma.defined || !mb.defined || ma.sec_idx != mb.sec_idx {
                return Err(format!("line {}: cross-section or undefined diff '{a} - {b}'", fx.line_no));
            }
            let diff = (ma.value as i64).wrapping_sub(mb.value as i64);
            match fx.kind {
                FixupKind::Word32 => {
                    sections[fx.sec_idx].data[fx.offset..fx.offset + 4]
                        .copy_from_slice(&(diff as u32).to_le_bytes());
                }
                FixupKind::Abs64 => {
                    sections[fx.sec_idx].data[fx.offset..fx.offset + 8]
                        .copy_from_slice(&(diff as u64).to_le_bytes());
                }
                _ => return Err(format!("line {}: unsupported diff fixup {:?}", fx.line_no, fx.kind)),
            }
            continue;
        }

        let resolved_same_sec: Option<usize> = match &fx.target {
            TargetRef::Diff(..) => unreachable!(),
            TargetRef::NumLocal { digit, forward } => {
                let labels = &num_labels[fx.sec_idx];
                if *forward {
                    labels.iter().find(|&&(off, d)| d == *digit && off > fx.offset).map(|&(off, _)| off)
                } else {
                    labels.iter().rev().find(|&&(off, d)| d == *digit && off <= fx.offset).map(|&(off, _)| off)
                }
            }
            TargetRef::Symbol(name, addend) => {
                if *addend == 0 {
                    if let Some(meta) = syms.get(name) {
                        let is_local = name.starts_with(".L") || meta.binding == STB_LOCAL;
                        if meta.defined && meta.sec_idx == Some(fx.sec_idx) && is_local {
                            Some(meta.value as usize)
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
        };

        let patch_word = |sec: &mut ElfSection, off: usize, f: &dyn Fn(u32) -> u32| {
            let cur = u32::from_le_bytes(sec.data[off..off + 4].try_into().unwrap());
            let next = f(cur);
            sec.data[off..off + 4].copy_from_slice(&next.to_le_bytes());
        };

        match (fx.kind, resolved_same_sec) {
            (FixupKind::Branch26 { is_bl }, Some(target_off)) => {
                let delta = (target_off as isize) - (fx.offset as isize);
                let imm26 = delta >> 2;
                if (delta & 3) != 0 || !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                    return Err(format!("line {}: branch26 out of range ({delta})", fx.line_no));
                }
                patch_word(&mut sections[fx.sec_idx], fx.offset, &|_| enc_b(is_bl, imm26 as i32));
            }
            (FixupKind::CondBr19, Some(target_off)) => {
                let delta = (target_off as isize) - (fx.offset as isize);
                let imm19 = delta >> 2;
                if (delta & 3) != 0 || !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                    return Err(format!("line {}: condbr19 out of range ({delta})", fx.line_no));
                }
                patch_word(&mut sections[fx.sec_idx], fx.offset, &|w| {
                    (w & !((0x7_FFFFu32) << 5)) | (((imm19 as u32) & 0x7_FFFF) << 5)
                });
            }
            (FixupKind::TstBr14, Some(target_off)) => {
                let delta = (target_off as isize) - (fx.offset as isize);
                let imm14 = delta >> 2;
                if (delta & 3) != 0 || !(-(1 << 13)..(1 << 13)).contains(&imm14) {
                    return Err(format!("line {}: tstbr14 out of range ({delta})", fx.line_no));
                }
                patch_word(&mut sections[fx.sec_idx], fx.offset, &|w| {
                    (w & !((0x3FFFu32) << 5)) | (((imm14 as u32) & 0x3FFF) << 5)
                });
            }
            (FixupKind::Adr21, Some(target_off)) => {
                let delta = (target_off as isize) - (fx.offset as isize);
                if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                    return Err(format!("line {}: adr21 out of range ({delta})", fx.line_no));
                }
                let u = delta as u32;
                let immlo = u & 3;
                let immhi = (u >> 2) & 0x7_FFFF;
                patch_word(&mut sections[fx.sec_idx], fx.offset, &|w| {
                    (w & 0x9F00_001F) | (immlo << 29) | (immhi << 5)
                });
            }
            (_, Some(_)) => {
                // Other relocs (ADRP, LO12, ABS64, Word32) need linker resolution against section symbol.
                let TargetRef::Symbol(name, addend) = fx.target else {
                    return Err(format!("line {}: numeric local label in reloc {:?}", fx.line_no, fx.kind));
                };
                let r_type = fixup_to_reloc_type(fx.kind);
                let meta = syms.get(&name).unwrap();
                sections[fx.sec_idx].relocs.push(ElfReloc {
                    offset: fx.offset as u64,
                    sym_name: String::new(),
                    target_sec: meta.sec_idx,
                    r_type,
                    addend: meta.value as i64 + addend,
                });
            }
            (_, None) => {
                let TargetRef::Symbol(name, addend) = fx.target else {
                    return Err(format!("line {}: unresolved numeric local label", fx.line_no));
                };
                let r_type = fixup_to_reloc_type(fx.kind);
                // If defined local `.L*` in another section (e.g. .text.sm3dl_shard_helpers),
                // relocate against its section symbol + offset so `.L*` stays out of `.symtab`!
                if let Some(meta) = syms.get(&name) {
                    if meta.defined && (name.starts_with(".L") || meta.binding == STB_LOCAL) {
                        sections[fx.sec_idx].relocs.push(ElfReloc {
                            offset: fx.offset as u64,
                            sym_name: String::new(),
                            target_sec: meta.sec_idx,
                            r_type,
                            addend: meta.value as i64 + addend,
                        });
                        continue;
                    }
                }
                sections[fx.sec_idx].relocs.push(ElfReloc {
                    offset: fx.offset as u64,
                    sym_name: name,
                    target_sec: None,
                    r_type,
                    addend,
                });
            }
        }
    }

    // Build `.eh_frame` section if any `.cfi_startproc` records were seen.
    if !fdes.is_empty() {
        let eh = build_eh_frame(&fdes);
        let relocs: Vec<ElfReloc> = eh
            .relocs
            .into_iter()
            .map(|r| ElfReloc {
                offset: r.eh_offset,
                sym_name: String::new(),
                target_sec: Some(r.target_sec_idx),
                r_type: R_AARCH64_PREL32,
                addend: r.addend,
            })
            .collect();
        sections.push(ElfSection {
            name: ".eh_frame".to_owned(),
            sh_type: SHT_PROGBITS,
            sh_flags: SHF_ALLOC,
            align: 8,
            data: eh.bytes,
            relocs,
        });
    }

    // Build symbol list (omit `.L*` local labels just like GAS; include AArch64 `$x`/`$d` mapping symbols).
    let mut elf_syms: Vec<ElfSymbol> = Vec::with_capacity(mapping_syms.len() + sym_order.len());
    for (sec_idx, value, is_code) in mapping_syms {
        elf_syms.push(ElfSymbol {
            name: if is_code { "$x" } else { "$d" }.to_owned(),
            binding: STB_LOCAL,
            sym_type: STT_NOTYPE,
            visibility: 0,
            sec_idx: Some(sec_idx),
            value,
            size: 0,
        });
    }
    for name in sym_order {
        let meta = &syms[&name];
        if name.starts_with(".L") && meta.binding == STB_LOCAL {
            continue;
        }
        let binding = if !meta.defined { STB_GLOBAL } else { meta.binding };
        elf_syms.push(ElfSymbol {
            name,
            binding,
            sym_type: meta.sym_type,
            visibility: meta.visibility,
            sec_idx: meta.sec_idx,
            value: meta.value,
            size: meta.size,
        });
    }

    Ok(crate::elf64::write_elf64(&sections, &elf_syms))
}

fn fixup_to_reloc_type(kind: FixupKind) -> u32 {
    match kind {
        FixupKind::Branch26 { is_bl: false } => R_AARCH64_JUMP26,
        FixupKind::Branch26 { is_bl: true } => R_AARCH64_CALL26,
        FixupKind::CondBr19 => R_AARCH64_CONDBR19,
        FixupKind::TstBr14 => R_AARCH64_TSTBR14,
        FixupKind::Adr21 => R_AARCH64_ADR_PREL_LO21,
        FixupKind::Adrp21 => R_AARCH64_ADR_PREL_PG_HI21,
        FixupKind::AddLo12 => R_AARCH64_ADD_ABS_LO12_NC,
        FixupKind::LdstLo12 { r_type } => r_type,
        FixupKind::Abs64 => R_AARCH64_ABS64,
        FixupKind::Word32 => R_AARCH64_PREL32,
    }
}

fn encode_insn(mnem: &str, ops: &[&str], _line_no: usize) -> Result<(u32, Option<(FixupKind, TargetRef)>), String> {
    // Handle `b.<cond>` first.
    if let Some(cond_str) = mnem.strip_prefix("b.") {
        let cond = parse_cond(cond_str).ok_or_else(|| format!("unknown cond '{cond_str}'"))?;
        if ops.len() != 1 {
            return Err("b.cond expects 1 operand".into());
        }
        return Ok((enc_b_cond(cond, 0), Some((FixupKind::CondBr19, parse_target_ref(ops[0])))));
    }

    match mnem {
        "nop" => Ok((INSN_NOP, None)),
        "ret" => {
            let rn = if ops.is_empty() {
                30
            } else {
                parse_reg(ops[0]).ok_or("bad ret reg")?.num32()
            };
            Ok((enc_br_blr_ret(2, rn), None))
        }
        "br" => {
            let rn = parse_reg(ops[0]).ok_or("bad br reg")?.num32();
            Ok((enc_br_blr_ret(0, rn), None))
        }
        "blr" => {
            let rn = parse_reg(ops[0]).ok_or("bad blr reg")?.num32();
            Ok((enc_br_blr_ret(1, rn), None))
        }
        "b" => Ok((enc_b(false, 0), Some((FixupKind::Branch26 { is_bl: false }, parse_target_ref(ops[0]))))),
        "bl" => Ok((enc_b(true, 0), Some((FixupKind::Branch26 { is_bl: true }, parse_target_ref(ops[0]))))),
        "cbz" | "cbnz" => {
            let rt = parse_reg(ops[0]).ok_or("bad cbz reg")?;
            Ok((
                enc_cbz(rt.sf(), mnem == "cbnz", rt.num32(), 0),
                Some((FixupKind::CondBr19, parse_target_ref(ops[1]))),
            ))
        }
        "tbz" | "tbnz" => {
            let rt = parse_reg(ops[0]).ok_or("bad tbz reg")?;
            let bit = parse_imm(ops[1])? as u32;
            Ok((
                enc_tbz(mnem == "tbnz", rt.num32(), bit, 0),
                Some((FixupKind::TstBr14, parse_target_ref(ops[2]))),
            ))
        }
        "adr" => {
            let rd = parse_reg(ops[0]).ok_or("bad adr reg")?;
            Ok((enc_adr(false, rd.num32(), 0), Some((FixupKind::Adr21, parse_target_ref(ops[1])))))
        }
        "adrp" => {
            let rd = parse_reg(ops[0]).ok_or("bad adrp reg")?;
            Ok((enc_adr(true, rd.num32(), 0), Some((FixupKind::Adrp21, parse_target_ref(ops[1])))))
        }
        "add" | "adds" | "sub" | "subs" => {
            let op = u32::from(mnem.starts_with("sub"));
            let s = u32::from(mnem.ends_with('s'));
            let rd = parse_reg(ops[0]).ok_or("bad add/sub rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad add/sub rn")?;
            let sf = rd.sf();
            if let Some(sym) = ops[2].strip_prefix(":lo12:") {
                let w = enc_add_sub_imm(sf, op, s, rd.num32(), rn.num32(), 0, false)?;
                return Ok((w, Some((FixupKind::AddLo12, parse_target_ref(sym)))));
            }
            if let Some(rm) = parse_reg(ops[2]) {
                let uses_sp = rd.is_sp || rn.is_sp;
                if ops.len() == 4 {
                    if let Some((ext, amt)) = parse_extend_op(ops[3]) {
                        return Ok((enc_add_sub_extended(sf, op, s, rd.num32(), rn.num32(), rm.num32(), ext, amt)?, None));
                    }
                    if let Some((sh, amt)) = parse_shift_op(ops[3]) {
                        if uses_sp && matches!(sh, ShiftKind::Lsl) && amt <= 4 {
                            let ext = if sf == 1 { ExtendKind::Uxtx } else { ExtendKind::Uxtw };
                            return Ok((enc_add_sub_extended(sf, op, s, rd.num32(), rn.num32(), rm.num32(), ext, amt)?, None));
                        }
                        return Ok((enc_add_sub_shifted(sf, op, s, rd.num32(), rn.num32(), rm.num32(), sh, amt)?, None));
                    }
                    return Err(format!("bad add/sub modifier '{}'", ops[3]));
                }
                if uses_sp {
                    let ext = if sf == 1 { ExtendKind::Uxtx } else { ExtendKind::Uxtw };
                    return Ok((enc_add_sub_extended(sf, op, s, rd.num32(), rn.num32(), rm.num32(), ext, 0)?, None));
                }
                return Ok((enc_add_sub_shifted(sf, op, s, rd.num32(), rn.num32(), rm.num32(), ShiftKind::Lsl, 0)?, None));
            }
            let imm = parse_imm(ops[2])?;
            let shift12 = if ops.len() == 4 {
                let (sh, amt) = parse_shift_op(ops[3]).ok_or("bad add/sub imm shift")?;
                if !matches!(sh, ShiftKind::Lsl) || (amt != 0 && amt != 12) {
                    return Err(format!("bad add/sub imm shift #{amt}"));
                }
                amt == 12
            } else {
                false
            };
            if imm < 0 {
                // GAS converts `add rd, rn, #-imm` to `sub rd, rn, #imm`.
                let pos = (-imm) as u64;
                return Ok((enc_add_sub_imm(sf, op ^ 1, s, rd.num32(), rn.num32(), pos, shift12)?, None));
            }
            Ok((enc_add_sub_imm(sf, op, s, rd.num32(), rn.num32(), imm as u64, shift12)?, None))
        }
        "cmp" | "cmn" => {
            let op = u32::from(mnem == "cmp");
            let rn = parse_reg(ops[0]).ok_or("bad cmp rn")?;
            let sf = rn.sf();
            if let Some(rm) = parse_reg(ops[1]) {
                if ops.len() == 3 {
                    if let Some((ext, amt)) = parse_extend_op(ops[2]) {
                        return Ok((enc_add_sub_extended(sf, op, 1, 31, rn.num32(), rm.num32(), ext, amt)?, None));
                    }
                    if let Some((sh, amt)) = parse_shift_op(ops[2]) {
                        return Ok((enc_add_sub_shifted(sf, op, 1, 31, rn.num32(), rm.num32(), sh, amt)?, None));
                    }
                }
                if rn.is_sp {
                    let ext = if sf == 1 { ExtendKind::Uxtx } else { ExtendKind::Uxtw };
                    return Ok((enc_add_sub_extended(sf, op, 1, 31, rn.num32(), rm.num32(), ext, 0)?, None));
                }
                return Ok((enc_add_sub_shifted(sf, op, 1, 31, rn.num32(), rm.num32(), ShiftKind::Lsl, 0)?, None));
            }
            let imm = parse_imm(ops[1])?;
            let shift12 = if ops.len() == 3 {
                let (_, amt) = parse_shift_op(ops[2]).ok_or("bad cmp shift")?;
                amt == 12
            } else {
                false
            };
            if imm < 0 {
                return Ok((enc_add_sub_imm(sf, op ^ 1, 1, 31, rn.num32(), (-imm) as u64, shift12)?, None));
            }
            Ok((enc_add_sub_imm(sf, op, 1, 31, rn.num32(), imm as u64, shift12)?, None))
        }
        "neg" | "negs" => {
            let s = u32::from(mnem == "negs");
            let rd = parse_reg(ops[0]).ok_or("bad neg rd")?;
            let rm = parse_reg(ops[1]).ok_or("bad neg rm")?;
            let (sh, amt) = if ops.len() == 3 {
                parse_shift_op(ops[2]).ok_or("bad neg shift")?
            } else {
                (ShiftKind::Lsl, 0)
            };
            Ok((enc_add_sub_shifted(rd.sf(), 1, s, rd.num32(), 31, rm.num32(), sh, amt)?, None))
        }
        "and" | "ands" | "bic" | "bics" | "orr" | "orn" | "eor" | "eon" => {
            let (opc, n_inv) = match mnem {
                "and" => (0, 0),
                "bic" => (0, 1),
                "orr" => (1, 0),
                "orn" => (1, 1),
                "eor" => (2, 0),
                "eon" => (2, 1),
                "ands" => (3, 0),
                "bics" => (3, 1),
                _ => unreachable!(),
            };
            let rd = parse_reg(ops[0]).ok_or("bad logic rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad logic rn")?;
            let sf = rd.sf();
            if let Some(rm) = parse_reg(ops[2]) {
                let (sh, amt) = if ops.len() == 4 {
                    parse_shift_op(ops[3]).ok_or("bad logic shift")?
                } else {
                    (ShiftKind::Lsl, 0)
                };
                return Ok((enc_logical_shifted(sf, opc, n_inv, rd.num32(), rn.num32(), rm.num32(), sh, amt)?, None));
            }
            let imm = parse_imm(ops[2])? as u64;
            let eff = if n_inv == 1 { !imm } else { imm };
            Ok((enc_logical_imm(sf, opc, rd.num32(), rn.num32(), eff)?, None))
        }
        "tst" => {
            let rn = parse_reg(ops[0]).ok_or("bad tst rn")?;
            let sf = rn.sf();
            if let Some(rm) = parse_reg(ops[1]) {
                let (sh, amt) = if ops.len() == 3 {
                    parse_shift_op(ops[2]).ok_or("bad tst shift")?
                } else {
                    (ShiftKind::Lsl, 0)
                };
                return Ok((enc_logical_shifted(sf, 3, 0, 31, rn.num32(), rm.num32(), sh, amt)?, None));
            }
            let imm = parse_imm(ops[1])? as u64;
            Ok((enc_logical_imm(sf, 3, 31, rn.num32(), imm)?, None))
        }
        "mov" => {
            if let Some((vd, q)) = parse_vec_reg(ops[0]) {
                let (vn, q2) = parse_vec_reg(ops[1]).ok_or("bad vec mov src")?;
                if q != q2 {
                    return Err("vec mov arrangement mismatch".into());
                }
                // ORR vD.<8b|16b>, vN, vN
                return Ok((0x0EA0_1C00 | ((q as u32) << 30) | (vn << 16) | (vn << 5) | vd, None));
            }
            let rd = parse_reg(ops[0]).ok_or("bad mov rd")?;
            let sf = rd.sf();
            if let Some(rm) = parse_reg(ops[1]) {
                if rd.is_sp || rm.is_sp {
                    return Ok((enc_add_sub_imm(sf, 0, 0, rd.num32(), rm.num32(), 0, false)?, None));
                }
                return Ok((enc_logical_shifted(sf, 1, 0, rd.num32(), 31, rm.num32(), ShiftKind::Lsl, 0)?, None));
            }
            let imm = parse_imm(ops[1])?;
            Ok((enc_mov_imm(sf, rd.num32(), imm)?, None))
        }
        "sqadd" | "sqsub" | "shadd" | "shsub" | "uqadd" | "uqsub" | "uhadd" | "uhsub" => {
            let (vd, q, sz) = parse_vec_reg_sized(ops[0]).ok_or("bad vec rd")?;
            let (vn, _, _) = parse_vec_reg_sized(ops[1]).ok_or("bad vec rn")?;
            let (vm, _, _) = parse_vec_reg_sized(ops[2]).ok_or("bad vec rm")?;
            let (u, opc): (u32, u32) = match mnem {
                "shadd" => (0, 0b00000),
                "sqadd" => (0, 0b00001),
                "shsub" => (0, 0b00100),
                "sqsub" => (0, 0b00101),
                "uhadd" => (1, 0b00000),
                "uqadd" => (1, 0b00001),
                "uhsub" => (1, 0b00100),
                "uqsub" => (1, 0b00101),
                _ => unreachable!(),
            };
            let w = ((q as u32) << 30)
                | (u << 29)
                | (0b01110 << 24)
                | (sz << 22)
                | (1 << 21)
                | (vm << 16)
                | (opc << 11)
                | (1 << 10)
                | (vn << 5)
                | vd;
            Ok((w, None))
        }
        "mvn" => {
            let rd = parse_reg(ops[0]).ok_or("bad mvn rd")?;
            let rm = parse_reg(ops[1]).ok_or("bad mvn rm")?;
            let (sh, amt) = if ops.len() == 3 {
                parse_shift_op(ops[2]).ok_or("bad mvn shift")?
            } else {
                (ShiftKind::Lsl, 0)
            };
            Ok((enc_logical_shifted(rd.sf(), 1, 1, rd.num32(), 31, rm.num32(), sh, amt)?, None))
        }
        "movz" | "movn" | "movk" => {
            let opc = match mnem {
                "movn" => 0,
                "movz" => 2,
                "movk" => 3,
                _ => unreachable!(),
            };
            let rd = parse_reg(ops[0]).ok_or("bad move-wide rd")?;
            let imm = parse_imm(ops[1])? as u64;
            let shift = if ops.len() == 3 {
                let (sh, amt) = parse_shift_op(ops[2]).ok_or("bad move-wide shift")?;
                if !matches!(sh, ShiftKind::Lsl) {
                    return Err("move-wide only supports lsl".into());
                }
                amt
            } else {
                0
            };
            Ok((enc_move_wide(rd.sf(), opc, rd.num32(), imm, shift)?, None))
        }
        "adc" | "adcs" | "sbc" | "sbcs" => {
            let op = u32::from(mnem.starts_with("sb"));
            let s = u32::from(mnem.ends_with('s'));
            let rd = parse_reg(ops[0]).ok_or("bad adc/sbc rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad adc/sbc rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad adc/sbc rm")?;
            Ok((enc_adc_sbc(rd.sf(), op, s, rd.num32(), rn.num32(), rm.num32()), None))
        }
        "ngc" | "ngcs" => {
            let s = u32::from(mnem == "ngcs");
            let rd = parse_reg(ops[0]).ok_or("bad ngc rd")?;
            let rm = parse_reg(ops[1]).ok_or("bad ngc rm")?;
            Ok((enc_adc_sbc(rd.sf(), 1, s, rd.num32(), 31, rm.num32()), None))
        }
        "lsl" | "lsr" | "asr" | "ror" => {
            let rd = parse_reg(ops[0]).ok_or("bad shift rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad shift rn")?;
            let sf = rd.sf();
            let bits = if sf == 1 { 64u32 } else { 32u32 };
            if let Some(rm) = parse_reg(ops[2]) {
                let opc = match mnem {
                    "lsl" => 8,
                    "lsr" => 9,
                    "asr" => 10,
                    "ror" => 11,
                    _ => unreachable!(),
                };
                return Ok((enc_dp_2src(sf, opc, rd.num32(), rn.num32(), rm.num32()), None));
            }
            let s = parse_imm(ops[2])? as u32;
            if s >= bits {
                return Err(format!("shift amount #{s} >= {bits}"));
            }
            let w = match mnem {
                "lsl" => enc_bitfield(sf, 2, rd.num32(), rn.num32(), (bits - s) & (bits - 1), bits - 1 - s),
                "lsr" => enc_bitfield(sf, 2, rd.num32(), rn.num32(), s, bits - 1),
                "asr" => enc_bitfield(sf, 0, rd.num32(), rn.num32(), s, bits - 1),
                "ror" => enc_extr(sf, rd.num32(), rn.num32(), rn.num32(), s),
                _ => unreachable!(),
            };
            Ok((w, None))
        }
        "sxtb" | "sxth" | "sxtw" | "uxtb" | "uxth" => {
            let rd = parse_reg(ops[0]).ok_or("bad ext rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad ext rn")?;
            let (opc, imms) = match mnem {
                "sxtb" => (0, 7),
                "sxth" => (0, 15),
                "sxtw" => (0, 31),
                "uxtb" => (2, 7),
                "uxth" => (2, 15),
                _ => unreachable!(),
            };
            // Note: `uxtb/uxth` always uses sf=0 even if written with w/x, while `sxt*` uses rd.sf().
            let sf = if mnem.starts_with("ux") { 0 } else { rd.sf() };
            Ok((enc_bitfield(sf, opc, rd.num32(), rn.num32(), 0, imms), None))
        }
        "ubfx" | "sbfx" | "bfxil" | "bfi" | "ubfiz" | "sbfiz" => {
            let rd = parse_reg(ops[0]).ok_or("bad bitfield rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad bitfield rn")?;
            let lsb = parse_imm(ops[2])? as u32;
            let width = parse_imm(ops[3])? as u32;
            let sf = rd.sf();
            let bits = if sf == 1 { 64u32 } else { 32u32 };
            let (opc, immr, imms) = match mnem {
                "sbfx" => (0, lsb, lsb + width - 1),
                "bfxil" => (1, lsb, lsb + width - 1),
                "ubfx" => (2, lsb, lsb + width - 1),
                "sbfiz" => (0, (bits - lsb) & (bits - 1), width - 1),
                "bfi" => (1, (bits - lsb) & (bits - 1), width - 1),
                "ubfiz" => (2, (bits - lsb) & (bits - 1), width - 1),
                _ => unreachable!(),
            };
            Ok((enc_bitfield(sf, opc, rd.num32(), rn.num32(), immr, imms), None))
        }
        "extr" => {
            let rd = parse_reg(ops[0]).ok_or("bad extr rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad extr rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad extr rm")?;
            let lsb = parse_imm(ops[3])? as u32;
            Ok((enc_extr(rd.sf(), rd.num32(), rn.num32(), rm.num32(), lsb), None))
        }
        "rbit" | "rev16" | "rev32" | "rev" | "clz" | "cls" => {
            let rd = parse_reg(ops[0]).ok_or("bad 1src rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad 1src rn")?;
            let sf = rd.sf();
            let opc = match mnem {
                "rbit" => 0,
                "rev16" => 1,
                "rev32" => 2,
                "rev" => if sf == 1 { 3 } else { 2 },
                "clz" => 4,
                "cls" => 5,
                _ => unreachable!(),
            };
            Ok((enc_dp_1src(sf, opc, rd.num32(), rn.num32()), None))
        }
        "udiv" | "sdiv" => {
            let rd = parse_reg(ops[0]).ok_or("bad div rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad div rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad div rm")?;
            Ok((enc_dp_2src(rd.sf(), if mnem == "udiv" { 2 } else { 3 }, rd.num32(), rn.num32(), rm.num32()), None))
        }
        "mul" | "mneg" => {
            let rd = parse_reg(ops[0]).ok_or("bad mul rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad mul rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad mul rm")?;
            Ok((enc_dp_3src(rd.sf(), 0, u32::from(mnem == "mneg"), rd.num32(), rn.num32(), rm.num32(), 31), None))
        }
        "madd" | "msub" => {
            let rd = parse_reg(ops[0]).ok_or("bad madd rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad madd rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad madd rm")?;
            let ra = parse_reg(ops[3]).ok_or("bad madd ra")?;
            Ok((enc_dp_3src(rd.sf(), 0, u32::from(mnem == "msub"), rd.num32(), rn.num32(), rm.num32(), ra.num32()), None))
        }
        "smull" | "umull" => {
            let rd = parse_reg(ops[0]).ok_or("bad mull rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad mull rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad mull rm")?;
            let op31 = if mnem == "smull" { 1 } else { 5 };
            Ok((enc_dp_3src(1, op31, 0, rd.num32(), rn.num32(), rm.num32(), 31), None))
        }
        "smaddl" | "smsubl" | "umaddl" | "umsubl" => {
            let rd = parse_reg(ops[0]).ok_or("bad maddl rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad maddl rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad maddl rm")?;
            let ra = parse_reg(ops[3]).ok_or("bad maddl ra")?;
            let op31 = if mnem.starts_with('s') { 1 } else { 5 };
            let o0 = u32::from(mnem.contains("sub"));
            Ok((enc_dp_3src(1, op31, o0, rd.num32(), rn.num32(), rm.num32(), ra.num32()), None))
        }
        "smulh" | "umulh" => {
            let rd = parse_reg(ops[0]).ok_or("bad mulh rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad mulh rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad mulh rm")?;
            let op31 = if mnem == "smulh" { 2 } else { 6 };
            Ok((enc_dp_3src(1, op31, 0, rd.num32(), rn.num32(), rm.num32(), 31), None))
        }
        "ccmp" | "ccmn" => {
            let op = u32::from(mnem == "ccmp");
            let rn = parse_reg(ops[0]).ok_or("bad ccmp rn")?;
            let nzcv = parse_imm(ops[2])? as u32;
            let cond = parse_cond(ops[3]).ok_or("bad ccmp cond")?;
            if let Some(rm) = parse_reg(ops[1]) {
                Ok((enc_ccmp_reg(rn.sf(), op, rn.num32(), rm.num32(), nzcv, cond), None))
            } else {
                let imm5 = parse_imm(ops[1])? as u32;
                Ok((enc_ccmp_imm(rn.sf(), op, rn.num32(), imm5, nzcv, cond), None))
            }
        }
        "csel" | "csinc" | "csinv" | "csneg" => {
            let (op, o2) = match mnem {
                "csel" => (0, 0),
                "csinc" => (0, 1),
                "csinv" => (1, 0),
                "csneg" => (1, 1),
                _ => unreachable!(),
            };
            let rd = parse_reg(ops[0]).ok_or("bad csel rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad csel rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad csel rm")?;
            let cond = parse_cond(ops[3]).ok_or("bad csel cond")?;
            Ok((enc_cond_select(rd.sf(), op, o2, rd.num32(), rn.num32(), rm.num32(), cond), None))
        }
        "cset" | "csetm" => {
            let rd = parse_reg(ops[0]).ok_or("bad cset rd")?;
            let cond = parse_cond(ops[1]).ok_or("bad cset cond")? ^ 1;
            let (op, o2) = if mnem == "cset" { (0, 1) } else { (1, 0) };
            Ok((enc_cond_select(rd.sf(), op, o2, rd.num32(), 31, 31, cond), None))
        }
        "cinc" | "cinv" | "cneg" => {
            let rd = parse_reg(ops[0]).ok_or("bad cinc rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad cinc rn")?;
            let cond = parse_cond(ops[2]).ok_or("bad cinc cond")? ^ 1;
            let (op, o2) = match mnem {
                "cinc" => (0, 1),
                "cinv" => (1, 0),
                "cneg" => (1, 1),
                _ => unreachable!(),
            };
            Ok((enc_cond_select(rd.sf(), op, o2, rd.num32(), rn.num32(), rn.num32(), cond), None))
        }
        "ldr" | "str" | "ldrb" | "strb" | "ldrh" | "strh" | "ldrsb" | "ldrsh" | "ldrsw"
        | "ldur" | "stur" | "ldurb" | "sturb" | "ldurh" | "sturh" | "ldursb" | "ldursh" | "ldursw" => {
            encode_ldst_single(mnem, ops)
        }
        "ldp" | "stp" => encode_ldp_stp(mnem, ops),
        "fadd" | "fsub" | "fmul" | "fdiv" | "fnmul" => {
            let rd = parse_reg(ops[0]).ok_or("bad fp rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad fp rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad fp rm")?;
            let ftype = u32::from(rd.kind == RegKind::D);
            let opc = match mnem {
                "fmul" => 0,
                "fdiv" => 1,
                "fadd" => 2,
                "fsub" => 3,
                "fnmul" => 8,
                _ => unreachable!(),
            };
            Ok((enc_fp_2src(ftype, opc, rd.num32(), rn.num32(), rm.num32()), None))
        }
        "fmadd" | "fmsub" | "fnmadd" | "fnmsub" => {
            let rd = parse_reg(ops[0]).ok_or("bad fp3 rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad fp3 rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad fp3 rm")?;
            let ra = parse_reg(ops[3]).ok_or("bad fp3 ra")?;
            let ftype = u32::from(rd.kind == RegKind::D);
            let (o1, o0) = match mnem {
                "fmadd" => (0, 0),
                "fmsub" => (0, 1),
                "fnmadd" => (1, 0),
                "fnmsub" => (1, 1),
                _ => unreachable!(),
            };
            Ok((enc_fp_3src(ftype, o1, o0, rd.num32(), rn.num32(), rm.num32(), ra.num32()), None))
        }
        "fabs" | "fneg" | "fsqrt" => {
            let rd = parse_reg(ops[0]).ok_or("bad fp1 rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad fp1 rn")?;
            let ftype = u32::from(rd.kind == RegKind::D);
            let opc = match mnem {
                "fabs" => 1,
                "fneg" => 2,
                "fsqrt" => 3,
                _ => unreachable!(),
            };
            Ok((enc_fp_1src(ftype, opc, rd.num32(), rn.num32()), None))
        }
        "fcvt" => {
            let rd = parse_reg(ops[0]).ok_or("bad fcvt rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad fcvt rn")?;
            let (ftype, opc) = match (rd.kind, rn.kind) {
                (RegKind::D, RegKind::S) => (0, 5), // single -> double
                (RegKind::S, RegKind::D) => (1, 4), // double -> single
                _ => return Err(format!("unsupported fcvt {:?} <- {:?}", rd.kind, rn.kind)),
            };
            Ok((enc_fp_1src(ftype, opc, rd.num32(), rn.num32()), None))
        }
        "fmov" => {
            let rd = parse_reg(ops[0]).ok_or("bad fmov rd")?;
            if let Some(rn) = parse_reg(ops[1]) {
                let w = match (rd.kind, rn.kind) {
                    (RegKind::S, RegKind::S) => enc_fp_1src(0, 0, rd.num32(), rn.num32()),
                    (RegKind::D, RegKind::D) => enc_fp_1src(1, 0, rd.num32(), rn.num32()),
                    (RegKind::W, RegKind::S) => enc_fp_int(0, 0, 0, 6, rd.num32(), rn.num32()),
                    (RegKind::S, RegKind::W) => enc_fp_int(0, 0, 0, 7, rd.num32(), rn.num32()),
                    (RegKind::X, RegKind::D) => enc_fp_int(1, 1, 0, 6, rd.num32(), rn.num32()),
                    (RegKind::D, RegKind::X) => enc_fp_int(1, 1, 0, 7, rd.num32(), rn.num32()),
                    _ => return Err(format!("unsupported fmov {:?}, {:?}", rd.kind, rn.kind)),
                };
                return Ok((w, None));
            }
            let imm8 = encode_fp_imm8(ops[1]).ok_or_else(|| format!("bad fmov imm '{}'", ops[1]))?;
            let ftype = u32::from(rd.kind == RegKind::D);
            Ok(((0b00011110 << 24) | (ftype << 22) | (1 << 21) | (imm8 << 13) | (0b100 << 10) | rd.num32(), None))
        }
        "fcmp" | "fcmpe" => {
            let rn = parse_reg(ops[0]).ok_or("bad fcmp rn")?;
            let ftype = u32::from(rn.kind == RegKind::D);
            let e_bit = if mnem == "fcmpe" { 16u32 } else { 0u32 };
            if let Some(rm) = parse_reg(ops[1]) {
                Ok((enc_fcmp(ftype, rn.num32(), rm.num32(), e_bit), None))
            } else {
                // #0.0
                Ok((enc_fcmp(ftype, rn.num32(), 0, e_bit | 8), None))
            }
        }
        "fcsel" => {
            let rd = parse_reg(ops[0]).ok_or("bad fcsel rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad fcsel rn")?;
            let rm = parse_reg(ops[2]).ok_or("bad fcsel rm")?;
            let cond = parse_cond(ops[3]).ok_or("bad fcsel cond")?;
            let ftype = u32::from(rd.kind == RegKind::D);
            Ok((enc_fcsel(ftype, rd.num32(), rn.num32(), rm.num32(), cond), None))
        }
        "scvtf" | "ucvtf" => {
            let rd = parse_reg(ops[0]).ok_or("bad cvtf rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad cvtf rn")?;
            if matches!(rn.kind, RegKind::S | RegKind::D) {
                let base = if mnem == "scvtf" { 0x5E21_D800 } else { 0x7E21_D800 };
                return Ok((enc_simd_scalar_fp_int(base, rd.kind == RegKind::D, rd.num32(), rn.num32()), None));
            }
            let ftype = u32::from(rd.kind == RegKind::D);
            let opc = if mnem == "scvtf" { 2 } else { 3 };
            Ok((enc_fp_int(rn.sf(), ftype, 0, opc, rd.num32(), rn.num32()), None))
        }
        "fcvtzs" | "fcvtzu" => {
            let rd = parse_reg(ops[0]).ok_or("bad fcvtz rd")?;
            let rn = parse_reg(ops[1]).ok_or("bad fcvtz rn")?;
            if matches!(rd.kind, RegKind::S | RegKind::D) {
                let base = if mnem == "fcvtzs" { 0x5EA1_B800 } else { 0x7EA1_B800 };
                return Ok((enc_simd_scalar_fp_int(base, rd.kind == RegKind::D, rd.num32(), rn.num32()), None));
            }
            let ftype = u32::from(rn.kind == RegKind::D);
            let opc = if mnem == "fcvtzs" { 0 } else { 1 };
            Ok((enc_fp_int(rd.sf(), ftype, 3, opc, rd.num32(), rn.num32()), None))
        }
        "mrs" => {
            let rt = parse_reg(ops[0]).ok_or("bad mrs rt")?;
            let sr = parse_sysreg(ops[1]).ok_or_else(|| format!("unknown sysreg '{}'", ops[1]))?;
            Ok((enc_mrs(rt.num32(), sr), None))
        }
        "msr" => {
            let sr = parse_sysreg(ops[0]).ok_or_else(|| format!("unknown sysreg '{}'", ops[0]))?;
            let rt = parse_reg(ops[1]).ok_or("bad msr rt")?;
            Ok((enc_msr(sr, rt.num32()), None))
        }
        "dmb" => {
            let crm = match ops.first().map(|s| s.to_ascii_lowercase()).as_deref() {
                Some("oshld") => 1,
                Some("oshst") => 2,
                Some("osh") => 3,
                Some("nshld") => 5,
                Some("nshst") => 6,
                Some("nsh") => 7,
                Some("ishld") => 9,
                Some("ishst") => 10,
                Some("ish") => 11,
                Some("ld") => 13,
                Some("st") => 14,
                Some("sy") => 15,
                _ => return Err(format!("unsupported dmb option '{:?}'", ops)),
            };
            Ok((enc_dmb(crm), None))
        }
        _ => Err(format!("unsupported mnemonic '{mnem}'")),
    }
}

fn encode_ldst_single(mnem: &str, ops: &[&str]) -> Result<(u32, Option<(FixupKind, TargetRef)>), String> {
    let rt = parse_reg(ops[0]).ok_or("bad ldst rt")?;
    let mem = parse_mem_operand(ops, 1)?;
    let force_unscaled = mnem.starts_with("ldur") || mnem.starts_with("stur");

    // Determine (size, is_fp, opc, scale, lo12_reloc).
    let (size, is_fp, opc, scale, lo12_r): (u32, bool, u32, u32, u32) = match mnem {
        "strb" | "sturb" => (0, false, 0, 0, R_AARCH64_LDST8_ABS_LO12_NC),
        "ldrb" | "ldurb" => (0, false, 1, 0, R_AARCH64_LDST8_ABS_LO12_NC),
        "ldrsb" | "ldursb" => (0, false, if rt.kind == RegKind::X { 2 } else { 3 }, 0, R_AARCH64_LDST8_ABS_LO12_NC),
        "strh" | "sturh" => (1, false, 0, 1, R_AARCH64_LDST16_ABS_LO12_NC),
        "ldrh" | "ldurh" => (1, false, 1, 1, R_AARCH64_LDST16_ABS_LO12_NC),
        "ldrsh" | "ldursh" => (1, false, if rt.kind == RegKind::X { 2 } else { 3 }, 1, R_AARCH64_LDST16_ABS_LO12_NC),
        "ldrsw" | "ldursw" => (2, false, 2, 2, R_AARCH64_LDST32_ABS_LO12_NC),
        "str" | "stur" => match rt.kind {
            RegKind::W => (2, false, 0, 2, R_AARCH64_LDST32_ABS_LO12_NC),
            RegKind::X => (3, false, 0, 3, R_AARCH64_LDST64_ABS_LO12_NC),
            RegKind::S => (2, true, 0, 2, R_AARCH64_LDST32_ABS_LO12_NC),
            RegKind::D => (3, true, 0, 3, R_AARCH64_LDST64_ABS_LO12_NC),
            RegKind::Q => (0, true, 2, 4, R_AARCH64_LDST128_ABS_LO12_NC),
        },
        "ldr" | "ldur" => match rt.kind {
            RegKind::W => (2, false, 1, 2, R_AARCH64_LDST32_ABS_LO12_NC),
            RegKind::X => (3, false, 1, 3, R_AARCH64_LDST64_ABS_LO12_NC),
            RegKind::S => (2, true, 1, 2, R_AARCH64_LDST32_ABS_LO12_NC),
            RegKind::D => (3, true, 1, 3, R_AARCH64_LDST64_ABS_LO12_NC),
            RegKind::Q => (0, true, 3, 4, R_AARCH64_LDST128_ABS_LO12_NC),
        },
        _ => return Err(format!("unsupported ldst '{mnem}'")),
    };

    match mem {
        MemOperand::ImmOffset { base, off } => {
            if force_unscaled {
                return Ok((enc_ldst_simm9(size, is_fp, opc, 0, rt.num32(), base.num32(), off)?, None));
            }
            let step = 1i64 << scale;
            if off >= 0 && (off & (step - 1)) == 0 && (off >> scale) <= 0xFFF {
                Ok((enc_ldst_uimm(size, is_fp, opc, rt.num32(), base.num32(), off)?, None))
            } else {
                // GAS automatically relaxes unaligned or negative offsets in -256..=255 to LDUR/STUR.
                Ok((enc_ldst_simm9(size, is_fp, opc, 0, rt.num32(), base.num32(), off)?, None))
            }
        }
        MemOperand::PreIndex { base, off } => {
            Ok((enc_ldst_simm9(size, is_fp, opc, 3, rt.num32(), base.num32(), off)?, None))
        }
        MemOperand::PostIndex { base, off } => {
            Ok((enc_ldst_simm9(size, is_fp, opc, 1, rt.num32(), base.num32(), off)?, None))
        }
        MemOperand::Lo12 { base, sym } => {
            let w = enc_ldst_uimm(size, is_fp, opc, rt.num32(), base.num32(), 0)?;
            Ok((w, Some((FixupKind::LdstLo12 { r_type: lo12_r }, parse_target_ref(sym)))))
        }
        MemOperand::RegOffset { base, index, option, shift_amt } => {
            let scaled = match shift_amt {
                None | Some(0) => false,
                Some(a) if a == scale => true,
                Some(a) => return Err(format!("mem reg-offset shift #{a} != scale {scale}")),
            };
            Ok((enc_ldst_reg(size, is_fp, opc, rt.num32(), base.num32(), index.num32(), option, scaled), None))
        }
    }
}

fn encode_ldp_stp(mnem: &str, ops: &[&str]) -> Result<(u32, Option<(FixupKind, TargetRef)>), String> {
    let is_load = mnem == "ldp";
    let rt = parse_reg(ops[0]).ok_or("bad ldp/stp rt")?;
    let rt2 = parse_reg(ops[1]).ok_or("bad ldp/stp rt2")?;
    if rt.kind != rt2.kind {
        return Err("ldp/stp register kinds mismatch".into());
    }
    let (opc, is_fp) = match rt.kind {
        RegKind::W => (0, false),
        RegKind::X => (2, false),
        RegKind::S => (0, true),
        RegKind::D => (1, true),
        RegKind::Q => (2, true),
    };
    let mem = parse_mem_operand(ops, 2)?;
    let (mode, base, off) = match mem {
        MemOperand::ImmOffset { base, off } => (0b010, base, off),
        MemOperand::PreIndex { base, off } => (0b011, base, off),
        MemOperand::PostIndex { base, off } => (0b001, base, off),
        _ => return Err("unsupported ldp/stp addressing mode".into()),
    };
    Ok((enc_ldp_stp(opc, is_fp, mode, is_load, rt.num32(), rt2.num32(), base.num32(), off)?, None))
}
