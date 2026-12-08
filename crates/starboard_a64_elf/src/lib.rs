//! Zero-dependency AArch64 instruction encoder, DWARF `.eh_frame` builder,
//! ELF64 relocatable object (`.o`) writer, and fast `.S` assembler.
//!
//! Designed as a reusable code-generation backend for `starboard-nx` Switch ports
//! (3DS, Wii, and future static AOT recompilers).

pub mod builder;
pub mod eh_frame;
pub mod elf64;
pub mod encode;
pub mod gas_parser;

pub use builder::{A64ObjectBuilder, LabelId, SymId};
pub use gas_parser::assemble_gas_to_elf64;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encode_basic_instructions_match_arm64_spec() {
        assert_eq!(encode::INSN_NOP, 0xD503_201F);
        assert_eq!(encode::enc_br_blr_ret(2, 30), 0xD65F_03C0); // ret
        assert_eq!(encode::enc_add_sub_imm(0, 0, 0, 0, 1, 42, false).unwrap(), 0x1100_A820); // add w0, w1, #42
        assert_eq!(encode::enc_logical_imm(0, 0, 9, 10, 0xFFF).unwrap(), 0x1200_2D49); // and w9, w10, #0xfff
        assert_eq!(encode::enc_move_wide(0, 2, 0, 0x1234, 0).unwrap(), 0x5282_4680); // movz w0, #0x1234
        assert_eq!(encode::enc_fp_2src(0, 2, 0, 1, 2), 0x1E22_2820); // fadd s0, s1, s2
    }

    #[test]
    fn assemble_gas_produces_valid_elf64_with_eh_frame() {
        let src = r#"
.section .text.sample,"ax",@progbits
.align 2
.globl sample_fn
.hidden sample_fn
.type sample_fn, %function
sample_fn:
    .cfi_startproc
    stp x29, x30, [sp, #-16]!
    .cfi_def_cfa_offset 16
    .cfi_offset x29, -16
    .cfi_offset x30, -8
    mov x29, sp
    cbz w0, .Lzero
    add w0, w0, #1
    b .Ldone
.Lzero:
    mov w0, #7
.Ldone:
    ldp x29, x30, [sp], #16
    .cfi_def_cfa_offset 0
    ret
    .cfi_endproc
.size sample_fn, .-sample_fn
"#;
        let elf = assemble_gas_to_elf64(src).expect("assemble");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert_eq!(elf[4], 2); // ELFCLASS64
        assert_eq!(elf[5], 1); // ELFDATA2LSB
        assert_eq!(u16::from_le_bytes([elf[16], elf[17]]), 1); // ET_REL
        assert_eq!(u16::from_le_bytes([elf[18], elf[19]]), 183); // EM_AARCH64
        // Verify .eh_frame section name appears in shstrtab
        assert!(elf.windows(b".eh_frame".len()).any(|w| w == b".eh_frame"));
        assert!(elf.windows(b"sample_fn".len()).any(|w| w == b"sample_fn"));
    }

    #[test]
    fn builder_resolves_intra_section_hidden_calls() {
        let mut b = A64ObjectBuilder::new();
        b.resolve_hidden_intra_section = true;
        b.switch_section(".text", elf64::SHF_ALLOC | elf64::SHF_EXECINSTR, 4);
        let callee = b.define_func_sym("callee", true);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.end_sym_size(callee);

        let caller = b.define_func_sym("caller", true);
        b.bl_sym(callee);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.end_sym_size(caller);

        let elf = b.finish_elf64().expect("finish");
        assert_eq!(&elf[0..4], b"\x7fELF");
        // No .rela.text should be needed because `bl callee` was resolved internally!
        assert!(!elf.windows(b".rela.text".len()).any(|w| w == b".rela.text"));
    }

    #[test]
    fn encode_extended_a64_instructions_and_relocs() {
        use encode::{ExtendKind, ShiftKind};
        // Exact ARM64 encodings for Batch AF & core runtime sequences:
        assert_eq!(
            encode::enc_logical_shifted(0, 2, 0, 9, 3, 3, ShiftKind::Lsr, 11).unwrap(),
            0x4A43_2C69 // eor w9, w3, w3, lsr #11
        );
        assert_eq!(
            encode::enc_bitfield(0, 2, 9, 9, 2, 12),
            0x5302_3129 // ubfx w9, w9, #2, #11
        );
        assert_eq!(
            encode::enc_logical_imm(0, 0, 11, 11, 0xFFFF_FFFE).unwrap(),
            0x121F_796B // and w11, w11, #0xfffffffe
        );
        assert_eq!(
            encode::enc_add_sub_extended(1, 0, 0, 16, 10, 11, ExtendKind::Sxtw, 0).unwrap(),
            0x8B2B_C150 // add x16, x10, w11, sxtw
        );
        assert_eq!(
            encode::enc_add_sub_extended(1, 0, 0, 13, 12, 6, ExtendKind::Uxtw, 2).unwrap(),
            0x8B26_498D // add x13, x12, w6, uxtw #2
        );
        assert_eq!(
            encode::enc_logical_imm(0, 0, 11, 11, 0x0101_0101).unwrap(),
            0x1200_C16B // and w11, w11, #0x01010101
        );
        assert_eq!(
            encode::enc_logical_imm(0, 0, 24, 24, 0xF000_0000).unwrap(),
            0x1204_0F18 // and w24, w24, #0xf0000000
        );

        // Verify .data.rel.ro + ABS64 relocation + ADRP/ADD_LO12 relocations emit valid ELF64
        let mut b = A64ObjectBuilder::new();
        b.switch_data_rel_ro();
        b.align(8);
        let tab = b.define_object_sym("test_table", true);
        let fn_sym = b.intern_sym("test_target");
        b.emit_abs64_sym(fn_sym, 0);
        b.end_sym_size(tab);

        b.switch_text();
        b.align(4);
        let f = b.define_func_sym("test_target", true);
        b.cfi_startproc();
        b.adrp_sym(10, tab);
        b.add_lo12_sym(10, 10, tab);
        b.emit_u32(encode::enc_br_blr_ret(2, 30));
        b.cfi_endproc();
        b.end_sym_size(f);

        let elf = b.finish_elf64().expect("finish");
        assert_eq!(&elf[0..4], b"\x7fELF");
        assert!(elf.windows(b".data.rel.ro".len()).any(|w| w == b".data.rel.ro"));
        assert!(elf.windows(b".rela.data.rel.ro".len()).any(|w| w == b".rela.data.rel.ro"));
        assert!(elf.windows(b".eh_frame".len()).any(|w| w == b".eh_frame"));
    }
}
