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
}
