//! Zero-dependency ARMv6/ARMv7/VFPv2/VFPv3 instruction decoder & SHA-256 crate.

pub mod decode;
pub mod sha256;

pub use decode::{
    complementary_cond, cond_is_always, cond_str_opt, decode_arm_word, DecodedArm, DpSimpleOp,
    InsnKind, SemanticCat, COND_NAMES,
};
pub use sha256::{hex_digest, sha256_bytes, sha256_hex, Sha256};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn decode_core_arm32_families() {
        // bx lr
        let bx = decode_arm_word(0xE12F_FF1E);
        assert_eq!(bx.kind, InsnKind::IndirectBranch);
        assert!(bx.is_return());
        assert!(bx.ends_block());

        // add r0, r1, #1
        let add = decode_arm_word(0xE281_0001);
        assert_eq!(add.kind, InsnKind::DataProcessing);
        assert_eq!(add.dp_op, DpSimpleOp::Add);
        assert_eq!((add.rd, add.rn, add.imm), (0, 1, 1));

        // dmb sy / ldrex / mrc p15 TPIDRURW
        assert_eq!(decode_arm_word(0xF57F_F05F).kind, InsnKind::HintBarrier);
        assert_eq!(decode_arm_word(0xE190_1F9F).kind, InsnKind::ExclusiveAtomic);
        let mrc = decode_arm_word(0xEE1D_7F70);
        assert_eq!(mrc.kind, InsnKind::Coprocessor);
        assert_eq!(mrc.semantic, SemanticCat::CoreSystem);

        // sxtb16 (CoreAlu) vs sxtab16 (DecodedMediaBitfield)
        assert_eq!(decode_arm_word(0xE68F_6070).semantic, SemanticCat::CoreAlu);
        assert_eq!(decode_arm_word(0xE685_7074).semantic, SemanticCat::DecodedMediaBitfield);

        // smusdx (MultiplyAccumulate with Ra=15)
        assert_eq!(decode_arm_word(0xE707_F574).kind, InsnKind::MultiplyAccumulate);

        // vadd.f32 s0, s1, s2
        let vadd = decode_arm_word(0xEE30_0A81);
        assert_eq!(vadd.kind, InsnKind::VfpSimd);
        assert_eq!(vadd.semantic, SemanticCat::VfpScalar);

        // CDP (e.g. 0x3EFFFFED from real CTR ROM), MCRR, LDC, LDCL
        let cdp = decode_arm_word(0x3EFF_FFED);
        assert_eq!(cdp.kind, InsnKind::Coprocessor);
        assert_eq!(cdp.semantic, SemanticCat::DecodedCoprocessor);
        assert!(!cdp.ends_block());
        assert_eq!(decode_arm_word(0xEC40_0F00).semantic, SemanticCat::DecodedCoprocessor);
        assert_eq!(decode_arm_word(0xEC90_0F00).semantic, SemanticCat::DecodedCoprocessor);
        assert_eq!(decode_arm_word(0xEC60_0F00).semantic, SemanticCat::DecodedOtherArchitectural);
        assert_eq!(decode_arm_word(0xEC00_0F00).semantic, SemanticCat::Unknown);
    }

    #[test]
    fn decode_extended_arm32_and_vfp_corpus() {
        // Unconditional & conditional branches / calls
        let b_fwd = decode_arm_word(0xEA00_0004);
        assert_eq!(b_fwd.kind, InsnKind::Branch);
        assert!(b_fwd.ends_block());
        assert!(cond_is_always(b_fwd.cond));

        let bl_call = decode_arm_word(0xEB00_0010);
        assert_eq!(bl_call.kind, InsnKind::Call);
        assert!(bl_call.ends_block());

        let blx_reg = decode_arm_word(0xE12F_FF3C); // blx ip
        assert_eq!(blx_reg.kind, InsnKind::IndirectBranch);
        assert!(blx_reg.ends_block());

        let svc = decode_arm_word(0xEF00_0024); // svc #0x24
        assert_eq!(svc.kind, InsnKind::Svc);
        assert!(svc.ends_block());

        // Data processing: MOVW/MOVT, CMP/TST/TEQ/CMN, PC writes
        assert_eq!(decode_arm_word(0xE301_0234).kind, InsnKind::DataProcessingExtended); // movw r0, #0x1234
        assert_eq!(decode_arm_word(0xE340_0010).kind, InsnKind::DataProcessing); // movt r0, #0x0010
        assert_eq!(decode_arm_word(0xE350_0000).kind, InsnKind::DataProcessing); // cmp r0, #0
        assert_eq!(decode_arm_word(0xE311_0008).kind, InsnKind::DataProcessingExtended); // tst r1, #8
        let add_pc = decode_arm_word(0xE08F_F100); // add pc, pc, r0, lsl #2
        assert!(add_pc.ends_block());
        let mov_pc_lr = decode_arm_word(0xE1A0_F00E); // mov pc, lr
        assert!(mov_pc_lr.is_return());

        // Loads / stores / LDM / STM / LDRD / STRD / LDR pc
        let ldr_lit = decode_arm_word(0xE59F_0010); // ldr r0, [pc, #16]
        assert_eq!(ldr_lit.kind, InsnKind::Memory);
        assert!(!ldr_lit.ends_block());
        let ldr_pc = decode_arm_word(0xE79F_F102); // ldr pc, [pc, r2, lsl #2]
        assert_eq!(ldr_pc.kind, InsnKind::MemoryExtended);
        assert!(ldr_pc.ends_block());
        let pop_pc = decode_arm_word(0xE8BD_8010); // pop {r4, pc}
        assert_eq!(pop_pc.kind, InsnKind::BlockMemory);
        assert!(pop_pc.ends_block());
        let push_lr = decode_arm_word(0xE92D_4010); // push {r4, lr}
        assert_eq!(push_lr.kind, InsnKind::BlockMemory);
        assert!(!push_lr.ends_block());
        assert_eq!(decode_arm_word(0xE1C0_20D0).kind, InsnKind::MemoryExtended); // ldrd r2, [r0]
        assert_eq!(decode_arm_word(0xE1C0_20F0).kind, InsnKind::MemoryExtended); // strd r2, [r0]

        // Multiply, media, saturating, bitfield, reversal
        assert_eq!(decode_arm_word(0xE000_0291).kind, InsnKind::MultiplyAccumulate); // mul r0, r1, r2
        assert_eq!(decode_arm_word(0xE081_0392).kind, InsnKind::MultiplyAccumulate); // umull r0, r1, r2, r3
        assert_eq!(decode_arm_word(0xE16F_0F11).kind, InsnKind::MediaBitfield); // clz r0, r1
        assert_eq!(decode_arm_word(0xE6BF_0F31).kind, InsnKind::MediaBitfield); // rev r0, r1
        assert_eq!(decode_arm_word(0xE6FF_0F31).kind, InsnKind::MediaBitfield); // rbit r0, r1
        assert_eq!(decode_arm_word(0xE7E7_0251).kind, InsnKind::MediaBitfield); // ubfx r0, r1, #4, #8
        assert_eq!(decode_arm_word(0xE6EF_0071).kind, InsnKind::MediaBitfield); // uxtb r0, r1

        // VFP scalar, load/store, VMRS APSR_nzcv, FPSCR
        assert_eq!(decode_arm_word(0xEE20_0A81).kind, InsnKind::VfpSimd); // vmul.f32
        assert_eq!(decode_arm_word(0xEE80_0A81).kind, InsnKind::VfpSimd); // vdiv.f32
        assert_eq!(decode_arm_word(0xEEB1_0AC0).kind, InsnKind::VfpSimd); // vsqrt.f32
        assert_eq!(decode_arm_word(0xEEB4_0A41).kind, InsnKind::VfpSimd); // vcmp.f32
        assert_eq!(decode_arm_word(0xEEF1_FA10).kind, InsnKind::VfpSimd); // vmrs APSR_nzcv, fpscr
        assert_eq!(decode_arm_word(0xED90_0A00).kind, InsnKind::VfpSimd); // vldr s0, [r0]
        assert_eq!(decode_arm_word(0xED80_0A00).kind, InsnKind::VfpSimd); // vstr s0, [r0]
        assert_eq!(decode_arm_word(0xECBD_0A04).kind, InsnKind::VfpSimd); // vpop {s0-s3}

        // Complementary conditions
        assert_eq!(complementary_cond(0), Some(1));
        assert_eq!(complementary_cond(10), Some(11));
        assert_eq!(complementary_cond(12), Some(13));
    }
}
