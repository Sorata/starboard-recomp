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
}
