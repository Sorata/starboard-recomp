//! Reads little-endian u32 ARM32 words from stdin, writes compact tab-separated
//! decoded metadata lines to stdout for differential fuzzing against Python.
use std::io::{self, BufWriter, Read, Write};
use starboard_arm32::{decode_arm_word, DpSimpleOp};

fn main() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    let stdout = io::stdout();
    let mut out = BufWriter::new(stdout.lock());
    for chunk in input.chunks_exact(4) {
        let raw = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        let d = decode_arm_word(raw);
        let dp = match d.dp_op {
            DpSimpleOp::None => "",
            DpSimpleOp::Sub => "sub",
            DpSimpleOp::Add => "add",
            DpSimpleOp::Cmp => "cmp",
            DpSimpleOp::Mov => "mov",
        };
        writeln!(
            out,
            "{:08x}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            raw,
            d.kind.as_str(),
            d.semantic.as_str(),
            dp,
            d.cond,
            d.rd,
            d.rn,
            d.rm,
            d.setflags as u8,
            d.has_imm as u8,
            d.load as u8,
            d.stops_linear as u8,
            d.imm,
        )
        .unwrap();
    }
    out.flush().unwrap();
}
