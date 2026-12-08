//! Zero-dependency 3DS ExHeader + `code.bin` CFG recovery and function discovery crate.

pub mod discover;
pub mod flow;
pub mod json_out;

pub use discover::{discover_program, parse_exheader_segments, AotBlock, AotEdge, AotFunction, AotProgram, CodeSegments};
pub use json_out::{render_closed_selection_json, render_inventory_csv, render_program_manifest_json};

#[cfg(test)]
mod tests {
    use super::*;

    fn make_exheader(text_addr: u32, text_size: u32, ro_addr: u32, ro_size: u32) -> Vec<u8> {
        let mut ex = vec![0u8; 0x800];
        let text_pages = (text_size + 0xFFF) / 0x1000;
        let ro_pages = (ro_size + 0xFFF) / 0x1000;
        ex[0x10..0x14].copy_from_slice(&text_addr.to_le_bytes());
        ex[0x14..0x18].copy_from_slice(&text_pages.to_le_bytes());
        ex[0x18..0x1C].copy_from_slice(&text_size.to_le_bytes());
        ex[0x20..0x24].copy_from_slice(&ro_addr.to_le_bytes());
        ex[0x24..0x28].copy_from_slice(&ro_pages.to_le_bytes());
        ex[0x28..0x2C].copy_from_slice(&ro_size.to_le_bytes());
        ex
    }

    #[test]
    fn discovers_entry_callee_and_closed_cfg() {
        let base = 0x0010_0000u32;
        let mut code = vec![0u8; 0x1000];
        // 0x100000: bl 0x100010 ; bx lr
        // 0x100010: add r0, r0, #1 ; bx lr
        let words: &[(usize, u32)] = &[
            (0x00, 0xEB00_0002), // bl +8 -> 0x100010
            (0x04, 0xE12F_FF1E), // bx lr
            (0x10, 0xE280_0001), // add r0, r0, #1
            (0x14, 0xE12F_FF1E), // bx lr
        ];
        for &(off, w) in words {
            code[off..off + 4].copy_from_slice(&w.to_le_bytes());
        }
        let ex = make_exheader(base, 0x20, base + 0x1000, 0);
        let segs = parse_exheader_segments(&ex).unwrap();
        assert_eq!(segs.text.address, base);
        let (prog, _) = discover_program(&code, &ex, "test").unwrap();
        assert_eq!(prog.functions.len(), 2);
        assert!(prog.functions.iter().all(|f| f.closed_static_cfg));
        let (sel, _, _) = render_closed_selection_json(&prog);
        assert!(sel.contains("sm3dl_whole_aot_function_selection_v1"));
    }
}
