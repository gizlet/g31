//! Pressure is created by keeping the entire previous generation live while
//! computing the next. Every generation is consumed in a different order.
use g31_compiler::graphics::{Program, Stage, compile_general_shader, link};
use std::fmt::Write;

fn pressure(width: usize) -> Program {
    let mut vs = compile_general_shader(Stage::Vertex,
        "#version 300 es\nin vec2 pos; out vec2 uv; void main(){uv=pos;gl_Position=vec4(pos,0.,1.);}").unwrap();
    let mut src = String::from(
        "#version 300 es\nprecision highp float; in vec2 uv; out vec4 c; void main(){\n",
    );
    for i in 0..width {
        writeln!(src, "float a0_{i} = fract(uv.x * {i}.25 + uv.y);").unwrap();
    }
    for round in 0..4 {
        for i in 0..width {
            let j = (11 * i + 3 * round + 1) % width;
            let k = (13 * i + 5 * round + 1) % width;
            writeln!(
                src,
                "float a{}_{i} = fract(a{round}_{j} * 0.75 + a{round}_{k});",
                round + 1
            )
            .unwrap();
        }
    }
    src.push_str("float s = 0.0;\n");
    for i in 0..width {
        writeln!(src, "s += a4_{i} * {i}.125;").unwrap();
    }
    src.push_str("c = vec4(s); }");
    let mut fs = compile_general_shader(Stage::Fragment, &src).unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    link(&vs, &fs).unwrap()
}

/// Quadword formats (index into `FORMAT_INDICES` of the scheduler) per clause
/// length, and where the last tuple's FAU byte lives: `(quad, bit)`.
const LAST_FAU: [(usize, u32); 8] = [
    (0, 8),
    (1, 8),
    (1, 83),
    (2, 8),
    (3, 8),
    (3, 83),
    (4, 8),
    (5, 8),
];
/// Instruction quadwords per clause length.
const FORMAT_QUADS: [usize; 8] = [1, 2, 3, 3, 4, 5, 5, 6];
/// Lengths whose first constant is packed into instruction quadwords (EC0).
const EC0_PACKED: [bool; 8] = [false, false, true, false, true, true, false, true];
const CONST_FAU_BASE: [u8; 6] = [0x40, 0x50, 0x60, 0x70, 0x20, 0x30];

fn is_header(q: u128) -> bool {
    matches!(q & 0xf8, 0x08 | 0x28 | 0x48)
}

fn is_const_quad(q: u128) -> bool {
    matches!(q >> 4 & 15, 0b0011 | 0b0111)
}

/// One TL message decoded from a clause: `(offset, staging reg, store, tuples)`.
/// TL messages occupy the ADD slot of a clause's last tuple; the offset is the
/// 64-bit constant that tuple's FAU index selects (low nibble in the index).
fn decode_tl(quads: &[u128]) -> Option<(u128, u128, bool, usize)> {
    let q = quads[0];
    let store = match q >> 118 & 31 {
        5 => false,
        6 => true,
        _ => return None,
    };
    let format = quads
        .iter()
        .skip(1)
        .take_while(|&&w| !is_header(w) && !is_const_quad(w) && w != 0)
        .count()
        + 1;
    let n = match format {
        1 => 1,
        2 => 2,
        // Same quadword count: the third format's tag (4 vs 5) or the fifth (6 vs 7) decides.
        3 => 3 + usize::from(quads[2] & 7 == 5),
        4 => 5,
        5 => 6 + usize::from(quads[4] & 7 == 7),
        6 => 8,
        _ => panic!("bad clause"),
    };
    assert_eq!(format, FORMAT_QUADS[n - 1]);
    let (fq, bit) = LAST_FAU[n - 1];
    let fau = (quads[fq] >> bit & 0xff) as u8;
    let k = CONST_FAU_BASE
        .iter()
        .position(|&b| b == fau & 0xf0)
        .expect("TL offset comes from a clause constant");
    let packed = EC0_PACKED[n - 1];
    let upper = if packed && k == 0 {
        // EC0 is scattered over instruction quadwords; only the low 15 bits matter
        // for a small offset, and the remaining bits must be zero.
        match n {
            3 => quads[2] >> 8 & ((1 << 60) - 1),
            5 => {
                (quads[2] >> 113 & 0x7fff)
                    | (quads[3] >> 83 & 0x3fff_ffff) << 15
                    | (quads[3] >> 113 & 0x7fff) << 45
            }
            6 => quads[4] >> 8 & ((1 << 60) - 1),
            8 => {
                (quads[4] >> 113 & 0x7fff)
                    | (quads[5] >> 83 & 0x3fff_ffff) << 15
                    | (quads[5] >> 113 & 0x7fff) << 45
            }
            _ => unreachable!(),
        }
    } else {
        let k = k - usize::from(packed);
        let c = quads[format + k / 2];
        assert!(is_const_quad(c));
        if k % 2 == 0 { c >> 8 } else { c >> 68 }
    } & ((1 << 60) - 1);
    let word = upper << 4 | u128::from(fau & 15);
    assert_eq!(
        word >> 32,
        0,
        "TL offset is a 64-bit constant with zero high word"
    );
    Some((word, q >> 101 & 63, store, n))
}

#[test]
fn high_pressure_reuses_initialized_slots_and_preserves_the_small_shader_path() {
    assert_eq!(pressure(8).fragment_config().tls_per_thread, 0);
    let p = pressure(96);
    let bytes = p.fragment_config().tls_per_thread;
    assert!(bytes > 0 && bytes.is_multiple_of(4));
    assert!(p.fragment_config().fs_wide_regs);
    let mut initialized = vec![false; bytes as usize / 4];
    let mut pending = [None; 6];
    let mut overlap = false;
    let (mut stores, mut loads, mut folded_stores, mut folded_loads) = (0, 0, 0, 0);
    let fs = &p.code()[p.fragment_entry()..p.fragment_end()];
    let quads: Vec<u128> = fs
        .as_chunks::<16>()
        .0
        .iter()
        .map(|w| u128::from_le_bytes(*w))
        .collect();
    for (i, &q) in quads.iter().enumerate() {
        // Only format 0 carries a clause header. A successor wait in this
        // header retires slots *after* this clause has issued its message.
        if !is_header(q) {
            continue;
        }
        if let Some((offset, reg, store, n)) = decode_tl(&quads[i..]) {
            if n == 1 {
                // V7 one-tuple message: check the LOAD.i32 / STORE.i32 TL opcode too.
                let add = ((q >> 66) & 0x1ffff) | ((q & 7) << 17);
                assert_eq!(add, if store { 0x62dec } else { 0x60dec });
            } else if store {
                folded_stores += 1;
            } else {
                folded_loads += 1;
            }
            assert!(offset.is_multiple_of(4) && offset + 4 <= u128::from(bytes));
            let live = &mut initialized[offset as usize / 4];
            let slot = (q >> 115 & 7) as usize;
            assert!(slot < pending.len() && pending[slot].is_none());
            for &(other, dst) in pending.iter().flatten() {
                assert_ne!(other, offset, "outstanding access to the same TL word");
                assert_ne!(dst, Some(reg), "pending fill register reused");
                overlap = true;
            }
            pending[slot] = Some((offset, (!store).then_some(reg)));
            if store {
                assert_ne!(q & (1 << 100), 0);
                *live = true;
                stores += 1;
            } else {
                assert!(*live);
                loads += 1;
            }
        } else if q >> 118 & 31 != 0 {
            assert!(pending.iter().all(Option::is_none));
        }
        for (i, access) in pending.iter_mut().enumerate() {
            if q & (1 << (107 + i)) != 0 {
                *access = None;
            }
        }
    }
    assert!(overlap && pending.iter().all(Option::is_none));
    assert!(initialized.into_iter().all(|x| x));
    assert!(loads > 0 && stores > bytes / 4);
    // Most TL messages ride at the end of an ALU clause instead of a clause of their own.
    assert!(folded_loads > 0 && folded_stores > 0);
    assert!(folded_loads + folded_stores > (loads + stores) / 2);
    // Regression guard: embedded literals, r61..r63 fragment regs, and deeper
    // sinking keep pressure(96) well below the baseline 238 TL ops / 156 B TLS.
    assert!(
        loads + stores <= 204 && bytes <= 148,
        "unexpectedly high spill traffic: loads={loads} stores={stores} bytes={bytes}"
    );
}

#[test]
fn narrow_fragment_shaders_stay_narrow_and_keep_push_literal_peephole() {
    let mut vs = compile_general_shader(
        Stage::Vertex,
        "#version 300 es\nin vec2 pos; out vec2 uv; void main(){uv=pos;gl_Position=vec4(pos,0.,1.);}",
    )
    .unwrap();
    let mut fs = compile_general_shader(
        Stage::Fragment,
        "#version 300 es\nprecision highp float; in vec2 uv; uniform vec4 u; out vec4 c;\n\
         void main(){\n\
           vec2 a = uv * u.xy + vec2(0.125, 0.25);\n\
           vec2 b = uv * u.zw + vec2(0.375, 0.5);\n\
           c = vec4(a + b, a.x * 0.75 + b.y, 1.0);\n\
         }",
    )
    .unwrap();
    vs.enable_fast_opt();
    fs.enable_fast_opt();
    let p = link(&vs, &fs).unwrap();
    let cfg = p.fragment_config();
    assert!(!cfg.fs_wide_regs);
    assert_eq!(cfg.tls_per_thread, 0);
    assert!(p.fragment_tuples() <= 14);
}
