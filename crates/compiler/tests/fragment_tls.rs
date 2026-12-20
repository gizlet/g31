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
    let mut stores = 0;
    let mut loads = 0;
    let fs = &p.code()[p.fragment_entry()..p.fragment_end()];
    for words in fs.as_chunks::<16>().0.windows(2) {
        let q = u128::from_le_bytes(words[0]);
        // Only format 0 carries a clause header. A successor wait in this
        // header retires slots *after* this clause has issued its message.
        if !matches!(q & 0xf8, 0x08 | 0x28 | 0x48) {
            continue;
        }
        let add = ((q >> 66) & 0x1ffff) | ((q & 7) << 17);
        if q & 0xf8 == 8 && matches!(add, 0x60dec | 0x62dec) {
            // V7 one-tuple message, EC0 low nibble in FAU, upper 60 bits in format 12.
            let ec = u128::from_le_bytes(words[1]);
            assert_eq!(ec & 255, 0x70);
            assert_eq!((q >> 12) & 15, 4);
            let offset = ((ec >> 8 & ((1 << 60) - 1)) << 4) | (q >> 8 & 15);
            assert!(offset.is_multiple_of(4) && offset + 4 <= u128::from(bytes));
            let live = &mut initialized[offset as usize / 4];
            let slot = (q >> 115 & 7) as usize;
            let reg = q >> 101 & 63;
            assert!(slot < pending.len() && pending[slot].is_none());
            for &(other, dst) in pending.iter().flatten() {
                assert_ne!(other, offset, "outstanding access to the same TL word");
                assert_ne!(dst, Some(reg), "pending fill register reused");
                overlap = true;
            }
            pending[slot] = Some((offset, (add == 0x60dec).then_some(reg)));
            if add == 0x62dec {
                assert_eq!(q >> 118 & 31, 6);
                assert_ne!(q & (1 << 100), 0);
                *live = true;
                stores += 1;
            } else {
                assert_eq!(q >> 118 & 31, 5);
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
}
