use g31_compiler::graphics::link_spirv_general;
use std::collections::HashMap;

fn parse_spv_rs(src: &str) -> HashMap<String, Vec<u32>> {
    let mut map = HashMap::new();
    let mut rest = src;
    while let Some(pos) = rest.find("pub const ") {
        rest = &rest[pos + "pub const ".len()..];
        let Some(colon) = rest.find(':') else { break };
        let name = rest[..colon].trim().to_string();
        let Some(lb) = rest.find('[') else { break };
        rest = &rest[lb + 1..];
        let Some(lb2) = rest.find('[') else { break };
        rest = &rest[lb2 + 1..];
        let Some(rb) = rest.find("];") else { break };
        let body = &rest[..rb];
        let mut words = Vec::new();
        for tok in body.split(|c: char| !c.is_ascii_hexdigit() && c != 'x' && c != 'X') {
            if let Some(hex) = tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X"))
                && let Ok(v) = u32::from_str_radix(hex, 16)
            {
                words.push(v);
            }
        }
        map.insert(name, words);
        rest = &rest[rb + 2..];
    }
    map
}

#[test]
fn wave9_link_all_gpu_bench_spirv_pairs() {
    let Ok(path) = std::env::var("G31_TEST_VK_SPV") else {
        return;
    };
    let src = std::fs::read_to_string(&path).expect("read G31_TEST_VK_SPV");
    let mods = parse_spv_rs(&src);
    let pairs = [
        ("QUAD_VERT", "CHAIN_FRAG"),
        ("SOLID_2D_VERT", "SOLID_FRAG"),
        ("QUAD_VERT", "BASIC_FILL_FRAG"),
        ("QUAD_VERT", "BASIC_ALU_FRAG"),
        ("ROCK_VERT", "BASIC_ROCK_FRAG"),
        ("QUAD_VERT", "BASIC_TEX_FRAG"),
        ("GROUND_VERT", "BASIC_GROUND_FRAG"),
        ("QUAD_VERT", "G1_TRANS_FRAG"),
        ("QUAD_VERT", "G1_SPECIAL_FRAG"),
        ("QUAD_VERT", "G2_BRANCH_FRAG"),
        ("QUAD_VERT", "G2_LOOP_FRAG"),
        ("QUAD_VERT", "G3_FUNC_FRAG"),
        ("QUAD_VERT", "G3_TERNARY_FRAG"),
        ("G4_INT_VERT", "G4_INT_FRAG"),
        ("QUAD_VERT", "G4_BITWISE_FRAG"),
        ("G5_UBO_VERT", "G5_UBO_FRAG"),
        ("G5_SKIN_VERT", "G5_SKIN_FRAG"),
        ("QUAD_VERT", "G6_MULTI_FRAG"),
        ("QUAD_VERT", "G6_FORMATS_FRAG"),
        ("QUAD_VERT", "G6_MIPMAP_FRAG"),
        ("QUAD_VERT", "G7_DISCARD_FRAG"),
        ("QUAD_VERT", "G7_DERIV_FRAG"),
        ("QUAD_VERT", "G8_MRT_WRITE_FRAG"),
        ("QUAD_VERT", "G8_MRT_RESOLVE_FRAG"),
        ("QUAD_VERT", "G8_KEEP_BASE_FRAG"),
        ("G9_INST_VERT", "G9_INST_FRAG"),
    ];
    let mut fails = 0;
    for (vn, fnm) in pairs {
        let vs = mods.get(vn).unwrap_or_else(|| panic!("missing {vn}"));
        let fs = mods.get(fnm).unwrap_or_else(|| panic!("missing {fnm}"));
        match link_spirv_general(vs, "main", fs, "main") {
            Ok(sp) => {
                let p = &sp.program;
                println!(
                    "  OK   {vn:14} + {fnm:18} code={:5}B ft={:3} uw={:4} copies={} smp={} in={} out={:#x} aff={}",
                    p.code().len(),
                    p.fragment_tuples(),
                    p.uniform_words(),
                    sp.uniform_copies.len(),
                    sp.samplers.len(),
                    sp.inputs.len(),
                    p.output_mask(),
                    p.affine_pos2d().is_some(),
                );
            }
            Err(e) => {
                println!("  FAIL {vn:14} + {fnm:18}: {e:?}");
                fails += 1;
            }
        }
    }
    assert_eq!(fails, 0, "{fails} SPIR-V pairs failed to link");
}
