//! CPU cost and output footprint of the v7 polygon clip kernel.
use super::*;
use g31_compiler::polygon::{Layout, compile};

pub(super) fn measure(iterations: usize) -> Result<Vec<Value>> {
    let mut cases = Vec::new();
    for clip_mask in [0, 1, 0x95, 0xff] {
        for points in [false, true] {
            for varyings in [0, 2] {
                let layout = Layout {
                    points,
                    varyings,
                    point_size: varyings != 0,
                    clip_mask,
                    flat_mask: 0,
                };
                let build = || compile(black_box(layout));
                let reference = build()?;
                let mut times = Vec::with_capacity(iterations);
                for _ in 0..iterations {
                    let now = Instant::now();
                    let kernel = build()?;
                    times.push(now.elapsed().as_nanos() as f64);
                    ensure!(
                        kernel.code() == reference.code()
                            && kernel.tls_per_thread() == reference.tls_per_thread(),
                        "unstable polygon kernel"
                    );
                }
                cases.push(json!({
                    "mode":if points {"point"} else {"line"},
                    "user_planes":clip_mask.count_ones(),
                    "varyings":varyings, "point_size":layout.point_size,
                    "slots":reference.local(),
                    "code_bytes":reference.code().len(), "tls_bytes_per_thread":reference.tls_per_thread(),
                    "input_bytes_per_triangle":reference.input_stride(),
                    "output_bytes_per_triangle":reference.output_stride()*reference.local(),
                    "compile_ns":distribution(&times)?
                }));
            }
        }
    }
    Ok(cases)
}

#[test]
fn footprint_includes_generated_edges_and_packed_user_planes() {
    let cases = measure(2).unwrap();
    assert_eq!(cases.len(), 16);
    for case in cases {
        let n = case["user_planes"].as_u64().unwrap();
        let endpoints = if case["mode"] == "point" { 1 } else { 2 };
        let stride = if case["point_size"] == true { 64 } else { 16 };
        assert_eq!(case["slots"], 9 + n);
        assert_eq!(
            case["input_bytes_per_triangle"],
            3 * (stride + 16 * n.div_ceil(4))
        );
        assert_eq!(
            case["output_bytes_per_triangle"],
            (9 + n) * stride * endpoints
        );
        assert_eq!(case["compile_ns"]["raw_ns"].as_array().unwrap().len(), 2);
    }
}
