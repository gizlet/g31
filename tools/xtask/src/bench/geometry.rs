//! Measure the public geometry workload. Compilation, repeated launch
//! planning, peak arena requirements and GPU execution are distinct costs.
use super::*;
use g31_compiler::{geometry::Pipeline, glsl::geometry::compile};
const APP: &str = include_str!("../../../../crates/egl/tests/geometry.c");

fn source(es: bool, output: &str) -> Result<String> {
    let multiple = es && output == "point";
    let mut text = String::from(if es {
        "#version 320 es\nprecision highp float;\n"
    } else {
        "#version 330 core\n"
    });
    for name in [
        format!("{output}_layout").as_str(),
        if multiple { "multiple" } else { "" },
        if es { "counter_block" } else { "" },
        "entry",
        if es { "count_call" } else { "" },
        if multiple {
            "multi_lane"
        } else {
            "single_lane"
        },
        &format!("{output}_body"),
    ]
    .into_iter()
    .filter(|s| !s.is_empty())
    {
        let marker = format!("static const char {name}[] =");
        let body = APP
            .split_once(&marker)
            .context("missing geometry fixture field")?
            .1
            .split_once("\";")
            .context("unterminated geometry fixture string")?
            .0;
        for line in body.lines() {
            text.push_str(&line.trim().trim_matches('"').replace("\\n", "\n"));
        }
    }
    Ok(text)
}

pub(super) fn measure(iterations: usize) -> Result<Vec<Value>> {
    let mut rows = Vec::new();
    for es in [false, true] {
        for output in ["point", "line", "triangle"] {
            let text = source(es, output)?;
            let shader = compile(&text)?;
            let mut build = Vec::with_capacity(iterations);
            for _ in 0..iterations {
                let start = Instant::now();
                let compiled = compile(black_box(&text))?;
                build.push(start.elapsed().as_nanos() as f64);
                ensure!(
                    compiled.kernel.code() == shader.kernel.code(),
                    "non-deterministic geometry shader"
                );
            }
            let mut grids = Vec::new();
            for n in [1, 257, 16384] {
                let plan = Pipeline::new(&shader, n)?;
                let stages = plan.stages(0, n)?;
                let arena: u64 = plan.arenas().map(|(_, size)| u64::from(size)).sum();
                let mut runs = Vec::with_capacity(iterations);
                for i in 0..iterations {
                    let start = Instant::now();
                    let next = Pipeline::new(black_box(&shader), n)?;
                    let jobs = black_box(next.stages(i as u32, n)?);
                    runs.push(start.elapsed().as_nanos() as f64);
                    ensure!(
                        jobs.len() == stages.len()
                            && jobs.iter().zip(&stages).all(|(j, k)| j.kernel.code()
                                == k.kernel.code()
                                && j.input == k.input
                                && j.output == k.output
                                && j.groups == k.groups),
                        "immutable GS plan changed between launches"
                    );
                }
                ensure!(
                    stages.iter().filter(|s| s.kernel.uses_counter()).count() == usize::from(es),
                    "counter must be confined to the geometry stage"
                );
                grids.push(json!({"input_primitives":n,"invocations":plan.segments(),
                    "compute_jobs":stages.len(),"scan_passes":stages.len()-4,
                    "arena_bytes":arena,"cached_plan_ns":distribution(&runs)?}));
            }
            rows.push(json!({"es":es,"output":output,"max_vertices":shader.max_vertices,
                "code_bytes":shader.kernel.code().len(),"tls_bytes_per_thread":shader.kernel.tls_per_thread(),
                "compile_ns":distribution(&build)?,"grids":grids}));
        }
    }
    Ok(rows)
}
#[test]
fn geometry_costs_include_all_six_stages_and_scan_extents() {
    let rows = measure(2).unwrap();
    assert_eq!(rows.len(), 6);
    for row in rows {
        let double = row["es"] == true && row["output"] == "point";
        assert_eq!(row["compile_ns"]["raw_ns"].as_array().unwrap().len(), 2);
        let large = &row["grids"][2];
        assert_eq!(large["invocations"], if double { 32768 } else { 16384 });
        assert_eq!(large["scan_passes"], if double { 15 } else { 14 });
        assert_eq!(
            large["cached_plan_ns"]["raw_ns"].as_array().unwrap().len(),
            2
        );
    }
}
