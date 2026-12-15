//! Host-only costs for the complete tessellation program and immutable
//! launch plans. No timings include command execution or GPU allocation.
use super::*;
use g31_compiler::{
    geometry::Stage,
    glsl::{geometry, tessellation},
    tessellation::Pipeline,
};

const PATCHES: u32 = 17;
const SPACINGS: [(&str, u32); 3] = [
    ("equal_spacing", 4),
    ("fractional_even_spacing", 8),
    ("fractional_odd_spacing", 9),
];
const DOMAINS: [&str; 3] = ["triangles", "quads", "isolines"];

struct Source {
    control: String,
    evaluation: String,
    geometry: Option<String>,
    vertices: u32,
}

fn source(domain: &str, spacing: &str, level: u32, gs: bool) -> Source {
    let (vertices, qualifier, body) = match domain {
        "triangles" => (
            3,
            ",ccw",
            "gl_Position=gl_in[0].gl_Position*gl_TessCoord.x+
            gl_in[1].gl_Position*gl_TessCoord.y+gl_in[2].gl_Position*gl_TessCoord.z;",
        ),
        "quads" => (
            4,
            ",cw",
            "vec4 a=mix(gl_in[0].gl_Position,gl_in[1].gl_Position,gl_TessCoord.x);
            vec4 b=mix(gl_in[3].gl_Position,gl_in[2].gl_Position,gl_TessCoord.x);
            gl_Position=mix(a,b,gl_TessCoord.y);",
        ),
        "isolines" => (
            2,
            "",
            "gl_Position=mix(gl_in[0].gl_Position,gl_in[1].gl_Position,gl_TessCoord.x);",
        ),
        _ => unreachable!(),
    };
    let control = format!(
        "#version 320 es
        precision highp float;precision highp int;
        layout(vertices={vertices}) out;
        void main(){{
            gl_out[gl_InvocationID].gl_Position=gl_in[gl_InvocationID].gl_Position;
            if(gl_InvocationID==0){{
                gl_TessLevelOuter[0]={level}.0;gl_TessLevelOuter[1]={level}.0;
                gl_TessLevelOuter[2]={level}.0;gl_TessLevelOuter[3]={level}.0;
                gl_TessLevelInner[0]={level}.0;gl_TessLevelInner[1]={level}.0;
            }}
        }}"
    );
    let (declare, write) = if gs {
        ("", "")
    } else {
        ("out vec4 tint;", "tint=vec4(gl_TessCoord,1.0);")
    };
    let evaluation = format!(
        "#version 320 es
        precision highp float;precision highp int;
        layout({domain},{spacing}{qualifier}) in;
        {declare}
        void main(){{{body}{write}}}"
    );
    let geometry = gs.then(|| {
        let input = if domain == "isolines" {
            "lines"
        } else {
            "triangles"
        };
        format!(
            "#version 320 es
            precision highp float;precision highp int;
            layout({input}) in;layout(line_strip,max_vertices=2) out;
            out vec4 tint;
            void main(){{
                tint=vec4(float(gl_PrimitiveIDIn),0.,0.,1.);
                gl_Position=gl_in[0].gl_Position;EmitVertex();
                tint=vec4(0.,1.,0.,1.);
                gl_Position=gl_in[1].gl_Position;EmitVertex();
                EndPrimitive();
            }}"
        )
    });
    Source {
        control,
        evaluation,
        geometry,
        vertices,
    }
}
impl Source {
    fn build(&self, patches: u32) -> Result<Pipeline> {
        let control = tessellation::control(&self.control)?;
        let evaluation = tessellation::evaluation(&self.evaluation)?;
        let gs = self
            .geometry
            .as_deref()
            .map(geometry::compile)
            .transpose()?;
        Ok(Pipeline::new(
            &control,
            &evaluation,
            gs.as_ref(),
            self.vertices,
            patches,
        )?)
    }
}

fn equivalent(
    reference: &Pipeline,
    candidate: &Pipeline,
    expected: &[Stage<'_>],
    actual: &[Stage<'_>],
) -> bool {
    reference.arenas().eq(candidate.arenas())
        && reference.patches() == candidate.patches()
        && reference.slots() == candidate.slots()
        && reference.segments() == candidate.segments()
        && reference.output_vertices() == candidate.output_vertices()
        && reference.has_geometry() == candidate.has_geometry()
        && expected.len() == actual.len()
        && expected.iter().zip(actual).all(|(a, b)| {
            let (x, y) = (a.kernel, b.kernel);
            a.input == b.input
                && a.output == b.output
                && a.groups == b.groups
                && a.uniforms
                    .iter()
                    .map(|v| v.to_bits())
                    .eq(b.uniforms.iter().map(|v| v.to_bits()))
                && x.code() == y.code()
                && x.local() == y.local()
                && x.groups_per_record() == y.groups_per_record()
                && x.input_stride() == y.input_stride()
                && x.output_stride() == y.output_stride()
                && x.uniform_words() == y.uniform_words()
                && x.push_words() == y.push_words()
                && x.gathers_words() == y.gathers_words()
                && x.gathers_records() == y.gathers_records()
                && x.tls_per_thread() == y.tls_per_thread()
                && x.uses_counter() == y.uses_counter()
        })
}

fn case(domain: &str, spacing: &str, level: u32, gs: bool, iterations: usize) -> Result<Value> {
    let src = source(domain, spacing, level, gs);
    let seed = src.build(1)?;
    let reference = src.build(PATCHES)?;
    let expected = reference.stages(0, PATCHES)?;
    let resized = seed.resized(PATCHES)?;
    ensure!(
        equivalent(
            &reference,
            &resized,
            &expected,
            &resized.stages(0, PATCHES)?
        ),
        "resized tessellation pipeline changed its launch plan"
    );
    let eval = &expected[1];
    let arena_bytes: u64 = reference.arenas().map(|(_, bytes)| u64::from(bytes)).sum();
    let mut compile_ns = Vec::with_capacity(iterations);
    let mut resize_ns = Vec::with_capacity(iterations);
    let mut stage_ns = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        // User sources are compiled from scratch. Internal scan/compact
        // programs use the normal shared cache in both construction paths.
        let start = Instant::now();
        let fresh = black_box(src.build(black_box(PATCHES))?);
        compile_ns.push(start.elapsed().as_nanos() as f64);
        let start = Instant::now();
        let resized = black_box(seed.resized(black_box(PATCHES))?);
        resize_ns.push(start.elapsed().as_nanos() as f64);
        let start = Instant::now();
        let stages = black_box(resized.stages(0, PATCHES)?);
        stage_ns.push(start.elapsed().as_nanos() as f64);
        // Byte comparisons and metadata checks are outside all timers.
        ensure!(
            equivalent(&reference, &fresh, &expected, &fresh.stages(0, PATCHES)?)
                && equivalent(&reference, &resized, &expected, &stages),
            "tessellation shader or launch plan changed for {domain} {spacing} gs={gs}"
        );
    }
    Ok(json!({
        "domain":domain,"spacing":spacing,"geometry":gs,"level_limit":level,
        "patches":PATCHES,"input_vertices":src.vertices,"slots_per_patch":reference.slots(),
        "total_slots":PATCHES*reference.slots(),"segments":reference.segments(),
        "grouped":eval.kernel.groups_per_record()>1,
        "groups_per_record":eval.kernel.groups_per_record(),"tes_groups":eval.groups,
        "tes_local_size":eval.kernel.local(),"compute_jobs":expected.len(),"arena_bytes":arena_bytes,
        "tcs_code_bytes":expected[0].kernel.code().len(),"tes_code_bytes":eval.kernel.code().len(),
        "compile_new_ns":distribution(&compile_ns)?,
        "resized_ns":distribution(&resize_ns)?,"stages_ns":distribution(&stage_ns)?
    }))
}

pub(super) fn measure(iterations: usize) -> Result<Vec<Value>> {
    ensure!(iterations != 0, "missing tessellation samples");
    let mut rows = Vec::with_capacity(18);
    for domain in DOMAINS {
        for (spacing, level) in SPACINGS {
            for gs in [false, true] {
                rows.push(case(domain, spacing, level, gs, iterations)?);
            }
        }
    }
    Ok(rows)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_and_resized_plans_match_on_all_domains_with_untrimmed_samples() {
        assert!(measure(0).is_err());
        let samples = 2;
        let rows = measure(samples).unwrap();
        assert_eq!(rows.len(), 18);
        for (i, row) in rows.iter().enumerate() {
            let domain = DOMAINS[i / 6];
            let (spacing, level) = SPACINGS[(i / 2) % 3];
            let gs = i % 2 != 0;
            assert_eq!(row["domain"], domain);
            assert_eq!(row["spacing"], spacing);
            assert_eq!(row["geometry"], gs);
            let expected = [[24, 128, 128], [32, 128, 256], [16, 64, 128]][i / 6][(i / 2) % 3];
            assert_eq!(row["slots_per_patch"], expected);
            assert_eq!(row["total_slots"], PATCHES * expected);
            assert_eq!(row["level_limit"], level);
            assert_eq!(row["grouped"], expected > 64);
            assert_eq!(row["groups_per_record"], expected.div_ceil(64));
            assert_eq!(row["tes_groups"], PATCHES * expected.div_ceil(64));
            assert_eq!(row["tes_local_size"], expected.min(64));
            let vertices = [3, 4, 2][i / 6];
            let width = if domain == "isolines" { 2 } else { 3 };
            let n = PATCHES * expected;
            let rounds = n.next_power_of_two().ilog2();
            assert_eq!(row["segments"], n);
            assert_eq!(row["input_vertices"], vertices);
            assert_eq!(
                row["compute_jobs"],
                if gs { 8 + 2 * rounds } else { 5 + rounds }
            );
            // 16B position + 48B control row per input. Each segment
            // carries two copies of its payload and four scan/header rows.
            // A downstream GS adds the ranked row and its two-vertex list.
            let bytes =
                64 * vertices * PATCHES + n * (64 + 96 * width + if gs { 272 } else { 0 }) + 32;
            assert_eq!(row["arena_bytes"], bytes);
            for key in ["compile_new_ns", "resized_ns", "stages_ns"] {
                let raw = row[key]["raw_ns"].as_array().unwrap();
                assert_eq!(raw.len(), samples);
                let worst = row[key]["worst_index"].as_u64().unwrap() as usize;
                assert_eq!(row[key]["worst"], raw[worst]);
                assert!(raw.iter().all(|v| v.as_f64().unwrap() >= 0.));
            }
        }
    }

    #[test]
    fn launch_comparison_detects_layout_uniform_and_extent_changes() {
        let source = source("quads", "fractional_even_spacing", 8, true);
        let seed = source.build(1).unwrap();
        let cold = source.build(PATCHES).unwrap();
        let cached = seed.resized(PATCHES).unwrap();
        let stages = cold.stages(0, PATCHES).unwrap();
        let mut other = cached.stages(0, PATCHES).unwrap();
        assert!(equivalent(&cold, &cached, &stages, &other));
        other[0].uniforms[0] += 1.;
        assert!(!equivalent(&cold, &cached, &stages, &other));
        other[0].uniforms[0] -= 1.;
        other[1].input.bytes -= 16;
        assert!(!equivalent(&cold, &cached, &stages, &other));
        assert!(!equivalent(
            &cold,
            &seed,
            &stages,
            &seed.stages(0, 1).unwrap()
        ));
    }
}
