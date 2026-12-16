use super::{Program, Stage, compile_shader, model};
use g31_compiler::glsl::{geometry, tessellation};
use g31_compiler::graphics::{link_evaluation, link_geometry};
const GEOMETRY: &str = "layout(triangles) in;
    layout(triangle_strip,max_vertices=3) out;
    out vec4 tint;
    void main(){
      for(int i=0;i<3;++i){
        gl_Position=gl_in[i].gl_Position;
        tint=vec4(float(gl_PrimitiveIDIn)*0.03125,0.5,0.0,1.0);
        EmitVertex();
      }
      EndPrimitive();
    }";
const EVALUATION: &str = "layout(triangles,equal_spacing,ccw) in;
out vec4 tint;
void main(){
    gl_Position=gl_TessCoord.x*gl_in[0].gl_Position
       + gl_TessCoord.y*gl_in[1].gl_Position
       + gl_TessCoord.z*gl_in[2].gl_Position;
    tint=vec4(float(gl_PrimitiveID),gl_TessLevelOuter[0],gl_TessLevelInner[0],gl_TessCoord.z);
}";

fn link(
    header: &str,
    vs: &str,
    fs: &str,
    patch: bool,
    names: &[&str],
) -> Result<(Program, Program), g31_compiler::glsl::Diagnostic> {
    let vs = format!("{header}{vs}");
    let fs = format!("{header}{fs}");
    let v = compile_shader(Stage::Vertex, &vs)?;
    let f = compile_shader(Stage::Fragment, &fs)?;
    if patch {
        let evaluation = tessellation::evaluation(&format!("{header}{EVALUATION}"))?;
        link_evaluation(&v, &evaluation, &f, &[], names, true)
    } else {
        let gs = geometry::compile(&format!("{header}{GEOMETRY}"))?;
        link_geometry(&v, &gs, &f, &[], names, true)
    }
}

const GL: &str = "#version 330 core\n";
const ES: &str = "#version 320 es\nprecision highp float;\n";

#[test]
fn generated_feedback_uses_the_vertex_default_uniform_bank() {
    let (raw, api) = link(
        GL,
        "in vec4 p; uniform vec4 offset;void main(){gl_Position=p+offset;}",
        "in vec4 tint;out vec4 color;void main(){color=tint;}",
        false,
        &["gl_Position", "tint"],
    )
    .unwrap();
    let inputs = [1., 2., 3., 4.];
    assert_eq!(raw.uniform_words(), 4);
    assert_eq!(api.uniform_words(), 4);
    assert!(api.uses_uniform(Stage::Vertex, 0));
    assert!(!api.uses_uniform(Stage::Fragment, 0));
    let push = raw.feedback().unwrap().push(&inputs).unwrap();
    assert_eq!(
        model(raw.code(), &push, [0.25, 0.5, 1., 2.])[0],
        Some([1.25, 2.5, 4., 6.])
    );
    api.feedback().unwrap().push(&inputs).unwrap();
    assert!(api.feedback().unwrap().push(&[]).is_err());
}

#[test]
fn original_stages_share_one_packed_snapshot_before_and_after_expansion() {
    for (version, patch) in [(GL, false), (ES, false), (ES, true)] {
        for capture in [false, true] {
            let vs="layout(location=3) in vec4 p;
              uniform vec4 offset; uniform float scale;
              layout(std140,row_major) uniform Common {mat2 frame; vec4 tint[2];} original;
              layout(std140) uniform VertexOnly {vec4 adjust;} vertex;
              void main(){gl_Position=vec4(original.frame*p.xy,p.zw)*scale+offset+original.tint[1]+vertex.adjust;}";
            let fs = "in vec4 tint;out vec4 color;uniform vec4 bias;uniform float scale;
              layout(std140) uniform FragmentOnly {vec4 adjust;} fragment;
              layout(std140,row_major) uniform Common {mat2 frame; vec4 tint[2];} sharedBlock;
              void main(){color=tint*scale+sharedBlock.tint[1]+fragment.adjust+bias;}";
            let names = if capture {
                &["gl_Position", "tint"][..]
            } else {
                &[]
            };
            let (raw, api) = link(version, vs, fs, patch, names).unwrap();
            let poly = api.polygon().unwrap();
            for program in [&raw, &api, poly.capture(), poly.raster()] {
                assert_eq!(program.uniform_words(), 25);
                assert_eq!(program.blocks(), api.blocks());
                assert_eq!(program.uniforms(), api.uniforms());
            }
            assert_eq!(api.attribute_locations()[0], Some(3));
            assert_eq!(
                api.uniforms()
                    .iter()
                    .map(|u| (u.name.as_str(), u.word))
                    .collect::<Vec<_>>(),
                [("offset", 0), ("scale", 4), ("bias", 5)]
            );
            for i in 0..3 {
                assert_eq!(api.uses_uniform(Stage::Vertex, i), i != 2);
                assert_eq!(api.uses_uniform(Stage::Fragment, i), i != 0);
            }
            assert_eq!(
                api.blocks()
                    .blocks
                    .iter()
                    .map(|b| (b.name.as_str(), b.vertex, b.fragment))
                    .collect::<Vec<_>>(),
                [
                    ("Common", true, true),
                    ("VertexOnly", true, false),
                    ("FragmentOnly", false, true)
                ]
            );
            let mut common = [f32::NAN; 16];
            common[0..2].copy_from_slice(&[1., 2.]);
            common[4..6].copy_from_slice(&[-2., 1.]);
            common[12..16].copy_from_slice(&[0.125, 0., 0., 0.]);
            let blocks = [&common[..], &[0., 0.25, 0., 0.], &[0., 0., 0.25, 0.]];
            let mut values = vec![0., 0., 0.125, 0., 0.5, 0., 0.25, 0., 0.5];
            values.extend(
                api.blocks()
                    .words
                    .iter()
                    .map(|w| blocks[w.block][w.offset as usize / 4]),
            );
            let inputs = &values[..raw.uniform_words()];
            let vs_push = raw.feedback().unwrap().push(inputs).unwrap();
            let fs_push = poly
                .raster()
                .push(Stage::Fragment, [32; 2], &values)
                .unwrap();
            assert_eq!(
                api.push(Stage::Fragment, [32; 2], &values).unwrap(),
                fs_push
            );
            if capture {
                api.feedback().unwrap().push(&values).unwrap();
            }
            poly.capture().feedback().unwrap().push(&values).unwrap();
            assert!(
                raw.feedback()
                    .unwrap()
                    .push(&inputs[..inputs.len() - 1])
                    .is_err()
            );
            // Both stages consume immutable materialized words, including the
            // same shared-block data even after the source values change.
            values.fill(f32::NAN);
            let position = model(raw.code(), &vs_push, [0.5, 0.25, 0.25, 2.])[0];
            assert_eq!(position, Some([0.625, -0.125, 0.25, 1.]));
            let code = &poly.raster().code()[poly.raster().fragment_entry()..];
            assert_eq!(
                model(code, &fs_push, [0.25, 0.5, 0.75, 1.])[0],
                Some([0.25, 0.5, 0.625, 1.])
            );
        }
    }
}

#[test]
fn generated_link_checks_original_declarations_including_inactive_members() {
    let vs = "in vec4 p; uniform float scale;
        layout(std140) uniform B {mat4 frame;vec4 value;};
        void main(){gl_Position=p;}";
    for fs in [
        "uniform vec2 scale;",
        "uniform float value;",
        "layout(std140) uniform B {mat4 frame;ivec4 value;};",
        "layout(std140,row_major) uniform B {mat4 frame;vec4 value;};",
        "layout(std140) uniform B {mat4 frame;vec4 value;} obj;",
    ] {
        let f = format!("{fs} in vec4 tint;out vec4 color;void main(){{color=tint;}}");
        for patch in [false, true] {
            assert!(link(ES, vs, &f, patch, &[]).is_err(), "{fs}");
        }
    }
    let f = "in vec4 tint;out vec4 color;void main(){color=tint;}";
    let clipped = vs.replace(
        "gl_Position=p;",
        "gl_Position=p;gl_ClipDistance[0]=scale*value.x;",
    );
    let (raw, api) = link(GL, &clipped, f, false, &[]).unwrap();
    assert_eq!((raw.uniform_words(), api.uniform_words()), (0, 0));
    assert!(!api.blocks().blocks[0].vertex);
    assert!(link(GL, &clipped, f, false, &["gl_ClipDistance[0]"]).is_err());
}

#[test]
fn fragment_only_and_maximum_vertex_push_banks_leave_passthrough_fau_unchanged() {
    let fs = "in vec4 tint;out vec4 c;uniform vec4 bias;
        layout(std140) uniform Paint {vec4 multiplier;};
        void main(){c=tint*multiplier+bias;}";
    let vs = "in vec4 p;void main(){gl_Position=p;}";
    let (raw, api) = link(GL, vs, fs, false, &[]).unwrap();
    assert_eq!((raw.uniform_words(), api.uniform_words()), (8, 8));
    let v = raw.feedback().unwrap().push(&[1.; 8]).unwrap();
    assert_eq!(model(raw.code(), &v, [1.; 4])[0], Some([1.; 4]));
    let small = api.push(Stage::Vertex, [32; 2], &[1.; 8]).unwrap();
    let sum = (0..14)
        .map(|i| format!("x[{i}]"))
        .collect::<Vec<_>>()
        .join("+");
    let vs = format!(
        "in vec4 p; layout(std140) uniform Inputs {{vec4 x[14];vec2 tail;}};
        void main(){{gl_Position=p+{sum}+vec4(tail,tail);}}"
    );
    let (raw, api) = link(GL, &vs, fs, false, &["tint"]).unwrap();
    let values = vec![1.; 66];
    let vp = raw.feedback().unwrap().push(&values).unwrap();
    assert_eq!(vp.len(), 64);
    assert_eq!(model(raw.code(), &vp, [1.; 4])[0], Some([16.; 4]));
    assert_eq!(api.push(Stage::Vertex, [32; 2], &values).unwrap(), small);
    assert_eq!(api.uniform_words(), 66);
}
