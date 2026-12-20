//! The direct compute frontend accepts arbitrary names, workgroup shapes,
//! component permutations, strides, neighbor offsets and uniform values.
use g31_bifrost::image::Grid;
use g31_compiler::glsl::{ComputeStage, VectorModule, compile_compute_stage};

const WRITE: &str = r#"#version 310 es
precision highp int;
precision highp float;
precision highp image2D;
layout(local_size_x=4,local_size_y=2) in;
uniform vec4 bias;
layout(binding=3,std430) writeonly buffer Samples { highp vec4 data[]; } samples;
void main(){
    uint x=gl_GlobalInvocationID.x;
    uint y=gl_GlobalInvocationID.y;
    float s=(float(y)+0.5)/6.0;
    samples.data[x+12u*y]=vec4(bias.yz,s*float(x),1.0);
}"#;
const READ: &str = r#"#version 320 es
layout(local_size_x=4,local_size_y=2) in;
layout(std430,binding=3) readonly buffer Samples { vec4 data[]; };
layout(binding=1,rgba8) uniform highp writeonly image2D target;
shared vec4 values[8];
void main(){
    uint x=gl_GlobalInvocationID.x; uint y=gl_GlobalInvocationID.y;
    uint lx=gl_LocalInvocationID.x; uint ly=gl_LocalInvocationID.y;
    uint index=ly*4u+lx;
    vec4 a=data[y*12u+x];
    values[index]=a;
    memoryBarrierShared(); barrier();
    vec4 reflected=values[index^3u];
    vec4 adjacent=data[((y+4u)%6u)*12u+(x+7u)%12u];
    vec4 color=0.5*a+reflected*0.25+adjacent*0.25;
    imageStore(target,ivec2(int(x),int(y)),vec4(clamp(color.bgr,0.0,1.0),1.0));
}"#;
fn compile(s: &str) -> Box<VectorModule<'_>> {
    let ComputeStage::Vector(m) = compile_compute_stage(s).unwrap() else {
        panic!("wrong compute path")
    };
    m
}
#[test]
fn producer_consumer_have_distinct_storage_contracts() {
    let first = compile(WRITE);
    let second = compile(READ);
    assert_eq!(
        (first.binding, first.instance, first.member),
        (3, Some("samples"), "data")
    );
    assert_eq!(
        (first.uniforms[0].width, first.kernel.input_words()),
        (4, 4)
    );
    assert!(!first.kernel.reads_storage());
    assert_eq!(second.image.unwrap().binding, 1);
    assert_eq!(second.kernel.shared_vectors(), 8);
    assert!(second.kernel.reads_storage() && second.kernel.writes_image());
    let grid = Grid::new([3, 3], [4, 2]).unwrap();
    for m in [first, second] {
        assert_eq!(m.local_size, [4, 2, 1]);
        assert_eq!(m.kernel.storage_bytes(grid).unwrap(), 12 * 6 * 16);
    }
}
#[test]
fn rejects_wrong_access_types_and_unproven_coordinates() {
    for src in [
        WRITE.replace("writeonly", "readonly"),
        WRITE.replace("bias.yz", "bias.wq"),
        WRITE.replace("12u", "12"),
        WRITE.replace("6.0", "0.0"),
        READ.replace("readonly", "writeonly"),
        READ.replace("barrier();", ""),
        READ.replace("3u", "3.0"),
        READ.replace("%6u", "%0u"),
        READ.replace("int(x)", "int(y)"),
        READ.replace("8];", "65];"),
        READ.replace("target,", "invalid,"),
        READ.replace("values[index]=a;", "values[index]=a.rgb;"),
    ] {
        assert!(
            compile_compute_stage(&src).is_err(),
            "compiled invalid source {src}"
        );
    }
    let bad = READ.replace("values[8]", "values[7]");
    assert!(
        compile(&bad)
            .kernel
            .storage_bytes(Grid::new([3, 3], [4, 2]).unwrap())
            .is_err()
    );
}
