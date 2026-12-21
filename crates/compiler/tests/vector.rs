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

// A full-grid image store publishes a fresh plane without seeding it from
// the old one. That is only correct if every invocation stores exactly its
// own global XY texel, unconditionally. Every way to skip or displace a
// texel must fail to link, so no partial store can reach that path.
#[test]
fn conditional_or_displaced_image_stores_never_compile() {
    let store = "imageStore(target,ivec2(int(x),int(y)),vec4(clamp(color.bgr,0.0,1.0),1.0));";
    assert!(READ.contains(store));
    let m = compile(READ);
    assert!(m.kernel.writes_image());
    for replacement in [
        // Only even x: a branch around the store.
        format!("if((x&1u)==0u){{{store}}}"),
        format!("if(x>3u) return; {store}"),
        format!("{store} return;"),
        // Computed or swapped coordinates.
        store.replace("int(x)", "int(x^1u)"),
        store.replace("int(x)", "int(x*2u)"),
        store.replace("int(x)", "int(x)+1"),
        store.replace("int(x),int(y)", "int(y),int(x)"),
        store.replace("ivec2(int(x),int(y))", "ivec2(int(lx),int(ly))"),
        // A second or a non-terminal store.
        format!("{store}{store}"),
        format!("{store} values[index]=a;"),
    ] {
        let src = READ.replace(store, &replacement);
        assert!(
            compile_compute_stage(&src).is_err(),
            "compiled a store that may skip or displace a texel: {replacement}"
        );
    }
    // The same invariants hold for any frontend: the kernel itself accepts
    // one image store only as its final effect, and it carries no coordinate.
    use g31_bifrost::vector::{Kernel, Op::*, Space::*};
    let image = [X, Y, Add(0, 1), Load(Storage, 2, 0)];
    let ok = [&image[..], &[Image([3; 4])]].concat();
    assert!(Kernel::new([1, 1], 0, &ok).unwrap().writes_image());
    for bad in [
        [&image[..], &[Image([3; 4]), Image([3; 4])]].concat(),
        [&image[..], &[Image([3; 4]), Store(Storage, 2, [3; 4])]].concat(),
    ] {
        assert!(Kernel::new([1, 1], 0, &bad).is_err());
    }
}

const ROWS: &[u8] = include_bytes!("shaders/vector/rows.spv");
const EXCHANGE: &[u8] = include_bytes!("shaders/vector/exchange.spv");
#[test]
fn spirv_entry_calls_preserve_bindings_local_values_and_shared_clears() {
    use g31_compiler::spirv::vector::compile;
    let rows = compile(ROWS, "main", &[]).unwrap();
    let exchange = compile(EXCHANGE, "main", &[]).unwrap();
    assert_eq!(
        (rows.storage, rows.uniform, rows.image),
        ([0, 3], Some([1, 2]), None)
    );
    assert_eq!(
        (exchange.storage, exchange.uniform, exchange.image),
        ([0, 3], None, Some([0, 5]))
    );
    assert_eq!(rows.kernel.input_words(), 4);
    assert_eq!(exchange.kernel.shared_vectors(), 8);
    let grid = Grid::new([3, 3], [4, 2]).unwrap();
    for kernel in [rows.kernel, exchange.kernel] {
        assert_eq!(kernel.local(), [4, 2]);
        assert_eq!(kernel.storage_bytes(grid).unwrap(), 12 * 6 * 16);
    }
}

fn mutate(bytes: &[u8], op: u16, mut f: impl FnMut(&mut [u32]) -> bool) -> Vec<u8> {
    let mut words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    let mut i = 5;
    while i < words.len() {
        let n = (words[i] >> 16) as usize;
        if words[i] as u16 == op && f(&mut words[i + 1..i + n]) {
            return words.into_iter().flat_map(u32::to_le_bytes).collect();
        }
        i += n;
    }
    panic!("missing instruction {op}")
}
#[test]
fn spirv_rejects_stale_layouts_invalid_barriers_and_unsupported_control_flow() {
    use g31_compiler::spirv::vector::compile;
    for source in [ROWS, EXCHANGE] {
        assert!(compile(source, "entry", &[]).is_err());
        assert!(compile(source, "main", &[(1, 2)]).is_err());
        for n in (0..source.len()).step_by(4) {
            assert!(compile(&source[..n], "main", &[]).is_err());
        }
    }
    for code in [
        mutate(ROWS, 16, |a| {
            a[2] = 65;
            true
        }),
        mutate(ROWS, 72, |a| {
            a[3] = 4;
            true
        }),
        mutate(ROWS, 71, |a| {
            if a[1] != 6 {
                return false;
            }
            a[2] = 4;
            true
        }),
        mutate(ROWS, 57, |a| {
            a[2] = a[1];
            true
        }),
        mutate(EXCHANGE, 25, |a| {
            a[7] = 1;
            true
        }),
        mutate(EXCHANGE, 224, |a| {
            a[2] = a[1];
            true
        }),
        mutate(EXCHANGE, 250, |a| {
            a[1] = a[2];
            true
        }),
        mutate(EXCHANGE, 79, |a| {
            a[4] = u32::MAX;
            true
        }),
        mutate(EXCHANGE, 99, |a| {
            a[0] = a[2];
            true
        }),
        mutate(EXCHANGE, 65, |a| {
            a[2] = u32::MAX;
            true
        }),
    ] {
        assert!(compile(&code, "main", &[]).is_err());
    }
}
