use super::*;
use g31_compiler::graphics::SamplerKind;
use g31_linux::Layers;

fn sample(kind: SamplerKind) -> Sample {
    current(|c| {
        c.textures
            .capture_kind(0, kind, TexelClass::Float)
            .map(Some)
    })
    .unwrap()
}

fn layer(s: &Sample, index: usize) -> &[u8] {
    let Source::Owned(p) = &s.stack.as_ref().unwrap().images[index].source else {
        panic!()
    };
    &p.bytes
}

#[test]
fn volume_capture_preserves_slice_stride_and_copy_on_write() {
    let _session = Session::open();
    let mut names = [0; 2];
    // SAFETY: two writable names.
    unsafe { generate(2, names.as_mut_ptr()) };
    bind(TEXTURE_2D_ARRAY, names[0]);
    bind(TEXTURE_3D, names[1]);
    assert_eq!(current(|c| integer(c, 0x806a)), names[1] as i32);
    assert_eq!(current(|c| integer(c, 0x8c1d)), names[0] as i32);
    param(TEXTURE_3D, MIN_FILTER, LINEAR);
    param(TEXTURE_3D, parameter::WRAP_R, MIRRORED);
    pixel_store(0x806d, 1);
    pixel_store(0x806e, 3);
    let bytes: Vec<_> = (0..17u8).flat_map(|z| [z; 24]).collect();
    // SAFETY: each 2x2 RGBA8 slice has three rows of storage and slice zero is skipped.
    unsafe {
        layers::image(
            TEXTURE_3D,
            0,
            RGBA8 as i32,
            2,
            2,
            16,
            0,
            RGBA,
            U8,
            bytes.as_ptr().cast(),
        )
    };
    let first = sample(SamplerKind::Tex3D);
    assert_eq!(first.stack.as_ref().unwrap().layers, Layers::Volume(16));
    assert_eq!(first.params.wrap_r, Wrap::Mirrored);
    assert_eq!(layer(&first, 0), [1; 16]);
    assert_eq!(layer(&first, 15), [16; 16]);
    pixel_store(0x806d, 0);
    pixel_store(0x806e, 0);
    let rgba = [44u8; 4];
    // SAFETY: one RGBA8 texel, no padding.
    unsafe {
        layers::sub(
            TEXTURE_3D,
            0,
            1,
            1,
            15,
            1,
            1,
            1,
            RGBA,
            U8,
            rgba.as_ptr().cast(),
        )
    };
    let second = sample(SamplerKind::Tex3D);
    assert_eq!(&layer(&second, 15)[12..], &rgba);
    assert_eq!(layer(&first, 15), [16; 16]);
    assert_eq!(layer(&second, 14), [15; 16]);
    // SAFETY: two live names.
    unsafe { delete(2, names.as_ptr()) };
    assert_eq!(current(|c| integer(c, 0x806a)), 0);
}

#[test]
fn immutable_volume_and_depth_comparison_are_distinct_sampler_types() {
    let _session = Session::open();
    let mut id = 0;
    // SAFETY: one writable name.
    unsafe { generate(1, &mut id) };
    bind(TEXTURE_3D, id);
    layers::storage(TEXTURE_3D, 1, RGBA8, 2, 2, 24);
    let volume = sample(SamplerKind::Tex3D);
    assert_eq!(volume.stack.as_ref().unwrap().depth(), 24);
    named_texture();
    param(TARGET, MIN_FILTER, LINEAR);
    let z = [0x8000u16; 4];
    // SAFETY: two 4-byte-aligned rows of two unsigned depth components.
    unsafe {
        image(
            TARGET,
            0,
            DEPTH16 as i32,
            2,
            2,
            0,
            DEPTH_COMPONENT,
            U16,
            z.as_ptr().cast(),
        )
    };
    // It compares even if the sampler does not say so.
    let shadow = sample(SamplerKind::Tex2DShadow);
    assert_eq!(shadow.params.compare, Some(g31_linux::Compare::LessEqual));
    param(TARGET, parameter::COMPARE_MODE, 0x884e);
    let shadow = sample(SamplerKind::Tex2DShadow);
    assert_eq!(shadow.params.compare, Some(g31_linux::Compare::LessEqual));
    assert_eq!(shadow.sampler.min, Filter::Linear);
    param(TARGET, parameter::COMPARE_FUNC, 0x204);
    let changed = sample(SamplerKind::Tex2DShadow);
    assert_eq!(changed.params.compare, Some(g31_linux::Compare::Greater));
    assert!(Arc::ptr_eq(&shadow.level, &changed.level));
    assert!(!changed.same_single_key(&shadow));
    // A shader that does not compare reads the depth.
    let depth = sample(SamplerKind::Tex2D);
    assert_eq!(depth.params.compare, None);
    assert!(Arc::ptr_eq(&shadow.level, &depth.level));
}

#[test]
fn specialized_draws_remap_sampler_units_and_fall_back_for_unsafe_guards() {
    use g31_compiler::graphics::Stage;
    let _session = Session::open();
    let vs =
        "#version 300 es\nin vec2 p; out vec2 uv; void main(){uv=p;gl_Position=vec4(p,0.,1.);}";
    let fs = "#version 300 es\nprecision highp float; in vec2 uv; out vec4 frag;
        uniform highp sampler3D a; uniform highp sampler2DShadow b; uniform vec4 control;
        void main(){if(int(control.z+0.5)==2) frag=texture(a,vec3(uv,control.x));
            else frag=vec4(texture(b,vec3(uv,control.w)));}";
    let program = current(|c| {
        c.fast_opt = true;
        let p = {
            let mut objects = lock(&c.objects);
            let p = objects.new_program()?;
            for (stage, src) in [(Stage::Vertex, vs), (Stage::Fragment, fs)] {
                let shader = objects.new_shader(stage)?;
                let s = objects.shader_mut(shader)?;
                s.source = src.into();
                s.compile(c.client);
                assert!(s.compiled(), "{}", s.log);
                objects.attach(p, shader, c.client)?;
                objects.delete_shader(shader)?;
            }
            p
        };
        c.link(p)?;
        c.use_program(p)?;
        c.sampler(1, 5)?;
        c.sampler(2, 3)?;
        Ok(p)
    });
    assert_ne!(program, 0);
    let mut names = [0; 2];
    // SAFETY: two writable names, subsequent images have no client source.
    unsafe { generate(2, names.as_mut_ptr()) };
    active(UNIT0 + 5);
    bind(TEXTURE_3D, names[0]);
    layers::storage(TEXTURE_3D, 1, RGBA8, 2, 2, 7);
    active(UNIT0 + 3);
    bind(TARGET, names[1]);
    storage(TARGET, 1, DEPTH16, 4, 4);
    param(TARGET, MIN_FILTER, LINEAR);
    param(TARGET, parameter::COMPARE_MODE, 0x884e);
    let draw = |mode, z| {
        current(|c| {
            c.uniform(0, &[z, 1.0, mode, 0.4])?;
            c.record().map(Some)
        })
        .unwrap()
    };
    let volume = draw(2.0, 0.1);
    assert_eq!(volume.program.sampler_count(), 1);
    assert_eq!(volume.program.sampler_kind(0), SamplerKind::Tex3D);
    let stack = volume.texture.as_ref().unwrap().stack.as_ref();
    assert_eq!(stack.unwrap().depth(), 7);
    let shadow = draw(1.0, 0.3);
    assert_eq!(shadow.program.sampler_count(), 1);
    assert_eq!(shadow.program.sampler_kind(0), SamplerKind::Tex2DShadow);
    assert_eq!(
        shadow.texture.as_ref().unwrap().params.compare,
        Some(g31_linux::Compare::LessEqual)
    );
    let same_arm = draw(2.25, 0.9);
    assert!(Arc::ptr_eq(&same_arm.program, &volume.program));
    assert_eq!(volume.values[0], 0.1);
    assert_eq!(same_arm.values[0], 0.9);
    let generic = draw(f32::NAN, 0.25);
    assert_eq!(generic.program.sampler_count(), 2);
    assert!(generic.second_texture.is_some());
    current(|c| {
        c.uniform(0, &[0.0, 0.0, 2.0, 0.5])?;
        c.sampler(2, UNITS as i32)?;
        assert!(matches!(c.record(), Err(INVALID_OPERATION)));
        c.sampler(2, 5)?;
        assert!(matches!(c.record(), Err(INVALID_OPERATION)));
        Ok(())
    });
}
