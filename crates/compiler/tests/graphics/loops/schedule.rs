use super::*;
use g31_compiler::graphics::FragmentAlu;

#[test]
fn scheduled_trig_preserves_every_word_of_the_unrolled_program() {
    let source = fragment(
        "
        vec2 g=vec2(0.0);
        for(int i=1;i<16;i++) {
            float k=float(i);
            float x=(params.x+field.x*params.y)*k+field.y;
            g+=vec2(sin(x),cos(x))*vec2(cos(k),sin(k));
        }
        result=vec4(g,sin(g.x),cos(g.y));",
    );
    let vs = compile_shader(Stage::Vertex, VS).unwrap();
    let mut fs = compile_shader(Stage::Fragment, &source).unwrap();
    let table = std::sync::Arc::new(std::array::from_fn(|i| {
        let a = i as f64 * std::f64::consts::PI / 32.;
        [a.sin() as f32, a.cos() as f32].map(f32::to_bits)
    }));
    for mode in 0..32 {
        fs.set_trig_table((mode & 4 != 0).then(|| table.clone()));
        let mut compile = |port_schedule| {
            fs.set_fragment_alu(FragmentAlu {
                port_schedule,
                port_constants: mode & 16 != 0,
                reuse_literals: mode & 8 != 0,
                dual_alu: mode & 1 != 0,
                fau_pairs: mode & 2 != 0,
                const_fold: true,
                uniform_alu: true,
                trig_share: true,
            });
            link(&vs, &fs).unwrap()
        };
        let old = compile(false);
        let new = compile(true);
        let schedule = new.fragment_schedule();
        assert_eq!(old.fragment_schedule(), &Default::default());
        assert!(schedule.groups > 0 && schedule.saved_tuples > 0 && schedule.saved_writes > 0);
        assert_eq!(
            old.fragment_tuples(),
            new.fragment_tuples() + schedule.saved_tuples
        );
        assert_eq!(
            old.code().len(),
            new.code().len() + 16 * schedule.saved_words()
        );
        assert_eq!(old.uniforms(), new.uniforms());
        assert_eq!(
            &old.code()[..old.fragment_entry()],
            &new.code()[..new.fragment_entry()]
        );
        for i in -32..=32 {
            let a = (i as f32 + 0.5) * std::f32::consts::PI / 32.;
            let params = [-a, 0.875, 0., -0.];
            assert_eq!(
                old.push(Stage::Fragment, [8, 8], &params).unwrap(),
                new.push(Stage::Fragment, [8, 8], &params).unwrap()
            );
            for xy in [[a, -a], [-0., 0.], [1.0e15, a]] {
                assert_eq!(
                    run(&old, xy, params).map(f32::to_bits),
                    run(&new, xy, params).map(f32::to_bits)
                );
            }
        }
    }
}

#[test]
fn scheduling_keeps_coverage_and_return_address_variants_unchanged() {
    let vs = compile_shader(Stage::Vertex, VS).unwrap();
    for source in [
        fragment("if(field.x<0.1)discard;result=vec4(sin(field),cos(field));"),
        fragment("result=vec4(sin(field),cos(field));other=vec4(cos(field),sin(field));").replace(
            "out vec4 result;",
            "layout(location=0)out vec4 result;layout(location=1)out vec4 other;",
        ),
    ] {
        let mut fs = compile_shader(Stage::Fragment, &source).unwrap();
        let old = link(&vs, &fs).unwrap();
        fs.set_fragment_alu(FragmentAlu {
            port_schedule: true,
            ..Default::default()
        });
        let new = link(&vs, &fs).unwrap();
        assert_eq!(old.code(), new.code());
        assert_eq!(new.fragment_schedule(), &Default::default());
    }
}
