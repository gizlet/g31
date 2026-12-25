use super::*;

const DRAW: &[u8] = include_bytes!("../../../../compiler/tests/shaders/draw/indirect.comp.spv");

#[test]
fn scatter_requires_one_invocation_and_the_entire_output_even_in_robust_mode() {
    for robust in [false, true] {
        let d = creation::tests::fixture(true, true, |l, _| l.robust = robust);
        assert!(atomic_tests::build(&d, DRAW, 4).is_err());
        let kernel = atomic_tests::build(&d, DRAW, 8).unwrap();
        assert!(!kernel.supports_indirect());
        assert_eq!(kernel.push_mask(), 3);
        assert_eq!(kernel.required(1).unwrap(), 292);
        for x in [0, 2, 65535] {
            assert!(matches!(kernel.required(x), Err(Error::InvalidRange)));
        }
        // SAFETY: this fixture owns the render object and device. All
        // attempts must fail before reaching any callbacks with a null BO.
        unsafe {
            let logical = d.handle().get().unwrap();
            let render = logical.queue.backend.render.as_ref().unwrap();
            let memory = memory::Allocation::presentation(d.handle(), render, ptr::null_mut(), 512);
            let mut invoke = Invocation {
                kernel,
                push: vec![0; 8],
                reads: Vec::new(),
                output: View {
                    memory: memory.clone(),
                    offset: 128,
                    range: 291,
                },
                groups_x: 1,
                groups_y: 1,
                storage_image: None,
                indirect: None,
            };
            assert!(matches!(invoke.start(), Err(Error::InvalidRange)));
            invoke.output.range = 292;
            invoke.groups_x = 2;
            assert!(matches!(invoke.start(), Err(Error::InvalidRange)));
            invoke.groups_x = 0;
            invoke.indirect = Some((memory, 16));
            assert!(matches!(invoke.start(), Err(Error::InvalidRange)));
            drop(invoke);
            d.destroy_device(None);
        }
    }
}
