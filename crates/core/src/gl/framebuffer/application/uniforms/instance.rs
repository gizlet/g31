use super::*;
use crate::gl::vertex::polygon::state_for;

#[test]
fn real_gl_instance_ordinals_reset_at_draws_but_not_restart_indices() {
    for profile in 0..3 {
        session(profile, || {
            let _ = prepare(profile);
            let prefix = text("version[] = {", profile);
            let vs = "in vec2 position;void main(){gl_Position=vec4(position.x+float(gl_InstanceID),position.y,0.0,1.0);}";
            let fs = "out vec4 c;void main(){c=vec4(1.0);}";
            let p = link_program([vs, fs].map(|s| {
                [
                    CString::new(prefix.as_str()).unwrap(),
                    CString::new(s).unwrap(),
                ]
            }));
            gl!(c"glUseProgram", extern "C" fn(u32))(p);
            let arrays = gl!(c"glDrawArraysInstanced", extern "C" fn(u32, i32, i32, i32));
            arrays(4, 0, 6, 0);
            arrays(4, 0, 6, 3);
            gl!(c"glDrawArrays", extern "C" fn(u32, i32, i32))(4, 0, 6);
            let [ebo] = names(gl!(c"glGenBuffers", Generate));
            gl!(c"glBindBuffer", Bind)(ELEMENT, ebo);
            let restart = if profile == 1 { 255 } else { 17 };
            if profile == 1 {
                gl!(c"glEnable", extern "C" fn(u32))(0x8d69);
            } else {
                gl!(c"glPrimitiveRestartIndex", extern "C" fn(u32))(restart);
                gl!(c"glEnable", extern "C" fn(u32))(0x8f9d);
            }
            let indices = [0u8, 1, 2, 3, restart as u8, 4, 2, 1];
            let data = gl!(c"glBufferData", Data);
            let elements = gl!(
                c"glDrawElementsInstanced",
                unsafe extern "C" fn(u32, i32, u32, *const c_void, i32)
            );
            // SAFETY: the complete index array is live. Restart discards
            // the incomplete triangle before repeating the two valid ones.
            unsafe {
                data(ELEMENT, 8, indices.as_ptr().cast(), 0x88e4);
                elements(4, 8, 0x1401, null(), 2);
            }
            expect(0);
            current(|c| {
                assert_eq!(c.inputs.pending.len(), 3);
                for (p, instances) in c.inputs.pending.iter().zip([3, 1, 2]) {
                    assert_eq!(p.vertices.len(), 2 * instances);
                    assert_eq!(p.per_instance, 2);
                    let base = p.raster.resolve(64, false, true)?;
                    for i in 0..2 * instances {
                        let (state, expanded) = state_for(p, base, i, 0, [64; 2], true)?;
                        assert!(!expanded);
                        assert_eq!(state.instance_id, (i / 2) as u32);
                        assert_eq!(state.primitive_id, (i % 2) as u32);
                        let program = &p.state.program;
                        let vp = program
                            .push_for_instance([64; 2], &p.state.values, state.instance_id)
                            .unwrap();
                        let out = clauses::model(
                            &program.code()[..program.fragment_entry()],
                            &vp,
                            [-0.75, 0., 0., 1.],
                        );
                        assert_eq!(out[0], Some([8. + 32. * (i / 2) as f32, 32., 0.5, 1.]));
                    }
                    assert!(state_for(p, base, p.vertices.len(), 0, [64; 2], true).is_err());
                }
                let p = c.inputs.pending.first_mut().unwrap();
                let base = p.raster.resolve(64, false, true)?;
                for invalid in [0, 4, 7] {
                    p.per_instance = invalid;
                    assert!(state_for(p, base, 0, 0, [64; 2], true).is_err());
                }
                p.per_instance = 2;
                Ok(())
            });
        })
    }
}
