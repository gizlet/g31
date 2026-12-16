//! Real Vulkan PFNs and immutable queue packets. The fixture captures BO
//! identities and transfer byte ranges. It does not produce any pixels.
use super::*;

const STRIDE: vk::DynamicState = vk::DynamicState::VERTEX_INPUT_BINDING_STRIDE;

struct Dynamic<'a>(&'a ash::Device, vk::Pipeline);

impl<'a> Dynamic<'a> {
    fn new(c: &'a Client) -> Self {
        // The declared static stride is deliberately smaller than the
        // attribute. Only a subsequent dynamic stride can determine fetch.
        Self(
            &c.d,
            pipeline_states(&c.d, c.layout, 4, Samples::TYPE_1, &[STRIDE]).unwrap(),
        )
    }
    fn bind(&self, cmd: vk::CommandBuffer) {
        unsafe {
            self.0
                .cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.1)
        }
    }
}
impl Drop for Dynamic<'_> {
    fn drop(&mut self) {
        unsafe { self.0.destroy_pipeline(self.1, None) }
    }
}

fn draw(src: usize, start: u64, stride: u32, first: bool) -> Call {
    Call::Draw {
        source: src,
        start,
        stride,
        count: 3,
        clear: first.then_some(CLEAR),
        mask: 1,
        alpha: 0,
    }
}

fn binding(c: &Client, cmd: vk::CommandBuffer, off: u64, len: Option<u64>, step: Option<u64>) {
    unsafe {
        c.d.cmd_bind_vertex_buffers2(
            cmd,
            0,
            &[c.src],
            &[off],
            len.as_ref().map(std::slice::from_ref),
            step.as_ref().map(std::slice::from_ref),
        );
    }
}

#[test]
fn null_size_whole_size_and_legacy_each_restore_the_full_remaining_range() {
    let c = Client::new(false, 128, 12, Samples::TYPE_1, None);
    let d = &c.d;
    c.commands(|cmd| unsafe {
        let mut offsets = [8];
        let mut sizes = [48];
        let mut buffers = [c.src];
        let call: vk::PFN_vkCmdBindVertexBuffers2 = d.fp_v1_3().cmd_bind_vertex_buffers2;
        call(
            cmd,
            0,
            1,
            buffers.as_ptr(),
            offsets.as_ptr(),
            sizes.as_ptr(),
            ptr::null(),
        );
        buffers.fill(vk::Buffer::null());
        sizes.fill(1);
        offsets.fill(u64::MAX);
        std::hint::black_box((buffers, sizes, offsets));
        d.cmd_draw(cmd, 3, 1, 1, 0);
        // A zero-binding operation with neither optional array is inert.
        call(
            cmd,
            0,
            0,
            ptr::null(),
            ptr::null(),
            ptr::null(),
            ptr::null(),
        );
        d.cmd_draw(cmd, 3, 1, 1, 0);
        binding(&c, cmd, 4, Some(1), None);
        binding(&c, cmd, 16, None, None);
        d.cmd_draw(cmd, 3, 1, 2, 0);
        binding(&c, cmd, 4, Some(1), None);
        binding(&c, cmd, 80, Some(vk::WHOLE_SIZE), None);
        d.cmd_draw(cmd, 3, 1, 1, 0);
        binding(&c, cmd, 4, Some(1), None);
        d.cmd_bind_vertex_buffers(cmd, 0, &[c.src], &[8]);
        d.cmd_draw(cmd, 3, 1, 7, 0);
    })
    .unwrap();
    c.run().unwrap();
    let src = c.source();
    assert_eq!(
        c.log.lock().unwrap().calls,
        [
            draw(src, 152, 12, true),
            draw(src, 152, 12, false),
            draw(src, 172, 12, false),
            draw(src, 224, 12, false),
            draw(src, 224, 12, false)
        ]
    );
}

#[test]
fn explicit_length_limits_whole_attributes_even_inside_a_larger_buffer() {
    for bytes in [0, 1, 11, 12, 19, 23, 24, 35, 36] {
        let c = Client::new(true, 128, 12, Samples::TYPE_1, None);
        c.commands(|cmd| unsafe {
            binding(&c, cmd, 8, Some(bytes), None);
            c.d.cmd_draw(cmd, 3, 1, 0, 0);
        })
        .unwrap();
        c.run().unwrap();
        let src = c.source();
        let got = &c.log.lock().unwrap().calls;
        if bytes == 36 {
            assert_eq!(got, &[draw(src, 140, 12, true)]);
        } else {
            let Call::Fill(scratch, 0, 24, 0) = got[0] else {
                panic!()
            };
            let mut expected = vec![Call::Fill(scratch, 0, 24, 0)];
            for i in 0..bytes / 12 {
                expected.push(Call::Copy(src, 140 + i * 12, scratch, i * 8, 8));
            }
            expected.push(draw(scratch, 0, 8, true));
            assert_eq!(got, &expected);
        }
        let plain = Client::new(false, 128, 12, Samples::TYPE_1, None);
        let record = plain.commands(|cmd| unsafe {
            binding(&plain, cmd, 8, Some(bytes), None);
            plain.d.cmd_draw(cmd, 3, 1, 0, 0);
        });
        assert_eq!(record.is_ok(), bytes == 36);
    }
}

#[test]
fn dynamic_stride_survives_buffer_rebind_and_dynamic_pipeline_changes() {
    let c = Client::new(false, 256, 12, Samples::TYPE_1, None);
    let dynamic = Dynamic::new(&c);
    let second = Dynamic::new(&c);
    let d = &c.d;
    c.commands(|cmd| unsafe {
        // A stride setter can precede a dynamic pipeline bind.
        binding(&c, cmd, 8, Some(64), Some(16));
        dynamic.bind(cmd);
        d.cmd_draw(cmd, 3, 1, 1, 0);
        binding(&c, cmd, 12, None, None);
        second.bind(cmd);
        d.cmd_draw(cmd, 3, 1, 1, 0);
        d.cmd_bind_vertex_buffers(cmd, 0, &[c.src], &[16]);
        d.cmd_draw(cmd, 3, 1, 1, 0);
        let mut strides = [24];
        d.cmd_bind_vertex_buffers2(cmd, 0, &[c.src], &[4], None, Some(&strides));
        strides.fill(0);
        std::hint::black_box(strides);
        d.cmd_draw(cmd, 3, 1, 2, 0);
        binding(&c, cmd, 4, Some(12), Some(0));
        d.cmd_draw(cmd, 3, 1, u32::MAX, 0);
        // Rebinding the static pipeline restores its own stride.
        d.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, c.pipe);
        binding(&c, cmd, 4, None, None);
        d.cmd_draw(cmd, 3, 1, 1, 0);
    })
    .unwrap();
    let src = c.source();
    let expect = [
        draw(src, 156, 16, true),
        draw(src, 160, 16, false),
        draw(src, 164, 16, false),
        draw(src, 184, 24, false),
        draw(src, 136, 0, false),
        draw(src, 148, 12, false),
    ];
    for _ in 0..2 {
        c.run().unwrap();
        assert_eq!(std::mem::take(&mut c.log.lock().unwrap().calls), expect);
    }
}

#[test]
fn robust_indexed_zero_and_nonempty_bindings_keep_indices_and_exact_bytes() {
    for size in [0, 1, 11, 12, 35, 120, vk::WHOLE_SIZE] {
        let c = Client::configured(true, 128, 12, Samples::TYPE_1, None, true);
        let dynpipe = Dynamic::new(&c);
        let ib = Indices::shared(&c);
        c.commands(|cmd| unsafe {
            dynpipe.bind(cmd);
            c.d.cmd_bind_index_buffer(cmd, ib.1, 2, Index::UINT16);
            binding(&c, cmd, 8, Some(size), Some(20));
            c.d.cmd_draw_indexed(cmd, 6, 1, 1, -3, 0);
            binding(&c, cmd, 4, None, Some(16));
        })
        .unwrap();
        c.run().unwrap();
        let src = c.source();
        let got = &c.log.lock().unwrap().calls;
        assert_eq!(got.len(), 2);
        if size == 0 {
            let Call::Fill(scratch, 0, 24, 0) = got[0] else {
                panic!()
            };
            assert_eq!(got[1], draw(scratch, 0, 8, true));
        } else {
            let Call::Gather {
                indices,
                vertices,
                scratch,
                request,
            } = got[0]
            else {
                panic!()
            };
            assert_eq!((indices, vertices), (src, src));
            assert_eq!(
                request,
                g31_abi::VertexGather {
                    index_offset: 516,
                    vertex_offset: 136,
                    vertex_bytes: if size == vk::WHOLE_SIZE { 120 } else { size },
                    width: 2,
                    count: 6,
                    base: -3,
                    attribute: 4,
                    stride: 20,
                    robust: 1
                }
            );
            assert!(
                matches!(got[1],Call::Draw{source,start:GATHER_OFFSET,stride:8,count:6,clear:Some(CLEAR),..}if source==scratch)
            );
        }
    }
}

#[test]
fn invalid_inputs_and_unsupported_dynamic_states_never_reach_a_callback() {
    for case in 0..16 {
        let c = Client::configured(true, 128, 12, Samples::TYPE_1, None, true);
        let other = Client::new(true, 128, 12, Samples::TYPE_1, None);
        let ib = Indices::shared(&c);
        let d = &c.d;
        let dynamic = Dynamic::new(&c);
        let unbound = unsafe {
            d.create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(32)
                    .usage(Usage::VERTEX_BUFFER),
                None,
            )
            .unwrap()
        };
        let got = c.commands(|cmd| unsafe {
            let raw = d.fp_v1_3().cmd_bind_vertex_buffers2;
            let pipeline = vk::PipelineBindPoint::GRAPHICS;
            match case {
                0 => binding(&c, cmd, 128, None, None),
                1 => binding(&c, cmd, 127, Some(2), None),
                2 => binding(&c, cmd, 8, Some(u64::MAX - 1), None),
                3 => binding(&c, cmd, 8, None, Some(2049)),
                4 => d.cmd_bind_vertex_buffers2(cmd, 1, &[c.src], &[0], None, None),
                5 => d.cmd_bind_vertex_buffers2(cmd, 0, &[c.src, c.src], &[0, 0], None, None),
                6 => d.cmd_bind_vertex_buffers2(cmd, 0, &[ib.1], &[0], None, None),
                7 => d.cmd_bind_vertex_buffers2(cmd, 0, &[other.src], &[0], None, None),
                8 => d.cmd_bind_vertex_buffers2(cmd, 0, &[vk::Buffer::null()], &[0], None, None),
                9 => d.cmd_bind_vertex_buffers2(cmd, 0, &[unbound], &[0], None, None),
                10 => raw(cmd, 0, 1, &c.src, ptr::null(), ptr::null(), ptr::null()),
                11 => raw(cmd, 0, 0, ptr::null(), ptr::null(), &0, ptr::null()),
                12 => dynamic.bind(cmd), // no setter
                13 => {
                    binding(&c, cmd, 4, None, Some(8));
                    dynamic.bind(cmd);
                }
                14 => {
                    binding(&c, cmd, 4, None, Some(20));
                    d.cmd_bind_pipeline(cmd, pipeline, c.pipe);
                    dynamic.bind(cmd);
                }
                _ => binding(&c, cmd, 4, None, Some(16)), // static without a rebind
            }
            d.cmd_draw(cmd, 3, 1, 0, 0);
        });
        unsafe { d.destroy_buffer(unbound, None) };
        assert!(got.is_err(), "case {case}");
        assert!(c.log.lock().unwrap().calls.is_empty());
    }
    let c = Client::new(true, 128, 12, Samples::TYPE_1, None);
    for invalid in [
        &[STRIDE, STRIDE][..],
        &[vk::DynamicState::VERTEX_INPUT_EXT][..],
    ] {
        assert_eq!(
            pipeline_states(&c.d, c.layout, 12, Samples::TYPE_1, invalid),
            Err(UNSUPPORTED)
        );
    }
}

#[test]
fn zero_binding_still_requires_live_vertex_and_index_handles_on_replay() {
    for release_index in [false, true] {
        let c = Client::configured(true, 128, 12, Samples::TYPE_1, None, true);
        let ib = Indices::shared(&c);
        // A live alias of the same bytes cannot revive the dead binding.
        let alias = unsafe {
            let buffer =
                c.d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(128)
                        .usage(Usage::VERTEX_BUFFER),
                    None,
                )
                .unwrap();
            c.d.bind_buffer_memory(buffer, c.memory, 128).unwrap();
            buffer
        };
        c.commands(|cmd| unsafe {
            c.d.cmd_bind_vertex_buffers2(cmd, 0, &[alias], &[8], Some(&[0]), None);
            c.d.cmd_bind_index_buffer(cmd, ib.1, 0, Index::UINT32);
            c.d.cmd_draw_indexed(cmd, 3, 1, 0, -3, 0);
        })
        .unwrap();
        c.run().unwrap();
        c.log.lock().unwrap().calls.clear();
        if release_index {
            drop(ib)
        } else {
            unsafe {
                c.d.destroy_buffer(alias, None);
            }
        }
        assert!(c.submit().is_err());
        assert!(c.log.lock().unwrap().calls.is_empty());
        if release_index {
            unsafe {
                c.d.destroy_buffer(alias, None);
            }
        }
    }
}

#[test]
fn the_recorded_stride_drives_overlap_checks_and_boundary_copies() {
    let c = Client::new(true, 256, 4, Samples::TYPE_1, Some(192));
    let p = Dynamic::new(&c);
    assert_eq!(
        c.commands(|cmd| unsafe {
            p.bind(cmd);
            binding(&c, cmd, 4, Some(128), Some(32));
            c.d.cmd_draw(cmd, 3, 1, 0, 0);
        }),
        Err(INVALID)
    );

    let app = Client::new(true, 256, 4, Samples::TYPE_1, None);
    let pipe = Dynamic::new(&app);
    app.commands(|cmd| unsafe {
        pipe.bind(cmd);
        binding(&app, cmd, 8, Some(32), Some(20));
        app.d.cmd_draw(cmd, 3, 1, 0, 0);
        binding(&app, cmd, 8, Some(32), Some(0));
    })
    .unwrap();
    app.run().unwrap();
    let calls = &app.log.lock().unwrap().calls;
    let Call::Fill(scratch, 0, 24, 0) = calls[0] else {
        panic!()
    };
    assert_eq!(
        calls,
        &[
            Call::Fill(scratch, 0, 24, 0),
            Call::Copy(app.source(), 140, scratch, 0, 8),
            Call::Copy(app.source(), 160, scratch, 8, 8),
            draw(scratch, 0, 8, true)
        ]
    );
}
