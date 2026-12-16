//! Direct indexed draws. Repeat the same command buffer after changing
//! only the indices. Both widths and both index sources must select the
//! same geometry and expose the logical draw's system values.
use super::*;

const TEST: &str = "device::tests::draw::direct::indexed::software_indexed_draw_reference";
const LAST: usize = 83;
const COUNT: usize = 3072;
const TRIANGLE: usize = 3063;
const PREFIX: usize = 1;
const UNUSED: u32 = 0x4995;

#[derive(Clone, Copy)]
struct Draw {
    count: u32,
    instances: u32,
    first: u32,
    base: i32,
    instance: u32,
}

fn calls(wide: bool) -> [Draw; 8] {
    // The positive indices in draw 6 set bit 15 and, for u32, bit 16.
    // They become small positive vertex numbers only after adding base.
    let negative = if wide { -98_304 } else { -32_768 };
    [
        (6, 1, 3, -15, 17),
        (6, 3, 14, 11, 65),
        (0, 1, 25, 5, 53),
        (2, 1, 25, 5, 61),
        (6, 0, 37, -5, 43),
        (6, 1, 51, 0, 0xffff_fed7),
        (6, 1, 67, negative, 77),
        (COUNT as u32, 1, LAST as u32, 23, 0x0100_0003),
    ]
    .map(|(count, instances, first, base, instance)| Draw {
        count,
        instances,
        first,
        base,
        instance,
    })
}

fn geometry() -> [[u32; 4]; 48] {
    // Stride 12, attribute offset 4. Slots 0..31 are off-screen;
    // each remaining four-vertex block describes one 4x4 pixel tile.
    let mut records = [[GUARD; 4]; 48];
    for (i, vertex) in records
        .as_flattened_mut()
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .enumerate()
    {
        let xy = if i < 32 {
            [-2., -2.]
        } else {
            let tile = (i - 32) / 4;
            let x = tile % 4 + i % 2;
            let y = tile / 4 + i % 4 / 2;
            [x as f32 / 2. - 1., y as f32 - 1.]
        };
        vertex[1..].copy_from_slice(&xy.map(f32::to_bits));
    }
    records
}

fn indices(wide: bool, mirror: bool) -> Vec<[u32; 4]> {
    let mut values = vec![UNUSED; PREFIX + LAST + COUNT];
    let commands = calls(wide);
    let tail = commands[7];
    // The interior of the long draw consists of degenerate triangles.
    values[PREFIX + LAST..].fill((31 - tail.base) as u32);
    for (tile, (command, skip)) in [
        (0, 0),
        (1, 0),
        (3, 0),
        (4, 0),
        (5, 0),
        (6, 0),
        (7, 0),
        (7, TRIANGLE),
    ]
    .into_iter()
    .enumerate()
    {
        let draw = commands[command];
        let target = if mirror { 7 - tile } else { tile };
        let first = PREFIX + draw.first as usize + skip;
        let start = 32 + 4 * target as i32 - draw.base;
        // The quad's two triangles share a diagonal. In the last quad
        // the first three indices precede the G31 batch boundary and
        // the other three follow it. No implicit restart is enabled.
        let quad = [2, 0, 1, 2, 1, 3].map(|i| u32::try_from(start + i).unwrap());
        values[first..first + 6].copy_from_slice(&quad);
    }
    let mut packed = vec![[GUARD; 4]; (values.len() * (if wide { 4 } else { 2 })).div_ceil(16)];
    let out = packed.as_flattened_mut();
    if wide {
        out[..values.len()].copy_from_slice(&values);
    } else {
        for (word, pair) in out.iter_mut().zip(values.as_chunks::<2>().0) {
            let halves = pair.map(|n| u16::try_from(n).unwrap().to_ne_bytes());
            *word = u32::from_ne_bytes(halves.as_flattened().try_into().unwrap());
        }
    }
    packed
}

fn expected_color(index: usize, mirror: bool, bgra: bool) -> [u8; 4] {
    // Independent byte arithmetic for the unchanged params.vert.
    // Red is vertexOffset+16, green is signed firstInstance, blue is
    // DrawIndex (always zero per direct call). The attachment clamps.
    const COLORS: [[u8; 4]; 8] = [
        [1, 17, 0, 255],
        [27, 65, 0, 255],
        [0, 255, 0, 255],
        [0, 255, 0, 255],
        [16, 0, 0, 255],
        [0, 77, 0, 255],
        [39, 255, 0, 255],
        [39, 255, 0, 255],
    ];
    let tile = (index / 64) * 4 + (index % 16) / 4;
    let mut color = COLORS[if mirror { 7 - tile } else { tile }];
    if bgra {
        color.swap(0, 2);
    }
    color
}

fn mismatch(pixels: &Pixels, mirror: bool, bgra: bool) -> Option<usize> {
    pixels
        .iter()
        .enumerate()
        .position(|(i, &pixel)| pixel != expected_color(i, mirror, bgra))
}

#[test]
fn indexed_origin_sign_and_split_are_observable() {
    assert_eq!(TRIANGLE + 3, SPLIT as usize);
    let a: Pixels = std::array::from_fn(|i| expected_color(i, false, false));
    assert!(mismatch(&a, true, false).is_some());
    assert!(mismatch(&a, false, true).is_some());
    for (i, wrong) in [
        (0, [19, 17, 0, 255]),   // firstIndex used as BaseVertex
        (4, [27, 67, 0, 255]),   // instance index instead of base
        (8, [21, 61, 0, 255]),   // zero or incomplete index count
        (12, [11, 43, 0, 255]),  // zero instances
        (64, [16, 255, 0, 255]), // signed BaseInstance converted as unsigned
        (68, [0, 255, 0, 255]),  // missing high-index quad
        (72, [39, 3, 0, 255]),   // low byte of firstInstance
        (79, [39, 255, 1, 255]), // a new DrawIndex after the split
        (127, [0, 255, 0, 255]), // missing second triangle of the split quad
    ] {
        let mut changed = a;
        changed[i] = wrong;
        assert_eq!(mismatch(&changed, false, false), Some(i));
    }
}

#[test]
fn both_packed_widths_resolve_to_the_same_vertices() {
    for mirror in [false, true] {
        let small = indices(false, mirror);
        let large = indices(true, mirror);
        let half = |at: usize| {
            let bytes = small.as_flattened()[at / 2].to_ne_bytes();
            let i = 2 * (at % 2);
            u16::from_ne_bytes([bytes[i], bytes[i + 1]]) as i32
        };
        let full = |at: usize| large.as_flattened()[at];
        assert_eq!(half(0), UNUSED as i32);
        assert_eq!(full(0), UNUSED);
        assert!(half(PREFIX + 67) > i16::MAX as i32);
        assert!(full(PREFIX + 67) > u16::MAX as u32);
        for (n, w) in calls(false).into_iter().zip(calls(true)) {
            for i in 0..n.count {
                let at = PREFIX + (n.first + i) as usize;
                let v = half(at) + n.base;
                assert_eq!(v, full(at) as i32 + w.base);
                assert!((31..64).contains(&v));
            }
        }
        let split = PREFIX + LAST + SPLIT as usize;
        let base = if mirror { 32 } else { 60 };
        assert_eq!(half(split - 1) + 23, base + 1);
        assert_eq!(half(split) + 23, base + 2);
    }
}

#[derive(Clone, Copy)]
struct Case {
    format: vk::Format,
    dynamic: bool,
    wide: bool,
    copy: bool,
}

// Include an odd halfword or one u32 between the upload and the binding.
// firstIndex is in elements and the bind and copy offsets are in bytes.
unsafe fn record_indices(
    d: &ash::Device,
    c: vk::CommandBuffer,
    dst: &Storage<'_>,
    src: Option<&Storage<'_>>,
    wide: bool,
) {
    unsafe {
        if let Some(source) = src {
            let region = [vk::BufferCopy2::default()
                .src_offset(source.offset)
                .dst_offset(dst.offset)
                .size(dst.size)];
            d.cmd_copy_buffer2(
                c,
                &vk::CopyBufferInfo2::default()
                    .src_buffer(source.buffer)
                    .dst_buffer(dst.buffer)
                    .regions(&region),
            );
            let barrier = [vk::BufferMemoryBarrier2::default()
                .buffer(dst.buffer)
                .offset(dst.offset)
                .size(dst.size)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .src_stage_mask(Stage::COPY)
                .src_access_mask(Access::TRANSFER_WRITE)
                .dst_stage_mask(Stage::INDEX_INPUT | Stage::HOST)
                .dst_access_mask(Access::INDEX_READ | Access::HOST_READ)];
            d.cmd_pipeline_barrier2(
                c,
                &vk::DependencyInfo::default().buffer_memory_barriers(&barrier),
            );
        }
        let (ty, size) = if wide {
            (vk::IndexType::UINT32, 4)
        } else {
            (vk::IndexType::UINT16, 2)
        };
        d.cmd_bind_index_buffer(c, dst.buffer, dst.offset + size * PREFIX as u64, ty);
    }
}

pub(in crate::device::tests) fn capture(
    d: &ash::Device,
    format: vk::Format,
    dynamic: bool,
    wide: bool,
    copy: bool,
) {
    exercise(
        d,
        1,
        None,
        Case {
            format,
            dynamic,
            wide,
            copy,
        },
    )
}

fn exercise(d: &ash::Device, coherent: u32, readback: Option<u32>, case: Case) {
    let bits = readback.unwrap_or_default();
    let Case {
        format,
        dynamic,
        wide,
        copy,
    } = case;
    let bgra = format == vk::Format::B8G8R8A8_UNORM;
    let vertices = geometry();
    let [a, b] = [false, true].map(|m| indices(wide, m));
    let len = size_of_val(a.as_slice()) as u64;
    let vbo = Storage::new(
        d,
        coherent,
        8,
        size_of_val(&vertices) as u64,
        vk::BufferUsageFlags::VERTEX_BUFFER,
    );
    let ibo = Storage::new(
        d,
        coherent,
        12,
        len,
        vk::BufferUsageFlags::INDEX_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
    );
    let src = copy.then(|| Storage::new(d, coherent, 28, len, vk::BufferUsageFlags::TRANSFER_SRC));
    vbo.initialize(&vertices);
    // SAFETY: an isolated test device, coherent allocations and no
    // mutation of any resource while its submission is pending.
    unsafe {
        let image = Image::allocate(d, format, Mode::Attachment, false, coherent, true, None);
        let pass = if dynamic {
            vk::RenderPass::null()
        } else {
            render_pass(d, format)
        };
        let fb = if dynamic {
            vk::Framebuffer::null()
        } else {
            d.create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&[image.view])
                    .width(16)
                    .height(8)
                    .layers(1),
                None,
            )
            .unwrap()
        };
        let pool = d
            .create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
            .unwrap();
        let c = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        let queue = d.get_device_queue(0, 0);
        let fence = d.create_fence(&Default::default(), None).unwrap();
        let mut ty =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let progress = d
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
            .unwrap();
        let queries = (bits != 0).then(|| {
            d.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(4),
                None,
            )
            .unwrap()
        });
        let mut step = 0;
        for (module, code) in MODULES.into_iter().enumerate() {
            let (layout, pipeline) = build_modules(d, pass, format, None, code, FRAGMENT, |info| {
                d.create_graphics_pipelines(vk::PipelineCache::null(), &[*info], None)
                    .unwrap()[0]
            });
            // No index data is readable at record time. Populate it only
            // after vkEndCommandBuffer. The same VBO survives all 24 submits.
            ibo.initialize(&[]);
            if let Some(source) = &src {
                source.initialize(&[]);
            }
            d.begin_command_buffer(c, &Default::default()).unwrap();
            record_indices(d, c, &ibo, src.as_ref(), wide);
            if let Some(q) = queries {
                d.cmd_reset_query_pool(c, q, 0, 4);
                d.cmd_write_timestamp(c, vk::PipelineStageFlags::TOP_OF_PIPE, q, 0);
            }
            begin(d, c, &image, pass, fb);
            d.cmd_bind_pipeline(c, vk::PipelineBindPoint::GRAPHICS, pipeline);
            d.cmd_bind_vertex_buffers(c, 0, &[vbo.buffer], &[vbo.offset]);
            for (id, draw) in calls(wide).into_iter().enumerate() {
                d.cmd_draw_indexed(
                    c,
                    draw.count,
                    draw.instances,
                    draw.first,
                    draw.base,
                    draw.instance,
                );
                if let Some(q) = queries
                    && matches!(id, 2 | 4)
                {
                    d.cmd_write_timestamp2(c, Stage::ALL_GRAPHICS, q, if id == 2 { 1 } else { 2 });
                }
            }
            finish(d, c, &image, dynamic);
            if let Some(q) = queries {
                d.cmd_write_timestamp2(c, Stage::BOTTOM_OF_PIPE, q, 3);
            }
            d.end_command_buffer(c).unwrap();
            for (mirror, records) in [(false, &a), (true, &b), (false, &a)] {
                if let Some(source) = &src {
                    ibo.initialize(&[]);
                    source.initialize(records);
                } else {
                    ibo.initialize(records);
                }
                step += 1;
                let cmds = [vk::CommandBufferSubmitInfo::default().command_buffer(c)];
                let signals = [vk::SemaphoreSubmitInfo::default()
                    .semaphore(progress)
                    .value(step)
                    .stage_mask(Stage::ALL_COMMANDS)];
                d.queue_submit2(
                    queue,
                    &[vk::SubmitInfo2::default()
                        .command_buffer_infos(&cmds)
                        .signal_semaphore_infos(&signals)],
                    fence,
                )
                .unwrap();
                d.wait_for_fences(&[fence], true, 5_000_000_000).unwrap();
                // Observe both synchronization primitives independently.
                // Lavapipe can retire the fence before its host counter updates.
                d.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&[progress])
                        .values(&[step]),
                    5_000_000_000,
                )
                .unwrap();
                assert_eq!(d.get_semaphore_counter_value(progress).unwrap(), step);
                d.reset_fences(&[fence]).unwrap();
                if let Some(q) = queries {
                    let mut values = [[0u64; 2]; 4];
                    d.get_query_pool_results(
                        q,
                        0,
                        &mut values,
                        vk::QueryResultFlags::TYPE_64
                            | vk::QueryResultFlags::WITH_AVAILABILITY
                            | vk::QueryResultFlags::WAIT,
                    )
                    .unwrap();
                    let mask = u64::MAX >> (64 - bits);
                    for [tick, available] in values {
                        assert_ne!(available, 0);
                        assert_eq!(tick & !mask, 0);
                    }
                    for pair in values.windows(2) {
                        assert!(pair[1][0].wrapping_sub(pair[0][0]) & mask <= mask / 2);
                    }
                }
                vbo.verify(&vertices);
                ibo.verify(records);
                if let Some(source) = &src {
                    source.verify(records);
                }
                if readback.is_none() {
                    continue;
                }
                let pixels = image.read(d);
                if let Some(at) = mismatch(&pixels, mirror, bgra) {
                    panic!(
                        "shader {module} dynamic={dynamic} u32={wide} copy={copy} bgra={bgra} mirror={mirror} pixel ({},{}) {:?} expected {:?}",
                        at % 16,
                        at / 16,
                        pixels[at],
                        expected_color(at, mirror, bgra)
                    );
                }
            }
            d.reset_command_buffer(c, vk::CommandBufferResetFlags::empty())
                .unwrap();
            d.destroy_pipeline(pipeline, None);
            d.destroy_pipeline_layout(layout, None);
        }
        assert_eq!(step, 24);
        d.destroy_fence(fence, None);
        d.destroy_semaphore(progress, None);
        d.destroy_command_pool(pool, None);
        if let Some(q) = queries {
            d.destroy_query_pool(q, None);
        }
        if !dynamic {
            d.destroy_framebuffer(fb, None);
            d.destroy_render_pass(pass, None);
        }
        image.destroy(d);
    }
}

#[test]
#[ignore = "isolated Lavapipe ICD and Khronos validation, no physical GPU"]
fn software_indexed_draw_reference() {
    reference::reference(TEST, &[], |_, i, p, name| unsafe {
        features(p, i.fp_v1_1().get_physical_device_features2);
        let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
        i.get_physical_device_features2(
            p,
            &mut vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline),
        );
        assert_eq!(timeline.timeline_semaphore, 1);
        let family = i.get_physical_device_queue_family_properties(p)[0];
        let bits = family.timestamp_valid_bits;
        assert!(matches!(bits, 0 | 36..=64));
        let mem = i.get_physical_device_memory_properties(p);
        let need = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let coherent = mem.memory_types[..mem.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(_, t)| t.property_flags.contains(need))
            .fold(0, |m, (j, _)| m | 1 << j);
        readback_indices(&format!("software {name},"), coherent, bits, |info| {
            i.create_device(p, info, None).unwrap()
        });
    })
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "requires a selected G31 render node and submits real indexed draws"]
fn hardware_indexed_readback() {
    let physical = crate::physical::diagnostic().expect("select a G31 render node");
    let p = vk::PhysicalDevice::from_raw(ptr::from_ref(&physical).expose_provenance() as u64);
    let bits = physical.clock().map_or(0, |clock| clock.valid_bits);
    // SAFETY: the physical device remains live through all submissions.
    readback_indices("hardware", 1, bits, |info| unsafe {
        let mut handle = vk::Device::null();
        assert_eq!(open(p, info, ptr::null(), &mut handle), vk::Result::SUCCESS);
        ash::Device::load_with(
            |name| proc_addr(handle, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
            handle,
        )
    });
}

fn readback_indices(
    label: &str,
    coherent: u32,
    bits: u32,
    open: impl Fn(&vk::DeviceCreateInfo<'_>) -> ash::Device,
) {
    let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
    for promoted in [false, true] {
        let mut single =
            vk::PhysicalDeviceShaderDrawParametersFeatures::default().shader_draw_parameters(true);
        let mut aggregate =
            vk::PhysicalDeviceVulkan11Features::default().shader_draw_parameters(true);
        let mut v12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
        let mut v13 = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .dynamic_rendering(true);
        let base = vk::PhysicalDeviceFeatures::default().robust_buffer_access(promoted);
        let info = vk::DeviceCreateInfo::default()
            .enabled_features(&base)
            .queue_create_infos(&queues)
            .push_next(&mut v12)
            .push_next(&mut v13);
        let info = if promoted {
            info.push_next(&mut aggregate)
        } else {
            info.push_next(&mut single)
        };
        let d = open(&info);
        for dynamic in [false, true] {
            for format in [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM] {
                for wide in [false, true] {
                    for copy in [false, true] {
                        exercise(
                            &d,
                            coherent,
                            Some(bits),
                            Case {
                                format,
                                dynamic,
                                wide,
                                copy,
                            },
                        );
                        let width = if wide { 32 } else { 16 };
                        eprintln!(
                            "{label} indexed draw promoted={promoted} dynamic={dynamic} format={} index={width} copy={copy} timestamp_bits={bits} modules=8 submissions=24 pixels=3072 A/B/A signed offsets, timeline and guards verified",
                            format.as_raw()
                        );
                    }
                }
            }
        }
        unsafe {
            d.destroy_device(None);
        }
    }
}
