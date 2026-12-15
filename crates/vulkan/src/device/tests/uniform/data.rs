use super::*;
use vk::{AccessFlags as Access, PipelineStageFlags as Pipeline};

fn payload([factor, bias]: [u32; 2]) -> [u32; 64] {
    let mut words = [GUARD; 64];
    words[1] = factor;
    words[63] = bias;
    words
}
fn poison<T: Copy>(data: &mut [T], value: T) {
    data.fill(value);
    std::hint::black_box(data);
}
pub(super) struct Storage<'a> {
    d: &'a ash::Device,
    pub buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    base: u64,
    size: u64,
}
impl<'a> Storage<'a> {
    pub fn new(d: &'a ash::Device, coherent: u32, size: u64, usage: B) -> Self {
        unsafe {
            let buffer = d
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(size).usage(usage),
                    None,
                )
                .unwrap();
            let req = d.get_buffer_memory_requirements(buffer);
            let base = 256u64.next_multiple_of(req.alignment);
            let choices = coherent & req.memory_type_bits;
            assert_ne!(choices, 0);
            let memory = d
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(base + req.size)
                        .memory_type_index(choices.trailing_zeros()),
                    None,
                )
                .unwrap();
            d.bind_buffer_memory(buffer, memory, base).unwrap();
            Self {
                d,
                buffer,
                memory,
                base,
                size,
            }
        }
    }
    fn host(&self, f: impl FnOnce(*mut u32, usize)) {
        // SAFETY: coherent host access never overlaps queue execution. Include
        // all binding-prefix and trailing guard bytes in the mapped region.
        unsafe {
            let bytes = self.size + self.base;
            let p = self
                .d
                .map_memory(self.memory, 0, bytes, vk::MemoryMapFlags::empty())
                .unwrap();
            f(p.cast(), (bytes / 4) as usize);
            self.d.unmap_memory(self.memory);
        }
    }
    pub fn fill(&self) {
        self.host(|p, n| {
            for i in 0..n {
                // SAFETY: first use initializes every word in the mapping.
                unsafe {
                    p.add(i).write(GUARD);
                }
            }
        });
    }
    pub fn upload(&self, offset: u64, values: [u32; 2]) {
        let n = ((self.base + offset) / 4) as usize;
        self.host(|p, words| {
            assert!(n + 64 <= words);
            // SAFETY: the payload is disjoint from the checked uniform range.
            unsafe {
                p.add(n)
                    .copy_from_nonoverlapping(payload(values).as_ptr(), 64);
            }
        });
    }
    pub fn verify(&self, start: u64, [factor, bias]: [u32; 2], mode: Mode) {
        let first = ((self.base + start) / 4) as usize;
        let output = first..first + (OUTPUT / 4) as usize;
        self.host(|p, n| {
            // SAFETY: fill initialized every word before the completed dispatch.
            let all = unsafe { std::slice::from_raw_parts(p, n) };
            assert!(output.start > 0 && output.end < all.len());
            for (i, &got) in all.iter().enumerate() {
                let expected = if output.contains(&i) {
                    ((i - first) as u32).wrapping_mul(factor).wrapping_add(bias)
                } else {
                    GUARD
                };
                assert_eq!(got, expected, "{mode:?} word {i}");
            }
        });
    }
    fn barrier(&self, cmd: vk::CommandBuffer, src: (Pipeline, Access), dst: (Pipeline, Access)) {
        let barriers = [vk::BufferMemoryBarrier::default()
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .src_access_mask(src.1)
            .dst_access_mask(dst.1)
            .buffer(self.buffer)
            .size(self.size)];
        unsafe {
            self.d.cmd_pipeline_barrier(
                cmd,
                src.0,
                dst.0,
                vk::DependencyFlags::empty(),
                &[],
                &barriers,
                &[],
            );
        }
    }
    pub fn transfer(&self, cmd: vk::CommandBuffer, offset: u64, values: [u32; 2]) {
        let mut data = payload(values).map(u32::to_ne_bytes);
        unsafe {
            self.d
                .cmd_update_buffer(cmd, self.buffer, offset, data.as_flattened());
        }
        poison(&mut data, [0xcc; 4]);
        self.barrier(
            cmd,
            (Pipeline::TRANSFER, Access::TRANSFER_WRITE),
            (Pipeline::COMPUTE_SHADER, Access::UNIFORM_READ),
        );
    }
    pub fn to_host(&self, cmd: vk::CommandBuffer, repeat: bool) {
        let mut dst = (Pipeline::HOST, Access::HOST_READ);
        if repeat {
            dst.0 |= Pipeline::COMPUTE_SHADER;
            dst.1 |= Access::SHADER_WRITE;
        }
        self.barrier(cmd, (Pipeline::COMPUTE_SHADER, Access::SHADER_WRITE), dst);
    }
}
impl Drop for Storage<'_> {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_buffer(self.buffer, None);
            self.d.free_memory(self.memory, None);
        }
    }
}

pub(super) fn update(
    d: &ash::Device,
    sets: &Sets,
    mode: Mode,
    values: [u32; 2],
    ubo: Option<&Storage<'_>>,
    at: u64,
) {
    let index = usize::from(mode.late());
    let set = sets.sets[index];
    let ty = mode.uniform();
    let write = vk::WriteDescriptorSet::default()
        .dst_binding(3)
        .descriptor_type(ty)
        .dst_set(set);
    let entry = |dst, count, offset| {
        vk::DescriptorUpdateTemplateEntry::default()
            .dst_binding(3)
            .dst_array_element(dst)
            .descriptor_count(count)
            .descriptor_type(ty)
            .offset(offset)
            .stride(16)
    };
    let template = |entries: &[vk::DescriptorUpdateTemplateEntry], p| unsafe {
        let info = vk::DescriptorUpdateTemplateCreateInfo::default()
            .descriptor_update_entries(entries)
            .descriptor_set_layout(sets.layouts[index])
            .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET);
        let t = d.create_descriptor_update_template(&info, None).unwrap();
        d.update_descriptor_set_with_template(set, t, p);
        d.destroy_descriptor_update_template(t, None);
    };
    if let Some(ubo) = ubo {
        let mut data = [
            vk::DescriptorBufferInfo::default(),
            vk::DescriptorBufferInfo::default()
                .buffer(ubo.buffer)
                .offset(at)
                .range(u64::from(BLOCK)),
        ];
        if mode == Mode::UboTemplate {
            template(
                &[entry(0, 1, size_of::<vk::DescriptorBufferInfo>())],
                data.as_ptr().cast(),
            );
        } else {
            unsafe {
                d.update_descriptor_sets(&[write.buffer_info(&data[1..])], &[]);
            }
        }
        poison(&mut data, vk::DescriptorBufferInfo::default());
    } else if mode == Mode::InlineTemplate {
        // Discontiguous payloads with non-unit stride. Inline entries
        // consume contiguous bytes and must ignore the stride field.
        let mut data = [GUARD; 70];
        data[4] = values[0];
        data[69] = values[1];
        template(&[entry(0, 8, 12), entry(8, 248, 32)], data.as_ptr().cast());
        poison(&mut data, 0);
    } else {
        let mut main = payload([values[0], GUARD]).map(u32::to_ne_bytes);
        let mut donor = [values[1].to_ne_bytes()];
        let mut first =
            vk::WriteDescriptorSetInlineUniformBlock::default().data(main.as_flattened());
        let mut last =
            vk::WriteDescriptorSetInlineUniformBlock::default().data(donor.as_flattened());
        let source = sets.sets[index + 1];
        let writes = [
            write.descriptor_count(BLOCK).push_next(&mut first),
            write
                .dst_set(source)
                .descriptor_count(4)
                .push_next(&mut last),
        ];
        let copies = [vk::CopyDescriptorSet::default()
            .src_set(source)
            .src_binding(3)
            .dst_set(set)
            .dst_binding(3)
            .dst_array_element(252)
            .descriptor_count(4)];
        // vkUpdateDescriptorSets applies every write before any copy.
        unsafe {
            d.update_descriptor_sets(&writes, &copies);
        }
        poison(&mut main, [0xcc; 4]);
        poison(&mut donor, [0xcc; 4]);
    }
}
