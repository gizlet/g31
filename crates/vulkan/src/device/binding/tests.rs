//! Host-only ICD tests. All layout, pool and write operations use the real
//! entry points. Only BO allocation uses the existing recording fixture.
use super::*;
use vk::{
    BufferUsageFlags as Usage, DescriptorBindingFlags as Flags, DescriptorSet as SetHandle,
    DescriptorSetLayout as Schema, DescriptorSetLayoutBinding as Binding,
    ShaderStageFlags as Stage,
};

mod buffers;
mod callbacks;
mod inline;
mod ledger;
mod profile;
mod sampled;
mod templates;
mod texels;

const BLOCK: Ty = Ty::INLINE_UNIFORM_BLOCK;
const UBO: Ty = Ty::UNIFORM_BUFFER;
const DYN: Ty = Ty::UNIFORM_BUFFER_DYNAMIC;
const STORAGE: Ty = Ty::STORAGE_BUFFER;
const DYNAMIC_STORAGE: Ty = Ty::STORAGE_BUFFER_DYNAMIC;
const LATE: Flags = Flags::UPDATE_AFTER_BIND;
const FIXED: Flags = Flags::empty();

fn bind(name: u32, ty: Ty, count: u32) -> Binding<'static> {
    Binding::default()
        .binding(name)
        .descriptor_type(ty)
        .descriptor_count(count)
        .stage_flags(Stage::COMPUTE)
}

struct Host {
    api: ash::Device,
    schemas: Vec<Schema>,
    pipelines: Vec<vk::PipelineLayout>,
    pools: Vec<vk::DescriptorPool>,
    storage: Vec<(vk::Buffer, vk::DeviceMemory)>,
}

impl Host {
    fn new(inline: bool, late: bool) -> Self {
        // SAFETY: a CPU-only queue with the normal ICD dispatch table.
        unsafe {
            let core = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            let mut d = Logical::new(queue::host_fixture(), &*(core.compute)(), true, true);
            d.inline = inline;
            d.inline_update = inline && late;
            d.uniform_update = late;
            d.sampled = true;
            let device =
                vk::Device::new_handle(d, Allocator::default(), vk::SystemAllocationScope::DEVICE)
                    .unwrap();
            let api = ash::Device::load_with(
                |name| proc_addr(device, name.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
                device,
            );
            Self {
                api,
                schemas: Vec::new(),
                pipelines: Vec::new(),
                pools: Vec::new(),
                storage: Vec::new(),
            }
        }
    }

    fn layout(&mut self, bindings: &[Binding<'_>], flags: &[Flags]) -> Result<Schema> {
        let mut ext = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(flags);
        let mut info = vk::DescriptorSetLayoutCreateInfo::default().bindings(bindings);
        if !flags.is_empty() {
            info = info
                .flags(vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut ext);
        }
        let mut supported = vk::DescriptorSetLayoutSupport::default();
        // SAFETY: the same live descriptions back both queries.
        unsafe {
            self.api
                .get_descriptor_set_layout_support(&info, &mut supported);
            let result = self.api.create_descriptor_set_layout(&info, None);
            assert_eq!(supported.supported == vk::TRUE, result.is_ok());
            let h = result?;
            self.schemas.push(h);
            Ok(h)
        }
    }

    fn pipeline(&mut self, sets: &[Schema]) -> Result<Arc<PipelineLayout>> {
        let info = vk::PipelineLayoutCreateInfo::default().set_layouts(sets);
        unsafe {
            let h = self.api.create_pipeline_layout(&info, None)?;
            self.pipelines.push(h);
            Ok(h.get()?.clone())
        }
    }

    fn pool(
        &mut self,
        counts: &[(Ty, u32)],
        inline: Option<u32>,
        late: bool,
    ) -> Result<vk::DescriptorPool> {
        let sizes: Vec<_> = counts
            .iter()
            .map(|&(ty, n)| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n))
            .collect();
        let mut flags = vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET;
        if late {
            flags |= vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND;
        }
        let mut ext = vk::DescriptorPoolInlineUniformBlockCreateInfo::default();
        let mut info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(8)
            .flags(flags)
            .pool_sizes(&sizes);
        if let Some(n) = inline {
            ext.max_inline_uniform_block_bindings = n;
            info = info.push_next(&mut ext);
        }
        let h = unsafe { self.api.create_descriptor_pool(&info, None)? };
        self.pools.push(h);
        Ok(h)
    }

    fn sets(&self, pool: vk::DescriptorPool, schemas: &[Schema]) -> Result<Vec<SetHandle>> {
        unsafe {
            self.api.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(schemas),
            )
        }
    }

    fn buffer(&mut self, usage: Usage, bytes: u64, base: u64) -> vk::Buffer {
        // SAFETY: the fixture provides sufficient storage for validation.
        unsafe {
            let desc = vk::BufferCreateInfo::default().size(bytes).usage(usage);
            let b = self.api.create_buffer(&desc, None).unwrap();
            let m = memory::fixture(bytes + base);
            self.storage.push((b, m));
            self.api.bind_buffer_memory(b, m, base).unwrap();
            b
        }
    }

    fn buffers(&self, set: SetHandle, binding: u32, ty: Ty, infos: &[vk::DescriptorBufferInfo]) {
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .descriptor_type(ty)
            .buffer_info(infos)];
        unsafe { self.api.update_descriptor_sets(&writes, &[]) };
    }

    fn inline(&self, set: SetHandle, binding: u32, offset: u32, bytes: &[u8]) {
        let mut next = vk::WriteDescriptorSetInlineUniformBlock::default().data(bytes);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(binding)
            .dst_array_element(offset)
            .descriptor_type(BLOCK)
            .descriptor_count(bytes.len() as u32)
            .push_next(&mut next);
        unsafe { self.api.update_descriptor_sets(&[write], &[]) };
    }

    fn copy(&self, from: (SetHandle, u32, u32), to: (SetHandle, u32, u32), count: u32) {
        let copy = vk::CopyDescriptorSet::default()
            .src_set(from.0)
            .src_binding(from.1)
            .src_array_element(from.2)
            .dst_set(to.0)
            .dst_binding(to.1)
            .dst_array_element(to.2)
            .descriptor_count(count);
        unsafe { self.api.update_descriptor_sets(&[], &[copy]) };
    }
}

impl Drop for Host {
    fn drop(&mut self) {
        unsafe {
            for p in self.pools.drain(..) {
                self.api.destroy_descriptor_pool(p, None);
            }
            for p in self.pipelines.drain(..) {
                self.api.destroy_pipeline_layout(p, None);
            }
            for s in self.schemas.drain(..) {
                self.api.destroy_descriptor_set_layout(s, None);
            }
            for (b, m) in self.storage.drain(..) {
                self.api.destroy_buffer(b, None);
                self.api.free_memory(m, None);
            }
            self.api.destroy_device(None);
        }
    }
}

fn capture(
    set: SetHandle,
    layout: &Arc<PipelineLayout>,
    index: usize,
    mut offsets: &[u32],
) -> Result<Bound> {
    let bound = unsafe { Bound::capture(set, layout, index, &mut offsets)? };
    assert!(offsets.is_empty());
    Ok(bound)
}

fn bytes(bound: &Bound, slot: u32, at: u32, count: u32) -> Result<Vec<u8>> {
    let mut data = Vec::new();
    for offset in (at..at + count).step_by(4) {
        match bound.uniform(&bound.layout, 0, slot, offset, true)? {
            Some(Uniform::Inline(word)) => data.extend_from_slice(&word),
            _ => return Err(INVALID),
        }
    }
    Ok(data)
}

#[test]
fn support_matches_creation_and_limits_count_visibility_across_sets() {
    let mut disabled = Host::new(false, false);
    assert!(disabled.layout(&[bind(0, BLOCK, 4)], &[]).is_err());
    assert!(disabled.layout(&[bind(0, UBO, 1)], &[LATE]).is_err());
    let mut standard = Host::new(true, false);
    assert!(standard.layout(&[bind(1, BLOCK, 4)], &[LATE]).is_err());
    let mut h = Host::new(true, true);
    assert!(
        h.layout(&[bind(1, BLOCK, 4), bind(1, UBO, 1)], &[])
            .is_err()
    );
    for count in [1, 6, 260, u32::MAX] {
        assert!(h.layout(&[bind(1, BLOCK, count)], &[]).is_err());
    }
    assert!(
        h.layout(
            &[bind(0, DYNAMIC_STORAGE, 1), bind(3, BLOCK, 4)],
            &[FIXED, LATE]
        )
        .is_err()
    );
    assert!(h.layout(&[bind(0, DYN, 1)], &[LATE]).is_err());
    assert!(h.layout(&[bind(0, UBO, 13)], &[]).is_err());
    assert!(h.layout(&[bind(0, DYN, 9)], &[]).is_err());
    let mut all = vec![bind(0, STORAGE, 1)];
    all.extend((1..=12).map(|i| bind(i, UBO, 1)));
    all.extend((13..=20).map(|i| bind(i, DYN, 1).stage_flags(Stage::VERTEX)));
    all.extend((21..=24).map(|i| bind(i, BLOCK, 256)));
    let full = h.layout(&all, &[]).unwrap();
    h.pipeline(&[full]).unwrap();
    for ty in [UBO, DYN, BLOCK] {
        let extra = h
            .layout(&[bind(0, ty, if ty == BLOCK { 4 } else { 1 })], &[])
            .unwrap();
        assert!(h.pipeline(&[full, extra]).is_err());
    }
    let a = h.layout(&[bind(0, UBO, 5)], &[LATE]).unwrap();
    let b = h.layout(&[bind(9, DYN, 8)], &[]).unwrap();
    assert!(h.pipeline(&[a, b]).is_err());
    let mixed = h
        .layout(
            &[
                bind(0, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
                bind(3, BLOCK, 16).stage_flags(Stage::FRAGMENT),
            ],
            &[],
        )
        .unwrap();
    let p = h.pipeline(&[mixed]).unwrap();
    assert!(p.sets[0].sampled);
    assert!(p.sets[0].uniform(3, Stage::FRAGMENT, 12, 4).is_ok());
    assert!(p.sets[0].uniform(3, Stage::COMPUTE, 12, 4).is_err());
    assert!(p.sets[0].uniform(3, Stage::FRAGMENT, 16, 4).is_err());
}

#[test]
fn vk_fast_accepts_multi_combined_samplers_and_compute_storage_layouts() {
    let mut h = Host::new(false, false);
    // Enable vk_fast and vector compute support on the fixture device.
    unsafe {
        let dev = h.api.handle();
        let d = dev.get().unwrap() as *const Logical as *mut Logical;
        (*d).vk_fast = true;
    }
    // PPSSPP thin3d layout: 1 dynamic UBO + 3 combined image samplers.
    let thin3d = h
        .layout(
            &[
                bind(0, DYN, 1).stage_flags(Stage::VERTEX | Stage::FRAGMENT),
                bind(1, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
                bind(2, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
                bind(3, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
            ],
            &[],
        )
        .unwrap();
    h.pipeline(&[thin3d]).unwrap();
    // PPSSPP drawengine layout: 3 combined image samplers + 2 dynamic UBOs.
    let drawengine = h
        .layout(
            &[
                bind(0, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
                bind(1, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
                bind(2, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(Stage::FRAGMENT),
                bind(3, DYN, 1).stage_flags(Stage::VERTEX | Stage::FRAGMENT),
                bind(4, DYN, 1).stage_flags(Stage::VERTEX),
            ],
            &[],
        )
        .unwrap();
    h.pipeline(&[drawengine]).unwrap();
    // Textures of one stage each, as for terrain with a map of heights.
    let texture = |slot, stage| bind(slot, Ty::COMBINED_IMAGE_SAMPLER, 1).stage_flags(stage);
    let heights = [texture(0, Stage::VERTEX), texture(1, Stage::FRAGMENT)];
    let heights = h.layout(&heights, &[]).unwrap();
    h.pipeline(&[heights]).unwrap();
    assert!(h.layout(&[texture(0, Stage::COMPUTE)], &[]).is_err());
    // PPSSPP compute manager layout: 2 storage buffers + 1 UBO (+ storage images when vector enabled).
    let compute = h
        .layout(
            &[
                bind(1, STORAGE, 1).stage_flags(Stage::COMPUTE),
                bind(2, STORAGE, 1).stage_flags(Stage::COMPUTE),
                bind(4, UBO, 1).stage_flags(Stage::COMPUTE),
            ],
            &[],
        )
        .unwrap();
    h.pipeline(&[compute]).unwrap();
}
