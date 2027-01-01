//! The sampler and descriptor PFNs use real Vulkan object handles. No
//! physical device is registered, and no graphics or transfer job is run.
use super::*;
use binding::Bound;
use pipeline::PipelineLayout;
use vk::{
    DescriptorPoolCreateFlags as PoolFlags, DescriptorSetLayout as SetLayout,
    DescriptorSetLayoutCreateFlags as SetFlags, Format as F, ImageLayout as L,
    ImageUsageFlags as U,
};

const BINDING: u32 = 3;
const COMBINED: vk::DescriptorType = vk::DescriptorType::COMBINED_IMAGE_SAMPLER;
const FORMAT: F = F::ASTC_5X4_SRGB_BLOCK;
const READ: L = L::SHADER_READ_ONLY_OPTIMAL;

fn sampler_info() -> vk::SamplerCreateInfo<'static> {
    vk::SamplerCreateInfo::default()
        .min_filter(Filter::LINEAR)
        .mag_filter(Filter::NEAREST)
        .mipmap_mode(Mip::LINEAR)
        .address_mode_u(Wrap::CLAMP_TO_BORDER)
        .address_mode_v(Wrap::MIRRORED_REPEAT)
        .border_color(vk::BorderColor::FLOAT_OPAQUE_WHITE)
        .mip_lod_bias(-0.5)
        .min_lod(0.25)
        .max_lod(3.5)
}
fn view_info(image: vk::Image, first: u32, count: u32) -> vk::ImageViewCreateInfo<'static> {
    vk::ImageViewCreateInfo::default()
        .view_type(vk::ImageViewType::TYPE_2D)
        .image(image)
        .format(FORMAT)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(first)
                .level_count(count)
                .layer_count(1),
        )
}
fn info(view: vk::ImageView, sampler: vk::Sampler) -> vk::DescriptorImageInfo {
    vk::DescriptorImageInfo::default()
        .sampler(sampler)
        .image_view(view)
        .image_layout(READ)
}

struct Client {
    api: ash::Device,
    pools: Vec<vk::DescriptorPool>,
    pipelines: Vec<vk::PipelineLayout>,
    layouts: Vec<SetLayout>,
    samplers: Vec<vk::Sampler>,
    views: Vec<vk::ImageView>,
    images: Vec<vk::Image>,
    memory: Vec<vk::DeviceMemory>,
}
impl Client {
    fn new(late: bool, sync2: bool) -> Self {
        // SAFETY: this logical device has no render node. PFN calls borrow
        // their inputs for the duration of each call, including pNext arrays.
        unsafe {
            let api = g31_abi::resolve(
                g31_core::g31_get_api_v1,
                g31_abi::COMPUTE | g31_abi::COMPUTE_1D,
            )
            .unwrap();
            let mut logical = Logical::new(queue::host_fixture(), &*(api.compute)(), false, false);
            logical.sampled = true;
            logical.sampled_update = late;
            logical.etc2 = true;
            logical.astc = true;
            logical.synchronization2 = sync2;
            let d = vk::Device::new_handle(
                logical,
                Allocator::default(),
                vk::SystemAllocationScope::DEVICE,
            )
            .unwrap();
            let api = ash::Device::load_with(
                |name| proc_addr(d, name.as_ptr()).map_or(ptr::null(), |f| f as *const c_void),
                d,
            );
            Self {
                api,
                pools: vec![],
                pipelines: vec![],
                layouts: vec![],
                samplers: vec![],
                views: vec![],
                images: vec![],
                memory: vec![],
            }
        }
    }
    fn image(&mut self, usage: U) -> vk::Image {
        let create = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .usage(usage)
            .extent(vk::Extent3D {
                width: 47,
                height: 19,
                depth: 1,
            })
            .samples(vk::SampleCountFlags::TYPE_1)
            .mip_levels(6)
            .array_layers(1)
            .tiling(vk::ImageTiling::OPTIMAL);
        unsafe {
            let image = self.api.create_image(&create, None).unwrap();
            self.images.push(image);
            let memory = memory::fixture(1728);
            self.memory.push(memory);
            self.api.bind_image_memory(image, memory, 128).unwrap();
            image
        }
    }
    fn view(&mut self, image: vk::Image, first: u32, n: u32) -> vk::ImageView {
        let v = unsafe {
            self.api
                .create_image_view(&view_info(image, first, n), None)
        }
        .unwrap();
        self.views.push(v);
        v
    }
    fn sampler(&mut self, min: Filter) -> vk::Sampler {
        let s = unsafe {
            self.api
                .create_sampler(&sampler_info().min_filter(min), None)
        }
        .unwrap();
        self.samplers.push(s);
        s
    }
    fn layout(&mut self, late: bool, immutable: Option<vk::Sampler>) -> Result<SetLayout> {
        let mut binding = vk::DescriptorSetLayoutBinding::default()
            .binding(BINDING)
            .descriptor_type(COMBINED)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        if let Some(ref sampler) = immutable {
            binding = binding.immutable_samplers(std::slice::from_ref(sampler));
        }
        let bindings = [binding];
        let flags = [vk::DescriptorBindingFlags::UPDATE_AFTER_BIND];
        let mut next =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let mut create = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        if late {
            create = create
                .flags(SetFlags::UPDATE_AFTER_BIND_POOL)
                .push_next(&mut next);
        }
        let mut support = vk::DescriptorSetLayoutSupport::default().supported(!late);
        unsafe {
            self.api
                .get_descriptor_set_layout_support(&create, &mut support)
        };
        let result = unsafe { self.api.create_descriptor_set_layout(&create, None) };
        assert_eq!(support.supported == vk::TRUE, result.is_ok());
        let layout = result?;
        self.layouts.push(layout);
        Ok(layout)
    }
    fn pipeline(&mut self, layout: SetLayout) -> Arc<PipelineLayout> {
        let create =
            vk::PipelineLayoutCreateInfo::default().set_layouts(std::slice::from_ref(&layout));
        unsafe {
            let p = self.api.create_pipeline_layout(&create, None).unwrap();
            self.pipelines.push(p);
            p.get().unwrap().clone()
        }
    }
    fn pool(&mut self, n: u32, max_sets: u32, late: bool) -> vk::DescriptorPool {
        let mut flags = PoolFlags::FREE_DESCRIPTOR_SET;
        if late {
            flags |= PoolFlags::UPDATE_AFTER_BIND;
        }
        let sizes = [vk::DescriptorPoolSize::default()
            .ty(COMBINED)
            .descriptor_count(n)];
        let create = vk::DescriptorPoolCreateInfo::default()
            .max_sets(max_sets)
            .pool_sizes(&sizes)
            .flags(flags);
        let pool = unsafe { self.api.create_descriptor_pool(&create, None) }.unwrap();
        self.pools.push(pool);
        pool
    }
    fn allocate(
        &self,
        pool: vk::DescriptorPool,
        layouts: &[SetLayout],
    ) -> Result<Vec<vk::DescriptorSet>> {
        unsafe {
            self.api.allocate_descriptor_sets(
                &vk::DescriptorSetAllocateInfo::default()
                    .descriptor_pool(pool)
                    .set_layouts(layouts),
            )
        }
    }
    fn write(&self, set: vk::DescriptorSet, image: vk::DescriptorImageInfo) {
        let images = [image];
        let writes = [vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(BINDING)
            .descriptor_type(COMBINED)
            .image_info(&images)];
        unsafe { self.api.update_descriptor_sets(&writes, &[]) };
    }
    fn copy(&self, src: vk::DescriptorSet, dst: vk::DescriptorSet) {
        let copies = [vk::CopyDescriptorSet::default()
            .src_set(src)
            .dst_set(dst)
            .src_binding(BINDING)
            .dst_binding(BINDING)
            .descriptor_count(1)];
        unsafe { self.api.update_descriptor_sets(&[], &copies) };
    }
}
impl Drop for Client {
    fn drop(&mut self) {
        unsafe {
            for h in self.pools.drain(..) {
                self.api.destroy_descriptor_pool(h, None);
            }
            for h in self.pipelines.drain(..) {
                self.api.destroy_pipeline_layout(h, None);
            }
            for h in self.layouts.drain(..) {
                self.api.destroy_descriptor_set_layout(h, None);
            }
            for h in self.samplers.drain(..) {
                self.api.destroy_sampler(h, None);
            }
            for h in self.views.drain(..) {
                self.api.destroy_image_view(h, None);
            }
            for h in self.images.drain(..) {
                self.api.destroy_image(h, None);
            }
            for h in self.memory.drain(..) {
                self.api.free_memory(h, None);
            }
            self.api.destroy_device(None);
        }
    }
}
fn capture(set: vk::DescriptorSet, pipeline: &Arc<PipelineLayout>) -> Result<Bound> {
    unsafe { Bound::capture(set, pipeline, 0, &mut &[][..]) }
}

#[test]
fn descriptor_admission_uses_the_view_range_and_snapshots_sampler_and_image_lifetimes() {
    let mut c = Client::new(false, true);
    let image = c.image(U::SAMPLED);
    let view = c.view(image, 1, 3);
    let sampler = c.sampler(Filter::LINEAR);
    let mut input = info(view, sampler);
    let recorded = unsafe { Descriptor::read(c.api.handle(), &input, None) }.unwrap();
    input = vk::DescriptorImageInfo::default();
    let _ = std::hint::black_box(input);
    let accepted = recorded.resolve().unwrap();
    assert_eq!(accepted.range().unwrap(), 1088..1600);
    let sentinel = g31_abi::GraphicsMip {
        offset: u64::MAX,
        row_pitch: 1,
        reserved: 2,
    };
    let mut levels = [sentinel; 15];
    let actual = accepted.descriptor(&mut levels, 4, 0b0101, 1).unwrap();
    assert_eq!(
        (
            actual.width,
            actual.height,
            actual.level_count,
            actual.format
        ),
        (23, 9, 3, 160)
    );
    assert_eq!(actual.levels, levels.as_ptr());
    assert_eq!(
        (actual.min_filter, actual.mag_filter, actual.mipmap_mode),
        (1, 0, 1)
    );
    assert_eq!(
        (
            actual.address_mode_u,
            actual.address_mode_v,
            actual.border_color
        ),
        (3, 1, 4)
    );
    assert_eq!(
        (actual.min_lod, actual.max_lod, actual.mip_lod_bias),
        (0.25, 3.5, -0.5)
    );
    assert_eq!(
        (actual.samples, actual.sample_mask, actual.alpha_to_coverage),
        (4, 5, 1)
    );
    for (slot, (offset, row_pitch)) in levels.iter().zip([(1088, 128), (1472, 64), (1536, 64)]) {
        assert_eq!(
            *slot,
            g31_abi::GraphicsMip {
                offset,
                row_pitch,
                reserved: 0
            }
        );
    }
    assert!(levels[3..].iter().all(|&v| v == sentinel));
    unsafe {
        c.api.destroy_sampler(c.samplers.pop().unwrap(), None);
    }
    assert!(recorded.resolve().is_err());
    let replacement = c.sampler(Filter::NEAREST);
    let next = unsafe { Descriptor::read(c.api.handle(), &info(view, replacement), None) }.unwrap();
    assert!(next.resolve().is_ok());
    unsafe {
        c.api.destroy_image_view(c.views.pop().unwrap(), None);
    }
    assert!(next.resolve().is_err());
    let tail = c.view(image, 4, vk::REMAINING_MIP_LEVELS);
    let last = unsafe { Descriptor::read(c.api.handle(), &info(tail, replacement), None) }.unwrap();
    assert_eq!(last.resolve().unwrap().range().unwrap(), 1600..1728);
    let backing = Arc::downgrade(&accepted.image.backing.memory);
    // The accepted packet keeps storage pinned but cannot resurrect the
    // destroyed VkImage in a descriptor that has not yet been admitted.
    unsafe {
        c.api.destroy_image(c.images.pop().unwrap(), None);
    }
    assert!(last.resolve().is_err());
    unsafe {
        c.api.free_memory(c.memory.pop().unwrap(), None);
    }
    assert!(backing.upgrade().is_some());
    assert!(accepted.settings.min == Filter::LINEAR);
    drop(accepted);
    assert!(backing.upgrade().is_none());
}

#[test]
fn update_after_bind_replaces_a_missing_or_stale_descriptor_only_before_admission() {
    let mut c = Client::new(true, false);
    let image = c.image(U::SAMPLED);
    let first = c.view(image, 0, 1);
    let second = c.view(image, 2, 1);
    let sampler = c.sampler(Filter::LINEAR);
    let late = c.layout(true, None).unwrap();
    let regular = c.layout(false, None).unwrap();
    let pipeline = c.pipeline(late);
    let normal = c.pipeline(regular);
    let ordinary_pool = c.pool(1, 1, false);
    assert!(c.allocate(ordinary_pool, &[late]).is_err());
    let a = c.allocate(ordinary_pool, &[regular]).unwrap()[0];
    let pool = c.pool(1, 1, true);
    let b = c.allocate(pool, &[late]).unwrap()[0];
    assert!(capture(a, &pipeline).is_err());
    let tracked = capture(b, &pipeline).unwrap();
    assert!(tracked.late() && tracked.live(&pipeline, 0));
    assert!(tracked.sampled(&pipeline, 0).is_err());
    assert!(!tracked.live(&normal, 0));
    c.write(a, info(first, sampler));
    c.write(b, info(first, sampler));
    let fixed = capture(a, &normal).unwrap();
    assert!(!fixed.late() && fixed.live(&normal, 0));
    let snapshot = tracked.sampled(&pipeline, 0).unwrap();
    assert_eq!(snapshot.first, 0);
    c.write(a, info(second, sampler));
    c.write(b, info(second, sampler));
    assert!(!fixed.live(&normal, 0));
    assert!(fixed.sampled(&normal, 0).is_err());
    let renewed = capture(a, &normal).unwrap();
    assert_eq!(renewed.sampled(&normal, 0).unwrap().first, 2);
    assert_eq!(tracked.sampled(&pipeline, 0).unwrap().first, 2);
    assert_eq!(snapshot.first, 0);
    unsafe {
        c.api.destroy_image_view(c.views.pop().unwrap(), None);
    }
    assert!(!renewed.live(&normal, 0));
    assert!(tracked.live(&pipeline, 0));
    assert!(tracked.sampled(&pipeline, 0).is_err());
    c.write(b, info(first, sampler));
    assert_eq!(tracked.sampled(&pipeline, 0).unwrap().first, 0);
    unsafe {
        c.api
            .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            .unwrap();
    }
    assert!(!tracked.live(&pipeline, 0));
    assert!(tracked.sampled(&pipeline, 0).is_err());
    let new = c.allocate(pool, &[late]).unwrap()[0];
    c.write(new, info(first, sampler));
    assert!(
        capture(new, &pipeline)
            .unwrap()
            .sampled(&pipeline, 0)
            .is_ok()
    );
    assert!(!tracked.live(&pipeline, 0));
}

#[test]
fn descriptor_limits_are_transactional_and_pool_lifecycle_retires_bound_sets() {
    let mut c = Client::new(false, false);
    let image = c.image(U::SAMPLED);
    let view = c.view(image, 0, 1);
    let sampler = c.sampler(Filter::LINEAR);
    let layout = c.layout(false, None).unwrap();
    let pipeline = c.pipeline(layout);
    assert!(c.layout(true, None).is_err());
    for (descriptors, sets) in [(1, 3), (3, 1)] {
        let pool = c.pool(descriptors, sets, false);
        let full = vk::Result::ERROR_OUT_OF_POOL_MEMORY;
        assert!(matches!(c.allocate(pool,&[layout,layout]),Err(e) if e==full));
        let a = c.allocate(pool, &[layout]).unwrap()[0];
        c.write(a, info(view, sampler));
        let old = capture(a, &pipeline).unwrap();
        assert!(old.live(&pipeline, 0));
        assert!(matches!(c.allocate(pool,&[layout]),Err(e) if e==full));
        assert!(old.live(&pipeline, 0));
        unsafe {
            c.api.free_descriptor_sets(pool, &[a]).unwrap();
        }
        assert!(!old.live(&pipeline, 0));
        let b = c.allocate(pool, &[layout]).unwrap()[0];
        c.write(b, info(view, sampler));
        let fresh = capture(b, &pipeline).unwrap();
        assert!(fresh.live(&pipeline, 0));
        assert!(!old.live(&pipeline, 0));
        unsafe {
            c.api.destroy_descriptor_pool(c.pools.pop().unwrap(), None);
        }
        assert!(!fresh.live(&pipeline, 0));
        assert!(fresh.sampled(&pipeline, 0).is_err());
    }
}

#[test]
fn immutable_layouts_copy_the_sampler_array_and_combined_copies_use_the_right_state() {
    let mut c = Client::new(false, false);
    let image = c.image(U::SAMPLED);
    let view = c.view(image, 2, 2);
    let linear = c.sampler(Filter::LINEAR);
    let nearest = c.sampler(Filter::NEAREST);
    // The pImmutableSamplers array is local to layout(). Each layout
    // must still retain the selected state when consumed much later.
    let a = c.layout(false, Some(linear)).unwrap();
    let b = c.layout(false, Some(nearest)).unwrap();
    let ordinary = c.layout(false, None).unwrap();
    let pa = c.pipeline(a);
    let pb = c.pipeline(b);
    let pc = c.pipeline(ordinary);
    let pool = c.pool(3, 3, false);
    let sets = c.allocate(pool, &[a, b, ordinary]).unwrap();
    c.write(sets[0], info(view, vk::Sampler::null()));
    assert!(capture(sets[0], &pb).is_err());
    let resolve = |index: usize, p: &Arc<PipelineLayout>| {
        capture(sets[index], p).unwrap().sampled(p, 0).unwrap()
    };
    assert!(resolve(0, &pa).settings.min == Filter::LINEAR);
    c.copy(sets[0], sets[2]);
    let copied = resolve(2, &pc);
    assert!(copied.settings.min == Filter::LINEAR);
    assert_eq!((copied.first, copied.count), (2, 2));
    c.copy(sets[2], sets[1]);
    assert!(resolve(1, &pb).settings.min == Filter::NEAREST);
    c.copy(sets[1], sets[0]);
    assert!(resolve(0, &pa).settings.min == Filter::LINEAR);
    c.write(sets[2], info(view, nearest));
    c.copy(sets[2], sets[0]);
    assert!(resolve(0, &pa).settings.min == Filter::LINEAR);
    c.write(sets[0], info(view, nearest));
    assert!(resolve(0, &pa).settings.min == Filter::LINEAR);
}

#[test]
fn invalid_layouts_sampler_parameters_and_cross_device_handles_never_resolve() {
    let mut c = Client::new(false, false);
    let mut foreign = Client::new(false, false);
    let img = c.image(U::SAMPLED);
    let transfer = c.image(U::TRANSFER_DST);
    let other = foreign.image(U::SAMPLED);
    let view = c.view(img, 0, 1);
    let outside = foreign.view(other, 0, 1);
    let sampler = c.sampler(Filter::LINEAR);
    let stranger = foreign.sampler(Filter::NEAREST);
    let set_layout = c.layout(false, None).unwrap();
    let pipeline = c.pipeline(set_layout);
    let pool = c.pool(1, 1, false);
    let set = c.allocate(pool, &[set_layout]).unwrap()[0];
    assert!(c.layout(false, Some(stranger)).is_err());
    assert!(foreign.allocate(pool, &[set_layout]).is_err());
    let other_layout = foreign.layout(false, None).unwrap();
    let other_pipeline = foreign.pipeline(other_layout);
    assert!(capture(set, &other_pipeline).is_err());
    let good = info(view, sampler);
    let check = |entry| {
        c.write(set, entry);
        let bound = capture(set, &pipeline).unwrap();
        assert!(!bound.live(&pipeline, 0));
        assert!(bound.sampled(&pipeline, 0).is_err());
    };
    for bad in [
        good.image_view(vk::ImageView::null()),
        good.image_view(outside),
        good.sampler(vk::Sampler::null()),
        good.sampler(stranger),
    ] {
        check(bad);
    }
    // The layout says nothing about the memory.
    for layout in [L::GENERAL, L::READ_ONLY_OPTIMAL, L::UNDEFINED] {
        c.write(set, good.image_layout(layout));
        let bound = capture(set, &pipeline).unwrap();
        assert!(bound.sampled(&pipeline, 0).is_ok());
    }
    let base = sampler_info();
    unsafe {
        for bad in [
            base.min_filter(Filter::from_raw(17)),
            base.mag_filter(Filter::from_raw(-1)),
            base.mipmap_mode(Mip::from_raw(4)),
            base.address_mode_w(Wrap::from_raw(-1)),
            base.address_mode_v(Wrap::MIRROR_CLAMP_TO_EDGE),
            base.border_color(vk::BorderColor::from_raw(6)),
            base.anisotropy_enable(true),
            base.compare_enable(true),
            base.unnormalized_coordinates(true),
            base.min_lod(4.),
            base.max_lod(f32::NAN),
            base.min_lod(f32::NEG_INFINITY),
            base.mip_lod_bias(16.01),
            base.mip_lod_bias(f32::INFINITY),
            vk::SamplerCreateInfo {
                s_type: vk::StructureType::IMAGE_CREATE_INFO,
                ..base
            },
        ] {
            assert!(c.api.create_sampler(&bad, None).is_err());
        }
        for bad in [
            view_info(img, 1, 0),
            view_info(img, 6, vk::REMAINING_MIP_LEVELS),
            view_info(img, 5, 2),
            view_info(img, u32::MAX, 2),
            view_info(other, 0, 1),
            view_info(transfer, 0, 1),
            view_info(img, 0, 2).format(F::ASTC_5X4_UNORM_BLOCK),
            view_info(img, 0, 2).view_type(vk::ImageViewType::TYPE_3D),
        ] {
            assert!(c.api.create_image_view(&bad, None).is_err());
        }
    }
}

#[test]
fn negotiated_volume_sampler_keeps_wrap_w_and_depth_compare() {
    let info = sampler_info()
        .address_mode_w(Wrap::MIRRORED_REPEAT)
        .compare_enable(true)
        .compare_op(vk::CompareOp::LESS_OR_EQUAL);
    assert!(Settings::from_info(&info, false, false).is_err());
    let settings = Settings::from_info(&info, true, false).unwrap();
    assert_eq!(settings.wrap[2], Wrap::MIRRORED_REPEAT.as_raw() as u8);
    assert_eq!(
        settings.compare,
        Some(vk::CompareOp::LESS_OR_EQUAL.as_raw() as u8)
    );
    assert!(
        Settings::from_info(&info.compare_op(vk::CompareOp::from_raw(8)), true, false).is_err()
    );
    let plain = Settings::from_info(&info.compare_enable(false), true, false).unwrap();
    assert!(plain.compare.is_none());
}

#[test]
fn modern_cores_have_all_sampler_modes() {
    use g31_abi::vk::{SAMPLER_ANISOTROPY, SAMPLER_IN_TEXELS};
    let base = vk::SamplerCreateInfo::default();
    let edge = Wrap::CLAMP_TO_EDGE;
    let texels = base
        .unnormalized_coordinates(true)
        .address_mode_u(edge)
        .address_mode_v(edge);
    let steep = base.anisotropy_enable(true).max_anisotropy(7.5);
    let mirrored = base.address_mode_v(Wrap::MIRROR_CLAMP_TO_EDGE);
    for (info, more, wrap) in [
        (base, 0, [0, 0, 0]),
        (texels, SAMPLER_IN_TEXELS, [2, 2, 2]),
        (steep, 7 << SAMPLER_ANISOTROPY, [0, 0, 0]),
        (mirrored, 0, [0, 4, 0]),
    ] {
        let settings = Settings::from_info(&info, true, true).unwrap();
        assert_eq!((settings.more, settings.wrap), (more, wrap));
        assert_eq!(
            Settings::from_info(&info, true, false).is_ok(),
            wrap == [0; 3] && more == 0
        );
    }
    for ratio in [0., 17., f32::NAN] {
        assert!(Settings::from_info(&steep.max_anisotropy(ratio), true, true).is_err());
    }
}
