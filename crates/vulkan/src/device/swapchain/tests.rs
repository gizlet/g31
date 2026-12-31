use super::*;
use crate::wsi::fixture::{self, Engine};
use ash::khr::{surface, swapchain};
use vk::{ImageLayout as L, Result as R};

struct App {
    instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    surface_api: surface::Instance,
    surface: vk::SurfaceKHR,
    swap: swapchain::Device,
    chain: vk::SwapchainKHR,
    pool: vk::CommandPool,
    engine: Arc<Engine>,
    semaphores: Vec<vk::Semaphore>,
    fences: Vec<vk::Fence>,
}

fn settings(surface: vk::SurfaceKHR) -> vk::SwapchainCreateInfoKHR<'static> {
    vk::SwapchainCreateInfoKHR::default()
        .surface(surface)
        .image_array_layers(1)
        .min_image_count(2)
        .image_extent(vk::Extent2D {
            width: 16,
            height: 8,
        })
        .image_format(vk::Format::B8G8R8A8_UNORM)
        .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
        .pre_transform(vk::SurfaceTransformFlagsKHR::IDENTITY)
        .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
        .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_DST)
        .present_mode(vk::PresentModeKHR::FIFO)
}
impl App {
    unsafe fn open(
        entry: &ash::Entry,
        extra: Option<&mut vk::DirectDriverLoadingListLUNARG<'_>>,
        synchronous: bool,
    ) -> Self {
        unsafe { Self::open_with_sync(entry, extra, synchronous, false) }
    }
    unsafe fn open_with_sync(
        entry: &ash::Entry,
        extra: Option<&mut vk::DirectDriverLoadingListLUNARG<'_>>,
        synchronous: bool,
        sync2: bool,
    ) -> Self {
        let engine = Arc::<Engine>::default();
        engine.0.lock().unwrap().synchronous = synchronous;
        fixture::install(Some(engine.clone()));
        let mut names = vec![
            vk::KHR_SURFACE_NAME.as_ptr(),
            vk::EXT_HEADLESS_SURFACE_NAME.as_ptr(),
        ];
        if extra.is_some() {
            names.push(vk::LUNARG_DIRECT_DRIVER_LOADING_NAME.as_ptr())
        }
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let mut info = vk::InstanceCreateInfo::default()
            .application_info(&app)
            .enabled_extension_names(&names);
        if let Some(link) = extra {
            info = info.push_next(link);
        }
        // SAFETY: the private test ICD supplies its own dispatch table and
        // borrowed arrays. No handles survive the owning App.
        unsafe {
            let instance = entry.create_instance(&info, None).unwrap();
            let d = instance.enumerate_physical_devices().unwrap()[0];
            let headless = ash::ext::headless_surface::Instance::new(entry, &instance);
            let surface = headless
                .create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
                .unwrap();
            let surface_api = surface::Instance::new(entry, &instance);
            assert!(
                surface_api
                    .get_physical_device_surface_support(d, 0, surface)
                    .unwrap()
            );
            let caps = surface_api
                .get_physical_device_surface_capabilities(d, surface)
                .unwrap();
            assert_eq!(caps.min_image_count, 2);
            assert_eq!(caps.current_extent.width, u32::MAX);
            let formats = surface_api
                .get_physical_device_surface_formats(d, surface)
                .unwrap();
            assert_eq!(formats.len(), 1);
            assert!(formats[0].format == vk::Format::B8G8R8A8_UNORM);
            let modes = surface_api
                .get_physical_device_surface_present_modes(d, surface)
                .unwrap();
            assert!(modes.contains(&vk::PresentModeKHR::FIFO));
            assert_eq!(modes.contains(&vk::PresentModeKHR::MAILBOX), synchronous);
            let extensions = instance.enumerate_device_extension_properties(d).unwrap();
            assert!(
                extensions
                    .iter()
                    .any(|e| e.extension_name_as_c_str().unwrap() == vk::KHR_SWAPCHAIN_NAME)
            );
            let enable = [vk::KHR_SWAPCHAIN_NAME.as_ptr()];
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
            let mut timeline =
                vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
            let mut events = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
            let mut info = vk::DeviceCreateInfo::default()
                .queue_create_infos(&queues)
                .enabled_extension_names(&enable)
                .push_next(&mut timeline);
            if sync2 {
                info = info.push_next(&mut events);
            }
            let device = instance.create_device(d, &info, None).unwrap();
            let queue = device.get_device_queue(0, 0);
            let swap = swapchain::Device::new(&instance, &device);
            let mut info = settings(surface);
            if synchronous {
                info.present_mode = vk::PresentModeKHR::MAILBOX;
            }
            let chain = swap.create_swapchain(&info, None).unwrap();
            assert_eq!(swap.get_swapchain_images(chain).unwrap().len(), 2);
            let pool = device
                .create_command_pool(&vk::CommandPoolCreateInfo::default(), None)
                .unwrap();
            Self {
                instance,
                device,
                queue,
                surface_api,
                surface,
                swap,
                chain,
                pool,
                engine,
                semaphores: Vec::new(),
                fences: Vec::new(),
            }
        }
    }
    fn new(synchronous: bool) -> Self {
        unsafe {
            let entry = ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: crate::instance_proc_addr,
            });
            Self::open(&entry, None, synchronous)
        }
    }
    fn semaphore(&mut self) -> vk::Semaphore {
        let value = unsafe {
            self.device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
        }
        .unwrap();
        self.semaphores.push(value);
        value
    }
    fn fence(&mut self) -> vk::Fence {
        let value = unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        }
        .unwrap();
        self.fences.push(value);
        value
    }
    fn acquire(&self, timeout: u64, sem: vk::Semaphore) -> Result<u32> {
        unsafe {
            self.swap
                .acquire_next_image(self.chain, timeout, sem, vk::Fence::null())
                .map(|v| v.0)
        }
    }
    fn transition(&self, index: u32) -> vk::CommandBuffer {
        unsafe {
            let image = self.swap.get_swapchain_images(self.chain).unwrap()[index as usize];
            let cmd = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            self.device
                .begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
            let barrier = vk::ImageMemoryBarrier::default()
                .image(image)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(L::UNDEFINED)
                .new_layout(L::PRESENT_SRC_KHR)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(1),
                );
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            );
            self.device.end_command_buffer(cmd).unwrap();
            cmd
        }
    }
    fn ready(&self, cmd: vk::CommandBuffer, wait: vk::Semaphore, signal: vk::Semaphore) -> Result {
        let commands = [cmd];
        let waits = [wait];
        let signals = [signal];
        let mut info = vk::SubmitInfo::default().command_buffers(&commands);
        if !wait.is_null() {
            info = info
                .wait_semaphores(&waits)
                .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS]);
        }
        if !signal.is_null() {
            info = info.signal_semaphores(&signals)
        }
        unsafe {
            self.device
                .queue_submit(self.queue, &[info], vk::Fence::null())
        }
    }
    fn present(&self, chain: vk::SwapchainKHR, index: u32, sem: vk::Semaphore) -> R {
        let mut swaps = [chain];
        let mut indices = [index];
        let mut waits = [sem];
        let mut codes = [R::NOT_READY];
        let mut info = vk::PresentInfoKHR::default()
            .swapchains(&swaps)
            .image_indices(&indices)
            .results(&mut codes);
        if !sem.is_null() {
            info = info.wait_semaphores(&waits)
        }
        let r = unsafe { (self.swap.fp().queue_present_khr)(self.queue, &info) };
        if matches!(
            r,
            R::SUCCESS | R::ERROR_OUT_OF_DATE_KHR | R::ERROR_SURFACE_LOST_KHR
        ) {
            assert_eq!(codes[0], r);
        }
        // Overwrite all application arrays immediately on return.
        swaps.fill(vk::SwapchainKHR::null());
        indices.fill(u32::MAX);
        waits.fill(vk::Semaphore::null());
        std::hint::black_box((swaps, indices, waits));
        r
    }
    fn idle(&self) {
        unsafe { self.device.queue_wait_idle(self.queue) }.unwrap()
    }
}
impl Drop for App {
    fn drop(&mut self) {
        unsafe {
            self.swap.destroy_swapchain(self.chain, None);
            self.device.destroy_command_pool(self.pool, None);
            for s in self.semaphores.drain(..) {
                self.device.destroy_semaphore(s, None)
            }
            for f in self.fences.drain(..) {
                self.device.destroy_fence(f, None)
            }
            self.device.destroy_device(None);
            self.surface_api.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
        fixture::install(None);
    }
}

// The core recorder holds its clear fence until explicitly released by
// this test. All operations up to that boundary use the normal PFNs.
fn render_and_present(app: &mut App) {
    let acquired = app.semaphore();
    let rendered = app.semaphore();
    let index = app.acquire(0, acquired).unwrap();
    let d = &app.device;
    // SAFETY: all Vulkan objects and arrays live through their final use.
    unsafe {
        let image = app.swap.get_swapchain_images(app.chain).unwrap()[index as usize];
        let format = vk::Format::B8G8R8A8_UNORM;
        let extent = vk::Extent2D {
            width: 16,
            height: 8,
        };
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .level_count(1)
            .layer_count(1);
        let view = d
            .create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(range),
                None,
            )
            .unwrap();
        let color = [vk::AttachmentDescription::default()
            .format(format)
            .samples(vk::SampleCountFlags::TYPE_1)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .initial_layout(L::UNDEFINED)
            .final_layout(L::PRESENT_SRC_KHR)];
        let refs = [vk::AttachmentReference::default().layout(L::COLOR_ATTACHMENT_OPTIMAL)];
        let subpass = [vk::SubpassDescription::default().color_attachments(&refs)];
        let pass = d
            .create_render_pass(
                &vk::RenderPassCreateInfo::default()
                    .attachments(&color)
                    .subpasses(&subpass),
                None,
            )
            .unwrap();
        let frame = d
            .create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&[view])
                    .width(16)
                    .height(8)
                    .layers(1),
                None,
            )
            .unwrap();
        let cmd = d
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(app.pool)
                    .command_buffer_count(1),
            )
            .unwrap()[0];
        d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())
            .unwrap();
        let clear = [vk::ClearValue {
            color: vk::ClearColorValue {
                float32: [1., 0., 0.25, 1.],
            },
        }];
        d.cmd_begin_render_pass(
            cmd,
            &vk::RenderPassBeginInfo::default()
                .render_pass(pass)
                .framebuffer(frame)
                .render_area(vk::Rect2D::default().extent(extent))
                .clear_values(&clear),
            vk::SubpassContents::INLINE,
        );
        d.cmd_end_render_pass(cmd);
        d.end_command_buffer(cmd).unwrap();
        app.engine.0.lock().unwrap().rendering = true;
        app.ready(cmd, acquired, rendered).unwrap();
        assert_eq!(app.present(app.chain, index, rendered), R::SUCCESS);
        let start = Instant::now();
        loop {
            let mut events = app.engine.0.lock().unwrap();
            if !events.clears.is_empty() {
                assert!(events.submitted.is_empty());
                assert_eq!(events.clears, [[255, 0, 64, 255]]);
                events.rendering = false;
                break;
            }
            drop(events);
            assert!(
                start.elapsed() < Duration::from_secs(2),
                "render work never reached the ABI"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        app.idle();
        let mut events = app.engine.0.lock().unwrap();
        assert_eq!(events.submitted.len(), 1);
        let key = events.submitted[0];
        events.released.insert(key);
        drop(events);
        d.destroy_framebuffer(frame, None);
        d.destroy_render_pass(pass, None);
        d.destroy_image_view(view, None);
    }
}

#[test]
fn render_pass_release_requires_its_real_signal_dependency() {
    let mut app = App::new(false);
    render_and_present(&mut app);
    cycle(&mut app);
}

fn cycle(app: &mut App) {
    let base = app.engine.0.lock().unwrap().submitted.len();
    let ready = app.semaphore();
    let done = app.semaphore();
    let first = app.acquire(0, ready).unwrap();
    let cmd = app.transition(first);
    app.ready(cmd, ready, done).unwrap();
    assert_eq!(app.present(app.chain, first, done), R::SUCCESS);
    app.idle();
    let fence = app.fence();
    let info = vk::AcquireNextImageInfoKHR::default()
        .swapchain(app.chain)
        .fence(fence)
        .device_mask(1);
    let second = unsafe { app.swap.acquire_next_image2(&info) }.unwrap().0;
    assert_ne!(first, second);
    assert!(unsafe { app.device.get_fence_status(fence) }.unwrap());
    assert_eq!(app.acquire(0, ready), Err(R::NOT_READY));
    assert_eq!(app.acquire(1_000_000, ready), Err(R::TIMEOUT));
    let mut events = app.engine.0.lock().unwrap();
    assert_eq!(events.submitted.len(), base + 1);
    let key = events.submitted[base];
    assert!(!events.retired.contains(&key));
    events.released.insert(key);
    drop(events);
    assert_eq!(app.acquire(20_000_000, ready), Ok(first));
    app.ready(cmd, ready, done).unwrap();
    assert_eq!(app.present(app.chain, first, done), R::SUCCESS);
    app.idle();
    assert_eq!(app.engine.0.lock().unwrap().submitted[base..], [key, key]);
}

#[test]
fn wsi06_release_is_separate_from_queue_completion() {
    let mut app = App::new(false);
    let engine = app.engine.clone();
    cycle(&mut app);
    drop(app);
    let events = engine.0.lock().unwrap();
    assert!(events.registered.is_empty());
    assert_eq!(events.retired.len(), 2);
}

#[test]
fn enumeration_honors_capacity_and_commands_are_scoped_to_enabled_extensions() {
    let app = App::new(false);
    // SAFETY: the table belongs to this test instance. Both count checks
    // deliberately use a spare sentinel outside the declared capacity.
    unsafe {
        let mut slots = [vk::Image::null(); 2];
        let mut count = 1;
        let enumerate = app.swap.fp().get_swapchain_images_khr;
        assert_eq!(
            enumerate(
                app.device.handle(),
                app.chain,
                &mut count,
                slots.as_mut_ptr()
            ),
            R::INCOMPLETE
        );
        assert_eq!(count, 1);
        assert!(!slots[0].is_null() && slots[1].is_null());
        let mut entries = [vk::ExtensionProperties::default(); 2];
        count = 1;
        assert_eq!(
            crate::enumerate_extensions(ptr::null(), &mut count, entries.as_mut_ptr()),
            R::INCOMPLETE
        );
        assert_eq!(
            entries[0].extension_name_as_c_str().unwrap(),
            vk::KHR_SURFACE_NAME
        );
        assert_eq!(entries[1].spec_version, 0);
        let physical = app.instance.enumerate_physical_devices().unwrap()[0];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
        let no_wsi = app
            .instance
            .create_device(
                physical,
                &vk::DeviceCreateInfo::default().queue_create_infos(&queues),
                None,
            )
            .unwrap();
        for name in [
            c"vkCreateSwapchainKHR",
            c"vkAcquireNextImageKHR",
            c"vkQueuePresentKHR",
        ] {
            assert!(
                app.instance
                    .get_device_proc_addr(no_wsi.handle(), name.as_ptr())
                    .is_none()
            );
            assert!(
                app.instance
                    .get_device_proc_addr(app.device.handle(), name.as_ptr())
                    .is_some()
            );
            assert!(crate::physical_proc_addr(app.instance.handle(), name.as_ptr()).is_none());
        }
        assert!(
            crate::physical_proc_addr(
                app.instance.handle(),
                c"vkGetPhysicalDeviceSurfaceSupportKHR".as_ptr()
            )
            .is_some()
        );
        for name in [
            c"vkCreateXlibSurfaceKHR",
            c"vkGetPhysicalDeviceXcbPresentationSupportKHR",
            c"vkAcquireDrmDisplayEXT",
            c"vkCreateWaylandSurfaceKHR",
        ] {
            assert!(crate::instance_proc_addr(app.instance.handle(), name.as_ptr()).is_none());
        }
        no_wsi.destroy_device(None);
    }
}

#[test]
fn same_call_results_preserve_success_on_an_independent_surface() {
    let mut app = App::new(false);
    let other = Arc::<Engine>::default();
    other.0.lock().unwrap().synchronous = true;
    fixture::install(Some(other.clone()));
    // SAFETY: the second surface is owned by the same Vulkan instance.
    // All handles are released on the application thread after queue idle.
    unsafe {
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: crate::instance_proc_addr,
        });
        let h = ash::ext::headless_surface::Instance::new(&entry, &app.instance);
        let s = h
            .create_headless_surface(&vk::HeadlessSurfaceCreateInfoEXT::default(), None)
            .unwrap();
        let second = app.swap.create_swapchain(&settings(s), None).unwrap();
        let a = app.semaphore();
        let b = app.semaphore();
        let wa = app.semaphore();
        let wb = app.semaphore();
        let first = app.acquire(0, a).unwrap();
        app.ready(app.transition(first), a, wa).unwrap();
        let original = std::mem::replace(&mut app.chain, second);
        let index = app.acquire(0, b).unwrap();
        app.ready(app.transition(index), b, wb).unwrap();
        app.chain = original;
        other.0.lock().unwrap().size = Some([24, 12]);
        let mut results = [R::NOT_READY; 2];
        let swaps = [second, original];
        let indices = [index, first];
        let waits = [wb, wa];
        let info = vk::PresentInfoKHR::default()
            .swapchains(&swaps)
            .image_indices(&indices)
            .wait_semaphores(&waits)
            .results(&mut results);
        assert_eq!(app.swap.queue_present(app.queue, &info), Err(STALE));
        assert_eq!(results, [STALE, R::SUCCESS]);
        app.idle();
        assert_eq!(app.engine.0.lock().unwrap().submitted.len(), 1);
        assert!(other.0.lock().unwrap().submitted.is_empty());
        app.swap.destroy_swapchain(second, None);
        app.surface_api.destroy_surface(s, None);
    }
}

#[test]
fn queued_present_keeps_its_image_and_input_arrays_after_return() {
    let mut app = App::new(false);
    let acquired = app.semaphore();
    let ready = app.semaphore();
    let fence = app.fence();
    let cmd = app.transition(0);
    // Pre-recording is valid. Premature submission and a second write
    // after handoff are both rejected at queue admission.
    assert!(app.ready(cmd, vk::Semaphore::null(), ready).is_err());
    let index = app.acquire(0, acquired).unwrap();
    assert_eq!(index, 0);
    assert_eq!(app.acquire(0, acquired), Err(INVALID));
    app.ready(cmd, acquired, ready).unwrap();
    app.engine.0.lock().unwrap().busy = true;
    assert_eq!(app.present(app.chain, index, ready), R::SUCCESS);
    assert!(
        app.ready(cmd, vk::Semaphore::null(), vk::Semaphore::null())
            .is_err()
    );
    assert_eq!(
        app.present(app.chain, index, vk::Semaphore::null()),
        INVALID
    );
    unsafe { app.device.queue_submit(app.queue, &[], fence) }.unwrap();
    assert_eq!(
        unsafe { app.device.wait_for_fences(&[fence], true, 1_000_000) },
        Err(R::TIMEOUT)
    );
    assert!(app.engine.0.lock().unwrap().submitted.is_empty());
    app.engine.0.lock().unwrap().busy = false;
    unsafe { app.device.wait_for_fences(&[fence], true, 2_000_000_000) }.unwrap();
    assert_eq!(app.engine.0.lock().unwrap().submitted.len(), 1);
    assert_eq!(app.acquire(0, acquired), Ok(1));
}

#[test]
fn queued_present_uses_the_event_projection_but_never_presents_a_cancelled_image() {
    use vk::PipelineStageFlags2 as Stage;
    // SAFETY: private headless dispatch. The owner retains all borrowed
    // objects through queue completion or terminal cancellation.
    unsafe {
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: crate::instance_proc_addr,
        });
        for cancel in [true, false] {
            let mut app = App::open_with_sync(&entry, None, false, true);
            let acquired = app.semaphore();
            let rendered = app.semaphore();
            let index = app.acquire(0, acquired).unwrap();
            let image = app.swap.get_swapchain_images(app.chain).unwrap()[index as usize];
            let d = &app.device;
            let binding = image
                .get()
                .unwrap()
                .binding(d.handle(), vk::ImageUsageFlags::empty())
                .unwrap();
            let mut ty =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            let gate = d
                .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
                .unwrap();
            app.semaphores.push(gate);
            let event = d
                .create_event(
                    &vk::EventCreateInfo::default().flags(vk::EventCreateFlags::DEVICE_ONLY),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(app.pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let scope = [vk::ImageMemoryBarrier2::default()
                .src_stage_mask(Stage::ALL_COMMANDS)
                .dst_stage_mask(Stage::ALL_COMMANDS)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .old_layout(L::UNDEFINED)
                .new_layout(L::PRESENT_SRC_KHR)
                .image(image)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .layer_count(1)
                        .level_count(1),
                )];
            let dep = vk::DependencyInfo::default().image_memory_barriers(&scope);
            d.begin_command_buffer(cmd, &Default::default()).unwrap();
            d.cmd_set_event2(cmd, event, &dep);
            d.cmd_wait_events2(cmd, &[event], &[dep]);
            d.end_command_buffer(cmd).unwrap();
            let semaphore = |s| {
                vk::SemaphoreSubmitInfo::default()
                    .semaphore(s)
                    .stage_mask(Stage::ALL_COMMANDS)
            };
            let waits = [semaphore(gate).value(1), semaphore(acquired)];
            let signals = [semaphore(rendered)];
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let info = vk::SubmitInfo2::default()
                .wait_semaphore_infos(&waits)
                .signal_semaphore_infos(&signals)
                .command_buffer_infos(&commands);
            d.queue_submit2(app.queue, &[info], vk::Fence::null())
                .unwrap();
            assert_eq!(app.present(app.chain, index, rendered), R::SUCCESS);
            assert!(app.engine.0.lock().unwrap().submitted.is_empty());
            assert!(*binding.layout_at(0).unwrap().lock().unwrap() == L::UNDEFINED);
            assert!(binding.projected.read(binding, 0).unwrap() == (L::PRESENT_SRC_KHR, true));
            if cancel {
                d.handle().get().unwrap().queue.backend.sync().lose();
                assert!(binding.projected.read(binding, 0).unwrap() == (L::UNDEFINED, false));
                assert!(app.engine.0.lock().unwrap().submitted.is_empty());
            } else {
                std::thread::scope(|threads| {
                    threads.spawn(|| {
                        d.signal_semaphore(
                            &vk::SemaphoreSignalInfo::default().semaphore(gate).value(1),
                        )
                        .unwrap()
                    });
                });
                app.idle();
                assert!(binding.projected.read(binding, 0).unwrap() == (L::PRESENT_SRC_KHR, false));
                assert_eq!(app.engine.0.lock().unwrap().submitted.len(), 1);
            }
            d.destroy_event(event, None);
        }
    }
}

#[test]
fn timeline_gate_does_not_prevent_acquire_but_does_delay_presentation() {
    let mut app = App::new(false);
    let acquired = app.semaphore();
    let rendered = app.semaphore();
    unsafe {
        let mut ty =
            vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let gate = app
            .device
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut ty), None)
            .unwrap();
        app.semaphores.push(gate);
        assert_eq!(app.acquire(0, gate), Err(INVALID));
        let values = [1u64 << 35];
        let waits = [gate];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&values);
        let batch = vk::SubmitInfo::default()
            .wait_semaphores(&waits)
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::ALL_COMMANDS])
            .push_next(&mut timeline);
        app.device
            .queue_submit(app.queue, &[batch], vk::Fence::null())
            .unwrap();
        let index = app.acquire(0, acquired).unwrap();
        app.ready(app.transition(index), acquired, rendered)
            .unwrap();
        assert_eq!(app.present(app.chain, index, rendered), R::SUCCESS);
        assert!(app.engine.0.lock().unwrap().submitted.is_empty());
        let f = app.fence();
        assert_eq!(
            app.swap
                .acquire_next_image(app.chain, 0, vk::Semaphore::null(), f),
            Ok((1, false))
        );
        assert!(app.device.get_fence_status(f).unwrap());
        app.device
            .signal_semaphore(
                &vk::SemaphoreSignalInfo::default()
                    .semaphore(gate)
                    .value(values[0]),
            )
            .unwrap();
        app.idle();
        assert_eq!(app.engine.0.lock().unwrap().submitted.len(), 1);
    }
}

#[test]
fn failed_replacement_retires_the_old_chain_and_returns_partial_allocations() {
    let mut app = App::new(false);
    let acquired = app.semaphore();
    let ready = app.semaphore();
    let index = app.acquire(0, acquired).unwrap();
    let cmd = app.transition(index);
    let old = app.chain;
    let engine = app.engine.clone();
    let info = settings(app.surface);
    assert_eq!(
        unsafe { app.swap.create_swapchain(&info, None) },
        Err(R::ERROR_NATIVE_WINDOW_IN_USE_KHR)
    );
    engine.0.lock().unwrap().fail_after = Some(3);
    assert_eq!(
        unsafe { app.swap.create_swapchain(&info.old_swapchain(old), None) },
        Err(R::ERROR_OUT_OF_DEVICE_MEMORY)
    );
    assert_eq!(engine.0.lock().unwrap().registered.len(), 2);
    assert_eq!(engine.0.lock().unwrap().retired.len(), 1);
    assert_eq!(app.acquire(0, ready), Err(STALE));
    // A previously acquired image remains usable until handed back once.
    app.ready(cmd, acquired, ready).unwrap();
    assert_eq!(app.present(old, index, ready), R::SUCCESS);
    app.idle();
    engine.0.lock().unwrap().fail_after = None;
    app.chain = unsafe { app.swap.create_swapchain(&info, None) }.unwrap();
    unsafe { app.swap.destroy_swapchain(old, None) }
    assert_eq!(engine.0.lock().unwrap().registered.len(), 2);
    cycle(&mut app);
    drop(app);
    let mut retired = engine.0.lock().unwrap().retired.clone();
    retired.sort_unstable();
    retired.dedup();
    assert_eq!(retired.len(), 5);
}

#[test]
fn rejected_wait_or_late_bad_index_rolls_back_all_present_reservations() {
    let mut app = App::new(false);
    let wait = app.semaphore();
    let signal = app.semaphore();
    let unused = app.semaphore();
    let i = app.acquire(0, wait).unwrap();
    assert_eq!(app.present(app.chain, i, vk::Semaphore::null()), INVALID);
    app.ready(app.transition(i), wait, signal).unwrap();
    let info = vk::PresentInfoKHR::default();
    unsafe {
        let failed = app.swap.queue_present(
            app.queue,
            &info
                .swapchains(&[app.chain, app.chain])
                .image_indices(&[i, u32::MAX])
                .wait_semaphores(&[signal]),
        );
        assert_eq!(failed, Err(INVALID));
    }
    assert_eq!(app.present(app.chain, i, unused), INVALID);
    assert_eq!(app.present(app.chain, i, signal), R::SUCCESS);
    app.idle();
    assert_eq!(app.engine.0.lock().unwrap().submitted.len(), 1);
}

#[test]
fn synchronous_platform_commits_in_call_and_reports_resize_and_loss() {
    let mut app = App::new(true);
    let acquired = app.semaphore();
    let signal = app.semaphore();
    for _ in 0..16 {
        let i = app.acquire(100_000_000, acquired).unwrap();
        app.ready(app.transition(i), acquired, signal).unwrap();
        assert_eq!(app.present(app.chain, i, signal), R::SUCCESS);
        let mut events = app.engine.0.lock().unwrap();
        let last = *events.submitted.last().unwrap();
        assert!(events.released.insert(last));
    }
    assert_eq!(app.engine.0.lock().unwrap().submitted.len(), 16);
    let i = app.acquire(0, acquired).unwrap();
    app.ready(app.transition(i), acquired, signal).unwrap();
    app.engine.0.lock().unwrap().size = Some([17, 8]);
    assert_eq!(app.present(app.chain, i, signal), STALE);
    app.idle();
    assert_eq!(app.acquire(0, acquired), Err(STALE));
    let replacement = settings(app.surface)
        .old_swapchain(app.chain)
        .image_extent(vk::Extent2D {
            width: 17,
            height: 8,
        });
    let next = unsafe { app.swap.create_swapchain(&replacement, None) }.unwrap();
    unsafe { app.swap.destroy_swapchain(app.chain, None) }
    app.chain = next;
    app.engine.0.lock().unwrap().lost = true;
    assert_eq!(app.acquire(0, acquired), Err(wsi::LOST));
}

#[cfg(target_os = "linux")]
#[test]
#[ignore = "requires a current Linux Vulkan loader with direct driver loading"]
fn loader_wsi06() {
    if std::env::var_os("G31_WSI_TEST_CHILD").is_none() {
        let r = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--ignored",
                "--exact",
                "device::swapchain::tests::loader_wsi06",
                "--nocapture",
            ])
            .env("G31_WSI_TEST_CHILD", "1")
            .env_remove("G31_DIAGNOSTIC")
            .env_remove("G31_RENDER_NODE")
            .env_remove("VK_INSTANCE_LAYERS")
            .env_remove("VK_ADD_DRIVER_FILES")
            .env("VK_DRIVER_FILES", "/nonexistent-test-wsi.json")
            .env("VK_ICD_FILENAMES", "/nonexistent-test-wsi.json")
            .env("VK_LOADER_LAYERS_DISABLE", "~implicit~")
            .status()
            .unwrap();
        assert!(r.success());
        return;
    }
    unsafe extern "C" {
        fn dlopen(path: *const c_char, flags: i32) -> *mut c_void;
        fn dlsym(handle: *mut c_void, name: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> i32;
    }
    // SAFETY: the private ICD is the only supplied driver. No platform
    // objects or application pointers outlive the library.
    unsafe {
        let lib = dlopen(c"libvulkan.so.1".as_ptr(), 2);
        assert!(!lib.is_null());
        let raw = dlsym(lib, c"vkGetInstanceProcAddr".as_ptr());
        assert!(!raw.is_null());
        let entry = ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: std::mem::transmute::<*mut c_void, vk::PFN_vkGetInstanceProcAddr>(
                raw,
            ),
        });
        let drivers = [vk::DirectDriverLoadingInfoLUNARG::default()
            .pfn_get_instance_proc_addr(Some(crate::instance_proc_addr))];
        let mut list = vk::DirectDriverLoadingListLUNARG::default()
            .mode(vk::DirectDriverLoadingModeLUNARG::EXCLUSIVE)
            .drivers(&drivers);
        let mut app = App::open(&entry, Some(&mut list), false);
        render_and_present(&mut app);
        cycle(&mut app);
        drop(app);
        assert_eq!(dlclose(lib), 0);
    }
}
