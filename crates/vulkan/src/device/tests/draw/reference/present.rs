//! CPU oracle for XCB presentation. Xvfb supplies its own display number;
//! the test never connects to the caller's desktop or a system-selected ICD.
use super::*;
use ash::khr::{surface, swapchain, xcb_surface};
use std::{
    ffi::CString,
    io::{BufRead, BufReader},
    os::fd::AsRawFd,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
use x11rb::{
    connection::Connection,
    protocol::xproto::{self, ConnectionExt as _},
    xcb_ffi::{XCBConnection, load_libxcb},
};

const WAIT: Duration = Duration::from_secs(5);
const XY: (i16, i16) = (11, 17);
const FORMAT: vk::Format = vk::Format::B8G8R8A8_UNORM;

struct Server(Child);
impl Server {
    fn start() -> (Self, XCBConnection) {
        load_libxcb().unwrap();
        let mut server = Self(
            Command::new("Xvfb")
                .args([
                    "-displayfd",
                    "1",
                    "-screen",
                    "0",
                    "192x128x24",
                    "-nolisten",
                    "tcp",
                    "-noreset",
                    "-extension",
                    "GLX",
                ])
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .spawn()
                .expect("start private Xvfb"),
        );
        let stdout = server.0.stdout.take().unwrap();
        let mut pipe = libc::pollfd {
            fd: stdout.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: stdout keeps the pipe open until its display number is read.
        assert_eq!(
            unsafe { libc::poll(&mut pipe, 1, WAIT.as_millis() as i32) },
            1
        );
        let mut line = String::new();
        BufReader::new(stdout).read_line(&mut line).unwrap();
        let id = line
            .trim()
            .parse::<u32>()
            .expect("Xvfb readiness notification");
        assert!(server.0.try_wait().unwrap().is_none());
        let display = CString::new(format!(":{id}")).unwrap();
        let (c, screen) = XCBConnection::connect(Some(&display)).unwrap();
        assert_eq!(screen, 0);
        (server, c)
    }
}
impl Drop for Server {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            // SAFETY: signal only the unreaped compositor this test started.
            // SIGTERM lets Xvfb unlink its socket and lock before exit.
            unsafe { libc::kill(self.0.id() as i32, libc::SIGTERM) };
            let start = Instant::now();
            while matches!(self.0.try_wait(), Ok(None)) && start.elapsed() < Duration::from_secs(2)
            {
                std::thread::sleep(Duration::from_millis(5));
            }
            if matches!(self.0.try_wait(), Ok(None)) {
                let _ = self.0.kill();
            }
        }
        let _ = self.0.wait();
    }
}

fn window(c: &XCBConnection, size: [u16; 2]) -> u32 {
    let setup = c.setup();
    let screen = &setup.roots[0];
    assert!(setup.image_byte_order == xproto::ImageOrder::LSB_FIRST);
    assert_eq!(screen.root_depth, 24);
    assert!(
        setup
            .pixmap_formats
            .iter()
            .any(|f| f.depth == 24 && f.bits_per_pixel == 32)
    );
    let visual = screen
        .allowed_depths
        .iter()
        .flat_map(|depth| &depth.visuals)
        .find(|v| v.visual_id == screen.root_visual)
        .unwrap();
    assert_eq!(
        (visual.red_mask, visual.green_mask, visual.blue_mask),
        (0xff0000, 0xff00, 0xff)
    );
    let id = c.generate_id().unwrap();
    let params = xproto::CreateWindowAux::default()
        .background_pixel(0)
        .override_redirect(1);
    c.create_window(
        24,
        id,
        screen.root,
        XY.0,
        XY.1,
        size[0],
        size[1],
        0,
        xproto::WindowClass::INPUT_OUTPUT,
        screen.root_visual,
        &params,
    )
    .unwrap()
    .check()
    .unwrap();
    c.map_window(id).unwrap().check().unwrap();
    assert!(
        c.get_window_attributes(id)
            .unwrap()
            .reply()
            .unwrap()
            .map_state
            == xproto::MapState::VIEWABLE
    );
    id
}

fn visible(c: &XCBConnection, window: u32, size: [u16; 2], rgb: u32) {
    let geometry = c.get_geometry(window).unwrap().reply().unwrap();
    assert_eq!((geometry.x, geometry.y), XY);
    assert_eq!([geometry.width, geometry.height], size);
    let start = Instant::now();
    loop {
        // Read the parent screen, not a swapchain image or the backing pixmap.
        let image = c
            .get_image(
                xproto::ImageFormat::Z_PIXMAP,
                geometry.root,
                XY.0,
                XY.1,
                size[0],
                size[1],
                u32::MAX,
            )
            .unwrap()
            .reply()
            .unwrap();
        assert_eq!(image.depth, 24);
        let (pixels, tail) = image.data.as_chunks::<4>();
        assert!(tail.is_empty());
        assert_eq!(pixels.len(), usize::from(size[0]) * usize::from(size[1]));
        let wrong = pixels
            .iter()
            .enumerate()
            .find(|(_, bytes)| u32::from_le_bytes(**bytes) & 0x00ff_ffff != rgb);
        if wrong.is_none() {
            break;
        }
        assert!(
            start.elapsed() < WAIT,
            "expected root RGB {rgb:06x}, first mismatch {wrong:?}"
        );
        std::thread::sleep(Duration::from_millis(4));
    }
}

struct Presenter<'a> {
    d: &'a ash::Device,
    connection: &'a XCBConnection,
    window: u32,
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
    platform: surface::Instance,
    swaps: swapchain::Device,
    queue: vk::Queue,
}

impl Presenter<'_> {
    unsafe fn present(&self, old: vk::SwapchainKHR, size: [u16; 2], rgb: u32) -> vk::SwapchainKHR {
        // SAFETY: all handles belong to this private test instance and queue.
        // Each generation owns its own semaphores and a one-shot command.
        unsafe {
            let d = self.d;
            let caps = self
                .platform
                .get_physical_device_surface_capabilities(self.physical, self.surface)
                .unwrap();
            let extent = caps.current_extent;
            assert_eq!([extent.width, extent.height], size.map(u32::from));
            assert!(
                caps.supported_usage_flags
                    .contains(vk::ImageUsageFlags::TRANSFER_DST)
            );
            let count = caps.min_image_count.max(2);
            assert!(caps.max_image_count == 0 || count <= caps.max_image_count);
            let alpha = [
                vk::CompositeAlphaFlagsKHR::OPAQUE,
                vk::CompositeAlphaFlagsKHR::INHERIT,
            ]
            .into_iter()
            .find(|a| caps.supported_composite_alpha.contains(*a))
            .unwrap();
            let info = vk::SwapchainCreateInfoKHR::default()
                .surface(self.surface)
                .min_image_count(count)
                .image_format(FORMAT)
                .image_color_space(vk::ColorSpaceKHR::SRGB_NONLINEAR)
                .image_extent(extent)
                .image_array_layers(1)
                .image_usage(vk::ImageUsageFlags::TRANSFER_DST)
                .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
                .pre_transform(caps.current_transform)
                .composite_alpha(alpha)
                .present_mode(vk::PresentModeKHR::FIFO)
                .clipped(true)
                .old_swapchain(old);
            let swap = self.swaps.create_swapchain(&info, None).unwrap();
            if !old.is_null() {
                self.swaps.destroy_swapchain(old, None);
            }
            let images = self.swaps.get_swapchain_images(swap).unwrap();
            let sem = vk::SemaphoreCreateInfo::default();
            let available = d.create_semaphore(&sem, None).unwrap();
            let rendered = d.create_semaphore(&sem, None).unwrap();
            let (index, _) = self
                .swaps
                .acquire_next_image(swap, WAIT.as_nanos() as u64, available, vk::Fence::null())
                .unwrap();
            let image = images[index as usize];
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default().queue_family_index(0),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            d.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
            .unwrap();
            let barrier = vk::ImageMemoryBarrier2::default()
                .image(image)
                .subresource_range(range())
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier
                    .old_layout(L::UNDEFINED)
                    .new_layout(L::TRANSFER_DST_OPTIMAL)
                    .dst_stage_mask(Stage::CLEAR)
                    .dst_access_mask(Access::TRANSFER_WRITE)]),
            );
            let color = vk::ClearColorValue {
                float32: [
                    ((rgb >> 16) & 255) as f32 / 255.,
                    ((rgb >> 8) & 255) as f32 / 255.,
                    (rgb & 255) as f32 / 255.,
                    1.,
                ],
            };
            d.cmd_clear_color_image(cmd, image, L::TRANSFER_DST_OPTIMAL, &color, &[range()]);
            d.cmd_pipeline_barrier2(
                cmd,
                &vk::DependencyInfo::default().image_memory_barriers(&[barrier
                    .old_layout(L::TRANSFER_DST_OPTIMAL)
                    .new_layout(L::PRESENT_SRC_KHR)
                    .src_stage_mask(Stage::CLEAR)
                    .src_access_mask(Access::TRANSFER_WRITE)]),
            );
            d.end_command_buffer(cmd).unwrap();
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(cmd)];
            let waits = [vk::SemaphoreSubmitInfo::default()
                .semaphore(available)
                .stage_mask(Stage::ALL_COMMANDS)];
            let signals = [vk::SemaphoreSubmitInfo::default()
                .semaphore(rendered)
                .stage_mask(Stage::ALL_COMMANDS)];
            d.queue_submit2(
                self.queue,
                &[vk::SubmitInfo2::default()
                    .command_buffer_infos(&commands)
                    .wait_semaphore_infos(&waits)
                    .signal_semaphore_infos(&signals)],
                vk::Fence::null(),
            )
            .unwrap();
            self.swaps
                .queue_present(
                    self.queue,
                    &vk::PresentInfoKHR::default()
                        .wait_semaphores(&[rendered])
                        .swapchains(&[swap])
                        .image_indices(&[index]),
                )
                .unwrap();
            d.queue_wait_idle(self.queue).unwrap();
            // Do not retire the presentation semaphore merely because the
            // queue became idle. Observe this generation on screen first.
            visible(self.connection, self.window, size, rgb);
            d.destroy_command_pool(pool, None);
            d.destroy_semaphore(rendered, None);
            d.destroy_semaphore(available, None);
            swap
        }
    }
}

#[test]
#[ignore = "isolated Xvfb plus Lavapipe and validation; no G31 or physical display"]
fn software_present_reference() {
    assert_eq!(std::env::var("G31_TEST_XVFB").as_deref(), Ok("1"));
    reference(
        "device::tests::draw::reference::present::software_present_reference",
        &[surface::NAME.as_ptr(), xcb_surface::NAME.as_ptr()],
        |entry, instance, physical, name| unsafe {
            let (_server, c) = Server::start();
            let first = [64, 48];
            let second = [111, 73];
            let id = window(&c, first);
            let connection = c.get_raw_xcb_connection().cast();
            let xcb = xcb_surface::Instance::new(entry, instance);
            assert_eq!(
                (xcb.fp().get_physical_device_xcb_presentation_support_khr)(
                    physical,
                    0,
                    connection,
                    c.setup().roots[0].root_visual
                ),
                vk::TRUE
            );
            let surface = xcb
                .create_xcb_surface(
                    &vk::XcbSurfaceCreateInfoKHR::default()
                        .connection(connection)
                        .window(id),
                    None,
                )
                .unwrap();
            let platform = surface::Instance::new(entry, instance);
            assert!(
                platform
                    .get_physical_device_surface_support(physical, 0, surface)
                    .unwrap()
            );
            assert!(
                platform
                    .get_physical_device_surface_formats(physical, surface)
                    .unwrap()
                    .iter()
                    .any(|f| f.format == FORMAT
                        && f.color_space == vk::ColorSpaceKHR::SRGB_NONLINEAR)
            );
            let queues = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.])];
            let extensions = [swapchain::NAME.as_ptr()];
            let mut features = vk::PhysicalDeviceVulkan13Features::default().synchronization2(true);
            let d = instance
                .create_device(
                    physical,
                    &vk::DeviceCreateInfo::default()
                        .queue_create_infos(&queues)
                        .enabled_extension_names(&extensions)
                        .push_next(&mut features),
                    None,
                )
                .unwrap();
            let presenter = Presenter {
                d: &d,
                connection: &c,
                window: id,
                physical,
                surface,
                platform,
                queue: d.get_device_queue(0, 0),
                swaps: swapchain::Device::new(instance, &d),
            };
            let swap = presenter.present(vk::SwapchainKHR::null(), first, 0xff0000);
            c.configure_window(
                id,
                &xproto::ConfigureWindowAux::new()
                    .width(u32::from(second[0]))
                    .height(u32::from(second[1])),
            )
            .unwrap()
            .check()
            .unwrap();
            let replaced = presenter.present(swap, second, 0x00ffff);
            presenter.swaps.destroy_swapchain(replaced, None);
            d.destroy_device(None);
            presenter.platform.destroy_surface(surface, None);
            c.destroy_window(id).unwrap().check().unwrap();
            eprintln!(
                "software reference {name}, XCB FIFO screen pixels verified at 64x48 and 111x73 after swapchain replacement"
            );
        },
    );
}
