use super::*;

pub(super) fn lookup(enabled: u16, name: &[u8]) -> vk::PFN_vkVoidFunction {
    match name {
        b"vkGetPhysicalDeviceSurfaceSupportKHR" => {
            entry!(support, vk::PFN_vkGetPhysicalDeviceSurfaceSupportKHR)
        }
        b"vkGetPhysicalDeviceSurfaceCapabilitiesKHR" => entry!(
            capabilities,
            vk::PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR
        ),
        b"vkGetPhysicalDeviceSurfaceFormatsKHR" => {
            entry!(formats, vk::PFN_vkGetPhysicalDeviceSurfaceFormatsKHR)
        }
        b"vkGetPhysicalDeviceSurfacePresentModesKHR" => {
            entry!(modes, vk::PFN_vkGetPhysicalDeviceSurfacePresentModesKHR)
        }
        b"vkGetPhysicalDevicePresentRectanglesKHR" => {
            entry!(rectangles, vk::PFN_vkGetPhysicalDevicePresentRectanglesKHR)
        }
        b"vkGetPhysicalDeviceWaylandPresentationSupportKHR" if enabled & WAYLAND != 0 => {
            entry!(wl, vk::PFN_vkGetPhysicalDeviceWaylandPresentationSupportKHR)
        }
        b"vkGetPhysicalDeviceXcbPresentationSupportKHR" if enabled & XCB != 0 => {
            entry!(xcb, vk::PFN_vkGetPhysicalDeviceXcbPresentationSupportKHR)
        }
        b"vkGetPhysicalDeviceXlibPresentationSupportKHR" if enabled & XLIB != 0 => {
            entry!(xlib, vk::PFN_vkGetPhysicalDeviceXlibPresentationSupportKHR)
        }
        _ => None,
    }
}

unsafe fn supported<'a>(device: vk::PhysicalDevice, family: u32) -> Option<&'a Render> {
    let p = unsafe { physical::get(device) }?;
    (p.wsi && family == 0).then_some(p.render.as_ref())
}
unsafe extern "system" fn wl(
    d: vk::PhysicalDevice,
    family: u32,
    display: *mut vk::wl_display,
) -> u32 {
    unsafe {
        supported(d, family)
            .is_some_and(|r| !display.is_null() && wayland::support(r, display))
            .into()
    }
}
unsafe extern "system" fn xcb(
    d: vk::PhysicalDevice,
    family: u32,
    conn: *mut vk::xcb_connection_t,
    id: vk::xcb_visualid_t,
) -> u32 {
    unsafe {
        supported(d, family)
            .is_some_and(|r| !conn.is_null() && x11::xcb_support(r, conn, id))
            .into()
    }
}
unsafe extern "system" fn xlib(
    d: vk::PhysicalDevice,
    family: u32,
    display: *mut vk::Display,
    id: vk::VisualID,
) -> u32 {
    unsafe {
        supported(d, family)
            .is_some_and(|r| !display.is_null() && x11::xlib_support(r, display, id))
            .into()
    }
}
unsafe fn query(d: vk::PhysicalDevice, s: vk::SurfaceKHR) -> Result<Caps> {
    let r = unsafe { supported(d, 0) }.ok_or(LOST)?;
    let surface = unsafe { swapchain::get_surface(s, r) }?;
    surface.caps(r)
}
unsafe extern "system" fn support(
    d: vk::PhysicalDevice,
    family: u32,
    s: vk::SurfaceKHR,
    out: *mut u32,
) -> vk::Result {
    if out.is_null() || !out.is_aligned() {
        return INVALID;
    }
    unsafe { out.write(0) };
    if family != 0 {
        return vk::Result::SUCCESS;
    }
    match unsafe { query(d, s) } {
        Ok(_) => {
            unsafe { out.write(1) };
            vk::Result::SUCCESS
        }
        Err(
            vk::Result::ERROR_FORMAT_NOT_SUPPORTED
            | vk::Result::ERROR_FEATURE_NOT_PRESENT
            | INVALID,
        ) => vk::Result::SUCCESS,
        Err(e) => e,
    }
}
fn extent(size: [u32; 2]) -> vk::Extent2D {
    vk::Extent2D {
        width: size[0],
        height: size[1],
    }
}
unsafe extern "system" fn capabilities(
    d: vk::PhysicalDevice,
    s: vk::SurfaceKHR,
    out: *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result {
    if out.is_null() || !out.is_aligned() {
        return INVALID;
    }
    let c = match unsafe { query(d, s) } {
        Ok(c) => c,
        Err(e) => return e,
    };
    // Wayland lets the application choose its extent. A native X window or
    // directly acquired display instead fixes the size of every image.
    let props = vk::SurfaceCapabilitiesKHR {
        min_image_count: MIN_IMAGES,
        max_image_count: MAX_IMAGES,
        current_extent: extent(c.extent.unwrap_or([u32::MAX; 2])),
        min_image_extent: extent(c.extent.unwrap_or([1; 2])),
        max_image_extent: extent(c.extent.unwrap_or([16384; 2])),
        max_image_array_layers: 1,
        supported_transforms: vk::SurfaceTransformFlagsKHR::IDENTITY,
        current_transform: vk::SurfaceTransformFlagsKHR::IDENTITY,
        supported_composite_alpha: c.alpha,
        supported_usage_flags: USAGE,
    };
    unsafe { out.write(props) };
    vk::Result::SUCCESS
}
unsafe extern "system" fn formats(
    d: vk::PhysicalDevice,
    s: vk::SurfaceKHR,
    n: *mut u32,
    out: *mut vk::SurfaceFormatKHR,
) -> vk::Result {
    let c = match unsafe { query(d, s) } {
        Ok(c) => c,
        Err(e) => return e,
    };
    unsafe {
        enumerate(
            n,
            out,
            std::iter::once(vk::SurfaceFormatKHR {
                format: c.format,
                color_space: vk::ColorSpaceKHR::SRGB_NONLINEAR,
            }),
        )
    }
}
unsafe extern "system" fn modes(
    d: vk::PhysicalDevice,
    s: vk::SurfaceKHR,
    n: *mut u32,
    out: *mut vk::PresentModeKHR,
) -> vk::Result {
    if let Err(e) = unsafe { query(d, s) } {
        return e;
    }
    let render = match unsafe { supported(d, 0) } {
        Some(r) => r,
        None => return LOST,
    };
    let mailbox = match unsafe { swapchain::get_surface(s, render) } {
        Ok(s) => s.mailbox,
        Err(e) => return e,
    };
    unsafe {
        enumerate(
            n,
            out,
            std::iter::once(vk::PresentModeKHR::FIFO)
                .chain(mailbox.then_some(vk::PresentModeKHR::MAILBOX)),
        )
    }
}
unsafe extern "system" fn rectangles(
    d: vk::PhysicalDevice,
    s: vk::SurfaceKHR,
    n: *mut u32,
    out: *mut vk::Rect2D,
) -> vk::Result {
    let c = match unsafe { query(d, s) } {
        Ok(c) => c,
        Err(e) => return e,
    };
    let rect = vk::Rect2D::default().extent(extent(c.extent.unwrap_or([16384; 2])));
    unsafe { enumerate(n, out, std::iter::once(rect)) }
}
