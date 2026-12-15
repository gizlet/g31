use super::*;
#[cfg(target_os = "linux")]
mod wire;
use wayland_client::{
    Dispatch, Proxy, QueueHandle,
    globals::{GlobalListContents, registry_queue_init},
    protocol::{
        wl_callback::{self, WlCallback},
        wl_compositor::WlCompositor,
        wl_registry::{self, WlRegistry},
        wl_surface::WlSurface,
    },
};

#[test]
fn only_explicit_linear_pairs_allow_matching_alpha_modes() {
    let pair = |code| (u32::from_le_bytes(code), 0);
    assert!(choose(&[]).is_err());
    assert!(choose(&[(pair(*b"XR24").0, 0x00ff_ffff_ffff_ffff)]).is_err());
    assert!(choose(&[pair(*b"RG16")]).is_err());
    let caps = choose(&[pair(*b"AB24"), pair(*b"XR24"), pair(*b"AR24")]).unwrap();
    assert!(caps.format == Format::B8G8R8A8_UNORM && caps.extent.is_none());
    assert!(caps.alpha == Alpha::OPAQUE | Alpha::PRE_MULTIPLIED);
    assert!(fourcc(caps.format, caps.alpha).is_err());
    let rgba = choose(&[pair(*b"AB24")]).unwrap();
    assert!(rgba.format == Format::R8G8B8A8_UNORM);
    assert!(rgba.alpha == Alpha::PRE_MULTIPLIED);
}

#[derive(Default)]
struct App(usize);
impl Dispatch<WlRegistry, GlobalListContents> for App {
    fn event(
        _: &mut Self,
        _: &WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}
impl Dispatch<WlCallback, ()> for App {
    fn event(
        s: &mut Self,
        _: &WlCallback,
        _: wl_callback::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
        s.0 += 1;
    }
}
wayland_client::delegate_noop!(App:WlCompositor);
wayland_client::delegate_noop!(App:ignore WlSurface);

fn foreign(app: &Connection, surface: &WlSurface) -> vk::WaylandSurfaceCreateInfoKHR<'static> {
    vk::WaylandSurfaceCreateInfoKHR::default()
        .display(app.backend().display_ptr().cast())
        .surface(surface.id().as_ptr().cast())
}

#[test]
#[ignore = "needs a dedicated Weston headless noop compositor with no linux-dmabuf"]
fn headless_refuses_dma_import_without_stealing_application_events() {
    let app = Connection::connect_to_env().unwrap();
    let other = Connection::connect_to_env().unwrap();
    let (globals, mut queue) = registry_queue_init::<App>(&app).unwrap();
    let compositor = globals
        .bind::<WlCompositor, _, _>(&queue.handle(), 3..=5, ())
        .unwrap();
    let surface = compositor.create_surface(&queue.handle(), ());
    let callback = app.display().sync(&queue.handle(), ());
    app.flush().unwrap();
    // SAFETY: both connections and the application surface are live until
    // the last foreign backend has been dropped.
    unsafe {
        assert!(matches!(create(&foreign(&other, &surface)), Err(LOST)));
        assert!(matches!(
            create(&foreign(&app, &surface)),
            Err(R::ERROR_INITIALIZATION_FAILED)
        ));
    }
    let mut state = App::default();
    queue.dispatch_pending(&mut state).unwrap();
    assert_eq!(state.0, 1);
    assert!(!callback.is_alive());
    assert!(surface.is_alive());
    surface.destroy();
    queue.roundtrip(&mut state).unwrap();
    assert_eq!(state.0, 1);
}
