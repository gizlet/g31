//! Capture at the last private ABI call, after the real shader compiler has
//! linked both SPIR-V stages. Never produce pixels or read mock BOs as DRM.
use super::*;
use g31_abi::{Graphics, GraphicsDraw};
#[derive(Debug, PartialEq, Eq)]
struct Draw {
    vertex: u64,
    stride: u32,
    count: u32,
    target: u64,
    pitch: u32,
    extent: [u32; 2],
    bgra: bool,
    load: Option<[u8; 4]>,
}
static LOGGED: Mutex<Vec<Draw>> = Mutex::new(Vec::new());

unsafe extern "C" fn submit(_: Token, program: Token, info: *const GraphicsDraw) -> Token {
    let Some(info) = (unsafe { info.as_ref() }) else {
        return ptr::null_mut();
    };
    if info.target.is_null()
        || info.vertices == info.target
        || program.is_null() != (info.vertex_count == 0)
        || info.vertices.is_null() != program.is_null()
    {
        return ptr::null_mut();
    }
    LOGGED.lock().unwrap().push(Draw {
        vertex: info.vertex_offset,
        stride: info.vertex_stride,
        count: info.vertex_count,
        target: info.target_offset,
        pitch: info.row_pitch,
        extent: [info.width, info.height],
        bgra: info.bgra != 0,
        load: unsafe { info.clear.cast::<[u8; 4]>().as_ref() }.copied(),
    });
    LIVE.fetch_add(1, Ordering::SeqCst);
    Box::into_raw(Box::new(false)).cast()
}
pub(super) extern "C" fn table() -> *const Graphics {
    static GRAPHICS: OnceLock<Graphics> = OnceLock::new();
    GRAPHICS.get_or_init(|| {
        let api = unsafe { &*(core().graphics)() };
        Graphics {
            compile: api.compile,
            destroy: api.destroy,
            submit,
        }
    })
}
pub(super) unsafe fn exercise(device: vk::Device, gpa: vk::PFN_vkGetDeviceProcAddr, dynamic: bool) {
    for name in [
        c"vkCreateGraphicsPipelines",
        c"vkCmdDraw",
        c"vkCmdBeginRendering",
        c"vkCmdBeginRenderPass",
    ] {
        assert!(
            unsafe { gpa(device, name.as_ptr()) }.is_some(),
            "missing {name:?}"
        );
    }
    let api = unsafe {
        ash::Device::load_with(
            |n| gpa(device, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        )
    };
    super::super::draw::exercise(&api, dynamic, false, 1);
    let got = std::mem::take(&mut *LOGGED.lock().unwrap());
    assert_eq!(
        got,
        [Draw {
            vertex: 56,
            stride: 12,
            count: 3,
            target: 64,
            pitch: 64,
            extent: [16, 8],
            bgra: dynamic,
            load: Some([0, 255, 0, 255])
        }]
    );
    unsafe { api.destroy_device(None) };
}
