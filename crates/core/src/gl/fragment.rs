//! Fragment output bindings are requests for the next successful link.
//! Program queries and recorded variants use that link's immutable locations.
use super::{dispatch::current, objects::*};
use std::{
    collections::HashMap,
    ffi::{CStr, c_char, c_void},
};

#[derive(Default)]
pub(super) struct Bindings(HashMap<String, (u32, u32)>);

impl Bindings {
    pub fn bind(&mut self, slot: u32, index: u32, name: &[u8]) -> Result<()> {
        if slot >= 8 || index > 1 || index == 1 && slot != 0 {
            return Err(INVALID_VALUE);
        }
        if name.starts_with(b"gl_") {
            return Err(INVALID_OPERATION);
        }
        // Names that cannot occur in a shader cannot become active.
        let Ok(name) = std::str::from_utf8(name) else {
            return Ok(());
        };
        if let Some(old) = self.0.get_mut(name) {
            *old = (slot, index);
        } else {
            let mut key = String::new();
            key.try_reserve_exact(name.len())
                .map_err(|_| OUT_OF_MEMORY)?;
            key.push_str(name);
            self.0.try_reserve(1).map_err(|_| OUT_OF_MEMORY)?;
            self.0.insert(key, (slot, index));
        }
        Ok(())
    }
    pub fn requests(&self) -> std::result::Result<Vec<(&str, u32, u32)>, String> {
        let mut list = Vec::new();
        list.try_reserve_exact(self.0.len())
            .map_err(|_| "fragment binding allocation failed".to_owned())?;
        list.extend(
            self.0
                .iter()
                .map(|(name, &(slot, index))| (name.as_str(), slot, index)),
        );
        Ok(list)
    }
}

unsafe fn request(
    program: u32,
    slot: u32,
    index: Option<u32>,
    name: *const c_char,
    allow_es: bool,
) {
    current(|c| {
        if (!allow_es && c.client != Client::Desktop)
            || c.legacy.in_begin()
            || (index.is_some() && c.compatibility)
        {
            return Err(INVALID_OPERATION);
        }
        if name.is_null() || slot >= 8 || index.is_some_and(|i| i > 1) {
            return Err(INVALID_VALUE);
        }
        if index == Some(1) && slot != 0 {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the application provides one terminated name through this call.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        lock(&c.objects).bind_output(program, slot, index.unwrap_or(0), name)
    })
}
unsafe extern "C" fn bind(program: u32, slot: u32, name: *const c_char) {
    unsafe { request(program, slot, None, name, false) }
}
unsafe extern "C" fn bind_ext(program: u32, slot: u32, name: *const c_char) {
    unsafe { request(program, slot, None, name, true) }
}
unsafe extern "C" fn indexed(program: u32, slot: u32, index: u32, name: *const c_char) {
    unsafe { request(program, slot, Some(index), name, true) }
}
unsafe extern "C" fn location<const INDEX: bool>(program: u32, name: *const c_char) -> i32 {
    current(|c| {
        if c.legacy.in_begin() || (INDEX && c.compatibility) {
            return Err(INVALID_OPERATION);
        }
        if name.is_null() {
            return Err(INVALID_VALUE);
        }
        let table = lock(&c.objects);
        let link = table.program(program)?;
        if link.local_size().is_some() {
            return Ok(None);
        }
        let binary = link.binary()?;
        // SAFETY: a GL name remains live for the duration of this query.
        let name = unsafe { CStr::from_ptr(name) }.to_bytes();
        Ok(binary.indexed_targets().find_map(|(slot, index, n)| {
            (n.as_bytes() == name).then_some(if INDEX {
                i32::from(index)
            } else {
                i32::from(slot)
            })
        }))
    })
    .unwrap_or(-1)
}
unsafe extern "C" fn resource_location_index(
    program: u32,
    interface: u32,
    name: *const c_char,
) -> i32 {
    if interface != 0x92e4 {
        super::dispatch::record_error(0x500);
        return -1;
    }
    unsafe { location::<true>(program, name) }
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glBindFragDataLocation" => bind as _,
        b"glBindFragDataLocationEXT" => bind_ext as _,
        b"glBindFragDataLocationIndexed" | b"glBindFragDataLocationIndexedEXT" => indexed as _,
        b"glGetFragDataLocation" | b"glGetFragDataLocationEXT" => location::<false> as _,
        b"glGetFragDataIndex" | b"glGetFragDataIndexEXT" => location::<true> as _,
        b"glGetProgramResourceLocationIndex" | b"glGetProgramResourceLocationIndexEXT" => {
            resource_location_index as _
        }
        _ => std::ptr::null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::table;
    use std::ffi::CString;
    use std::sync::Arc;
    const CORE: u32 = 0x30a2;
    const COMPAT: u32 = g31_abi::DESKTOP_COMPAT;

    macro_rules! gl {
        ($name:literal,$ty:ty) => {{
            let addr = ((*table()).get_proc)($name.as_ptr());
            assert!(!addr.is_null(), "missing {:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(addr)
        }};
    }
    type Bind = unsafe extern "C" fn(u32, u32, *const c_char);
    type Query = unsafe extern "C" fn(u32, *const c_char) -> i32;
    type Gen = unsafe extern "C" fn(i32, *mut u32);

    struct Session(g31_abi::Handle);
    impl Session {
        fn open(client: u32) -> Self {
            // SAFETY: own a host-only context for this test thread.
            unsafe {
                let api = &*table();
                let handle = (api.create)(client, std::ptr::null_mut());
                assert!(!handle.is_null() && (api.bind)(handle));
                Self(handle)
            }
        }
    }
    impl Drop for Session {
        fn drop(&mut self) {
            // SAFETY: release the binding before its last external owner.
            unsafe {
                ((*table()).unbind)(self.0);
                ((*table()).destroy)(self.0);
            }
        }
    }

    fn program(vertex: &str, fragment: &str) -> u32 {
        // SAFETY: resolve actual C signatures and keep shader strings
        // alive through glShaderSource. Attached shaders outlive deletion.
        unsafe {
            let p = gl!(c"glCreateProgram", extern "C" fn() -> u32)();
            for (stage, text) in [(0x8b31, vertex), (0x8b30, fragment)] {
                let shader = gl!(c"glCreateShader", extern "C" fn(u32) -> u32)(stage);
                let source = CString::new(text).unwrap();
                gl!(
                    c"glShaderSource",
                    unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32)
                )(shader, 1, &source.as_ptr(), std::ptr::null());
                gl!(c"glCompileShader", extern "C" fn(u32))(shader);
                let mut ok = 0;
                gl!(c"glGetShaderiv", unsafe extern "C" fn(u32, u32, *mut i32))(
                    shader, 0x8b81, &mut ok,
                );
                assert_eq!(ok, 1, "{text}");
                gl!(c"glAttachShader", extern "C" fn(u32, u32))(p, shader);
                gl!(c"glDeleteShader", extern "C" fn(u32))(shader);
            }
            p
        }
    }
    fn link(p: u32, success: bool) {
        // SAFETY: one result word for GL_LINK_STATUS.
        unsafe {
            gl!(c"glLinkProgram", extern "C" fn(u32))(p);
            let mut ok = -1;
            gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32))(p, 0x8b82, &mut ok);
            assert_eq!(ok, i32::from(success));
            if success {
                gl!(c"glUseProgram", extern "C" fn(u32))(p);
            }
        }
    }
    fn packet() -> Recorded {
        current(|c| c.record().map(Some)).expect("installed draw")
    }

    #[test]
    fn successful_relink_alone_changes_fragment_and_attribute_locations() {
        let _session = Session::open(CORE);
        let p = program(
            "#version 330 core
            in vec2 p;out float gl_ClipDistance[1];
            void main(){gl_Position=vec4(p,0.0,1.0);gl_ClipDistance[0]=p.x;}",
            "#version 330 core
            uniform vec4 gain;layout(location=4) out vec4 declared;
            out vec4 request;out vec4 automatic;out vec4 dead;
            void main(){declared=gain;automatic=vec4(0.25);request=gain.abgr;}",
        );
        // SAFETY: each string is terminated, only the current program and
        // TLS context are used. Query outputs are scalar return values.
        unsafe {
            let bind = gl!(c"glBindFragDataLocation", Bind);
            let bind_input = gl!(c"glBindAttribLocation", Bind);
            let place = gl!(c"glGetFragDataLocation", Query);
            let index = gl!(c"glGetFragDataIndex", Query);
            let error = gl!(c"glGetError", extern "C" fn() -> u32);
            assert_eq!(place(p, c"request".as_ptr()), -1);
            assert_eq!(error(), INVALID_OPERATION);
            bind(p, 8, c"request".as_ptr());
            assert_eq!(error(), INVALID_VALUE);
            bind(p, 1, c"gl_reserved".as_ptr());
            assert_eq!(error(), INVALID_OPERATION);
            bind_input(p, 3, c"p".as_ptr());
            bind(p, 7, c"declared".as_ptr());
            bind(p, 2, c"request".as_ptr());
            bind(p, 2, c"dead".as_ptr());
            link(p, true);
            for (name, loc) in [
                (c"declared", 4),
                (c"request", 2),
                (c"automatic", 0),
                (c"dead", -1),
                (c"unknown", -1),
            ] {
                assert_eq!(place(p, name.as_ptr()), loc);
                assert_eq!(index(p, name.as_ptr()), if loc >= 0 { 0 } else { -1 });
            }
            gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(0, 0.5, 0.25, 0., 1.);
            let before = packet();
            assert_eq!(before.program.output_mask(), 0x15);
            assert_eq!(before.locations[0], 3);
            bind_input(p, 7, c"p".as_ptr());
            bind(p, 4, c"request".as_ptr());
            assert_eq!(place(p, c"request".as_ptr()), 2);
            assert_eq!(error(), 0);
            link(p, false);
            assert_eq!(place(p, c"request".as_ptr()), -1);
            assert_eq!(error(), INVALID_OPERATION);
            gl!(c"glEnable", extern "C" fn(u32))(0x3000);
            let clipped = packet();
            assert_eq!(clipped.locations[0], 3);
            assert_eq!(clipped.program.clip_distance_mask(), 1);
            assert_eq!(clipped.program.output_mask(), 0x15);
            assert_eq!(clipped.values, [0.5, 0.25, 0., 1.]);
            let indexed = gl!(
                c"glBindFragDataLocationIndexed",
                unsafe extern "C" fn(u32, u32, u32, *const c_char)
            );
            indexed(p, 6, 0, c"request".as_ptr());
            link(p, true);
            let after = packet();
            assert_eq!(place(p, c"request".as_ptr()), 6);
            assert_eq!(after.program.output_mask(), 0x51);
            assert_eq!(after.locations[0], 7);
            assert_eq!(after.values, [0.; 4]);
            assert_eq!(before.values, clipped.values);
            assert_eq!(error(), 0);
        }
    }

    #[test]
    fn indexed_rebinding_and_failed_relink_preserve_the_installed_pair() {
        let _session = Session::open(CORE);
        let p = program(
            "#version 330 core
            in vec2 p;out float gl_ClipDistance[1];
            void main(){gl_Position=vec4(p,0.0,1.0);gl_ClipDistance[0]=p.x;}",
            "#version 330 core
            uniform vec4 inputColor;out vec4 base;out vec4 factors;
            void main(){factors=inputColor.abgr;base=inputColor;}",
        );
        // SAFETY: each PFN uses the corresponding C signature. All source
        // names are live and NUL terminated for the duration of each call.
        unsafe {
            let bind = gl!(c"glBindFragDataLocation", Bind);
            let indexed = gl!(
                c"glBindFragDataLocationIndexed",
                unsafe extern "C" fn(u32, u32, u32, *const c_char)
            );
            let place = gl!(c"glGetFragDataLocation", Query);
            let index = gl!(c"glGetFragDataIndex", Query);
            let error = gl!(c"glGetError", extern "C" fn() -> u32);
            let a = c"base".as_ptr();
            let b = c"factors".as_ptr();
            bind(p, 0, a);
            indexed(p, 0, 1, b);
            for (slot, source) in [(1, 1), (8, 0), (0, 2), (0, u32::MAX)] {
                indexed(p, slot, source, b);
                assert_eq!(error(), INVALID_VALUE);
            }
            indexed(p, 0, 1, c"gl_reserved".as_ptr());
            assert_eq!(error(), INVALID_OPERATION);
            link(p, true);
            assert_eq!(
                [place(p, a), place(p, b), index(p, a), index(p, b)],
                [0, 0, 0, 1]
            );
            assert_eq!(error(), 0);
            gl!(c"glUniform4f", extern "C" fn(i32, f32, f32, f32, f32))(0, 0.25, 0.5, 0.75, 1.);
            let first = packet();
            assert!(first.program.dual_source());
            assert_eq!(first.program.output_mask(), 1);
            bind(p, 1, a);
            assert_eq!(index(p, b), 1);
            link(p, false);
            assert_eq!(index(p, b), -1);
            assert_eq!(error(), INVALID_OPERATION);
            gl!(c"glEnable", extern "C" fn(u32))(0x3000);
            let clipped = packet();
            assert!(clipped.program.dual_source());
            assert_eq!(clipped.program.clip_distance_mask(), 1);
            assert_eq!(clipped.values, [0.25, 0.5, 0.75, 1.]);
            assert!(
                clipped
                    .program
                    .indexed_targets()
                    .eq(first.program.indexed_targets())
            );
            // Ordinary binding must replace the old index as well as the
            // location. The new link now has two separate render targets.
            bind(p, 0, b);
            link(p, true);
            assert_eq!(
                [place(p, a), place(p, b), index(p, a), index(p, b)],
                [1, 0, 0, 0]
            );
            let next = packet();
            assert!(!next.program.dual_source());
            assert_eq!(next.program.output_mask(), 3);
            assert!(next.program.blend_return(0) > next.program.fragment_entry());
            assert_eq!(next.values, [0.; 4]);
            indexed(p, 0, 1, a);
            link(p, true);
            assert_eq!([index(p, a), index(p, b)], [1, 0]);
            assert_eq!(error(), 0);
        }
    }

    #[test]
    fn shader_locations_override_api_indices_and_old_syntax_can_bind_a_secondary() {
        let _session = Session::open(CORE);
        // SAFETY: all command names and both variables are C literals.
        unsafe {
            let bind = gl!(c"glBindFragDataLocation", Bind);
            let indexed = gl!(
                c"glBindFragDataLocationIndexed",
                unsafe extern "C" fn(u32, u32, u32, *const c_char)
            );
            let get = gl!(c"glGetFragDataIndex", Query);
            let a = c"base".as_ptr();
            let b = c"factor".as_ptr();
            for version in ["130", "140", "330 core"] {
                let vertex = format!(
                    "#version {version}\nin vec2 p;void main(){{gl_Position=vec4(p,0.0,1.0);}}"
                );
                let (main, second) = if version == "330 core" {
                    ("layout(location=0) ", "layout(location=0,index=1) ")
                } else {
                    ("", "")
                };
                let fragment = format!(
                    "#version {version}\n{main}out vec4 base;{second}out vec4 factor;void main(){{base=vec4(0.5);factor=vec4(0.25);}}"
                );
                let p = program(&vertex, &fragment);
                if version == "330 core" {
                    indexed(p, 0, 1, a);
                    bind(p, 7, b);
                } else {
                    indexed(p, 0, 1, b);
                }
                link(p, true);
                assert_eq!([get(p, a), get(p, b)], [0, 1]);
                assert!(packet().program.dual_source());
            }
            assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), 0);
        }
    }

    #[test]
    fn desktop_frag_color_broadcasts_only_to_attached_draw_slots_and_frag_data_does_not() {
        let _session = Session::open(COMPAT);
        let vs = "#version 120\nattribute vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}";
        let color = program(vs, "#version 120\nvoid main(){gl_FragColor=vec4(0.5);}");
        link(color, true);
        assert_eq!(packet().program.output_mask(), 1);
        // SAFETY: two independent renderbuffer names, no render file.
        // All pointers have one element per corresponding call count.
        unsafe {
            let mut frame = 0;
            let mut buffers = [0; 2];
            gl!(c"glGenFramebuffers", Gen)(1, &mut frame);
            gl!(c"glBindFramebuffer", extern "C" fn(u32, u32))(0x8d40, frame);
            gl!(c"glGenRenderbuffers", Gen)(2, buffers.as_mut_ptr());
            for (i, name) in buffers.into_iter().enumerate() {
                gl!(c"glBindRenderbuffer", extern "C" fn(u32, u32))(0x8d41, name);
                gl!(c"glRenderbufferStorage", extern "C" fn(u32, u32, i32, i32))(
                    0x8d41, 0x8058, 16, 16,
                );
                gl!(
                    c"glFramebufferRenderbuffer",
                    extern "C" fn(u32, u32, u32, u32)
                )(0x8d40, 0x8ce0 + i as u32, 0x8d41, name);
            }
            let route = gl!(c"glDrawBuffers", unsafe extern "C" fn(i32, *const u32));
            let both = [0x8ce1, 0, 0x8ce0];
            route(3, both.as_ptr());
            let two = packet();
            assert!(two.program.broadcast_color());
            assert_eq!(two.program.output_mask(), 5);
            route(3, [0, 0, 0x8ce0].as_ptr());
            assert_eq!(packet().program.output_mask(), 4);
            route(3, both.as_ptr());
            assert!(Arc::ptr_eq(&two.program, &packet().program));
            let data = program(
                vs,
                "#version 120\nvoid main(){gl_FragData[1]=vec4(0.25);gl_FragData[5]=vec4(0.5);}",
            );
            link(data, true);
            assert_eq!(packet().program.output_mask(), 0x22);
            assert!(!packet().program.broadcast_color());
            assert_eq!(
                gl!(c"glGetFragDataLocation", Query)(data, c"gl_FragData[1]".as_ptr()),
                -1
            );
            assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), 0);
        }
    }

    #[test]
    fn es_output_location_is_queryable_without_desktop_binding_commands() {
        let _session = Session::open(0x30a0);
        let p = program(
            "#version 300 es\nin vec2 p;void main(){gl_Position=vec4(p,0.0,1.0);}",
            "#version 300 es\nprecision highp float;layout(location=7) out vec4 value;void main(){value=vec4(1.0);}",
        );
        link(p, true);
        // SAFETY: valid NUL-terminated GL name, independently resolved entries.
        unsafe {
            let name = c"value";
            gl!(c"glBindFragDataLocation", Bind)(p, 0, name.as_ptr());
            let error = gl!(c"glGetError", extern "C" fn() -> u32);
            assert_eq!(error(), INVALID_OPERATION);
            assert_eq!(gl!(c"glGetFragDataLocation", Query)(p, name.as_ptr()), 7);
            assert_eq!(error(), 0);
        }
    }
}
