//! Transform feedback names are copied before returning to GL. A later
//! request does not change the installed executable or its resource list.
use super::{
    dispatch::{current, string_output},
    objects::*,
};
use g31_compiler::graphics::FeedbackVarying;
use std::ffi::{CStr, c_char, c_void};

const INTERLEAVED: u32 = 0x8c8c;
const SEPARATE: u32 = 0x8c8d;
const INVALID_ENUM: u32 = 0x500;

#[derive(Default)]
pub(super) struct Request {
    names: Vec<String>,
    pub separate: bool,
    too_many: bool,
}
impl Request {
    pub fn empty(&self) -> bool {
        self.names.is_empty() && !self.too_many
    }
    pub fn names(&self) -> std::result::Result<Vec<&str>, String> {
        if self.too_many {
            return Err("too many transform feedback outputs".into());
        }
        Ok(self.names.iter().map(String::as_str).collect())
    }
}

pub(super) fn varyings(link: &Link) -> &[FeedbackVarying] {
    link.binary()
        .ok()
        .and_then(|p| p.feedback())
        .map_or(&[], |f| f.varyings())
}
pub(super) fn ty(v: &FeedbackVarying) -> u32 {
    match v.components {
        1 => 0x1406,
        2 => 0x8b50,
        3 => 0x8b51,
        4 => 0x8b52,
        _ => unreachable!("invalid feedback shape"),
    }
}
pub(super) fn parameter(link: &Link, pname: u32) -> Result<i32> {
    let outputs = varyings(link);
    Ok(match pname {
        0x8c7f => {
            (if link.feedback_separate {
                SEPARATE
            } else {
                INTERLEAVED
            }) as i32
        }
        0x8c83 => outputs.len() as i32,
        0x8c76 => outputs
            .iter()
            .map(|v| v.name.len() as i32 + 1)
            .max()
            .unwrap_or(0),
        _ => return Err(INVALID_ENUM),
    })
}

unsafe extern "C" fn set(program: u32, count: i32, names: *const *const c_char, mode: u32) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let mut table = lock(&c.objects);
        table.program(program)?;
        if !matches!(mode, INTERLEAVED | SEPARATE) {
            return Err(INVALID_ENUM);
        }
        if count < 0 || mode == SEPARATE && count > 4 || count > 0 && names.is_null() {
            return Err(INVALID_VALUE);
        }
        // More than 64 interleaved variables necessarily exceed the
        // component limit. This is a link failure, not a setter error.
        let mut request = Request {
            names: Vec::new(),
            separate: mode == SEPARATE,
            too_many: count > 64,
        };
        if !request.too_many {
            request
                .names
                .try_reserve_exact(count as usize)
                .map_err(|_| OUT_OF_MEMORY)?;
            for i in 0..count as usize {
                // SAFETY: GL borrows exactly count elements through this call.
                let p = unsafe { names.add(i).read_unaligned() };
                if p.is_null() {
                    return Err(INVALID_VALUE);
                }
                // SAFETY: each element is a caller-owned terminated name.
                let bytes = unsafe { CStr::from_ptr(p) }.to_bytes();
                let name = std::str::from_utf8(bytes)
                    .ok()
                    .filter(|s| s.len() <= 128)
                    .unwrap_or("");
                let mut copy = String::new();
                copy.try_reserve_exact(name.len())
                    .map_err(|_| OUT_OF_MEMORY)?;
                copy.push_str(name);
                request.names.push(copy);
            }
        }
        table.feedback_request(program, request)
    })
}
unsafe extern "C" fn get(
    program: u32,
    index: u32,
    capacity: i32,
    length: *mut i32,
    size: *mut i32,
    kind: *mut u32,
    name: *mut c_char,
) {
    current(|c| {
        if c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        let table = lock(&c.objects);
        let link = table.program(program)?;
        if !link.linked() {
            return Err(INVALID_OPERATION);
        }
        let v = varyings(link).get(index as usize).ok_or(INVALID_VALUE)?;
        string_output(&v.name, capacity, length, name)?;
        // SAFETY: GL provides space for a scalar at each non-null output.
        unsafe {
            if !size.is_null() {
                size.write_unaligned(v.size.into())
            }
            if !kind.is_null() {
                kind.write_unaligned(ty(v))
            }
        }
        Ok(())
    })
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glTransformFeedbackVaryings" | b"glTransformFeedbackVaryingsEXT" => set as _,
        b"glGetTransformFeedbackVarying" | b"glGetTransformFeedbackVaryingEXT" => get as _,
        _ => std::ptr::null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gl::table;
    use g31_compiler::graphics::Stage;
    use std::{
        ptr::{null, null_mut},
        sync::Arc,
    };

    const ES: u32 = 0x30a0;
    const CORE: u32 = 0x30a2;
    const VS: &str = "#version 320 es
        layout(location=4) in vec4 p;
        uniform float gain;
        out vec3 tri;
        out float amount;
        void main(){gl_Position=p; tri=p.xyz; amount=p.w*gain;}";
    const FS: &str = "#version 320 es
        precision highp float;
        out vec4 color;
        void main(){color=vec4(1.0);}";
    type Set = unsafe extern "C" fn(u32, i32, *const *const c_char, u32);
    type Get = unsafe extern "C" fn(u32, u32, i32, *mut i32, *mut i32, *mut u32, *mut c_char);
    type Resource = unsafe extern "C" fn(u32, u32, u32, i32, *const u32, i32, *mut i32, *mut i32);
    macro_rules! gl {
        ($name:literal,$ty:ty) => {{
            let ptr = ((*table()).get_proc)($name.as_ptr());
            assert!(!ptr.is_null(), "missing {:?}", $name);
            std::mem::transmute::<*const c_void, $ty>(ptr)
        }};
    }
    struct Session(g31_abi::Handle);
    impl Session {
        fn new(client: u32) -> Self {
            // SAFETY: this test thread owns the new unshared host context.
            unsafe {
                let api = &*table();
                let h = (api.create)(client, null_mut());
                assert!(!h.is_null() && (api.bind)(h));
                Self(h)
            }
        }
    }
    impl Drop for Session {
        fn drop(&mut self) {
            // SAFETY: the binding retains its own reference until unbound.
            unsafe {
                ((*table()).unbind)(self.0);
                ((*table()).destroy)(self.0);
            }
        }
    }
    fn program(v: &str, f: Option<&str>) -> u32 {
        current(|c| {
            let mut t = lock(&c.objects);
            let p = t.new_program()?;
            for (stage, source) in [(Stage::Vertex, Some(v)), (Stage::Fragment, f)] {
                let Some(source) = source else { continue };
                let id = t.new_shader(stage)?;
                let shader = t.shader_mut(id)?;
                shader.source = source.into();
                shader.compile(c.client);
                assert!(shader.compiled(), "{}", shader.log);
                t.attach(p, id, c.client)?;
                t.delete_shader(id)?;
            }
            Ok(p)
        })
    }
    fn query(p: u32, key: u32) -> i32 {
        let mut value = -1;
        // SAFETY: each property queried here is a scalar.
        unsafe {
            gl!(c"glGetProgramiv", unsafe extern "C" fn(u32, u32, *mut i32))(p, key, &mut value)
        }
        value
    }

    #[test]
    fn requested_names_are_copied_and_resources_follow_the_last_link() {
        let _ctx = Session::new(ES);
        let p = program(VS, Some(FS));
        // SAFETY: GL borrows all strings and fixed-length output arrays
        // for one call. Short queries have sentinel space on both sides.
        unsafe {
            let set = gl!(c"glTransformFeedbackVaryings", Set);
            let get = gl!(c"glGetTransformFeedbackVarying", Get);
            let err = gl!(c"glGetError", extern "C" fn() -> u32);
            let link = gl!(c"glLinkProgram", extern "C" fn(u32));
            let use_program = gl!(c"glUseProgram", extern "C" fn(u32));
            let mut name = *b"amount\0";
            let names = [
                name.as_ptr().cast(),
                c"gl_Position".as_ptr(),
                c"tri".as_ptr(),
            ];
            set(p, 3, names.as_ptr(), SEPARATE);
            name[0] = b'X';
            assert_eq!(name[0], b'X');
            assert_eq!(query(p, 0x8c83), 0);
            link(p);
            assert_eq!(query(p, 0x8b82), 1);
            use_program(p);
            assert_eq!(query(p, 0x8c7f), SEPARATE as i32);
            assert_eq!(query(p, 0x8c83), 3);
            assert_eq!(query(p, 0x8c76), 12);
            assert_eq!(query(p, 0x8b86), 1);
            let mut buf = [u8::MAX; 8];
            let (mut len, mut size, mut kind) = (-1, -1, 0);
            get(
                p,
                0,
                5,
                &mut len,
                &mut size,
                &mut kind,
                buf.as_mut_ptr().add(1).cast(),
            );
            assert_eq!((len, size, kind), (4, 1, 0x1406));
            assert_eq!(buf, [255, b'a', b'm', b'o', b'u', 0, 255, 255]);
            get(p, 2, 0, &mut len, &mut size, &mut kind, null_mut());
            assert_eq!((len, size, kind), (0, 1, 0x8b51));
            assert_eq!(err(), 0);
            let index = gl!(
                c"glGetProgramResourceIndex",
                unsafe extern "C" fn(u32, u32, *const c_char) -> u32
            );
            assert_eq!(index(p, 0x92f4, c"gl_Position".as_ptr()), 1);
            assert_eq!(index(p, 0x92f4, c"absent".as_ptr()), u32::MAX);
            let resource = gl!(c"glGetProgramResourceiv", Resource);
            let mut values = [-1; 3];
            resource(
                p,
                0x92f4,
                1,
                3,
                [0x92f9, 0x92fa, 0x92fb].as_ptr(),
                3,
                &mut len,
                values.as_mut_ptr(),
            );
            assert_eq!((len, values), (3, [12, 0x8b52, 1]));
            resource(p, 0x92f4, 0, 1, &0x9306, 1, &mut len, values.as_mut_ptr());
            assert_eq!(err(), INVALID_OPERATION);
            assert_eq!((len, values), (3, [12, 0x8b52, 1]));
            let before = current(|c| c.feedback_program().map(Some)).unwrap();
            assert_eq!(before.feedback().unwrap().strides(), [4, 16, 12]);
            set(p, 2, [c"tri".as_ptr(); 2].as_ptr(), INTERLEAVED);
            assert_eq!(query(p, 0x8c7f), SEPARATE as i32);
            assert_eq!(query(p, 0x8c83), 3);
            link(p);
            assert_eq!(query(p, 0x8b82), 0);
            assert_eq!(err(), 0);
            assert!(Arc::ptr_eq(
                &before,
                &current(|c| c.feedback_program().map(Some)).unwrap()
            ));
            set(p, 1, &c"tri".as_ptr(), INTERLEAVED);
            link(p);
            assert_eq!(query(p, 0x8b82), 1);
            assert_eq!(query(p, 0x8c83), 1);
            assert_eq!(query(p, 0x8c7f), INTERLEAVED as i32);
            assert_eq!(query(p, 0x8b86), 0);
            let after = current(|c| c.feedback_program().map(Some)).unwrap();
            assert!(!Arc::ptr_eq(&before, &after));
            assert_eq!(after.feedback().unwrap().strides(), [12]);
            set(p, 0, null(), INTERLEAVED);
            link(p);
            assert_eq!(query(p, 0x8c83), 0);
            assert_eq!(query(p, 0x8c76), 0);
            assert_eq!(err(), 0);
        }
    }

    #[test]
    fn nonseparable_vertex_only_link_is_desktop_only_and_invalid_calls_are_atomic() {
        for client in [CORE, ES] {
            let _ctx = Session::new(client);
            let v = if client == CORE {
                VS.replace("320 es", "330 core")
            } else {
                VS.to_string()
            };
            let p = program(&v, None);
            // SAFETY: names are terminated. Invalid parameter probes pass
            // legitimate buffers and verify that no partial reply is written.
            unsafe {
                let set = gl!(c"glTransformFeedbackVaryings", Set);
                let get = gl!(c"glGetTransformFeedbackVarying", Get);
                let link = gl!(c"glLinkProgram", extern "C" fn(u32));
                let err = gl!(c"glGetError", extern "C" fn() -> u32);
                let names = [c"tri".as_ptr(); 5];
                set(p, 1, names.as_ptr(), SEPARATE);
                for (count, mode, expected) in [
                    (-1, INTERLEAVED, INVALID_VALUE),
                    (5, SEPARATE, INVALID_VALUE),
                    (1, 0, INVALID_ENUM),
                ] {
                    set(p, count, names.as_ptr(), mode);
                    assert_eq!(err(), expected);
                }
                set(0, 1, names.as_ptr(), SEPARATE);
                assert_eq!(err(), INVALID_VALUE);
                let shader = current(|c| Ok(lock(&c.objects).program(p)?.shaders()[0]));
                set(shader, 1, names.as_ptr(), SEPARATE);
                assert_eq!(err(), INVALID_OPERATION);
                link(p);
                assert_eq!(query(p, 0x8b82), i32::from(client == CORE));
                assert_eq!(err(), 0);
                if client == CORE {
                    gl!(c"glUseProgram", extern "C" fn(u32))(p);
                    assert!(current(|c| Ok(c.feedback_program()?.vertex_only())));
                    assert_eq!(query(p, 0x8c83), 1);
                    let (mut len, mut size, mut kind) = (11, 22, 33);
                    for (i, n) in [(1, 0), (0, -1)] {
                        get(p, i, n, &mut len, &mut size, &mut kind, null_mut());
                        assert_eq!(err(), INVALID_VALUE);
                        assert_eq!((len, size, kind), (11, 22, 33));
                    }
                    set(p, 1, &c"absent".as_ptr(), INTERLEAVED);
                    link(p);
                    assert_eq!(query(p, 0x8b82), 0);
                    assert_eq!(err(), 0);
                }
            }
        }
    }

    #[test]
    fn paused_capture_keeps_deleted_program_alive_and_blocks_peer_relink() {
        let _ctx = Session::new(ES);
        let p = program(VS, Some(FS));
        let group = current(|c| Ok(c.objects.clone()));
        let mut peer = Binding::new(Client::Es, group.clone());
        // SAFETY: one live test context and a generated buffer large enough
        // for a full record. No drawing and no device association.
        unsafe {
            let set = gl!(c"glTransformFeedbackVaryings", Set);
            let err = gl!(c"glGetError", extern "C" fn() -> u32);
            let link = gl!(c"glLinkProgram", extern "C" fn(u32));
            let use_program = gl!(c"glUseProgram", extern "C" fn(u32));
            let valid = gl!(c"glIsProgram", extern "C" fn(u32) -> u8);
            let mut name = 0;
            gl!(c"glGenBuffers", unsafe extern "C" fn(i32, *mut u32))(1, &mut name);
            gl!(c"glBindBufferBase", extern "C" fn(u32, u32, u32))(0x8c8e, 0, name);
            gl!(
                c"glBufferData",
                unsafe extern "C" fn(u32, isize, *const c_void, u32)
            )(0x8c8e, 64, null(), 0x88e8);
            set(p, 1, &c"gl_Position".as_ptr(), INTERLEAVED);
            link(p);
            use_program(p);
            gl!(c"glBeginTransformFeedback", extern "C" fn(u32))(0);
            assert_eq!(err(), 0);
            for id in [0, p] {
                use_program(id);
                assert_eq!(err(), INVALID_OPERATION);
            }
            link(p);
            assert_eq!(err(), INVALID_OPERATION);
            assert_eq!(query(p, 0x8b82), 1);
            gl!(c"glPauseTransformFeedback", extern "C" fn())();
            use_program(0);
            gl!(c"glDeleteProgram", extern "C" fn(u32))(p);
            assert_eq!(err(), 0);
            assert_eq!(valid(p), 1);
            assert_eq!(query(p, 0x8b80), 1);
            assert_eq!(peer.link(p), Err(INVALID_OPERATION));
            link(p);
            assert_eq!(err(), INVALID_OPERATION);
            use_program(p);
            gl!(c"glResumeTransformFeedback", extern "C" fn())();
            gl!(c"glEndTransformFeedback", extern "C" fn())();
            assert_eq!(err(), 0);
            assert_eq!(valid(p), 1);
            use_program(0);
            assert_eq!(valid(p), 0);
            assert_eq!(peer.link(p), Err(INVALID_VALUE));
        }
    }
    #[test]
    fn dropping_last_hold_with_table_locked_defers_collection_without_reentry() {
        let _ctx = Session::new(ES);
        let p = program(VS, Some(FS));
        current(|c| {
            lock(&c.objects).feedback_request(
                p,
                Request {
                    names: vec!["tri".into()],
                    ..Default::default()
                },
            )?;
            c.link(p)?;
            c.use_program(p)?;
            let hold = c.hold_feedback()?;
            c.use_program(0)?;
            let mut t = lock(&c.objects);
            let shader = t.program(p)?.shaders()[0];
            t.delete_program(p)?;
            assert!(t.program(p)?.deleted);
            drop(hold);
            assert_eq!(t.program(p).err(), Some(INVALID_VALUE));
            let new = t.new_program()?;
            assert_ne!(new, p);
            assert_eq!(t.shader(shader).err(), Some(INVALID_VALUE));
            Ok(())
        });
        // SAFETY: read the host context's scalar error state.
        unsafe { assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), 0) }
    }
    #[test]
    fn discard_skips_fragment_textures_and_clipping_keeps_linked_exports() {
        let _ctx = Session::new(ES);
        let p = program(
            include_str!("../../../compiler/tests/shaders/sampled.vert"),
            Some(include_str!("../../../compiler/tests/shaders/sampled.frag")),
        );
        current(|c| {
            lock(&c.objects).feedback_request(
                p,
                Request {
                    names: vec!["uv".into()],
                    ..Default::default()
                },
            )?;
            c.link(p)?;
            c.use_program(p)?;
            c.sampler(0, 123)?;
            assert_eq!(c.record().err(), Some(INVALID_OPERATION));
            let r = c.record_discard()?;
            assert!(r.texture.is_none());
            assert_eq!(r.program.feedback().unwrap().strides(), [8]);
            Ok(())
        });
        // SAFETY: unbind this test's ES context before creating a new one.
        unsafe { assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), 0) }
        drop(_ctx);
        let _ctx = Session::new(CORE);
        let p = program(
            include_str!("../../../compiler/tests/shaders/clip.vert"),
            Some(include_str!("../../../compiler/tests/shaders/clip.frag")),
        );
        // SAFETY: query a full clip-distance array, then replace the request
        // without linking. The old executable still owns its source strings.
        unsafe {
            let set = gl!(c"glTransformFeedbackVaryings", Set);
            set(p, 1, &c"gl_ClipDistance".as_ptr(), INTERLEAVED);
            gl!(c"glLinkProgram", extern "C" fn(u32))(p);
            gl!(c"glUseProgram", extern "C" fn(u32))(p);
            let mut size = 0;
            let mut kind = 0;
            gl!(c"glGetTransformFeedbackVarying", Get)(
                p,
                0,
                0,
                null_mut(),
                &mut size,
                &mut kind,
                null_mut(),
            );
            assert_eq!((size, kind), (8, 0x1406));
            set(p, 1, &c"tint".as_ptr(), SEPARATE);
            current(|c| {
                let base = c.feedback_program()?;
                c.clip_mask = 0x81;
                let variant = c.record()?.program.clone();
                assert_eq!(variant.clip_distance_mask(), 0x81);
                let feedback = variant.feedback().unwrap();
                assert_eq!(feedback.strides(), [32]);
                assert_eq!(feedback.code(), base.feedback().unwrap().code());
                assert_eq!(feedback.varyings()[0].name, "gl_ClipDistance");
                Ok(())
            });
            assert_eq!(gl!(c"glGetError", extern "C" fn() -> u32)(), 0);
        }
    }
}
