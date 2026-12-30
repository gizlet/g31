//! The Linux GLhandleARB ABI uses 32-bit names. Shader and program names
//! already share one namespace, so an ARB handle needs no second owner.
use super::*;

const PROGRAM: u32 = 0x8b40;
const SHADER: u32 = 0x8b48;
const OBJECT_TYPE: u32 = 0x8b4e;

fn allowed() -> bool {
    current(|c| {
        if !c.compatibility || c.legacy.in_begin() {
            return Err(INVALID_OPERATION);
        }
        Ok(true)
    })
}

fn shader_handle(t: &Objects, id: u32) -> Result<bool> {
    match t.shader(id) {
        Ok(_) => Ok(true),
        Err(INVALID_OPERATION) => Ok(false),
        Err(e) => Err(e),
    }
}

extern "C" fn delete(id: u32) {
    if !allowed() || id == 0 {
        return;
    }
    current(|c| {
        let mut table = lock(&c.objects);
        if shader_handle(&table, id)? {
            table.delete_shader(id)
        } else {
            table.delete_program(id)
        }
    })
}
extern "C" fn handle(kind: u32) -> u32 {
    if !allowed() {
        return 0;
    }
    current(|c| {
        if kind == PROGRAM {
            Ok(c.current())
        } else {
            Err(INVALID_ENUM)
        }
    })
}
unsafe extern "C" fn info_log(id: u32, capacity: i32, len: *mut i32, buf: *mut c_char) {
    if !allowed() {
        return;
    }
    current(|c| {
        let t = lock(&c.objects);
        let text = if shader_handle(&t, id)? {
            &t.shader(id)?.log
        } else {
            &t.program(id)?.log
        };
        string_output(text, capacity, len, buf)
    })
}
unsafe extern "C" fn object_parameter<const FLOAT: bool>(id: u32, key: u32, out: *mut c_void) {
    if !allowed() {
        return;
    }
    current(|c| {
        if out.is_null() {
            return Err(INVALID_VALUE);
        }
        let t = lock(&c.objects);
        let shader = shader_handle(&t, id)?;
        let value = match key {
            OBJECT_TYPE => (if shader { SHADER } else { PROGRAM }) as i32,
            0x8b4f | 0x8b81 | 0x8b88 if !shader => return Err(INVALID_OPERATION),
            0x8b82 | 0x8b83 | 0x8b85..=0x8b87 | 0x8b89 | 0x8b8a if shader => {
                return Err(INVALID_OPERATION);
            }
            _ => parameter(&t, id, key, shader)?,
        };
        // SAFETY: the two entry points below differ only in output type and
        // all accepted object parameters have a single scalar result.
        unsafe {
            if FLOAT {
                out.cast::<f32>().write_unaligned(value as f32)
            } else {
                out.cast::<i32>().write_unaligned(value)
            }
        }
        Ok(())
    })
}

// The current executable language accepts only float values, mat4, and a
// scalar sampler. Do not expose an extension string for this subset. Resolve
// function pointers independently of the current context and check at call
// time, including when a client reuses a pointer on another thread.
macro_rules! alias {
    ($target:expr, ($($arg:ident:$ty:ty),*) $(-> $ret:ty, $fallback:expr)? )=>{
        {
            unsafe extern "C" fn entry($($arg:$ty),*) $(-> $ret)? {
                if !allowed() {return $($fallback)?}
                let f:unsafe extern "C" fn($($ty),*) $(-> $ret)? = $target;
                // SAFETY: arguments, return type and object ownership follow
                // the corresponding GL entry point with the same ABI.
                unsafe { f($($arg),*) }
            }
            entry as *const c_void
        }
    }
}
pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glGetHandleARB" => handle as _,
        b"glDeleteObjectARB" => delete as _,
        b"glGetInfoLogARB" => info_log as _,
        b"glGetObjectParameterivARB" => object_parameter::<false> as _,
        b"glGetObjectParameterfvARB" => object_parameter::<true> as _,
        b"glCreateShaderObjectARB" => alias!(create_shader,(stage:u32)->u32,0),
        b"glCreateProgramObjectARB" => alias!(create_program,()->u32,0),
        b"glAttachObjectARB" => alias!(attach,(p:u32,s:u32)),
        b"glDetachObjectARB" => alias!(detach,(p:u32,s:u32)),
        b"glShaderSourceARB" => alias!(source,(s:u32,n:i32,v:*const *const c_char,len:*const i32)),
        b"glCompileShaderARB" => alias!(compile,(s:u32)),
        b"glLinkProgramARB" => alias!(link,(p:u32)),
        b"glUseProgramObjectARB" => alias!(use_program,(p:u32)),
        b"glValidateProgramARB" => alias!(validate,(p:u32)),
        b"glGetAttachedObjectsARB" => {
            alias!(attached_shaders,(p:u32,n:i32,len:*mut i32,ids:*mut u32))
        }
        b"glGetShaderSourceARB" => alias!(shader_source,(s:u32,n:i32,len:*mut i32,buf:*mut c_char)),
        b"glGetAttribLocationARB" => alias!(attrib_location,(p:u32,n:*const c_char)->i32,-1),
        b"glBindAttribLocationARB" => alias!(bind_attribute,(p:u32,slot:u32,n:*const c_char)),
        b"glGetUniformLocationARB" => alias!(uniform_location,(p:u32,n:*const c_char)->i32,-1),
        b"glGetActiveAttribARB" => {
            alias!(active::<false>,(p:u32,i:u32,n:i32,len:*mut i32,size:*mut i32,ty:*mut u32,buf:*mut c_char))
        }
        b"glGetActiveUniformARB" => {
            alias!(active::<true>,(p:u32,i:u32,n:i32,len:*mut i32,size:*mut i32,ty:*mut u32,buf:*mut c_char))
        }
        b"glGetUniformfvARB" => alias!(get_uniform::<false>,(p:u32,i:i32,v:*mut c_void)),
        b"glGetUniformivARB" => alias!(get_uniform::<true>,(p:u32,i:i32,v:*mut c_void)),
        b"glUniform1iARB" => alias!(uniform1i,(loc:i32,v:i32)),
        b"glUniform1ivARB" => uniform_lookup(b"glUniform1iv"),
        b"glUniform2ivARB" => uniform_lookup(b"glUniform2iv"),
        b"glUniform3ivARB" => uniform_lookup(b"glUniform3iv"),
        b"glUniform4ivARB" => uniform_lookup(b"glUniform4iv"),
        b"glUniform2iARB" => uniform_lookup(b"glUniform2i"),
        b"glUniform3iARB" => uniform_lookup(b"glUniform3i"),
        b"glUniform4iARB" => uniform_lookup(b"glUniform4i"),
        b"glUniformMatrix2fvARB" => uniform_lookup(b"glUniformMatrix2fv"),
        b"glUniformMatrix3fvARB" => uniform_lookup(b"glUniformMatrix3fv"),
        b"glUniform1fARB" => alias!(uniform1f,(loc:i32,x:f32)),
        b"glUniform2fARB" => alias!(uniform2f,(loc:i32,x:f32,y:f32)),
        b"glUniform3fARB" => alias!(uniform3f,(loc:i32,x:f32,y:f32,z:f32)),
        b"glUniform4fARB" => alias!(uniform4f,(loc:i32,x:f32,y:f32,z:f32,w:f32)),
        b"glUniform1fvARB" => alias!(uniform_vector::<1>,(loc:i32,n:i32,v:*const f32)),
        b"glUniform2fvARB" => alias!(uniform_vector::<2>,(loc:i32,n:i32,v:*const f32)),
        b"glUniform3fvARB" => alias!(uniform_vector::<3>,(loc:i32,n:i32,v:*const f32)),
        b"glUniform4fvARB" => alias!(uniform_vector::<4>,(loc:i32,n:i32,v:*const f32)),
        b"glUniformMatrix4fvARB" => alias!(matrix4,(loc:i32,n:i32,t:u8,v:*const f32)),
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // SAFETY: callers use these names with their exact Linux GL signatures.
    macro_rules! proc {
        ($name:literal, $t:ty) => {{
            let p = get_proc($name.as_ptr());
            assert!(!p.is_null(), "missing {:?}", $name);
            std::mem::transmute::<*const c_void, $t>(p)
        }};
    }

    #[test]
    fn arb_handles_logs_uniforms_and_deferred_delete_share_the_core_namespace() {
        // SAFETY: the contexts outlive all calls, C string literals are
        // NUL-terminated, and the buffers cover the passed capacities.
        unsafe {
            let create_p = proc!(c"glCreateProgramObjectARB", unsafe extern "C" fn() -> u32);
            let create_s = proc!(c"glCreateShaderObjectARB", unsafe extern "C" fn(u32) -> u32);
            let src = proc!(
                c"glShaderSourceARB",
                unsafe extern "C" fn(u32, i32, *const *const c_char, *const i32)
            );
            let compile = proc!(c"glCompileShaderARB", unsafe extern "C" fn(u32));
            let attach = proc!(c"glAttachObjectARB", unsafe extern "C" fn(u32, u32));
            let link = proc!(c"glLinkProgramARB", unsafe extern "C" fn(u32));
            let validate = proc!(c"glValidateProgramARB", unsafe extern "C" fn(u32));
            let use_p = proc!(c"glUseProgramObjectARB", unsafe extern "C" fn(u32));
            let remove = proc!(c"glDeleteObjectARB", extern "C" fn(u32));
            let get = proc!(
                c"glGetObjectParameterivARB",
                unsafe extern "C" fn(u32, u32, *mut c_void)
            );
            let log = proc!(
                c"glGetInfoLogARB",
                unsafe extern "C" fn(u32, i32, *mut i32, *mut c_char)
            );
            let attached = proc!(
                c"glGetAttachedObjectsARB",
                unsafe extern "C" fn(u32, i32, *mut i32, *mut u32)
            );
            let loc = proc!(
                c"glGetUniformLocationARB",
                unsafe extern "C" fn(u32, *const c_char) -> i32
            );
            let write = proc!(
                c"glUniform4fARB",
                unsafe extern "C" fn(i32, f32, f32, f32, f32)
            );
            let read = proc!(
                c"glGetUniformfvARB",
                unsafe extern "C" fn(u32, i32, *mut c_void)
            );
            let status = |p, key| {
                let mut value = -1i32;
                get(p, key, (&raw mut value).cast());
                value
            };
            let compat = create(g31_abi::DESKTOP_COMPAT, null_mut());
            let core = create(0x30a2, null_mut());
            assert!(bind(core));
            assert_eq!(create_p(), 0);
            assert_eq!(get_error(), INVALID_OPERATION);
            assert!(bind(compat));
            let p = create_p();
            let vs = create_s(0x8b31);
            let fs = create_s(0x8b30);
            assert_eq!(
                (status(p, OBJECT_TYPE), status(vs, OBJECT_TYPE)),
                (PROGRAM as i32, SHADER as i32)
            );
            assert_eq!(status(p, 0x8b81), -1);
            assert_eq!(get_error(), INVALID_OPERATION);
            assert_eq!(status(0, OBJECT_TYPE), -1);
            assert_eq!(get_error(), INVALID_VALUE);
            remove(0);
            let bad = c"bad".as_ptr();
            src(vs, 1, &bad, null());
            compile(vs);
            attach(p, vs);
            link(p);
            assert_eq!(status(vs, 0x8b81), 0);
            assert_eq!(status(p, 0x8b82), 0);
            for object in [vs, p] {
                let mut bytes = [255u8; 9];
                let mut n = -1;
                log(object, 8, &mut n, bytes.as_mut_ptr().cast());
                let reported = status(object, 0x8b84);
                assert!(reported > 1);
                assert_eq!(n, (reported - 1).min(7));
                assert_eq!(bytes[n as usize], 0);
                assert_eq!(bytes[n as usize + 1], 255);
            }
            let vertex=c"#version 110\nattribute vec2 position; void main(){gl_Position=vec4(position,0.0,1.0);}".as_ptr();
            let fragment =
                c"#version 110\nuniform vec4 color; void main(){gl_FragColor=color;}".as_ptr();
            for (id, text) in [(vs, vertex), (fs, fragment)] {
                src(id, 1, &text, null());
                compile(id);
                assert_eq!(status(id, 0x8b81), 1);
            }
            attach(p, fs);
            remove(vs);
            remove(fs);
            assert_eq!(status(vs, 0x8b80), 1);
            let mut ids = [0, 0, 77];
            let mut n = 0;
            attached(p, 2, &mut n, ids.as_mut_ptr());
            assert_eq!((n, ids), (2, [vs, fs, 77]));
            link(p);
            assert_eq!(status(p, 0x8b82), 1);
            assert_eq!(status(p, 0x8b83), 0);
            validate(p);
            assert_eq!(status(p, 0x8b83), 1);
            use_p(p);
            let at = loc(p, c"color".as_ptr());
            assert!(at >= 0);
            write(at, 0.25, 0.5, 0.75, 1.);
            let mut value = [0f32; 4];
            read(p, at, value.as_mut_ptr().cast());
            assert_eq!(value, [0.25, 0.5, 0.75, 1.]);
            remove(p);
            assert_eq!((handle(PROGRAM), is_program(p), is_shader(vs)), (p, 1, 1));
            use_p(0);
            assert_eq!((handle(PROGRAM), is_program(p), is_shader(vs)), (0, 0, 0));
            assert_eq!(get_error(), 0);
            assert!(bind(core));
            assert_eq!(loc(p, c"color".as_ptr()), -1);
            assert_eq!(get_error(), INVALID_OPERATION);
            unbind(core);
            destroy(core);
            destroy(compat);
        }
    }
}
