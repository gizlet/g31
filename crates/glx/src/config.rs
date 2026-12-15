//! Screen-local server FBConfigs, exposed as stable object addresses. Numeric
//! protocol IDs must never become GLVND handles.
use super::{
    P, Proc,
    x11::{self, Visual, client},
};
use std::{
    collections::HashSet,
    ffi::c_char,
    ptr::{null, null_mut},
};

pub const FB: u32 = 0x8013;
pub const VISUAL: u32 = 0x800b;
pub const SCREEN: u32 = 0x800c;
pub const DRAWABLE: u32 = 0x8010;
pub const RENDER: u32 = 0x8011;

#[derive(Debug)]
pub struct Config {
    key: usize,
    pub screen: i32,
    pub id: u32,
    pub visual: u32,
    fields: Vec<[u32; 2]>,
}

impl Config {
    pub fn decode(screen: i32, n: u32, properties: u32, wire: &[u32]) -> Option<Vec<Self>> {
        let stride = properties as usize * 2;
        if n == 0
            || n > 65535
            || !(1..=512).contains(&properties)
            || (n as usize).checked_mul(stride)? != wire.len()
        {
            return None;
        }
        let mut result = Vec::new();
        result.try_reserve_exact(n as usize).ok()?;
        let mut seen = HashSet::new();
        seen.try_reserve(n as usize).ok()?;
        for row in wire.chunks_exact(stride) {
            let mut fields = Vec::new();
            fields.try_reserve_exact(properties as usize).ok()?;
            fields.extend_from_slice(row.as_chunks::<2>().0);
            let get = |key| fields.iter().find(|[k, _]| *k == key).map(|[_, v]| *v);
            let id = get(FB)?;
            if id == 0 || !seen.insert(id) {
                return None;
            }
            result.push(Self {
                key: super::handles::allocate()?,
                screen,
                id,
                visual: get(VISUAL).unwrap_or(0),
                fields,
            });
        }
        Some(result)
    }

    pub fn key(&self) -> P {
        self.key as P
    }
    pub fn get(&self, key: u32) -> Option<u32> {
        match key {
            1 => Some(1),
            4 => self.get(RENDER).map(|r| r & 1),
            SCREEN => Some(self.screen as u32),
            VISUAL => Some(self.visual),
            FB => Some(self.id),
            _ => self.fields.iter().find(|f| f[0] == key).map(|f| f[1]),
        }
    }

    fn matches(&self, attrs: &[[u32; 2]], legacy: bool) -> bool {
        let requested = |k| attrs.iter().rev().find(|a| a[0] == k).map(|a| a[1]);
        if let Some(id) = requested(FB).filter(|n| *n != u32::MAX) {
            return id == self.id;
        }
        if legacy
            && (self.visual == 0
                || self.get(4) != Some(requested(4).unwrap_or(0))
                || self.get(5) != Some(requested(5).unwrap_or(0)))
        {
            return false;
        }
        for (key, default) in [(3, 0), (6, 0), (DRAWABLE, 1), (RENDER, 1)] {
            let wanted = requested(key).unwrap_or(default);
            if wanted != u32::MAX && !attribute(key, wanted, self.get(key)) {
                return false;
            }
        }
        attrs
            .iter()
            .all(|&[k, n]| n == u32::MAX || attribute(k, n, self.get(k)))
    }

    fn rank(&self) -> (u32, u32, u32, u32, u32, u32) {
        let read = |k| self.get(k).unwrap_or(0);
        (
            read(0x20),
            read(2),
            read(5),
            read(0x186a1),
            read(12),
            read(13),
        )
    }
}

fn attribute(key: u32, wanted: u32, value: Option<u32>) -> bool {
    let Some(v) = value else { return false };
    match key {
        2 | 7..=17 | 100_000 | 100_001 => v >= wanted,
        DRAWABLE | RENDER => v & wanted == wanted,
        _ => v == wanted,
    }
}

/// GLX 1.0 visual booleans have no value word. FBConfig and drawable
/// attributes always use pairs. Borrow only the caller's terminated list.
pub unsafe fn attributes(attrs: *const i32, legacy: bool) -> Option<Vec<[u32; 2]>> {
    let mut result = Vec::new();
    if attrs.is_null() {
        return Some(result);
    }
    let mut p = attrs;
    for _ in 0..256 {
        // SAFETY: only walk the caller-provided key/value sequence up to None.
        let key = unsafe { p.read() } as u32;
        if key == 0 {
            return Some(result);
        }
        p = unsafe { p.add(1) };
        let value = if legacy && matches!(key, 1 | 4..=6) {
            1
        } else {
            let n = unsafe { p.read() } as u32;
            p = unsafe { p.add(1) };
            n
        };
        result.try_reserve(1).ok()?;
        result.push([key, value]);
    }
    None
}

unsafe fn list(dpy: P, screen: i32, attrs: Option<*const i32>, count: *mut i32) -> *mut P {
    if count.is_null() {
        return null_mut();
    }
    // SAFETY: count is a required, writable output.
    unsafe {
        count.write(0);
    }
    let Some(screen) = client(dpy).and_then(|c| c.screen(screen)) else {
        return null_mut();
    };
    let mut matches = Vec::new();
    if matches.try_reserve_exact(screen.configs.len()).is_err() {
        return null_mut();
    }
    if let Some(attrs) = attrs {
        // SAFETY: the caller provides GLXFBConfig key/value pairs.
        let Some(requests) = (unsafe { attributes(attrs, false) }) else {
            return null_mut();
        };
        matches.extend(screen.configs.iter().filter(|cfg| {
            cfg.matches(&requests, false)
                && (screen.render.is_none() || super::context::supported(cfg))
        }));
        matches.sort_unstable_by_key(|cfg| cfg.rank());
    } else {
        matches.extend(screen.configs.iter());
    }
    if matches.is_empty() {
        return null_mut();
    }
    // SAFETY: XFree accepts the C-allocated array. Its entries refer to
    // immutable Config values owned by the display until XCloseDisplay.
    unsafe {
        let raw = libc::calloc(matches.len(), size_of::<P>()).cast::<P>();
        if raw.is_null() {
            return null_mut();
        }
        for (i, cfg) in matches.iter().enumerate() {
            raw.add(i).write(cfg.key());
        }
        count.write(matches.len() as i32);
        raw
    }
}

unsafe extern "C" fn all(d: P, s: i32, count: *mut i32) -> *mut P {
    // SAFETY: same GLX caller-owned outputs as list.
    unsafe { list(d, s, None, count) }
}
unsafe extern "C" fn choose(d: P, s: i32, p: *const i32, count: *mut i32) -> *mut P {
    // SAFETY: same GLX caller-owned arrays as list.
    unsafe { list(d, s, Some(p), count) }
}

unsafe extern "C" fn choose_visual(d: P, s: i32, p: *const i32) -> *mut Visual {
    // SAFETY: legacy list with unpaired booleans.
    let Some(requests) = (unsafe { attributes(p, true) }) else {
        return null_mut();
    };
    let Some(screen) = client(d).and_then(|x| x.screen(s)) else {
        return null_mut();
    };
    let Some(cfg) = screen
        .configs
        .iter()
        .filter(|c| {
            c.matches(&requests, true) && (screen.render.is_none() || super::context::supported(c))
        })
        .min_by_key(|c| c.rank())
    else {
        return null_mut();
    };
    x11::visual(d, s, cfg.visual)
}

extern "C" fn visual(d: P, config: P) -> *mut Visual {
    let Some((s, i)) = client(d).and_then(|x| x.config(config)) else {
        return null_mut();
    };
    x11::visual(d, s.index, s.configs[i].visual)
}

unsafe fn output(value: Option<u32>, out: *mut i32) -> i32 {
    if out.is_null() {
        return 6;
    }
    let Some(value) = value else { return 2 };
    // SAFETY: one writable GLX output word.
    unsafe { out.write(value as i32) }
    0
}

unsafe extern "C" fn fb_attr(d: P, config: P, key: i32, out: *mut i32) -> i32 {
    let Some((s, i)) = client(d).and_then(|x| x.config(config)) else {
        return 0x8013;
    };
    // SAFETY: output validates null before writing.
    unsafe { output(s.configs[i].get(key as u32), out) }
}

unsafe extern "C" fn visual_attr(d: P, p: *const Visual, key: i32, out: *mut i32) -> i32 {
    // SAFETY: glXGetConfig borrows a live XVisualInfo record.
    let Some(v) = (unsafe { p.as_ref() }) else {
        return 4;
    };
    let Some(screen) = client(d).and_then(|x| x.screen(v.screen)) else {
        return 1;
    };
    let cfg = screen
        .configs
        .iter()
        .find(|cfg| u64::from(cfg.visual) == v.visualid && cfg.visual != 0);
    let value = match cfg {
        Some(c) => c.get(key as u32),
        None if key == 1 => Some(0),
        None => return 4,
    };
    // SAFETY: one writable output word.
    unsafe { output(value, out) }
}

extern "C" fn server(d: P, s: i32, which: i32) -> *const c_char {
    client(d)
        .and_then(|x| x.screen(s))
        .map_or(null(), |v| v.string(which))
}

extern "C" fn extensions(d: P, s: i32) -> *const c_char {
    let Some(screen) = client(d).and_then(|x| x.screen(s)) else {
        return null();
    };
    if !screen.supports(b"GLX_ARB_create_context") {
        return c"".as_ptr();
    }
    if screen.supports(b"GLX_ARB_create_context_profile") {
        c"GLX_ARB_create_context GLX_ARB_create_context_profile".as_ptr()
    } else {
        c"GLX_ARB_create_context".as_ptr()
    }
}

pub fn proc(name: &[u8]) -> Proc {
    match name {
        b"glXChooseVisual" => choose_visual as Proc,
        b"glXGetConfig" => visual_attr as Proc,
        b"glXGetFBConfigs" => all as Proc,
        b"glXChooseFBConfig" => choose as Proc,
        b"glXGetFBConfigAttrib" => fb_attr as Proc,
        b"glXGetVisualFromFBConfig" => visual as Proc,
        b"glXQueryServerString" => server as Proc,
        b"glXQueryExtensionsString" => extensions as Proc,
        _ => null(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn checked_counts_and_objects_do_not_expose_wire_ids() {
        let row = [
            FB, 81, VISUAL, 16, RENDER, 1, DRAWABLE, 7, 3, 0, 5, 1, 6, 0, 12, 24,
        ];
        let configs = Config::decode(2, 1, 8, &row).unwrap();
        let config = &configs[0];
        assert_ne!(config.key() as usize, 81);
        assert_eq!(config.get(SCREEN), Some(2));
        assert!(config.matches(&[[12, 16]], false));
        assert!(!config.matches(&[[12, 32]], false));
        assert!(config.matches(&[[4, 1], [5, 1]], true));
        assert!(Config::decode(0, 1, 7, &row).is_none());
        assert!(Config::decode(0, 2, 8, &row.repeat(2)).is_none());
        assert!(Config::decode(0, u32::MAX, u32::MAX, &[]).is_none());
    }
    #[test]
    fn visual_boolean_keys_and_fbconfig_pairs_are_distinct() {
        let old = [4, 5, 12, 24, 0];
        let new = [4, 1, 5, 1, 12, 24, 0];
        // SAFETY: both arrays have a terminal zero.
        unsafe {
            assert_eq!(
                attributes(old.as_ptr(), true),
                attributes(new.as_ptr(), false)
            );
        }
    }
}
