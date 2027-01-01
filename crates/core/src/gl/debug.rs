//! Messages about errors and from the program itself, groups of them, and the names that
//! a program gives its objects: `GL_KHR_debug` and `GL_EXT_debug_label`.
use super::{
    dispatch::{current, get_proc, string_output, within},
    objects::{Binding, INVALID_OPERATION, INVALID_VALUE, Result, lock},
};
use std::{
    collections::{HashMap, VecDeque},
    ffi::{CStr, c_char, c_void},
    ptr::null,
};

const INVALID_ENUM: u32 = 0x500;
const STACK_OVERFLOW: u32 = 0x503;
const STACK_UNDERFLOW: u32 = 0x504;
const DONT_CARE: u32 = 0x1100;
const SOURCE_API: u32 = 0x8246;
const SOURCE_THIRD_PARTY: u32 = 0x8249;
const SOURCE_APPLICATION: u32 = 0x824a;
const SOURCE_OTHER: u32 = 0x824b;
const TYPE_ERROR: u32 = 0x824c;
const TYPE_OTHER: u32 = 0x8251;
const TYPE_MARKER: u32 = 0x8268;
const TYPE_PUSH: u32 = 0x8269;
const TYPE_POP: u32 = 0x826a;
const SEVERITY_HIGH: u32 = 0x9146;
const SEVERITY_LOW: u32 = 0x9148;
const NOTIFICATION: u32 = 0x826b;

pub(super) const OUTPUT: u32 = 0x92e0;
pub(super) const SYNCHRONOUS: u32 = 0x8242;
const CALLBACK: u32 = 0x8244;
const CALLBACK_PARAMETER: u32 = 0x8245;
/// Of a message with the zero at its end.
const MAX_TEXT: usize = 4096;
const MAX_LOGGED: usize = 64;
const MAX_GROUPS: usize = 64;
const MAX_LABEL: usize = 256;

type Callback = unsafe extern "C" fn(u32, u32, u32, u32, i32, *const c_char, user: *const c_void);

#[derive(Clone, Debug)]
struct Message {
    source: u32,
    ty: u32,
    id: u32,
    severity: u32,
    /// With a zero at the end.
    text: Box<[u8]>,
}

impl Message {
    fn new([source, ty, severity]: [u32; 3], id: u32, text: &[u8]) -> Self {
        let text = text.iter().copied().chain([0]).collect();
        Self {
            source,
            ty,
            id,
            severity,
            text,
        }
    }
}

/// What `glDebugMessageControl` says about some messages.
struct Rule {
    source: u32,
    ty: u32,
    severity: u32,
    /// All of them if there are none.
    ids: Vec<u32>,
    on: bool,
}

impl Rule {
    fn is_about(&self, message: &Message) -> bool {
        let fits = |rule: u32, value: u32| matches!(rule, DONT_CARE) || rule == value;
        fits(self.source, message.source)
            && fits(self.ty, message.ty)
            && fits(self.severity, message.severity)
            && (self.ids.is_empty() || self.ids.contains(&message.id))
    }
}

/// The names of objects, by kind and number.
#[derive(Default)]
pub(super) struct Labels(HashMap<(u32, u32), Box<str>>);

pub(super) struct State {
    output: bool,
    synchronous: bool,
    callback: Option<(Callback, usize)>,
    /// For the callback, which has to wait until the command is done.
    waiting: Vec<Message>,
    log: VecDeque<Message>,
    /// The groups that are open, with the number of rules that came before each.
    groups: Vec<(Message, usize)>,
    /// The last one that is about a message counts.
    rules: Vec<Rule>,
    /// Of objects that belong to this context.
    labels: Labels,
}

impl Default for State {
    fn default() -> Self {
        let quiet = Rule {
            source: DONT_CARE,
            ty: DONT_CARE,
            severity: SEVERITY_LOW,
            ids: Vec::new(),
            on: false,
        };
        Self {
            output: false,
            synchronous: false,
            callback: None,
            waiting: Vec::new(),
            log: VecDeque::new(),
            groups: Vec::new(),
            rules: vec![quiet],
            labels: Labels::default(),
        }
    }
}

impl State {
    /// `GL_DEBUG_OUTPUT` or `GL_DEBUG_OUTPUT_SYNCHRONOUS`. Messages always come before
    /// their command returns.
    pub fn flag(&mut self, name: u32) -> &mut bool {
        match name {
            OUTPUT => &mut self.output,
            _ => &mut self.synchronous,
        }
    }

    pub fn integer(&self, name: u32) -> Option<u32> {
        Some(match name {
            OUTPUT => self.output.into(),
            SYNCHRONOUS => self.synchronous.into(),
            0x8243 => self.log.front().map_or(0, |m| m.text.len() as u32),
            0x826c => MAX_GROUPS as u32,
            0x826d => self.groups.len() as u32 + 1,
            0x82e8 => MAX_LABEL as u32,
            0x9143 => MAX_TEXT as u32,
            0x9144 => MAX_LOGGED as u32,
            0x9145 => self.log.len() as u32,
            _ => return None,
        })
    }

    /// For `glGetPointerv`.
    pub fn pointer(&self, name: u32) -> Option<*const c_void> {
        match (name, self.callback) {
            (CALLBACK, Some((callback, _))) => Some(callback as *const c_void),
            (CALLBACK_PARAMETER, Some((_, user))) => Some(std::ptr::with_exposed_provenance(user)),
            (CALLBACK | CALLBACK_PARAMETER, None) => Some(null()),
            _ => None,
        }
    }

    fn add(&mut self, message: Message) {
        let rule = self.rules.iter().rev().find(|rule| rule.is_about(&message));
        if !self.output || rule.is_some_and(|rule| !rule.on) {
            return;
        }
        if self.callback.is_some() {
            self.waiting.push(message);
        } else if self.log.len() < MAX_LOGGED {
            self.log.push_back(message);
        }
    }

    /// Say that a command failed. True if `deliver` has something to do then. `place`
    /// gives the path of a function of this crate.
    pub fn failed(&mut self, error: u32, place: fn() -> &'static str) -> bool {
        if !self.output {
            return false;
        }
        let place = place();
        let name = match error {
            INVALID_ENUM => "GL_INVALID_ENUM",
            INVALID_VALUE => "GL_INVALID_VALUE",
            INVALID_OPERATION => "GL_INVALID_OPERATION",
            STACK_OVERFLOW => "GL_STACK_OVERFLOW",
            STACK_UNDERFLOW => "GL_STACK_UNDERFLOW",
            0x505 => "GL_OUT_OF_MEMORY",
            0x506 => "GL_INVALID_FRAMEBUFFER_OPERATION",
            0x507 => "GL_CONTEXT_LOST",
            _ => "an error",
        };
        let place = place.split("::{{").next().unwrap_or(place);
        let place = place.rsplit_once("g31_core::gl::").map_or(place, |p| p.1);
        // Errors of the window system have no function here.
        let text = match place.contains("record_error") {
            true => name.into(),
            false => format!("{name} from {place}"),
        };
        let what = [SOURCE_API, TYPE_ERROR, SEVERITY_HIGH];
        self.add(Message::new(what, error, text.as_bytes()));
        !self.waiting.is_empty()
    }
}

/// Call the function of the program for each message that waits. No command may be
/// running, because that function can call others.
#[cold]
pub(super) fn deliver() {
    let (callback, messages) = within(|c| {
        let messages = std::mem::take(&mut c.debug.waiting);
        Ok((c.debug.callback, messages))
    });
    let Some((callback, user)) = callback else {
        return;
    };
    for m in messages {
        let length = m.text.len() as i32 - 1;
        let user = std::ptr::with_exposed_provenance(user);
        // SAFETY: the program has promised such a function, and the text ends with a zero.
        unsafe {
            callback(
                m.source,
                m.ty,
                m.id,
                m.severity,
                length,
                m.text.as_ptr().cast(),
                user,
            )
        };
    }
}

/// A command that can add messages.
fn speak(call: impl FnOnce(&mut Binding) -> Result<()>) {
    current(call);
    deliver();
}

/// The text of a program, which ends with a zero if it has no length.
unsafe fn given<'a>(text: *const c_char, length: i32, most: usize) -> Result<&'a [u8]> {
    if text.is_null() {
        return Err(INVALID_VALUE);
    }
    // SAFETY: the program lends the text during the command.
    let text = unsafe {
        match usize::try_from(length) {
            Ok(length) => std::slice::from_raw_parts(text.cast(), length),
            Err(_) => CStr::from_ptr(text).to_bytes(),
        }
    };
    if text.len() >= most {
        return Err(INVALID_VALUE);
    }
    Ok(text)
}

/// Programs speak for themselves or for someone else, but not for the driver.
fn is_own(source: u32) -> bool {
    matches!(source, SOURCE_APPLICATION | SOURCE_THIRD_PARTY)
}
fn is_source(source: u32) -> bool {
    (SOURCE_API..=SOURCE_OTHER).contains(&source)
}
fn is_type(ty: u32) -> bool {
    (TYPE_ERROR..=TYPE_OTHER).contains(&ty) || (TYPE_MARKER..=TYPE_POP).contains(&ty)
}
fn is_severity(severity: u32) -> bool {
    (SEVERITY_HIGH..=SEVERITY_LOW).contains(&severity) || severity == NOTIFICATION
}

unsafe extern "C" fn control(
    source: u32,
    ty: u32,
    severity: u32,
    count: i32,
    ids: *const u32,
    on: u8,
) {
    current(|c| {
        let count = usize::try_from(count).map_err(|_| INVALID_VALUE)?;
        let known = (source == DONT_CARE || is_source(source))
            && (ty == DONT_CARE || is_type(ty))
            && (severity == DONT_CARE || is_severity(severity));
        if !known {
            return Err(INVALID_ENUM);
        }
        if count > 0 && (source == DONT_CARE || ty == DONT_CARE || severity != DONT_CARE) {
            return Err(INVALID_OPERATION);
        }
        if count > 0 && ids.is_null() {
            return Err(INVALID_VALUE);
        }
        // SAFETY: the program lends so many numbers.
        let ids = (0..count).map(|i| unsafe { ids.add(i).read_unaligned() });
        let rule = Rule {
            source,
            ty,
            severity,
            ids: ids.collect(),
            on: on != 0,
        };
        // It takes the place of those of this group that it covers.
        let first = c.debug.groups.last().map_or(0, |(_, rules)| *rules);
        if rule.ids.is_empty() {
            let mut i = 0;
            let covers = |all: u32, one: u32| matches!(all, DONT_CARE) || all == one;
            c.debug.rules.retain(|old| {
                i += 1;
                i <= first
                    || !(covers(source, old.source)
                        && covers(ty, old.ty)
                        && covers(severity, old.severity))
            });
        }
        c.debug.rules.push(rule);
        Ok(())
    })
}

unsafe extern "C" fn insert(
    source: u32,
    ty: u32,
    id: u32,
    severity: u32,
    length: i32,
    text: *const c_char,
) {
    speak(|c| {
        if !is_own(source) || !is_type(ty) || !is_severity(severity) {
            return Err(INVALID_ENUM);
        }
        // SAFETY: as for this command.
        let text = unsafe { given(text, length, MAX_TEXT)? };
        c.debug.add(Message::new([source, ty, severity], id, text));
        Ok(())
    })
}

unsafe extern "C" fn set_callback(callback: Option<Callback>, user: *const c_void) {
    current(|c| {
        c.debug.callback = callback.map(|callback| (callback, user.expose_provenance()));
        Ok(())
    })
}

#[allow(clippy::too_many_arguments)]
unsafe extern "C" fn messages(
    count: u32,
    size: i32,
    sources: *mut u32,
    types: *mut u32,
    ids: *mut u32,
    severities: *mut u32,
    lengths: *mut i32,
    texts: *mut c_char,
) -> u32 {
    current(|c| {
        if size < 0 && !texts.is_null() {
            return Err(INVALID_VALUE);
        }
        let mut room = size.max(0) as usize;
        let mut end = texts;
        let mut n = 0;
        while n < count as usize {
            let Some(message) = c.debug.log.front() else {
                break;
            };
            let length = message.text.len();
            // SAFETY: each output has room for `count` numbers or is null, and the
            // texts have room for so many bytes as are left.
            unsafe {
                if !texts.is_null() {
                    if length > room {
                        break;
                    }
                    end.copy_from_nonoverlapping(message.text.as_ptr().cast(), length);
                    end = end.add(length);
                    room -= length;
                }
                let put = |out: *mut u32, value| {
                    if !out.is_null() {
                        out.add(n).write_unaligned(value);
                    }
                };
                put(sources, message.source);
                put(types, message.ty);
                put(ids, message.id);
                put(severities, message.severity);
                put(lengths.cast(), length as u32);
            }
            c.debug.log.pop_front();
            n += 1;
        }
        Ok(n as u32)
    })
}

unsafe extern "C" fn push(source: u32, id: u32, length: i32, text: *const c_char) {
    speak(|c| {
        if !is_own(source) {
            return Err(INVALID_ENUM);
        }
        // SAFETY: as for this command.
        let text = unsafe { given(text, length, MAX_TEXT)? };
        if c.debug.groups.len() + 1 >= MAX_GROUPS {
            return Err(STACK_OVERFLOW);
        }
        let message = Message::new([source, TYPE_PUSH, NOTIFICATION], id, text);
        c.debug.add(message.clone());
        c.debug.groups.push((message, c.debug.rules.len()));
        Ok(())
    })
}
extern "C" fn pop() {
    speak(|c| {
        let (mut message, rules) = c.debug.groups.pop().ok_or(STACK_UNDERFLOW)?;
        c.debug.rules.truncate(rules);
        message.ty = TYPE_POP;
        c.debug.add(message);
        Ok(())
    })
}

const KINDS: [(u32, &CStr); 11] = [
    (0x1702, c"glIsTexture"),
    (0x8074, c"glIsVertexArray"),
    (0x82e0, c"glIsBuffer"),
    (0x82e1, c"glIsShader"),
    (0x82e2, c"glIsProgram"),
    (0x82e3, c"glIsQuery"),
    (0x82e4, c"glIsProgramPipeline"),
    (0x82e6, c"glIsSampler"),
    (0x8d40, c"glIsFramebuffer"),
    (0x8d41, c"glIsRenderbuffer"),
    (0x8e22, c"glIsTransformFeedback"),
];

/// Whether there is an object of this kind with this name. No command may be running.
fn exists(kind: u32, name: u32) -> Result<()> {
    let (_, command) = KINDS
        .iter()
        .find(|(known, _)| *known == kind)
        .ok_or(INVALID_ENUM)?;
    // SAFETY: all of these commands have this signature, and the name ends with a zero.
    let is = unsafe {
        let command = get_proc(command.as_ptr());
        std::mem::transmute::<*const c_void, extern "C" fn(u32) -> u8>(command)
    };
    if name == 0 || is(name) == 0 {
        return Err(INVALID_VALUE);
    }
    Ok(())
}

/// Where the names of these objects are. Other contexts can see some of them.
fn labels<T>(c: &mut Binding, kind: u32, call: impl FnOnce(&mut Labels) -> Result<T>) -> Result<T> {
    match kind {
        0x8074 | 0x82e3 | 0x82e4 | 0x8d40 | 0x8e22 => call(&mut c.debug.labels),
        _ => call(&mut lock(&c.objects).labels),
    }
}

unsafe extern "C" fn label(kind: u32, name: u32, length: i32, text: *const c_char) {
    /// So many names can be left of objects that are gone.
    const MANY: usize = 1024;
    let known = exists(kind, name);
    let mut full = Vec::new();
    current(|c| {
        known?;
        let text = match text.is_null() {
            true => None,
            // SAFETY: as for this command.
            false => Some(unsafe { given(text, length, MAX_LABEL)? }),
        };
        labels(c, kind, |labels| {
            let Some(text) = text else {
                labels.0.remove(&(kind, name));
                return Ok(());
            };
            let text = String::from_utf8_lossy(text).into();
            labels.0.insert((kind, name), text);
            if labels.0.len() % MANY == 0 {
                full = labels.0.keys().copied().collect();
            }
            Ok(())
        })
    });
    full.retain(|&(kind, name)| exists(kind, name).is_err());
    if !full.is_empty() {
        current(|c| {
            labels(c, kind, |labels| {
                labels.0.retain(|key, _| !full.contains(key));
                Ok(())
            })
        });
    }
}

unsafe extern "C" fn get_label(
    kind: u32,
    name: u32,
    size: i32,
    length: *mut i32,
    out: *mut c_char,
) {
    let known = exists(kind, name);
    current(|c| {
        known?;
        if size < 0 {
            return Err(INVALID_VALUE);
        }
        labels(c, kind, |labels| {
            let text = labels.0.get(&(kind, name)).map_or("", |text| &text[..]);
            if out.is_null() {
                if !length.is_null() {
                    // SAFETY: one number.
                    unsafe { length.write_unaligned(text.len() as i32) };
                }
                return Ok(());
            }
            string_output(text, size, length, out)
        })
    })
}

/// The kinds of `GL_EXT_debug_label` as the ones above.
fn older(kind: u32) -> u32 {
    match kind {
        0x9151 => 0x82e0,
        0x8b48 => 0x82e1,
        0x8b40 => 0x82e2,
        0x9153 => 0x82e3,
        0x8a4f => 0x82e4,
        0x9154 => 0x8074,
        0x1702 | 0x82e6 | 0x8d40 | 0x8d41 | 0x8e22 => kind,
        _ => 0,
    }
}
unsafe extern "C" fn label_ext(kind: u32, name: u32, length: i32, text: *const c_char) {
    let length = match length {
        0 => -1,
        1.. => length,
        _ => return current(|_| Err(INVALID_VALUE)),
    };
    // SAFETY: the same command but for the meaning of zero.
    unsafe { label(older(kind), name, length, text) }
}
unsafe extern "C" fn get_label_ext(
    kind: u32,
    name: u32,
    size: i32,
    length: *mut i32,
    out: *mut c_char,
) {
    // SAFETY: the same command.
    unsafe { get_label(older(kind), name, size, length, out) }
}

pub(super) fn lookup(name: &[u8]) -> *const c_void {
    match name {
        b"glDebugMessageControl" => control as _,
        b"glDebugMessageInsert" => insert as _,
        b"glDebugMessageCallback" => set_callback as _,
        b"glGetDebugMessageLog" => messages as _,
        b"glPushDebugGroup" => push as _,
        b"glPopDebugGroup" => pop as _,
        b"glObjectLabel" => label as _,
        b"glGetObjectLabel" => get_label as _,
        b"glLabelObjectEXT" => label_ext as _,
        b"glGetObjectLabelEXT" => get_label_ext as _,
        _ => null(),
    }
}
