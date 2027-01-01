//! Copies into buffers, updates and fills, and copies between buffers and images.
//! The GPU does them between the passes and dispatches around them, so that
//! nobody has to wait. The CPU is faster for a few bytes, if nothing in flight
//! uses the buffers.
use super::kernel::{Batch, Ready};
use super::*;
use g31_compiler::graphics::{
    DriverWord, Stage as ShaderStage, compile_general_shader, link_compute,
};

/// Bytes that the CPU copies, and those that it only writes. It reads the
/// memory of the GPU slowly.
const FEW: [u64; 2] = [4 << 10, 64 << 10];
/// Bytes that come with commands and share a buffer, unless a single command
/// has more.
const STAGED: usize = 1 << 20;
const MAX_GROUPS: u64 = 65535;

/// Pieces of one size, at equal distances in the source and in the target.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Pieces {
    /// Where the first one starts on both sides, the source first. It is zero
    /// for a source that is no buffer.
    at: [u64; 2],
    bytes: u64,
    count: u64,
    /// From the start of one to the start of the next.
    step: [u64; 2],
}

impl Pieces {
    fn one(at: [u64; 2], bytes: u64) -> Self {
        Self {
            at,
            bytes,
            count: 1,
            step: [0; 2],
        }
    }

    /// From the start of the first to the end of the last one.
    fn span(&self) -> [u64; 2] {
        self.step.map(|step| (self.count - 1) * step + self.bytes)
    }

    fn ends(&self) -> [u64; 2] {
        let [from, to] = self.span();
        [self.at[0] + from, self.at[1] + to]
    }

    /// Whether everything about them is a multiple of `unit`.
    fn is_made_of(&self, unit: u64) -> bool {
        let [a, b] = self.at;
        let [c, d] = self.step;
        (a | b | c | d | self.bytes).is_multiple_of(unit)
    }

    /// Take in the piece of the next command. All of them will be done at the
    /// same time, so none may change what another one reads or writes. `alias`
    /// says that source and target are one buffer.
    fn join(&mut self, next: &Self, alias: bool) -> bool {
        let mut all = *self;
        if next.count != 1 {
            return false;
        }
        if self.count == 1 && next.at == self.ends() {
            all.bytes += next.bytes;
        } else {
            let last = self.count - 1;
            let step = [0, 1].map(|k| next.at[k].checked_sub(self.at[k] + last * self.step[k]));
            let [Some(from), Some(to)] = step else {
                return false;
            };
            if next.bytes != self.bytes
                || to < self.bytes
                || (self.count > 1 && self.step != [from, to])
            {
                return false;
            }
            all.step = [from, to];
            all.count += 1;
        }
        let ends = all.ends();
        if alias && all.at[0] < ends[1] && all.at[1] < ends[0] {
            return false;
        }
        *self = all;
        true
    }
}

/// A shader that goes over its elements.
#[derive(Clone, Copy)]
struct Form {
    fills: bool,
    /// Elements of four words, which are faster than single ones.
    wide: bool,
    /// For more than one piece.
    rows: bool,
}

const FORMS: usize = 8;
/// The code of these shaders.
pub(super) type Codes = [Option<Buffer>; FORMS];

impl Form {
    fn number(self) -> usize {
        usize::from(self.fills) | usize::from(self.wide) << 1 | usize::from(self.rows) << 2
    }

    fn element(self) -> u64 {
        if self.wide { 16 } else { 4 }
    }

    /// Elements that a workgroup takes of each piece, and pieces.
    fn local(self) -> [u64; 2] {
        if self.rows { [16, 4] } else { [64, 1] }
    }

    fn text(self) -> String {
        let element = if self.wide { "uvec4" } else { "uint" };
        let [width, height] = self.local();
        // What is stored behind the end goes to the last element. A copy puts there what the
        // last one has, but the words of a pattern are not all the same.
        let inside = match (self.fills && !self.wide, self.rows) {
            (true, _) => "if (at.x < shape.x && at.y < shape.y) ",
            (false, true) => "if (at.x < shape.x) ",
            (false, false) => "",
        };
        let (from, to) = match self.rows {
            false => ("at.x", "at.x"),
            true => ("at.y * shape.y + at.x", "at.y * shape.z + at.x"),
        };
        let (input, value) = match (self.fills, self.wide) {
            (false, _) => (
                format!(
                    "layout(std430, binding = 0) readonly buffer From {{ {element} from[]; }};"
                ),
                format!("from[{from}]"),
            ),
            (true, true) => (String::new(), "pattern".into()),
            (true, false) => (String::new(), "pattern[at.x & 3u]".into()),
        };
        format!(
            "#version 310 es
precision highp float;
precision highp int;
layout(local_size_x = {width}, local_size_y = {height}) in;
// Elements of a piece, and from one piece to the next on both sides. A fill has the number
// of pieces in the middle.
uniform highp uvec3 shape;
uniform highp uvec4 pattern;
{input}
layout(std430, binding = 1) writeonly buffer To {{ {element} to[]; }};
void main() {{
    uvec2 at = gl_GlobalInvocationID.xy;
    {inside}to[{to}] = {value};
}}"
        )
    }

    fn program(self) -> io::Result<&'static Program> {
        static PROGRAMS: [OnceLock<Program>; FORMS] = [const { OnceLock::new() }; FORMS];
        let place = &PROGRAMS[self.number()];
        if let Some(program) = place.get() {
            return Ok(program);
        }
        let text = self.text();
        let shader = compile_general_shader(ShaderStage::Compute, &text);
        let program = link_compute(&shader.map_err(io::Error::other)?);
        let program = program.map_err(io::Error::other)?;
        Ok(place.get_or_init(|| program))
    }
}

/// Where the bytes come from.
#[derive(Clone, Copy)]
enum From<'a> {
    Buffer(&'a Buffer),
    Data(&'a [u8]),
    /// Four words, over and over again in each piece.
    Pattern([u32; 4]),
}

#[derive(Clone, Copy)]
struct Transfer<'a> {
    from: From<'a>,
    to: &'a Buffer,
    pieces: Pieces,
}

impl<'a> Transfer<'a> {
    /// # Safety
    /// The caller lends what `desc` names.
    unsafe fn new(desc: &abi::Transfer) -> io::Result<Self> {
        let buffer = |handle: Handle, at: u64| {
            let bo = handle.cast::<Buffer>();
            if bo.is_null() || !bo.is_aligned() {
                return None;
            }
            // SAFETY: as for this function.
            let bo = unsafe { &*bo };
            let end = at.checked_add(desc.bytes);
            end.is_some_and(|end| end <= bo.size()).then_some(bo)
        };
        let to = buffer(desc.to, desc.to_offset).ok_or_else(|| refused!())?;
        let (from, at) = if !desc.from.is_null() {
            let from = buffer(desc.from, desc.from_offset).ok_or_else(|| refused!())?;
            (From::Buffer(from), desc.from_offset)
        } else if !desc.data.is_null() {
            let bytes = usize::try_from(desc.bytes).map_err(io::Error::other)?;
            // SAFETY: the caller lends so many bytes.
            let data = unsafe { std::slice::from_raw_parts(desc.data, bytes) };
            (From::Data(data), 0)
        } else {
            (From::Pattern(desc.pattern), 0)
        };
        Ok(Self {
            from,
            to,
            pieces: Pieces::one([at, desc.to_offset], desc.bytes),
        })
    }

    /// Take in the next one, if the order of the two does not matter.
    fn join(&mut self, next: &Self) -> bool {
        let (same, alias) = match (self.from, next.from) {
            (From::Buffer(a), From::Buffer(b)) => {
                (a.handle() == b.handle(), self.to.handle() == a.handle())
            }
            (From::Pattern(a), From::Pattern(b)) => (a == b, false),
            _ => (false, false),
        };
        same && self.to.handle() == next.to.handle() && self.pieces.join(&next.pieces, alias)
    }

    /// Bytes that come with the command.
    fn staged(&self) -> usize {
        match self.from {
            From::Data(data) => data.len().next_multiple_of(16),
            From::Buffer(_) | From::Pattern(_) => 0,
        }
    }

    /// Whether the CPU can do it without waiting for anything, and sooner than
    /// the GPU.
    fn is_quick(&self, st: &SessionState, batch: &Batch<'_>, idle: &mut Idle) -> bool {
        let reads = matches!(self.from, From::Buffer(_));
        self.pieces.bytes.saturating_mul(self.pieces.count) <= FEW[usize::from(!reads)]
            && idle.has(self.to, st, batch)
            && match self.from {
                From::Buffer(from) => idle.has(from, st, batch),
                From::Data(_) | From::Pattern(_) => true,
            }
    }

    fn by_cpu(&self, st: &mut SessionState) -> io::Result<()> {
        const MOST: usize = 4096;
        let mut chunk = [0; MOST];
        if let From::Pattern(words) = self.from {
            for (i, word) in chunk.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                *word = words[i % 4].to_le_bytes();
            }
        }
        let Pieces {
            at, count, step, ..
        } = self.pieces;
        for piece in 0..count {
            let [from_at, to_at] = [0, 1].map(|k| at[k] + piece * step[k]);
            let mut done = 0;
            while done < self.pieces.bytes {
                let bytes = (self.pieces.bytes - done).min(MOST as u64) as usize;
                let data = match self.from {
                    From::Buffer(from) => {
                        st.read_bo(from, from_at + done, &mut chunk[..bytes])?;
                        &chunk[..bytes]
                    }
                    From::Data(data) => &data[done as usize..][..bytes],
                    From::Pattern(_) => &chunk[..bytes],
                };
                self.to.write(to_at + done, data)?;
                done += bytes as u64;
            }
        }
        Ok(())
    }
}

/// Buffers that no job uses, as far as a call knows.
#[derive(Default)]
struct Idle(Vec<u32>);

impl Idle {
    fn has(&mut self, bo: &Buffer, st: &SessionState, batch: &Batch<'_>) -> bool {
        let handle = bo.handle();
        if batch.buffers.iter().any(|b| b.handle() == handle)
            || st.active_writes.iter().any(|w| w.owns(bo))
        {
            return false;
        }
        let known = self.0.contains(&handle);
        if !known && bo.is_idle() {
            self.0.push(handle);
            return true;
        }
        known
    }
}

impl Batch<'_> {
    /// Put bytes that come with a command where the GPU finds them. So many are
    /// still to come, these as well.
    fn stage(
        &mut self,
        session: &VkSession,
        data: &[u8],
        rest: usize,
    ) -> io::Result<(Buffer, u64)> {
        let bytes = data.len() as u64;
        if !matches!(self.staging.last(), Some((bo, used)) if used + bytes <= bo.size()) {
            let size = rest.min(STAGED).max(data.len());
            let size = u32::try_from(size).map_err(io::Error::other)?;
            let fresh = session.pool.data_buffer(&session.device, size)?;
            self.staging.push((fresh, 0));
        }
        let (bo, used) = self.staging.last_mut().ok_or_else(|| refused!())?;
        let at = *used;
        bo.write(at, data)?;
        *used = (at + bytes).next_multiple_of(16);
        Ok((bo.clone(), at))
    }

    /// Add a transfer. So many bytes that come with commands are still to come.
    fn transfer(
        &mut self,
        session: &VkSession,
        st: &mut SessionState,
        transfer: &Transfer<'_>,
        rest: usize,
    ) -> io::Result<()> {
        let mut pieces = transfer.pieces;
        if !pieces.is_made_of(4) {
            return Err(unsupported!());
        }
        let (from, pattern) = match transfer.from {
            From::Buffer(from) => (Some(from.clone()), [0; 4]),
            From::Data(data) => {
                let (staged, at) = self.stage(session, data, rest)?;
                pieces.at[0] = at;
                (Some(staged), [0; 4])
            }
            From::Pattern(words) => (None, words),
        };
        let fills = from.is_none();
        let sides = [from.as_ref(), Some(transfer.to)];
        if pieces.count > 1 {
            let form = Form {
                fills,
                wide: pieces.is_made_of(16),
                rows: true,
            };
            self.run(session, st, form, sides, &pieces, pattern)?;
        } else {
            // Vectors as far as possible, and then words.
            while pieces.bytes != 0 {
                let starts = pieces.at[0] | pieces.at[1];
                let form = Form {
                    fills,
                    wide: starts.is_multiple_of(16) && pieces.bytes >= 16,
                    rows: false,
                };
                let element = form.element();
                let most = form.local()[0] * MAX_GROUPS * element;
                let bytes = (pieces.bytes / element * element).min(most);
                let part = Pieces { bytes, ..pieces };
                self.run(session, st, form, sides, &part, pattern)?;
                pieces.bytes -= bytes;
                pieces.at[1] += bytes;
                if !fills {
                    pieces.at[0] += bytes;
                }
            }
        }
        for bo in sides.into_iter().flatten() {
            if !self.buffers.iter().any(|b| b.handle() == bo.handle()) {
                self.buffers.push(bo.clone());
            }
        }
        Ok(())
    }

    fn run(
        &mut self,
        session: &VkSession,
        st: &mut SessionState,
        form: Form,
        sides: [Option<&Buffer>; 2],
        pieces: &Pieces,
        pattern: [u32; 4],
    ) -> io::Result<()> {
        let word = |n: u64| u32::try_from(n).map_err(io::Error::other);
        let element = form.element();
        let elements = pieces.bytes / element;
        let local = form.local();
        let groups = [elements.div_ceil(local[0]), pieces.count.div_ceil(local[1])];
        if groups.iter().any(|&n| n > MAX_GROUPS) {
            return Err(unsupported!());
        }
        let program = form.program()?;
        let what = program.kernel().ok_or_else(|| refused!())?;
        let code = match &mut st.transfer_codes[form.number()] {
            Some(code) => code.clone(),
            empty => empty.insert(session.device.kernel_code(program)?).clone(),
        };
        let [from_step, to_step] = pieces.step.map(|step| word(step / element));
        let middle = if form.fills {
            word(pieces.count)
        } else {
            from_step
        };
        let shape = [word(elements)?, middle?, to_step?];
        let mut uniforms = vec![0f32; program.uniform_words()];
        for uniform in program.uniforms() {
            let words = match uniform.name.as_str() {
                "shape" => &shape[..],
                "pattern" => &pattern[..],
                _ => continue,
            };
            let to = uniforms.iter_mut().skip(uniform.word.into());
            to.zip(words).for_each(|(to, &n)| *to = f32::from_bits(n));
        }
        let span = pieces.span();
        for &(place, what_for) in &what.driver {
            let side = |k: u8| usize::from(what.buffers[usize::from(k)].binding == 1);
            let number = match what_for {
                DriverWord::Address(k) => {
                    let side = side(k);
                    let bo = sides[side].ok_or_else(|| refused!())?;
                    bo.gpu_va() + pieces.at[side]
                }
                DriverWord::Size(k) => span[side(k)],
                DriverWord::Last(k, bytes) => span[side(k)].saturating_sub(bytes.into()),
                DriverWord::Groups(_) | DriverWord::Image(..) => return Err(refused!()),
            };
            uniforms[usize::from(place)] = f32::from_bits(word(number)?);
        }
        self.ready.push(Ready {
            program,
            code,
            uniforms,
            image: None,
            groups: [groups[0] as u32, groups[1] as u32, 1],
        });
        Ok(())
    }
}

/// Put transfers together that can be done at the same time.
fn joined<'a>(all: impl Iterator<Item = Transfer<'a>>) -> Vec<Transfer<'a>> {
    let mut joined: Vec<Transfer<'a>> = Vec::new();
    for next in all.filter(|t| t.pieces.bytes != 0) {
        if !joined.last_mut().is_some_and(|last| last.join(&next)) {
            joined.push(next);
        }
    }
    joined
}

fn transfer_all(session: &VkSession, all: &[Transfer<'_>]) -> io::Result<()> {
    let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
    let st = &mut *st;
    st.flush_pending_work(&session.pooled)?;
    session.pooled.submit_chain()?;
    st.buffers_changed();
    let mut rest: usize = all.iter().map(Transfer::staged).sum();
    let mut batch = Batch::default();
    let mut idle = Idle::default();
    let mut failure = Ok(());
    for transfer in all {
        st.depth_uniform.remove(&transfer.to.mapping().reservation);
        let quick = transfer.is_quick(st, &batch, &mut idle);
        if !(quick && transfer.by_cpu(st).is_ok()) {
            let added = batch.transfer(session, st, transfer, rest);
            if added.is_err() {
                // The CPU can do everything, as soon as nobody uses the buffers.
                batch.submit(session, st)?;
                st.drain_all()?;
                failure = failure.and(transfer.by_cpu(st));
            }
            if added.is_err() || batch.is_full() {
                batch.submit(session, st)?;
                idle = Idle::default();
            }
        }
        rest -= transfer.staged();
    }
    batch.submit(session, st)?;
    failure
}

/// Copy texels between an image and a buffer that both have them in rows.
pub(super) fn copy_rows(
    session: &VkSession,
    c: &abi::ImageBufferCopy,
    buffer: &Buffer,
    image: &Buffer,
) -> io::Result<()> {
    let [bytes, count] = [c.width * c.bpp, c.height].map(u64::from);
    let [row, of_buffer] = [c.image_row_pitch, c.buffer_row_pitch].map(u64::from);
    let at = c.image_offset + u64::from(c.y) * row + u64::from(c.x * c.bpp);
    let mut sides = [(buffer, c.buffer_offset, of_buffer), (image, at, row)];
    if c.upload == 0 {
        sides.reverse();
    }
    let [(from, from_at, from_row), (to, to_at, to_row)] = sides;
    let at = [from_at, to_at];
    let pieces = if count == 1 || [from_row, to_row] == [bytes; 2] {
        Pieces::one(at, bytes * count)
    } else {
        Pieces {
            at,
            bytes,
            count,
            step: [from_row, to_row],
        }
    };
    let [from_end, to_end] = pieces.ends();
    if from_end > from.size() || to_end > to.size() || from_row < bytes || to_row < bytes {
        return Err(refused!());
    }
    let from = From::Buffer(from);
    transfer_all(session, &[Transfer { from, to, pieces }])
}

/// The same for an image that is compressed, or whose texels hold something else as well. The
/// GPU draws the texels where they belong.
pub(super) fn copy_packed(
    session: &VkSession,
    c: &abi::ImageBufferCopy,
    buffer: &Buffer,
) -> io::Result<()> {
    let bytes = c.width * c.bpp;
    // The buffer is like an image then. No pass may touch what lies between its rows.
    let like_image = (c.buffer_offset | u64::from(c.buffer_row_pitch)).is_multiple_of(64)
        && (c.upload != 0 || c.buffer_row_pitch == bytes);
    let keeps = match (c.upload != 0, c.format) {
        (true, VK_FMT_D24_UNORM_S8_UINT) => 0b1000,
        _ => 0,
    };
    if like_image {
        let plane = (buffer, c.buffer_offset, c.buffer_row_pitch);
        return blit_packed(session, c, plane, keeps);
    }
    let (plane, pitch) = {
        let mut st = session.state.lock().unwrap_or_else(|e| e.into_inner());
        st.blit_tmp_target(&session.device, [c.width, c.height])?
    };
    let rows = abi::ImageBufferCopy {
        image_offset: 0,
        image_row_pitch: pitch,
        x: 0,
        y: 0,
        ..*c
    };
    if c.upload != 0 {
        copy_rows(session, &rows, buffer, &plane)?;
        blit_packed(session, c, (&plane, 0, pitch), keeps)
    } else {
        blit_packed(session, c, (&plane, 0, pitch), keeps)?;
        copy_rows(session, &rows, buffer, &plane)
    }
}

/// Draw the texels of such a copy from a plane with nothing else, or to it. `keeps` has a bit
/// for each byte of a texel that stays as it is.
pub(super) fn blit_packed(
    session: &VkSession,
    c: &abi::ImageBufferCopy,
    (plane, at, pitch): (&Buffer, u64, u32),
    keeps: u32,
) -> io::Result<()> {
    let plane = std::ptr::from_ref(plane).cast_mut().cast();
    let size = [c.width, c.height];
    let whole = [0, 0, c.width as i32, c.height as i32];
    let [x, y] = [c.x as i32, c.y as i32];
    let part = [x, y, x + whole[2], y + whole[3]];
    let of_image = (c.image_bo, c.image_offset, c.image_row_pitch);
    let extent = [c.image_width, c.image_height];
    let mut sides = [((plane, at, pitch), size, whole), (of_image, extent, part)];
    if c.upload == 0 {
        sides.reverse();
    }
    let [(src, src_size, src_rect), (dst, dst_size, dst_rect)] = sides;
    let blit = abi::BlitDesc {
        src_bo: src.0,
        src_offset: src.1,
        src_width: src_size[0],
        src_height: src_size[1],
        src_stride: src.2,
        src_format: c.format,
        dst_bo: dst.0,
        dst_offset: dst.1,
        dst_width: dst_size[0],
        dst_height: dst_size[1],
        dst_stride: dst.2,
        dst_format: c.format,
        src_rect,
        dst_rect,
        filter: keeps << abi::BLIT_KEEPS,
        extra_rects: std::ptr::null(),
        extra_count: 0,
    };
    blit_inner(session, &blit)
}

pub(crate) unsafe extern "C" fn transfer_vk(
    session: Handle,
    transfers: *const abi::Transfer,
    count: u32,
) -> i32 {
    if session.is_null()
        || !session.cast::<VkSession>().is_aligned()
        || transfers.is_null()
        || !transfers.is_aligned()
    {
        return -1;
    }
    // SAFETY: the caller keeps the session, and what the descriptions name.
    let (s, all) = unsafe {
        let s = &*session.cast::<VkSession>();
        let descs = std::slice::from_raw_parts(transfers, count as usize);
        let all = descs.iter().map(|desc| Transfer::new(desc));
        (s, all.collect::<io::Result<Vec<_>>>())
    };
    let done = all.and_then(|all| transfer_all(s, &joined(all.into_iter())));
    s.outcome("a copy", done)
}

#[cfg(test)]
mod tests;
