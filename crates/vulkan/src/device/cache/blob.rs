//! VK_PIPELINE_CACHE_HEADER_VERSION_ONE followed by a bounded sequence
//! of little-endian compilation inputs. There are no pointers, driver
//! handles, allocator state or executable bytes in the payload.
use super::*;

pub(super) const HEADER: usize = 32;
const DIGEST: usize = 32;
const PREFIX: usize = HEADER + 4 + DIGEST;
const COMPUTE: u8 = 1;
const GRAPHICS: u8 = 2;
const SCATTER: u8 = 3;
pub(super) const MAX: usize = PREFIX + LIMIT;

fn header(gpu: u32, revision: u32) -> [u8; HEADER] {
    let vendor = if gpu == 0 { 0 } else { 0x13b5 };
    let mut h = [0; HEADER];
    for (w, b) in [HEADER as u32, 1, vendor, gpu]
        .into_iter()
        .zip(h.as_chunks_mut::<4>().0)
    {
        b.copy_from_slice(&w.to_le_bytes());
    }
    h[16..].copy_from_slice(&uuid(gpu, revision));
    h
}

impl Stage {
    fn write(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&(self.words.len() as u32).to_le_bytes());
        for word in &self.words {
            out.extend_from_slice(&word.to_le_bytes());
        }
        let name = self.name.as_bytes();
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name);
    }
}
impl Key {
    fn write(&self, out: &mut Vec<u8>, profile: Profile) {
        match &*self.0 {
            Input::Compute(s, specs) => {
                // A single static store can require the optional backend.
                // Remember the result of compilation, never a token.
                out.push(if matches!(profile, Profile::Scatter(_)) {
                    SCATTER
                } else {
                    COMPUTE
                });
                s.write(out);
                out.extend_from_slice(&(specs.len() as u32).to_le_bytes());
                for w in specs.as_flattened() {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            Input::Graphics(v, f) => {
                out.push(GRAPHICS);
                v.write(out);
                f.write(out);
            }
        }
    }
}

struct Reader<'a>(&'a [u8]);
impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (value, remaining) = self.0.split_at_checked(n)?;
        self.0 = remaining;
        Some(value)
    }
    fn word(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
    fn stage(&mut self) -> Option<Stage> {
        let count = self.word()? as usize;
        if !(5..=32768).contains(&count) || self.0.len() < 4 * count {
            return None;
        }
        let mut words = Vec::new();
        words.try_reserve_exact(count).ok()?;
        for _ in 0..count {
            words.push(self.word()?)
        }
        let size = self.word()? as usize;
        if words[0] != 0x07230203 || !(1..=256).contains(&size) {
            return None;
        }
        let entry = self.take(size)?;
        std::str::from_utf8(entry).ok()?;
        let name = CString::new(entry).ok()?;
        Some(Stage {
            requirements: Requirements::parse(&words),
            words,
            name,
        })
    }
    fn key(&mut self) -> Option<(Key, bool)> {
        let kind = self.take(1)?[0];
        let program = match kind {
            COMPUTE | SCATTER => {
                let s = self.stage()?;
                let n = self.word()? as usize;
                if n > 62 {
                    return None;
                }
                let mut specs = Vec::<[u32; 2]>::new();
                specs.try_reserve_exact(n).ok()?;
                for _ in 0..n {
                    let id = self.word()?;
                    if specs.last().is_some_and(|p| p[0] >= id) {
                        return None;
                    }
                    specs.push([id, self.word()?])
                }
                Input::Compute(s, specs)
            }
            GRAPHICS => Input::Graphics(self.stage()?, self.stage()?),
            _ => return None,
        };
        Some((Key(Arc::new(program)), kind == SCATTER))
    }
}

#[cfg(test)]
pub(super) fn parse(gpu: u32, revision: u32, input: &[u8]) -> Option<Vec<Key>> {
    decode(gpu, revision, input, true)
}

pub(super) fn for_device(
    gpu: u32,
    revision: u32,
    input: &[u8],
    compiler: Compiler,
) -> Option<Vec<Key>> {
    decode(gpu, revision, input, compiler.scatter.is_some())
}

fn decode(gpu: u32, revision: u32, input: &[u8], scatter: bool) -> Option<Vec<Key>> {
    if input.len() > MAX || !input.starts_with(&header(gpu, revision)) {
        return None;
    }
    if input.len() == HEADER {
        return Some(Vec::new());
    }
    let (prefix, digest) = input.split_at_checked(input.len().checked_sub(DIGEST)?)?;
    if Sha256::digest(prefix)[..] != *digest {
        return None;
    }
    let mut r = Reader(prefix.get(HEADER..)?);
    let n = r.word()? as usize;
    if !(1..=CAPACITY).contains(&n) {
        return None;
    }
    let mut all = Vec::new();
    all.try_reserve_exact(n).ok()?;
    // Tags can only exclude an input. Check structural validity and
    // duplicate keys across the entire blob before applying the filter.
    // Every retained module must still pass the actual compiler.
    let mut keep = [false; CAPACITY];
    for slot in &mut keep[..n] {
        let (next, needs_scatter) = r.key()?;
        if all.contains(&next) {
            return None;
        }
        all.push(next);
        *slot = scatter || !needs_scatter;
    }
    if !r.0.is_empty() {
        return None;
    }
    let mut keep = keep.into_iter();
    all.retain(|_| keep.next() == Some(true));
    Some(all)
}

impl Entries {
    pub(super) fn size(&self) -> usize {
        if self.ready.is_empty() {
            HEADER
        } else {
            PREFIX + self.bytes
        }
    }
    // A short Vulkan output must itself be a valid initial cache. Emit
    // complete records only. Prefer the most recently requested programs.
    pub(super) fn write(&self, gpu: u32, revision: u32, capacity: usize) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        if capacity < HEADER {
            return Ok(out);
        }
        out.try_reserve_exact(capacity.min(self.size()))
            .map_err(|_| OOM)?;
        out.extend_from_slice(&header(gpu, revision));
        let mut space = capacity.saturating_sub(PREFIX);
        let mut count = 0u32;
        for (key, program) in self.ready.iter().rev() {
            if key.bytes() > space {
                continue;
            }
            if count == 0 {
                out.extend_from_slice(&0u32.to_le_bytes());
            }
            key.write(&mut out, program.profile);
            space -= key.bytes();
            count += 1;
        }
        if count != 0 {
            out[HEADER..HEADER + 4].copy_from_slice(&count.to_le_bytes());
            let digest = Sha256::digest(&out);
            out.extend_from_slice(&digest);
        }
        Ok(out)
    }
}
