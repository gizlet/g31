//! In-memory deduplication + optional persistent SPIR-V manifest warmup cache
//! for Vulkan `vk_fast` graphics shaders.
//!
//! Matches `cache::implicit`: only validated SPIR-V + entry-point names are
//! written to disk (never untrusted executable bytes). Writes reuse `disk::Disk`
//! for `O_NOFOLLOW`, `flock`, `sync_all`, atomic `renameat`, and eviction.
//! Under `cfg(test)`, automatic disk access is disabled so tests stay isolated
//! unless they explicitly call `with_disk_at`.

use super::*;
use crate::device::graphics::vk_fast::Program as VkFastProgram;
use disk::Disk;
use sha2::{Digest, Sha256};
use std::{
    collections::VecDeque,
    ffi::CString,
    sync::atomic::{AtomicBool, Ordering},
    thread,
};

const VK_FAST_MAGIC: &[u8; 8] = b"G31VKFST";
const VK_FAST_VERSION: u32 = 1;
const VK_FAST_DRIVER: &CStr = c"g31-vk-fast";
const VK_FAST_SALT: &[u8] = b"g31-vk-fast-v1\0";
const VK_FAST_CAP: usize = 128;
const VK_FAST_BYTE_LIMIT: usize = 8 << 20;
const DIGEST_LEN: usize = 32;
const PREFIX_LEN: usize = 8 + 4 + 16 + 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::device) struct VkFastKey {
    pub vs_words: Vec<u32>,
    pub vs_entry: CString,
    pub fs_words: Vec<u32>,
    pub fs_entry: CString,
}

impl VkFastKey {
    pub(in crate::device) fn new(
        vs_words: &[u32],
        vs_entry: &CStr,
        fs_words: &[u32],
        fs_entry: &CStr,
    ) -> Result<Self> {
        let mut vw = Vec::new();
        vw.try_reserve_exact(vs_words.len()).map_err(|_| OOM)?;
        vw.extend_from_slice(vs_words);
        let mut fw = Vec::new();
        fw.try_reserve_exact(fs_words.len()).map_err(|_| OOM)?;
        fw.extend_from_slice(fs_words);
        Ok(Self {
            vs_words: vw,
            vs_entry: vs_entry.to_owned(),
            fs_words: fw,
            fs_entry: fs_entry.to_owned(),
        })
    }

    fn bytes(&self) -> usize {
        self.vs_words.len() * 4
            + self.fs_words.len() * 4
            + self.vs_entry.as_bytes().len()
            + self.fs_entry.as_bytes().len()
            + 16
    }

    fn write(&self, out: &mut Vec<u8>) {
        for (words, entry) in [
            (&self.vs_words, &self.vs_entry),
            (&self.fs_words, &self.fs_entry),
        ] {
            out.extend_from_slice(&(words.len() as u32).to_le_bytes());
            for &w in words {
                out.extend_from_slice(&w.to_le_bytes());
            }
            let name = entry.as_bytes();
            out.extend_from_slice(&(name.len() as u32).to_le_bytes());
            out.extend_from_slice(name);
        }
    }
}

fn encode_manifest(uuid: [u8; 16], keys: &[VkFastKey]) -> Vec<u8> {
    let total = PREFIX_LEN + keys.iter().map(VkFastKey::bytes).sum::<usize>() + DIGEST_LEN;
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(VK_FAST_MAGIC);
    out.extend_from_slice(&VK_FAST_VERSION.to_le_bytes());
    out.extend_from_slice(&uuid);
    out.extend_from_slice(&(keys.len() as u32).to_le_bytes());
    for k in keys {
        k.write(&mut out);
    }
    let digest = Sha256::digest(&out);
    out.extend_from_slice(&digest);
    out
}

fn decode_manifest(uuid: [u8; 16], input: &[u8]) -> Option<Vec<VkFastKey>> {
    if input.len() < PREFIX_LEN + DIGEST_LEN || input.len() > blob::MAX {
        return None;
    }
    let (body, trailer) = input.split_at(input.len() - DIGEST_LEN);
    if Sha256::digest(body)[..] != *trailer {
        return None;
    }
    if &body[0..8] != VK_FAST_MAGIC {
        return None;
    }
    let version = u32::from_le_bytes(body[8..12].try_into().ok()?);
    if version != VK_FAST_VERSION || body[12..28] != uuid {
        return None;
    }
    let count = u32::from_le_bytes(body[28..32].try_into().ok()?) as usize;
    if count > VK_FAST_CAP {
        return None;
    }
    let mut pos = PREFIX_LEN;
    let read_u32 = |pos: &mut usize| -> Option<u32> {
        let end = pos.checked_add(4)?;
        let val = u32::from_le_bytes(body.get(*pos..end)?.try_into().ok()?);
        *pos = end;
        Some(val)
    };
    let read_stage = |pos: &mut usize| -> Option<(Vec<u32>, CString)> {
        let wc = read_u32(pos)? as usize;
        if !(5..=65536).contains(&wc) {
            return None;
        }
        let mut words = Vec::new();
        words.try_reserve_exact(wc).ok()?;
        for _ in 0..wc {
            words.push(read_u32(pos)?);
        }
        if words[0] != 0x07230203 {
            return None;
        }
        let nlen = read_u32(pos)? as usize;
        if !(1..=256).contains(&nlen) {
            return None;
        }
        let end = pos.checked_add(nlen)?;
        let name_bytes = body.get(*pos..end)?;
        *pos = end;
        std::str::from_utf8(name_bytes).ok()?;
        let name = CString::new(name_bytes).ok()?;
        Some((words, name))
    };
    let mut keys = Vec::new();
    keys.try_reserve_exact(count).ok()?;
    for _ in 0..count {
        let (vs_words, vs_entry) = read_stage(&mut pos)?;
        let (fs_words, fs_entry) = read_stage(&mut pos)?;
        let key = VkFastKey {
            vs_words,
            vs_entry,
            fs_words,
            fs_entry,
        };
        if keys.contains(&key) {
            return None;
        }
        keys.push(key);
    }
    if pos != body.len() {
        return None;
    }
    Some(keys)
}

type VkFastFlight = Arc<OnceLock<Result<Arc<VkFastProgram>>>>;

#[derive(Default)]
struct VkFastEntries {
    ready: VecDeque<(VkFastKey, Arc<VkFastProgram>)>,
    active: Vec<(VkFastKey, VkFastFlight)>,
    bytes: usize,
}

impl VkFastEntries {
    fn insert(&mut self, key: VkFastKey, value: Arc<VkFastProgram>) {
        if self.ready.iter().any(|(k, _)| *k == key) {
            return;
        }
        let bytes = key.bytes();
        if bytes > VK_FAST_BYTE_LIMIT {
            return;
        }
        while self.ready.len() >= VK_FAST_CAP || self.bytes + bytes > VK_FAST_BYTE_LIMIT {
            let Some((old, _)) = self.ready.pop_front() else {
                return;
            };
            self.bytes -= old.bytes();
        }
        self.ready.push_back((key, value));
        self.bytes += bytes;
    }
}

#[derive(Default)]
struct VkFastStore(Mutex<VkFastEntries>);

impl VkFastStore {
    fn get_or_compile(
        &self,
        key: VkFastKey,
        build: impl FnOnce(&VkFastKey) -> Result<Arc<VkFastProgram>>,
    ) -> Result<(Arc<VkFastProgram>, bool)> {
        let slot = {
            let mut table = self.0.lock().unwrap();
            if let Some(i) = table.ready.iter().position(|(k, _)| *k == key) {
                let pair = table.ready.remove(i).unwrap();
                let hit = pair.1.clone();
                table.ready.push_back(pair);
                return Ok((hit, true));
            }
            if let Some((_, slot)) = table.active.iter().find(|(k, _)| *k == key) {
                slot.clone()
            } else {
                if table.active.len() >= VK_FAST_CAP {
                    return Err(OOM);
                }
                let slot = Arc::new(OnceLock::new());
                table.active.push((key.clone(), slot.clone()));
                slot
            }
        };
        let result = slot.get_or_init(|| build(&key)).clone();
        let mut table = self.0.lock().unwrap();
        if let Some(i) = table.active.iter().position(|(_, v)| Arc::ptr_eq(v, &slot)) {
            table.active.swap_remove(i);
            if let Ok(program) = &result {
                table.insert(key, program.clone());
            }
        }
        result.map(|p| (p, false))
    }
}

struct Persistent {
    disk: Arc<Disk>,
    uuid: [u8; 16],
    stop: Arc<AtomicBool>,
    worker: Option<thread::JoinHandle<()>>,
}

#[derive(Default)]
pub(in crate::device) struct VkFastCache {
    memory: Arc<VkFastStore>,
    persistent: Option<Persistent>,
    used: AtomicBool,
}

impl VkFastCache {
    pub(in crate::device) fn with_disk(
        gpu: u32,
        revision: u32,
        app: [u8; 32],
        ops: &'static g31_abi::GraphicsVk,
    ) -> Self {
        if cfg!(test) {
            return Self::default();
        }
        let id = uuid(gpu, revision);
        let Some(disk) = Disk::open_sub(VK_FAST_DRIVER, VK_FAST_SALT, id, app) else {
            return Self::default();
        };
        Self::start(disk, id, move |k| {
            let raw = unsafe {
                (ops.compile_vk)(
                    k.vs_words.as_ptr(),
                    k.vs_words.len(),
                    k.vs_entry.as_ptr(),
                    k.fs_words.as_ptr(),
                    k.fs_words.len(),
                    k.fs_entry.as_ptr(),
                )
            };
            if raw.is_null() {
                return Err(UNSUPPORTED);
            }
            let mut pinfo = g31_abi::vk::ProgramInfo::default();
            if unsafe { !(ops.program_vk_info)(raw, &mut pinfo) } {
                unsafe { (ops.destroy_vk_program)(raw) };
                return Err(UNSUPPORTED);
            }
            Ok(Arc::new(VkFastProgram {
                ops,
                raw,
                info: pinfo,
            }))
        })
    }

    fn start(
        disk: Disk,
        uuid: [u8; 16],
        compile: impl Fn(&VkFastKey) -> Result<Arc<VkFastProgram>> + Send + 'static,
    ) -> Self {
        let disk = Arc::new(disk);
        let memory = Arc::<VkFastStore>::default();
        let stop = Arc::new(AtomicBool::new(false));
        let worker = {
            let (disk, memory, stop) = (disk.clone(), memory.clone(), stop.clone());
            thread::Builder::new()
                .name("g31-vk-fast-warmup".into())
                .spawn(move || {
                    let Some(raw) = disk.read() else { return };
                    let Some(keys) = decode_manifest(uuid, &raw) else {
                        return;
                    };
                    for k in keys {
                        if stop.load(Ordering::Acquire) {
                            break;
                        }
                        let _ = memory.get_or_compile(k, |key| compile(key));
                    }
                })
                .ok()
        };
        Self {
            memory,
            persistent: Some(Persistent {
                disk,
                uuid,
                stop,
                worker,
            }),
            used: AtomicBool::new(false),
        }
    }

    pub(in crate::device) fn get_or_compile(
        &self,
        key: VkFastKey,
        build: impl FnOnce(&VkFastKey) -> Result<Arc<VkFastProgram>>,
    ) -> Result<(Arc<VkFastProgram>, bool)> {
        self.used.store(true, Ordering::Relaxed);
        self.memory.get_or_compile(key, build)
    }

    pub(in crate::device) fn flush_manifest(&self) {
        let Some(p) = &self.persistent else { return };
        if !self.used.load(Ordering::Relaxed) {
            return;
        }
        let keys: Vec<VkFastKey> = {
            let entries = self.memory.0.lock().unwrap();
            if entries.ready.is_empty() {
                return;
            }
            entries.ready.iter().map(|(k, _)| k.clone()).collect()
        };
        let bytes = encode_manifest(p.uuid, &keys);
        if bytes.len() <= blob::MAX {
            let _ = p.disk.write(&bytes);
        }
    }
}

impl Drop for VkFastCache {
    fn drop(&mut self) {
        if let Some(p) = &mut self.persistent {
            p.stop.store(true, Ordering::Release);
            if let Some(worker) = p.worker.take() {
                let _ = worker.join();
            }
        }
        self.flush_manifest();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs::{self, DirBuilder},
        os::unix::fs::DirBuilderExt,
        path::PathBuf,
        sync::atomic::AtomicUsize,
    };

    struct TempRoot(PathBuf);
    impl TempRoot {
        fn new() -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let dir = std::env::temp_dir().canonicalize().unwrap().join(format!(
                "g31-vk-fast-cache-test-{}-{}",
                std::process::id(),
                SEQ.fetch_add(1, Ordering::Relaxed)
            ));
            DirBuilder::new().mode(0o700).create(&dir).unwrap();
            Self(dir)
        }
    }
    impl Drop for TempRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn spv(bytes: &[u8]) -> Vec<u32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect()
    }

    #[test]
    fn manifest_round_trip_and_corruption_fallback() {
        let root = TempRoot::new();
        let id = uuid(0x7003, 1);
        let disk = Disk::at_sub(&root.0, VK_FAST_DRIVER, VK_FAST_SALT, id, [3; 32]).unwrap();
        let vs = spv(include_bytes!(
            "../../../../compiler/tests/shaders/vulkan.vert.spv"
        ));
        let fs = spv(include_bytes!(
            "../../../../compiler/tests/shaders/vulkan.frag.spv"
        ));
        let key = VkFastKey::new(&vs, c"main", &fs, c"main").unwrap();
        let encoded = encode_manifest(id, std::slice::from_ref(&key));
        assert_eq!(decode_manifest(id, &encoded).unwrap(), vec![key.clone()]);
        assert!(decode_manifest(uuid(0x7004, 1), &encoded).is_none());

        // Single bit flip in payload or header must cleanly fall back to None.
        let mut corrupt = encoded.clone();
        corrupt[PREFIX_LEN] ^= 1;
        assert!(decode_manifest(id, &corrupt).is_none());
        assert!(decode_manifest(id, &encoded[..PREFIX_LEN]).is_none());

        disk.write(&encoded).unwrap();
        assert_eq!(
            decode_manifest(id, &disk.read().unwrap()).unwrap(),
            vec![key]
        );
    }

    #[test]
    fn in_memory_dedup_compiles_once_and_hits_cache() {
        let vs = spv(include_bytes!(
            "../../../../compiler/tests/shaders/vulkan.vert.spv"
        ));
        let fs = spv(include_bytes!(
            "../../../../compiler/tests/shaders/vulkan.frag.spv"
        ));
        let k1 = VkFastKey::new(&vs, c"main", &fs, c"main").unwrap();
        let k2 = k1.clone();
        let api = unsafe {
            g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::GRAPHICS_VK_FEATURES).unwrap()
        };
        let ops = unsafe { api.graphics_vk().unwrap() };
        let cache = VkFastCache::default();
        let compiles = AtomicUsize::new(0);
        let compile = |k: &VkFastKey| -> Result<Arc<VkFastProgram>> {
            compiles.fetch_add(1, Ordering::Relaxed);
            let raw = unsafe {
                (ops.compile_vk)(
                    k.vs_words.as_ptr(),
                    k.vs_words.len(),
                    k.vs_entry.as_ptr(),
                    k.fs_words.as_ptr(),
                    k.fs_words.len(),
                    k.fs_entry.as_ptr(),
                )
            };
            if raw.is_null() {
                return Err(UNSUPPORTED);
            }
            let mut info = g31_abi::vk::ProgramInfo::default();
            assert!(unsafe { (ops.program_vk_info)(raw, &mut info) });
            Ok(Arc::new(VkFastProgram { ops, raw, info }))
        };
        let (p1, hit1) = cache.get_or_compile(k1, compile).unwrap();
        let (p2, hit2) = cache.get_or_compile(k2, compile).unwrap();
        assert!(!hit1);
        assert!(hit2);
        assert!(Arc::ptr_eq(&p1, &p2));
        assert_eq!(compiles.load(Ordering::Relaxed), 1);
    }
}
