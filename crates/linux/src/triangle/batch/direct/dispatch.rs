//! Dispatches of compute programs from the general compiler. A shader finds
//! constants and textures where those of a draw find them. The addresses of
//! its buffers are among the constants.
use super::*;
use g31_bifrost::draw::{self, DISPATCH_JOB_BYTES, Grid, KernelState};
use g31_bifrost::{Scratch, Workgroups};
use memory::Jobs;

/// Jobs in one submission.
const MAX_DISPATCHES: usize = 4096;
/// Memory of all workgroups on a core. With less of it than workgroups that
/// could run, the hardware lets some of them wait.
const SHARED_BYTES: u32 = 1 << 20;
const PAGE: usize = 4096;

/// A compute shader for a grid of workgroups, with all that it reads.
#[derive(Clone, Copy)]
pub struct Dispatch<'a> {
    pub program: &'a Program,
    /// With the words that the driver fills, and those of uniform blocks.
    pub uniforms: &'a [f32],
    pub image: Option<&'a SampledImage>,
    /// What `Device::kernel_code` has made for this program.
    pub code: &'a Buffer,
    pub groups: [u32; 3],
}

/// What a dispatch needs in the memory of its submission.
struct Plan {
    grid: Grid,
    /// Memory of each thread and of each workgroup.
    scratch: Scratch,
    /// Words of uniforms that the shader loads.
    loaded: usize,
    views: usize,
    /// Bytes of the tables of its textures.
    textures: usize,
}

impl Plan {
    fn new(device: &Device, of: &Dispatch<'_>) -> io::Result<Self> {
        let unfit = || invalid("a dispatch that does not fit its program");
        let kernel = of.program.kernel().ok_or_else(unfit)?;
        if of.uniforms.len() != of.program.uniform_words()
            || !textures::fit(of.program, of.image)
            || of.groups.contains(&0)
        {
            return Err(unfit());
        }
        let grid = Grid::new(kernel.local_size, of.groups)
            .ok_or_else(|| invalid("too many workgroups in a dispatch"))?;
        let info = device.info();
        let threads = |n: u64| u32::try_from(n).map_err(io::Error::other);
        let most = threads(info.max_threads)?.max(1);
        let stacks = match info.thread_tls_alloc {
            0 => most,
            n => threads(n)?,
        };
        let shared = (kernel.shared_bytes != 0).then(|| {
            let bytes = kernel.shared_bytes.next_power_of_two().max(128);
            let threads: u32 = kernel.local_size.iter().product();
            Workgroups {
                bytes_per_group: bytes,
                resident_per_core: most.div_ceil(threads).min(SHARED_BYTES / bytes),
                counts: Some(of.groups),
            }
        });
        let own = kernel.private_bytes;
        let scratch = Scratch::plan(info.shader_present, stacks, own, shared);
        Ok(Self {
            grid,
            scratch: scratch.map_err(io::Error::other)?,
            loaded: match of.program.uses_uniform_buffer() {
                true => of.uniforms.len(),
                false => 0,
            },
            views: of.image.map_or(0, SampledImage::view_count),
            textures: match of.image {
                Some(image) => textures::room(device, image)?,
                None => 0,
            },
        })
    }

    /// Bytes of its descriptors at most.
    fn bytes(&self) -> usize {
        draw::STATE_BYTES
            + DISPATCH_JOB_BYTES
            + 64 * 4
            + self.textures
            + 4 * self.loaded
            + 32
            + 5 * 64
    }
}

impl Device {
    /// The code of a program with a compute shader.
    pub fn kernel_code(&self, program: &Program) -> io::Result<Buffer> {
        if program.kernel().is_none() {
            return Err(invalid("a program without a compute shader"));
        }
        self.code_buffer(program.code())
    }

    /// Run dispatches one after the other. Their shaders may change all of
    /// `changed`, and read all of `read` besides their textures. The caller has
    /// submitted all its own passes that write any of these images, and can have
    /// their leases.
    pub fn dispatch(
        &self,
        dispatches: &[Dispatch<'_>],
        changed: &[&Buffer],
        read: &[&Buffer],
        owned: &[crate::ImageWrite],
        waits: &[&Fence],
    ) -> io::Result<Fence> {
        if dispatches.is_empty()
            || dispatches.len() > MAX_DISPATCHES
            || changed.iter().chain(read).any(|b| b.file_id() != self.id())
        {
            return Err(invalid("dispatches that nobody can run"));
        }
        let plans = dispatches.iter().map(|d| Plan::new(self, d));
        let plans = plans.collect::<io::Result<Vec<_>>>()?;
        let used: usize = plans.iter().map(Plan::bytes).sum();
        // Only one of them runs at a time, so that all can have the same
        // memory for their threads.
        let largest = |k: usize| plans.iter().map(|p| p.scratch.sizes()[k]).max();
        let [own, shared] = [0, 1].map(|k| largest(k).unwrap_or(0));
        let own_at = used.next_multiple_of(PAGE);
        let shared_at = own_at + (own as usize).next_multiple_of(PAGE);
        let size = match own + shared {
            0 => used,
            _ => shared_at + shared as usize,
        };
        let size = u32::try_from(size).map_err(io::Error::other)?;
        let pool = self.1.pool.as_ref();
        let memory = match pool.and_then(|pool| pool.take_data_buffer(self, size)) {
            Some(memory) => memory,
            None => self.allocate(size, MemoryKind::Data)?,
        };
        let gpu = memory.gpu_va();
        let mut data = vec![0u8; used];
        let mut to = Memory::new(&mut data, gpu);
        let mut jobs = Jobs::default();
        for (i, (d, plan)) in dispatches.iter().zip(&plans).enumerate() {
            // Addresses of memory that a shader does not have are zero.
            let at = |bytes: u32, at: usize| match bytes {
                0 => 0,
                _ => gpu + at as u64,
            };
            let [own, shared] = plan.scratch.sizes();
            let scratch = plan.scratch.encode(at(own, own_at), at(shared, shared_at));
            let mut storage = [0; 64];
            storage[..32].copy_from_slice(&scratch.map_err(io::Error::other)?);
            let storage = to.put(&storage, 64);
            let [textures, samplers] = match d.image {
                Some(image) => textures::place(image, None, &mut to)?,
                None => [0; 2],
            };
            let loaded = match plan.loaded {
                0 => 0,
                // SAFETY: floats are words of the same size.
                n => to.words(
                    unsafe { std::slice::from_raw_parts(d.uniforms.as_ptr().cast::<u32>(), n) },
                    16,
                ),
            };
            let mut constants = [0u32; 64];
            let stage = g31_compiler::graphics::Stage::Compute;
            let count = d
                .program
                .push_into_with_ubuf(stage, [1, 1], d.uniforms, loaded, &mut constants)
                .map_err(io::Error::other)?;
            let push = to.words(&constants[..count], 64);
            let kernel = d.program.kernel();
            let kernel = kernel.ok_or_else(|| invalid("a program without a compute shader"))?;
            let state = draw::kernel_state(KernelState {
                code: d.code.gpu_va(),
                textures: (plan.views as u32) << 16 | plan.views as u32,
                push_pairs: count as u32 / 2,
                wide_registers: kernel.wide_registers,
                barrier: kernel.barrier,
                numbers: kernel.thread_words,
            });
            let stage = draw::Stage {
                push,
                renderer: to.put(&state, 64),
                textures,
                samplers,
                storage,
                ..Default::default()
            };
            let mut job = [0u8; DISPATCH_JOB_BYTES];
            draw::dispatch_job(&mut job, i as u32 + 1, 0, plan.grid, &stage);
            let place = to.leave(DISPATCH_JOB_BYTES, 64);
            // SAFETY: all of this is in `data`.
            unsafe {
                place.write(&job);
                jobs.add(place, draw::NEXT);
            }
        }
        memory.write(0, &data)?;

        let mut kept = vec![&memory];
        kept.extend(dispatches.iter().map(|d| d.code));
        // The next dispatch may change the same buffers while this one runs.
        // The kernel orders the two, and a lease would refuse the next.
        for &buffer in changed {
            buffer.invalidate_crc();
            kept.push(buffer);
        }
        let images = textures::buffers(dispatches.iter().filter_map(|d| d.image))?;
        let images: Vec<&Buffer> = images.iter().chain(read.iter().copied()).collect();
        let readers = crate::submit::Readers {
            images: &images,
            beside_others: true,
        };
        let finish =
            self.submit_compute_batch_fast(jobs.first, &kept, &[], readers, owned, waits)?;
        if let Some(pool) = pool {
            pool.retire_data_buffer(memory, &finish);
        }
        Ok(finish)
    }
}
