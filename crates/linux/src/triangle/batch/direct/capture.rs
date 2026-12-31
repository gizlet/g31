//! Transform feedback of general programs: vertex jobs alone, which store what
//! an application has asked for in its buffers. They find vertices, constants
//! and textures where those of a pass find them.
use super::*;
use encode::Memory;
use g31_bifrost::draw::{self, Invocation, VERTEX_JOB_BYTES};

/// Jobs for one draw, each for an instance.
const MAX_JOBS: usize = 4096;
/// Up to four buffers and the end of their table.
const OUTPUT_BUFFERS: usize = 16 * 5;
/// Memory for threads that need none, and the state of the shader.
const FIXED: usize = 64 + draw::STATE_BYTES;

/// Vertices for transform feedback, with all that their shader reads.
pub struct Captured<'a> {
    pub program: &'a Program,
    pub uniforms: &'a [f32],
    pub image: Option<&'a SampledImage>,
    pub mesh: &'a packed::GeneralMesh,
    /// What `Device::capture_code` has made for this program.
    pub code: &'a Buffer,
}

fn put(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

/// Tables with the textures and with the samplers of an image and those behind
/// it.
pub(super) fn put_tables(
    to: &mut Memory<'_>,
    device: &Device,
    image: Option<&SampledImage>,
) -> io::Result<[u64; 2]> {
    let Some(image) = image else {
        return Ok([0; 2]);
    };
    image.validate(device)?;
    let views: Vec<_> = image.views().map(|v| v.info).collect();
    let tables = pair::multi_descriptors(&views, device.info().texture_features)?;
    Ok([0, TEXTURE].map(|part| {
        let table = tables.iter().flat_map(|d| d[part..][..TEXTURE].iter());
        to.put(&table.copied().collect::<Vec<u8>>(), 32)
    }))
}

/// All memory that lookups in these images read.
pub(super) fn image_buffers<'a>(images: impl Iterator<Item = &'a SampledImage>) -> Vec<Buffer> {
    let mut buffers: Vec<Buffer> = Vec::new();
    for view in images.flat_map(SampledImage::views) {
        buffers.push(view.buffer.clone());
        buffers.extend(view.source.clone());
    }
    unique(buffers)
}

impl Device {
    pub(super) fn code_buffer(&self, bytes: &[u8]) -> io::Result<Buffer> {
        let code = self.allocate(bytes.len() as u32, MemoryKind::Code)?;
        code.write(0, bytes)?;
        code.seal();
        Ok(code)
    }

    /// The code of the form of `program` that writes to buffers.
    pub fn capture_code(&self, program: &Program) -> io::Result<Buffer> {
        let form = program.feedback().filter(|f| f.stage().is_some());
        let form = form.ok_or_else(|| invalid("a program without transform feedback"))?;
        self.code_buffer(form.code())
    }

    /// Write what the program captures of each vertex to the start of
    /// `targets`, instance after instance. The caller has submitted all its own
    /// passes that write what the program samples, and can have their leases.
    pub fn capture(
        &self,
        captured: &Captured<'_>,
        targets: &[&Buffer],
        owned: &[crate::ImageWrite],
        waits: &[&Fence],
    ) -> io::Result<Fence> {
        let Captured {
            program,
            uniforms,
            image,
            mesh,
            code,
        } = *captured;
        let unfit = || invalid("vertices that do not fit their transform feedback");
        let form = program.feedback().ok_or_else(unfit)?;
        let stage = form.stage().ok_or_else(unfit)?;
        let inputs = packed::Inputs::of(program).ok_or_else(unfit)?;
        let layout = mesh.draw_layout(inputs)?;
        let image = image.filter(|_| stage.samples);
        let views = image.map_or(0, SampledImage::view_count);
        let bytes = layout.vertices as u64 * layout.instances as u64;
        let mut room = targets.iter().zip(form.strides());
        if !mesh.fits(program)
            || layout.indices != 0
            || uniforms.len() != program.uniform_words()
            || targets.len() != form.strides().len()
            || stage.samples && !(image.is_some() && fits_textures(program, image))
            || !room.all(|(b, &stride)| {
                b.file_id() == self.id() && bytes * u64::from(stride) <= b.size()
            })
        {
            return Err(unfit());
        }
        // Outputs follow each other without a gap. The hardware leaves one
        // behind the vertices of an instance if it cannot represent their number.
        let gaps = layout.instances > 1
            && g31_bifrost::triangle::native::padded(layout.vertices) != layout.vertices;
        let jobs = if gaps { layout.instances } else { 1 };
        if jobs > MAX_JOBS {
            return Err(invalid("too many instances for transform feedback"));
        }

        let inline = if mesh.is_inline() { mesh.bytes() } else { 0 };
        let each = VERTEX_JOB_BYTES
            + 64
            + 4 * 64
            + MAX_INPUT_BUFFERS_BYTES
            + 8 * MAX_ATTRIBUTES
            + OUTPUT_BUFFERS
            + 8 * form.outputs().len()
            + 5 * 64;
        let words = if form.uses_uniform_buffer() {
            uniforms.len()
        } else {
            0
        };
        let used = FIXED + 2 * TEXTURE * views + 4 * words + 3 * 64 + jobs * each;
        let used = used.next_multiple_of(64) + inline;
        let scratch = (stage.private_bytes != 0)
            .then(|| tls::Layout::new(self.info(), stage.private_bytes, used, false))
            .transpose()?;
        let size = scratch.map_or(used as u32, tls::Layout::allocation);
        let pool = self.1.pool.as_ref();
        let memory = match pool.and_then(|pool| pool.take_data_buffer(self, size)) {
            Some(memory) => memory,
            None => self.allocate(size, MemoryKind::Data)?,
        };
        let mut data = vec![0u8; used];
        let gpu = memory.gpu_va();
        let first = {
            let mut to = Memory::new(&mut data[..used - inline], gpu);
            let mut storage = [0u8; 64];
            match scratch {
                Some(layout) => {
                    let words = layout.encode_direct(memory.mapping(), None)?.1;
                    storage[..32].copy_from_slice(&words);
                }
                None => put(&mut storage, 4, 31),
            }
            let storage = to.put(&storage, 64);
            let [textures, samplers] = put_tables(&mut to, self, image)?;
            let buffer = match words {
                0 => 0,
                // SAFETY: floats are words of the same size.
                n => to.words(
                    unsafe { std::slice::from_raw_parts(uniforms.as_ptr().cast::<u32>(), n) },
                    16,
                ),
            };
            let mut constants = [0u32; 64];
            let pairs = form
                .push_into(uniforms, buffer, 0, &mut constants)
                .map_err(io::Error::other)?
                / 2;
            let state = draw::vertex_state(draw::VertexState {
                code: code.gpu_va(),
                textures: (views as u32) << 16 | views as u32,
                attributes: layout.attrs,
                outputs: form.outputs().len() as u16,
                push_pairs: pairs as u32,
                wide_registers: stage.wide_registers,
            });
            let renderer = to.put(&state, 64);
            let vertices = if inline != 0 {
                gpu + (used - inline) as u64
            } else {
                let (buffer, offset) = mesh.gpu_slice(self)?;
                buffer.gpu_va() + offset
            };
            let (mut first, mut link) = (0, None);
            for i in 0..jobs {
                let layout = if gaps {
                    layout.instance(i).ok_or_else(unfit)?
                } else {
                    layout
                };
                form.push_into(uniforms, buffer, i as u32, &mut constants)
                    .map_err(io::Error::other)?;
                let push = to.words(&constants[..2 * pairs], 32);
                let mut buffers = [0u8; MAX_INPUT_BUFFERS_BYTES];
                let mut inputs = [0u8; 8 * MAX_ATTRIBUTES];
                let n = layout.write_inputs(vertices, &mut buffers, &mut inputs);
                let attribute_buffers = to.put(&buffers[..n], 32);
                let attributes = to.put(&inputs[..8 * usize::from(layout.attrs)], 8);
                let mut stored = [0u8; OUTPUT_BUFFERS];
                // Buffers start on 64 bytes. The outputs make up for the rest.
                let mut rest = [0u32; 4];
                let count = layout.vertices as u64 * layout.instances as u64;
                for (slot, (target, &stride)) in targets.iter().zip(form.strides()).enumerate() {
                    let step = count * u64::from(stride);
                    let at = target.gpu_va() + i as u64 * step;
                    rest[slot] = (at & 63) as u32;
                    stored[16 * slot..][..8].copy_from_slice(&(at & !63 | 1).to_le_bytes());
                    put(&mut stored, 16 * slot + 8, stride);
                    put(&mut stored, 16 * slot + 12, step as u32 + rest[slot]);
                }
                let varying_buffers = to.put(&stored, 32);
                let outputs = form.outputs().iter().flat_map(|o| {
                    let varying = triangle::Varying {
                        numbers: triangle::Numbers::Words,
                        lanes: o.components,
                        offset: 0,
                    };
                    let rest = rest[usize::from(o.buffer)];
                    [varying.format() | u32::from(o.buffer), o.offset + rest]
                });
                let varyings = to.words(&outputs.collect::<Vec<_>>(), 64);
                let vertex = draw::Stage {
                    flags: layout.instance_flags(),
                    push,
                    renderer,
                    attribute_buffers,
                    attributes,
                    textures,
                    samplers,
                    varying_buffers,
                    varyings,
                    storage,
                    ..Default::default()
                };
                let invocation = Invocation::new(layout.vertices as u32, layout.instances as u32);
                let mut job = [0u8; VERTEX_JOB_BYTES];
                let count = layout.vertices as u32;
                draw::vertex_job(&mut job, i as u32 + 1, 0, invocation, count, &vertex);
                let (at, address) = to.place(&job, 64);
                match link.replace(at) {
                    Some(before) => to.link(before + draw::NEXT, address),
                    None => first = address,
                }
            }
            first
        };
        if inline != 0 {
            mesh.write_payload_into(&mut data[used - inline..])?;
        }
        memory.write(0, &data)?;

        // Vertices can come from an earlier capture. The kernel orders jobs
        // that name the same buffer.
        let vertices = (inline == 0).then(|| mesh.gpu_slice(self)).transpose()?;
        let mut kept = vec![&memory, code];
        kept.extend(vertices.iter().map(|(buffer, _)| buffer));
        kept.extend(mesh.extra_gpu_bos().iter().flatten());
        let images = image_buffers(image.into_iter());
        let images: Vec<&Buffer> = images.iter().collect();
        let readers = crate::submit::Readers {
            images: &images,
            beside_others: true,
        };
        let finish =
            self.submit_compute_batch_fast(first, &kept, targets, readers, owned, waits)?;
        if let Some(pool) = pool {
            pool.retire_data_buffer(memory, &finish);
        }
        Ok(finish)
    }
}
