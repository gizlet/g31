//! Transform feedback of general programs: vertex jobs alone, which store what
//! an application has asked for in its buffers. They find vertices, constants
//! and textures where those of a pass find them.
use super::*;
use g31_bifrost::draw::{self, Invocation, VERTEX_JOB_BYTES};
use memory::Jobs;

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
}

/// Tells the code for captures from that for draws.
const FORM: u64 = 1 << 63;

fn put(out: &mut [u8], at: usize, value: u32) {
    out[at..at + 4].copy_from_slice(&value.to_le_bytes());
}

impl Device {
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
        } = *captured;
        let unfit = || invalid("vertices that do not fit their transform feedback");
        let form = program.feedback().ok_or_else(unfit)?;
        let stage = form.stage().ok_or_else(unfit)?;
        let inputs = packed::Inputs::of(program).ok_or_else(unfit)?;
        let layout = mesh.draw_layout(inputs)?;
        let image = image.filter(|_| stage.samples);
        let views = image.map_or(0, SampledImage::view_count);
        let tables = image.map_or(Ok(0), |image| textures::room(self, image))?;
        let bytes = layout.vertices as u64 * layout.instances as u64;
        let mut room = targets.iter().zip(form.strides());
        if !mesh.fits(program)
            || layout.indices != 0
            || uniforms.len() != program.uniform_words()
            || targets.len() != form.strides().len()
            || stage.samples && !(image.is_some() && textures::fit(program, image))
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
        let used = FIXED + tables + 4 * words + 4 * 64 + jobs * each;
        let used = used.next_multiple_of(64) + inline;
        let mut supply = Shared::new(self);
        let mut storage = [0u8; 64];
        match stage.private_bytes {
            0 => put(&mut storage, 4, 31),
            bytes => {
                let layout = tls::Layout::new(self.info(), bytes, 0, false)?;
                let memory = supply.scratch(layout.tls_bytes())?.mapping();
                let words = layout.encode_direct(memory, Some((memory, 0)))?.1;
                storage[..32].copy_from_slice(&words);
            }
        }
        let code = supply.code(program.id() | FORM, form.code())?;
        let number = u32::from(self.job_numbers(jobs));
        let all = {
            let to = &mut block(&mut supply, used)?;
            let storage = to.put(&storage, 64);
            let [textures, samplers] = match image {
                Some(image) => textures::place(image, None, to)?,
                None => [0; 2],
            };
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
                code,
                textures: (views as u32) << 16 | views as u32,
                attributes: layout.attrs,
                outputs: form.outputs().len() as u16,
                push_pairs: pairs as u32,
                wide_registers: stage.wide_registers,
            });
            let renderer = to.put(&state, 64);
            let vertices = if inline != 0 {
                let (out, gpu) = to.fill(inline, 64);
                mesh.write_payload_into(out)?;
                gpu
            } else {
                let (buffer, offset) = mesh.gpu_slice(self)?;
                buffer.gpu_va() + offset
            };
            let mut all = Jobs::default();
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
                draw::vertex_job(&mut job, number + i as u32, 0, invocation, count, &vertex);
                let place = to.leave(VERTEX_JOB_BYTES, 64);
                // SAFETY: the supply has the memory, and the GPU no job yet.
                unsafe {
                    place.write(&job);
                    all.add(place, draw::NEXT);
                }
            }
            supply.end(to.used());
            all
        };

        // Vertices can come from an earlier capture. The kernel orders jobs
        // that name the same buffer.
        let vertices = (inline == 0).then(|| mesh.gpu_slice(self)).transpose()?;
        let mut read: Vec<&Buffer> = vertices.iter().map(|(buffer, _)| buffer).collect();
        read.extend(mesh.extra_gpu_bos().iter().flatten());
        let images = textures::buffers(image.into_iter())?;
        let images: Vec<&Buffer> = images.iter().collect();
        let readers = crate::submit::Readers {
            images: &images,
            beside_others: true,
        };
        let kept = supply.kept;
        let link = all.end().ok_or_else(unfit)?;
        self.join_row(crate::submit::row::Joining {
            first: all.first,
            link,
            read: &read,
            written: targets,
            readers,
            kept,
            owned,
            waits,
        })
    }
}
