//! Transform feedback of general programs. The GPU reads the arrays where they
//! are and writes what the program has for the buffers. Nothing goes through
//! the CPU, and a draw is the same with and without feedback.
use super::super::{finish_draws, handoff::jobs};
use super::*;
use g31_linux::{Device, Fence};

impl Binding {
    /// What the vertices of a draw without geometry shader have for buffers.
    pub(in crate::gl::vertex) fn plan_capture(
        &self,
        mode: u32,
        vertices: usize,
        program: &Arc<Program>,
    ) -> Result<Capture> {
        let plan = self.inputs.feedback.plan(mode, vertices, program)?;
        // ES wants an error in advance if there is no room for all of them
        // (ES 3.1, 12.1).
        if self.client == Client::Es
            && plan.written < plan.generated
            && self.inputs.feedback_running()
        {
            return Err(INVALID_OPERATION);
        }
        Ok(plan)
    }

    /// Whether draws go to buffers by a form of the program that is for that.
    pub(in crate::gl::vertex) fn captures_apart(&self) -> bool {
        self.inputs.feedback_running()
            && self
                .feedback_program()
                .is_ok_and(|p| p.feedback().is_some_and(|f| f.stage().is_some()))
    }
}

impl Draw {
    /// Write what the vertices of a draw have for the buffers, and count it.
    ///
    /// # Safety
    /// The same as for `record`.
    pub(in crate::gl::vertex) unsafe fn capture(&self, c: &mut Binding, mode: u32) -> Result<()> {
        // Only the vertices of separate primitives without indices are in the
        // order that the buffers need.
        if self.index.is_some() {
            return Err(INVALID_OPERATION);
        }
        let width = width(mode)?;
        let count = self.count as usize / width * width;
        let [first, instances] = [self.first, self.instances].map(|n| n as usize);
        let all = count.checked_mul(instances).ok_or(OUT_OF_MEMORY)?;
        let state = c.record_discard()?;
        let plan = c.plan_capture(mode, all, &state.program)?;
        if plan.vertices != 0 {
            let images = match samples(&state.program) {
                true => storage::sampled_images(&state),
                false => Vec::new(),
            };
            if !images.is_empty() {
                finish_draws(c)?;
            }
            let leases = jobs::lease(c, &[], &images)?;
            let numbers = [first, count, instances];
            // SAFETY: the caller has made the same promise.
            match unsafe { capture_vertices(c, mode, numbers, &state, &plan, &leases) } {
                Ok(fence) => leases.submitted(c, fence)?,
                Err(code) => {
                    leases.give_back();
                    return Err(code);
                }
            }
            c.inputs.feedback.advance_geometry(plan.vertices)?;
        }
        c.inputs.queries.record(plan.generated, plan.written);
        Ok(())
    }
}

unsafe fn capture_vertices(
    c: &mut Binding,
    mode: u32,
    [first, count, instances]: [usize; 3],
    state: &Recorded,
    plan: &Capture,
    leases: &jobs::Images,
) -> Result<Fence> {
    // The buffers can have room for a part only.
    let count = if instances == 1 { plan.vertices } else { count };
    let program = &state.program;
    let attributes = program.general_attributes().len() as u8;
    let primitives = count / width(mode)? * instances;
    // SAFETY: the caller has made the same promise.
    let found = unsafe {
        indexed::cached_general(
            c, state, attributes, None, first, count, instances, mode, None, 0, primitives, None,
        )?
    };
    let mesh = match found {
        Some((vertices, ..)) => vertices.mesh,
        // Formats that only the CPU knows, or too many buffers for the GPU.
        // SAFETY: the caller has made the same promise.
        None => unsafe {
            let mut order =
                vao::VertexOrder::primitives(c, mode, first, count, None, instances, 0)?;
            let arrays = &c.inputs.vaos;
            let mesh =
                arrays.general_mesh_from_gather(attributes, state.all_locations, &mut order)?;
            indexed::Mesh::Shared(mesh.ok_or(OUT_OF_MEMORY)?)
        },
    };
    let device = c.frames.device.as_ref().ok_or(INVALID_OPERATION)?;
    let pool = c.batch_pool.as_ref();
    let device = &pool.map_or_else(|| device.clone(), |pool| device.with_batch_pool(pool));
    let failed = |error: std::io::Error| match error.kind() {
        std::io::ErrorKind::OutOfMemory => OUT_OF_MEMORY,
        _ if device.is_lost() => 0x507,
        _ => INVALID_OPERATION,
    };
    let form = program.feedback().ok_or(INVALID_OPERATION)?;
    let first = state.texture.as_ref().filter(|_| samples(program));
    let image = first.map(|sample| {
        let (second, more) = (state.second_texture.as_deref(), &state.extra_textures);
        let others = crate::gl::texture::Others::Join;
        sample.prepare_draw_all(device, second, more, &[], &[], others)
    });
    let image = image.transpose().map_err(failed)?;
    let codes = &mut c.inputs.feedback.codes;
    let code = codes.get(device, program, Device::capture_code);
    let captured = g31_linux::Captured {
        program,
        uniforms: &state.values,
        image: image.as_ref().map(|prepared| &prepared.image),
        mesh: &mesh,
        code: &code.map_err(failed)?,
    };
    let strides = form.strides();
    let mut submitted = None;
    storage::capture(
        &mut c.inputs.storage,
        device,
        &plan.targets,
        strides,
        [plan.vertices, count * instances],
        |targets, before| {
            let mut waits = leases.waits();
            waits.extend(before);
            let fence = device.capture(&captured, targets, leases.all(), &waits)?;
            submitted = Some(fence.clone());
            Ok(fence)
        },
    )?;
    submitted.ok_or(INVALID_OPERATION)
}

/// Whether the vertices of a program need its textures for the buffers.
fn samples(program: &Program) -> bool {
    let stage = program.feedback().and_then(|form| form.stage());
    stage.is_some_and(|stage| stage.samples)
}
