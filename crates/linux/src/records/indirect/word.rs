//! Direct and GPU-selected R32I and R32UI operations. The image
//! supplies exactly one word. The optional result is a distinct SSBO.
use super::*;
use crate::{ImageStoreSource, ImageWord, IndirectImageResult};
use std::sync::Arc;
mod graph;
use graph::{Control, Grid, Launch, Pair, Window};

enum Request<'a> {
    Direct(Dispatch1D),
    Indirect(u32, &'a Buffer, u64, Arc<OnceLock<bool>>),
}

fn pixel(device: &Device, image: ImageStoreSource<'_>, xy: [i32; 2]) -> io::Result<Option<Window>> {
    image.validate(device)?;
    let [x, y] = xy.map(|v| v as u32);
    if x >= image.size[0] || y >= image.size[1] {
        return Ok(None);
    }
    // The complete final row was checked before the coordinates.
    let offset = image.offset + u64::from(y) * u64::from(image.stride) + 4 * u64::from(x);
    Ok(Some(Window {
        bo: image.buffer.mapping(),
        offset,
        range: 4,
    }))
}

fn ssbo(device: &Device, b: &Buffer, offset: u64, range: u64) -> io::Result<Window> {
    // Unlike image planes, an ordinary SSBO or command cannot use a
    // charged texture allocation, even when only one word is accessed.
    if b.file_id() != device.id() || !b.address_data() {
        return Err(invalid("invalid image result or command buffer"));
    }
    let w = Window {
        bo: b.mapping(),
        offset,
        range,
    };
    w.va()?;
    Ok(w)
}

fn layout(
    device: &Device,
    program: ImageWord,
    request: &Request<'_>,
    image: Option<ImageStoreSource<'_>>,
    xy: [i32; 2],
    output: Option<(&Buffer, u64, u64)>,
) -> io::Result<Launch> {
    if let ImageWord::Atomic(p) = program
        && p.op != crate::AtomicOperation::CompSwap
        && p.compare != 0
    {
        return Err(invalid("unexpected image comparison operand"));
    }
    if !program.return_values() && output.is_some() {
        return Err(invalid("unexpected image output stream"));
    }
    let mut counter = image.map(|v| pixel(device, v, xy)).transpose()?.flatten();
    let mut stream = output
        .map(|(b, off, n)| ssbo(device, b, off, n))
        .transpose()?;
    let grid = match *request {
        Request::Direct(grid) => Grid::Direct(grid),
        Request::Indirect(local, args, offset, _) => {
            let cmd = ssbo(device, args, offset, ARGUMENT_BYTES)?;
            let plan = Plan::word(
                local,
                stream.map_or(0, |w| w.range),
                program.return_values(),
            )
            .map_err(|_| invalid("invalid image word command or grid"))?;
            if program.return_values() && plan.word_output_bytes().map_err(io::Error::other)? == 0 {
                // The helper can select NULL only. Neither data pointer
                // may be present, including the image atomic target.
                counter = None;
                stream = None;
            }
            Grid::Indirect(plan, cmd)
        }
    };
    let roles = [
        image.map(|v| v.buffer),
        output.map(|o| o.0),
        match *request {
            Request::Indirect(_, b, _, _) => Some(b),
            _ => None,
        },
    ];
    for (i, b) in roles.iter().enumerate() {
        if let Some(b) = b
            && roles[..i]
                .iter()
                .flatten()
                .any(|v| v.shares_image(b) || v.handle() == b.handle())
        {
            return Err(invalid("image and SSBOs must have distinct storage"));
        }
    }
    let l = Launch {
        program,
        grid,
        image: counter,
        output: stream,
    };
    l.extent()?;
    Ok(l)
}

impl Device {
    /// Pass a readable generation to Load or a seeded private image to
    /// Atomic. Missing or out-of-range texels give zero without touching
    /// image memory. Result offsets and ranges are in bytes.
    pub fn dispatch_image_word(
        &self,
        program: ImageWord,
        grid: Dispatch1D,
        image: Option<ImageStoreSource<'_>>,
        xy: [i32; 2],
        output: Option<(&Buffer, u64, u64)>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        self.issue_word(program, Request::Direct(grid), image, xy, output, deps)
    }

    /// The private image and result stream must contain their old values
    /// before submission. Only publish a generation after executed() is true.
    #[allow(
        clippy::too_many_arguments,
        reason = "Independent image, output, command and predecessor windows"
    )]
    pub fn dispatch_image_word_indirect(
        &self,
        program: ImageWord,
        local: u32,
        image: Option<ImageStoreSource<'_>>,
        xy: [i32; 2],
        output: Option<(&Buffer, u64, u64)>,
        args: &Buffer,
        args_offset: u64,
        deps: &[&Fence],
    ) -> io::Result<(Fence, IndirectImageResult)> {
        let state = Arc::new(OnceLock::new());
        let request = Request::Indirect(local, args, args_offset, state.clone());
        let fence = self.issue_word(program, request, image, xy, output, deps)?;
        let result = IndirectImageResult::new(&fence, state);
        Ok((fence, result))
    }
    fn issue_word(
        &self,
        program: ImageWord,
        request: Request<'_>,
        image: Option<ImageStoreSource<'_>>,
        xy: [i32; 2],
        output: Option<(&Buffer, u64, u64)>,
        deps: &[&Fence],
    ) -> io::Result<Fence> {
        if self.is_lost() {
            return Err(io::Error::from_raw_os_error(libc::ENODEV));
        }
        let launch = layout(self, program, &request, image, xy, output)?;
        if !deps.is_empty() {
            submit::dependencies(self.id(), deps)?;
        }
        let code = launch.code()?;
        let (job, shader, maps) = self.word_buffers(&code)?;
        let mut prefix = None;
        let ((space, chain), audit): (_, submit::CompletionCheck) = match (launch.grid, request) {
            (Grid::Direct(_), Request::Direct(_)) => {
                let image = launch.direct(maps)?;
                let graph = launch.graph(maps, &image, &code, None)?;
                job.write(0, &image)?;
                let record = job.clone();
                let mut read = crate::timing::job_reader(self);
                let check = Box::new(move || {
                    let mut actual = [0; COMPUTE_BYTES];
                    read(&record, &mut actual)?;
                    atomic::check_direct(&image, &actual)
                });
                (graph, check)
            }
            (Grid::Indirect(plan, _), Request::Indirect(_, args, _, state)) => {
                let bytes = v7::kernel().map_err(io::Error::other)?.code();
                let (helper, patch, control) = self.word_buffers(bytes)?;
                let prepared = plan
                    .prepare_word(
                        launch.addresses(maps, control)?,
                        program,
                        launch.image()?,
                        &code,
                    )
                    .map_err(io::Error::other)?;
                let graph = launch.graph(
                    maps,
                    prepared.consumer(),
                    &code,
                    Some(Pair {
                        helper: control,
                        prepared: &prepared,
                    }),
                )?;
                job.write(0, prepared.consumer())?;
                helper.write(0, prepared.helper())?;
                patch.write(0, bytes)?;
                let jobs = [helper.clone(), job.clone()];
                prefix = Some((helper, patch, args));
                let mut read = crate::timing::job_reader(self);
                let check = Box::new(move || {
                    let completion = observe_jobs(&prepared, |i, out| read(&jobs[i], out))?;
                    state
                        .set(matches!(completion, v7::Completion::Executed(_)))
                        .map_err(|_| invalid("repeated image word audit"))
                });
                (graph, check)
            }
            _ => return Err(invalid("missing image word argument binding")),
        };
        let checked = space.check(&chain).map_err(io::Error::other)?;
        shader.write(0, &code)?;

        // Capture exactly the resources reachable from the armed graph.
        // The private JM records and shaders are not user image leases.
        let mut bos = [&job; 7];
        bos[1] = &shader;
        let mut n = 2;
        if let Some((helper, patch, _)) = &prefix {
            bos[2] = helper;
            bos[3] = patch;
            n = 4;
        }
        let first = n;
        if let Some((b, _, _)) = output.filter(|_| launch.output.is_some()) {
            bos[n] = b;
            n += 1;
        }
        let writing = matches!(program, ImageWord::Atomic(_));
        if let Some(v) = image.filter(|_| launch.image.is_some()) {
            bos[n] = v.buffer;
            n += 1;
        }
        let end = n - usize::from(!writing && launch.image.is_some());
        if let Some((_, _, b)) = &prefix {
            bos[n] = b;
            n += 1;
        }
        let usage = ImageUse::ImageWords {
            writers: &bos[first..end],
            readers: &bos[end..n],
        };
        self.submit_checked(
            &checked,
            &bos[..n],
            deps,
            Stage::VertexTiler,
            usage,
            None,
            Some(audit),
        )
    }

    fn word_buffers(&self, code: &[u8]) -> io::Result<(Buffer, Buffer, Control)> {
        let job = self.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let bytes =
            u32::try_from(code.len()).map_err(|_| invalid("oversized image word shader"))?;
        let shader = self.allocate(bytes, MemoryKind::Code)?;
        let maps = Control {
            job: job.mapping(),
            code: shader.mapping(),
        };
        Ok((job, shader, maps))
    }
}

#[cfg(test)]
mod tests;
