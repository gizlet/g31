//! Common batch, feature and feedback rules for both pipeline types.
use super::*;
use std::time::Instant;
use vk::{
    PipelineCreateFlags as Flags, PipelineCreationFeedback as Feedback,
    PipelineCreationFeedbackFlags as Report,
};

#[cfg(test)]
pub(in crate::device) mod tests;

pub(in crate::device) struct Request<'a> {
    pub device: vk::Device,
    pub logical: &'a Logical,
    pub rendering: Option<vk::PipelineRenderingCreateInfo<'a>>,
    cache: Option<&'a cache::Cache>,
    flags: Flags,
    hit: bool,
}

impl Request<'_> {
    pub fn executable(&mut self, key: cache::Key) -> Result<Arc<cache::Executable>> {
        let (program, hit) = cache::obtain(self.logical, self.cache, key, self.flags)?;
        self.hit = hit;
        Ok(program)
    }
}

pub(in crate::device) trait Description {
    const STAGES: u32;
    fn parameters(&self) -> (Flags, *const c_void);
    unsafe fn build(&self, request: &mut Request<'_>) -> Result<Pipeline>;
}

// Clear every VALID bit before compilation, including for failed or
// skipped entries. The compiler only measures complete pipeline creation,
// so the optional per-stage records remain explicitly invalid.
unsafe fn reset(
    info: &vk::PipelineCreationFeedbackCreateInfo<'_>,
    stages: u32,
) -> Result<*mut Feedback> {
    let main = info.p_pipeline_creation_feedback;
    let array = info.p_pipeline_stage_creation_feedbacks;
    let n = info.pipeline_stage_creation_feedback_count;
    if main.is_null()
        || !main.is_aligned()
        || n != 0 && (n != stages || array.is_null() || !array.is_aligned())
    {
        return Err(INVALID);
    }
    // SAFETY: the application supplied writable feedback for one pipeline
    // and either zero or exactly the indicated number of stages.
    unsafe {
        main.write(Feedback::default());
        for i in 0..n {
            array.add(i as usize).write(Feedback::default());
        }
    }
    Ok(main)
}

pub(in crate::device) unsafe fn batch<T: Description>(
    device: vk::Device,
    handle: vk::PipelineCache,
    count: u32,
    infos: *const T,
    alloc: Alloc<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    // SAFETY: each caller supplies its typed Vulkan array and a separate
    // writable output array. No input or feedback pointer escapes this call.
    status(|| unsafe {
        if count == 0 || out.is_null() || !out.is_aligned() {
            return Err(INVALID);
        }
        ptr::write_bytes(out, 0, count as usize);
        let logical = device.get()?;
        logical.queue.check_live()?;
        let cache = cache::resolve(device, handle)?;
        let mut failure = None;
        let mut halted = false;
        for (index, info) in items(infos, count)?.iter().enumerate() {
            let start = Instant::now();
            let (flags, link) = info.parameters();
            let mut request = Request {
                device,
                logical,
                rendering: None,
                cache,
                flags,
                hit: false,
            };
            let mut feedback = None;
            let extensions = chain(link, |ty, ptr| {
                match ty {
                    vk::StructureType::PIPELINE_CREATION_FEEDBACK_CREATE_INFO
                        if feedback.is_none() =>
                    {
                        feedback = Some(reset(
                            &*ptr.cast::<vk::PipelineCreationFeedbackCreateInfo>(),
                            T::STAGES,
                        )?);
                    }
                    vk::StructureType::PIPELINE_RENDERING_CREATE_INFO
                        if T::STAGES == 2 && request.rendering.is_none() =>
                    {
                        request.rendering = Some(*ptr.cast::<vk::PipelineRenderingCreateInfo>());
                    }
                    _ => (),
                }
                Ok(())
            });
            if halted {
                continue;
            }
            // Nothing to do for these: every pipeline is optimized, and none is made
            // from another one.
            let hints = Flags::DISABLE_OPTIMIZATION | Flags::ALLOW_DERIVATIVES | Flags::DERIVATIVE;
            let flags = flags & !hints;
            let allowed = Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED | Flags::EARLY_RETURN_ON_FAILURE;
            let result = if !allowed.contains(flags) || !flags.is_empty() && !logical.cache_control
            {
                Err(UNSUPPORTED)
            } else {
                extensions
                    .and_then(|()| info.build(&mut request))
                    .and_then(|pipeline| create(out.add(index), alloc, pipeline))
            };
            if let Err(err) = result {
                failure.get_or_insert(err);
                halted = logical.cache_control && flags.contains(Flags::EARLY_RETURN_ON_FAILURE);
            } else if let Some(p) = feedback {
                let mut flags = Report::VALID;
                if request.hit && cache.is_some() {
                    flags |= Report::APPLICATION_PIPELINE_CACHE_HIT;
                }
                p.write(Feedback {
                    flags,
                    duration: start.elapsed().as_nanos().try_into().unwrap_or(u64::MAX),
                });
            }
        }
        failure.map_or(Ok(()), Err)
    })
}
