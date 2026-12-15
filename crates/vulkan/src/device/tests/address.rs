//! Loader recorder and Lavapipe share the same address-bearing commands.
//! Only the software reference executes the shader and verifies memory.
use ash::vk::{self, AccessFlags2 as Access, PipelineStageFlags2 as Stage};
mod storage;
use storage::Memory;

pub(super) const GROUPS: u32 = 3;
pub(super) const LOCAL: u32 = 7;
pub(super) const DIRECT: [u32; 2] = [3, 17];
pub(super) const INDIRECT: [u32; 2] = [0xffff_fffb, 91];

const PUBLISH_SHADER: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/address-publish.spv");
const DIRECT_SHADER: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/address-direct.spv");
const INDIRECT_SHADER: &[u8] =
    include_bytes!("../../../../compiler/tests/shaders/address-indirect.spv");

struct Pipeline {
    shader: vk::Pipeline,
    layout: vk::PipelineLayout,
    bytes: usize,
}
struct Work<'a> {
    d: &'a ash::Device,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    pipelines: Vec<Pipeline>,
}

impl<'a> Work<'a> {
    fn new(d: &'a ash::Device) -> Self {
        unsafe {
            let pool = d
                .create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
                .unwrap();
            let cmd = d
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1),
                )
                .unwrap()[0];
            let fence = d
                .create_fence(&vk::FenceCreateInfo::default(), None)
                .unwrap();
            Self {
                d,
                pool,
                cmd,
                fence,
                pipelines: vec![],
            }
        }
    }
    fn pipeline(&mut self, source: &[u8], bytes: usize) -> usize {
        let words: Vec<_> = source
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes)
            .collect();
        unsafe {
            let module = self
                .d
                .create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None)
                .unwrap();
            let stage = vk::ShaderStageFlags::COMPUTE;
            let range = [vk::PushConstantRange::default()
                .stage_flags(stage)
                .size(bytes as u32)];
            let layout = self
                .d
                .create_pipeline_layout(
                    &vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range),
                    None,
                )
                .unwrap();
            let info = vk::PipelineShaderStageCreateInfo::default()
                .stage(stage)
                .module(module)
                .name(c"main");
            let result = self.d.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[vk::ComputePipelineCreateInfo::default()
                    .layout(layout)
                    .stage(info)],
                None,
            );
            self.d.destroy_shader_module(module, None);
            let shader = result.unwrap()[0];
            self.pipelines.push(Pipeline {
                shader,
                layout,
                bytes,
            });
            self.pipelines.len() - 1
        }
    }
    fn begin(&self) {
        unsafe {
            self.d
                .begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default())
                .unwrap();
        }
    }
    fn bind(&self, index: usize, pointers: &[u64], params: &[u32]) {
        let p = &self.pipelines[index];
        let mut bytes: Vec<_> = pointers
            .iter()
            .flat_map(|p| p.to_ne_bytes())
            .chain(params.iter().flat_map(|n| n.to_ne_bytes()))
            .collect();
        assert_eq!(bytes.len(), p.bytes);
        unsafe {
            self.d
                .cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, p.shader);
            self.d
                .cmd_push_constants(self.cmd, p.layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
        }
        bytes.fill(0xcc);
        std::hint::black_box(bytes);
    }
    fn barrier(&self, src: (Stage, Access), dst: (Stage, Access)) {
        let memory = [vk::MemoryBarrier2::default()
            .src_stage_mask(src.0)
            .src_access_mask(src.1)
            .dst_stage_mask(dst.0)
            .dst_access_mask(dst.1)];
        unsafe {
            self.d.cmd_pipeline_barrier2(
                self.cmd,
                &vk::DependencyInfo::default().memory_barriers(&memory),
            );
        }
    }
    fn finish(&self) {
        self.before_submit(|| {});
    }
    fn before_submit(&self, action: impl FnOnce()) {
        self.barrier(
            (Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
            (Stage::HOST, Access::HOST_READ),
        );
        unsafe {
            self.d.end_command_buffer(self.cmd).unwrap();
            action();
            let commands = [vk::CommandBufferSubmitInfo::default().command_buffer(self.cmd)];
            self.d
                .queue_submit2(
                    self.d.get_device_queue(0, 0),
                    &[vk::SubmitInfo2::default().command_buffer_infos(&commands)],
                    self.fence,
                )
                .unwrap();
            self.d
                .wait_for_fences(&[self.fence], true, 5_000_000_000)
                .unwrap();
            self.d.reset_fences(&[self.fence]).unwrap();
            self.d
                .reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())
                .unwrap();
        }
    }
}
impl Drop for Work<'_> {
    fn drop(&mut self) {
        unsafe {
            self.d.destroy_command_pool(self.pool, None);
            self.d.destroy_fence(self.fence, None);
            for p in self.pipelines.drain(..) {
                self.d.destroy_pipeline(p.shader, None);
                self.d.destroy_pipeline_layout(p.layout, None);
            }
        }
    }
}

pub(super) fn exercise(d: &ash::Device, coherent: u32, recorder: bool) {
    run(
        d,
        coherent,
        recorder,
        [DIRECT_SHADER, PUBLISH_SHADER, INDIRECT_SHADER],
    );
}

pub(super) fn vulkan(d: &ash::Device, coherent: u32, recorder: bool) {
    run(
        d,
        coherent,
        recorder,
        [
            include_bytes!("../../../../compiler/tests/shaders/address-vmm-direct.spv"),
            include_bytes!("../../../../compiler/tests/shaders/address-vmm-publish.spv"),
            include_bytes!("../../../../compiler/tests/shaders/address-vmm-indirect.spv"),
        ],
    );
}

fn run(d: &ash::Device, coherent: u32, recorder: bool, shaders: [&[u8]; 3]) {
    let mut memory = Memory::new(d, coherent);
    let src = memory.add(1024, 256, true, None);
    let dst = memory.add(1024, 512, true, None);
    let table = memory.add(1024, 768, true, None);
    // Address-capable allocation with no bound buffer. A separate plain
    // buffer is outside the BDA reference set even though it is live.
    memory.unbound(src);
    memory.add(1024, 256, false, None);
    memory.bind();
    let pointers = [memory.address(src, 12), memory.address(dst, 28)];
    let pointer_table = memory.address(table, 40);
    let mut work = Work::new(d);
    let direct = work.pipeline(shaders[0], 24);
    let publish = work.pipeline(shaders[1], 24);
    let indirect = work.pipeline(shaders[2], 16);
    let mut expected = memory.initial(src);
    memory.write(&expected);
    work.begin();
    work.bind(direct, &pointers, &DIRECT);
    unsafe {
        d.cmd_dispatch(work.cmd, GROUPS, 1, 1);
    }
    work.finish();
    if !recorder {
        Memory::result(&mut expected, dst, DIRECT);
        memory.verify(&expected);
    }
    let mut expected = memory.initial(src);
    memory.write(&expected);
    work.begin();
    work.bind(publish, &[pointer_table, pointers[0], pointers[1]], &[]);
    unsafe {
        d.cmd_dispatch(work.cmd, 1, 1, 1);
    }
    work.barrier(
        (Stage::COMPUTE_SHADER, Access::SHADER_WRITE),
        (Stage::COMPUTE_SHADER, Access::SHADER_READ),
    );
    work.bind(indirect, &[pointer_table], &INDIRECT);
    unsafe {
        d.cmd_dispatch(work.cmd, GROUPS, 1, 1);
    }
    work.finish();
    if !recorder {
        Memory::result(&mut expected, dst, INDIRECT);
        let at = table.word(40);
        for (i, p) in pointers.into_iter().enumerate() {
            let lo = at + 2 * i;
            expected[table.index][lo..lo + 2].copy_from_slice(&[p as u32, (p >> 32) as u32]);
        }
        memory.verify(&expected);
    }
    eprintln!("BDA Direct and Publish → barrier2 → Indirect completed, recorder={recorder}");
}

pub(super) fn shared(d: &ash::Device, coherent: u32, recorder: bool) {
    let mut memory = Memory::new(d, coherent);
    let src = memory.add(512, 256, true, None);
    let dst = memory.add(512, 1024, true, Some(src));
    let command = memory.add(512, 256, false, None);
    memory.bind();
    assert_ne!(src.handle, dst.handle);
    let mut work = Work::new(d);
    let direct = work.pipeline(DIRECT_SHADER, 24);
    let mut expected = memory.initial(src);
    memory.write(&expected);
    work.begin();
    let mut counts = [GROUPS, 1, 1].map(u32::to_ne_bytes);
    unsafe {
        d.cmd_update_buffer(work.cmd, command.handle, 32, counts.as_flattened());
    }
    counts.fill([0xcc; 4]);
    let _ = std::hint::black_box(counts);
    work.barrier(
        (Stage::TRANSFER, Access::TRANSFER_WRITE),
        (Stage::DRAW_INDIRECT, Access::INDIRECT_COMMAND_READ),
    );
    work.bind(
        direct,
        &[memory.address(src, 12), memory.address(dst, 28)],
        &DIRECT,
    );
    unsafe {
        d.cmd_dispatch_indirect(work.cmd, command.handle, 32);
    }
    work.barrier(
        (Stage::TRANSFER, Access::TRANSFER_WRITE),
        (Stage::HOST, Access::HOST_READ),
    );
    work.finish();
    if !recorder {
        Memory::result(&mut expected, dst, DIRECT);
        let at = command.word(32);
        expected[command.index][at..at + 3].copy_from_slice(&[GROUPS, 1, 1]);
        memory.verify(&expected);
    }
    eprintln!("BDA shared BO and updated indirect counts completed, recorder={recorder}");
}

/// These two implementations return identical addresses for identical
/// starts. Vulkan permits ambiguity: any live buffer covering the complete
/// access may supply its identity, including the shorter surviving alias.
pub(super) fn aliases(d: &ash::Device, coherent: u32, recorder: bool) {
    let mut memory = Memory::new(d, coherent);
    let long = memory.add(1024, 256, true, None);
    let short = memory.add(256, 256, true, Some(long));
    let dst = memory.add(512, 512, true, None);
    memory.bind();
    assert_ne!(long.handle, short.handle);
    let addr = memory.address(short, 12);
    assert_eq!(memory.address(long, 12), addr);
    let mut expected = memory.initial(short);
    memory.write(&expected);
    let mut work = Work::new(d);
    let direct = work.pipeline(DIRECT_SHADER, 24);
    work.begin();
    work.bind(direct, &[addr, memory.address(dst, 28)], &DIRECT);
    unsafe {
        d.cmd_dispatch(work.cmd, GROUPS, 1, 1);
    }
    work.before_submit(|| memory.destroy(long));
    if !recorder {
        Memory::result(&mut expected, dst, DIRECT);
        memory.verify(&expected);
    }
    eprintln!("BDA short alias survived dropping the overlapping buffer, recorder={recorder}");
}
