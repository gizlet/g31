//! Private, explicitly ordered capture -> compute hand-off. Every launch
//! has its own TLS arena, even when several packets use the same kernel.
use super::{Buffer, Device, Fence, Kernel, Layout, MemoryKind, invalid, io};
use crate::{DeviceInfo, Stage, probe, submit::ImageUse};
use g31_bifrost::{JobHeader, JobType, isa::PREFETCH_PADDING, polygon::Launch};
use g31_compiler::COMPUTE_BYTES;
use g31_execution::{Address, AddressSpace, Chain, Mapping};

pub(super) struct Plan<'a> {
    kernel: &'a Kernel,
    groups: u32,
    uniforms: &'a [f32],
    present: u64,
    threads: u32,
    pub(super) input_bytes: u32,
    pub(super) output_bytes: u32,
    tls_bytes: u32,
}

#[derive(Debug, Clone, Copy)]
struct Storage {
    job: Mapping,
    code: Mapping,
    raw: Mapping,
    output: Mapping,
    tls: Option<Mapping>,
}

impl<'a> Plan<'a> {
    pub(super) fn new(
        kernel: &'a Kernel,
        layout: Layout,
        groups: u32,
        uniforms: &'a [f32],
        device: &DeviceInfo,
    ) -> io::Result<Self> {
        let threads = u32::try_from(if device.thread_tls_alloc == 0 {
            device.max_threads
        } else {
            device.thread_tls_alloc
        })
        .map_err(io::Error::other)?;
        let present = device.shader_present;
        let [tls_bytes, wls] = kernel
            .scratch(present, threads)
            .map_err(io::Error::other)?
            .sizes();
        let code = kernel.code();
        if !(1..=65535).contains(&groups)
            || layout.varyings > 2
            || layout.flat_mask >> layout.varyings != 0
            || kernel.input_stride() != 3 * layout.raw_stride()
            || kernel.output_stride() != layout.vertex_count() * layout.raster_stride()
            || kernel.local() != layout.slots()
            || kernel.uniform_words() != uniforms.len()
            || uniforms.iter().any(|f| !f.is_finite())
            || wls != 0
            || (kernel.tls_per_thread() == 0) != (tls_bytes == 0)
            || !(PREFETCH_PADDING + 16..=8 << 20).contains(&code.len())
            || !code.len().is_multiple_of(16)
            || code[code.len() - PREFETCH_PADDING..]
                .iter()
                .any(|&b| b != 0)
        {
            return Err(invalid("incompatible polygon clip kernel"));
        }
        let input_bytes = groups
            .checked_mul(kernel.input_stride())
            .ok_or(invalid("raw polygon span overflow"))?;
        let output_bytes = groups
            .checked_mul(kernel.local())
            .and_then(|n| n.checked_mul(kernel.output_stride()))
            .ok_or(invalid("polygon output span overflow"))?;
        Ok(Self {
            kernel,
            groups,
            uniforms,
            present,
            threads,
            input_bytes,
            output_bytes,
            tls_bytes,
        })
    }

    fn launch(&self, s: Storage) -> Launch<'a> {
        Launch {
            job: s.job.gpu_va,
            code: s.code.gpu_va,
            input: s.raw.gpu_va,
            output: s.output.gpu_va,
            tls: s.tls.map_or(0, |m| m.gpu_va),
            groups: self.groups,
            uniforms: self.uniforms,
            shader_present: self.present,
            threads_per_core: self.threads,
        }
    }

    fn graph(&self, s: Storage, image: &[u8; COMPUTE_BYTES]) -> io::Result<(AddressSpace, Chain)> {
        let launch = self.launch(s);
        self.kernel
            .validate(launch, image)
            .map_err(io::Error::other)?;
        let header = JobHeader::decode(image).map_err(io::Error::other)?;
        if !probe::fresh(header)
            || header.kind != JobType::Compute
            || header.next != 0
            || header.index != 1
            || header.dependencies != [0, 0]
            || !header.barrier
            || s.tls.is_some() != (self.tls_bytes > 0)
        {
            return Err(invalid("invalid polygon compute job header or TLS"));
        }
        // Decode the invocation shape independently of the encoder. The
        // workgroup ID advances only the raw pointer. The global ID must
        // advance by local (not its next power of two) records per group.
        let word = |off: usize| u32::from_le_bytes(image[off..off + 4].try_into().unwrap());
        let local = self.kernel.local();
        let x = local.next_power_of_two().ilog2();
        let y = x + self.groups.next_power_of_two().ilog2();
        let pairs = 2 + (self.uniforms.len() as u32).div_ceil(2);
        if word(32) != (local - 1) | ((self.groups - 1) << x)
            || word(36) != x | x << 5 | x << 10 | y << 16 | y << 22 | x << 28
            || word(40) != (local.ilog2() + 3) << 26
            || word(64) != 3
            || word(208) != 0
            || word(240) != 0x1280 | (pairs << 15)
            || word(260) != 31
        {
            return Err(invalid("invalid polygon invocation or register allocation"));
        }
        let all = [
            Some(s.job),
            Some(s.code),
            Some(s.raw),
            Some(s.output),
            s.tls,
        ];
        let mut space = AddressSpace::new(s.job.file);
        for (i, entry) in all.iter().enumerate() {
            if let Some(m) = entry {
                if !m.gpu_va.is_multiple_of(64)
                    || all[..i]
                        .iter()
                        .flatten()
                        .any(|a| a.handle == m.handle || a.reservation == m.reservation)
                {
                    return Err(invalid("overlapping or misaligned polygon compute storage"));
                }
                space.insert(*m).map_err(io::Error::other)?;
            }
        }
        let length = self.kernel.code().len() as u64;
        s.code.executable(0, length).map_err(io::Error::other)?;
        let job = |offset, len| Address::new(s.job.bo(), offset, len);
        let root = job(0, 192);
        let rsd = job(192, 64);
        let scratch = job(256, 32);
        let uniforms = job(320, 256);
        let mut chain = Chain::new(root);
        let ptr = |i: usize| u64::from_le_bytes(image[i..i + 8].try_into().unwrap());
        chain.reference(root, rsd, ptr(120));
        chain.reference(root, scratch, ptr(176));
        chain.reference(root, uniforms, ptr(112));
        chain.reference(rsd, Address::new(s.code.bo(), 0, length), ptr(192));
        chain.reference(
            uniforms,
            Address::new(s.output.bo(), 0, self.output_bytes.into()),
            ptr(320),
        );
        chain.reference(
            uniforms,
            Address::new(s.raw.bo(), 0, self.input_bytes.into()),
            ptr(328),
        );
        if let Some(tls) = s.tls {
            chain.reference(
                scratch,
                Address::new(tls.bo(), 0, self.tls_bytes.into()),
                ptr(264),
            );
        }
        space.check(&chain).map_err(io::Error::other)?;
        Ok((space, chain))
    }

    pub(super) fn prepare(&self, d: &Device, raw: &Buffer, output: &Buffer) -> io::Result<Command> {
        let job = d.allocate(COMPUTE_BYTES as u32, MemoryKind::Data)?;
        let code = d.allocate(self.kernel.code().len() as u32, MemoryKind::Code)?;
        let tls = (self.tls_bytes != 0)
            .then(|| d.allocate(self.tls_bytes, MemoryKind::Data))
            .transpose()?;
        let s = Storage {
            job: job.mapping(),
            code: code.mapping(),
            raw: raw.mapping(),
            output: output.mapping(),
            tls: tls.as_ref().map(Buffer::mapping),
        };
        let image = self
            .kernel
            .encode(self.launch(s))
            .map_err(io::Error::other)?;
        let (space, chain) = self.graph(s, &image)?;
        job.write(0, &image)?;
        code.write(0, self.kernel.code())?;
        Ok(Command {
            job,
            code,
            tls,
            space,
            chain,
        })
    }
}

pub(super) struct Command {
    job: Buffer,
    code: Buffer,
    tls: Option<Buffer>,
    space: AddressSpace,
    chain: Chain,
}
impl Command {
    pub(super) fn submit(
        self,
        d: &Device,
        raw: &Buffer,
        out: &Buffer,
        ready: &Fence,
    ) -> io::Result<Fence> {
        let chain = self.space.check(&self.chain).map_err(io::Error::other)?;
        let all = [
            &self.job,
            &self.code,
            raw,
            out,
            self.tls.as_ref().unwrap_or(out),
        ];
        // Raw is private, never exported or reused. The earlier JS1 owns
        // its writer until retirement. This dependent submission retains
        // the BO directly rather than racing for a CPU read lease.
        d.submit_inner(
            &chain,
            &all[..4 + usize::from(self.tls.is_some())],
            &[ready],
            Stage::VertexTiler,
            ImageUse::Transfer(out, None),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::submit::faults;
    use g31_compiler::polygon::Params;
    use std::sync::Arc;

    fn mapping(handle: u32, size: u32) -> Mapping {
        Mapping {
            file: 1,
            handle,
            reservation: handle.into(),
            generation: handle.into(),
            size: size.into(),
            gpu_va: u64::from(handle) << 28,
            bda: false,
        }
    }

    #[test]
    fn polygon_job_ids_select_the_same_last_bytes_as_the_external_fetch() {
        use crate::triangle::polygon::Fetch;
        let mut info = faults::fixture().info().clone();
        info.thread_tls_alloc = 256;
        let uniforms = Params::default().uniforms().unwrap();
        for planes in 0..=8 {
            for points in [false, true] {
                let layout = Layout {
                    varyings: 1,
                    point_size: true,
                    points,
                    clip_mask: ((1u16 << planes) - 1) as u8,
                    flat_mask: 0,
                };
                let kernel = g31_compiler::polygon::compile(layout).unwrap();
                for groups in [1, 3, 16, 65535] {
                    let plan = Plan::new(&kernel, layout, groups, &uniforms, &info).unwrap();
                    let s = Storage {
                        job: mapping(1, COMPUTE_BYTES as u32),
                        code: mapping(2, kernel.code().len().next_power_of_two() as u32),
                        raw: mapping(3, plan.input_bytes),
                        output: mapping(4, plan.output_bytes),
                        tls: (plan.tls_bytes > 0).then(|| mapping(5, plan.tls_bytes)),
                    };
                    let image = kernel.encode(plan.launch(s)).unwrap();
                    plan.graph(s, &image).unwrap();
                    // Unpack v7.xml Invocation fields as the hardware sees
                    // them. No unused workgroup slots may change global X.
                    let inv = u32::from_le_bytes(image[32..36].try_into().unwrap());
                    let shifts = u32::from_le_bytes(image[36..40].try_into().unwrap());
                    let x = (shifts >> 10) & 63;
                    let y = (shifts >> 16) & 63;
                    assert_eq!(x, shifts >> 28);
                    let local = (inv & ((1 << x) - 1)) + 1;
                    let count = (inv >> x) + 1;
                    assert_eq!((local, count), (9 + planes, groups));
                    assert!(inv < (1 << y));
                    assert_eq!(image[43] >> 2, if local < 16 { 6 } else { 7 });
                    let lanes = if points { 1 } else { 2 };
                    let global_x = count * local - 1;
                    let fetch = Fetch::new(s.output, layout, count, count - 1, local - 1).unwrap();
                    assert_eq!(fetch.first, global_x * lanes);
                    assert_eq!(fetch.vertices, lanes);
                    assert_eq!(fetch.attributes, 3);
                    let end = (fetch.first + fetch.vertices) * 48;
                    assert_eq!(end, plan.output_bytes);
                    assert_eq!(end, (global_x + 1) * kernel.output_stride());
                    assert_eq!(count * 3 * (48 + 16 * planes.div_ceil(4)), plan.input_bytes);
                }
            }
        }
    }
    #[test]
    fn private_tls_covers_every_core_and_overflow_is_rejected_before_submission() {
        use g31_bifrost::polygon::Builder;
        // Normal clip shaders fit the full register file today. Keep the
        // real spill path exercised with a high-pressure kernel of exactly
        // the same three-input/two-output layout and workgroup size.
        let layout = Layout::default();
        let b = Builder::new(48, 32, 9).unwrap();
        let value = b.add(b.load(0), b.uniform(10));
        let live = (1..=180)
            .map(|n| b.mul(value, b.literal(n as f32)))
            .collect::<Vec<_>>();
        let sum = live.into_iter().reduce(|a, v| b.add(a, v)).unwrap();
        b.store4(0, [sum; 4]);
        b.store4(16, [value; 4]);
        let kernel = b.finish().unwrap();
        let mut info = faults::fixture().info().clone();
        info.shader_present = 0b1001;
        info.max_threads = 256;
        let uniforms = [1.; 11];
        let plan = Plan::new(&kernel, layout, 3, &uniforms, &info).unwrap();
        assert!(kernel.tls_per_thread() >= 4 * 120);
        let stride = kernel.tls_per_thread().next_power_of_two();
        assert_eq!(plan.tls_bytes, stride * 4 * 256);
        let tls = mapping(5, plan.tls_bytes);
        let s = Storage {
            job: mapping(1, COMPUTE_BYTES as u32),
            code: mapping(2, kernel.code().len().next_power_of_two() as u32),
            raw: mapping(3, plan.input_bytes),
            output: mapping(4, plan.output_bytes),
            tls: Some(tls),
        };
        let image = kernel.encode(plan.launch(s)).unwrap();
        assert_eq!(image[256], (stride.ilog2() - 4) as u8);
        assert_eq!(&image[264..272], &tls.gpu_va.to_le_bytes());
        let (space, graph) = plan.graph(s, &image).unwrap();
        assert_eq!(space.check(&graph).unwrap().handles(), [1, 2, 3, 4, 5]);
        for wrong in [
            None,
            Some(Mapping {
                size: tls.size - 1,
                ..tls
            }),
            Some(Mapping {
                reservation: s.output.reservation,
                ..tls
            }),
        ] {
            assert!(plan.graph(Storage { tls: wrong, ..s }, &image).is_err());
        }
        info.thread_tls_alloc = u64::from(u32::MAX);
        assert!(Plan::new(&kernel, layout, 3, &uniforms, &info).is_err());
    }

    #[test]
    fn full_clip_grid_covers_all_records_and_private_tls() {
        let mut info = faults::fixture().info().clone();
        info.max_threads = 384;
        info.shader_present = 0b101;
        for points in [false, true] {
            let layout = Layout {
                varyings: 2,
                point_size: true,
                clip_mask: 255,
                flat_mask: 1,
                points,
            };
            let kernel = super::super::kernel(layout).unwrap();
            assert!(Arc::ptr_eq(&kernel, &super::super::kernel(layout).unwrap()));
            let uniforms = Params {
                edges: 5,
                viewport: [1280, 720],
                factor: 0.25,
                units: -2.,
                ..Default::default()
            }
            .uniforms()
            .unwrap();
            let plan = Plan::new(&kernel, layout, 65535, &uniforms, &info).unwrap();
            assert_eq!(plan.input_bytes, 65535 * 3 * 96);
            assert_eq!(plan.output_bytes, 65535 * 17 * 64 * layout.vertex_count());
            assert_eq!(
                plan.tls_bytes,
                if kernel.tls_per_thread() == 0 {
                    0
                } else {
                    kernel.tls_per_thread().max(16).next_power_of_two() * 3 * 384
                }
            );
            let s = Storage {
                job: mapping(1, COMPUTE_BYTES as u32),
                code: mapping(2, kernel.code().len().next_power_of_two() as u32),
                raw: mapping(3, plan.input_bytes),
                output: mapping(4, plan.output_bytes),
                tls: (plan.tls_bytes > 0).then(|| mapping(5, plan.tls_bytes)),
            };
            let image = kernel.encode(plan.launch(s)).unwrap();
            let word = |at: usize| u32::from_le_bytes(image[at..at + 4].try_into().unwrap());
            assert_eq!(word(32), 16 | (65534 << 5));
            assert_eq!(word(240), 0x1280 | (8 << 15));
            assert_eq!(word(320), s.output.gpu_va as u32);
            assert_eq!(word(328), s.raw.gpu_va as u32);
            for (i, value) in uniforms.iter().enumerate() {
                assert_eq!(word(336 + 4 * i), value.to_bits());
            }
            let (mut space, graph) = plan.graph(s, &image).unwrap();
            assert_eq!(
                space.check(&graph).unwrap().handles(),
                &[1, 2, 3, 4, 5][..4 + usize::from(s.tls.is_some())]
            );
            space.remove(s.raw.bo()).unwrap();
            space
                .insert(Mapping {
                    generation: 99,
                    ..s.raw
                })
                .unwrap();
            assert!(space.check(&graph).is_err());
            for ix in [
                0, 16, 24, 32, 36, 40, 112, 120, 176, 192, 208, 240, 256, 260, 264, 320, 328, 336,
                376, 380,
            ] {
                let mut bad = image;
                bad[ix] ^= 1;
                assert!(plan.graph(s, &bad).is_err(), "offset {ix}");
            }
            for bad in [
                Storage {
                    job: Mapping {
                        size: s.job.size - 1,
                        ..s.job
                    },
                    ..s
                },
                Storage {
                    raw: Mapping {
                        size: s.raw.size - 1,
                        ..s.raw
                    },
                    ..s
                },
                Storage {
                    output: Mapping {
                        size: s.output.size - 1,
                        ..s.output
                    },
                    ..s
                },
                Storage {
                    output: Mapping {
                        reservation: s.raw.reservation,
                        ..s.output
                    },
                    ..s
                },
                Storage {
                    output: Mapping {
                        file: 2,
                        ..s.output
                    },
                    ..s
                },
                Storage {
                    code: Mapping {
                        size: s.code.size / 2,
                        ..s.code
                    },
                    ..s
                },
                Storage {
                    tls: if s.tls.is_some() {
                        None
                    } else {
                        Some(mapping(5, 4096))
                    },
                    ..s
                },
            ] {
                assert!(plan.graph(bad, &image).is_err(), "{bad:?}");
            }
            if let Some(tls) = s.tls {
                assert!(
                    plan.graph(
                        Storage {
                            tls: Some(Mapping {
                                size: tls.size - 1,
                                ..tls
                            }),
                            ..s
                        },
                        &image
                    )
                    .is_err()
                );
            }
            for count in [0, 65536, u32::MAX] {
                assert!(Plan::new(&kernel, layout, count, &uniforms, &info).is_err());
            }
            assert!(
                Plan::new(
                    &kernel,
                    Layout {
                        points: !points,
                        ..layout
                    },
                    1,
                    &uniforms,
                    &info
                )
                .is_err()
            );
            assert!(Plan::new(&kernel, layout, 1, &uniforms[..10], &info).is_err());
            info.thread_tls_alloc = 384;
            info.max_threads = 0;
        }
    }
}
