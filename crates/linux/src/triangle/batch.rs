//! Several immutable program and uniform snapshots share one render pass.
//! All allocation, validation and relocation finishes before the first ioctl
//! that can execute work. Only tilers serialize on the shared polygon list.
use super::{
    Addresses, Buffer, CLEAR_BYTES, Device, Fence, GEOMETRY_BYTES, HEAP_BYTES, Mapping, MemoryKind,
    Program, Record, ShaderStage, Stage, Triangle, batch_graph, input, invalid, triangle,
};
use g31_execution::{AddressSpace, Chain};
use std::io;

#[derive(Clone, Copy, Debug)]
pub struct BatchDraw<'a> {
    pub program: &'a Program,
    pub uniforms: &'a [f32],
    pub triangle: Triangle,
}

struct Plan<'a> {
    draws: &'a [BatchDraw<'a>],
    code: Vec<u8>,
    offsets: Vec<u64>,
    output_bytes: u64,
}

struct Packet {
    draws: Vec<[u8; GEOMETRY_BYTES]>,
    fragment: [u8; CLEAR_BYTES],
}

impl<'a> Plan<'a> {
    fn new(draws: &'a [BatchDraw<'a>]) -> io::Result<Self> {
        if draws.is_empty() || draws.len() > input::MAX_BATCH_DRAWS {
            return Err(invalid("invalid triangle batch count"));
        }
        let head = draws[0].triangle;
        let output_bytes = u64::from(head.stride) * u64::from(head.size[1]);
        let mut code = Vec::new();
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(draws.len())
            .map_err(io::Error::other)?;
        for (i, draw) in draws.iter().enumerate() {
            let t = draw.triangle;
            if t.size != head.size
                || t.stride != head.stride
                || t.clear != head.clear
                || draw.program.uniform_words() != draw.uniforms.len()
                || t.points.iter().flatten().any(|v| !(-1.0..=1.0).contains(v))
            {
                return Err(invalid(
                    "mismatched clear, target, uniform layout or invalid vertex",
                ));
            }
            if let Some(n) = draws[..i]
                .iter()
                .position(|old| std::ptr::eq(old.program, draw.program))
            {
                offsets.push(offsets[n]);
            } else {
                let bytes = draw.program.code();
                if code.len() + bytes.len() > 8 << 20 {
                    return Err(invalid("linked programs exceed the executable BO limit"));
                }
                offsets.push(code.len() as u64);
                code.try_reserve(bytes.len()).map_err(io::Error::other)?;
                code.extend_from_slice(bytes);
            }
        }
        Ok(Self {
            draws,
            output_bytes,
            code,
            offsets,
        })
    }

    fn encode(&self, addresses: Addresses, features: u64) -> io::Result<Packet> {
        let mut draws = Vec::new();
        draws
            .try_reserve_exact(self.draws.len())
            .map_err(io::Error::other)?;
        let mut fragment = [0; CLEAR_BYTES];
        for (i, item) in self.draws.iter().enumerate() {
            let push = |stage| {
                item.program
                    .push(stage, item.triangle.size, item.uniforms)
                    .map_err(io::Error::other)
            };
            let code = addresses
                .code
                .checked_add(self.offsets[i])
                .ok_or(invalid("code address overflow"))?;
            let geometry = addresses
                .geometry
                .checked_add((i * GEOMETRY_BYTES) as u64)
                .ok_or(invalid("job address overflow"))?;
            let instance = item
                .triangle
                .encode_linked(
                    Addresses {
                        code,
                        geometry,
                        ..addresses
                    },
                    features,
                    triangle::Stages {
                        code: item.program.code(),
                        fragment_entry: item.program.fragment_entry(),
                        vertex_push: &push(ShaderStage::Vertex)?,
                        fragment_push: &push(ShaderStage::Fragment)?,
                        varying: item.program.varying().is_some(),
                    },
                )
                .map_err(io::Error::other)?;
            if i == 0 {
                fragment = instance.fragment;
            }
            draws.push(instance.geometry);
        }
        triangle::chain_draws(addresses.geometry, &mut draws).map_err(io::Error::other)?;
        Ok(Packet { draws, fragment })
    }

    fn graph(
        &self,
        image: &Packet,
        mappings: [Mapping; 5],
    ) -> io::Result<(AddressSpace, Chain, Chain)> {
        if image.draws.len() != self.draws.len() {
            return Err(invalid("incomplete draw image"));
        }
        let mut records = Vec::new();
        records
            .try_reserve_exact(self.draws.len())
            .map_err(io::Error::other)?;
        for (i, geometry) in image.draws.iter().enumerate() {
            let program = self.draws[i].program;
            records.push(Record {
                geometry,
                program: Some(program),
                code_bytes: program.code().len() as u64,
                code_offset: self.offsets[i],
            });
        }
        batch_graph(mappings, &records, &image.fragment, self.output_bytes)
    }
}

impl Device {
    /// Clear the destination once and draw all triangles in list order.
    /// Draws share extent, row pitch and background. Each draw can bind
    /// different code, uniforms and vertex data. The result covers both
    /// queue slots and all external inputs.
    pub fn draw_program_batch(
        &self,
        draws: &[BatchDraw<'_>],
        dst: &Buffer,
        inputs: &[&Fence],
    ) -> io::Result<Fence> {
        let plan = Plan::new(draws)?;
        if dst.is_heap() || dst.file_id() != self.id() || dst.size() < plan.output_bytes {
            return Err(invalid("invalid triangle destination"));
        }
        let geometry = self.allocate((GEOMETRY_BYTES * draws.len()) as u32, MemoryKind::Data)?;
        let fragment = self.allocate(CLEAR_BYTES as u32, MemoryKind::Data)?;
        let code = self.allocate(plan.code.len() as u32, MemoryKind::Code)?;
        let heap = self.allocate(HEAP_BYTES, MemoryKind::TilerHeap)?;
        let image = plan.encode(
            Addresses {
                geometry: geometry.gpu_va(),
                fragment: fragment.gpu_va(),
                code: code.gpu_va(),
                heap: heap.gpu_va(),
                target: dst.gpu_va(),
            },
            self.info().tiler_features,
        )?;
        let mappings = [&geometry, &fragment, &code, &heap, dst].map(Buffer::mapping);
        let (space, first, second) = plan.graph(&image, mappings)?;
        let vt = space.check(&first).map_err(io::Error::other)?;
        let fs = space.check(&second).map_err(io::Error::other)?;
        geometry.write(0, image.draws.as_flattened())?;
        fragment.write(0, &image.fragment)?;
        code.write(0, &plan.code)?;
        let ready = self.submit(&vt, &[&geometry, &code, &heap], inputs, Stage::VertexTiler)?;
        self.submit(
            &fs,
            &[&geometry, &fragment, &code, &heap, dst],
            &[&ready],
            Stage::Fragment,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::triangle::{INPUT, gradient, ptr};
    use g31_bifrost::JobHeader;
    const BASE: Addresses = Addresses {
        geometry: 0x02000000,
        fragment: 0x03000000,
        code: 0x04000000,
        heap: 0x05000000,
        target: 0x06000000,
    };
    fn map() -> [Mapping; 5] {
        let va = [
            BASE.geometry,
            BASE.fragment,
            BASE.code,
            BASE.heap,
            BASE.target,
        ];
        let sizes = [4096 * 2, 4096, 4096, 2 << 20, 64 * 64 * 4];
        std::array::from_fn(|i| Mapping {
            file: 1,
            handle: i as u32 + 1,
            generation: i as u64 + 1,
            gpu_va: va[i],
            size: sizes[i],
            reservation: i as u64 + 1,
            bda: false,
        })
    }

    #[test]
    fn share_code_not_uniforms_and_serialize_tilers() {
        let one = gradient().unwrap();
        let two = gradient().unwrap();
        let draw = BatchDraw {
            program: &one,
            uniforms: &[1.; 6],
            triangle: INPUT,
        };
        let draws = [
            draw,
            BatchDraw {
                uniforms: &[0.5; 6],
                ..draw
            },
            BatchDraw {
                program: &two,
                ..draw
            },
        ];
        let plan = Plan::new(&draws).unwrap();
        let image = plan.encode(BASE, 0x809).unwrap();
        assert_eq!(plan.code.len(), one.code().len() + two.code().len());
        let (s, vt, fs) = plan.graph(&image, map()).unwrap();
        assert_eq!(s.check(&vt).unwrap().handles(), &[1, 3, 4]);
        assert_eq!(s.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5]);
        assert_eq!(ptr(&image.fragment, 120), BASE.geometry + 1088);
        for (i, g) in image.draws.iter().enumerate() {
            let v = JobHeader::decode(g).unwrap();
            let t = JobHeader::decode(&g[192..]).unwrap();
            let offset = (i * GEOMETRY_BYTES) as u64;
            assert_eq!(v.next, BASE.geometry + offset + 192);
            assert_eq!(
                t.next,
                if i == 2 {
                    0
                } else {
                    BASE.geometry + offset + GEOMETRY_BYTES as u64
                }
            );
            assert_eq!([v.index, t.index], [2 * i as u16 + 1, 2 * i as u16 + 2]);
            assert_eq!(t.dependencies, [v.index, 2 * i as u16]);
            assert_eq!(ptr(g, 264), BASE.geometry + 1088);
            assert_eq!(ptr(g, 336), BASE.geometry + offset + 1024);
            assert_eq!(ptr(g, 368), BASE.geometry + offset + 1600);
            assert_eq!(
                ptr(g, 448),
                BASE.code + if i == 2 { one.code().len() as u64 } else { 0 }
            );
            assert_eq!(ptr(g, 1600) as u32, draws[i].uniforms[2].to_bits());
        }
    }

    #[test]
    fn missing_edges_and_aliases_fail_preflight() {
        let p = gradient().unwrap();
        let draws = [BatchDraw {
            program: &p,
            uniforms: &[1.; 6],
            triangle: INPUT,
        }; 2];
        let plan = Plan::new(&draws).unwrap();
        let mut image = plan.encode(BASE, 0x809).unwrap();
        let valid = |image: &Packet, ms| {
            plan.graph(image, ms)
                .is_ok_and(|(s, v, f)| s.check(&v).is_ok() && s.check(&f).is_ok())
        };
        for (i, offset) in [
            (0, 216),
            (1, 212),
            (1, 214),
            (1, 216),
            (1, 264),
            (1, 336),
            (1, 368),
            (1, 512),
            (1, 1872),
        ] {
            image.draws[i][offset] ^= 64;
            assert!(!valid(&image, map()), "record {i} at {offset}");
            image.draws[i][offset] ^= 64;
        }
        for (i, size) in [(0, 2048), (2, 256), (3, 1048576), (4, 1024)] {
            let mut ms = map();
            ms[i].size = size;
            assert!(!valid(&image, ms));
        }
        assert!(valid(&image, map()));
    }

    #[test]
    fn reject_incompatible_pass_state() {
        let p = gradient().unwrap();
        let first = BatchDraw {
            program: &p,
            uniforms: &[1.; 6],
            triangle: INPUT,
        };
        assert!(Plan::new(&[]).is_err());
        assert!(Plan::new(&vec![first; input::MAX_BATCH_DRAWS + 1]).is_err());
        for t in [
            Triangle {
                clear: [0; 4],
                ..INPUT
            },
            Triangle {
                size: [32, 32],
                ..INPUT
            },
            Triangle {
                stride: 320,
                ..INPUT
            },
            Triangle {
                points: [[f32::NAN; 2]; 3],
                ..INPUT
            },
        ] {
            assert!(
                Plan::new(&[
                    first,
                    BatchDraw {
                        triangle: t,
                        ..first
                    }
                ])
                .is_err()
            );
        }
        assert!(
            Plan::new(&[
                first,
                BatchDraw {
                    uniforms: &[1.; 5],
                    ..first
                }
            ])
            .is_err()
        );
    }
}
