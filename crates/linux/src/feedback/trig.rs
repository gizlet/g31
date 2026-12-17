//! Measure the v7 periodic lookup directly through a checked stream-out
//! program. Preserve the exact FP32 bits, including the sign of zero.
use super::*;
use g31_bifrost::isa::{Alu, GraphicsOp::*};
use std::time::Duration;

const COUNT: usize = 64;
const STRIDE: usize = 16;
const LEN: usize = COUNT * STRIDE;

fn program() -> io::Result<Vec<u8>> {
    let ops = [
        AttributeAt(0),
        Arithmetic {
            dst: 0,
            op: Alu::SinTable(8),
        },
        Arithmetic {
            dst: 1,
            op: Alu::CosTable(8),
        },
        Arithmetic {
            dst: 2,
            op: Alu::SinTable(9),
        },
        Arithmetic {
            dst: 3,
            op: Alu::CosTable(9),
        },
        VaryingAddress(0),
        StoreVaryingN(4),
    ];
    let mut code = Vec::with_capacity(ops.len() * 16 + PREFETCH_PADDING);
    for (i, op) in ops.iter().enumerate() {
        code.extend_from_slice(
            &op.encode(ops.get(i + 1).copied())
                .map_err(io::Error::other)?,
        );
    }
    code.resize(code.len() + PREFETCH_PADDING, 0);
    Ok(code)
}

fn plan(code: &[u8]) -> io::Result<Plan<'_>> {
    Ok(Plan {
        count: COUNT as u32,
        format: Format::new(2, false, false)?,
        code,
        push: Vec::new(),
        strides: &[STRIDE as u32],
        varyings: vec![Varying {
            buffer: 0,
            offset: 0,
            components: 4,
        }],
    })
}

fn decode(bytes: &[u8; LEN]) -> io::Result<[[u32; 2]; COUNT]> {
    let mut table = [[0; 2]; COUNT];
    for (pair, row) in table.iter_mut().zip(bytes.as_chunks::<STRIDE>().0) {
        let [x, y, a, b] = row
            .as_chunks::<4>()
            .0
            .first_chunk::<4>()
            .unwrap()
            .map(u32::from_le_bytes);
        *pair = [x, y];
        let [s, c] = pair.map(f32::from_bits);
        if *pair != [a, b] || !(0.99999..=1.00001).contains(&(s * s + c * c)) {
            return Err(invalid("incomplete or inconsistent periodic table"));
        }
    }
    if table[0][1] != 1f32.to_bits()
        || table[16][0] != 1f32.to_bits()
        || table[32][1] != (-1f32).to_bits()
        || table[48][0] != (-1f32).to_bits()
    {
        return Err(invalid("unexpected periodic table quadrants"));
    }
    // A repeated or misplaced row can pass the norm and duplicate-input
    // tests. Check the signed one-step rotation, including the wraparound,
    // without changing a single bit of the measured values.
    for i in 0..COUNT {
        let [s, c] = table[i].map(f32::from_bits);
        let [next_s, next_c] = table[(i + 1) % COUNT].map(f32::from_bits);
        let cross = c * next_s - s * next_c;
        let dot = s * next_s + c * next_c;
        if !(0.09800..=0.09804).contains(&cross) || !(0.99516..=0.99521).contains(&dot) {
            return Err(invalid("unexpected periodic table step"));
        }
    }
    Ok(table)
}

impl Device {
    /// Return [sine, cosine] bit pairs for the 64 phase codes. Check two
    /// inputs with different upper bits in the very same invocation.
    pub fn probe_trig_table(&self, timeout: Duration) -> io::Result<[[u32; 2]; COUNT]> {
        let code = program()?;
        let vertices: [Vertex; COUNT] = std::array::from_fn(|i| {
            let x = 0x4940_0000 + i as u32;
            Vertex {
                position: [f32::from_bits(x), f32::from_bits(x - 64), 0., 1.],
                ..Default::default()
            }
        });
        let output = self.allocate(LEN as u32, MemoryKind::Data)?;
        let mut bytes = [0xff; LEN];
        output.write(0, &bytes)?;
        let fence = self.submit_feedback(plan(&code)?, &vertices, &[&output], &[])?;
        fence.wait(timeout)?;
        output.read(0, &mut bytes)?;
        decode(&bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn phase_order_and_raw_signs_survive_readback() {
        let mut bytes = [0; LEN];
        for (i, row) in bytes.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
            let angle = i as f64 * std::f64::consts::TAU / 64.;
            let s = if i == 0 { -0.0 } else { angle.sin() as f32 };
            let c = angle.cos() as f32;
            for (slot, value) in row.as_chunks_mut::<4>().0.iter_mut().zip([s, c, s, c]) {
                *slot = value.to_le_bytes();
            }
        }
        assert_eq!(decode(&bytes).unwrap()[0][0], (-0.0f32).to_bits());
        let mut bad = bytes;
        bad[8] ^= 1;
        assert!(decode(&bad).is_err());
        for i in [1, 63] {
            let mut bad = bytes;
            bad.copy_within((i - 1) * STRIDE..i * STRIDE, i * STRIDE);
            assert!(decode(&bad).is_err());
        }
    }
    #[test]
    fn probe_code_passes_normal_shader_checks_and_rejects_a_short_result() {
        let code = program().unwrap();
        let p = plan(&code).unwrap();
        let mapping = |handle: u32| Mapping {
            file: 1,
            handle,
            generation: handle.into(),
            reservation: handle.into(),
            gpu_va: u64::from(handle) << 26,
            size: 4096,
            bda: false,
        };
        let storage = Storage {
            jobs: mapping(1),
            code: mapping(2),
            input: mapping(3),
            targets: &[mapping(4)],
        };
        let records = p.encode(storage).unwrap();
        let (space, graph) = p.graph(storage, &records).unwrap();
        assert_eq!(space.check(&graph).unwrap().handles().len(), 4);
        assert!(decode(&[0xff; LEN]).is_err());
        assert!(decode(&[0; LEN]).is_err());
    }
}
