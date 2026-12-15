//! Consume this driver's GS DrawArraysIndirectCommand on JS1. Only a
//! private bank of viewport constants is writable by the compute kernel.
//! It cannot modify a job pointer, count, shader, fetch range or dependency.
//! The tiler records themselves remain immutable from upload to retirement.
use super::{Buffer, Device, Fence, ImageUse, Mapping, MemoryKind, Packet, Plan, invalid, io};
use crate::triangle::{polygon::launch, ptr};
use g31_bifrost::{
    Error,
    polygon::{Builder, Kernel},
    triangle::{GEOMETRY_BYTES, VS_PUSH},
};
use std::{sync::OnceLock, time::Duration};
#[cfg(test)]
#[path = "../../../../bifrost/tests/polygon/decode.rs"]
mod decode;

#[test]
fn decoded_indirect_pushes_clip_zero_incomplete_and_corrupt_draw_commands() {
    let k = kernel().unwrap();
    assert_eq!(
        (k.local(), k.input_stride(), k.output_stride()),
        (64, 32, 64)
    );
    let original = [
        320., 320., -240., 240., -0.25, 0.5, 1., 4094., -32768., 32768.,
    ];
    for width in [1u32, 2, 3] {
        let mut params = [0.; 13];
        params[..10].copy_from_slice(&original);
        params[11] = width as f32;
        params[12] = (130 * width) as f32;
        for first in [0, 64, 128] {
            params[10] = (first * width) as f32;
            for count in [0, 1, 63, 64, 65, 129, 130, 131] {
                let vertices = count * width;
                let command = [vertices, 1, 0, 0, count, count, vertices, 5];
                let result = decode::run(k, &command.map(f32::from_bits), &params);
                for (i, push) in result.as_chunks::<16>().0.iter().enumerate() {
                    let live = count <= 130 && first + (i as u32) < count;
                    assert_eq!(&push[..4], &original[..4]);
                    assert_eq!(
                        &push[4..6],
                        if live { &original[4..6] } else { &[0., 2.][..] }
                    );
                    assert_eq!(&push[6..10], &original[6..]);
                    assert_eq!(&push[10..], &[0.; 6]);
                }
            }
        }
        params[10] = 0.;
        for index in [0, 1, 2, 3, 5, 6] {
            let mut bad = [width * 4, 1, 0, 0, 6, 4, width * 4, 1];
            bad[index] += 1;
            let result = decode::run(k, &bad.map(f32::from_bits), &params);
            assert!(
                result
                    .as_chunks::<16>()
                    .0
                    .iter()
                    .all(|p| p[4..6] == [0., 2.])
            );
        }
    }
}

const LANES: u32 = 64;
const STRIDE: u32 = 64;
const BLOCK: u32 = LANES * STRIDE;
const WORDS: usize = 10;

// u0..9 are the original passthrough VS values. The last three user
// words are the first vertex in this chunk, primitive width, and total
// vertex capacity. Each lane produces one aligned push location.
fn compile() -> Result<Kernel, Error> {
    let b = Builder::new(32, STRIDE, LANES)?;
    let zero = b.literal(0.);
    let one = b.literal(1.);
    let count = b.load_u32(0);
    let first = b.uniform(10);
    let width = b.uniform(11);
    let capacity = b.uniform(12);
    let end = b.fma(b.add(b.local_x(), one), width, first);
    let mut active = b.ge(count, end, one, zero);
    // Only canonical internal commands are accepted. Invalid or partial
    // counts cannot enable even one slot outside the physical stream.
    active = b.ge(capacity, count, active, zero);
    for (got, want) in [
        (b.load_u32(4), one),
        (b.load_u32(8), zero),
        (b.load_u32(12), zero),
        (b.mul(b.load_u32(20), width), count),
        (b.load_u32(24), count),
    ] {
        active = b.eq(got, want, active, zero);
    }
    let u = |i| b.uniform(i);
    b.store4(0, [u(0), u(1), u(2), u(3)]);
    // A disabled primitive is outside the far plane even for a reversed
    // or zero-width depth range. Keep all point-size and reciprocal
    // constants, the attribute streams and the user's FS untouched.
    b.store4(
        16,
        [
            b.gt(active, zero, u(4), zero),
            b.gt(active, zero, u(5), b.literal(2.)),
            u(6),
            u(7),
        ],
    );
    b.store4(32, [u(8), u(9), zero, zero]);
    b.store4(48, [zero; 4]);
    b.finish()
}
fn kernel() -> io::Result<&'static Kernel> {
    static CODE: OnceLock<Kernel> = OnceLock::new();
    if let Some(k) = CODE.get() {
        return Ok(k);
    }
    let k = compile().map_err(io::Error::other)?;
    Ok(CODE.get_or_init(|| k))
}

struct Chunk<'a> {
    command: &'a Buffer,
    ready: &'a Fence,
    values: [f32; WORDS + 3],
    start: usize,
    count: u32,
}
impl Chunk<'_> {
    fn consecutive(&self, index: usize, command: &Buffer, values: &[f32; WORDS + 3]) -> bool {
        self.count < LANES
            && index == self.start + self.count as usize
            && self.command.mapping() == command.mapping()
            && self.values[10] + self.count as f32 * self.values[11] == values[10]
            && self.values[11..] == values[11..]
            && self.values[..WORDS]
                .iter()
                .zip(values)
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }
}

pub(super) struct Schedule<'a> {
    chunks: Vec<Chunk<'a>>,
}
pub(super) struct Relocations {
    mapping: Mapping,
    offsets: Vec<Option<u32>>,
}
impl Relocations {
    pub(super) fn lookup(&self, index: usize) -> Option<(Mapping, u32)> {
        self.offsets
            .get(index)
            .copied()
            .flatten()
            .map(|off| (self.mapping, off))
    }
}
impl<'a> Schedule<'a> {
    #[cfg(test)]
    pub(super) fn decode(&self, command: [u32; 8]) -> Vec<[f32; 16]> {
        let mut pushes = vec![];
        for chunk in &self.chunks {
            let words = decode::run(
                kernel().unwrap(),
                &command.map(f32::from_bits),
                &chunk.values,
            );
            pushes.extend_from_slice(&words.as_chunks::<16>().0[..chunk.count as usize]);
        }
        pushes
    }
    pub(super) fn new(plan: &Plan<'a>, packet: &Packet) -> io::Result<Option<Self>> {
        let Some(batch) = plan.mrt else {
            return Ok(None);
        };
        let mut chunks: Vec<Chunk<'a>> = Vec::new();
        for (i, g) in packet.draws.iter().enumerate() {
            let Some(fetch) = plan.polygon(i).filter(|f| f.geometry) else {
                continue;
            };
            let (command, ready, capacity) = batch.polygons.indirect_source(fetch)?;
            let mut values = [0.; WORDS + 3];
            for (i, v) in values[..WORDS].iter_mut().enumerate() {
                let at = VS_PUSH + i * 4;
                *v = f32::from_le_bytes(g[at..at + 4].try_into().unwrap());
            }
            if (ptr(g, 496) >> 15) & 127 != 5
                || values[..WORDS].iter().any(|v| !v.is_finite())
                || values[6..WORDS] != [1., 4094., -32768., 32768.]
            {
                return Err(invalid("invalid indirect passthrough constants"));
            }
            values[10] = fetch.first as f32;
            values[11] = fetch.vertices as f32;
            values[12] = capacity as f32;
            if let Some(last) = chunks.last_mut()
                && last.consecutive(i, command, &values)
            {
                last.count += 1;
            } else {
                chunks.try_reserve(1).map_err(io::Error::other)?;
                chunks.push(Chunk {
                    command,
                    ready,
                    values,
                    start: i,
                    count: 1,
                });
            }
        }
        Ok((!chunks.is_empty()).then_some(Self { chunks }))
    }

    /// CPU relocation of one pointer per GS job, strictly before submission.
    /// Every offset points to this batch's bank and is independently checked
    /// again by the final chain graph and the hardware state verifier.
    pub(super) fn relocate(
        &self,
        packet: &mut Packet,
        geometry: Mapping,
        bank: Mapping,
    ) -> io::Result<()> {
        let n = self.chunks.len() as u64 * u64::from(BLOCK);
        if packet.indirect.is_some()
            || !bank.gpu_va.is_multiple_of(64)
            || bank.file != geometry.file
            || bank.handle == geometry.handle
            || bank.reservation == geometry.reservation
            || bank.size < n
            || bank.gpu_va.checked_add(n).is_none_or(|v| v > 1 << 32)
        {
            return Err(invalid("invalid indirect VS push bank"));
        }
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(packet.draws.len())
            .map_err(io::Error::other)?;
        offsets.resize(packet.draws.len(), None);
        for (i, chunk) in self.chunks.iter().enumerate() {
            for lane in 0..chunk.count {
                let index = chunk.start + lane as usize;
                let g = packet
                    .draws
                    .get_mut(index)
                    .ok_or(invalid("missing indirect geometry"))?;
                let local = geometry
                    .gpu_va
                    .checked_add((index * GEOMETRY_BYTES + VS_PUSH) as u64)
                    .ok_or(invalid("invalid original push VA"))?;
                if ptr(g, 112) != local || offsets[index].is_some() {
                    return Err(invalid("stale or duplicate VS push relocation"));
                }
                let offset = i as u32 * BLOCK + lane * STRIDE;
                offsets[index] = Some(offset);
                g[112..120].copy_from_slice(&(bank.gpu_va + u64::from(offset)).to_le_bytes());
            }
        }
        packet.indirect = Some(Relocations {
            mapping: bank,
            offsets,
        });
        Ok(())
    }
}
pub(super) struct Jobs {
    pub buffer: Buffer,
    commands: Vec<(launch::Command, Fence)>,
}
impl Jobs {
    pub(super) fn prepare(
        d: &Device,
        plan: &Plan<'_>,
        packet: &mut Packet,
        geometry: Mapping,
    ) -> io::Result<Option<Self>> {
        let Some(schedule) = Schedule::new(plan, packet)? else {
            return Ok(None);
        };
        let buffer = d.allocate(schedule.chunks.len() as u32 * BLOCK, MemoryKind::Data)?;
        schedule.relocate(packet, geometry, buffer.mapping())?;
        let mut commands = Vec::new();
        commands
            .try_reserve_exact(schedule.chunks.len())
            .map_err(io::Error::other)?;
        for (i, chunk) in schedule.chunks.iter().enumerate() {
            let stage = launch::Plan::compute(
                kernel()?,
                1,
                &chunk.values,
                d.info(),
                [0, i as u32 * BLOCK],
            )?;
            if stage.input_bytes != 32 || stage.output_bytes != BLOCK {
                return Err(invalid("invalid indirect dispatch extent"));
            }
            let command = stage.prepare(d, chunk.command, &buffer, None)?;
            commands.push((command, chunk.ready.clone()));
        }
        Ok(Some(Self { buffer, commands }))
    }
    pub(super) fn submit(&mut self, d: &Device) -> io::Result<Fence> {
        let mut prior = None;
        for (i, (cmd, producer)) in self.commands.drain(..).enumerate() {
            let fence = if let Some(prev) = prior.as_ref() {
                if i.is_multiple_of(32) {
                    Fence::wait(prev, Duration::from_secs(5))?;
                }
                cmd.submit_after(d, &[&producer, prev], ImageUse::None)?
            } else {
                cmd.submit(d, &producer, ImageUse::None)?
            };
            prior = Some(fence);
        }
        prior.ok_or(invalid("empty indirect dispatch"))
    }
}
