//! Cross-check linked v7 attribute/varying instructions against the
//! descriptors used by both hardware jobs. This backend emits one tuple
//! per clause and carries each descriptor index in the ADD instruction.
use super::{Program, invalid};
use g31_bifrost::isa::PREFETCH_PADDING;
use std::io;

fn instructions(code: &[u8]) -> io::Result<impl Iterator<Item = (u32, u32)> + '_> {
    if code.len() < 16 + PREFETCH_PADDING || !code.len().is_multiple_of(16) {
        return Err(invalid("truncated shader stage"));
    }
    let (program, padding) = code.split_at(code.len() - PREFETCH_PADDING);
    if padding.iter().any(|&x| x != 0) {
        return Err(invalid("invalid graphics prefetch tail"));
    }
    Ok(program.as_chunks::<16>().0.iter().map(|chunk| {
        let tuple = u128::from_le_bytes(*chunk);
        let message = ((tuple >> 118) & 31) as u32;
        let add = (((tuple >> 66) & 0x1ffff) | ((tuple & 7) << 17)) as u32;
        (message, add)
    }))
}

pub(super) fn validate(p: &Program) -> io::Result<()> {
    if p.vertex_only() {
        return Err(invalid("expected a complete raster program"));
    }
    let (vertex, fragment) = p
        .code()
        .split_at_checked(p.fragment_entry())
        .ok_or(invalid("invalid fragment entry"))?;
    let inputs = if p.four_attributes().is_some() {
        4
    } else if p.polygon_input() {
        1 + p.interpolator_count() + usize::from(p.writes_point_size())
    } else if p.position_components() == 2 {
        1
    } else {
        1 + usize::from(p.uv_attribute().is_some()) + usize::from(p.color_attribute().is_some())
    };
    let streams = p.interpolator_count();
    let clip = p.clip_distance_mask().count_ones().div_ceil(4) as usize;
    let Some(ordinary) = streams.checked_sub(clip) else {
        return Err(invalid("missing clip varying"));
    };
    if streams > 3 || ordinary > 2 || p.flat_mask() >> ordinary != 0 {
        return Err(invalid("invalid flat interpolation mask"));
    }
    outputs(vertex, inputs, streams, p.writes_point_size())?;
    let mask = interpolation(
        fragment,
        streams,
        p.flat_mask(),
        p.reads_point_coord(),
        p.may_discard(),
    )?;
    // Only depth restore pairs a second texture with sampler zero.
    let expected = if p.restores_depth() {
        1 | 4
    } else if p.second_sampler().is_some() {
        1 | 2
    } else if p.needs_sampled_image() && !p.buffer_sampler() {
        1
    } else {
        0
    };
    if mask != expected {
        return Err(invalid("texture clauses differ from shader bindings"));
    }
    Ok(())
}

fn outputs(code: &[u8], inputs: usize, streams: usize, point_size: bool) -> io::Result<()> {
    let count = 1 + streams + usize::from(point_size);
    let mut written = 0u32;
    let mut store = None;
    for (message, add) in instructions(code)? {
        if let Some(slot) = store.take() {
            // The final R16F point-size export consumes one raw f32 lane.
            // SNAP4 and smooth/flat/clip streams consume a full vector.
            let width = if point_size && slot + 1 == count {
                1
            } else {
                4
            };
            if message != 6 || add != 0xc9888 | ((width - 1) << 9) {
                return Err(invalid("wrong vertex store width or missing ST_CVT"));
            }
            written |= 1u32 << slot;
            continue;
        }
        match message {
            0 => (),
            2 => {
                let slot = ((add >> 6) & 15) as usize;
                match add & !0x3c0 {
                    0x43808 if slot < inputs => (),
                    0xc0808 if slot < count && written & (1 << slot) == 0 => store = Some(slot),
                    _ => return Err(invalid("unbound vertex attribute or duplicate output")),
                }
            }
            _ => return Err(invalid("unexpected vertex message")),
        }
    }
    if store.is_some() || written != (1 << count) - 1 {
        return Err(invalid("incomplete linked varying stores"));
    }
    Ok(())
}

fn interpolation(
    code: &[u8],
    streams: usize,
    flat: u8,
    point: bool,
    discard: bool,
) -> io::Result<u8> {
    let mut has_discard = false;
    let mut samples = 0u8;
    for (index, (message, add)) in instructions(code)?.enumerate() {
        if message == 3 || add & 0xfc000 == 0x58000 {
            let at = 16 * index + 12;
            let header = u32::from_le_bytes(code[at..at + 4].try_into().unwrap());
            // The next clause waits on slot zero. r8/r9 carry the UV
            // pair. Both ordinary slots return all four lanes to r0.
            if message != 3 || header & (1 << 11) == 0 || header & (7 << 19) != 0 {
                return Err(invalid("invalid texture message dependency"));
            }
            samples |= match (add, (header >> 5) & 63) {
                (0x58008, 0) => 1,
                (0x58448, 0) => 2,
                (0x5a048, 4) => 4,
                _ => return Err(invalid("unbound texture, sampler or staging register")),
            };
        }
        // DISCARD.f32 is an isolated ADD instruction, not a load/store
        // message. Cross-check the final variant after any prefix removal.
        // v7 ISA.xml assigns widening values 0..4. The broader mask
        // 0xff800 also includes ATEST (0xc8fxx), a separate message.
        if (0xc8800..0xc8d00).contains(&add) {
            if message != 0 {
                return Err(invalid("unexpected fragment discard message"));
            }
            has_discard = true;
        }
        if message != 1 {
            continue;
        }
        // LD_VAR_SPECIAL.point has no ordinary varying backing. FP32 flat
        // data uses the same stream as smooth, with a different load opcode.
        if add == 0x528a4 && point {
            continue;
        }
        let slot = ((add >> 3) & 31) as usize;
        if slot >= streams {
            return Err(invalid("fragment load outside the interpolation table"));
        }
        let opcode = if flat & (1 << slot) != 0 {
            0x53b03
        } else {
            0x50304
        };
        if add != opcode | ((slot as u32) << 3) {
            return Err(invalid(
                "fragment load differs from the linked interpolation mode",
            ));
        }
    }
    if has_discard != discard {
        return Err(invalid("fragment discard disagrees with linked coverage"));
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_compiler::graphics::{Stage, compile_shader, link_with_clip_distances};
    #[test]
    fn point_coordinates_are_not_clip_or_flat_descriptor_loads() {
        let src = include_str!("../../../compiler/tests/shaders/clip.vert")
            .replace("out vec4 tint", "flat out vec4 tint")
            .replace("tint =", "gl_PointSize=3.0;tint =");
        let vs = compile_shader(Stage::Vertex, &src).unwrap();
        let fs=compile_shader(Stage::Fragment,
            "#version 330 core\nflat in vec4 tint;out vec4 a;void main(){a=tint+vec4(gl_PointCoord,0.,0.);}").unwrap();
        let p = link_with_clip_distances(&vs, &fs, 255).unwrap();
        validate(&p).unwrap();
        let (vs, fs) = p.code().split_at(p.fragment_entry());
        assert!(outputs(vs, 1, 3, false).is_err());
        assert!(outputs(vs, 1, 2, true).is_err());
        assert!(outputs(vs, 0, 3, true).is_err());
        assert!(interpolation(fs, 3, 0, true, true).is_err());
        assert!(interpolation(fs, 3, 3, true, true).is_err());
        assert!(interpolation(fs, 3, 1, false, true).is_err());
        assert!(interpolation(fs, 2, 1, true, true).is_err());
        assert!(interpolation(fs, 3, 1, true, false).is_err());
        let mut modified = vs.to_vec();
        let at = instructions(vs)
            .unwrap()
            .position(|(msg, add)| msg == 6 && add == 0xc9888)
            .unwrap();
        // Make the size export two lanes wide without resizing its BO.
        modified[at * 16 + 9] ^= 8;
        assert!(outputs(&modified, 1, 3, true).is_err());
    }

    #[test]
    fn texture_pair_requires_the_matching_f32_slots_and_waits() {
        use g31_bifrost::isa::GraphicsOp::{AlphaTest, Sample2DAt};
        let mut fs = vec![0; 32 + PREFETCH_PADDING];
        fs[..16].copy_from_slice(&Sample2DAt(0).encode(Some(Sample2DAt(1))).unwrap());
        fs[16..32].copy_from_slice(&Sample2DAt(1).encode(Some(AlphaTest)).unwrap());
        assert_eq!(interpolation(&fs, 0, 0, false, false).unwrap(), 3);
        // Change only the texture or sampler, LOD mode, staging base,
        // dependency mask, scoreboard slot or message type.
        for bit in [66 + 6, 66 + 10, 66 + 13, 101, 107, 115, 118] {
            let at = 16 + bit / 8;
            fs[at] ^= 1 << (bit % 8);
            assert!(interpolation(&fs, 0, 0, false, false).is_err(), "{bit}");
            fs[at] ^= 1 << (bit % 8);
        }
    }
}
