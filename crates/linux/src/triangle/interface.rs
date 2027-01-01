//! Cross-check linked v7 attribute/varying instructions against the
//! descriptors used by both hardware jobs, including fragment constants
//! and the optional eight-tuple arithmetic schedule.
use super::{Program, invalid};
use g31_bifrost::isa::{PREFETCH_PADDING, schedule::Schedule};
use std::io;

const BUFFER_FETCH: u8 = 8;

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
    if p.raster_validated() {
        return Ok(());
    }
    validate_uncached(p)?;
    p.mark_raster_validated();
    Ok(())
}

fn validate_uncached(p: &Program) -> io::Result<()> {
    if p.vertex_only() {
        return Err(invalid("expected a complete raster program"));
    }
    let fs_end = p.fragment_end();
    let (vertex, rest) = p
        .code()
        .split_at_checked(p.fragment_entry())
        .ok_or_else(|| invalid("invalid fragment entry"))?;
    let fragment = rest
        .get(..fs_end.saturating_sub(p.fragment_entry()))
        .ok_or_else(|| invalid("invalid fragment end"))?;
    let inputs = if p.is_general() {
        p.general_attributes().len()
    } else if p.four_attributes().is_some() {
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
    let limit = if p.fast_scheduled() {
        g31_bifrost::triangle::list::MAX_STREAMS
    } else {
        6
    };
    if streams > limit || u32::from(p.flat_mask()) >> ordinary != 0 {
        return Err(invalid("invalid flat interpolation mask"));
    }
    if p.fast_scheduled() {
        let _ = instructions(vertex)?;
        let _ = instructions(fragment)?;
        if let Some((pos, var)) = p.idvs_entries() {
            let pos_code = p
                .code()
                .get(pos..var)
                .ok_or_else(|| invalid("invalid IDVS position range"))?;
            let var_code = p
                .code()
                .get(var..)
                .ok_or_else(|| invalid("invalid IDVS varying range"))?;
            let _ = instructions(pos_code)?;
            let _ = instructions(var_code)?;
        }
        return Ok(());
    }
    outputs(vertex, inputs, streams, p.writes_point_size())?;
    let scheduled = p.fragment_schedule();
    if scheduled.groups != 0
        && (p.may_discard()
            || p.sampler_count() != 0
            || p.output_mask() != 1
            || p.dual_source()
            || (0..8).any(|i| p.blend_return(i) != 0))
    {
        return Err(invalid("scheduled fragment has a non-linear interface"));
    }
    let (mask, tuples) = interpolation(
        fragment,
        streams,
        p.flat_mask(),
        p.reads_point_coord(),
        p.may_discard(),
        scheduled,
        p.fragment_push_pairs(),
    )?;
    if tuples != p.fragment_tuples() {
        return Err(invalid(
            "fragment tuple count differs from the linked shader",
        ));
    }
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
    // A size query may bind storage without issuing a load. A physical
    // texel fetch always needs the count and the buffer descriptor.
    if mask & BUFFER_FETCH != 0 && (!p.buffer_sampler() || p.texel_count_slot().is_none()) {
        return Err(invalid("fragment fetch without a buffer view"));
    }
    if mask & !BUFFER_FETCH != expected {
        return Err(invalid("texture clauses differ from shader bindings"));
    }
    Ok(())
}

fn outputs(code: &[u8], inputs: usize, streams: usize, point_size: bool) -> io::Result<()> {
    let count = 1 + streams + usize::from(point_size);
    let mut written = 0u32;
    let mut store = None;
    for (index, (message, add)) in instructions(code)?.enumerate() {
        if code[index * 16] & 0xf8 != 0x48 {
            return Err(invalid("unexpected extended vertex instruction"));
        }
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
    flat: u16,
    point: bool,
    discard: bool,
    expected: &Schedule,
    pairs: u32,
) -> io::Result<(u8, usize)> {
    let mut has_discard = false;
    let mut samples = 0u8;
    let mut skip = 0;
    let mut groups = 0;
    let mut announced = None;
    let mut tuples = 0;
    let mut texel_load = false;
    for (index, (message, add)) in instructions(code)?.enumerate() {
        if skip != 0 {
            skip -= 1;
            continue;
        }
        tuples += 1;
        let at = index * 16;
        // Bits 123..127 announce the next clause's message. Only an
        // actual successor, never a continuation, can satisfy this.
        if announced.is_some_and(|expected| expected != message) {
            return Err(invalid("fragment successor message mismatch"));
        }
        announced = Some(u32::from(code[at + 15] >> 3));
        // Fragment attribute addressing has only one supported source:
        // a bounded buffer fetch. Do not accept a vertex-style LEA_ATTR,
        // a changed table, or an unattached LD_CVT. Check the encoded
        // registers, forwarding selector, staging range and waits as well.
        // A stale clause cannot hide its attribute/load opcode by
        // relabelling both its message and its predecessor's announcement.
        let texel_op =
            code[at] & 0xf8 == 0x48 && (add & 0xffc00 == 0xc8000 || add & 0xff800 == 0xc9000);
        if texel_load || matches!(message, 2 | 5) || texel_op {
            use g31_bifrost::isa::GraphicsOp::{TexelAddress, TexelLoad, TexelMask};
            let word = if texel_load {
                texel_load = false;
                TexelLoad.encode(Some(TexelMask { lane: 0, limit: 0 }))
            } else {
                if samples & BUFFER_FETCH != 0 {
                    return Err(invalid("duplicate fragment buffer fetch"));
                }
                samples |= BUFFER_FETCH;
                texel_load = true;
                TexelAddress.encode(Some(TexelLoad))
            }
            .map_err(io::Error::other)?;
            if code[at..at + 16] != word {
                return Err(invalid("incorrect fragment texel addressing or conversion"));
            }
            continue;
        }
        match code[at] & 0xf8 {
            0x48 if code[at + 1] & 0x40 == 0 => (),
            0x08 => {
                g31_bifrost::isa::GraphicsOp::decode_extended(
                    &code[at..code.len() - PREFETCH_PADDING],
                )
                .map_err(|_| invalid("invalid embedded fragment constant"))?;
                skip = 1;
                continue;
            }
            0x28 if groups < expected.groups => {
                groups += 1;
                tuples += 7;
                skip = match code.get(at + 80).map(|x| x & 248) {
                    Some(0x58) => 5,
                    Some(0x18) if code.get(at + 96) == Some(&0x79) => 6,
                    _ => return Err(invalid("malformed fragment constant continuation")),
                };
                continue;
            }
            _ => return Err(invalid("unexpected fragment clause format")),
        }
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
    if groups != expected.groups
        || expected != &Schedule::default()
            && !expected.valid(
                code[..code.len() - PREFETCH_PADDING].as_chunks::<16>().0,
                pairs,
            )
    {
        return Err(invalid("fragment schedule differs from linked program"));
    }
    if texel_load || announced != Some(0) {
        return Err(invalid("terminal fragment clause announces a message"));
    }
    if has_discard != discard {
        return Err(invalid("fragment discard disagrees with linked coverage"));
    }
    Ok((samples, tuples))
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_compiler::graphics::{Stage, compile_shader, link_with_clip_distances};
    #[test]
    fn buffer_fetch_requires_primary_table_forwarding_and_its_conversion() {
        use g31_bifrost::isa::GraphicsOp::*;
        let ops = [
            Push { dst: 8, word: 0 },
            TexelIndex(1),
            TexelAddress,
            TexelLoad,
            TexelMask { lane: 0, limit: 1 },
            TexelMask { lane: 1, limit: 1 },
            TexelMask { lane: 2, limit: 1 },
            TexelMask { lane: 3, limit: 1 },
            AlphaTest,
            Blend,
        ];
        let mut code = ops
            .iter()
            .enumerate()
            .flat_map(|(i, op)| op.encode(ops.get(i + 1).copied()).unwrap())
            .collect::<Vec<_>>();
        code.extend([0; PREFETCH_PADDING]);
        let check =
            |bytes: &[u8]| interpolation(bytes, 0, 0, false, false, &Schedule::default(), 1);
        assert_eq!(check(&code).unwrap(), (BUFFER_FETCH, ops.len()));
        // Reference v7 tuple: DTSEL_IMM.attribute_1 t0,r9 paired with
        // LEA_ATTR_IMM.auto t1,t,#0.x,attribute_index:0,@r4.
        assert_eq!(
            &code[32..48],
            &[
                0x4e, 0, 0, 0x90, 0x40, 0, 0x9f, 0x87, 0x8f, 0, 2, 0xc0, 0x88, 8, 0x80, 0x28,
            ]
        );
        // Both single-tuple clauses are fixed, including their dependency
        // masks. Corruptions are tested offline only.
        for bit in 32 * 8..64 * 8 {
            code[bit / 8] ^= 1 << (bit % 8);
            assert!(check(&code).is_err(), "bit {bit}");
            code[bit / 8] ^= 1 << (bit % 8);
        }
        // Previously accepted NOP + LEA_ATTR_IMM.auto r9. This issued an
        // invalid fragment instruction on the G31.
        code[37..41].copy_from_slice(&[0x18, 0xcb, 0x80, 0x83]);
        assert!(check(&code).is_err());
        // Remove both messages and their two matching announcements.
        // The original opcodes are still present in the ADD pipes.
        for at in [32, 48] {
            code[at - 1] &= 7;
            code[at + 14] &= 0x3f;
            code[at + 15] &= 0xf8;
        }
        assert!(check(&code).is_err());
    }

    #[test]
    fn eight_tuple_schedule_requires_a_valid_liveness_record_and_successor() {
        use g31_bifrost::isa::{Alu::*, GraphicsOp::*, schedule};
        let mut ops = vec![
            Arithmetic {
                dst: 0,
                op: FMul(0, 0)
            };
            8
        ];
        ops[0] = ArithmeticPush {
            dst: 0,
            op: FMul(0, 2),
            src: 2,
            word: 5,
        };
        ops.extend([Move { dst: 3, src: 0 }, AlphaTest, Blend]);
        let mut code = ops
            .iter()
            .enumerate()
            .flat_map(|(i, op)| op.encode(ops.get(i + 1).copied()).unwrap())
            .collect::<Vec<_>>();
        let meta = schedule::compact(code.as_chunks_mut::<16>().0, 3);
        assert_eq!((meta.groups, meta.saved_writes), (1, 7));
        code.truncate(code.len() - 16 * meta.saved_words());
        code.extend([0; PREFETCH_PADDING]);
        let audit = |bytes: &[u8], expected: &Schedule, pairs| {
            interpolation(bytes, 0, 0, false, false, expected, pairs)
        };
        assert_eq!(audit(&code, &meta, 3).unwrap(), (0, 11));
        assert!(audit(&code, &meta, 2).is_err());
        assert!(audit(&code, &Schedule::default(), 3).is_err());
        for field in 0..4 {
            let mut m = meta.clone();
            let f = match field {
                0 => &mut m.groups,
                1 => &mut m.saved_writes,
                2 => &mut m.saved_tuples,
                _ => &mut m.embedded,
            };
            *f += 1;
            assert!(audit(&code, &m, 3).is_err());
        }
        for at in [0, 14, 16, 32, 48, 64, 80, 110, 111] {
            let mut invalid = code.clone();
            invalid[at] ^= 0x40;
            assert!(audit(&invalid, &meta, 3).is_err(), "byte {at}");
        }
        for n in 1..=6 {
            let mut truncated = code[..n * 16].to_vec();
            truncated.extend([0; PREFETCH_PADDING]);
            assert!(audit(&truncated, &meta, 3).is_err());
        }
    }

    #[test]
    fn fragment_successors_must_match_the_next_header_or_end() {
        use g31_bifrost::isa::GraphicsOp::*;
        let mov = Move { dst: 3, src: 1 };
        let literal = Literal {
            dst: 1,
            bits: 0xff80_000f,
        };
        let mut code = mov.encode(Some(literal)).unwrap().to_vec();
        code.extend(literal.encode_extended(Some(mov)).unwrap());
        code.extend(mov.encode(Some(AlphaTest)).unwrap());
        code.extend(AlphaTest.encode(Some(Blend)).unwrap());
        code.extend(Blend.encode(None).unwrap());
        code.extend([0; PREFETCH_PADDING]);
        let audit = |code: &[u8]| interpolation(code, 0, 0, false, false, &Default::default(), 0);
        assert_eq!(audit(&code).unwrap(), (0, 5));
        // MOV before ATEST, MOV before EC0, ATEST and the terminal BLEND.
        // The payload between EC0 and MOV is never a clause header.
        for at in [63, 15, 79, 95] {
            for mask in [0x40, 0x80, 0x20, 0x10, 0x08] {
                code[at] ^= mask;
                assert!(audit(&code).is_err(), "byte {at}, mask {mask:#x}");
                code[at] ^= mask;
            }
        }
    }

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
        assert!(interpolation(fs, 3, 0, true, true, &Default::default(), 0).is_err());
        assert!(interpolation(fs, 3, 3, true, true, &Default::default(), 0).is_err());
        assert!(interpolation(fs, 3, 1, false, true, &Default::default(), 0).is_err());
        assert!(interpolation(fs, 2, 1, true, true, &Default::default(), 0).is_err());
        assert!(interpolation(fs, 3, 1, true, false, &Default::default(), 0).is_err());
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
        use g31_bifrost::isa::GraphicsOp::{AlphaTest, Blend, Sample2DAt};
        let mut fs = vec![0; 64 + PREFETCH_PADDING];
        fs[..16].copy_from_slice(&Sample2DAt(0).encode(Some(Sample2DAt(1))).unwrap());
        fs[16..32].copy_from_slice(&Sample2DAt(1).encode(Some(AlphaTest)).unwrap());
        fs[32..48].copy_from_slice(&AlphaTest.encode(Some(Blend)).unwrap());
        fs[48..64].copy_from_slice(&Blend.encode(None).unwrap());
        assert_eq!(
            interpolation(&fs, 0, 0, false, false, &Default::default(), 0).unwrap(),
            (3, 4)
        );
        // Change only the texture or sampler, LOD mode, staging base,
        // dependency mask, scoreboard slot or message type.
        for bit in [66 + 6, 66 + 10, 66 + 13, 101, 107, 115, 118] {
            let at = 16 + bit / 8;
            fs[at] ^= 1 << (bit % 8);
            assert!(
                interpolation(&fs, 0, 0, false, false, &Default::default(), 0).is_err(),
                "{bit}"
            );
            fs[at] ^= 1 << (bit % 8);
        }
    }

    #[test]
    fn embedded_words_are_never_descriptors_or_work_items() {
        use g31_bifrost::isa::GraphicsOp::*;
        let literal = Literal {
            dst: 4,
            bits: 0xff80_000f,
        };
        let pair = FmaLiterals {
            dst: 1,
            src: 2,
            mul: 0,
            add: 0xfeca_fe61,
        };
        let mut code = Vec::new();
        code.extend(literal.encode_extended(Some(pair)).unwrap());
        code.extend(pair.encode_extended(Some(Sample2D)).unwrap());
        code.extend(Sample2D.encode(Some(AlphaTest)).unwrap());
        code.extend(AlphaTest.encode(Some(Blend)).unwrap());
        code.extend(Blend.encode(None).unwrap());
        code.extend([0; PREFETCH_PADDING]);
        let check = |code: &[u8]| interpolation(code, 0, 0, false, false, &Default::default(), 0);
        assert_eq!(check(&code).unwrap(), (1, 5));
        // Reject detached EC0, bad FAU, invalid format 12, nonzero EC1,
        // a wrong successor type, and a TEX without its slot-zero wait.
        for (at, mask) in [
            (0, 64),
            (1, 16),
            (16, 1),
            (30, 128),
            (48, 16),
            (63, 16),
            (47, 8),
            (77, 8),
        ] {
            let mut bad = code.clone();
            bad[at] ^= mask;
            assert!(check(&bad).is_err(), "byte {at}");
        }
        let mut truncated = code[..64].to_vec();
        truncated.extend([0; PREFETCH_PADDING]);
        assert!(check(&truncated).is_err());
        // The regular VS/feedback stream stays on the single-quadword ISA.
        let mut vs = Vec::new();
        vs.extend(literal.encode_extended(Some(VaryingAddress(0))).unwrap());
        vs.extend(VaryingAddress(0).encode(Some(StoreVarying)).unwrap());
        vs.extend(StoreVarying.encode(None).unwrap());
        vs.extend([0; PREFETCH_PADDING]);
        assert!(outputs(&vs, 1, 0, false).is_err());
    }
}
