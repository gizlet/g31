//! Filter application-wide specialization tables before forming cache keys.
//! Accept up to 4096 map entries for reuse across shaders. The core ABI
//! limits each compiled stage to 62 selected scalar values.
use super::*;

const MAX_ENTRIES: u32 = 4096;
const MAX_VALUES: usize = 62;

/// # Safety
/// A non-null specialization pointer and its nonempty map and data ranges
/// must be readable for this call. Data offsets can be unaligned.
pub(in crate::device) unsafe fn collect(
    words: &[u32],
    spec: *const vk::SpecializationInfo<'_>,
) -> Result<Vec<[u32; 2]>> {
    if spec.is_null() {
        return Ok(Vec::new());
    }
    // SAFETY: the caller owns the specialization info and its backing arrays.
    let spec = &unsafe { items(spec, 1)? }[0];
    if spec.map_entry_count > MAX_ENTRIES {
        return Err(UNSUPPORTED);
    }
    if spec.data_size > isize::MAX as usize || spec.data_size != 0 && spec.p_data.is_null() {
        return Err(INVALID);
    }
    let entries = unsafe { items(spec.p_map_entries, spec.map_entry_count)? };
    if entries.is_empty() {
        return Ok(Vec::new());
    }

    // Validate every range and ID, even when the shader never uses it.
    // VkSpecializationInfo VUIDs 00773, 00774 and 04911.
    let mut order = Vec::new();
    order.try_reserve_exact(entries.len()).map_err(|_| OOM)?;
    for (index, e) in entries.iter().enumerate() {
        let offset = e.offset as usize;
        if offset >= spec.data_size || e.size > spec.data_size - offset {
            return Err(INVALID);
        }
        order.push((index as u32, false));
    }
    let id = |&(index, _): &(u32, bool)| entries[index as usize].constant_id;
    order.sort_unstable_by_key(id);
    if order.windows(2).any(|pair| id(&pair[0]) == id(&pair[1])) {
        return Err(INVALID);
    }

    // The supported frontends use direct OpDecorate SpecId. Multiple
    // constants can share one SpecId (notably LocalSizeId and WorkgroupSize).
    // Scan once with binary searches, without allocating by SPIR-V ID.
    if !(5..=65536).contains(&words.len()) || words[0] != 0x0723_0203 {
        return Err(INVALID);
    }
    let mut code = &words[5..];
    let mut count = 0;
    while let Some(&word) = code.first() {
        let n = (word >> 16) as usize;
        let operands = code.get(1..n).ok_or(INVALID)?;
        if let (71, [_, 1, key]) = (word as u16, operands)
            && let Ok(at) = order.binary_search_by_key(key, id)
            && !order[at].1
        {
            if entries[order[at].0 as usize].size != 4 {
                return Err(INVALID);
            }
            count += 1;
            if count > MAX_VALUES {
                return Err(UNSUPPORTED);
            }
            order[at].1 = true;
        }
        code = &code[n..];
    }

    let mut values = Vec::new();
    values.try_reserve_exact(count).map_err(|_| OOM)?;
    for (index, used) in order {
        if used {
            let e = entries[index as usize];
            // SAFETY: each selected entry spans four bytes in the live data
            // range. Do not read unselected entries or padding in that range.
            let value = unsafe {
                spec.p_data
                    .cast::<u8>()
                    .add(e.offset as usize)
                    .cast::<u32>()
                    .read_unaligned()
            };
            values.push([e.constant_id, value]);
        }
    }
    Ok(values)
}

/// Replace the defaults of a module's specialization constants with `values`,
/// which come from `collect`.
pub(in crate::device) fn apply(words: &mut [u32], values: &[[u32; 2]]) -> Result<()> {
    if values.is_empty() {
        return Ok(());
    }
    // Every decoration comes before the constants.
    let mut given = std::collections::HashMap::new();
    let mut code = words.get_mut(5..).ok_or(INVALID)?;
    while let Some(&head) = code.first() {
        let (op, n) = (head & 0xffff, (head >> 16) as usize);
        if n == 0 || n > code.len() {
            return Err(INVALID);
        }
        let (instruction, rest) = code.split_at_mut(n);
        code = rest;
        match (op, instruction) {
            // OpDecorate SpecId
            (71, [_, id, 1, key]) => {
                if let Ok(at) = values.binary_search_by_key(key, |v| v[0]) {
                    given.insert(*id, values[at][1]);
                }
            }
            // OpSpecConstantTrue and OpSpecConstantFalse
            (48 | 49, [head, _, id]) => {
                if let Some(&value) = given.get(id) {
                    *head = (*head & !0xffff) | if value != 0 { 48 } else { 49 };
                }
            }
            // OpSpecConstant of 32 bits, since `collect` takes no others.
            (50, [_, _, id, literal]) => {
                if let Some(&value) = given.get(id) {
                    *literal = value;
                }
            }
            (50, [_, _, id, ..]) if given.contains_key(id) => return Err(INVALID),
            // OpFunction. The constants are complete.
            (54, _) => break,
            _ => {}
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use creation::tests::{ballot_host, layout, shader};
    use vk::{PipelineCreateFlags as Flags, SpecializationMapEntry as Entry};

    const FIXED: &[u8] =
        include_bytes!("../../../../compiler/tests/shaders/ballot/fixed-vulkan1.2-opt.spv");
    const STATIC: &[u8] =
        include_bytes!("../../../../compiler/tests/shaders/ballot/static-spec-vulkan1.2-opt.spv");
    const LOCAL: &[u8] =
        include_bytes!("../../../../compiler/tests/shaders/ballot/specialized-vulkan1.3-raw.spv");

    fn entry(key: u32, offset: u32, size: usize) -> Entry {
        Entry::default().constant_id(key).offset(offset).size(size)
    }

    #[test]
    fn reusable_map_hits_the_same_real_pipeline_keys() {
        let d = ballot_host(g31_abi::BALLOT_DYNAMIC | g31_abi::BALLOT_MAINTENANCE4);
        let mut data = [0x55; 17];
        data[1..5].copy_from_slice(&7u32.to_ne_bytes());
        data[5..9].copy_from_slice(&2u32.to_ne_bytes());
        // A shared map can include unused 8-bit or 64-bit entries, and can
        // be much larger than the set of values consumed by any one stage.
        let mut shared: Vec<_> = (100..300).rev().map(|k| entry(k, 9, 8)).collect();
        let local = entry(5, 1, 4);
        let lane = entry(29, 5, 4);
        shared.extend([lane, entry(u32::MAX, 0, 1), local]);
        // SAFETY: the fixture has a real compiler but no render device.
        // All borrowed map, data and feedback storage is live during create.
        unsafe {
            let layout = layout(&d, false, 8);
            let cache = d
                .create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
                .unwrap();
            for (bytes, selected) in [(STATIC, Some(lane)), (LOCAL, Some(local)), (FIXED, None)] {
                let module = shader(&d, bytes);
                let build =
                    |entries: &[Entry], bytes: &[u8], cached: bool| -> Result<vk::Pipeline> {
                        let spec = vk::SpecializationInfo::default()
                            .map_entries(entries)
                            .data(bytes);
                        let mut stage = vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(module)
                            .name(c"main");
                        if !entries.is_empty() {
                            stage = stage.specialization_info(&spec);
                        }
                        let mut info = vk::ComputePipelineCreateInfo::default()
                            .stage(stage)
                            .layout(layout);
                        if cached {
                            info.flags = Flags::FAIL_ON_PIPELINE_COMPILE_REQUIRED;
                        }
                        d.create_compute_pipelines(cache, &[info], None)
                            .map(|handles| handles[0])
                            .map_err(|(handles, error)| {
                                assert_eq!(handles, [vk::Pipeline::null()]);
                                error
                            })
                    };
                let first = build(selected.as_slice(), &data, false).unwrap();
                let reused = build(&shared, &data, true).unwrap();
                let Pipeline::Compute(a) = first.get().unwrap() else {
                    panic!()
                };
                let Pipeline::Compute(b) = reused.get().unwrap() else {
                    panic!()
                };
                assert!(Arc::ptr_eq(&a.program, &b.program));
                assert_eq!(a.local_x, if bytes == LOCAL { 7 } else { 8 });
                if let Some(used) = selected {
                    let mut changed = data;
                    changed[used.offset as usize..used.offset as usize + 4]
                        .copy_from_slice(&1u32.to_ne_bytes());
                    assert_eq!(
                        build(&shared, &changed, true),
                        Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
                    );
                    assert_eq!(build(&[used.size(2)], &data, false), Err(INVALID));
                }
                for wrong in [
                    [entry(55, 0, 1), entry(55, 8, 8)],
                    [entry(55, 17, 0), entry(56, 0, 1)],
                    [entry(55, 16, 2), entry(56, 0, 1)],
                    [entry(55, 1, usize::MAX), entry(56, 0, 1)],
                ] {
                    assert_eq!(build(&wrong, &data, true), Err(INVALID));
                }
                d.destroy_pipeline(first, None);
                d.destroy_pipeline(reused, None);
                d.destroy_shader_module(module, None);
            }
            d.destroy_pipeline_cache(cache, None);
            d.destroy_pipeline_layout(layout, None);
            d.destroy_device(None);
        }
    }

    #[test]
    fn given_values_replace_the_defaults_of_a_module() {
        let decorate = |id, key| [4 << 16 | 71, id, 1, key];
        let mut words = vec![0x0723_0203, 0x1_0000, 0, 64, 0];
        for (id, key) in [(10, 3), (11, 1), (12, 2), (13, 9), (14, 1)] {
            words.extend(decorate(id, key));
        }
        let start = words.len();
        words.extend([4 << 16 | 50, 5, 10, 100]);
        words.extend([3 << 16 | 48, 6, 11]);
        words.extend([3 << 16 | 49, 6, 12]);
        words.extend([4 << 16 | 50, 5, 13, 400]);
        // An ordinary constant, and a second one with the first key.
        words.extend([4 << 16 | 43, 5, 15, 500]);
        words.extend([4 << 16 | 50, 5, 14, 600]);
        // OpFunction ends the constants.
        words.extend([5 << 16 | 54, 2, 1, 0, 3]);
        words.extend([4 << 16 | 50, 5, 10, 700]);
        let original = words.clone();
        apply(&mut words, &[]).unwrap();
        assert_eq!(words, original);
        apply(&mut words, &[[1, 0], [2, 1], [3, 7]]).unwrap();
        let mut expected = original.clone();
        expected[start + 3] = 7;
        expected[start + 4] = 3 << 16 | 49;
        expected[start + 7] = 3 << 16 | 48;
        expected[start + 21] = 0;
        assert_eq!(words, expected);
        // Different values must lead to different programs.
        assert_ne!(words, original);

        words = original[..start].to_vec();
        words.extend([5 << 16 | 50, 5, 10, 1, 2]);
        assert_eq!(apply(&mut words, &[[3, 7]]), Err(INVALID));
        words.push(0);
        assert_eq!(apply(&mut words, &[[4, 7]]), Err(INVALID));
    }

    #[test]
    fn bounded_stage_filter_deduplicates_declarations_and_rejects_bad_ranges() {
        let mut words = vec![0x0723_0203, 0x10600, 0, 128, 0];
        let entries: Vec<_> = (0..=MAX_ENTRIES).rev().map(|k| entry(k, 1, 4)).collect();
        let mut data = [0; 5];
        data[1..].copy_from_slice(&13u32.to_ne_bytes());
        let all = vk::SpecializationInfo::default()
            .map_entries(&entries)
            .data(&data);
        let bounded = all.map_entries(&entries[1..]);
        // SAFETY: arrays are live. Null storage in the rejected calls is
        // detected before a slice is constructed or any byte is read.
        unsafe {
            assert_eq!(collect(&words, &all), Err(UNSUPPORTED));
            assert!(collect(&words, &bounded).unwrap().is_empty());
            let mut invalid = bounded;
            invalid.p_data = ptr::null();
            assert_eq!(collect(&words, &invalid), Err(INVALID));
            invalid = bounded;
            invalid.p_map_entries = ptr::null();
            assert_eq!(collect(&words, &invalid), Err(INVALID));

            // This scan is independent of the full compiler grammar.
            for id in 1..=MAX_VALUES as u32 {
                words.extend([4 << 16 | 71, id, 1, id]);
            }
            words.extend([4 << 16 | 71, 126, 1, 1]);
            let expected: Vec<_> = (1..=MAX_VALUES as u32).map(|key| [key, 13]).collect();
            assert_eq!(collect(&words, &bounded).unwrap(), expected);
            words.extend([4 << 16 | 71, 127, 1, 63]);
            assert_eq!(collect(&words, &bounded), Err(UNSUPPORTED));
            words[5] = 0;
            assert_eq!(collect(&words, &bounded), Err(INVALID));
            words[5] = u32::MAX;
            assert_eq!(collect(&words, &bounded), Err(INVALID));
        }
    }
}
