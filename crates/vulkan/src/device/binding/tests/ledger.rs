//! Allocation histories exercise all seven descriptor quotas. There is
//! intentionally no timing threshold in these correctness tests.
use super::*;

const FULL: vk::Result = vk::Result::ERROR_OUT_OF_POOL_MEMORY;

fn shuffle<T>(items: &mut [T], seed: &mut u32) {
    for n in (1..items.len()).rev() {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        items.swap(n, *seed as usize % (n + 1));
    }
}

#[test]
fn shuffled_reuse_and_reset_conserve_all_budgets() {
    let mut h = Host::new(true, false);
    let sampled = Ty::COMBINED_IMAGE_SAMPLER;
    let kinds = [
        h.layout(
            &[bind(0, STORAGE, 1), bind(3, UBO, 2), bind(4, BLOCK, 12)],
            &[],
        )
        .unwrap(),
        h.layout(
            &[
                bind(1, DYNAMIC_STORAGE, 1),
                bind(3, DYN, 2),
                bind(4, BLOCK, 4),
                bind(5, BLOCK, 12),
            ],
            &[],
        )
        .unwrap(),
        h.layout(
            &[
                bind(4, sampled, 1).stage_flags(Stage::FRAGMENT),
                bind(8, UBO, 1),
            ],
            &[],
        )
        .unwrap(),
        h.layout(&[bind(0, BLOCK, 32), bind(5, UBO, 1)], &[])
            .unwrap(),
    ];
    const GROUPS: u32 = 512;
    let counts = [
        (STORAGE, 1),
        (DYNAMIC_STORAGE, 1),
        (UBO, 4),
        (DYN, 2),
        (sampled, 1),
        (BLOCK, 60),
    ];
    let sizes = counts.map(|(ty, n)| {
        vk::DescriptorPoolSize::default()
            .ty(ty)
            .descriptor_count(n * GROUPS)
    });
    let mut ext = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
        .max_inline_uniform_block_bindings(4 * GROUPS);
    // A spare set remains even when all descriptor types are exhausted.
    let info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(4 * GROUPS + 1)
        .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
        .pool_sizes(&sizes)
        .push_next(&mut ext);
    let pool = unsafe { h.api.create_descriptor_pool(&info, None) }.unwrap();
    h.pools.push(pool);
    let schemas = kinds.repeat(GROUPS as usize);
    let mut live: Vec<_> = schemas
        .iter()
        .map(|&schema| (schema, h.sets(pool, &[schema]).unwrap()[0]))
        .collect();
    let mut seed = 0x3151_4dae;
    for n in [1, 512, 723, 2048, 91, 193] {
        for schema in kinds {
            assert_eq!(h.sets(pool, &[schema]), Err(FULL));
        }
        shuffle(&mut live, &mut seed);
        let dropped = live.split_off(live.len() - n);
        let victims: Vec<_> = dropped.iter().map(|item| item.1).collect();
        unsafe {
            h.api.free_descriptor_sets(pool, &victims).unwrap();
        }
        let mut demand: Vec<_> = dropped.into_iter().map(|item| item.0).collect();
        shuffle(&mut demand, &mut seed);
        demand.push(demand[0]);
        assert_eq!(h.sets(pool, &demand), Err(FULL));
        demand.pop();
        let replacements = h.sets(pool, &demand).unwrap();
        live.extend(demand.into_iter().zip(replacements));
        assert_eq!(live.len(), schemas.len());
    }
    unsafe {
        h.api
            .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
            .unwrap();
    }
    let all = h.sets(pool, &schemas).unwrap();
    assert_eq!(all.len(), schemas.len());
    unsafe {
        h.api.free_descriptor_sets(pool, &all).unwrap();
    }
    assert_eq!(h.sets(pool, &schemas).unwrap().len(), schemas.len());
}

#[test]
fn duplicate_foreign_and_unknown_frees_do_not_retire_a_valid_prefix() {
    let mut h = Host::new(true, false);
    let schema = h.layout(&[bind(0, BLOCK, 4)], &[]).unwrap();
    let p = h.pipeline(&[schema]).unwrap();
    let pool = h.pool(&[(BLOCK, 8)], Some(2), false).unwrap();
    let other = h.pool(&[(BLOCK, 4)], Some(1), false).unwrap();
    let foreign = h.sets(other, &[schema]).unwrap()[0];
    let sets = h.sets(pool, &[schema; 2]).unwrap();
    h.inline(sets[0], 0, 0, &[123; 4]);
    let previous = capture(sets[0], &p, 0, &[]).unwrap();
    for invalid in [sets[0], foreign, SetHandle::from_raw(u64::MAX)] {
        // This ICD rejects unknown numeric keys before looking up the set.
        let result = unsafe {
            h.api
                .free_descriptor_sets(pool, &[sets[0], SetHandle::null(), invalid])
        };
        assert_eq!(result, Err(INVALID));
        assert_eq!(bytes(&previous, 0, 0, 4).unwrap(), [123; 4]);
        assert_eq!(h.sets(pool, &[schema]), Err(FULL));
    }
    unsafe {
        h.api
            .free_descriptor_sets(pool, &[SetHandle::null(), sets[0], sets[1]])
            .unwrap();
    }
    assert!(bytes(&previous, 0, 0, 4).is_err());
    h.sets(pool, &[schema; 2]).unwrap();
}
