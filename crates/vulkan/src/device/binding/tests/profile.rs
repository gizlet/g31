//! CPU-only timing of a fixed allocation history. The test checks pool
//! capacity after every history and excludes construction of the device,
//! pool and layouts from the measured interval.
use super::*;
use std::time::Instant;

#[test]
#[ignore = "run the descriptor pool timing workload with --release and --nocapture"]
fn descriptor_pool_profile() {
    let mut host = Host::new(true, false);
    let schema = host
        .layout(
            &[bind(0, STORAGE, 1), bind(1, UBO, 1), bind(3, BLOCK, 256)],
            &[],
        )
        .unwrap();
    for count in [32, 128, 1024, 4096] {
        let sizes = [(STORAGE, count), (UBO, count), (BLOCK, count * 256)]
            .map(|(ty, n)| vk::DescriptorPoolSize::default().ty(ty).descriptor_count(n));
        let mut next = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
            .max_inline_uniform_block_bindings(count);
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count)
            .pool_sizes(&sizes)
            .flags(vk::DescriptorPoolCreateFlags::FREE_DESCRIPTOR_SET)
            .push_next(&mut next);
        // SAFETY: the pool, layouts and output slices are valid through
        // every call. No descriptor set is bound or submitted.
        unsafe {
            let pool = host.api.create_descriptor_pool(&info, None).unwrap();
            let schemas = vec![schema; count as usize];
            for chunk in [1usize, count as usize] {
                let mut sets = Vec::with_capacity(count as usize);
                let start = Instant::now();
                for input in schemas.chunks(chunk) {
                    sets.extend(host.sets(pool, input).unwrap());
                }
                let alloc = start.elapsed();
                assert_eq!(sets.len(), count as usize);
                assert!(sets.iter().all(|s| *s != SetHandle::null()));
                assert_eq!(
                    host.sets(pool, &[schema]).err(),
                    Some(vk::Result::ERROR_OUT_OF_POOL_MEMORY)
                );
                sets.reverse();
                let start = Instant::now();
                host.api.free_descriptor_sets(pool, &sets).unwrap();
                let free = start.elapsed();
                if count > 32 {
                    eprintln!(
                        "descriptor_pool count={count} chunk={chunk} alloc_ns={} free_ns={}",
                        alloc.as_nanos(),
                        free.as_nanos()
                    );
                }
            }
            // No allocation history may leave charges behind.
            assert_eq!(host.sets(pool, &schemas).unwrap().len(), count as usize);
            host.api
                .reset_descriptor_pool(pool, vk::DescriptorPoolResetFlags::empty())
                .unwrap();
            assert_eq!(host.sets(pool, &schemas).unwrap().len(), count as usize);
            host.api.destroy_descriptor_pool(pool, None);
        }
    }
}
