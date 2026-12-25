use super::*;
mod atomic;
mod scatter;
use std::sync::{
    Barrier,
    atomic::{AtomicUsize, Ordering},
};

const INDEXED: &[u8] = include_bytes!("../../../../compiler/tests/shaders/indexed-vk.spv");
const SCALAR: &[u8] = include_bytes!("../../../../compiler/tests/shaders/mad.spv");

fn words(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect()
}
fn key(b: &[u8]) -> Key {
    Key::compute(&words(b), c"main", &[]).unwrap()
}

fn host(enabled: bool) -> ash::Device {
    // SAFETY: the fixture loads the real SPIR-V compiler, never a GPU.
    unsafe {
        let api = g31_abi::resolve(g31_core::g31_get_api_v1, g31_abi::COMPUTE).unwrap();
        let mut l = Logical::new(queue::host_fixture(), &*(api.compute)(), false, false);
        l.cache_control = enabled;
        l.gpu_id = 0x7003;
        let d = vk::Device::new_handle(l, Allocator::default(), vk::SystemAllocationScope::DEVICE)
            .unwrap();
        ash::Device::load_with(
            |n| proc_addr(d, n.as_ptr()).map_or(ptr::null(), |s| s as *const c_void),
            d,
        )
    }
}
fn open(d: &ash::Device, bytes: &[u8]) -> vk::PipelineCache {
    unsafe {
        d.create_pipeline_cache(
            &vk::PipelineCacheCreateInfo::default().initial_data(bytes),
            None,
        )
        .unwrap()
    }
}
fn hit(
    d: &ash::Device,
    c: vk::PipelineCache,
    key: Key,
    require: bool,
) -> Result<(Arc<Executable>, bool)> {
    let flags = if require {
        vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
    } else {
        vk::PipelineCreateFlags::empty()
    };
    unsafe { obtain(d.handle().get()?, resolve(d.handle(), c)?, key, flags) }
}

#[test]
fn draw_parameters_are_checked_even_on_a_warm_cache_and_filtered_on_import() {
    let fixture = |enabled| {
        pipeline::creation::tests::fixture(true, true, |d, _| d.draw_parameters = enabled)
    };
    let fs = words(include_bytes!(
        "../../../../compiler/tests/shaders/vulkan.frag.spv"
    ));
    let normal = words(include_bytes!(
        "../../../../compiler/tests/shaders/vulkan.vert.spv"
    ));
    let vs = words(include_bytes!(
        "../../../../compiler/tests/shaders/draw/params-vulkan1.3-opt.spv"
    ));
    let plain = Key::graphics(&normal, c"main", &fs, c"main").unwrap();
    let draw = Key::graphics(&vs, c"main", &fs, c"main").unwrap();
    let enabled = fixture(true);
    let cache = open(&enabled, &[]);
    let (program, cached) = hit(&enabled, cache, draw.clone(), false).unwrap();
    assert!(!cached && matches!(program.profile, Profile::DrawParameters));
    let (same, cached) = hit(&enabled, cache, draw.clone(), true).unwrap();
    assert!(cached && Arc::ptr_eq(&program, &same));
    let (basic, _) = hit(&enabled, cache, plain.clone(), false).unwrap();
    assert!(matches!(basic.profile, Profile::Standard));
    // Neither the fragment stage nor compute accepts DrawParameters.
    for bad in [
        Key::graphics(&normal, c"main", &vs, c"main").unwrap(),
        Key::compute(&vs, c"main", &[]).unwrap(),
    ] {
        assert!(matches!(hit(&enabled, cache, bad, false), Err(UNSUPPORTED)));
    }
    // SAFETY: use independent logical devices with real compiler tables
    // and the same hardware identity. No device is submitted to here.
    unsafe {
        let data = enabled.get_pipeline_cache_data(cache).unwrap();
        enabled.destroy_pipeline_cache(cache, None);
        enabled.destroy_device(None);
        for allow in [false, true] {
            let target = fixture(allow);
            let imported = open(&target, &data);
            assert!(hit(&target, imported, plain.clone(), true).unwrap().1);
            let found = hit(&target, imported, draw.clone(), true);
            if allow {
                let (program, cached) = found.unwrap();
                assert!(cached && matches!(program.profile, Profile::DrawParameters));
            } else {
                assert!(matches!(found, Err(UNSUPPORTED)));
                let retained = target.get_pipeline_cache_data(imported).unwrap();
                let keys = blob::parse(0, 0, &retained).unwrap();
                assert!(keys.len() == 1 && keys[0] == plain);
            }
            target.destroy_pipeline_cache(imported, None);
            target.destroy_device(None);
        }
    }
}

#[test]
fn complete_partial_and_corrupt_cache_data_are_bounded_and_revalidated() {
    let d = host(true);
    unsafe {
        let cache = open(&d, &[]);
        let header = d.get_pipeline_cache_data(cache).unwrap();
        assert_eq!(header.len(), 32);
        assert_eq!(words(&header[..16]), [32, 1, 0x13b5, 0x7003]);
        assert_eq!(&header[16..], &uuid(0x7003, 0));
        let a = key(INDEXED);
        let b = key(SCALAR);
        assert_eq!(
            hit(&d, cache, a.clone(), true).err(),
            Some(vk::Result::PIPELINE_COMPILE_REQUIRED)
        );
        assert!(!hit(&d, cache, a.clone(), false).unwrap().1);
        assert!(!hit(&d, cache, b.clone(), false).unwrap().1);
        let data = d.get_pipeline_cache_data(cache).unwrap();
        assert_eq!(data.len(), 68 + a.bytes() + b.bytes());
        for len in 0..=data.len() + 1 {
            let mut size = len;
            let mut buf = vec![0x55; len + 2];
            let result = (d.fp_v1_0().get_pipeline_cache_data)(
                d.handle(),
                cache,
                &mut size,
                buf.as_mut_ptr().add(1).cast(),
            );
            assert_eq!(
                result,
                if len >= data.len() {
                    vk::Result::SUCCESS
                } else {
                    vk::Result::INCOMPLETE
                }
            );
            assert_eq!(buf[0], 0x55);
            assert!(size <= len && buf[size + 1..].iter().all(|b| *b == 0x55));
            if len < 32 {
                assert_eq!(size, 0);
            } else {
                let keys = blob::parse(0x7003, 0, &buf[1..1 + size]).unwrap();
                assert_eq!(
                    keys.len(),
                    if len >= data.len() {
                        2
                    } else {
                        usize::from(len >= 68 + a.bytes().min(b.bytes()))
                    }
                );
            }
        }
        let replay = open(&d, &data);
        assert_eq!(d.get_pipeline_cache_data(replay).unwrap(), data);
        for k in [a, b] {
            assert!(hit(&d, replay, k, true).unwrap().1)
        }
        assert!(blob::parse(0x7004, 0, &data).is_none());
        assert!(blob::parse(0x7003, 1, &data).is_none());
        for i in 0..data.len() {
            let mut changed = data.clone();
            changed[i] ^= 1;
            assert!(blob::parse(0x7003, 0, &changed).is_none());
            if i != 32 {
                assert!(blob::parse(0x7003, 0, &data[..i]).is_none());
            }
        }
        let mut malformed = data.clone();
        for (at, wrong) in [(32, 129u32), (37, u32::MAX), (41, 0)] {
            malformed.copy_from_slice(&data);
            malformed[at..at + 4].copy_from_slice(&wrong.to_le_bytes());
            let (body, digest) = malformed.split_at_mut(data.len() - 32);
            digest.copy_from_slice(&Sha256::digest(body));
            assert!(blob::parse(0x7003, 0, &malformed).is_none());
        }
        // A matching digest cannot authorize invalid SPIR-V.
        malformed.copy_from_slice(&data);
        malformed[41 + 20..41 + 24].fill(0);
        let (body, digest) = malformed.split_at_mut(data.len() - 32);
        digest.copy_from_slice(&Sha256::digest(body));
        assert!(blob::parse(0x7003, 0, &malformed).is_some());
        let invalid = open(&d, &malformed);
        assert_eq!(d.get_pipeline_cache_data(invalid).unwrap(), header);
        for c in [invalid, cache, replay] {
            d.destroy_pipeline_cache(c, None)
        }
        d.destroy_device(None);
    }
}

#[test]
fn merges_pin_programs_and_reject_foreign_sources_before_mutation() {
    let d = host(true);
    let other = host(false);
    unsafe {
        let a = open(&d, &[]);
        let target = open(&d, &[]);
        let foreign = open(&other, &[]);
        let sync = vk::PipelineCacheCreateInfo::default()
            .flags(vk::PipelineCacheCreateFlags::EXTERNALLY_SYNCHRONIZED);
        assert_eq!(
            other.create_pipeline_cache(&sync, None).err(),
            Some(UNSUPPORTED)
        );
        let external = d.create_pipeline_cache(&sync, None).unwrap();
        let k = key(INDEXED);
        let (program, _) = hit(&d, a, k.clone(), false).unwrap();
        let weak = Arc::downgrade(&program);
        drop(program);
        assert!(d.merge_pipeline_caches(target, &[a, foreign]).is_err());
        assert!(d.merge_pipeline_caches(target, &[target]).is_err());
        assert!(d.get_pipeline_cache_data(foreign).is_err());
        assert_eq!(d.get_pipeline_cache_data(target).unwrap().len(), 32);
        d.merge_pipeline_caches(target, &[a, external]).unwrap();
        d.merge_pipeline_caches(target, &[a]).unwrap();
        d.destroy_pipeline_cache(a, None);
        let (same, cache_hit) = hit(&d, target, k, true).unwrap();
        assert!(cache_hit && Arc::ptr_eq(&same, &weak.upgrade().unwrap()));
        d.destroy_pipeline_cache(target, None);
        assert!(weak.upgrade().is_some());
        drop(same);
        assert!(weak.upgrade().is_none());
        d.destroy_pipeline_cache(external, None);
        other.destroy_pipeline_cache(foreign, None);
        other.destroy_device(None);
        d.destroy_device(None);
    }
}

fn fake() -> Arc<Executable> {
    unsafe extern "C" fn release(_: Token) {}
    Arc::new(Executable {
        profile: Profile::Standard,
        raw: ptr::dangling_mut(),
        destroy: release,
    })
}
#[test]
fn keys_distinguish_stages_names_specializations_and_enforce_the_lru_budget() {
    let words = words(INDEXED);
    let k = |v| Key::compute(&words, c"main", &[[7, v]]).unwrap();
    let store = Store::default();
    let compile = |k| store.lookup(k, false, || Ok(fake())).unwrap();
    let first = compile(k(0)).0;
    let second = Arc::downgrade(&compile(k(1)).0);
    for n in 2..CAPACITY {
        compile(k(n as u32));
    }
    assert!(compile(k(0)).1);
    compile(k(1000));
    assert!(second.upgrade().is_none());
    assert!(Arc::ptr_eq(&first, &compile(k(0)).0));
    assert!(k(2) != Key::compute(&words, c"other", &[[7, 2]]).unwrap());
    assert!(k(2) != Key::graphics(&words, c"main", &words, c"main").unwrap());
    assert!(Key::compute(&words, c"main", &[[4, 7], [4, 8]]).is_err());
    assert!(
        Key::compute(&words, c"main", &[[4, 7], [2, 8]]).unwrap()
            == Key::compute(&words, c"main", &[[2, 8], [4, 7]]).unwrap()
    );
    let mut large = vec![0x07230203; 32768];
    for i in 0..40 {
        large[1] = i;
        compile(Key::graphics(&large, c"a", &large, c"b").unwrap());
    }
    let ready = store.0.lock().unwrap();
    assert!(ready.bytes <= LIMIT && ready.ready.len() < 40);
}

#[test]
fn prewarmed_inputs_cannot_bypass_device_enablement() {
    let d = host(true);
    let src = words(include_bytes!(
        "../../../../compiler/tests/shaders/local-size-id.spv"
    ));
    let k = Key::compute(&src, c"main", &[[5, 13]]).unwrap();
    let mut input = Entries::default();
    input.insert(k.clone(), fake()).unwrap();
    let serialized = input.write(0x7003, 0, blob::MAX).unwrap();
    let c = open(&d, &serialized);
    assert_eq!(hit(&d, c, k.clone(), false).err(), Some(UNSUPPORTED));
    assert_eq!(hit(&d, c, k, true).err(), Some(UNSUPPORTED));
    unsafe {
        assert_eq!(d.get_pipeline_cache_data(c).unwrap().len(), blob::HEADER);
        d.destroy_pipeline_cache(c, None);
        d.destroy_device(None);
    }
}

#[test]
fn memory_model_is_checked_for_each_stage_and_survives_cache_round_trips() {
    macro_rules! spv {
        ($module:literal) => {
            include_bytes!(concat!(
                "../../../../compiler/tests/shaders/",
                $module,
                ".spv"
            ))
        };
    }
    // SAFETY: the real core's immutable compiler tables outlive every program.
    let compiler = unsafe {
        let api = g31_abi::resolve(
            g31_core::g31_get_api_v1,
            g31_abi::VISIBILITY_FEATURES | g31_abi::GRAPHICS_TABLE_FEATURES,
        )
        .unwrap();
        Compiler {
            compute: &*(api.compute)(),
            layout: api.compute_layout(),
            atomic: api.compute_atomic(),
            scatter: api.compute_scatter(),
            vector: api.compute_vector(),
            dots: api.compute_dot(),
            workgroup: None,
            arithmetic: arithmetic::Enabled::default(),
            graphics: Some(&*(api.graphics)()),
            draw: None,
            address: api.compute_address(),
            ballots: api.compute_ballot(),
            ballot_mask: g31_abi::BALLOT_MAINTENANCE4,
            subgroups: api.compute_subgroup(),
            memory_model: api.compute_visibility(),
            device_scope: false,
            maintenance4: true,
        }
    };
    let disabled = Compiler {
        memory_model: None,
        ..compiler
    };
    let without_address = Compiler {
        address: None,
        ..compiler
    };
    let vertex = words(spv!("vmm-vulkan.vert"));
    let fragment = words(spv!("vmm-vulkan.frag"));
    let graphics = |v: &[u32], f: &[u32]| Key::graphics(v, c"main", f, c"main").unwrap();
    let standard = [
        key(spv!("vmm-indexed")),
        key(spv!("vmm-uniform")),
        key(spv!("vmm-mad")),
        graphics(&vertex, &fragment),
        graphics(&words(spv!("vulkan.vert")), &fragment),
        graphics(&vertex, &words(spv!("vulkan.frag"))),
        graphics(
            &words(spv!("vmm-sampled.vert")),
            &words(spv!("vmm-sampled.frag")),
        ),
    ];
    // Declaring DeviceScope requires enablement even if the entry
    // contains no atomic. Check the vertex and fragment stages in isolation.
    let scoped = |mut w: Vec<u32>| {
        w.splice(5..5, [2 << 16 | 17, 5346]);
        w
    };
    let full = Compiler {
        device_scope: true,
        ..compiler
    };
    for k in [
        Key::compute(&scoped(words(spv!("vmm-mad"))), c"main", &[]).unwrap(),
        graphics(&scoped(vertex.clone()), &fragment),
        graphics(&vertex, &scoped(fragment.clone())),
    ] {
        assert!(!k.supported(compiler) && k.supported(full));
        assert!(matches!(k.build(full).unwrap().profile, Profile::Standard));
    }
    let subgroup = key(spv!("subgroup-vmm"));
    let without_basic = Compiler {
        subgroups: None,
        ..compiler
    };
    assert!(!subgroup.supported(disabled) && !subgroup.supported(without_basic));
    assert!(subgroup.supported(compiler));
    assert!(matches!(
        subgroup.build(compiler).unwrap().profile,
        Profile::Subgroup(_)
    ));
    let mut scoped_entries = Entries::default();
    scoped_entries.insert(subgroup.clone(), fake()).unwrap();
    let blob = scoped_entries.write(0x7003, 0, blob::MAX).unwrap();
    let parsed = blob::parse(0x7003, 0, &blob).unwrap();
    assert_eq!(parsed.len(), 1);
    assert!(
        parsed[0] == subgroup
            && !parsed[0].supported(disabled)
            && !parsed[0].supported(without_basic)
    );
    let physical = [
        key(spv!("address-vmm-publish")),
        key(spv!("address-vmm-direct")),
        key(spv!("address-vmm-indirect")),
    ];
    let mut entries = Entries::default();
    for k in standard.iter().chain(&physical) {
        assert!(!k.supported(disabled) && k.supported(compiler));
        let program = k.build(compiler).unwrap();
        assert_eq!(k.supported(without_address), standard.contains(k));
        assert!(
            matches!(program.profile, Profile::Standard) && standard.contains(k)
                || matches!(program.profile, Profile::Address(_)) && physical.contains(k)
        );
        entries.insert(k.clone(), program).unwrap();
    }
    let bytes = entries.write(0x7003, 0, blob::MAX).unwrap();
    let parsed = blob::parse(0x7003, 0, &bytes).unwrap();
    assert_eq!(parsed.len(), standard.len() + physical.len());
    for k in parsed {
        assert!(!k.supported(disabled) && k.supported(compiler));
        assert!(standard.contains(&k) || physical.contains(&k));
        assert_eq!(k.supported(without_address), standard.contains(&k));
    }
}

#[test]
fn a_shared_build_never_blocks_a_probe_or_an_independent_key() {
    let s = Store::default();
    let count = AtomicUsize::new(0);
    let start = Barrier::new(2);
    let go = Barrier::new(2);
    std::thread::scope(|scope| {
        let first = scope.spawn(|| {
            s.lookup(key(INDEXED), false, || {
                count.fetch_add(1, Ordering::SeqCst);
                start.wait();
                go.wait();
                Ok(fake())
            })
            .unwrap()
            .0
        });
        start.wait();
        assert_eq!(
            s.lookup(key(INDEXED), true, || panic!()).err(),
            Some(vk::Result::PIPELINE_COMPILE_REQUIRED)
        );
        assert!(s.lookup(key(SCALAR), false, || Ok(fake())).is_ok());
        let others: Vec<_> = (0..16)
            .map(|_| {
                scope.spawn(|| {
                    s.lookup(key(INDEXED), false, || {
                        count.fetch_add(1, Ordering::SeqCst);
                        Ok(fake())
                    })
                    .unwrap()
                    .0
                })
            })
            .collect();
        go.wait();
        let compiled = first.join().unwrap();
        for t in others {
            assert!(Arc::ptr_eq(&compiled, &t.join().unwrap()))
        }
        assert_eq!(count.load(Ordering::SeqCst), 1);
    });
    let retry = Store::default();
    assert_eq!(
        retry.lookup(key(SCALAR), false, || Err(INVALID)).err(),
        Some(INVALID)
    );
    assert!(retry.lookup(key(SCALAR), false, || Ok(fake())).is_ok());
}

#[test]
fn signed_i32_specializations_round_trip_without_losing_the_sign_or_low_bits() {
    let code = words(include_bytes!(
        "../../../../compiler/tests/shaders/signed-vk.spv"
    ));
    let bits = [
        0u32,
        1,
        3,
        (-7_i32) as u32,
        0x0100_0000,
        0x0100_0001,
        0x8000_0000,
        0xff00_0001,
        0x7f80_0001,
        u32::MAX,
    ];
    // SAFETY: the test owns the compiler inputs, cache handles and outputs.
    unsafe {
        let d = host(true);
        let cache = open(&d, &[]);
        let mut tokens = Vec::new();
        for value in bits {
            let mut table = [vk::SpecializationMapEntry::default()
                .constant_id(3)
                .offset(1)
                .size(4)];
            let mut bytes = [0xcc; 7];
            bytes[1..5].copy_from_slice(&value.to_ne_bytes());
            let input = vk::SpecializationInfo::default()
                .map_entries(&table)
                .data(&bytes);
            let selected = pipeline::specializations::collect(&code, &input).unwrap();
            assert_eq!(selected, [[3, value]]);
            let k = Key::compute(&code, c"main", &selected).unwrap();
            bytes.fill(0);
            table.fill(vk::SpecializationMapEntry::default());
            assert!(matches!(
                hit(&d, cache, k.clone(), true),
                Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
            ));
            let (program, cached) = hit(&d, cache, k.clone(), false).unwrap();
            assert!(!cached && matches!(program.profile, Profile::Standard));
            assert!(tokens.iter().all(|old| !Arc::ptr_eq(old, &program)));
            let (warm, cached) = hit(&d, cache, k, true).unwrap();
            assert!(cached && Arc::ptr_eq(&warm, &program));
            tokens.push(program);
        }
        drop(tokens);
        let data = d.get_pipeline_cache_data(cache).unwrap();
        d.destroy_pipeline_cache(cache, None);
        d.destroy_device(None);
        let restored = host(true);
        let cache = open(&restored, &data);
        for value in bits {
            let k = Key::compute(&code, c"main", &[[3, value]]).unwrap();
            let (program, cached) = hit(&restored, cache, k, true).unwrap();
            assert!(cached && matches!(program.profile, Profile::Standard));
            let ops = restored.handle().get().unwrap().uniform_ops.unwrap();
            let mut inputs = g31_abi::Uniforms::default();
            assert!((ops.uniforms)(program.raw, &mut inputs));
            assert_eq!(inputs.count, 1);
            assert_eq!(
                inputs.words[0],
                g31_abi::UniformWord {
                    set: 0,
                    binding: 3,
                    offset: 16
                }
            );
            let (mut set, mut binding, mut push) = (9, 9, 9);
            assert!((ops.base.reflect)(
                program.raw,
                &mut set,
                &mut binding,
                &mut push
            ));
            assert_eq!((set, binding, push), (0, 0, 4));
        }
        let missing = Key::compute(&code, c"main", &[[3, 0x8000_0001]]).unwrap();
        assert!(matches!(
            hit(&restored, cache, missing, true),
            Err(vk::Result::PIPELINE_COMPILE_REQUIRED)
        ));
        restored.destroy_pipeline_cache(cache, None);
        restored.destroy_device(None);
    }
}

#[test]
fn vector_cache_rechecks_its_own_table_and_workgroup_limits() {
    let d = pipeline::creation::tests::fixture(true, true, |_, _| {});
    let c = open(&d, &[]);
    // SAFETY: immutable core tables and cache live until the test releases them.
    unsafe {
        let compiler = Compiler::from_device(d.handle().get().unwrap());
        let (program, cached) = hit(
            &d,
            c,
            key(include_bytes!(
                "../../../../compiler/tests/shaders/vector/exchange.spv"
            )),
            false,
        )
        .unwrap();
        assert!(!cached);
        let Profile::Vector(info, table) = program.profile else {
            panic!("wrong compute profile")
        };
        let earlier = Compiler {
            vector: None,
            ..compiler
        };
        assert!(matches!(earlier.check(program.profile), Err(UNSUPPORTED)));
        for bad in [
            g31_abi::VectorInfo {
                local: [8, 9],
                ..info
            },
            g31_abi::VectorInfo {
                image: [8, 0],
                ..info
            },
            g31_abi::VectorInfo { flags: 8, ..info },
            g31_abi::VectorInfo {
                shared_bytes: 1025,
                ..info
            },
        ] {
            assert!(matches!(
                compiler.check(Profile::Vector(bad, table)),
                Err(INVALID)
            ));
        }
        let blob = d.get_pipeline_cache_data(c).unwrap();
        let copy = open(&d, &blob);
        assert!(
            hit(
                &d,
                copy,
                key(include_bytes!(
                    "../../../../compiler/tests/shaders/vector/exchange.spv"
                )),
                true
            )
            .unwrap()
            .1
        );
        d.destroy_pipeline_cache(copy, None);
        d.destroy_pipeline_cache(c, None);
        d.destroy_device(None);
    }
}
