//! Use the production shader and JM encoder, without a render fd.
use super::*;
use crate::{Status, submit::faults};

fn info() -> DeviceInfo {
    let mut info = faults::fixture().info().clone();
    info.max_threads = 512;
    info.shader_present = 0b1001;
    info.thread_tls_alloc = 128;
    info
}

fn limits() -> Limits {
    Limits::query(&info(), |id| {
        Ok(match id {
            13 => (4 << 24) | 16384,
            15 | 16 => 256,
            _ => unreachable!(),
        })
    })
    .unwrap()
}

#[test]
fn query_distinguishes_absent_properties_from_hardware_default_registers() {
    let device = info();
    for missing in [13, 15, 16] {
        assert!(
            Limits::query(&device, |id| if id == missing {
                Err(io::ErrorKind::Unsupported.into())
            } else {
                Ok(0)
            })
            .is_none()
        );
        assert!(Limits::query(&device, |id| Ok(if id == missing { 1 << 32 } else { 0 })).is_none());
    }
    let caps = limits();
    assert_eq!(caps.local, 64);
    assert_eq!(caps.resident(1).unwrap(), 512);
    assert_eq!(caps.resident(7).unwrap(), 76);
    assert_eq!(caps.resident(64).unwrap(), 8);
    assert!(caps.resident(65).is_err());
    assert!(caps.resident(0).is_err());
    let mut raw = device;
    raw.max_threads = 0;
    let defaults = Limits::query(&raw, |_| Ok(0)).unwrap();
    assert_eq!(
        (defaults.threads, defaults.tasks, defaults.local),
        (768, 1, 64)
    );
    for (bits, group, barrier, local) in [
        ((5 << 24) | 16384, 0, 0, 64),
        (0, 0, 29, 29),
        (0, 39, 0, 39),
        (32 * 41, 127, 64, 41),
    ] {
        let cap = Limits::query(&raw, |id| {
            Ok(match id {
                13 => bits,
                15 => group,
                16 => barrier,
                _ => unreachable!(),
            })
        })
        .unwrap();
        assert_eq!(cap.local, local);
        assert!(cap.resident(local + 1).is_err());
    }
    assert!(Limits::query(&raw, |_| Ok(15)).is_none());
    raw.max_threads = 3;
    assert!(Limits::query(&raw, |id| Ok(if id == 13 { 4 << 24 } else { 64 })).is_none());
    raw.max_threads = 1 << 32;
    assert!(Limits::query(&raw, |_| Ok(0)).is_none());
    raw.max_threads = 512;
    raw.shader_present = 0;
    assert!(Limits::query(&raw, |_| Ok(0)).is_none());
}

fn mapping(handle: u32) -> Mapping {
    Mapping {
        file: 47,
        handle,
        generation: u64::from(handle) + 81,
        reservation: handle.into(),
        gpu_va: (2 + u64::from(handle)) << 24,
        size: 4096,
        bda: false,
    }
}
fn launch(grid: Dispatch1D, range: u64) -> Dispatch {
    let offset = 12;
    let size = range + offset;
    let target = Mapping {
        size,
        gpu_va: (1u64 << 32) - size.next_multiple_of(4),
        bda: true,
        ..mapping(1)
    };
    Dispatch {
        output: Output {
            grid,
            offset,
            range,
            target,
        },
        limits: limits(),
        bias: 0xff80_00a3,
    }
}
fn word(image: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(image[at..at + 4].try_into().unwrap())
}

#[test]
fn wls_rounds_after_dividing_tasks_and_includes_the_last_physical_slot() {
    let mut dev = info();
    dev.shader_present = (1 << 63) | 1;
    // Five tasks do not divide 512 evenly. For local X=17, each task
    // gets floor(512/5)=102 threads, i.e. 6 groups, for 30 in total.
    // Rounding 512/5 up instead would require 35 groups and 64 slots.
    let limits = Limits::query(&dev, |id| Ok(if id == 13 { 5 << 24 } else { 0 })).unwrap();
    assert_eq!(limits.resident(17).unwrap(), 30);
    let grid = Dispatch1D::new(65_535, 17).unwrap();
    let mut dispatch = launch(grid, grid.output_bytes() * 2);
    dispatch.limits = limits;
    let config = dispatch.configure(None).unwrap();
    let bytes = 128 * 32 * 64;
    assert_eq!(config.storage.sizes(), [0, bytes]);
    let at_end = (1u64 << 32) - u64::from(bytes);
    let encode = |va| {
        config.image(
            mapping(2).gpu_va,
            mapping(3).gpu_va,
            mapping(1).gpu_va,
            dispatch.bias,
            va,
        )
    };
    assert_eq!(word(&encode(at_end).unwrap(), 260), 0x805);
    assert!(encode(at_end + 4096).is_err());
}

#[test]
fn actual_wls_and_sink_spans_follow_the_live_grid_across_sparse_cores() {
    let (job, code) = (mapping(2), mapping(3));
    for local in 1u32..=64 {
        for groups in [1u32, 3, 37, 65535] {
            let grid = Dispatch1D::new(groups, local).unwrap();
            let full = 8 * u64::from(local) * u64::from(groups);
            for range in (1u64..=8).chain([u64::from(local) * 8 + 4, full - 1, full, full + 1]) {
                let launch = launch(grid, range);
                let sink = (range < full).then_some(mapping(5));
                let cfg = launch.configure(sink).unwrap();
                let shader = cfg.code().unwrap();
                let active = groups.min(range.div_ceil(8 * u64::from(local)) as u32);
                let slots = (4 * 128u32.div_ceil(local)).min(active).next_power_of_two();
                let slot_bytes = if local > 32 { 256 } else { 128 };
                let bytes = slots * slot_bytes * 4;
                assert_eq!(cfg.storage.sizes(), [0, bytes]);
                let wls = Mapping {
                    size: bytes.into(),
                    ..mapping(4)
                };
                let base = launch.output.base().unwrap();
                let image = cfg
                    .image(job.gpu_va, code.gpu_va, base, launch.bias, wls.gpu_va)
                    .unwrap();
                assert_eq!(
                    word(&image, 32),
                    (local - 1) | ((active - 1) << local.next_power_of_two().ilog2())
                );
                assert_eq!(word(&image, 208), 0x2800);
                assert_eq!(word(&image, 240), 0x11080);
                assert_eq!(
                    word(&image, 260),
                    slots.ilog2() | ((slot_bytes.ilog2() + 1) << 8)
                );
                assert_eq!(&image[272..280], &wls.gpu_va.to_le_bytes());
                assert_eq!(&image[320..328], &base.to_le_bytes());
                assert_eq!(word(&image, 328), launch.bias);
                let (space, chain) = launch
                    .graph([job, code, wls], sink, &shader, &image)
                    .unwrap();
                let checked = space.check(&chain).unwrap();
                assert_eq!(
                    checked.handles(),
                    if sink.is_some() {
                        &[1, 2, 3, 4, 5][..]
                    } else {
                        &[1, 2, 3, 4]
                    }
                );
                assert_eq!(checked.sizes()[3], u64::from(bytes));
                assert!(checked.verify_handles(47, &[1, 2, 3]).is_err());
                if let (Some(sink), Some(guard)) = (sink, cfg.guard) {
                    let refs = guard.scratch_refs(&shader).unwrap();
                    assert_eq!(refs[0], (0, sink.gpu_va));
                    assert_eq!(
                        refs.get(1).copied(),
                        (range % 8 >= 4).then_some((4, sink.gpu_va + 4))
                    );
                }
            }
        }
    }
}

#[test]
fn failed_relocations_reused_handles_and_corrupt_wls_instructions_never_freeze() {
    let grid = Dispatch1D::new(37, 7).unwrap();
    for range in [4, 37 * 7 * 8] {
        let launch = launch(grid, range);
        let [job, code, wls] = [
            mapping(2),
            mapping(3),
            Mapping {
                size: 65536,
                ..mapping(4)
            },
        ];
        let sink = (range == 4).then_some(mapping(5));
        let cfg = launch.configure(sink).unwrap();
        let mut bin = cfg.code().unwrap();
        let mut image = cfg
            .image(
                job.gpu_va,
                code.gpu_va,
                launch.output.base().unwrap(),
                launch.bias,
                wls.gpu_va,
            )
            .unwrap();
        let valid = |m, s, b: &[u8], i: &[u8; COMPUTE_BYTES]| {
            launch
                .graph([job, code, m], s, b, i)
                .is_ok_and(|(space, chain)| space.check(&chain).is_ok())
        };
        assert!(valid(wls, sink, &bin, &image));
        for i in 0..image.len() {
            image[i] ^= 1;
            assert!(!valid(wls, sink, &bin, &image), "command byte {i}");
            image[i] ^= 1;
        }
        for i in 0..bin.len() {
            bin[i] ^= 1;
            assert!(!valid(wls, sink, &bin, &image), "instruction byte {i}");
            bin[i] ^= 1;
        }
        for wrong in [
            Mapping {
                size: u64::from(cfg.storage.sizes()[1]) - 1,
                ..wls
            },
            Mapping {
                gpu_va: wls.gpu_va + 4,
                ..wls
            },
            Mapping {
                gpu_va: (1 << 32) - 4096,
                ..wls
            },
            Mapping {
                gpu_va: code.gpu_va,
                ..wls
            },
            Mapping { file: 9, ..wls },
            Mapping {
                generation: 0,
                ..wls
            },
            Mapping { bda: true, ..wls },
            Mapping {
                handle: job.handle,
                ..wls
            },
            Mapping {
                reservation: launch.output.target.reservation,
                ..wls
            },
        ] {
            assert!(!valid(wrong, sink, &bin, &image));
        }
        if let Some(s) = sink {
            assert!(!valid(wls, None, &bin, &image));
            for bad in [
                wls,
                Mapping {
                    reservation: wls.reservation,
                    ..s
                },
                Mapping { size: 511, ..s },
                Mapping {
                    gpu_va: wls.gpu_va,
                    ..s
                },
            ] {
                assert!(!valid(wls, Some(bad), &bin, &image));
            }
        } else {
            assert!(!valid(wls, Some(mapping(5)), &bin, &image));
        }
        let (mut space, chain) = launch.graph([job, code, wls], sink, &bin, &image).unwrap();
        for m in [job, code, wls, launch.output.target]
            .into_iter()
            .chain(sink)
        {
            space.remove(m.bo()).unwrap();
            assert!(space.check(&chain).is_err());
            let stale = Mapping {
                generation: m.generation + 1,
                ..m
            };
            space.insert(stale).unwrap();
            assert!(space.check(&chain).is_err());
            space.remove(stale.bo()).unwrap();
            space.insert(m).unwrap();
        }
    }
}

#[test]
fn invalid_bindings_and_device_limits_fail_before_private_storage_is_allocated() {
    let mut d = faults::fixture();
    let other = faults::fixture();
    let grid = Dispatch1D::new(3, 7).unwrap();
    assert_eq!(d.workgroup_limit(), 0);
    let buffer = Buffer::retirement_fixture(&d);
    let kind = |d: &Device, b: &Buffer, offset, range, deps: &[&Fence]| {
        d.dispatch_workgroup(grid, b, offset, range, 0, deps)
            .unwrap_err()
            .kind()
    };
    assert_eq!(kind(&d, &buffer, 0, 1, &[]), io::ErrorKind::Unsupported);
    drop(buffer);
    let mut limits = limits();
    limits.local = 6;
    std::sync::Arc::get_mut(&mut d.0).unwrap().workgroup = Some(limits);
    assert_eq!(d.workgroup_limit(), 6);
    let dst = Buffer::retirement_fixture(&d);
    assert_eq!(kind(&d, &dst, 0, 1, &[]), io::ErrorKind::Unsupported);
    let foreign = faults::test_fence(&other, Status::Success);
    for (at, len) in [
        (0, 0),
        (2, 1),
        (4, u64::MAX),
        (u64::MAX - 3, 12),
        (dst.size(), 1),
        (8, dst.size()),
    ] {
        assert_eq!(kind(&d, &dst, at, len, &[]), io::ErrorKind::InvalidInput);
    }
    assert_eq!(kind(&other, &dst, 0, 2, &[]), io::ErrorKind::InvalidInput);
    assert_eq!(
        kind(&d, &dst, 0, 2, &[&foreign]),
        io::ErrorKind::InvalidInput
    );
    dst.begin_image_write(None).unwrap().complete();
}

#[test]
fn full_register_workgroups_need_double_the_scalar_register_capacity() {
    let mut d = faults::fixture();
    assert_eq!(d.vector_limit(), 0);
    for (registers, limit) in [(2048, 32), (4095, 63), (4096, 64), (16384, 64)] {
        let caps =
            Limits::query(&info(), |key| Ok(if key == 13 { registers } else { 256 })).unwrap();
        assert_eq!(caps.local, 64);
        assert!(caps.vector_residency(limit).is_ok());
        assert!(caps.vector_residency(limit + 1).is_err());
        std::sync::Arc::get_mut(&mut d.0).unwrap().workgroup = Some(caps);
        assert_eq!(d.vector_limit(), limit);
    }
}
