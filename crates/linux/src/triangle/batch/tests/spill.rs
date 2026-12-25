use super::*;
use g31_compiler::graphics::{Stage, compile_general_shader, link};

pub(in crate::triangle::batch) fn pressure_program(extra: bool) -> Program {
    let vs_src = if extra {
        "#version 300 es\nin vec2 pos; in vec2 coord; out vec2 uv; void main(){ uv=coord; gl_Position=vec4(pos,0.0,1.0); }"
    } else {
        "#version 300 es\nin vec2 pos; out vec2 uv; void main(){ uv=pos; gl_Position=vec4(pos,0.0,1.0); }"
    };
    let vs = compile_general_shader(Stage::Vertex, vs_src).unwrap();
    let mut src = String::from(
        "#version 300 es\nprecision highp float; in vec2 uv; out vec4 col; void main(){\n",
    );
    for i in 0..96 {
        src.push_str(&format!("float v{i} = min(uv.x, {i}.25);\n"));
    }
    // Opposite recurrence orders keep both ends of the live set pinned
    // regardless of which chain the pressure scheduler visits first.
    src.push_str("float s = uv.y; float t = uv.x;\n");
    for i in 0..96 {
        src.push_str(&format!(
            "s = s * 0.75 + v{i}; t = t * 0.25 + v{};\n",
            95 - i
        ));
    }
    src.push_str("col = vec4(s,t,s,t); }");
    let fs = compile_general_shader(Stage::Fragment, &src).unwrap();
    let p = link(&vs, &fs).unwrap();
    assert!(p.fragment_config().tls_per_thread > 0);
    p
}

#[test]
fn fragment_tls_bounds_and_checked_job_references() {
    let p = pressure_program(false);
    let batch = [BatchDraw {
        program: &p,
        uniforms: &[],
        triangle: INPUT,
    }; 2];
    let mut plan = Plan::new(&batch).unwrap();
    let mut info = crate::submit::faults::fixture().info().clone();
    info.shader_present = 0b1001;
    info.thread_tls_alloc = 0;
    info.max_threads = 128;
    plan.prepare_tls(&info).unwrap();
    // Fragment TLS never uses a stride below 512 B (see batch::tls).
    let stride = p
        .fragment_config()
        .tls_per_thread
        .max(super::super::tls::MIN_FRAGMENT_STRIDE)
        .next_power_of_two();
    assert!(stride >= 512);
    let alloc = plan.tls.unwrap().allocation();
    assert_eq!(alloc, 8192 + 4 * 128 * stride);
    let mut maps = map();
    maps[0].size = alloc.into();
    maps[2].size = plan.code.len().max(4096).next_power_of_two() as u64;
    let mut image = plan.encode(BASE, 0x809).unwrap();
    assert!(plan.graph(&image, maps).is_err());
    let mut short = maps;
    short[0].size -= 1;
    assert!(plan.bind_tls(&mut image, short[0]).is_err());
    plan.bind_tls(&mut image, maps[0]).unwrap();
    assert!(plan.bind_tls(&mut image, maps[0]).is_err());
    let at = triangle::TLS;
    for (i, bytes) in image.draws.iter().enumerate() {
        assert_eq!(
            ptr(bytes, 176),
            BASE.geometry + (i * GEOMETRY_BYTES + at) as u64
        );
        assert_eq!(ptr(bytes, 432), ptr(bytes, 176));
        assert_eq!(
            ptr(bytes, at),
            u64::from(stride.ilog2() - 4) | (31u64 << 32)
        );
        assert_eq!(ptr(bytes, at + 8), BASE.geometry + 8192);
    }
    let (space, vt, fs) = plan.graph(&image, maps).unwrap();
    assert_eq!(space.check(&vt).unwrap().handles(), &[1, 3, 4]);
    assert_eq!(space.check(&fs).unwrap().handles(), &[1, 2, 3, 4, 5]);
    assert!(plan.graph(&image, short).is_err());
    for field in [0, 4, 8, 16, 24] {
        image.draws[1][at + field] ^= 1;
        assert!(plan.graph(&image, maps).is_err());
        image.draws[1][at + field] ^= 1;
    }
    info.thread_tls_alloc = 256;
    plan.prepare_tls(&info).unwrap();
    assert_eq!(plan.tls.unwrap().allocation(), 8192 + 4 * 256 * stride);
    info.thread_tls_alloc = u64::from(u32::MAX);
    assert!(plan.prepare_tls(&info).is_err());
}

#[test]
fn external_tls_ring_binds_slot_and_rejects_short_or_bda_backing() {
    let p = pressure_program(false);
    let batch = [BatchDraw {
        program: &p,
        uniforms: &[],
        triangle: INPUT,
    }; 2];
    let mut plan = Plan::new(&batch).unwrap();
    let mut info = crate::submit::faults::fixture().info().clone();
    info.shader_present = 1;
    info.thread_tls_alloc = 512;
    plan.prepare_tls(&info).unwrap();
    let tls_bytes = plan.tls.unwrap().tls_bytes();
    assert_eq!(tls_bytes, 512 * 512);
    let mut maps = map();
    // Geometry BO stays small (no TLS tail).
    maps[0].size = 8192;
    let ring = Mapping {
        gpu_va: 0x1000_0000,
        size: u64::from(tls_bytes) * 30,
        bda: false,
        ..maps[0]
    };
    let mut image = plan.encode(BASE, 0x809).unwrap();
    let slot_off = tls_bytes * 7;
    // Reject short backing and non-private (BDA) backing.
    let short = Mapping {
        size: u64::from(slot_off + tls_bytes) - 1,
        ..ring
    };
    assert!(
        plan.bind_tls_external(&mut image, maps[0], short, slot_off)
            .is_err()
    );
    let bda = Mapping { bda: true, ..ring };
    assert!(
        plan.bind_tls_external(&mut image, maps[0], bda, slot_off)
            .is_err()
    );
    plan.bind_tls_external(&mut image, maps[0], ring, slot_off)
        .unwrap();
    // Double-binding rejects already-populated TLS descriptor.
    assert!(
        plan.bind_tls_external(&mut image, maps[0], ring, slot_off)
            .is_err()
    );
    for bytes in &image.draws {
        assert_eq!(
            ptr(bytes, triangle::TLS + 8),
            ring.gpu_va + u64::from(slot_off)
        );
    }
}

#[test]
fn tls_ring_is_lazy_rotates_slots_shares_across_siblings_and_caps_size() {
    use std::cell::Cell;
    let d = crate::submit::faults::fixture();
    let foreign = crate::submit::faults::fixture();
    let pool = BatchPool::with_retained_heaps().with_fast_cache();
    let allocs = Cell::new(0u32);
    let alloc_bytes = Cell::new(0u32);
    let make_bo = |bytes: u32| -> io::Result<Buffer> {
        let n = allocs.get() + 1;
        allocs.set(n);
        alloc_bytes.set(bytes);
        Ok(Buffer::batch_fixture(&d, 700 + n, MemoryKind::Data, bytes))
    };
    // Invalid / oversized requests never allocate a ring BO.
    assert!(pool.acquire_tls_slot_with(&d, 0, make_bo).is_none());
    assert!(pool.acquire_tls_slot_with(&d, 4097, make_bo).is_none());
    assert!(
        pool.acquire_tls_slot_with(&d, super::super::tls::MAX_RING_SLOT_BYTES + 4096, make_bo)
            .is_none()
    );
    assert_eq!(allocs.get(), 0);

    let slot_bytes = 256 * 1024;
    let slots = super::super::tls::RING_SLOTS;
    // Grows lazily: first request allocates only one `slot_bytes` BO.
    let (bo0, off0) = pool.acquire_tls_slot_with(&d, slot_bytes, make_bo).unwrap();
    assert_eq!(allocs.get(), 1);
    assert_eq!(alloc_bytes.get(), slot_bytes);
    assert_eq!(off0, 0);

    // Sibling pools share the ring, grow it to `slots` distinct BOs (<= 8 MiB),
    // and rotate back through them without allocating past `slots`.
    let sibling = pool.fork_sibling();
    let mut handles = vec![bo0.handle()];
    for _ in 1..slots {
        let (bo, off) = sibling
            .acquire_tls_slot_with(&d, slot_bytes, make_bo)
            .unwrap();
        assert_eq!(off, 0);
        handles.push(bo.handle());
    }
    assert_eq!(allocs.get(), slots);
    assert!(slot_bytes * slots <= super::super::tls::RING_MAX_BYTES);
    for expected in &handles {
        let (bo, off) = sibling
            .acquire_tls_slot_with(&d, slot_bytes, make_bo)
            .unwrap();
        assert_eq!(bo.handle(), *expected);
        assert_eq!(off, 0);
    }
    assert_eq!(allocs.get(), slots);

    // Foreign device falls back without replacing the ring.
    assert!(
        pool.acquire_tls_slot_with(&foreign, slot_bytes, make_bo)
            .is_none()
    );
    assert_eq!(allocs.get(), slots);
}
