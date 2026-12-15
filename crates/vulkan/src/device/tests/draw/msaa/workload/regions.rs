//! Explicit average resolve from a rendered 4x image to a distinct linear
//! allocation. The destination is a transfer-only image without a view.
use super::*;

pub(super) unsafe fn record(
    d: &ash::Device,
    cmd: vk::CommandBuffer,
    src: &Image,
    dst: &Image,
    second: bool,
    old: L,
) {
    let barriers = [
        src.barrier(
            old,
            L::TRANSFER_SRC_OPTIMAL,
            Stage::COLOR_ATTACHMENT_OUTPUT,
            Stage::ALL_TRANSFER,
            Access::COLOR_ATTACHMENT_WRITE,
            Access::TRANSFER_READ,
        ),
        dst.barrier(
            L::PREINITIALIZED,
            L::TRANSFER_DST_OPTIMAL,
            Stage::HOST,
            Stage::ALL_TRANSFER,
            Access::HOST_WRITE,
            Access::TRANSFER_WRITE,
        ),
    ];
    let layers = vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .layer_count(1);
    let offset = |[x, y]: [u32; 2]| vk::Offset3D {
        x: x as i32,
        y: y as i32,
        z: 0,
    };
    let mut copies = REGIONS.map(|r| {
        vk::ImageResolve::default()
            .src_subresource(layers)
            .src_offset(offset(r.src))
            .dst_subresource(layers)
            .dst_offset(offset(r.dst))
            .extent(vk::Extent3D {
                width: r.extent[0],
                height: r.extent[1],
                depth: 1,
            })
    });
    // SAFETY: both non-overlapping rectangles fit both images. The command
    // must capture its descriptors immediately, before we overwrite them.
    unsafe {
        d.cmd_pipeline_barrier2(
            cmd,
            &vk::DependencyInfo::default().image_memory_barriers(&barriers),
        );
        if second {
            let mut regions = copies.map(|r| {
                vk::ImageResolve2::default()
                    .src_subresource(r.src_subresource)
                    .src_offset(r.src_offset)
                    .dst_subresource(r.dst_subresource)
                    .dst_offset(r.dst_offset)
                    .extent(r.extent)
            });
            d.cmd_resolve_image2(
                cmd,
                &vk::ResolveImageInfo2::default()
                    .src_image(src.image)
                    .src_image_layout(L::TRANSFER_SRC_OPTIMAL)
                    .dst_image(dst.image)
                    .dst_image_layout(L::TRANSFER_DST_OPTIMAL)
                    .regions(&regions),
            );
            regions.fill(vk::ImageResolve2::default());
            std::hint::black_box(&regions);
        } else {
            d.cmd_resolve_image(
                cmd,
                src.image,
                L::TRANSFER_SRC_OPTIMAL,
                dst.image,
                L::TRANSFER_DST_OPTIMAL,
                &copies,
            );
            copies.fill(vk::ImageResolve::default());
            std::hint::black_box(&copies);
        }
    }
}

pub(super) unsafe fn verify(d: &ash::Device, dst: &Image, bgra: bool, mask: u32) {
    // SAFETY: the destination is linear and coherent. A host barrier and a
    // completed fence precede this read. All bytes started at GUARD.
    let (start, pitch, bytes) = unsafe {
        let sub = d.get_image_subresource_layout(
            dst.image,
            vk::ImageSubresource::default().aspect_mask(vk::ImageAspectFlags::COLOR),
        );
        let start = (dst.base + sub.offset) as usize;
        let pitch = sub.row_pitch as usize;
        let p = d
            .map_memory(dst.memory, 0, dst.total, vk::MemoryMapFlags::empty())
            .unwrap();
        let bytes = std::slice::from_raw_parts(p.cast::<u8>(), dst.total as usize).to_vec();
        d.unmap_memory(dst.memory);
        (start, pitch, bytes)
    };
    assert!(pitch > DEST[0] * 4, "the CPU fixture needs per-row padding");
    assert!(start + (DEST[1] - 1) * pitch + DEST[0] * 4 <= bytes.len() - TAIL as usize);
    // Check every byte, including guard rows, untouched pixels, padding
    // between rows, and memory before and after the bound image.
    for (at, &actual) in bytes.iter().enumerate() {
        let source = at.checked_sub(start).and_then(|delta| {
            let x = (delta % pitch) / 4;
            let y = delta / pitch;
            source_at(x, y).map(|xy| (xy, delta % 4))
        });
        let Some(((x, y), lane)) = source else {
            assert_eq!(
                actual, GUARD,
                "untouched byte {at} changed (start={start}, pitch={pitch})"
            );
            continue;
        };
        let want = resolved(x, y, bgra, mask);
        assert!(
            actual.abs_diff(want[lane]) <= u8::from(want != CLEAR),
            "resolved byte {at} from ({x},{y}) lane {lane}: {actual}, expected {}",
            want[lane]
        );
    }
}
