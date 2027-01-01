//! Copies, updates and fills between passes, from the commands to the core.
use super::queries::{From, Test};
use super::*;

#[test]
fn transfers_between_passes_wait_for_nobody() {
    let test = Test::new();
    let (d, cmd) = (&test.app.api, test.app.cmd);
    let copy = |from, to, size| {
        let copy = vk::BufferCopy::default();
        copy.src_offset(from).dst_offset(to).size(size)
    };
    test.app
        .record(|| {
            test.pass(|draw| draw(3));
            // SAFETY: all of it lies inside of the buffer.
            unsafe {
                d.cmd_update_buffer(cmd, test.buffer, 16, &[1, 2, 3, 4, 5, 6, 7, 8]);
                d.cmd_fill_buffer(cmd, test.buffer, 512, 64, 0x0102_0304);
                let regions = [copy(0, 256, 32), copy(64, 304, 8)];
                d.cmd_copy_buffer(cmd, test.buffer, test.buffer, &regions);
            }
            test.pass(|draw| draw(6));
            // SAFETY: as above.
            unsafe { d.cmd_fill_buffer(cmd, test.buffer, 0, 4, 7) };
        })
        .unwrap();
    test.core.work();
    test.submit();
    let start = std::time::Instant::now();
    while test.core.transfers.lock().unwrap().len() < 2 {
        assert!(start.elapsed().as_secs() < 5);
        std::thread::yield_now();
    }
    // Everything is with the GPU, which has not even done the first pass.
    assert_eq!(test.core.passes.lock().unwrap().len(), 2);
    let all = std::mem::take(&mut *test.core.transfers.lock().unwrap());
    let pattern = [0x0102_0304; 4];
    assert_eq!(
        all,
        [
            vec![
                (From::Data(vec![1, 2, 3, 4, 5, 6, 7, 8]), 2048 + 16, 8),
                (From::Pattern(pattern), 2048 + 512, 64),
                (From::Buffer(2048), 2048 + 256, 32),
                (From::Buffer(2048 + 64), 2048 + 304, 8),
            ],
            vec![(From::Pattern([7; 4]), 2048, 4)],
        ]
    );
    test.core.finish();
}

#[test]
fn copies_of_compressed_images_count_blocks() {
    let test = Test::new();
    let (d, cmd) = (&test.app.api, test.app.cmd);
    let usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
    let info = vk::ImageCreateInfo::default()
        .image_type(vk::ImageType::TYPE_2D)
        .format(F::ETC2_R8G8B8_UNORM_BLOCK)
        .extent(vk::Extent3D {
            width: 30,
            height: 22,
            depth: 1,
        })
        .mip_levels(2)
        .array_layers(3)
        .samples(vk::SampleCountFlags::TYPE_1)
        .usage(usage);
    // SAFETY: valid commands, all objects of which live on.
    unsafe {
        let image = d.create_image(&info, None).unwrap();
        d.bind_image_memory(image, test.app.memory, 0).unwrap();
        // The level has 15 by 11 texels, which are four by three blocks.
        let region = vk::BufferImageCopy::default()
            .buffer_offset(8)
            .buffer_row_length(20)
            .buffer_image_height(12)
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 1,
                base_array_layer: 1,
                layer_count: 2,
            })
            .image_offset(vk::Offset3D { x: 4, y: 8, z: 0 })
            .image_extent(vk::Extent3D {
                width: 11,
                height: 3,
                depth: 1,
            });
        let copy = |region| {
            let layout = vk::ImageLayout::GENERAL;
            test.app.record(|| {
                d.cmd_copy_buffer_to_image(cmd, test.buffer, image, layout, &[region]);
            })
        };
        copy(region).unwrap();
        test.submit();
        d.device_wait_idle().unwrap();
        let copies = std::mem::take(&mut *test.core.copies.lock().unwrap());
        // Each layer has six rows of 64 bytes, and behind them the three of the second level.
        let layer = |n: u64| {
            (
                8,
                2048 + 8 + n * 3 * 40,
                40,
                384 + (n + 1) * 576,
                [1, 2, 3, 1],
            )
        };
        assert_eq!(copies, [layer(0), layer(1)]);
        // Blocks stay whole, and there are three layers.
        let mut wrong = [region; 3];
        wrong[0].image_offset.x = 2;
        wrong[1].image_extent.width = 13;
        wrong[2].image_subresource.layer_count = 3;
        for region in wrong {
            assert!(copy(region).is_err());
        }
        d.destroy_image(image, None);
    }
}
