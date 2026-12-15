//! Shared Vulkan 1.3 loader / software reference workload. The caller
//! enables privateData and creates queue 0 in family 0.
use ash::vk::{self, Handle};

const HIGH: u64 = 0xfedc_ba98_0000_0000;

unsafe fn write<T: Handle + Copy>(
    d: &ash::Device,
    object: T,
    [a, b]: [vk::PrivateDataSlot; 2],
    tag: u64,
) {
    let value = HIGH | tag;
    assert!(!object.is_null());
    // SAFETY: caller holds a live device object and both slots.
    unsafe {
        assert_eq!(d.get_private_data(object, a), 0);
        assert_eq!(d.get_private_data(object, b), 0);
        d.set_private_data(object, a, value).unwrap();
        d.set_private_data(object, b, value.rotate_left(17))
            .unwrap();
    }
}

pub(super) fn exercise(d: &ash::Device) {
    // SAFETY: all children belong to this device. Neither resource is used
    // on a queue, so no memory binding or queue idle wait is required.
    unsafe {
        let q = d.get_device_queue(0, 0);
        let buffer = d
            .create_buffer(
                &vk::BufferCreateInfo::default()
                    .size(64)
                    .usage(vk::BufferUsageFlags::STORAGE_BUFFER),
                None,
            )
            .unwrap();
        let image = d
            .create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(vk::Format::R8G8B8A8_UNORM)
                    .extent(vk::Extent3D {
                        width: 4,
                        height: 4,
                        depth: 1,
                    })
                    .mip_levels(1)
                    .array_layers(1)
                    .samples(vk::SampleCountFlags::TYPE_1)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(vk::ImageUsageFlags::SAMPLED),
                None,
            )
            .unwrap();
        let cache = d.create_pipeline_cache(&Default::default(), None).unwrap();
        let slots = [(); 2].map(|_| {
            d.create_private_data_slot(&Default::default(), None)
                .unwrap()
        });
        let [a, b] = slots;
        write(d, d.handle(), slots, 1);
        write(d, q, slots, 2);
        write(d, buffer, slots, 3);
        write(d, image, slots, 4);
        write(d, cache, slots, 5);
        assert_eq!(d.get_private_data(d.handle(), a), HIGH | 1);
        assert_eq!(d.get_private_data(q, a), HIGH | 2);
        assert_eq!(d.get_private_data(buffer, a), HIGH | 3);
        assert_eq!(d.get_private_data(image, a), HIGH | 4);
        assert_eq!(d.get_private_data(cache, a), HIGH | 5);
        d.set_private_data(image, a, u64::MAX).unwrap();
        assert_eq!(d.get_private_data(image, a), u64::MAX);
        d.set_private_data(image, a, 0).unwrap();
        assert_eq!(d.get_private_data(image, a), 0);
        d.destroy_private_data_slot(a, None);
        assert_eq!(d.get_private_data(image, b), (HIGH | 4).rotate_left(17));
        d.destroy_image(image, None);
        d.destroy_pipeline_cache(cache, None);
        assert_eq!(d.get_private_data(buffer, b), (HIGH | 3).rotate_left(17));
        d.destroy_buffer(buffer, None);
        assert_eq!(d.get_private_data(q, b), (HIGH | 2).rotate_left(17));
        d.destroy_private_data_slot(b, None);
    }
}
