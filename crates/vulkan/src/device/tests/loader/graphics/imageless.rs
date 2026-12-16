//! Observe the final driver ABI for both begin entry points. The loader
//! records targets and clear words only. Pixel assertions run separately.
use super::*;
use crate::device::tests::draw::imageless as scenario;

fn verify(events: &[Event], bgra: bool, multi: bool) {
    let width = if multi { 2 } else { 1 };
    assert_eq!(events.len(), 3 * width);
    let mut targets = [[0usize; 2]; 2];
    for (step, commands) in events.chunks_exact(width).enumerate() {
        let which = step % 2;
        let Event::Draw { image, .. } = commands[0] else {
            panic!("missing draw {commands:?}")
        };
        let direct = expected(
            bgra,
            image.token,
            if multi {
                [128, 320][which]
            } else {
                [64, 256][which]
            },
        );
        let mut draw = triangle(direct, multi.then_some((5, false)));
        let Event::Draw { load, .. } = &mut draw else {
            unreachable!()
        };
        *load = Some(scenario::COLORS[step]);
        assert_eq!(commands[0], draw, "pass {step}");
        let resolved = if multi {
            let Event::Resolve(_, target) = commands[1] else {
                panic!("missing resolve")
            };
            assert_ne!(image.token, target.token);
            assert_eq!(
                commands[1],
                Event::Resolve(direct, expected(bgra, target.token, [64, 256][which]))
            );
            target.token
        } else {
            image.token
        };
        let pair = [image.token, resolved];
        if step == 2 {
            assert_eq!(targets[0], pair);
        } else {
            targets[which] = pair;
        }
    }
    for a in targets[0] {
        assert!(!targets[1].contains(&a), "A and B share a token");
    }
}

pub(in crate::device::tests::loader) unsafe fn exercise(
    device: vk::Device,
    gpa: vk::PFN_vkGetDeviceProcAddr,
) {
    // SAFETY: the caller owns the enabled logical device and its loader.
    let d = unsafe {
        for command in [
            c"vkCreateFramebuffer",
            c"vkCmdBeginRenderPass",
            c"vkCmdBeginRenderPass2",
            c"vkCmdEndRenderPass2",
        ] {
            assert!(
                gpa(device, command.as_ptr()).is_some(),
                "missing {command:?}"
            );
        }
        ash::Device::load_with(
            |n| gpa(device, n.as_ptr()).map_or(ptr::null(), |p| p as *const c_void),
            device,
        )
    };
    for multi in [false, true] {
        for format in scenario::FORMATS {
            scenario::exercise(&d, format, multi, 1, false);
            let events = std::mem::take(&mut *LOGGED.lock().unwrap());
            verify(&events, format == vk::Format::B8G8R8A8_UNORM, multi);
            assert_eq!(LIVE.load(Ordering::SeqCst), 0);
        }
        let samples = if multi { 4 } else { 1 };
        eprintln!("loader imageless samples={samples}, A/B/A targets captured");
    }
}
