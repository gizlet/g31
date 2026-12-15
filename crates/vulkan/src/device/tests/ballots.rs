//! Full compute subgroups, a uniformly selected broadcast source and all
//! ballot queries. Negative SPIR-V stays in compiler and host PFN tests.
use super::storage::{GUARD, Storage};
use super::*;
use g31_abi as abi;
use vk::{BufferUsageFlags as Usage, ShaderStageFlags as Stage};
mod output;
mod reference;
mod run;
pub(super) use run::exercise;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Mode {
    Fixed,
    Dynamic,
    Packed,
}
use self::Mode::*;

pub(super) fn modes(mut run: impl FnMut(Mode, &vk::DeviceCreateInfo<'_>)) {
    let queue = [vk::DeviceQueueCreateInfo::default().queue_priorities(&[1.0])];
    for mode in [Fixed, Dynamic, Packed] {
        let types = mode == Packed;
        let base = vk::PhysicalDeviceFeatures::default()
            .shader_int16(types)
            .shader_int64(types);
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default()
            .subgroup_broadcast_dynamic_id(mode != Fixed)
            .shader_subgroup_extended_types(types)
            .shader_float16(types)
            .shader_int8(types);
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default()
            .compute_full_subgroups(true)
            .maintenance4(mode == Dynamic);
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queue)
            .enabled_features(&base)
            .push_next(&mut f12)
            .push_next(&mut f13);
        run(mode, &info);
    }
}

#[derive(Clone, Copy)]
pub(super) struct Case {
    code: &'static [u8],
    pub local: u32,
    pub packed: bool,
    spec: Option<(u32, u32)>,
    fixed: Option<u32>,
    pub requires: u32,
    zero_xor: bool,
    exhaustive: bool,
    offset: u32,
}
impl Case {
    pub fn groups(self) -> u32 {
        if self.local == 8 { 3 } else { 1 }
    }
    pub fn stride(self) -> u32 {
        if self.packed { 64 } else { 128 }
    }
    pub fn bytes(self) -> u64 {
        u64::from(self.stride() * self.groups() * self.local)
    }
    pub fn push_bytes(self) -> u32 {
        if self.packed { 4 } else { 8 }
    }
    pub fn declared_push_mask(self) -> u32 {
        if self.packed {
            1
        } else if self.offset == 4 {
            2
        } else {
            3
        }
    }
    pub fn push_mask(self) -> u32 {
        if self.packed {
            1
        } else if self.fixed.is_some() {
            2
        } else {
            3
        }
    }
    pub fn inputs(self, width: u32) -> Vec<(u32, u32)> {
        let mut inputs = Vec::new();
        for source in 0..width {
            if self.fixed.is_some_and(|i| i != source) {
                continue;
            }
            if self.packed {
                inputs.push((source, 0))
            } else if self.exhaustive {
                inputs.extend((0..1u32 << width).map(|predicate| (source, predicate)));
            } else {
                inputs.extend(
                    [0, 1, 1 << (width - 1), 0x55555555, 0xaaaaaaaa, u32::MAX].map(|p| (source, p)),
                );
            }
        }
        inputs
    }
    pub fn words(self, source: u32, predicate: u32) -> [u32; 2] {
        [if self.fixed.is_some() { 0 } else { source }, predicate]
    }
}

pub(super) fn cases(mode: Mode) -> Vec<Case> {
    macro_rules! spv {
        ($name:literal) => {
            include_bytes!(concat!(
                "../../../../compiler/tests/shaders/ballot/",
                $name,
                ".spv"
            ))
            .as_slice()
        };
    }
    let base = Case {
        code: spv!("fixed-vulkan1.1-opt"),
        local: 8,
        packed: false,
        spec: None,
        fixed: Some(1),
        requires: 0,
        zero_xor: false,
        exhaustive: false,
        offset: 0,
    };
    let dynamic = Case {
        code: spv!("ballot-vulkan1.2-opt"),
        fixed: None,
        requires: abi::BALLOT_DYNAMIC,
        ..base
    };
    let mut cases = Vec::new();
    match mode {
        Fixed => {
            for code in [
                base.code,
                spv!("fixed-vulkan1.2-opt"),
                spv!("fixed-vulkan1.3-opt"),
                spv!("runtime-constant-vulkan1.2-opt"),
            ] {
                cases.push(Case {
                    code,
                    offset: 4,
                    ..base
                });
            }
            for code in [
                spv!("fixed-vulkan1.1-raw"),
                spv!("fixed-vulkan1.2-raw"),
                spv!("fixed-vulkan1.3-raw"),
            ] {
                cases.push(Case { code, ..base });
            }
            for (code, offset) in [
                (spv!("assembly-vulkan1.1-opt"), 4),
                (spv!("static-spec-vulkan1.2-opt"), 4),
                (spv!("static-spec-vulkan1.2-raw"), 0),
            ] {
                for lane in [0, 3] {
                    cases.push(Case {
                        code,
                        spec: Some((29, lane)),
                        offset,
                        fixed: Some(lane),
                        ..base
                    });
                }
            }
        }
        Dynamic => {
            cases.push(Case {
                exhaustive: true,
                ..dynamic
            });
            for code in [
                spv!("ballot-vulkan1.2-raw"),
                spv!("ballot-vulkan1.3-opt"),
                spv!("ballot-vulkan1.3-raw"),
            ] {
                cases.push(Case { code, ..dynamic });
            }
            for code in [
                spv!("ballot-zero-vulkan1.2-opt"),
                spv!("ballot-zero-vulkan1.2-raw"),
            ] {
                cases.push(Case {
                    code,
                    zero_xor: true,
                    ..dynamic
                });
            }
            for (code, extra) in [
                (spv!("specialized-vulkan1.2-opt"), 0),
                (spv!("specialized-vulkan1.2-raw"), 0),
                (spv!("specialized-vulkan1.3-opt"), abi::BALLOT_MAINTENANCE4),
                (spv!("specialized-vulkan1.3-raw"), abi::BALLOT_MAINTENANCE4),
            ] {
                cases.push(Case {
                    code,
                    spec: Some((5, 16)),
                    local: 16,
                    requires: abi::BALLOT_DYNAMIC | extra,
                    ..dynamic
                });
            }
            cases.push(Case {
                code: spv!("runtime-constant-vulkan1.2-raw"),
                requires: abi::BALLOT_DYNAMIC,
                ..base
            });
        }
        Packed => {
            for (code, zero_xor) in [
                (spv!("types-vulkan1.2-opt"), false),
                (spv!("types-vulkan1.2-raw"), false),
                (spv!("types-vulkan1.3-opt"), false),
                (spv!("types-vulkan1.3-raw"), false),
                (spv!("types-zero-vulkan1.2-opt"), true),
                (spv!("types-zero-vulkan1.2-raw"), true),
            ] {
                cases.push(Case {
                    code,
                    zero_xor,
                    packed: true,
                    requires: abi::BALLOT_DYNAMIC
                        | abi::BALLOT_EXTENDED
                        | abi::BALLOT_INT8
                        | abi::BALLOT_INT16
                        | abi::BALLOT_FLOAT16
                        | abi::BALLOT_INT64,
                    ..dynamic
                });
            }
        }
    }
    cases
}
