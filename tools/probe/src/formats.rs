//! A read-only view of native block capabilities. GLES and GL group
//! the required formats by profile. Optional S3TC has a separate list.
//! Neither decoder availability nor extension exposure enters the report.
use g31_linux::{BlockFormat, DeviceInfo};
use serde_json::{Value, json};

pub(super) fn native(info: &DeviceInfo) -> Value {
    use BlockFormat::*;
    let row = |id: u32, name: &str, format: BlockFormat, srgb: bool| {
        let supported = info.block_support(format, srgb);
        json!({
            "internal_format":id,
            "gl_name":format!("GL_COMPRESSED_{name}"),
            "srgb":srgb,
            "block":format.dimensions(),
            "block_bytes":format.block_bytes(),
            "texture_features_0_bit":format.feature_bit(),
            "sampled":supported.sampled,
            "filterable":supported.filterable,
            "renderable":supported.renderable,
            "storage":supported.storage,
        })
    };
    let mut gles = vec![
        row(0x9270, "R11_EAC", EacR11, false),
        row(0x9271, "SIGNED_R11_EAC", EacR11Snorm, false),
        row(0x9272, "RG11_EAC", EacRg11, false),
        row(0x9273, "SIGNED_RG11_EAC", EacRg11Snorm, false),
        row(0x9274, "RGB8_ETC2", Etc2Rgb8, false),
        row(0x9275, "SRGB8_ETC2", Etc2Rgb8, true),
        row(0x9276, "RGB8_PUNCHTHROUGH_ALPHA1_ETC2", Etc2Rgb8A1, false),
        row(0x9277, "SRGB8_PUNCHTHROUGH_ALPHA1_ETC2", Etc2Rgb8A1, true),
        row(0x9278, "RGBA8_ETC2_EAC", Etc2Rgba8, false),
        row(0x9279, "SRGB8_ALPHA8_ETC2_EAC", Etc2Rgba8, true),
    ];
    // Numeric order of GLES 3.2's two ASTC internalformat ranges.
    let footprints = [
        (4, 4),
        (5, 4),
        (5, 5),
        (6, 5),
        (6, 6),
        (8, 5),
        (8, 6),
        (8, 8),
        (10, 5),
        (10, 6),
        (10, 8),
        (10, 10),
        (12, 10),
        (12, 12),
    ];
    for (base, prefix, srgb) in [(0x93b0, "RGBA", false), (0x93d0, "SRGB8_ALPHA8", true)] {
        for (i, (width, height)) in footprints.into_iter().enumerate() {
            gles.push(row(
                base + i as u32,
                &format!("{prefix}_ASTC_{width}x{height}"),
                Astc { width, height },
                srgb,
            ));
        }
    }
    let gl = [
        row(0x8dbb, "RED_RGTC1", Bc4, false),
        row(0x8dbc, "SIGNED_RED_RGTC1", Bc4Snorm, false),
        row(0x8dbd, "RG_RGTC2", Bc5, false),
        row(0x8dbe, "SIGNED_RG_RGTC2", Bc5Snorm, false),
    ];
    let s3tc = [
        row(0x83f0, "RGB_S3TC_DXT1_EXT", Bc1Rgb, false),
        row(0x83f1, "RGBA_S3TC_DXT1_EXT", Bc1Rgba, false),
        row(0x83f2, "RGBA_S3TC_DXT3_EXT", Bc2Rgba, false),
        row(0x83f3, "RGBA_S3TC_DXT5_EXT", Bc3Rgba, false),
        row(0x8c4c, "SRGB_S3TC_DXT1_EXT", Bc1Rgb, true),
        row(0x8c4d, "SRGB_ALPHA_S3TC_DXT1_EXT", Bc1Rgba, true),
        row(0x8c4e, "SRGB_ALPHA_S3TC_DXT3_EXT", Bc2Rgba, true),
        row(0x8c4f, "SRGB_ALPHA_S3TC_DXT5_EXT", Bc3Rgba, true),
    ];
    json!({"gles":gles,"gl":gl,"s3tc":s3tc})
}

#[cfg(test)]
mod tests {
    use super::*;
    use g31_linux::Coherency;
    use std::{collections::BTreeSet, path::Path};

    fn info(texture_features: [u64; 4]) -> DeviceInfo {
        DeviceInfo {
            drm_version: [1, 6, 0],
            gpu_id: 0x7003,
            gpu_revision: 0,
            shader_present: 1,
            js_present: 3,
            js_features: [0; 16],
            texture_features,
            page_size: 4096,
            tiler_features: 0,
            thread_tls_alloc: 0,
            max_threads: 0,
            afbc_features: 0,
            coherent: false,
            coherency: Coherency::Unknown,
            syncobj: false,
            timeline: false,
            timestamp_frequency: None,
        }
    }
    fn selected(v: &Value, group: &str) -> Vec<u64> {
        v[group]
            .as_array()
            .unwrap()
            .iter()
            .filter(|f| f["sampled"] == true)
            .map(|f| f["internal_format"].as_u64().unwrap())
            .collect()
    }

    #[test]
    fn preserve_raw_registers_and_separate_profiles_even_when_every_bit_is_set() {
        let regs = [u32::MAX as u64, 0xaaaa_5555, 0x1234_abcd, 0x8000_0001];
        let report = crate::metadata(Path::new("/dev/dri/renderD128"), "6.12\n", &info(regs));
        let v: Value = serde_json::from_str(&report.to_string()).unwrap();
        assert_eq!(v["texture_features"], json!(regs));
        assert_eq!(v["kernel"], "6.12");
        assert_eq!(v["gpu_id"], 0x7003);
        assert!(v.get("js0_rgba8").is_none());
        let formats = &v["native_block_formats"];
        assert_eq!(
            selected(formats, "gles"),
            (0x9270..=0x9279)
                .chain(0x93b0..=0x93bd)
                .chain(0x93d0..=0x93dd)
                .collect::<Vec<_>>()
        );
        assert_eq!(
            selected(formats, "gl"),
            (0x8dbb..=0x8dbe).collect::<Vec<_>>()
        );
        assert_eq!(
            selected(formats, "s3tc"),
            (0x83f0..=0x83f3).chain(0x8c4c..=0x8c4f).collect::<Vec<_>>()
        );
        let mut names = BTreeSet::new();
        for group in ["gles", "gl", "s3tc"] {
            for f in formats[group].as_array().unwrap() {
                let name = f["gl_name"].as_str().unwrap();
                assert!(names.insert(name));
                assert_eq!(name.contains("S3TC"), group == "s3tc");
                assert_eq!(f["srgb"], name.contains("SRGB"));
                assert_eq!(f["filterable"], true);
                assert_eq!(f["renderable"], false);
                assert_eq!(f["storage"], false);
            }
        }
        assert_eq!(names.len(), 50);
        assert_eq!(formats["gles"][18]["block"], json!([10, 5]));
        assert_eq!(
            formats["gles"][37]["gl_name"],
            "GL_COMPRESSED_SRGB8_ALPHA8_ASTC_12x12"
        );
        assert_eq!(formats["gl"][1]["block_bytes"], 8);
        assert_eq!(formats["gl"][3]["block_bytes"], 16);
    }

    #[test]
    fn raw_bits_and_job_slot_identity_control_the_report() {
        let mut d = info([
            (1 << 17) | (1 << 19) | (1 << 13) | (1 << 7),
            u64::MAX,
            u64::MAX,
            u64::MAX,
        ]);
        let v = native(&d);
        assert_eq!(selected(&v, "gles"), [0x9271, 0x9276, 0x9277]);
        assert_eq!(selected(&v, "gl"), [0x8dbe]);
        assert_eq!(selected(&v, "s3tc"), [0x83f0, 0x83f1, 0x8c4c, 0x8c4d]);
        assert_eq!(v["gles"][6]["texture_features_0_bit"], 19);
        for (bit, ids) in [(8, [0x83f2, 0x8c4e]), (9, [0x83f3, 0x8c4f])] {
            d.texture_features[0] = 1 << bit;
            assert_eq!(selected(&native(&d), "s3tc"), ids);
        }
        d.texture_features[0] = 1 << 22;
        assert_eq!(selected(&native(&d), "gles").len(), 28);
        for (gpu, js, mask) in [(0x7003, 3, 0), (0x7003, 1, u64::MAX), (0x7002, 3, u64::MAX)] {
            d.gpu_id = gpu;
            d.js_present = js;
            d.texture_features[0] = mask;
            let absent = native(&d);
            for group in ["gles", "gl", "s3tc"] {
                assert!(selected(&absent, group).is_empty());
                assert!(
                    absent[group]
                        .as_array()
                        .unwrap()
                        .iter()
                        .all(|f| f["filterable"] == false)
                );
            }
        }
    }
}
