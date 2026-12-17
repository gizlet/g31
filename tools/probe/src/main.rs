//! Opt-in hardware probe. Never fall back to software devices.
mod formats;
mod scene;
mod timeline;

use g31_linux::{Device, DeviceInfo, MemoryKind};
use serde_json::{Value, json};
use std::{env, fs, io, path::Path, process::ExitCode, time::Duration};

fn metadata(node: &Path, kernel: &str, d: &DeviceInfo) -> Value {
    json!({
        "node":node,"kernel":kernel.trim(),
        "gpu_id":d.gpu_id,"revision":d.gpu_revision,"shader_present":d.shader_present,
        "js_present":d.js_present,"tiler_features":d.tiler_features,"max_threads":d.max_threads,
        "thread_tls_alloc":d.thread_tls_alloc,"drm":d.drm_version,
        "timestamp_frequency":d.timestamp_frequency,"coherent":d.coherent,
        "syncobj":d.syncobj,"timeline":d.timeline,
        "texture_features":d.texture_features,
        "native_block_formats":formats::native(d),
    })
}

fn inspect(node: &Path, submit: bool) -> io::Result<Value> {
    let device = Device::open(node)?;
    let d = device.info();
    let mut report = metadata(node, &fs::read_to_string("/proc/sys/kernel/osrelease")?, d);
    if submit {
        let timeout = Duration::from_secs(5);
        report["js1_u64"] = json!(device.probe_write_value(timeout)?);
        report["js1_compute_u32"] = json!(device.probe_compute(timeout)?);
        report["js0_rgba8"] = json!(device.probe_clear(timeout)?);
        report["js0_tiled_mrt"] = json!(device.probe_tiled(timeout)?);
        report["triangle_pixels"] = json!(device.probe_triangle(timeout)?);
        report["linked_triangle_pixels"] = json!(device.probe_program(timeout)?);
        report["overlap_pixels"] = json!(device.probe_overlap(timeout)?);
        report["textured_pixels"] = json!(device.probe_texture(timeout)?);
        report["raster_pixels"] = json!(device.probe_raster(timeout)?);
        report["render_pass_pixels"] = json!(device.probe_render_pass(timeout)?);
        report["clip_coverage"] = json!(device.probe_clipping(timeout)?);
        let clock = device.probe_clock(timeout)?;
        report["timestamp"] = json!({"frequency_hz":clock.frequency_hz,"empty_ticks":clock.empty_ticks,
            "fragment_ticks":clock.fragment_ticks,"empty_ns":clock.empty_ns,
            "fragment_ns":clock.fragment_ns,"submissions":clock.submissions});
        if d.drm_version[1] >= 6 {
            report["js1_wb_u64"] = json!(device.probe_memory(MemoryKind::Cached, timeout)?);
        }
    }
    Ok(report)
}
fn node_name(s: &str) -> bool {
    s.strip_prefix("/dev/dri/renderD")
        .and_then(|n| n.parse::<u16>().ok())
        .is_some_and(|n| (128..=191).contains(&n) && s == format!("/dev/dri/renderD{n}"))
}
fn main() -> ExitCode {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let (node, submit, trig, run) = match args.as_slice() {
        [n] if node_name(n) => (n, false, false, None),
        [n, s] if node_name(n) && s == "--submit" => (n, true, false, None),
        [n, s, t] if node_name(n) && s == "--submit" && t == "--trig" => (n, true, true, None),
        [n, s, t, f, d, mode @ ..]
            if node_name(n)
                && s == "--submit"
                && matches!(t.as_str(), "--timeline" | "--untraced" | "--markers") =>
        {
            let Some(config) = timeline::Config::parse(t, f, d, mode) else {
                eprintln!(
                    "expected 1..=4096 frames at depth 1 or 2, or up to 1638 marked frames at depth 1, optional fresh, shared or split"
                );
                return ExitCode::from(2);
            };
            (n, true, false, Some(config))
        }
        _ => {
            eprintln!(
                "usage: g31-probe /dev/dri/renderD128 [--submit [--trig | (--timeline | --untraced | --markers) FRAMES DEPTH [fresh|shared|split]]]"
            );
            return ExitCode::from(2);
        }
    };
    let result = if let Some(config) = run {
        timeline::run(Path::new(node), config)
    } else if trig {
        let path = Path::new(node);
        Device::open(path).and_then(|device| {
            let mut value = metadata(
                path,
                &fs::read_to_string("/proc/sys/kernel/osrelease")?,
                device.info(),
            );
            value["trig_table_f32_bits"] =
                json!(device.probe_trig_table(Duration::from_secs(5))?.as_slice());
            Ok(value)
        })
    } else {
        inspect(Path::new(node), submit)
    };
    match result {
        Ok(v) => {
            println!("{}", json!({"probe":v,"submitted":submit,"exit":0}));
            ExitCode::SUCCESS
        }
        Err(e) => {
            let code = match e.kind() {
                io::ErrorKind::NotFound
                | io::ErrorKind::Unsupported
                | io::ErrorKind::PermissionDenied => 2,
                _ => 1,
            };
            println!(
                "{}",
                json!({"node":node,"submit_requested":submit,"error":e.to_string(),"exit":code})
            );
            ExitCode::from(code)
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn render_nodes_only() {
        for n in [
            "/dev/dri/card0",
            "/dev/dri/renderD192",
            "/dev/dri/renderD128/..",
            "/dev/dri/renderD0128",
            "/dev/null",
        ] {
            assert!(!node_name(n));
        }
        assert!(node_name("/dev/dri/renderD128"));
        assert!(node_name("/dev/dri/renderD191"));
    }
}
