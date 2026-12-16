//! Exercise both shader versions without submitting work in the CPU-only
//! recorder. Pixel evidence requires a separate, software-only ES context.
use super::{Context, Result, ensure, renderer};

fn summary(version: u16, recorded: bool) -> String {
    let (prefix, check) = if recorded {
        (
            "G31 record ",
            "no-device=invalid-operation pending=0 pixels=not-read",
        )
    } else {
        (
            "",
            "batches=3 dispatches=5 written=192 clipped=56 readbacks=18 sampled=672 guards=3936",
        )
    };
    format!("{prefix}images glsl={version} dst=2 local=4x2x1 levels=3 rejected=20 empty=3 {check}")
}

fn load_summary(version: u16, recorded: bool) -> String {
    let (prefix, check) = if recorded {
        ("G31 record ", "no-device=5 pending=0 pixels=not-read")
    } else {
        (
            "",
            "transforms=6 in-place=1 zero-rgb=65 written=291 clipped=93 sampled=672 guards=3936",
        )
    };
    format!("{prefix}loads glsl={version} src=1 dst=2 gain=0.25/1 empty=1 {check}")
}

fn indirect_summary(version: u16, recorded: bool) -> String {
    let (prefix, check) = if recorded {
        (
            "G31 record ",
            "cpu-args=9 invalid=6 exact-end=1 no-device=9+6 pending=0 pixels=not-read",
        )
    } else {
        (
            "",
            "producers=9 gpu-words=19 host-words=8 arg-guards=133 transforms=6 \
             zero-rgb=65 written=291 clipped=93 sampled=672 guards=3936",
        )
    };
    format!("{prefix}indirect-images glsl={version} src=1 dst=2 empty=3 {check}")
}

pub(super) fn recorded(log: &str) -> Result<()> {
    let expected = [
        summary(320, true),
        load_summary(320, true),
        indirect_summary(320, true),
        summary(310, true),
        load_summary(310, true),
        indirect_summary(310, true),
        "G31 record image stores verified shaders=6".into(),
    ];
    ensure!(log.lines().eq(expected), "incomplete image store recording");
    Ok(())
}

pub(super) fn reference(log: &str, bits: &str, es31: bool) -> Result<()> {
    let (profile, version) = if es31 {
        ("GLES 3.1", 310)
    } else {
        ("GLES", 320)
    };
    let mut lines = log.lines();
    renderer(
        lines.next().context("missing image store renderer")?,
        profile,
        bits,
    )?;
    ensure!(
        lines.eq([
            summary(version, false),
            load_summary(version, false),
            indirect_summary(version, false),
            "image stores verified profiles=1".into()
        ]),
        "invalid image store result for GLSL ES {version}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const CPU:&str="G31 record images glsl=320 dst=2 local=4x2x1 levels=3 rejected=20 empty=3 no-device=invalid-operation pending=0 pixels=not-read
G31 record loads glsl=320 src=1 dst=2 gain=0.25/1 empty=1 no-device=5 pending=0 pixels=not-read
G31 record indirect-images glsl=320 src=1 dst=2 empty=3 cpu-args=9 invalid=6 exact-end=1 no-device=9+6 pending=0 pixels=not-read
G31 record images glsl=310 dst=2 local=4x2x1 levels=3 rejected=20 empty=3 no-device=invalid-operation pending=0 pixels=not-read
G31 record loads glsl=310 src=1 dst=2 gain=0.25/1 empty=1 no-device=5 pending=0 pixels=not-read
G31 record indirect-images glsl=310 src=1 dst=2 empty=3 cpu-args=9 invalid=6 exact-end=1 no-device=9+6 pending=0 pixels=not-read
G31 record image stores verified shaders=6";
    const GL:&str="CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
images glsl=320 dst=2 local=4x2x1 levels=3 rejected=20 empty=3 batches=3 dispatches=5 written=192 clipped=56 readbacks=18 sampled=672 guards=3936
loads glsl=320 src=1 dst=2 gain=0.25/1 empty=1 transforms=6 in-place=1 zero-rgb=65 written=291 clipped=93 sampled=672 guards=3936
indirect-images glsl=320 src=1 dst=2 empty=3 producers=9 gpu-words=19 host-words=8 arg-guards=133 transforms=6 zero-rgb=65 written=291 clipped=93 sampled=672 guards=3936
image stores verified profiles=1";
    const ES31:&str="CPU reference GLES 3.1 vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
images glsl=310 dst=2 local=4x2x1 levels=3 rejected=20 empty=3 batches=3 dispatches=5 written=192 clipped=56 readbacks=18 sampled=672 guards=3936
loads glsl=310 src=1 dst=2 gain=0.25/1 empty=1 transforms=6 in-place=1 zero-rgb=65 written=291 clipped=93 sampled=672 guards=3936
indirect-images glsl=310 src=1 dst=2 empty=3 producers=9 gpu-words=19 host-words=8 arg-guards=133 transforms=6 zero-rgb=65 written=291 clipped=93 sampled=672 guards=3936
image stores verified profiles=1";

    #[test]
    fn empty_dispatches_and_nonempty_rejection_do_not_count_as_pixels() {
        recorded(CPU).unwrap();
        assert!(recorded(&format!("{CPU}\n{CPU}")).is_err());
        for key in [
            "glsl=310",
            "dst=2",
            "local=",
            "levels=",
            "rejected=",
            "empty=",
            "no-device=",
            "pending=0",
            "not-read",
            "shaders=6",
            "loads glsl=310",
            "src=1",
            "no-device=5",
            "indirect-images glsl=310",
            "cpu-args=9",
            "invalid=6",
            "exact-end=1",
            "no-device=9+6",
            "gain=0.25/1",
        ] {
            assert!(recorded(&CPU.replacen(key, "", 1)).is_err(), "{key}");
        }
    }

    #[test]
    fn indirect_scene_cannot_reuse_direct_or_host_only_evidence() {
        for (log, old) in [(GL, false), (ES31, true)] {
            let mut lines = log.lines().collect::<Vec<_>>();
            for replacement in [
                lines[2],
                CPU.lines().nth(if old { 5 } else { 2 }).unwrap(),
                "",
            ] {
                lines[3] = replacement;
                assert!(reference(&lines.join("\n"), "128", old).is_err());
            }
        }
    }

    #[test]
    fn clipped_edges_and_unwritten_texels_require_both_versions() {
        for (data, old) in [(GL, false), (ES31, true)] {
            reference(data, "128", old).unwrap();
            reference(&data.replace("128 bits", "256 bits"), "256", old).unwrap();
            assert!(reference(data, "256", old).is_err());
            assert!(reference(data, "128", !old).is_err());
            assert!(reference(CPU, "128", old).is_err());
            assert!(recorded(data).is_err());
            assert!(reference(&format!("{data}\n{data}"), "128", old).is_err());
            for token in [
                "llvmpipe",
                "glsl=",
                "dst=",
                "rejected=",
                "empty=",
                "batches=",
                "dispatches=",
                "written=",
                "clipped=",
                "readbacks=",
                "sampled=",
                "transforms=6",
                "indirect-images",
                "producers=9",
                "gpu-words=19",
                "host-words=8",
                "arg-guards=133",
                "in-place=1",
                "zero-rgb=65",
                "written=291",
                "clipped=93",
                "gain=0.25/1",
                "src=1",
                "guards=",
                "profiles=",
            ] {
                assert!(
                    reference(&data.replacen(token, "", 1), "128", old).is_err(),
                    "{token}"
                );
            }
        }
    }
}
