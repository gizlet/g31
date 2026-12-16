//! Verify compute readback and reflection from the staged EGL application.
//! The ES 3.1 run omits the ES 3.2 fma and image atomic shaders.
use super::{Context, Result, ensure};
use std::str::Lines;

fn expect(log: &mut Lines<'_>, wanted: &str) -> Result<()> {
    let line = log.next();
    ensure!(line == Some(wanted), "expected {wanted}, got {line:?}");
    Ok(())
}

fn block(log: &mut Lines<'_>, name: &str, field: &str, slot: u8, allow_zero: bool) -> Result<()> {
    let line = log.next().context("missing compute block")?;
    // llvmpipe can pad a one-word minimum buffer to 16 bytes. Some versions
    // omit stage flags for anonymous blocks or a discarded atomic result.
    let size = if line.contains(" dataSize=16 ") {
        16
    } else {
        4
    };
    let stage = u8::from(!allow_zero || !line.ends_with("compute=0"));
    ensure!(
        line == format!(
            "{name} binding={slot} dataSize={size} active=1 variable=0 compute={stage}"
        ),
        "unexpected compute block {line}"
    );
    let ty = if name == "Results" {
        "0x1406"
    } else {
        "0x1405"
    };
    expect(
        log,
        &format!(
            "  {field}[0] type={ty} size=0 offset=0 stride=4 block=0 topSize=1 topStride=0 compute={stage}"
        ),
    )
}

fn dispatch(log: &mut Lines<'_>, width: usize, indirect: bool) -> Result<()> {
    let (kind, groups) = if indirect {
        ("indirect", 5)
    } else {
        ("direct", 3)
    };
    let count = groups * width;
    expect(
        log,
        &format!("  {kind} groups={groups} local={width} words={count} guards=16+17 matched"),
    )
}

pub(super) fn reference(text: &str, bits: &str, es31: bool) -> Result<()> {
    let mut log = text.lines();
    let provider = log.next().context("missing EGL compute renderer")?;
    ensure!(
        ["Mesa", "Mesa/X.org"]
            .into_iter()
            .any(|vendor| provider.starts_with(&format!(
                "CPU reference EGL=Mesa Project GL={vendor} renderer=llvmpipe ("
            )))
            && provider.ends_with(&format!(", {bits} bits)")),
        "unexpected compute renderer {provider}"
    );
    block(&mut log, "Output", "Output.value", 2, false)?;
    for indirect in [false, true] {
        expect(&mut log, "  factor location=1 type=0x1405")?;
        expect(&mut log, "  bias location=4 type=0x1405")?;
        dispatch(&mut log, 32, indirect)?;
    }
    expect(
        &mut log,
        "  generated indirect groups=1/5/0/2, mixed arguments and preserved suffix verified",
    )?;
    for _ in 0..8 {
        block(&mut log, "Output", "Output.value", 2, false)?;
        expect(&mut log, "  step location=4 type=0x1405")?;
    }
    block(&mut log, "Output", "Output.value", 2, true)?;
    let version = if es31 { 310 } else { 320 };
    expect(
        &mut log,
        &format!(
            "atomics glsl={version} local=7 binding=2 offset=64 ops=8 returned=287 discarded=21 \
         indirect=0/5/2/1 wraps=1 cas=245 guards=16+17 args=matched"
        ),
    )?;
    if !es31 {
        for storage in ["R32UI", "RGBA8"] {
            expect(
                &mut log,
                &format!(
                    "image-atomics glsl=320 storage={storage} view=R32UI unit=3 mip=1 xy=2,1 \
                 ops=8 returned=287 discarded=21 queries=3 invalid=6 indirect=0/5/2/1 \
                 args=matched guards=1798 pixels=2576 final=245"
                ),
            )?;
        }
    }
    for (storage, counter, pixels) in [
        ("SSBO", "int", 0),
        ("R32I", "R32I", 1792),
        ("RGBA8", "R32I", 1792),
    ] {
        if es31 && storage != "SSBO" {
            continue;
        }
        expect(
            &mut log,
            &format!(
                "signed-atomics glsl={version} storage={storage} counter={counter} local=7 \
                 offset=64 ops=8 returned=245 discarded=14 queries=1 indirect=0/5 \
                 args=matched guards=1194 pixels={pixels} final=-16777217"
            ),
        )?;
    }
    if !es31 {
        block(&mut log, "Results", "pixels", 1, true)?;
        let mut bias = None;
        for indirect in [false, true] {
            expect(&mut log, "  x location=2 type=0x1406")?;
            expect(&mut log, "  y location=3 type=0x1406")?;
            // The float bias has an implicit location, unlike the uint bias.
            let location = log
                .next()
                .and_then(|s| s.strip_prefix("  bias location="))
                .and_then(|s| s.strip_suffix(" type=0x1406"))
                .and_then(|s| s.parse::<u32>().ok())
                .context("missing fma bias")?;
            ensure!(
                !matches!(location, 2 | 3) && *bias.get_or_insert(location) == location,
                "inconsistent fma bias"
            );
            dispatch(&mut log, 64, indirect)?;
        }
    }
    block(&mut log, "Tiles", "cells", 0, true)?;
    for indirect in [false, true] {
        dispatch(&mut log, 7, indirect)?;
    }
    expect(&mut log, "llvmpipe compute reference passed")?;
    ensure!(log.next().is_none(), "unexpected trailing compute results");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const BLOCK: &str = "Output binding=2 dataSize=16 active=1 variable=0 compute=1
  Output.value[0] type=0x1405 size=0 offset=0 stride=4 block=0 topSize=1 topStride=0 compute=1\n";
    const MAIN: &str = "  factor location=1 type=0x1405
  bias location=4 type=0x1405
  direct groups=3 local=32 words=96 guards=16+17 matched
  factor location=1 type=0x1405
  bias location=4 type=0x1405
  indirect groups=5 local=32 words=160 guards=16+17 matched
  generated indirect groups=1/5/0/2, mixed arguments and preserved suffix verified\n";
    const IMAGES: &str = "image-atomics glsl=320 storage=R32UI view=R32UI unit=3 mip=1 xy=2,1 ops=8 returned=287 discarded=21 queries=3 invalid=6 indirect=0/5/2/1 args=matched guards=1798 pixels=2576 final=245
image-atomics glsl=320 storage=RGBA8 view=R32UI unit=3 mip=1 xy=2,1 ops=8 returned=287 discarded=21 queries=3 invalid=6 indirect=0/5/2/1 args=matched guards=1798 pixels=2576 final=245\n";
    const SIGNED_SSBO: &str = "storage=SSBO counter=int local=7 offset=64 ops=8 returned=245 discarded=14 queries=1 indirect=0/5 args=matched guards=1194 pixels=0 final=-16777217";
    const SIGNED_IMAGES:&str="signed-atomics glsl=320 storage=R32I counter=R32I local=7 offset=64 ops=8 returned=245 discarded=14 queries=1 indirect=0/5 args=matched guards=1194 pixels=1792 final=-16777217
signed-atomics glsl=320 storage=RGBA8 counter=R32I local=7 offset=64 ops=8 returned=245 discarded=14 queries=1 indirect=0/5 args=matched guards=1194 pixels=1792 final=-16777217\n";
    const FMA: &str = "Results binding=1 dataSize=16 active=1 variable=0 compute=0
  pixels[0] type=0x1406 size=0 offset=0 stride=4 block=0 topSize=1 topStride=0 compute=0
  x location=2 type=0x1406
  y location=3 type=0x1406
  bias location=0 type=0x1406
  direct groups=3 local=64 words=192 guards=16+17 matched
  x location=2 type=0x1406
  y location=3 type=0x1406
  bias location=0 type=0x1406
  indirect groups=5 local=64 words=320 guards=16+17 matched\n";
    const END: &str = "Tiles binding=0 dataSize=16 active=1 variable=0 compute=0
  cells[0] type=0x1405 size=0 offset=0 stride=4 block=0 topSize=1 topStride=0 compute=0
  direct groups=3 local=7 words=21 guards=16+17 matched
  indirect groups=5 local=7 words=35 guards=16+17 matched
llvmpipe compute reference passed";

    fn sample(es31: bool) -> String {
        let mut s = format!(
            "CPU reference EGL=Mesa Project GL=Mesa renderer=llvmpipe (LLVM, 128 bits)\n{BLOCK}{MAIN}"
        );
        s.push_str(&format!("{BLOCK}  step location=4 type=0x1405\n").repeat(8));
        s.push_str(&BLOCK.replace("compute=1", "compute=0"));
        s.push_str(&format!("atomics glsl={} local=7 binding=2 offset=64 ops=8 returned=287 discarded=21 indirect=0/5/2/1 wraps=1 cas=245 guards=16+17 args=matched\n",if es31 {310}else{320}));
        if !es31 {
            s.push_str(IMAGES);
        }
        let version = if es31 { 310 } else { 320 };
        s.push_str(&format!("signed-atomics glsl={version} {SIGNED_SSBO}\n"));
        if !es31 {
            s.push_str(SIGNED_IMAGES);
            s.push_str(FMA);
        }
        s.push_str(END);
        s
    }

    #[test]
    fn image_atomics_require_both_views_and_core_es_32() {
        let s = sample(false);
        for token in [
            "storage=R32UI",
            "storage=RGBA8",
            "view=R32UI",
            "unit=3",
            "mip=1",
            "xy=2,1",
            "queries=3",
            "invalid=6",
            "guards=1798",
            "pixels=2576",
            "final=245",
        ] {
            assert!(
                reference(&s.replacen(token, "", 1), "128", false).is_err(),
                "{token}"
            );
        }
        assert!(reference(&s.replace("storage=RGBA8", "storage=R32UI"), "128", false).is_err());
        assert!(
            reference(
                &sample(true).replace(END, &format!("{IMAGES}{END}")),
                "128",
                true
            )
            .is_err()
        );
    }

    #[test]
    fn signed_atomics_need_the_exact_result_and_both_image_formats() {
        for es31 in [true, false] {
            let log = sample(es31);
            for field in [
                "counter=int",
                "returned=245",
                "discarded=14",
                "queries=1",
                "indirect=0/5",
                "guards=1194",
                "pixels=0",
                "final=-16777217",
            ] {
                assert!(
                    reference(&log.replacen(field, "", 1), "128", es31).is_err(),
                    "{field}"
                );
            }
            assert!(reference(&log.replace("-16777217", "-16777216"), "128", es31).is_err());
        }
        let es32 = sample(false);
        for (from, to) in [
            ("storage=R32I ", "storage=RGBA8 "),
            ("counter=R32I", "counter=R32UI"),
            ("pixels=1792", "pixels=0"),
        ] {
            assert!(
                reference(&es32.replacen(from, to, 1), "128", false).is_err(),
                "{from}"
            );
        }
        let wrong = sample(true).replace(END, &format!("{SIGNED_IMAGES}{END}"));
        assert!(reference(&wrong, "128", true).is_err());
    }

    #[test]
    fn require_every_dispatch_and_reflection_in_each_profile() {
        for es31 in [false, true] {
            let s = sample(es31);
            reference(&s, "128", es31).unwrap();
            reference(
                &s.replace("128 bits", "256 bits")
                    .replace("dataSize=16", "dataSize=4")
                    .replace("compute=0", "compute=1"),
                "256",
                es31,
            )
            .unwrap();
            assert!(reference(&s, "256", es31).is_err());
            assert!(reference(&s, "128", !es31).is_err());
            assert!(reference(&format!("{s}\n{s}"), "128", es31).is_err());
            for line in s.lines() {
                assert!(
                    reference(&s.replacen(line, "", 1), "128", es31).is_err(),
                    "{line}"
                );
            }
            for word in [
                "ops=8",
                "step location=4",
                "returned=287",
                "discarded=21",
                "cas=245",
                "indirect=0/5/2/1",
                "wraps=1",
                "args=matched",
                "guards=16+17",
            ] {
                assert!(
                    reference(&s.replacen(word, "", 1), "128", es31).is_err(),
                    "{word}"
                );
            }
        }
    }
}
