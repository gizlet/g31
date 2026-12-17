//! llvmpipe only. Each mask is a measured per-texel query result.
//! The application also checks a mixed draw and five full pixel grids.
use super::{Context, Result, ensure, renderer};

pub(super) fn reference(log: &str, bits: &str) -> Result<()> {
    // Plain copy, zero, 127, three cuts through 128 inclusive, three
    // above, one, all killed, three test enables, three fails, copy.
    // Then <=, >, >=, ==, !=, OR and two ifs at -1, 0 and +1 ULP.
    let masks = concat!(
        "fffffedcdcdc9898981000dcdcdc000000ff",
        "dc9898",
        "236767",
        "232367",
        "ffbbff",
        "004400",
        "004400",
        "004400",
    );
    ensure!(matches!(bits, "128" | "256"), "unexpected discard width");
    let mut lines = log.lines();
    for profile in ["GL core", "GLES"] {
        let provider = lines.next().context("missing discard renderer")?;
        provider_line(provider, profile, bits)?;
        let summary = format!(
            "discard {profile} highp RGBA8+D24S8 scenes=39 queries=351 true=163 false=188 \
             pixels=49920 masks={masks}"
        );
        ensure!(
            lines.next() == Some(&summary),
            "missing or invalid {profile} discard result"
        );
    }
    ensure!(
        lines.next() == Some("fragment discard verified profiles=2") && lines.next().is_none(),
        "missing or duplicate fragment discard results"
    );
    Ok(())
}

#[test]
fn discard_requires_both_profiles_measured_masks_and_matching_width() {
    for (bits, other) in [("128", "256"), ("256", "128")] {
        let log = format!(
            "CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, {bits} bits)\n\
             discard GL core highp RGBA8+D24S8 scenes=39 queries=351 true=163 false=188 pixels=49920 masks=fffffedcdcdc9898981000dcdcdc000000ffdc9898236767232367ffbbff004400004400004400\n\
             CPU reference GLES vendor=Mesa/X.org renderer=llvmpipe (LLVM 19.1.7, {bits} bits)\n\
             discard GLES highp RGBA8+D24S8 scenes=39 queries=351 true=163 false=188 pixels=49920 masks=fffffedcdcdc9898981000dcdcdc000000ffdc9898236767232367ffbbff004400004400004400\n\
             fragment discard verified profiles=2\n"
        );
        reference(&log, bits).unwrap();
        reference(&log.replace("19.1.7", "21.0.0git"), bits).unwrap();
        assert!(reference(&log, other).is_err());
        for line in log.lines() {
            let row = format!("{line}\n");
            assert!(reference(&log.replace(&row, ""), bits).is_err());
            assert!(reference(&log.replace(&row, &row.repeat(2)), bits).is_err());
            assert!(reference(&log.replace(&row, &format!("{line}{line}\n")), bits).is_err());
        }
        for (field, bad) in [
            ("llvmpipe", "hardware"),
            ("19.1.7", "19.1.7, 256 bits), extra"),
            ("19.1.7", "19..7"),
            ("19.1.7", "19.1.7 extra"),
            ("19.1.7", "LLVM"),
            ("19.1.7", "unknown"),
            ("19.1.7", ""),
            ("ffbbff", "ffffff"),
            ("004400", "000000"),
            ("GL core", "GLES"),
            ("discard GLES", "discard GL core"),
            ("highp", "mediump"),
            ("D24S8", "D24"),
            ("scenes=39", "scenes=17"),
            ("queries=351", "queries=161"),
            ("true=163", "true=84"),
            ("false=188", "false=78"),
            ("pixels=49920", "pixels=23039"),
            ("dcdcdc98", "dcdc9898"),
            ("profiles=2", "profiles=1"),
        ] {
            assert!(
                reference(&log.replacen(field, bad, 1), bits).is_err(),
                "{field}"
            );
        }
    }
}

fn provider_line(provider: &str, profile: &str, bits: &str) -> Result<()> {
    renderer(provider, profile, bits)?;
    let (_, device) = provider
        .split_once(" renderer=")
        .context("missing renderer")?;
    let version = device
        .strip_prefix("llvmpipe (LLVM ")
        .and_then(|v| v.strip_suffix(&format!(", {bits} bits)")))
        .context("missing LLVM version or vector width")?;
    let release = version.strip_suffix("git").unwrap_or(version);
    ensure!(
        !release.starts_with('0')
            && release.split('.').count() <= 3
            && release
                .split('.')
                .all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())),
        "invalid {profile} LLVM version {version}"
    );
    Ok(())
}

pub(super) fn alpha(log: &str, bits: &str, compat: bool) -> Result<()> {
    ensure!(matches!(bits, "128" | "256"), "unexpected alpha width");
    let mut lines = log.lines();
    let profiles: &[&str] = if compat {
        &["GL compat"]
    } else {
        &["GL core", "GLES"]
    };
    for &profile in profiles {
        provider_line(
            lines.next().context("missing alpha renderer")?,
            profile,
            bits,
        )?;
    }
    if compat {
        let raw = lines
            .next()
            .and_then(|s| s.strip_prefix("stack ENABLE+CURRENT depth="))
            .and_then(|s| s.strip_suffix(" replay=1 nested=1 units=2 raised=overflow/underflow"))
            .context("incomplete legacy attribute stack results")?;
        let depth: u32 = raw.parse().context("invalid attribute stack depth")?;
        ensure!(
            depth.to_string() == raw && (16..=1024).contains(&depth),
            "invalid stack depth {raw}"
        );
        ensure!(
            lines.next()
                == Some(
                    "legacy alpha comparisons=8 samples=0/256 depth=kept stencil=kept texture=2 glsl=2"
                ),
            "invalid legacy alpha results"
        );
    }
    let end = format!("legacy alpha verified profiles={}", profiles.len());
    ensure!(
        lines.next() == Some(end.as_str()) && lines.next().is_none(),
        "incomplete or extra alpha records"
    );
    Ok(())
}

#[test]
fn alpha_checks_both_context_modes_and_depth_results() {
    for bits in ["128", "256"] {
        let renderer = |profile| {
            format!(
                "CPU reference {profile} vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, {bits} bits)\n"
            )
        };
        let modern = renderer("GL core") + &renderer("GLES") + "legacy alpha verified profiles=2\n";
        let legacy = renderer("GL compat")
            + "stack ENABLE+CURRENT depth=16 replay=1 nested=1 units=2 raised=overflow/underflow\n"
            + "legacy alpha comparisons=8 samples=0/256 depth=kept stencil=kept texture=2 glsl=2\nlegacy alpha verified profiles=1\n";
        for (text, compat) in [(&modern, false), (&legacy, true)] {
            alpha(text, bits, compat).unwrap();
            assert!(alpha(text, bits, !compat).is_err());
            assert!(alpha(&text.repeat(2), bits, compat).is_err());
            assert!(alpha(&text.replace("llvmpipe", "other"), bits, compat).is_err());
        }
        for wrong in ["0", "15", "016", "1025", "16 ", "+16"] {
            assert!(
                alpha(
                    &legacy.replace("depth=16", &format!("depth={wrong}")),
                    bits,
                    true
                )
                .is_err()
            );
        }
        for key in [
            "ENABLE+CURRENT",
            "replay=1",
            "nested=1",
            "units=2",
            "overflow/underflow",
            "comparisons=8",
            "samples=0/256",
            "depth=kept",
            "stencil=kept",
            "texture=2",
            "glsl=2",
        ] {
            assert!(alpha(&legacy.replace(key, "?"), bits, true).is_err());
        }
    }
}

// Generated by the software comparison, never a qualification record.
pub(super) fn occlusion(log: &str, bits: &str, compat: bool) -> Result<()> {
    ensure!(matches!(bits, "128" | "256"), "unexpected occlusion width");
    let mut lines = log.lines();
    let profiles: &[&str] = if compat {
        &["GL compat"]
    } else {
        &["GL core", "GLES"]
    };
    for &profile in profiles {
        provider_line(
            lines.next().context("missing occlusion renderer")?,
            profile,
            bits,
        )?;
        let summary = match profile {
            "GL core" => {
                "occlusion GL core queries=14 positive=7 negative=7 pixels=1024 depth=271/1084 mask=30/0 cross=621 sparse=1 clear=0 covered=6 reissue=0 availability=ordered"
            }
            "GLES" => {
                "occlusion GLES queries=13 positive=7 negative=6 pixels=1024 depth=true/true mask=true/false cross=true sparse=1 clear=0 covered=true reissue=0 availability=ordered"
            }
            _ => {
                "occlusion GL compat queries=10 positive=5 negative=5 pixels=768 depth=271/1084 mask=skipped cross=621 sparse=1 clear=0 covered=6 reissue=0 availability=ordered"
            }
        };
        ensure!(
            lines.next() == Some(summary),
            "invalid {profile} occlusion results"
        );
    }
    let end = format!("occlusion verified profiles={}", profiles.len());
    ensure!(
        lines.next() == Some(end.as_str()) && lines.next().is_none(),
        "incomplete or extra occlusion records"
    );
    Ok(())
}

#[test]
fn occlusion_checks_real_coverage_reuse_order_and_renderer() {
    for bits in ["128", "256"] {
        let input = format!(
            "CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, {bits} bits)\n\
            occlusion GL core queries=14 positive=7 negative=7 pixels=1024 depth=271/1084 mask=30/0 cross=621 sparse=1 clear=0 covered=6 reissue=0 availability=ordered\n\
            CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, {bits} bits)\n\
            occlusion GLES queries=13 positive=7 negative=6 pixels=1024 depth=true/true mask=true/false cross=true sparse=1 clear=0 covered=true reissue=0 availability=ordered\n\
            occlusion verified profiles=2\n"
        );
        let compat = format!(
            "CPU reference GL compat vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, {bits} bits)\n\
            occlusion GL compat queries=10 positive=5 negative=5 pixels=768 depth=271/1084 mask=skipped cross=621 sparse=1 clear=0 covered=6 reissue=0 availability=ordered\n\
            occlusion verified profiles=1\n"
        );
        for (text, legacy) in [(&input, false), (&compat, true)] {
            occlusion(text, bits, legacy).unwrap();
            assert!(occlusion(text, bits, !legacy).is_err());
            assert!(occlusion(&text.repeat(2), bits, legacy).is_err());
            for key in [
                "LLVM ",
                "bits)",
                "cross=621",
                "covered=6",
                "reissue=0",
                "availability=ordered",
                "1084",
                "profiles=",
            ] {
                assert!(text.contains(key));
                assert!(
                    occlusion(&text.replacen(key, "?", 1), bits, legacy).is_err(),
                    "{key}"
                );
            }
        }
        for key in [
            "mask=30/0",
            "mask=true/false",
            "covered=true",
            "cross=true",
            "GL core",
            "GLES",
        ] {
            assert!(input.contains(key));
            assert!(occlusion(&input.replacen(key, "?", 1), bits, false).is_err());
        }
    }
}
