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
        renderer(provider, profile, bits)?;
        let (_, device) = provider
            .split_once(" renderer=")
            .context("missing discard renderer")?;
        let version = device
            .strip_prefix("llvmpipe (LLVM ")
            .and_then(|v| v.strip_suffix(&format!(", {bits} bits)")))
            .context("missing discard LLVM version or vector width")?;
        let release = version.strip_suffix("git").unwrap_or(version);
        ensure!(
            !release.starts_with('0')
                && release.split('.').count() <= 3
                && release
                    .split('.')
                    .all(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit())),
            "invalid {profile} discard LLVM version {version}"
        );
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
