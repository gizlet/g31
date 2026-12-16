//! Accept new buffer names only in the GL core reference. Even then the
//! application verifies the original and replacement pixels separately.
use super::{Context, Result, ensure, renderer};

pub(super) fn recorded(log: &str) -> Result<()> {
    verify(log, None, &["GL core", "GLES", "GL compat"])
}

pub(super) fn reference(log: &str, bits: &str, compat: bool) -> Result<()> {
    let profiles: &[&str] = if compat {
        &["GL compat"]
    } else {
        &["GL core", "GLES"]
    };
    verify(log, Some(bits), profiles)
}

fn verify(log: &str, bits: Option<&str>, profiles: &[&str]) -> Result<()> {
    let mut lines = log.lines();
    let (prefix, result) = if bits.is_some() {
        ("", "pixels=256")
    } else {
        ("G31 record ", "pending=1 pixels=not-read")
    };
    for &profile in profiles {
        if let Some(width) = bits {
            renderer(
                lines.next().context("missing texture buffer renderer")?,
                profile,
                width,
            )?;
        }
        let ranges = if profile == "GLES" { 2 } else { 0 };
        let expected = format!(
            "{prefix}selector {profile} formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges={ranges} picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 {result}"
        );
        let observed = lines.next().context("missing texture selector result")?;
        ensure!(
            observed == expected
                || (bits.is_some()
                    && profile == "GL core"
                    && observed == expected.replace("name=reused", "name=fresh")),
            "invalid {profile} texture selector result {observed}"
        );
    }
    let end = format!(
        "{prefix}texture selectors verified profiles={}",
        profiles.len()
    );
    ensure!(
        lines.next() == Some(end.as_str()) && lines.next().is_none(),
        "missing or duplicated texture selector results"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const GL:&str="CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
selector GL core formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 pixels=256
CPU reference GLES vendor=Mesa/X.org renderer=llvmpipe (LLVM, 128 bits)
selector GLES formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=2 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 pixels=256
texture selectors verified profiles=2";
    const COMPAT:&str="CPU reference GL compat vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
selector GL compat formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 pixels=256
texture selectors verified profiles=1";
    const CPU:&str="G31 record selector GL core formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 pending=1 pixels=not-read
G31 record selector GLES formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=2 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 pending=1 pixels=not-read
G31 record selector GL compat formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 pending=1 pixels=not-read
G31 record texture selectors verified profiles=3";

    #[test]
    fn reference_requires_all_views_and_exact_profile_order() {
        for (data, legacy) in [(GL, false), (COMPAT, true)] {
            reference(data, "128", legacy).unwrap();
            reference(&data.replace("128 bits", "256 bits"), "256", legacy).unwrap();
            assert!(reference(data, "256", legacy).is_err());
            assert!(reference(data, "128", !legacy).is_err());
            assert!(reference(&format!("{data}\n{data}"), "128", legacy).is_err());
            for k in [
                "llvmpipe",
                "formats=",
                "draws=",
                "instances=",
                "ranges=",
                "picks=",
                "orphan=",
                "reattach=",
                "name=",
                "ubo=",
                "pixels=",
                "profiles=",
            ] {
                assert!(
                    reference(&data.replacen(k, "", 1), "128", legacy).is_err(),
                    "{k}"
                );
            }
            assert!(recorded(data).is_err());
        }
        reference(&GL.replacen("name=reused", "name=fresh", 1), "128", false).unwrap();
        assert!(reference(&GL.replace("name=reused", "name=fresh"), "128", false).is_err());
        assert!(reference(&COMPAT.replace("name=reused", "name=fresh"), "128", true).is_err());
        assert!(reference(&GL.replace("ranges=2", "ranges=0"), "128", false).is_err());
    }

    #[test]
    fn record_requires_all_owners_and_cannot_claim_pixels() {
        recorded(CPU).unwrap();
        assert!(reference(CPU, "128", false).is_err());
        for (from, to) in [
            ("pending=1", "pending=0"),
            ("not-read", "256"),
            ("name=reused", "name=fresh"),
            ("GL compat", "GL core"),
            ("orphan=4-5", "orphan=4-4"),
            ("profiles=3", "profiles=2"),
        ] {
            assert!(recorded(&CPU.replacen(from, to, 1)).is_err(), "{from}");
        }
        assert!(recorded(&format!("{CPU}\n{CPU}")).is_err());
    }
}
