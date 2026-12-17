//! Accept new buffer names only in the GL core reference. Even then the
//! application verifies the original and replacement pixels separately.
use super::{Context, Result, ensure, renderer};

enum Selector {
    Texture,
    Flat,
    Integer,
}

pub(super) fn recorded(log: &str) -> Result<()> {
    verify(log, None, false, Selector::Texture)
}

pub(super) fn reference(log: &str, bits: &str, compat: bool) -> Result<()> {
    verify(log, Some(bits), compat, Selector::Texture)
}

pub(super) fn flat_recorded(log: &str) -> Result<()> {
    verify(log, None, false, Selector::Flat)
}

pub(super) fn flat_reference(log: &str, bits: &str, compat: bool) -> Result<()> {
    verify(log, Some(bits), compat, Selector::Flat)
}

pub(super) fn integer_recorded(log: &str) -> Result<()> {
    verify(log, None, false, Selector::Integer)
}

pub(super) fn integer_reference(log: &str, bits: &str, compat: bool) -> Result<()> {
    verify(log, Some(bits), compat, Selector::Integer)
}

fn verify(log: &str, bits: Option<&str>, compat: bool, selector: Selector) -> Result<()> {
    let profiles: &[&str] = match (bits, compat) {
        (None, _) => &["GL core", "GLES", "GL compat"],
        (Some(_), true) => &["GL compat"],
        (Some(_), false) => &["GL core", "GLES"],
    };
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
        if let Selector::Integer = selector {
            let (formats, draws) = if profile == "GLES" { (10, 20) } else { (9, 18) };
            for ty in ["int", "uint"] {
                let expected = format!(
                    "{prefix}integers {profile} type={ty} formats={formats} draws={draws} coordinates=literal/ubo/flat bits=8/16/32 alpha=default {result}"
                );
                ensure!(
                    lines.next() == Some(expected.as_str()),
                    "missing or invalid {profile} {ty} buffer texels"
                );
            }
            for operation in [
                "type=int format=R32I op=add/mul/sub",
                "type=uint format=R32UI op=shift/mask",
            ] {
                let expected = format!(
                    "{prefix}integer words {profile} {operation} draws=16 picks=1/2 updates=3+2+3 {result}"
                );
                ensure!(
                    lines.next() == Some(expected.as_str()),
                    "missing or invalid {profile} packed integer result {operation}"
                );
            }
            continue;
        }
        if let Selector::Flat = selector {
            let (convention, rejected) = if profile == "GL core" {
                ("last/first/last", 5)
            } else {
                ("last/last/last", 4)
            };
            for (delta, rejected, limits) in [
                (0, rejected, ""),
                (
                    2,
                    rejected + 1,
                    " texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16",
                ),
            ] {
                let expected = format!(
                    "{prefix}flat {profile} delta={delta} draws=3 instances=2+2+1 restart=255 convention={convention} stride=16 offset=12 rejected={rejected}{limits} {result}"
                );
                ensure!(
                    lines.next() == Some(expected.as_str()),
                    "missing or invalid {profile} flat selector with delta {delta}"
                );
            }
            continue;
        }
        let ranges = if profile == "GLES" { 2 } else { 0 };
        let expected = format!(
            "{prefix}selector {profile} formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges={ranges} picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 {result}"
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
    let name = match selector {
        Selector::Texture => "texture selectors",
        Selector::Flat => "flat selectors",
        Selector::Integer => "integer texels",
    };
    let end = format!("{prefix}{name} verified profiles={}", profiles.len());
    ensure!(
        lines.next() == Some(end.as_str()) && lines.next().is_none(),
        "missing or duplicated {name} results"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    const GL:&str="CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
selector GL core formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 pixels=256
CPU reference GLES vendor=Mesa/X.org renderer=llvmpipe (LLVM, 128 bits)
selector GLES formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=2 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 pixels=256
texture selectors verified profiles=2";
    const COMPAT:&str="CPU reference GL compat vendor=Mesa renderer=llvmpipe (LLVM, 128 bits)
selector GL compat formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 pixels=256
texture selectors verified profiles=1";
    const CPU:&str="G31 record selector GL core formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 pending=1 pixels=not-read
G31 record selector GLES formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=2 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 pending=1 pixels=not-read
G31 record selector GL compat formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=0 picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=reused ubo=320 extent=3/9/5/3 final=13 pending=1 pixels=not-read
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
                "extent=3/9/5/3",
                "final=13",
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
            ("extent=3/9/5/3", "extent=3/5/5/3"),
            ("final=13", "final=3"),
            ("profiles=3", "profiles=2"),
        ] {
            assert!(recorded(&CPU.replacen(from, to, 1)).is_err(), "{from}");
        }
        assert!(recorded(&format!("{CPU}\n{CPU}")).is_err());
    }

    #[test]
    fn flat_requires_both_instance_offsets_and_each_profiles_own_convention() {
        const REF: &str = "CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
flat GL core delta=0 draws=3 instances=2+2+1 restart=255 convention=last/first/last stride=16 offset=12 rejected=5 pixels=256
flat GL core delta=2 draws=3 instances=2+2+1 restart=255 convention=last/first/last stride=16 offset=12 rejected=6 texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16 pixels=256
CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
flat GLES delta=0 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=4 pixels=256
flat GLES delta=2 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=5 texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16 pixels=256
flat selectors verified profiles=2";
        const LEGACY: &str = "CPU reference GL compat vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
flat GL compat delta=0 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=4 pixels=256
flat GL compat delta=2 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=5 texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16 pixels=256
flat selectors verified profiles=1";
        const REC: &str = "G31 record flat GL core delta=0 draws=3 instances=2+2+1 restart=255 convention=last/first/last stride=16 offset=12 rejected=5 pending=1 pixels=not-read
G31 record flat GL core delta=2 draws=3 instances=2+2+1 restart=255 convention=last/first/last stride=16 offset=12 rejected=6 texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16 pending=1 pixels=not-read
G31 record flat GLES delta=0 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=4 pending=1 pixels=not-read
G31 record flat GLES delta=2 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=5 texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16 pending=1 pixels=not-read
G31 record flat GL compat delta=0 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=4 pending=1 pixels=not-read
G31 record flat GL compat delta=2 draws=3 instances=2+2+1 restart=255 convention=last/last/last stride=16 offset=12 rejected=5 texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16 pending=1 pixels=not-read
G31 record flat selectors verified profiles=3";

        flat_recorded(REC).unwrap();
        assert!(flat_recorded(&REC.replace("pixels=not-read", "pixels=256")).is_err());
        assert!(flat_recorded(&REC.replace("pending=1", "pending=0")).is_err());
        assert!(flat_recorded(&REC.replace("profiles=3", "profiles=2")).is_err());
        assert!(flat_recorded(&format!("{REC}\n{REC}")).is_err());
        assert!(flat_recorded(CPU).is_err() && recorded(REC).is_err());
        for (data, legacy) in [(REF, false), (LEGACY, true)] {
            flat_reference(data, "128", legacy).unwrap();
            flat_reference(&data.replace("128 bits", "256 bits"), "256", legacy).unwrap();
            assert!(flat_reference(data, "128", !legacy).is_err());
            assert!(flat_reference(data, "256", legacy).is_err());
            assert!(flat_reference(REC, "128", legacy).is_err());
            assert!(flat_recorded(data).is_err());
            assert!(flat_reference(&format!("{data}\n{data}"), "128", legacy).is_err());
            for (from, to) in [
                ("delta=2", "delta=0"),
                ("draws=3", "draws=2"),
                ("instances=2+2+1", "instances=1+2+2"),
                ("restart=255", "restart=0"),
                ("last/last/last", "last/first/last"),
                ("stride=16", "stride=12"),
                ("offset=12", "offset=8"),
                ("rejected=4", "rejected=0"),
                ("texels=6/8/7", "texels=6/6/6"),
                ("bytes=27/35/31", "bytes=24/32/28"),
                ("block=32", "block=16"),
                ("arrayStride=16", "arrayStride=4"),
            ] {
                assert!(
                    flat_reference(&data.replacen(from, to, 1), "128", legacy).is_err(),
                    "{from}"
                );
                assert!(flat_recorded(&REC.replacen(from, to, 1)).is_err(), "{from}");
            }
        }
        assert!(
            flat_reference(
                &REF.replace("last/first/last", "last/last/last"),
                "128",
                false
            )
            .is_err()
        );
    }

    #[test]
    fn integer_texels_require_each_signedness_width_and_coordinate_route() {
        const MODERN: &str = "CPU reference GL core vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
integers GL core type=int formats=9 draws=18 coordinates=literal/ubo/flat bits=8/16/32 alpha=default pixels=256
integers GL core type=uint formats=9 draws=18 coordinates=literal/ubo/flat bits=8/16/32 alpha=default pixels=256
integer words GL core type=int format=R32I op=add/mul/sub draws=16 picks=1/2 updates=3+2+3 pixels=256
integer words GL core type=uint format=R32UI op=shift/mask draws=16 picks=1/2 updates=3+2+3 pixels=256
CPU reference GLES vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
integers GLES type=int formats=10 draws=20 coordinates=literal/ubo/flat bits=8/16/32 alpha=default pixels=256
integers GLES type=uint formats=10 draws=20 coordinates=literal/ubo/flat bits=8/16/32 alpha=default pixels=256
integer words GLES type=int format=R32I op=add/mul/sub draws=16 picks=1/2 updates=3+2+3 pixels=256
integer words GLES type=uint format=R32UI op=shift/mask draws=16 picks=1/2 updates=3+2+3 pixels=256
integer texels verified profiles=2";
        const LEGACY: &str = "CPU reference GL compat vendor=Mesa renderer=llvmpipe (LLVM 19.1.7, 128 bits)
integers GL compat type=int formats=9 draws=18 coordinates=literal/ubo/flat bits=8/16/32 alpha=default pixels=256
integers GL compat type=uint formats=9 draws=18 coordinates=literal/ubo/flat bits=8/16/32 alpha=default pixels=256
integer words GL compat type=int format=R32I op=add/mul/sub draws=16 picks=1/2 updates=3+2+3 pixels=256
integer words GL compat type=uint format=R32UI op=shift/mask draws=16 picks=1/2 updates=3+2+3 pixels=256
integer texels verified profiles=1";
        let records = MODERN
            .lines()
            .chain(LEGACY.lines())
            .filter(|line| line.starts_with("integers ") || line.starts_with("integer words "))
            .map(|line| {
                format!(
                    "G31 record {}\n",
                    line.replace("pixels=256", "pending=1 pixels=not-read")
                )
            })
            .collect::<String>()
            + "G31 record integer texels verified profiles=3";
        integer_recorded(&records).unwrap();
        assert!(integer_recorded(&records.replace("not-read", "256")).is_err());
        assert!(integer_recorded(&records.replace("pending=1", "pending=0")).is_err());
        assert!(integer_recorded(&records.replace("formats=10", "formats=9")).is_err());
        assert!(integer_recorded(&records.replace("GL compat", "GLES")).is_err());
        assert!(flat_recorded(&records).is_err() && recorded(&records).is_err());
        for (data, legacy) in [(MODERN, false), (LEGACY, true)] {
            integer_reference(data, "128", legacy).unwrap();
            integer_reference(&data.replace("128 bits", "256 bits"), "256", legacy).unwrap();
            assert!(integer_reference(data, "128", !legacy).is_err());
            assert!(integer_reference(data, "256", legacy).is_err());
            assert!(integer_reference(&records, "128", legacy).is_err());
            assert!(integer_reference(&format!("{data}\n{data}"), "128", legacy).is_err());
            assert!(integer_recorded(data).is_err());
            for (from, to) in [
                ("type=uint", "type=int"),
                ("formats=9", "formats=8"),
                ("draws=18", "draws=9"),
                ("literal/ubo/flat", "literal/flat"),
                ("bits=8/16/32", "bits=8/16"),
                ("alpha=default", "alpha=zero"),
                ("format=R32UI", "format=R32I"),
                ("op=shift/mask", "op=shift"),
                ("op=add/mul/sub", "op=add/sub"),
                ("picks=1/2", "picks=1/1"),
                ("updates=3+2+3", "updates=4+4"),
                ("verified profiles=", "profiles="),
            ] {
                assert!(
                    integer_reference(&data.replacen(from, to, 1), "128", legacy).is_err(),
                    "{from}"
                );
                assert!(
                    integer_recorded(&records.replacen(from, to, 1)).is_err(),
                    "{from}"
                );
            }
        }
    }
}
