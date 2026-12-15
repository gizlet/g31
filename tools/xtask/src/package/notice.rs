//! Build one deterministic notice usable in each independently staged archive.
//! Inventory every locked crate, including build tools and conditional targets.

use crate::build;
use anyhow::{Context, Result, ensure};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

#[derive(Deserialize)]
struct Metadata {
    packages: Vec<Package>,
    resolve: Graph,
}
#[derive(Deserialize)]
struct Package {
    id: String,
    name: String,
    version: String,
    source: Option<String>,
    repository: Option<String>,
    license: Option<String>,
    manifest_path: PathBuf,
}
#[derive(Deserialize)]
struct Graph {
    nodes: Vec<Node>,
}
#[derive(Deserialize)]
struct Node {
    id: String,
    deps: Vec<Dependency>,
}
#[derive(Deserialize)]
struct Dependency {
    pkg: String,
    dep_kinds: Vec<Kind>,
}
#[derive(Deserialize)]
struct Kind {
    kind: Option<String>,
}

#[derive(Deserialize)]
struct Lock {
    package: Vec<Locked>,
}
#[derive(Deserialize)]
struct Locked {
    name: String,
    version: String,
    source: Option<String>,
    checksum: Option<String>,
}

fn owners(meta: &Metadata) -> Result<BTreeMap<&str, BTreeSet<&str>>> {
    let nodes: BTreeMap<_, _> = meta
        .resolve
        .nodes
        .iter()
        .map(|n| (n.id.as_str(), n))
        .collect();
    let mut owners: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    for root in meta.packages.iter().filter(|p| p.source.is_none()) {
        let mut pending = vec![root.id.as_str()];
        while let Some(id) = pending.pop() {
            if !owners.entry(id).or_default().insert(&root.name) {
                continue;
            }
            let node = nodes
                .get(id)
                .context("missing package in Cargo dependency graph")?;
            for dep in &node.deps {
                if dep
                    .dep_kinds
                    .iter()
                    .any(|d| d.kind.as_deref() != Some("dev"))
                {
                    pending.push(&dep.pkg);
                }
            }
        }
    }
    Ok(owners)
}

fn add_text(texts: &mut BTreeMap<String, String>, out: &mut String, file: &Path) -> Result<()> {
    ensure!(
        file.is_file() && !file.is_symlink(),
        "invalid license file {}",
        file.display()
    );
    let text = fs::read_to_string(file)?;
    ensure!(
        !text.trim().is_empty(),
        "empty license file {}",
        file.display()
    );
    let sha = build::digest(text.as_bytes());
    writeln!(out, "  {}  {sha}", file.file_name().unwrap().display())?;
    texts.entry(sha).or_insert(text);
    Ok(())
}

pub(super) fn bundle(root: &Path) -> Result<String> {
    let output = Command::new("cargo")
        .args(["metadata", "--offline", "--locked", "--format-version", "1"])
        .current_dir(root)
        .output()?;
    ensure!(
        output.status.success(),
        "cargo metadata failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let mut meta: Metadata = serde_json::from_slice(&output.stdout)?;
    meta.packages
        .sort_by(|a, b| (&a.name, &a.version).cmp(&(&b.name, &b.version)));
    let mut pins = BTreeMap::new();
    let lock: Lock = toml::from_str(&fs::read_to_string(root.join("Cargo.lock"))?)?;
    for p in lock.package {
        if let Some(source) = p.source {
            let sha = p.checksum.context("unhashed Cargo dependency")?;
            ensure!(
                pins.insert((p.name, p.version, source), sha).is_none(),
                "duplicate lock entry"
            );
        }
    }
    let owners = owners(&meta)?;
    let mut texts = BTreeMap::new();
    let mut out = fs::read_to_string(root.join("packaging/NOTICE"))?;
    writeln!(
        out,
        "\nLocked Rust dependencies across all targets, including build tools.\nEach record lists its source archive and SHA-256, workspace users and notice files.\nIdentical texts appear once under the corresponding SHA-256 below."
    )?;
    for package in &meta.packages {
        let Some(source) = &package.source else {
            continue;
        };
        ensure!(
            source == "registry+https://github.com/rust-lang/crates.io-index",
            "unrecognized Cargo source {source}"
        );
        let name = &package.name;
        let version = &package.version;
        let sha = pins
            .remove(&(name.clone(), version.clone(), source.clone()))
            .context("dependency outside lock")?;
        let users = owners
            .get(package.id.as_str())
            .map(|s| s.iter().copied().collect::<Vec<_>>().join(", "))
            .unwrap_or_else(|| "test dependencies".into());
        let license = package
            .license
            .as_deref()
            .context("missing license expression")?;
        writeln!(
            out,
            "\n{name} {version}   {license}\n  https://static.crates.io/crates/{name}/{name}-{version}.crate  {sha}\n  Used by {users}"
        )?;
        if let Some(repo) = &package.repository {
            writeln!(out, "  {repo}")?;
        }
        let dir = package
            .manifest_path
            .parent()
            .context("invalid crate path")?;
        let mut docs = Vec::new();
        for entry in fs::read_dir(dir)? {
            let path = entry?.path();
            let file = path
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_ascii_uppercase();
            if ["LICENSE", "COPYING", "COPYRIGHT", "NOTICE", "PATENTS"]
                .iter()
                .any(|prefix| file.starts_with(prefix))
            {
                docs.push(path);
            }
        }
        ensure!(
            !docs.is_empty(),
            "missing license texts for {name} {version}"
        );
        docs.sort();
        for doc in docs {
            add_text(&mut texts, &mut out, &doc)?;
        }
    }
    ensure!(
        pins.is_empty(),
        "lock file contains dependencies absent from cargo metadata"
    );
    let toolchain = Command::new("rustc")
        .args(["--print", "sysroot"])
        .current_dir(root)
        .output()?;
    ensure!(toolchain.status.success(), "rustc --print sysroot failed");
    let rust = Path::new(std::str::from_utf8(&toolchain.stdout)?.trim()).join("share/doc/rust");
    let config: toml::Value =
        toml::from_str(&fs::read_to_string(root.join("rust-toolchain.toml"))?)?;
    let version = config["toolchain"]["channel"]
        .as_str()
        .context("unversioned Rust toolchain")?;
    writeln!(
        out,
        "\nRust standard library {version}\n  https://github.com/rust-lang/rust/tree/{version}/library"
    )?;
    for path in [
        "COPYRIGHT-library.html",
        "licenses/MIT.txt",
        "licenses/Apache-2.0.txt",
    ] {
        add_text(&mut texts, &mut out, &rust.join(path))?;
    }
    for (digest, text) in texts {
        writeln!(out, "\n--- SHA-256 {digest} ---\n{text}")?;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn dependency_texts_are_deduplicated_and_path_independent() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .unwrap();
        let notice = bundle(&root).unwrap();
        assert!(notice.contains("COPYRIGHT-library.html"));
        assert!(notice.contains("https://static.crates.io/crates/ash/ash-"));
        assert!(notice.contains("Used by g31-vulkan"));
        assert!(notice.contains("LICENSE-UNICODE"));
        assert!(!notice.contains(root.to_str().unwrap()));
        let sections: Vec<_> = notice
            .lines()
            .filter(|s| s.starts_with("--- SHA-256 "))
            .collect();
        assert!(sections.len() > 10);
        assert_eq!(
            sections.len(),
            sections.iter().collect::<BTreeSet<_>>().len()
        );
        assert_eq!(
            build::digest(notice.as_bytes()),
            build::digest(bundle(&root).unwrap().as_bytes())
        );
    }
}
