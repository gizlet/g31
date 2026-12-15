//! Deterministic registry inventory. A required entry is not a support claim.
use crate::{
    build::{file_hash, native},
    run,
};
use anyhow::{Context, Result, bail, ensure};
use roxmltree::{Document, Node};
use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::Write,
    fs,
    path::{Component, Path},
    process::Command,
};
const CACHE: &str = "target/registry";
const OUTPUT: &str = "registry/commands.tsv";
const LOCK: &str = include_str!("../../../registry/sources.lock");
const LINUX: &str = include_str!("../../../crates/linux/tests/linux-v7.1.2.sha256");
const KERNEL: &str = "https://raw.githubusercontent.com/gregkh/linux/v7.1.2/include/uapi/";

fn inputs(network: bool) -> Result<()> {
    let mut seen = BTreeSet::new();
    for (text, linux) in [(LOCK, false), (LINUX, true)] {
        for line in text.lines() {
            let fields: Vec<_> = line.split_ascii_whitespace().collect();
            ensure!(
                fields.len() == if linux { 2 } else { 3 },
                "malformed input lock"
            );
            let (sha, name) = (fields[0], fields[1]);
            ensure!(
                sha.len() == 64 && sha.bytes().all(|b| b.is_ascii_hexdigit()),
                "malformed digest"
            );
            ensure!(
                Path::new(name)
                    .components()
                    .all(|p| matches!(p, Component::Normal(_)))
                    && seen.insert(name),
                "invalid or duplicate path"
            );
            let path = Path::new(CACHE).join(name);
            if !path.exists() && network {
                let url = if linux {
                    format!("{KERNEL}{name}")
                } else {
                    fields[2].to_owned()
                };
                ensure!(
                    url.starts_with("https://raw.githubusercontent.com/"),
                    "unsupported source"
                );
                fs::create_dir_all(path.parent().unwrap())?;
                let stage = path.with_extension(format!("part-{}", std::process::id()));
                run(Command::new("curl")
                    .args([
                        "--fail",
                        "--silent",
                        "--show-error",
                        "--retry",
                        "3",
                        "--connect-timeout",
                        "20",
                        "--speed-limit",
                        "512",
                        "--speed-time",
                        "60",
                        "--max-time",
                        "600",
                        "--proto",
                        "=https",
                        "--output",
                    ])
                    .arg(&stage)
                    .arg(&url))?;
                ensure!(file_hash(&stage)? == sha, "bad download {name}");
                fs::rename(stage, &path)?;
            }
            ensure!(
                file_hash(&path)
                    .with_context(|| format!("missing {name}, use cargo xtask fetch"))?
                    == sha,
                "stale input {name}"
            );
        }
    }
    Ok(())
}
pub fn fetch() -> Result<()> {
    inputs(true)
}
fn supports(node: Node, api: &str, profile: &str) -> bool {
    node.attribute("api")
        .is_none_or(|xs| xs.split(',').any(|a| a == api))
        && node.attribute("profile").is_none_or(|p| p == profile)
}
fn version(s: &str) -> Result<(u16, u16)> {
    let (a, b) = s.split_once('.').context("registry version")?;
    Ok((a.parse()?, b.parse()?))
}
fn apply(set: &mut BTreeSet<String>, feature: Node, api: &str, profile: &str) -> Result<()> {
    for group in feature
        .children()
        .filter(Node::is_element)
        .filter(|&n| supports(n, api, profile))
    {
        let require = match group.tag_name().name() {
            "require" => true,
            "remove" => false,
            _ => continue,
        };
        for c in group
            .children()
            .filter(|n| n.has_tag_name("command") && supports(*n, api, profile))
        {
            let name = c.attribute("name").context("unnamed required command")?;
            if require {
                set.insert(name.to_string());
            } else {
                set.remove(name);
            }
        }
    }
    Ok(())
}

fn text(node: Node) -> String {
    let raw = node
        .descendants()
        .filter(Node::is_text)
        .filter_map(|n| n.text())
        .collect::<String>();
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}
fn inventory(
    file: &str,
    api: &str,
    profile: &str,
    max: &str,
    extras: &[&str],
    out: &mut String,
) -> Result<()> {
    let xml = fs::read_to_string(Path::new(CACHE).join(file))?;
    let doc = Document::parse(&xml)?;
    let root = doc.root_element();
    let mut protos = BTreeMap::new();
    let mut aliases = BTreeMap::new();
    let mut required = BTreeSet::new();
    let mut found = false;
    let max = version(max)?;
    for group in root.children().filter(Node::is_element) {
        match group.tag_name().name() {
            "commands" => {
                for c in group
                    .children()
                    .filter(|n| n.has_tag_name("command") && supports(*n, api, profile))
                {
                    if let (Some(name), Some(alias)) = (c.attribute("name"), c.attribute("alias")) {
                        aliases.insert(name, alias);
                        continue;
                    }
                    let proto = c
                        .children()
                        .find(|n| n.has_tag_name("proto"))
                        .context("missing command signature")?;
                    let name = proto
                        .children()
                        .find(|n| n.has_tag_name("name"))
                        .and_then(|n| n.text())
                        .context("prototype name")?;
                    let params = c
                        .children()
                        .filter(|n| n.has_tag_name("param") && supports(*n, api, profile))
                        .map(text)
                        .collect::<Vec<_>>()
                        .join(", ");
                    protos.insert(name, format!("{}({params})", text(proto)));
                }
            }
            "feature" if supports(group, api, profile) => {
                let v = version(group.attribute("number").context("version missing")?)?;
                if v <= max {
                    apply(&mut required, group, api, profile)?;
                }
                found |= v == max;
            }
            _ => {}
        }
    }
    ensure!(found && !required.is_empty(), "absent {api} {max:?}");
    for ext in extras {
        let extension = root
            .descendants()
            .find(|n| n.has_tag_name("extension") && n.attribute("name") == Some(ext))
            .with_context(|| format!("missing {ext}"))?;
        apply(&mut required, extension, api, profile)?;
    }
    for name in &required {
        let canonical = aliases.get(name.as_str()).copied().unwrap_or(name);
        let Some(signature) = protos.get(canonical) else {
            bail!("unknown command {name}")
        };
        writeln!(
            out,
            "{api}.{}.{}.{profile}\t{name}\t{signature}",
            max.0, max.1
        )?;
    }
    Ok(())
}
pub fn check(write: bool) -> Result<()> {
    inputs(false)?;
    let mut table = String::from("target\tcommand\tcanonical_prototype\n");
    inventory(
        "gl.xml",
        "gles2",
        "common",
        "3.2",
        &["GL_OES_EGL_image"],
        &mut table,
    )?;
    inventory(
        "gl.xml",
        "gl",
        "core",
        "3.3",
        &["GL_OES_EGL_image"],
        &mut table,
    )?;
    // GL_ARB_compatibility deliberately has no explicit command list in gl.xml.
    // Use the 3.1 union before the 3.2 core profile removals.
    inventory(
        "gl.xml",
        "gl",
        "compatibility",
        "3.1",
        &["GL_ARB_compatibility", "GL_OES_EGL_image"],
        &mut table,
    )?;
    inventory(
        "glx.xml",
        "glx",
        "common",
        "1.4",
        &["GLX_ARB_create_context"],
        &mut table,
    )?;
    inventory(
        "egl.xml",
        "egl",
        "common",
        "1.5",
        &[
            "EGL_KHR_image_base",
            "EGL_EXT_device_query",
            "EGL_EXT_platform_base",
            "EGL_EXT_image_dma_buf_import_modifiers",
            "EGL_KHR_fence_sync",
            "EGL_KHR_wait_sync",
            "EGL_ANDROID_native_fence_sync",
        ],
        &mut table,
    )?;
    inventory(
        "vk.xml",
        "vulkan",
        "common",
        "1.3",
        &[
            "VK_KHR_surface",
            "VK_KHR_swapchain",
            "VK_KHR_display",
            "VK_EXT_acquire_drm_display",
            "VK_KHR_wayland_surface",
            "VK_KHR_xcb_surface",
            "VK_KHR_xlib_surface",
        ],
        &mut table,
    )?;
    if write {
        fs::write(OUTPUT, table)?
    } else {
        ensure!(
            fs::read_to_string(OUTPUT)? == table,
            "generated registry command inventory differs"
        )
    }
    let mut cc = Command::new(if native() { "cc" } else { "zig" });
    if !native() {
        cc.args(["cc", "-target", "aarch64-linux-gnu"]);
    }
    run(cc.args([
        "-std=c11",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-I",
        CACHE,
        "-c",
        "crates/linux/tests/uapi.c",
        "-o",
        "target/registry/uapi.o",
    ]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn core_removal_is_not_an_es_or_compatibility_removal() {
        let doc=Document::parse(r#"<feature><require><command name="A"/><command name="B" api="vulkansc"/></require><remove profile="core"><command name="A"/></remove></feature>"#).unwrap();
        let mut commands = BTreeSet::new();
        apply(&mut commands, doc.root_element(), "gl", "compatibility").unwrap();
        assert_eq!(commands.len(), 1);
        apply(&mut commands, doc.root_element(), "gl", "core").unwrap();
        assert!(commands.is_empty());
    }
}
