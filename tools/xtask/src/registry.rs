//! Deterministic registry inventory. A required entry is not a support claim.
mod bundle;
mod requirements;
use crate::{
    build::{file_hash, native},
    run,
};
use anyhow::{Context, Result, bail, ensure};
pub use bundle::pack;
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
const VK_FEATURES: &str = "registry/vulkan-features.inc";
const LOCK: &str = include_str!("../../../registry/sources.lock");
const LINUX: &str = include_str!("../../../crates/linux/tests/linux-v7.1.2.sha256");
const KERNEL: &str = "https://raw.githubusercontent.com/gregkh/linux/v7.1.2/include/uapi/";

pub const SDK_LOCK: &str = include_str!("../../../registry/sdk.lock");

struct Source<'a> {
    sha: &'a str,
    file: String,
    url: String,
}
fn sources<'a>(sdk: &'a str) -> Result<Vec<Source<'a>>> {
    let mut seen = BTreeSet::new();
    let mut list = Vec::new();
    for (text, linux, public) in [
        (LOCK, false, false),
        (LINUX, true, false),
        (sdk, false, true),
    ] {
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
            let file = if public {
                ensure!(
                    name.starts_with("include/") || name.starts_with("share/doc/g31/"),
                    "invalid SDK root"
                );
                format!("sdk/{name}")
            } else {
                name.to_owned()
            };
            ensure!(
                Path::new(name)
                    .components()
                    .all(|p| matches!(p, Component::Normal(_)))
                    && !name.split('/').any(|v| v.is_empty() || v == ".")
                    && seen.insert(file.clone()),
                "invalid or duplicate path"
            );
            let url = if linux {
                format!("{KERNEL}{name}")
            } else {
                fields[2].to_owned()
            };
            ensure!(
                url.starts_with("https://raw.githubusercontent.com/"),
                "unsupported source"
            );
            list.push(Source { sha, file, url });
        }
    }
    Ok(list)
}
impl Source<'_> {
    fn cache_path(&self) -> Result<std::path::PathBuf> {
        let name = &self.file;
        let path = Path::new(CACHE).join(name);
        for p in path.ancestors() {
            ensure!(!p.is_symlink(), "symlink in registry cache path {name}");
        }
        ensure!(
            !path.try_exists()? || path.is_file(),
            "non-regular registry input {name}"
        );
        Ok(path)
    }
    fn materialize(&self, network: bool) -> Result<()> {
        let name = &self.file;
        let path = self.cache_path()?;
        if !path.try_exists()? && network {
            fs::create_dir_all(path.parent().unwrap())?;
            let stage = path.with_extension(format!("part-{}", std::process::id()));
            ensure!(
                !stage.is_symlink(),
                "symlink at registry download destination"
            );
            let result = (|| -> Result<()> {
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
                    .arg(&self.url))?;
                ensure!(file_hash(&stage)? == self.sha, "bad download {name}");
                fs::rename(&stage, &path)?;
                Ok(())
            })();
            if result.is_err() {
                let _ = fs::remove_file(&stage);
            }
            result?;
        }
        ensure!(
            file_hash(&path).with_context(|| format!("missing {name}, use cargo xtask fetch"))?
                == self.sha,
            "stale input {name}"
        );
        Ok(())
    }
}
fn inputs(network: bool) -> Result<()> {
    let sources = sources(SDK_LOCK)?;
    if !network {
        return sources.iter().try_for_each(|s| s.materialize(false));
    }
    // Only an explicit bundle refresh can contact upstream sources. No
    // worker may outlive this step or write another worker's destination.
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for lane in 0..4 {
            let mut jobs = sources.iter().skip(lane).step_by(4);
            handles.push(scope.spawn(move || jobs.try_for_each(|s| s.materialize(true))));
        }
        for job in handles {
            job.join()
                .map_err(|_| anyhow::anyhow!("input fetch worker stopped"))??;
        }
        Ok(())
    })
}
/// Package only the pinned public headers and their license texts. Ignore
/// stale or unrelated files, even under the same local cache directory.
pub fn public_sdk() -> Result<BTreeMap<String, Vec<u8>>> {
    let mut payload = BTreeMap::new();
    for src in sources(SDK_LOCK)? {
        let destination = match src.file.strip_prefix("sdk/") {
            Some(path) => path,
            None if src.file == "gbm.h" => "include/gbm.h",
            None => continue,
        };
        src.materialize(false)?;
        let bytes = fs::read(Path::new(CACHE).join(&src.file))?;
        ensure!(
            crate::build::digest(&bytes) == src.sha
                && payload.insert(destination.to_owned(), bytes).is_none(),
            "invalid SDK input {destination}"
        );
    }
    Ok(payload)
}
pub fn fetch() -> Result<()> {
    bundle::check(true)
}
pub fn check_sdk_manifest(entries: &BTreeMap<String, String>) -> Result<()> {
    for src in sources(SDK_LOCK)? {
        let path = if src.file == "gbm.h" {
            "sdk/include/gbm.h"
        } else if src.file.starts_with("sdk/") {
            &src.file
        } else {
            continue;
        };
        ensure!(
            entries.get(path).is_some_and(|s| s == src.sha),
            "missing or unpinned public SDK input {path}"
        );
    }
    Ok(())
}

#[test]
fn sdk_lock_rejects_bad_paths_duplicate_names_and_foreign_sources() {
    let pin = SDK_LOCK.lines().next().unwrap();
    let file = pin.split_ascii_whitespace().nth(1).unwrap();
    assert!(sources(SDK_LOCK).is_ok());
    assert!(sources(&format!("{pin}\n{pin}")).is_err());
    for bad in [
        "../etc/file",
        "include/../../escape",
        "include//file",
        "bin/exec",
    ] {
        assert!(sources(&pin.replace(file, bad)).is_err());
    }
    assert!(sources(&pin.replace("https://", "http://")).is_err());
    assert!(check_sdk_manifest(&BTreeMap::new()).is_err());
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
fn apply(
    set: &mut BTreeMap<String, String>,
    feature: Node,
    api: &str,
    profile: &str,
) -> Result<()> {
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
                let origin = feature.attribute("name").context("missing feature name")?;
                set.entry(name.into()).or_insert_with(|| origin.into());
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
    out: &mut requirements::Inventory,
) -> Result<()> {
    let xml = fs::read_to_string(Path::new(CACHE).join(file))?;
    let doc = Document::parse(&xml)?;
    let root = doc.root_element();
    let mut protos = BTreeMap::new();
    let mut aliases = BTreeMap::new();
    let mut required = BTreeMap::new();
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
    let target = format!("{api}.{}.{}.{profile}", max.0, max.1);
    for name in required.keys() {
        let canonical = aliases.get(name.as_str()).copied().unwrap_or(name);
        let Some(signature) = protos.get(canonical) else {
            bail!("unknown command {name}")
        };
        writeln!(out.commands, "{target}\t{name}\t{signature}")?;
    }
    out.add_profile(target, required, extras)
}
/// Derive the promoted feature records from the same pinned Vulkan XML
/// as the PFN inventory. Verify the offsets against the SDK's independent
/// C definitions. No compiler padding or pNext pointer is a feature bit.
fn vulkan_features(write: bool, out: &mut requirements::Inventory) -> Result<()> {
    let src = fs::read_to_string(Path::new(CACHE).join("vk.xml"))?;
    let doc = Document::parse(&src)?;
    let mut versions = BTreeMap::new();
    for f in doc
        .root_element()
        .children()
        .filter(|n| n.has_tag_name("feature") && supports(*n, "vulkan", "common"))
    {
        let v = version(f.attribute("number").context("missing API version")?)?;
        if !((1, 1)..=(1, 3)).contains(&v) {
            continue;
        }
        for dep in f
            .children()
            .filter(|n| n.has_tag_name("require") && supports(*n, "vulkan", "common"))
        {
            for ty in dep
                .children()
                .filter(|n| n.has_tag_name("type") && supports(*n, "vulkan", "common"))
            {
                let name = ty.attribute("name").context("missing type name")?;
                versions.entry(name).or_insert(v.1);
            }
        }
    }
    let mut list = String::from(
        "// Generated by cargo xtask generate from the locked vk.xml.\nfeature_blocks! {\n",
    );
    let mut layout = String::from("#include <stddef.h>\n#include <vulkan/vulkan_core.h>\n");
    let mut groups = 0;
    let base = doc
        .descendants()
        .find(|n| {
            n.has_tag_name("type")
                && n.attribute("category") == Some("struct")
                && n.attribute("name") == Some("VkPhysicalDeviceFeatures")
        })
        .context("Vulkan 1.0 features")?;
    let mut fields = Vec::new();
    for (i, m) in base
        .children()
        .filter(|n| n.has_tag_name("member"))
        .enumerate()
    {
        let field = |tag: &str| {
            m.children()
                .find(|n| n.has_tag_name(tag))
                .and_then(|n| n.text())
        };
        ensure!(
            field("type") == Some("VkBool32"),
            "invalid core Vulkan feature"
        );
        let bit = field("name").context("missing Vulkan 1.0 feature")?;
        fields.push(bit.to_owned());
        writeln!(
            layout,
            "_Static_assert(offsetof(VkPhysicalDeviceFeatures,{bit}) == {i} * sizeof(VkBool32), \"VkPhysicalDeviceFeatures.{bit}\");"
        )?;
    }
    out.add_features("VkPhysicalDeviceFeatures", 0, fields)?;
    for ty in doc.descendants().filter(|n| {
        n.has_tag_name("type")
            && n.attribute("category") == Some("struct")
            && n.attribute("structextends")
                .is_some_and(|s| s.split(',').any(|t| t == "VkPhysicalDeviceFeatures2"))
    }) {
        let name = ty.attribute("name").context("missing feature name")?;
        let Some(&minor) = versions.get(name) else {
            continue;
        };
        let (generation, aggregate) = match name {
            "VkPhysicalDeviceVulkan11Features" => (1, true),
            "VkPhysicalDeviceVulkan12Features" => (2, true),
            "VkPhysicalDeviceVulkan13Features" => (3, true),
            _ => (minor, false),
        };
        let mut members = ty
            .children()
            .filter(|n| n.has_tag_name("member") && supports(*n, "vulkan", "common"));
        let s_type = members
            .next()
            .and_then(|n| n.attribute("values"))
            .and_then(|s| s.strip_prefix("VK_STRUCTURE_TYPE_"))
            .context("feature type tag")?;
        members.next().context("missing pNext")?;
        writeln!(list, "    {s_type} => ({generation}, {aggregate}, [")?;
        let mut fields = Vec::new();
        for (i, m) in members.enumerate() {
            let field = |tag: &str| {
                m.children()
                    .find(|n| n.has_tag_name(tag))
                    .and_then(|n| n.text())
            };
            ensure!(
                field("type") == Some("VkBool32"),
                "unexpected field type in {name}"
            );
            let bit = field("name").context("missing feature member")?;
            writeln!(list, "        \"{bit}\",")?;
            writeln!(
                layout,
                "_Static_assert(offsetof({name},{bit}) == sizeof(VkBaseOutStructure) + {i} * sizeof(VkBool32), \"{name}.{bit}\");"
            )?;
            fields.push(bit.to_owned());
        }
        out.add_features(name, generation, fields)?;
        list.push_str("    ]),\n");
        groups += 1;
    }
    ensure!(
        (25..=64).contains(&groups),
        "unexpected number of core Vulkan feature records"
    );
    list.push_str("}\n");
    if write {
        fs::write(VK_FEATURES, list)?
    } else {
        ensure!(
            fs::read_to_string(VK_FEATURES)? == list,
            "Vulkan feature inventory differs"
        )
    }
    let source = Path::new("target").join("vulkan-feature-layout.c");
    fs::write(&source, layout)?;
    let mut cc = Command::new(if native() { "cc" } else { "zig" });
    if !native() {
        cc.args(["cc", "-target", "aarch64-linux-gnu"]);
    }
    run(cc
        .args([
            "-std=c11",
            "-c",
            "-o",
            "target/vulkan-feature-layout.o",
            "-I",
            "target/registry/sdk/include",
        ])
        .arg(source))
}

pub fn check(write: bool) -> Result<()> {
    bundle::check(false)?;
    inputs(false)?;
    let mut table = requirements::Inventory::default();
    vulkan_features(write, &mut table)?;
    table
        .commands
        .push_str("target\tcommand\tcanonical_prototype\n");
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
        &[
            "GL_ARB_compatibility",
            "GL_ARB_shader_objects",
            "GL_OES_EGL_image",
        ],
        &mut table,
    )?;
    inventory(
        "glx.xml",
        "glx",
        "common",
        "1.4",
        &[
            "GLX_ARB_create_context",
            "GLX_ARB_create_context_profile",
            "GLX_EXT_libglvnd",
        ],
        &mut table,
    )?;
    inventory(
        "egl.xml",
        "egl",
        "common",
        "1.5",
        &[
            "EGL_KHR_image_base",
            "EGL_KHR_gl_texture_2D_image",
            "EGL_KHR_create_context",
            "EGL_KHR_no_config_context",
            "EGL_KHR_surfaceless_context",
            "EGL_KHR_platform_gbm",
            "EGL_KHR_platform_wayland",
            "EGL_EXT_client_extensions",
            "EGL_EXT_device_enumeration",
            "EGL_EXT_device_drm",
            "EGL_EXT_device_drm_render_node",
            "EGL_EXT_device_query",
            "EGL_EXT_platform_base",
            "EGL_EXT_platform_device",
            "EGL_EXT_platform_wayland",
            "EGL_MESA_platform_gbm",
            "EGL_MESA_platform_surfaceless",
            "EGL_MESA_image_dma_buf_export",
            "EGL_EXT_image_dma_buf_import",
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
            "VK_EXT_direct_mode_display",
            "VK_KHR_wayland_surface",
            "VK_KHR_xcb_surface",
            "VK_KHR_xlib_surface",
        ],
        &mut table,
    )?;
    table.check(write)?;
    if write {
        fs::write(OUTPUT, table.commands)?
    } else {
        ensure!(
            fs::read_to_string(OUTPUT)? == table.commands,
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
        let doc=Document::parse(r#"<feature name="GL_VERSION_1_0"><require><command name="A"/><command name="B" api="vulkansc"/></require><remove profile="core"><command name="A"/></remove></feature>"#).unwrap();
        let mut commands = BTreeMap::new();
        apply(&mut commands, doc.root_element(), "gl", "compatibility").unwrap();
        assert_eq!(commands.len(), 1);
        apply(&mut commands, doc.root_element(), "gl", "core").unwrap();
        assert!(commands.is_empty());
    }
}
