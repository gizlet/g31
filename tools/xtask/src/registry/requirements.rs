//! Contract inventory, separate from runtime capability advertisements.
//! Registry origins identify the source of each entry point. Reviewed
//! clauses bind specific behavior to test IDs in the immutable board plan.
use crate::{build::digest, verdict};
use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::Path,
};

const OUTPUT: &str = "profiles/requirements.json";
const PROFILES: [&str; 6] = [
    "gles2.3.2.common",
    "gl.3.3.core",
    "gl.3.1.compatibility",
    "glx.1.4.common",
    "egl.1.5.common",
    "vulkan.1.3.common",
];

#[derive(Default)]
pub(super) struct Inventory {
    pub commands: String,
    profiles: BTreeMap<String, Profile>,
    features: BTreeMap<String, Features>,
}
#[derive(Serialize)]
struct Profile {
    extensions: Vec<String>,
    commands: BTreeMap<String, String>,
    baseline_tests: &'static [&'static str],
}
#[derive(Serialize)]
struct Features {
    core_version: String,
    fields: Vec<String>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Source {
    clause: Vec<Clause>,
}
#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Clause {
    id: String,
    target: String,
    source: String,
    section: String,
    requires: String,
    tests: Vec<String>,
    commands: Vec<String>,
}
#[derive(Default, Serialize)]
struct Test {
    mode: String,
    boards: BTreeSet<String>,
    clauses: BTreeSet<String>,
}

type Tests = BTreeMap<String, Test>;

fn catalog() -> Result<Tests> {
    let mut tests = Tests::new();
    for ((board, id), mode) in verdict::test_modes()? {
        let test = tests.entry(id.clone()).or_insert_with(|| Test {
            mode: mode.clone(),
            ..Default::default()
        });
        ensure!(
            test.mode == mode && test.boards.insert(board),
            "ambiguous case {id}"
        );
    }
    Ok(tests)
}
fn compatible(target: &str, mode: &str) -> bool {
    if matches!(
        mode,
        "system" | "benchmark" | "gizlet-os" | "independent-linux"
    ) {
        return true;
    }
    match target {
        "gles2.3.2.common" => mode.starts_with("gles32_"),
        "gl.3.3.core" => mode.starts_with("gl33_"),
        "gl.3.1.compatibility" => mode.starts_with("gl31_") || mode.starts_with("minecraft_"),
        "glx.1.4.common" => mode.ends_with("_glx") || mode.starts_with("minecraft_"),
        "egl.1.5.common" => {
            mode.ends_with("_egl") || mode.starts_with("gles32_") || mode.ends_with("_glx")
        }
        "vulkan.1.3.common" => mode.starts_with("vk13_"),
        _ => false,
    }
}
fn unique(entries: &[String]) -> bool {
    entries.iter().collect::<BTreeSet<_>>().len() == entries.len()
}

impl Inventory {
    pub(super) fn add_profile(
        &mut self,
        target: String,
        commands: BTreeMap<String, String>,
        extra: &[&str],
    ) -> Result<()> {
        let extensions = extra.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        let baseline_tests: &'static [&str] = match target.as_str() {
            "gles2.3.2.common" => &["CTS-ES32", "PATH-10-ES"],
            "gl.3.3.core" => &["CTS-GL33", "PATH-10-GL", "GL-22"],
            "gl.3.1.compatibility" => &["CTS-GL31-COMPAT", "GL-11"],
            "glx.1.4.common" => &["GL-22", "GL-11", "XWL-21"],
            "egl.1.5.common" => &["PATH-10-ES", "PATH-10-GL", "ABI-18"],
            "vulkan.1.3.common" => &["CTS-VK13", "VK-REQ", "VK-QUEUE"],
            _ => anyhow::bail!("unrecognized target {target}"),
        };
        ensure!(
            PROFILES.contains(&target.as_str())
                && !commands.is_empty()
                && unique(&extensions)
                && commands.values().all(|source| !source.is_empty()),
            "empty or invalid inventory for {target}"
        );
        ensure!(
            self.profiles
                .insert(
                    target,
                    Profile {
                        extensions,
                        commands,
                        baseline_tests,
                    }
                )
                .is_none(),
            "duplicate target"
        );
        Ok(())
    }
    pub(super) fn add_features(
        &mut self,
        name: &str,
        minor: u16,
        fields: Vec<String>,
    ) -> Result<()> {
        ensure!(
            minor <= 3
                && !fields.is_empty()
                && unique(&fields)
                && fields.iter().all(|s| !s.trim().is_empty()),
            "empty or invalid Vulkan feature table {name}"
        );
        ensure!(
            self.features
                .insert(
                    name.into(),
                    Features {
                        core_version: format!("1.{minor}"),
                        fields
                    }
                )
                .is_none(),
            "duplicate Vulkan feature table {name}"
        );
        Ok(())
    }
    fn bind(&self, clause: &Clause, tests: &mut Tests) -> Result<()> {
        let id = &clause.id;
        ensure!(
            !id.is_empty()
                && id
                    .bytes()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == b'-')
                && !clause.requires.trim().is_empty()
                && !clause.section.trim().is_empty(),
            "missing clause metadata for {id}"
        );
        if clause.target == "system" {
            let path = Path::new(&clause.source);
            ensure!(
                clause.commands.is_empty()
                    && (clause.source.starts_with("profiles/")
                        || clause.source.starts_with("docs/"))
                    && path
                        .components()
                        .all(|part| matches!(part, std::path::Component::Normal(_)))
                    && !path.is_symlink()
                    && path.is_file(),
                "invalid integration contract {id}"
            );
            let source = fs::read_to_string(path)?;
            let found = match path.extension().and_then(|s| s.to_str()) {
                Some("toml") => {
                    let doc: toml::Value = toml::from_str(&source)?;
                    clause
                        .section
                        .split('.')
                        .try_fold(&doc, |v, part| v.get(part))
                        .is_some()
                }
                Some("md") => source
                    .lines()
                    .filter(|l| l.starts_with('#'))
                    .any(|l| l.trim_start_matches('#').trim() == clause.section),
                _ => false,
            };
            ensure!(found, "unresolved local section for {id}");
        } else {
            let api = self
                .profiles
                .get(&clause.target)
                .with_context(|| format!("{id} unknown target {}", clause.target))?;
            ensure!(
                clause.source.starts_with("https://")
                    && !clause.commands.is_empty()
                    && unique(&clause.commands),
                "no distinct API entries or specification in {id}"
            );
            for name in &clause.commands {
                ensure!(
                    api.commands.contains_key(name),
                    "{id} uses {name} outside {}",
                    clause.target
                );
            }
        }
        ensure!(
            !clause.tests.is_empty() && unique(&clause.tests),
            "missing or duplicate case in {id}"
        );
        for case in &clause.tests {
            let test = tests
                .get_mut(case)
                .with_context(|| format!("unknown case {case} in {id}"))?;
            ensure!(
                compatible(&clause.target, &test.mode),
                "{case} runs in {}, incompatible with {id}",
                test.mode
            );
            test.clauses.insert(id.clone());
        }
        Ok(())
    }
    fn validate(&self, clauses: &[Clause], tests: &mut Tests) -> Result<()> {
        let mut targets = BTreeSet::new();
        let mut ids = BTreeSet::new();
        for clause in clauses {
            ensure!(
                ids.insert(&clause.id),
                "duplicate requirement {}",
                clause.id
            );
            self.bind(clause, tests)?;
            targets.insert(clause.target.as_str());
        }
        for target in PROFILES {
            ensure!(targets.contains(target), "no requirements for {target}");
            let profile = &self.profiles[target];
            for &case in profile.baseline_tests {
                ensure!(
                    clauses
                        .iter()
                        .any(|c| c.target == target && c.tests.iter().any(|t| t == case)),
                    "{target} has no clause for its baseline case {case}"
                );
            }
            let mapped = clauses
                .iter()
                .filter(|c| c.target == target)
                .flat_map(|c| &c.commands)
                .collect::<BTreeSet<_>>();
            if target.starts_with("egl.") || target.starts_with("glx.") {
                for command in profile.commands.keys() {
                    ensure!(
                        mapped.contains(command),
                        "no linked platform probe for {target} {command}"
                    );
                }
            } else if target.starts_with("gl.") || target.starts_with("gles2.") {
                for name in [
                    "glGetStringi",
                    "glEGLImageTargetTexture2DOES",
                    "glEGLImageTargetRenderbufferStorageOES",
                ] {
                    ensure!(
                        mapped.iter().any(|cmd| cmd.as_str() == name),
                        "missing EGLImage check for {target} {name}"
                    );
                }
            }
        }
        for name in [
            "VkPhysicalDeviceFeatures",
            "VkPhysicalDeviceVulkan11Features",
            "VkPhysicalDeviceVulkan12Features",
            "VkPhysicalDeviceVulkan13Features",
        ] {
            ensure!(
                self.features.contains_key(name),
                "missing feature table {name}"
            );
        }
        for (case, test) in tests.iter() {
            ensure!(!test.clauses.is_empty(), "orphan test in P0 matrix: {case}");
        }
        ensure!(
            clauses.iter().any(|c| c.target == "vulkan.1.3.common"
                && c.tests.iter().any(|t| t == "VK-REQ")
                && c.commands
                    .iter()
                    .any(|s| s == "vkGetPhysicalDeviceFeatures2")),
            "missing Vulkan feature discovery coverage"
        );
        Ok(())
    }
    pub(super) fn check(&self, write: bool) -> Result<()> {
        let mut clauses = Vec::new();
        for path in crate::package::files(Path::new("profiles/clauses"))? {
            ensure!(
                path.extension().is_some_and(|s| s == "toml"),
                "unexpected requirement file {}",
                path.display()
            );
            let src: Source = toml::from_str(&fs::read_to_string(&path)?)
                .with_context(|| format!("invalid clauses in {}", path.display()))?;
            ensure!(
                !src.clause.is_empty(),
                "empty clause file {}",
                path.display()
            );
            clauses.extend(src.clause);
        }
        clauses.sort_by(|a, b| a.id.cmp(&b.id));
        let mut tests = catalog()?;
        self.validate(&clauses, &mut tests)?;
        let records = json!({
            "schema":1,
            "commands_sha256":digest(self.commands.as_bytes()),
            "registry_lock_sha256":digest(super::LOCK.as_bytes()),
            "profiles":self.profiles,
            "vulkan_feature_query":{"tests":["VK-REQ"],"structures":self.features},
            "clauses":clauses,
            "tests":tests,
        });
        let serialized = serde_json::to_string_pretty(&records)? + "\n";
        if write {
            fs::write(OUTPUT, serialized)?;
        } else {
            ensure!(
                fs::read_to_string(OUTPUT)? == serialized,
                "stale requirements scope, review cargo xtask generate"
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unknown_commands_missing_tests_and_profile_leaks_are_rejected() {
        let mut data = Inventory::default();
        let es = PROFILES[0];
        assert!(data.add_profile(es.into(), BTreeMap::new(), &[]).is_err());
        data.add_profile(
            es.into(),
            BTreeMap::from([("glDispatchCompute".into(), "GL_ES_VERSION_3_1".into())]),
            &[],
        )
        .unwrap();
        let mut clause = Clause {
            id: "ES-PROBE".into(),
            target: es.into(),
            source: "https://registry.khronos.org/".into(),
            section: "Compute".into(),
            requires: "Test the compute stage".into(),
            tests: vec!["CTS-ES32".into()],
            commands: vec!["glDispatchCompute".into()],
        };
        let mut tests = catalog().unwrap();
        data.bind(&clause, &mut tests).unwrap();
        for list in [
            vec![],
            vec!["GONE"],
            vec!["VK-QUEUE"],
            vec!["CTS-GL33"],
            vec!["CTS-ES32", "CTS-ES32"],
        ] {
            clause.tests = list.into_iter().map(String::from).collect();
            assert!(data.bind(&clause, &mut tests).is_err());
        }
        clause.tests = vec!["CTS-ES32".into()];
        clause.commands[0] = "glBegin".into();
        assert!(data.bind(&clause, &mut tests).is_err());
        assert!(data.add_features("Empty", 2, vec![]).is_err());
        assert!(
            data.add_features("Repeated", 2, vec!["flag".into(), "flag".into()])
                .is_err()
        );
    }
}
