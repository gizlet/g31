//! Upstream case-list identities and full-text QPA verification. Catalog
//! membership is never inferred from a self-reported total.
use anyhow::{Context, Result, bail, ensure};
use roxmltree::Document;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{HashMap, HashSet},
    fs,
    io::{self, BufRead, BufReader, Write},
    path::Path,
    process::{Command, Stdio},
};

pub const LOCK: &str = include_str!("../../../profiles/cts.lock.json");
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Catalog {
    schema: u32,
    gl: String,
    vk: String,
    roots: [String; 3],
    runs: Vec<Run>,
}
// suite, identity, repository path, byte size, upstream Git blob, flags,
// useForFirstEGLConfig (where applicable).
#[derive(Deserialize)]
struct Run(String, String, String, u64, String, String, bool);
impl Run {
    // tcuCommandLine joins argv[1..] with a single space, without escaping.
    // Use deterministic relative filenames so captures remain relocatable.
    fn parameters(&self) -> String {
        let files = format!(
            "--deqp-caselist-file={0}.txt --deqp-log-filename={0}.qpa",
            self.1
        );
        if self.5.is_empty() {
            files
        } else {
            format!("{} {files}", self.5)
        }
    }
}
fn hex(s: &str, n: usize) -> bool {
    s.len() == n
        && s.bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}
fn catalog() -> Result<Catalog> {
    // Reviewed export of both mustpass.xml documents and vk-default.txt.
    ensure!(
        crate::build::digest(LOCK.as_bytes())
            == "dfea5152078c1a5da61163060698ce3e2cc6877b246efa6e3886881b53760435",
        "CTS catalog differs from the reviewed export"
    );
    let table: Catalog = serde_json::from_str(LOCK)?;
    ensure!(
        table.schema == 1
            && hex(&table.gl, 40)
            && hex(&table.vk, 40)
            && table.roots.iter().all(|s| hex(s, 64)),
        "registry header mismatch"
    );
    let mut ids = HashSet::new();
    let mut groups = HashMap::new();
    for Run(s, id, file, size, blob, args, first) in &table.runs {
        ensure!(
            ids.insert(id)
                && id.bytes().all(|v| v.is_ascii_alphanumeric() || v == b'-')
                && !id.is_empty(),
            "duplicate or invalid CTS group"
        );
        ensure!(
            *size > 0
                && *size <= 128 * 1024 * 1024
                && hex(blob, 40)
                && file.ends_with(".txt")
                && file.starts_with("external/")
                && !file.contains(".."),
            "invalid CTS case-list pin"
        );
        if s == "CTS-VK13" {
            ensure!(
                args.is_empty()
                    && !*first
                    && file.starts_with("external/vulkancts/mustpass/main/vk-default/"),
                "bad Vulkan group"
            )
        } else {
            ensure!(
                args.starts_with("--deqp-") && file.starts_with("external/openglcts/data/"),
                "bad GL group"
            )
        }
        *groups.entry(s.as_str()).or_insert(0usize) += 1;
    }
    ensure!(
        groups
            == HashMap::from([
                ("CTS-VK13", 89),
                ("CTS-GL33", 6),
                ("CTS-GL31-COMPAT", 6),
                ("CTS-ES32", 13)
            ]),
        "missing CTS groups"
    );
    Ok(table)
}
pub fn verify_lock() -> Result<()> {
    catalog().map(drop)
}
pub fn inventory() -> Result<Value> {
    let table = catalog()?;
    Ok(
        json!({"gl_revision":table.gl,"vk_revision":table.vk,"runs":table.runs.len(),"lock_sha256":crate::build::digest(LOCK.as_bytes()),"exit":0,"qualification":false}),
    )
}
#[derive(Deserialize, Debug)]
#[serde(deny_unknown_fields)]
pub struct Log {
    pub id: String,
    pub list_sha256: String,
    pub qpa_sha256: String,
    pub arguments: String,
    pub first_config: bool,
}
#[derive(Default, Debug, Serialize)]
pub struct Count {
    pub required: u64,
    pub pass: u64,
    pub fail: u64,
    pub crash: u64,
    pub incomplete: u64,
    pub skip: u64,
    pub unsupported: u64,
}
impl Count {
    pub fn code(&self) -> u8 {
        if self.fail + self.crash > 0 {
            1
        } else if self.required == 0 || self.pass != self.required || self.incomplete > 0 {
            2
        } else {
            0
        }
    }
}
fn outcome(name: &str, xml: &str, version: &str) -> Result<String> {
    let doc = Document::parse(xml.trim()).context("malformed QPA case")?;
    let root = doc.root_element();
    ensure!(
        root.has_tag_name("TestCaseResult") && root.attribute("CasePath") == Some(name),
        "QPA case identity mismatch"
    );
    ensure!(
        root.attribute("Version") == Some(version)
            && matches!(
                root.attribute("CaseType"),
                Some("SelfValidate" | "Performance" | "Capability" | "Accuracy")
            ),
        "wrong QPA version or case type"
    );
    let mut results = root.children().filter(|n| n.has_tag_name("Result"));
    let status = results
        .next()
        .and_then(|n| n.attribute("StatusCode"))
        .context("missing QPA result")?;
    ensure!(results.next().is_none(), "multiple QPA results");
    Ok(status.to_owned())
}

fn read_qpa(
    list: &str,
    mut log: impl BufRead,
    arguments: &str,
    revision: &str,
    vk: bool,
) -> Result<(Count, String)> {
    let mut expected = HashSet::new();
    for item in list
        .lines()
        .map(str::trim)
        .filter(|s| !s.is_empty() && !s.starts_with('#'))
    {
        ensure!(
            item.len() <= 4096 && !item.contains(char::is_whitespace) && expected.insert(item),
            "invalid or duplicate case name"
        );
    }
    ensure!(!expected.is_empty(), "empty mustpass list");
    let mut count = Count {
        required: expected.len() as u64,
        ..Count::default()
    };
    let mut digest = Sha256::new();
    let mut line = String::new();
    let mut buffer = String::new();
    let mut current: Option<String> = None;
    let (mut started, mut ended) = (false, false);
    let mut timing = false;
    let mut duration = false;
    let mut info = HashMap::new();
    let mut version = String::new();
    loop {
        line.clear();
        // Avoid materializing entire QPA runs (several GB for large suites).
        let max = 64 * 1024 * 1024;
        let len = io::Read::take(&mut log, max + 1).read_line(&mut line)?;
        if len == 0 {
            break;
        }
        ensure!(len as u64 <= max, "oversize QPA line");
        digest.update(line.as_bytes());
        let marker = line.trim();
        if let Some(pair) = marker.strip_prefix("#sessionInfo ") {
            let (key, value) = pair.split_once(' ').context("bad session info")?;
            ensure!(
                !started
                    && !value.is_empty()
                    && info.insert(key.to_owned(), value.to_owned()).is_none(),
                "duplicate or late QPA session field"
            );
        } else if marker == "#beginSession" {
            ensure!(
                ["releaseName", "targetName", "releaseId", "logFormatVersion"]
                    .iter()
                    .all(|k| info.contains_key(*k)),
                "missing QPA session header"
            );
            ensure!(
                info["logFormatVersion"] == "\"0.3.4\"",
                "expected full QPA format"
            );
            version = "0.3.4".to_owned();
            // Require the upstream --git release generator, not the fallback
            // "unknown" or a release label from a different code revision.
            ensure!(
                (info["releaseName"] == revision
                    || info["releaseName"].ends_with(&format!("-g{revision}")))
                    && info["releaseId"] == format!("0x{}", &revision[..8]),
                "wrong CTS source revision"
            );
            if vk {
                let product = info
                    .get("deviceID")
                    .and_then(|s| s.strip_prefix("0x"))
                    .and_then(|s| u16::from_str_radix(s, 16).ok());
                ensure!(
                    info.get("vendorID").map(String::as_str) == Some("0x13b5")
                        && product.is_some_and(|id| id & 0xf00f == 0x7003)
                        && info
                            .get("deviceName")
                            .is_some_and(|s| s.starts_with("Mali-G31 (Gizlet ")),
                    "wrong CTS Vulkan device"
                );
            } else {
                ensure!(
                    info.get("vendor").map(String::as_str) == Some("\"Gizlet\"")
                        && info.get("renderer").map(String::as_str)
                            == Some("\"Mali-G31 (Gizlet G31)\""),
                    "wrong CTS GL renderer"
                );
            }
            ensure!(
                info.get("commandLineParameters") == Some(&format!("\"{arguments}\"")),
                "missing or mismatched CTS command line"
            );
            ensure!(!started, "second session in QPA");
            started = true;
        } else if marker == "#endSession" {
            ensure!(
                started && !ended && !timing && current.is_none(),
                "unmatched session end"
            );
            ended = true;
        } else if marker == "#beginTestsCasesTime" {
            ensure!(
                started && !ended && !duration && !timing && current.is_none(),
                "unexpected timing section"
            );
            timing = true;
            buffer.clear();
        } else if marker == "#endTestsCasesTime" {
            ensure!(timing, "orphan timing section");
            let doc = Document::parse(buffer.trim())?;
            ensure!(
                doc.root_element().has_tag_name("TestsCasesTime")
                    && !doc
                        .descendants()
                        .any(|n| n.has_tag_name("TestCaseResult") || n.has_tag_name("Result")),
                "unexpected data in timing section"
            );
            timing = false;
        } else if let Some(name) = marker.strip_prefix("#beginTestCaseResult ") {
            ensure!(
                started
                    && !ended
                    && !timing
                    && !duration
                    && current.is_none()
                    && expected.remove(name),
                "unexpected or repeated case {name}"
            );
            current = Some(name.to_owned());
            buffer.clear();
        } else if marker == "#endTestCaseResult" {
            let name = current.take().context("orphan case result")?;
            match outcome(&name, &buffer, &version)?.as_str() {
                "Pass" => count.pass += 1,
                "Fail" | "InternalError" | "ResourceError" | "DeviceLost" => count.fail += 1,
                "Crash" | "Timeout" => count.crash += 1,
                "NotSupported" => count.unsupported += 1,
                "Waiver" | "Skip" => count.skip += 1,
                _ => count.incomplete += 1,
            }
        } else if marker.starts_with("#terminateTestCaseResult ") {
            current.take().context("orphan case termination")?;
            count.crash += 1;
        } else if current.is_some() || timing {
            ensure!(
                buffer.len() + line.len() <= max as usize,
                "oversize QPA test result"
            );
            buffer.push_str(&line);
        } else if let Some(seconds) = marker
            .strip_prefix("Run took ")
            .and_then(|s| s.strip_suffix(" seconds"))
        {
            let elapsed = seconds.parse::<f64>()?;
            ensure!(
                started && !ended && !duration && elapsed >= 0.0 && elapsed.is_finite(),
                "unexpected QPA duration"
            );
            duration = true;
        } else if !marker.is_empty() {
            bail!("unexpected data outside QPA case")
        }
    }
    if !started || !ended || !duration || current.is_some() {
        count.incomplete += 1;
    }
    count.incomplete += expected.len() as u64;
    Ok((count, format!("{:x}", digest.finalize())))
}
fn check(table: &Catalog, run: &Run, list: &Path, log: &Path) -> Result<(Count, String, String)> {
    let meta = list.symlink_metadata()?;
    ensure!(
        meta.is_file() && meta.len() == run.3,
        "wrong size for {}",
        run.2
    );
    let bytes = fs::read(list)?;
    // Compute the upstream Git object ID on exactly the bytes checked below.
    let mut process = Command::new("git")
        .args(["hash-object", "--stdin"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()?;
    let wrote = process
        .stdin
        .take()
        .context("git missing stdin")?
        .write_all(&bytes);
    let blob = process.wait_with_output()?;
    wrote?;
    ensure!(
        blob.status.success() && std::str::from_utf8(&blob.stdout)?.trim() == run.4,
        "wrong upstream case list for {}",
        run.1
    );
    ensure!(
        log.symlink_metadata()?.is_file(),
        "expected a regular QPA log"
    );
    let vk = run.0 == "CTS-VK13";
    let (results, hash) = read_qpa(
        std::str::from_utf8(&bytes)?,
        BufReader::new(fs::File::open(log)?),
        &run.parameters(),
        if vk { &table.vk } else { &table.gl },
        vk,
    )?;
    Ok((results, crate::build::digest(&bytes), hash))
}
pub fn evaluate(id: &str, list: &Path, log: &Path) -> Result<Value> {
    let table = catalog()?;
    let row = table
        .runs
        .iter()
        .find(|r| r.1 == id)
        .context("unknown CTS run id")?;
    let (counts, list_sha, qpa_sha) = check(&table, row, list, log)?;
    Ok(
        json!({"id":id,"suite":row.0,"exit":counts.code(),"counts":counts,"qualification":false,
        "list_sha256":list_sha,"qpa_sha256":qpa_sha,"arguments":row.parameters(),"first_config_policy":row.6}),
    )
}
pub fn audit(
    suite: &str,
    logs: &[Log],
    mut resolve: impl FnMut(&str) -> Result<std::path::PathBuf>,
) -> Result<Count> {
    let table = catalog()?;
    let mut required = table
        .runs
        .iter()
        .filter(|r| r.0 == suite)
        .map(|r| (r.1.as_str(), r))
        .collect::<HashMap<_, _>>();
    ensure!(!required.is_empty(), "unknown CTS suite");
    let mut total = Count::default();
    for log in logs {
        let row = required
            .remove(log.id.as_str())
            .context("duplicate, extra or wrong-suite CTS run")?;
        ensure!(
            log.arguments == row.parameters() && log.first_config == row.6,
            "wrong CTS configuration"
        );
        let (counts, list, qpa) = check(
            &table,
            row,
            &resolve(&format!("{}.txt", log.id))?,
            &resolve(&format!("{}.qpa", log.id))?,
        )?;
        ensure!(
            list == log.list_sha256 && qpa == log.qpa_sha256,
            "CTS digest mismatch"
        );
        total.required += counts.required;
        total.pass += counts.pass;
        total.fail += counts.fail;
        total.incomplete += counts.incomplete;
        total.crash += counts.crash;
        total.skip += counts.skip;
        total.unsupported += counts.unsupported;
        if total.code() == 1 {
            return Ok(total);
        }
    }
    total.incomplete += required.len() as u64;
    Ok(total)
}
#[cfg(test)]
mod tests {
    use super::*;
    const HEADER: &str = concat!(
        "#sessionInfo releaseName fixture-g0000000100000000000000000000000000000000\n#sessionInfo releaseId 0x00000001\n",
        "#sessionInfo vendor \"Gizlet\"\n#sessionInfo renderer \"Mali-G31 (Gizlet G31)\"\n",
        "#sessionInfo targetName \"test\"\n#sessionInfo logFormatVersion \"0.3.4\"\n",
        "#sessionInfo commandLineParameters \"--deqp-base-seed=1\"\n#beginSession\n"
    );
    const FLAGS: &str = "--deqp-base-seed=1";
    fn inspect(list: &str, log: impl BufRead, flags: &str) -> Result<(Count, String)> {
        read_qpa(
            list,
            log,
            flags,
            "0000000100000000000000000000000000000000",
            false,
        )
    }
    fn case(name: &str, status: &str) -> String {
        format!(
            "#beginTestCaseResult {name}\n<TestCaseResult CasePath=\"{name}\" Version=\"0.3.4\" CaseType=\"SelfValidate\"><Result StatusCode=\"{status}\">Result</Result></TestCaseResult>\n#endTestCaseResult\n"
        )
    }
    fn run(s: &str) -> Result<u8> {
        let qpa = format!("{HEADER}{s}Run took 0.10 seconds\n#endSession\n");
        Ok(inspect("a\nb\n", qpa.as_bytes(), FLAGS)?.0.code())
    }
    #[test]
    fn exact_set_and_xml_identity() {
        let a = case("a", "Pass");
        assert_eq!(run(&(a.clone() + &case("b", "Pass"))).unwrap(), 0);
        assert_eq!(run(&a).unwrap(), 2);
        assert!(run(&(a.clone() + &a)).is_err());
        assert!(run(&a.replace("Path=\"a", "Path=\"b")).is_err());
        assert!(run(&a.replace("</Result>", "</Result><Result StatusCode=\"Pass\"/>")).is_err());
        assert!(run(&case("c", "Pass")).is_err());
        assert_eq!(run(&(a + &case("b", "NotSupported"))).unwrap(), 2);
    }
    #[test]
    fn a_crash_or_failure_has_priority() {
        assert_eq!(run(&case("a", "Fail")).unwrap(), 1);
        assert_eq!(run(&case("a", "DeviceLost")).unwrap(), 1);
        assert_eq!(
            run("#beginTestCaseResult a\n#terminateTestCaseResult Crash\n").unwrap(),
            1
        );
        let truncated = format!("{HEADER}{}{}", case("b", "Pass"), case("a", "Pass"));
        assert_eq!(
            inspect("a\nb", truncated.as_bytes(), FLAGS)
                .unwrap()
                .0
                .code(),
            2
        );
        assert_eq!(
            audit("CTS-VK13", &[], |_| unreachable!())
                .unwrap()
                .incomplete,
            89
        );
    }
    #[test]
    fn configuration_and_session_framing_are_checked() {
        let qpa = format!(
            "{HEADER}{}{}#beginTestsCasesTime\n<TestsCasesTime/>\n#endTestsCasesTime\nRun took 0.15 seconds\n#endSession\n",
            case("a", "Waiver"),
            case("b", "NotSupported")
        );
        let (count, _) = inspect("a\nb", qpa.as_bytes(), FLAGS).unwrap();
        assert_eq!((count.skip, count.unsupported, count.code()), (1, 1, 2));
        assert!(inspect("a\nb", qpa.as_bytes(), "--deqp-base-seed=2").is_err());
        for change in [
            qpa.replace("Gizlet", "other"),
            qpa.replace("0x00000001", "0xcafebabe"),
            qpa.replace("fixture-g", "other-"),
        ] {
            assert!(inspect("a\nb", change.as_bytes(), FLAGS).is_err());
        }
        assert!(
            inspect(
                "a\nb",
                qpa.replace("0.3.4", "0.3.4-compact").as_bytes(),
                FLAGS
            )
            .is_err()
        );
        assert!(
            inspect(
                "a\nb",
                (qpa + "<?xml version=\"1.0\"?><TestCaseResult/>").as_bytes(),
                FLAGS
            )
            .is_err()
        );
        let catalog = catalog().unwrap();
        assert_eq!(catalog.runs.len(), 114);
        assert!(
            catalog
                .runs
                .iter()
                .find(|r| r.1 == "vk-5")
                .unwrap()
                .parameters()
                .starts_with("--deqp-caselist-file=vk-5.txt ")
        );
    }
}
