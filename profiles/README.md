# P0 evidence

`cargo xtask verdict --manifest dist/graphics.json --runs runs` reads only the
selected package and evidence. It emits a JSON report. Exit 1 means a measured
assertion failed. Exit 2 means the package, matrix or evidence is incomplete.
Exit 0 requires complete support on every applicable device. The command never
publishes, writes a release file, updates budgets or changes a baseline.

The plans, board files and CTS catalog are compiled into the verifier. Its plan
digest hashes the bytes of `p0.toml`, `bench.toml`, `boards/r36s.toml`,
`boards/r36max2.toml`, `boards/h700.toml` and `cts.lock.json` in that order, each preceded by
its little-endian u64 length. Any change requires matching evidence. Empty
pins and the unset H700 panel mode are unresolved requirements. Obtain the
hardware identity and freeze the authorized workloads, CTS revision, benchmark
inputs and analysis policy before collecting release evidence.

## CTS case lists and logs

[cts.lock.json](cts.lock.json) records 114 groups from
[VK-GL-CTS](https://github.com/KhronosGroup/VK-GL-CTS). The GL and ES tags
`opengl-cts-4.6.8.1` and `opengl-es-cts-3.2.14.1` share one revision. Vulkan
uses `vulkan-cts-1.3.10.0`. The root hashes cover the GL and ES
`khronos_mustpass/main/mustpass.xml` files and Vulkan's
`external/vulkancts/mustpass/main/vk-default.txt`, in that order.
Each row contains the suite, group ID, upstream path, byte size, Git blob
ID, required flags and the upstream first-EGL-config policy. Review the
export against those roots before updating its digest in the verifier.

Build the upstream suite with Git release metadata for the pinned commit.
The verifier checks the full revision, release ID and the reported renderer
or Vulkan device in the session header. Builds with fallback release metadata
cannot supply this evidence. Run a group from its working directory using the listed flags followed by
`--deqp-caselist-file=<id>.txt --deqp-log-filename=<id>.qpa`. Use full QPA
logs. This keeps the parameters in the header unambiguous. For example,
verify an existing Vulkan depth log from the repository root with

```console
cargo xtask cts-inventory
cargo xtask cts-check --id vk-5 --list /path/to/vk-5.txt --log /path/to/vk-5.qpa
```

For each capture, place both files in `raw/<board>/cts/<suite>/` and
include one `cts.logs` entry per group with `id`, `list_sha256`,
`qpa_sha256`, `arguments` (the full command line without the executable)
and `first_config` (the catalog policy). Each required case must pass once
per assigned group. The verifier rejects reused logs, missing cases, wrong
parameters, incomplete sessions and mismatched result identities. It counts
waivers, unsupported tests, crashes and failures separately.

These checks cover the files submitted. They cannot establish the physical
EGL configuration or the build provenance of the test executable. The
separate `workloads.cts` pin for a reviewed ARM64 test bundle remains unset.
Single-log checks never grant qualification or Khronos certification.

## Candidate and captures

Keep the five unmodified tar archives next to `graphics.json`. Loose files,
if present, must agree. The verifier checks both archive and member digests
and audits the five actual ELF objects. The current development designation
blocks release. Plan and package digests are independent.

Place `index.json` and `raw/` in `runs/evidence/`. All SHA-256 values are
lowercase hexadecimal digests of the original bytes. The typed definitions
in [verdict.rs](../tools/xtask/src/verdict.rs) specify each JSON field.

* The index contains schema 1, the manifest and plan SHA-256 values, one
  probe reference per board and one record per required board and case.
  The record also carries the exact mode, result and capture SHA-256.
  Use `pass`, `fail` or `incomplete`. Every listed case is mandatory.
* `raw/<board>/probe.json` describes real hardware, the selected kernel,
  DTB, image, Weston extension, runtime ID and measured native panel mode.
  Map the five loaded SONAMEs to their file hashes and ELF build IDs. H700
  requires its own pinned host bundle. Its rollback test covers that host.
* `raw/<board>/<case>.json` binds a capture to the probe, plan and package,
  with named expected and observed values. A contradictory observation
  fails even if the collector marked the capture as passing. For presentation
  include ordered frame, submission, input, flip and readback records.
  Keep both Minecraft variants, their Java versions, the Forge mod set,
  CTS counts and paired benchmark samples in their prescribed modes.

Store only indexed evidence under this directory. Retain diagnostic logs,
host benchmarks, QEMU checks and instrumented builds separately. Checksums
bind bytes to a reviewed run. They cannot independently certify the collector
or prove that a hardware assertion is truthful.

## Local prerequisite checks

The read-only preflight inspects the local device tree, panel modes, kernel,
effective application UID and permissions, read-only Runtime 1 mount, its
G31 files and a writable cache. It never opens a DRM device or starts a
remote session. A device's real GPU revision, ioctl support, display ownership
and rendering remain unverified. Selecting `all` compares one local host
against every profile to expose missing inputs.

Use `GIZLET_RUNTIME_1` and `XDG_CACHE_HOME` to select the runtime and cache
directories. The default paths are `/data/device/runtime/1` and
`/data/device/cache`. Keep the following authorized inputs in `G31_ASSETS`
(default `runs/inputs`), outside the source tree's tracked files.

* Use the exact workload keys from `p0.toml` as filenames for the CTS suite,
  both Minecraft inputs and the Forge mod set.
* Use `benchmark_policy` for the frozen policy, and `h700_host` for the
  independently reproducible H700 boot environment.
* Extract `weston/lib/libGLX_g31.so.0` under this directory from the matching
  Weston archive. Its SHA-256 must match the installed graphics manifest.

A missing file and an absent reviewed checksum are separate blockers. The
preflight cannot create checksums for the plan or substitute host test data.

## Offline measurements

Use `cargo xtask analyze --input experiment.json` to compare recorded traces.
The [typed schema](../tools/xtask/src/stats.rs) and
[synthetic test inputs](../tools/xtask/src/stats/tests.rs) define the fields.
Use independent replay rounds for the first experiment and its confirmation.
Mark run order as `AB` or `BA`, alternating within each series. An input
window has the same replay time interval, work units and image checkpoint
in both arms. It may contain different numbers of frames. Unwrap KMS
sequence numbers and record each target relative to the preceding actual
flip. All frame times and budgets use nanoseconds.

The offline report includes absolute guards and paired confidence intervals.
Sensitivity runs use the planned and doubled contiguous input-window lengths,
then whole rounds. A null interval for zero missed refreshes records exposure
without claiming an improvement. This analysis cannot qualify a package.
