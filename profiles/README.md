# P0 evidence

`cargo xtask verdict --manifest dist/graphics.json --runs runs` reads only the
selected package and evidence. It emits a JSON report. Exit 1 means a measured
assertion failed. Exit 2 means the package, matrix or evidence is incomplete.
Exit 0 requires complete support on every applicable device. The command never
publishes, writes a release file, updates budgets or changes a baseline.

The plans, board files and catalogs are compiled into the verifier. Its plan
digest hashes the bytes of `p0.toml`, `bench.toml`, `boards/r36s.toml`,
`boards/r36max2.toml`, `boards/h700.toml`, `cts.lock.json` and
`requirements.json` in that order, each preceded by
its little-endian u64 length. Any change requires matching evidence. Empty
pins and the unset H700 panel mode are unresolved requirements. Obtain the
hardware identity and freeze the authorized workloads, CTS revision, benchmark
inputs and analysis policy before collecting release evidence.

## Host coordination and resumption

The default commands keep device execution disabled. With a package in
`dist/`, `cargo xtask probe-dispatch` checks the snapshot and exercises
all three task selections. It injects a failed first attempt, an interruption
and a subsequent change of conditions on one board. The checks can pass
on a workstation with no connected device. The check returns no qualification.

The following forms rehearse one scope after the usual host checks.

```console
cargo xtask accept --plan profiles/p0.toml --simulate
cargo xtask test --profile all --suite required --simulate
cargo xtask bench --profile all --plan profiles/bench.toml --simulate
```

The scopes contain 210, 201 and 9 work items respectively. Acceptance builds
the package twice. The other scopes require an existing package from the same
source tree. Rehearsals write below `runs/simulation/`, keep `submitted` false
and cannot grant a successful verdict. Expect exit 2 unless a host check fails.

### Explicit adapter contract

Only a caller who passes `--runner /absolute/path/to/adapter` opts into
dispatch. This flag replaces `--simulate` on one of the three commands.
The adapter is an operator-supplied program that connects to the configured
test hosts and runs the cases. The repository does not supply board access,
deployment addresses or authorized content. No command is taken from a run
directory or from a package.

The [coordinator](../tools/xtask/src/verdict/dispatch.rs) runs one program
per request, without a shell. Its working directory is a fresh absolute
attempt directory. Its only argument names the UTF-8 JSON file
`request.json` in that directory. Standard input is closed for reading.
The coordinator keeps `stdout.log` and `stderr.log`. Exit codes are 0 for
success, 1 for a measured failure and 2 for an incomplete attempt. An exit
code alone cannot establish a case result. Abnormal termination, timeout
or a missing receipt leaves the requested case incomplete. The adapter must
finish the request synchronously and release its workers. The coordinator
reaps its direct child and stops remaining processes in that group.

Each request contains `schema` 1, `phase`, a fresh campaign `run_id`,
`board` and `plan_sha256`. All digests use lowercase hexadecimal SHA-256.
See [the protocol types](../tools/xtask/src/verdict/dispatch/protocol.rs)
for exact response fields. Reject unknown identities before running code.

| Phase | Additional request fields | Adapter obligations | Limit |
| --- | --- | --- | --- |
| `check` | `host`, `soc`, `native`, `runtime` | Check availability, inputs, authorization and exclusive access before building. Return 0 only if ready. | 120 s |
| `stage` | `host`, `manifest_sha256`, `package`, `runtime` | Transfer the complete six-file snapshot, verify its contents on the selected host and sample its loaded driver and current conditions. Return `probe.json` and `deployment.json`. | 30 min |
| `run` | `case`, `mode`, `manifest_sha256`, `probe_sha256`, `conditions_sha256`, `task_sha256` | Verify the selected device, candidate and conditions still match. Run that one case and return `capture.json` plus `receipt.json`. Keep case-specific artifacts in this directory. | 24 h |

The probe and capture use the hardware evidence types below. A deployment
receipt contains `run_id`, `manifest_sha256`, `plan_sha256`,
`probe_sha256` and a `conditions` object. Pin the runtime dependencies
excluding the tested driver, build configuration, tools, workloads and
power plan with `dependencies_sha256`, `configuration_sha256`,
`tools_sha256`, `workloads_sha256` and `power_sha256`. Also supply stable
nonempty strings for `thread_policy`, `queue_policy`, `cache_policy` and
`device_mode`. The coordinator hashes the validated fields in their declared
order. Use the returned `conditions_sha256` and `task_sha256` in the case
receipt along with `run_id` and the digest of the capture bytes in
`capture_sha256`. The adapter is responsible for making fresh observations.
Changing only a timestamp cannot substitute for checking actual conditions.

For CTS cases put the list and QPA files under `cts/<case>/` next to the
capture. Keep frame traces, metrics, comparison images and replay inputs
with the original attempt. The coordinator retains the request as
`manifest.json` and only imports typed evidence into the strict index.
A device check or case failure does not stop independent work.
The coordinator never changes a performance baseline or requests publication.

### Checkpoints and verdicts

Attempts live under `runs/<manifest-sha256>/<board>/<case>/<run-id>/`.
Each build has its own `current.json` and `campaigns/<run-id>/` snapshots.
A completed campaign has a regular evidence index and raw files. To audit
a particular snapshot, pass its campaign directory as `--runs`. With
`--runs runs`, the verifier selects the managed campaign for that build
when present. With no managed pointer it retains the imported
`runs/evidence/` convention described below. A malformed or interrupted
managed selection blocks qualification.

Every retry checks the entire relevant prior index, the original deployment
receipt and the current device probe. Only a verified pass with matching
candidate, plan, board, case, mode, probe bytes and conditions is reusable.
An unavailable board supplies no current evidence. Its last checkpoint
is kept for review when it reconnects. A measured failure remains in the
checkpoint during a retry. Completed replacement captures have one row
per case. Earlier attempts remain available separately. The advisory lock
covers selection, execution and evaluation, and the adapter inherits a
reference to it so a coordinator restart cannot overlap its running child.

## Requirement coverage

[requirements.json](requirements.json) is generated by `cargo xtask generate`
from the locked XML, the P0 matrix and [reviewed clauses](clauses/).
The command map records the first applicable registry feature or extension
for each entry point in each profile. This includes explicit consumer
requirements such as desktop EGLImage import. The Vulkan tables include
the 1.0 feature structure and promoted feature records through 1.3. A
field appearing in the registry does not imply that hardware supports it
or that an application enabled it.

Use `tests[case].clauses` to find the relevant requirements and
`tests[case].boards` for applicable hosts. Join these records to the
verdict's `cases[board][case]` using the exact requirements SHA-256.
The profile's `baseline_tests` identify general checks for its API. A
clause names the specific operations exercised by its probes.
Missing observations remain incomplete. Commands, runtime capability
queries, successful execution and formal conformance are separate facts.
Every driver build and verification checks the generated files against
the current inputs. Changes to a test ID, mode, command or clause require
review and regeneration.

The six targeted probes `ES-TESS`, `FMT-BLOCK`, `GL-LIMIT`, `VK-REQ`,
`VK-QUEUE` and `PACK-FAIL` must supply `boundaries` in a passing capture.
For each mapped clause, provide its `clause` ID, nonempty named integer maps
`query` and `inputs`, a list of `checks` naming measured assertions in the
same capture, and a `replay` identifier. Multiple boundary inputs can
exercise the same clause. A check mismatch still fails when these
details are absent. Other cases may include a subset of their boundary
observations. Keep the original reproduction data with the run.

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

Keep the run directory, evidence tree and referenced files free of
symlinks. The decoder rejects duplicate keys at every JSON nesting level,
including escaped spellings of the same key. Use canonical Panfrost render
node names from `/dev/dri/renderD128` through `/dev/dri/renderD191`.
An assertion needs a unique, nonblank name and integer expected and
observed values. Malformed or ambiguous checks cannot establish a pass
or a measured failure. An independent valid mismatch still fails the case.

### Interrupted and duplicate observations

The report splits the fixed matrix into `pending` and `verified`. Each
pending item includes its board, case, mode and latest outcome. A verified
item includes the matching probe and capture digests. The manifest and
plan digests apply to the entire report. This is a read-only assessment.
Before resuming a run, recheck the original index and the current device
and execution conditions. Do not infer eligibility from a past count.

Every repeated board probe invalidates passes for that board. Every
repeated case or reused CTS log invalidates all passes that depend on it,
regardless of index order. A matching failed observation still counts as
a failure when an interruption prevented the remaining checks. A failure
in another build, plan, workload or mode cannot be substituted.

## Gizlet OS recovery

Five captures require an additional `recovery` object. Its `case` must match
the indexed case. Record `staged`, `previous`, `previous_verdict_sha256`
and the case-specific `observations` defined in
[recovery.rs](../tools/xtask/src/verdict/recovery.rs). Both generations
include the generation name, manifest SHA-256, Runtime 1 ID, image SHA-256,
Weston SHA-256 and Launcher binary SHA-256. The staged manifest, image,
runtime ID and Weston must agree with the selected candidate and board
probe. Preserve the previous verified combination and its original verdict.
Use the same staged and previous identities, including Launcher hashes
and the previous verdict digest, across every recovery case on a board.
Conflicting records invalidate the affected passes. A recorded digest
alone cannot authenticate that earlier verdict.

- `MIXED-GENERATION` records all four pairings of Runtime 1 with a
  Weston/Launcher pair. Both checks must accept matching generations and
  report `generation_mismatch` before activating either mixed combination.
  Preserve both PIDs, the image of origin for initial mappings and delayed
  loads, and the separate cache namespaces.
- `OTA-19` on Gizlet OS records a private Launcher request and its actual
  page-flip completion. The nonzero trial tag is the little-endian first
  eight bytes of SHA-256 over generation name, one NUL and manifest digest
  text, clamped to at least one. Display generation, frame, cookie, CRTC
  and framebuffer must also match. KMS sequence zero is valid after wrap.
  Link the Launcher frame to the capture by frame ID, readback digest and
  the KMS event timestamp converted to nanoseconds. Measure submission,
  completion and confirmation separately from the start of supervision
  on one monotonic clock. Confirm exactly once after the completed visible
  frame, with the expected renderer and no draw error, before 45 seconds.
- `ROLLBACK` covers `probe`, `application` and `display` failures on all hosts.
  `OTA-ROLLBACK` covers `manifest`, `extension`, `no_flip` and `interrupted`
  separately on R36S and R36MAX2. The independent H700 `HOST-ROLLBACK`
  records the selected staged combination in `active_before_interrupt`
  for its `interrupted` drill. This provides no Gizlet OTA credit.
  Each drill must leave the failed attempt unconfirmed, restore the entire
  prior combination, show a Launcher frame, preserve saves and leave the
  old process intact.

Missing, duplicated, malformed or unrelated evidence remains incomplete.
A verified mismatch in the observed behavior fails the case. Keep host
fault injection and simulated event streams separate from device captures.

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

## Command recording on the host

Run `cargo xtask bench --profile host --plan profiles/bench.toml` from the
workspace root. The `commands.matrix` section covers 1, 64 and 1,024 draws
per frame with 0%, 25% and 100% scissor changes. A complete cycle spans
multiple frames in the one-draw case. Each draw count uses a common calibrated
batch size for all three rates. The runner rotates the first rate and keeps
36 samples per group. It records wall time and thread CPU time for recording,
sealing and resolving snapshots, expansion, v7 encoding and the final checks
on both job chains. Each encoded triangle must retain its selected pixel.

For allocation counts, run a separate instrumented build.

```console
cargo run --release --offline --locked -p xtask --features bench-alloc -- bench --profile host --plan profiles/bench.toml
```

This mode measures allocations in an additional replay. Keep its timings
separate from the normal release build. The report preserves raw samples,
empty-loop times and copy counts with their scope. Submission, GPU work and
presentation require real hardware. The host runner opens no render node.

## Hardware performance evidence

The coordinator and the verifier both recompute performance from raw capture
files. A collector's summary, offline analysis report or asserted pass cannot
replace the trace. The [policy pin](bench.toml) remains unset until the
actual scenarios, budgets and comparison builds have been reviewed.

### Freezing the experiment

Prepare one UTF-8 JSON file named `benchmark_policy` in the configured
asset directory. Pin its exact bytes as `policy_sha256` in `bench.toml`
before collecting results. Use schema 1 with a `scenes` array. Include at
least one scenario per board for each of `CPU-COMMAND`, `GPU-MEMORY` and
`END-TO-END`. List every workload needed for that case. All listed scenes
must pass individually. The [typed definitions](../tools/xtask/src/stats/qualification.rs)
and [end-to-end test](../tools/xtask/src/verdict/index/tests/dispatch/benchmark.rs)
describe the format. The test uses synthetic inputs and deliberately
artificial thresholds.

| Scene field | Meaning |
| --- | --- |
| `id`, `case`, `feature` | A unique local ID, a required case and the one intervention under test. Use 1–128 ASCII letters, digits, hyphens or underscores for the ID. The name `policy` is reserved. |
| `conditions_sha256` | Digest of the reviewed deployment conditions, computed in the same order as the stage receipt. |
| `group` | The complete analysis group from [stats.rs](../tools/xtask/src/stats.rs), including the board revision, kernel, common runtime, tools, queue, cache, workload, display and power settings. |
| `output` | Exact `resolution` as width and height, `format`, `samples` and `quality`. |
| `timeline` | Ordered contiguous windows of `[start_ns, end_ns, units]`. Every replay must perform the prescribed work at these input positions. |
| `unit`, `primary_limit` | Use `ns_per_unit` for a maximum or `units_per_second` for a minimum. The limit applies to each candidate replay and the unit must agree with `plan.throughput`. |
| `plan` | The frozen analysis plan. Include the seed, confidence, resampling counts, noise and effect limits, block lengths and all frame, latency, memory and queue guards. |
| `baseline` | Set `kind` explicitly to `first` for an initial configuration. Set it to `history` with the approved `driver_sha256` and `image_sha256` once a baseline exists. Missing history cannot implicitly select an initial run. |

Use the SHA-256 of the full graphics manifest for `driver_sha256`. Keep
that digest and the complete image digest out of the group key. The
candidate image must match the device probe. The feature comparison uses
one build and image with the feature disabled in A and enabled in B.
The historical comparison keeps the feature enabled and uses the pinned
reference driver and image in A.

### Collecting and replaying a case

A benchmark capture carries a `performance` object with `policy_sha256`,
`conditions_sha256` and `trials`. Each entry in `trials` has its scene
`id` and a `sha256` of the original trial file. Place `policy.json`, a
byte-for-byte copy of the policy, and every `<id>.json` trial under
`bench/<case>/` next to `capture.json`. Only regular pinned files up to
128 MiB each are accepted. A checkpoint preserves these under
`raw/<board>/bench/<case>/` so a retry can be assessed after the original
adapter directory is gone.

A trial carries schema 1, `board`, `case`, `probe_sha256`, `id`,
`output`, `warmup_frames`, `optimization` and, when required, `history`.
Each comparison contains the complete analysis input described below.
Also provide `controls.optimization` and, for a pinned historical comparison,
`controls.history`. Each has its exact `reference` arm and two arrays named
`experiment` and `confirmation`. Each entry holds a unique `id` and `arms`,
a pair of window arrays for two independent reference replays. The
verifier recalculates each A/A metric and checks its order and exposure.
An A/A interval cannot overlap another measurement.
Map each independent A/A and A/B round ID to its two warmup counts. Require at least
120 warmup frames, 1,800 distinct completed frames and 30 seconds between
the first and last actual flip in each arm. Repeated displays contribute
to the stall and repeat guards. The actual timestamps must confirm the
declared AB or BA order and the separate confirmation. Compare timestamps
within each comparison's clock domain. Check the measured cadence against
the unwrapped KMS sequence.

Include at least two ordered presentation checkpoints per comparison in
the capture's `frames`. Match each to the final candidate frame of its
window by frame ID, input time, flip time and readback SHA-256. A checkpoint
must have a distinct submission ID within its comparison. Keep measured
failures even if the collector reported success. Unmatched conditions,
missing scenarios or inconclusive intervals require another run. The
verdict exposes per-scene analyses under `benchmarks`.

## Offline measurements

Join `CLOCK-23` to `CPU-COMMAND`, `GPU-MEMORY` and `END-TO-END` in the
[P0 plan](p0.toml) using frame and submission identifiers. Preserve the
original clock domain of every interval and use the [reviewed input and
budget policy](bench.toml) when comparing builds.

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
