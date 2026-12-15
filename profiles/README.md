# P0 evidence

`cargo xtask verdict --manifest dist/graphics.json --runs runs` reads only the
selected package and evidence. It emits a JSON report. Exit 1 means a measured
assertion failed. Exit 2 means the package, matrix or evidence is incomplete.
Exit 0 requires complete support on every applicable device. The command never
publishes, writes a release file, updates budgets or changes a baseline.

The plan and the three board files are compiled into the verifier. Its plan
digest hashes the bytes of `p0.toml`, `bench.toml`, `boards/r36s.toml`,
`boards/r36max2.toml` and `boards/h700.toml` in that order, each preceded by
its little-endian u64 length. Any change requires matching evidence. Empty
pins and the unset H700 panel mode are unresolved requirements. Obtain the
hardware identity and freeze the authorized workloads, CTS revision, benchmark
inputs and analysis policy before collecting release evidence.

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
