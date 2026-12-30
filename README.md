# G31

Experimental Rust userspace graphics drivers for Mali-G31 on Linux AArch64
(RK3326 and H700). This tree is independent of Gizlet OS. The development
package has **no qualified graphics API or board**. Keep it out of production
images, OTA and application dependencies.

## Local checks

Use rustup with the checked-in Rust 1.100.0 toolchain, a C11 compiler, xz and
the GNU Linux AArch64 Rust target. On macOS, install Zig for the Linux ABI
checks. Cross-linking also uses cargo-zigbuild and llvm-objcopy. Set
`OBJCOPY` if the cross tool is not on PATH.

```console
cargo fetch --locked
cargo xtask fetch
cargo xtask verify
cargo xtask replay --case tests/replay/fused-es
cargo xtask replay --case tests/replay/short-spirv
```

Cargo fetches the locked Rust dependencies. The second command reads
[the bundled inputs](registry/inputs.tar.xz) offline and installs only the
SHA-256 verified registry, UAPI and SDK files under `target/registry`.
Verification also runs offline. It checks
the generated API inventory, C and Rust layouts, replay signatures, format,
workspace tests and Linux target compilation. Run `cargo xtask generate` only
when intentionally changing registry pins. To refresh the inputs after
reviewing a lock change, run `cargo xtask bundle-registry` with an empty
`target/registry` cache and curl installed. This maintainer command fetches
missing files from the pinned URLs. Check the upstream notices under
`registry/licenses` and review the diff in
[commands.tsv](registry/commands.tsv) and the generated
[requirements catalog](profiles/README.md#requirement-coverage) before
committing. The catalogs list interfaces and behaviors to validate.

## Building a candidate

```console
cargo xtask build --target aarch64-unknown-linux-gnu --release
cargo xtask package --manifest dist/graphics.json
```

Use `cargo xtask reproduce` for two clean builds and a comparison of every
unstripped binary and packaged file. Linux ARM64 also runs the private ABI
test against the built core. The [CI workflow](.github/workflows/ci.yml)
uses a self-hosted Linux ARM64 runner for these jobs. Loader tests require
system GLVND, libvulkan, X11 development headers, Xvfb, xauth, pkg-config
and timeout. The [public SDK](packaging/sdk/README.md) includes the pinned
graphics headers, linker inputs and three examples for application builds.

Branch and PR validation records the tested commit and file checksums.
Pushes to main and manual non-PR runs with `upload` enabled also run an
independent archive job. It rebuilds exactly the tested commit on ARM64
and compares the complete checksum list before retaining the artifacts.

```console
cargo xtask probe-sdk
cargo xtask probe-egl
cargo xtask probe-gles-reference
cargo xtask probe-glx
VK_DRIVER_FILES="$PWD/dist/runtime/share/vulkan/icd.d/g31_icd.json" \
  LD_LIBRARY_PATH="$PWD/dist/runtime/lib" VK_LOADER_LAYERS_DISABLE='~implicit~' \
  cargo test --locked --offline -p g31-vulkan system_loader -- --ignored
```

The EGL test checks client dispatch and actual library paths. GLX uses
two virtual screens. One fixture forces the vendor solely to diagnose
dispatch. The Vulkan loader test exercises instance and allocator lifetimes,
with no exposed physical device. These tests cannot qualify rendering.

The GL and GLES software checks build the applications from the staged
fixtures and SDK. They check [samplers and pixel transfers](docs/architecture.md#sampling-and-pixel-transfers),
[compressed 2D textures](docs/architecture.md#compressed-2d-textures),
[multisample resolves](docs/architecture.md#multisample-framebuffers),
[eight color outputs](docs/architecture.md#multiple-color-outputs),
[tile blending](docs/architecture.md#tile-blending),
[advanced ES equations and barriers](docs/architecture.md#advanced-es-blending),
[transform feedback and primitive counts](docs/architecture.md#transform-feedback-and-primitive-queries),
[point, line and flat shading](docs/architecture.md#points-lines-and-flat-interpolation),
[clipped polygon boundaries](docs/architecture.md#clipped-polygon-boundaries),
[geometry emission, scans and atomic counts](docs/architecture.md#geometry-shaders),
[ES tessellation and shared patch boundaries](docs/architecture.md#es-tessellation),
[GPU-generated GLES draws](docs/architecture.md#gles-indirect-draws),
[normalized and integer texture copies](docs/architecture.md#framebuffer-copies-to-textures),
[compute shader writes](docs/architecture.md#gles-compute),
[signed and unsigned SSBO atomics](docs/architecture.md#gles-storage-buffer-atomics) and
[R32I and R32UI image atomics](docs/architecture.md#integer-image-atomics).
They run on Mesa llvmpipe through system GLVND, Mesa EGL, the software
DRI driver and the system GBM library. The ARM64 job also runs
[uniform block](docs/architecture.md#uniform-buffer-objects),
[buffer texture](docs/architecture.md#buffer-textures),
[indexed instance](docs/architecture.md#indexed-instances-and-flat-integer-inputs)
and [compute image load and store](docs/architecture.md#compute-image-stores)
tests. The image tests chain RGBA8 compute passes across mip levels
and check in-place reads, partial writes and missing inputs. The
[indirect image test](docs/architecture.md#indirect-image-dispatch)
uses shader-generated group counts and commands with a mix of host
and GPU words. The ES 3.2 atomic tests compare native R32I and R32UI
storage with same-size integer views of RGBA8 storage.
The [fragment discard reference](crates/egl/tests/discard.c) checks alpha
thresholds, depth, stencil and occlusion queries on llvmpipe. See
[fragment coverage and the staging switch](docs/architecture.md#fragment-discard-and-late-depth-tests)
for the compiler subset and CPU instruction checks.
[Sample query tests](docs/architecture.md#sample-queries) cover empty
intervals, full clears, reused names, multisampling and framebuffer
changes. Actual G31 sample counts and latency need board validation.
The image-store and vertex fixtures also check recordings against the packaged core
without opening a render node. Only the independent software arm reads
rendered pixels on the host.
Set `G31_TEST_GLES_REFERENCE=1` to include them in local
`cargo xtask accept --plan profiles/p0.toml` runs on Linux ARM64.

For [Vulkan diagnostic coverage](docs/vulkan.md), the ARM64 workflow also
checks transfers, draw calls and blits through the system Vulkan loader.
The [draw parameter tests](docs/vulkan.md#draw-parameters) exercise original
vertex and instance values across triangle batches. The
[indirect dispatch checks](docs/vulkan.md#gpu-indirect-dispatch) cover
GPU patching, zero work, dynamic bounds, replay and fence failures.
The [robust buffer tests](docs/vulkan.md#robust-buffer-access) exercise
incomplete storage and uniform words, descriptor updates after recording,
indirect replay and missing vertex attributes.
The [imageless framebuffer test](docs/vulkan.md#imageless-framebuffers)
alternates draw and resolve attachments on the same framebuffer.
The [timestamp tests](docs/vulkan.md#timestamp-queries) check host and queue
reset, ordered GPU markers, result copies and replay across compute and
graphics work. The hardware clock path is diagnostic and requires a
supported Panfrost system counter.
The [workgroup test](docs/vulkan.md#zero-initialized-workgroup-memory)
checks shared memory before and after inter-invocation communication,
including cases where only one output row fits in the final group.
The [uniform layout workload](docs/vulkan.md#standard-uniform-buffer-layout)
checks arrays and nested records with static, dynamic and inline input.
The [integer dot tests](docs/vulkan.md#integer-dot-products) compare signed,
unsigned and mixed dot products and final saturating additions against
wide integer calculations.
The [compute subgroup tests](docs/vulkan.md#compute-subgroups) exercise
all 64 supported X sizes, independent size-control and full-subgroup
features, and election readback using two software subgroup widths.
The [ballot and broadcast tests](docs/vulkan.md#broadcast-and-ballot) check
static and runtime sources, packed extended types, subgroup masks, counts
and the preservation of all unused output words.
The [atomic storage tests](docs/vulkan.md#integer-storage-buffer-atomics)
check shared signed and unsigned counters, old values, discarded returns
and direct and indirect commands.
The [memory model tests](docs/vulkan.md#vulkan-memory-model) check release
and acquire across dispatches at queue family and device scope, with
legacy barriers and synchronization2.
The [device address tests](docs/vulkan.md#buffer-device-addresses) follow
a GPU-written pointer table, check address lifetimes across queue waits
and verify the complete result and guard bytes on the software ICD.
The [compute uniform tests](docs/vulkan.md#compute-uniform-inputs) cover
inline and buffer-backed data, partial writes, templates, dynamic offsets,
signed 32-bit specialization and replay of simultaneous-use commands.
It also exercises [pipeline caches, private data and maintenance4](docs/vulkan.md#pipeline-caches-and-vulkan-13-object-features),
including isolated processes for warmup and recovery.
The [sampled-image workload](docs/vulkan.md#sampled-images-and-blits) checks
54 source formats at the core boundary. A separate Lavapipe run with the
Khronos validation layer compares pixels and raw blocks for the formats
that the software driver exposes.

```console
cargo xtask probe-vk-commands
cargo xtask probe-wsi
cargo xtask probe-wayland-wire
cargo xtask probe-vk-reference
```

The [presentation checks](docs/vulkan.md#presentation) use an isolated
test surface, private Wayland sockets and virtual X servers. The Wayland
protocol fixtures require libwayland-client 1.23 or newer. The installed
ICD exposes platform extensions only in explicit diagnostic mode.

## Code and measurements

- [Architecture and packaging](docs/architecture.md) covers ownership,
  shared-library boundaries, target layout and integration.
- [Checks on a board](tests/device/README.md) draw with OpenGL ES and Vulkan
  on real hardware and compare the pixels. `cargo xtask build-checks` builds
  them. Run them after a change to submission, formats or shaders.
- [The profile](tools/pgo/README.md) tells the compiler which code of the
  driver runs often. `cargo xtask build` uses it.
- [Bifrost vectors](crates/bifrost/tests/v7/README.md) and
  [shader fixtures](crates/compiler/tests/shaders/README.md) describe
  hardware-independent checks.
- [Qualification](profiles/README.md) describes immutable plans, workload
  pins and evidence required for the three boards.
- [tools/probe](tools/probe/src/main.rs) builds a standalone render-node
  probe. It submits jobs only when explicitly given `--submit`. No hardware
  probes are selected by the ordinary test suite.
  On a dedicated G31 test board, `g31-probe /dev/dri/renderD128 --submit --trig`
  runs only the periodic lookup probe. It returns 64 pairs of raw FP32
  sine and cosine words in phase order after checking a second range of
  inputs with the same low six bits.
  Use `g31-probe /dev/dri/renderD128 --submit --timeline 128 2` to
  [correlate physical submissions](docs/architecture.md#offscreen-submission-timeline)
  for 128 frames with at most two frames in flight. Replace `--timeline`
  with `--untraced` to measure the same work without recording the chains.
  For a separate serialized timing run, use
  `g31-probe /dev/dri/renderD128 --submit --markers 16 1 shared`.
  The three additional GPU markers change scheduling and are excluded
  from the ordinary throughput comparison.

```console
cargo run --release --offline --locked -p xtask -- bench --profile host --plan profiles/bench.toml
cargo xtask verdict --manifest dist/graphics.json --runs runs
```

Host benchmark files under runs/host contain scalar shader compilation
samples, paired upload measurements and per-equation blend compilation
costs. Each advanced equation has a single-sample and four-sample
record with a byte count, code hash and 128 fresh timings in nanoseconds.
The feedback cases report program compilation and job encoding separately
for one interleaved stream and four separate streams. The polygon cases
measure kernel compilation and report the code size, per-thread scratch
and input and output bytes per source triangle for up to eight user planes.
Geometry cases cover the six public shader combinations at three grid
sizes. They time fresh shader compilation and repeated scheduling with
cached internal programs separately. The tessellation benchmark measures
initial pipeline construction, resizing a linked pipeline and creating its
job schedule in 18 combinations of domain, spacing and geometry stages.
The 42 block-format cases report decoding time and storage for a 67×61
texture down to its 1×1 mip, including separate native and decoded GPU
upload sizes.
These measurements never count as board evidence.
The verdict for a development package is expected to report incomplete.

## Acceptance

```console
cargo xtask probe --profile all
cargo xtask accept --plan profiles/p0.toml
```

The first command inspects local prerequisites without opening a render
node. The second runs the available host checks, benchmarks, deterministic
builds and Linux loader checks and evaluates existing board evidence.
Run `cargo xtask probe-dispatch` after packaging to rehearse interruption
and resumption across the three profiles. The acceptance, test and benchmark
commands also accept `--simulate` or an [explicit test adapter](profiles/README.md#explicit-adapter-contract).
The default commands never contact a board. Real dispatch requires a
configured operator adapter. Board collectors, CTS and game automation
remain incomplete. Missing inputs or evidence yield exit 2. An assertion
failure yields exit 1. No mode updates a baseline or publishes a release.

Use `cargo xtask cts-inventory` to inspect the pinned suite revisions and
[check an existing QPA log](profiles/README.md#cts-case-lists-and-logs)
against a mandatory case list.
