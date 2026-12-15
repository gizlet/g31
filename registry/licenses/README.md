# Third-party registry input notices

This inventory covers only the 49 unmodified upstream files in
[`inputs.tar.xz`](../inputs.tar.xz). It assigns no license to G31 code.

[`inputs.tsv`](inputs.tsv) lists the archive path, original SHA-256, exact
SPDX expression where present, accompanying texts and upstream URL for each
file. A dash means that the file has no SPDX license identifier. A pipe
separates text paths. The expression in the source determines how those
texts apply. The original files retain their own copyright notices.

The input hashes come from [sources.lock](../sources.lock) (8 files),
[sdk.lock](../sdk.lock) (35 files under `sdk/`) and
[linux-v7.1.2.sha256](../../crates/linux/tests/linux-v7.1.2.sha256) (6 UAPI
headers). The UAPI source prefix is the one in
[registry.rs](../../tools/xtask/src/registry.rs). Build outputs such as
`uapi.o` are outside this inventory.

## Reading the notices

- 27 files identify Apache-2.0. This includes the OpenGL, GLX and EGL
  registries, EGL headers, both GLES platform headers, Vulkan SDK headers
  and `vk_icd.h`. The full [Apache 2.0 text](Vulkan-Headers/LICENSES/Apache-2.0.txt)
  comes from Vulkan-Headers.
- 9 headers identify MIT. The GL, GLES and GLX API headers carry the
  copyright of The Khronos Group Inc., 2013–2026. The Panfrost UAPI header
  credits Broadcom and Collabora. The [MIT text](Linux/LICENSES/preferred/MIT)
  includes the upstream template. Read it with the actual notices in each
  header.
- `vk.xml` identifies Apache-2.0 OR MIT. Both texts and the upstream
  [Vulkan-Headers notice](Vulkan-Headers/LICENSE.md) are reproduced here.
  Those 3 license files are themselves pinned SDK inputs. Vulkan-Headers
  v1.3.281 resolves to `cfebfc96b2b0bce93da7d12f2c14cc01793ae25c`.
- Linux [COPYING](Linux/COPYING) accompanies the per-file notices.
  `linux/bits.h` and `linux/dma-buf.h` identify GPL-2.0 WITH Linux-syscall-note.
  `linux/sync_file.h` identifies GPL-1.0+ WITH Linux-syscall-note. Keep
  [GPL v2](Linux/LICENSES/preferred/GPL-2.0), [GPL v1](Linux/LICENSES/deprecated/GPL-1.0)
  and the [syscall exception](Linux/LICENSES/exceptions/Linux-syscall-note)
  together. The Linux files were checked against both tag v7.1.2 and commit
  `03e2778d1f11de9260543f969e9e888a1c2bf830`.
- Six headers carry complete permission notices without SPDX identifiers.
  [notices/](notices/) contains byte-for-byte copies of their original
  comment blocks. These cover DRM, DRM mode-setting, GBM, Khronos platform
  types and the two NVIDIA libglvnd ABI headers. The NVIDIA notices require
  preservation of the unaltered notices and documentation of source changes.
  The locked header copies are unchanged.

## Verification

[`sources.tsv`](sources.tsv) records each accompanying file's SHA-256,
original line range (inclusive, starting at 1) and source. `all` means a
complete upstream file. From this directory, verify the notice bundle and
an already extracted copy of the locked inputs with the following commands.

```console
sha256sum -c SHA256SUMS
awk -F '\t' 'NR > 1 {print $2 "  ../../target/registry/" $1}' inputs.tsv | sha256sum -c -
```

On macOS use `shasum -a 256 -c` in place of `sha256sum -c`. When updating
a lock, compare the new upstream notices, including any changed SPDX text,
and regenerate the two indexes and checksum file together.
