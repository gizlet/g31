# Checks on a board

`glcheck` (OpenGL ES 3) and `vkcheck` (Vulkan 1.0) draw to images in memory,
read them back and compare every pixel with what the API asks for. They cover
what no test on a host can show: whether the encoded jobs give the right
picture on the hardware. They need a board, so `cargo xtask verify` and CI
only compile them.

```console
cargo xtask fetch
cargo xtask build-checks
```

This writes `target/checks/{glcheck,vkcheck}` for Linux AArch64. They look up
the driver at run time and need nothing else on the board. Run them against
the staged package, and against Mesa to see that a check itself is right:

```console
export G31_DIAGNOSTIC=1 G31_RENDER_NODE=/dev/dri/renderD128
export LD_LIBRARY_PATH=$PWD/runtime/lib
export __EGL_VENDOR_LIBRARY_DIRS=$PWD/runtime/share/glvnd/egl_vendor.d
export VK_DRIVER_FILES=$PWD/runtime/share/vulkan/icd.d/g31_icd.json
./glcheck -k known-gaps.txt
./vkcheck -k known-gaps.txt
```

`-l` lists the names, and arguments pick checks by the start of their names:
`./glcheck stencil- depth`. `./vkcheck -s` puts all buffers and images into one
allocation, as many games do, and `./vkcheck -2` the commands of every pass into
a secondary command buffer. Each check runs in a process of its own. The exit
status is 0 when nothing failed or crashed that is not in
[known-gaps.txt](known-gaps.txt). The kernel log should have no new line from
panfrost afterwards. The checks submit GPU jobs and some keep the GPU busy on
purpose, so use a board that nobody plays on. They show nothing on the screen.

The results say nothing about conformance and do not count as evidence for
[qualification](../../profiles/README.md).

## Known gaps

| Checks | What is missing |
| --- | --- |
| `types-*` | Upload formats without a conversion |
| `intimage-atomic` | Image atomics in GLSL ES 3.10, with `GL_OES_shader_image_atomic` |
| `owndepth-*` | Depth and stencil images that a pass only reads, or that share an allocation with the color |
| `samples4-part` | A pass with four samples that resolves only a part of its image |
| `limit-*` | Limits below what Vulkan 1.0 requires, because the features are missing |

## Changing the shaders of vkcheck

`shaders.h` holds the SPIR-V modules and is generated. Edit `shaders.py`, which
uses the small builder in `spv.py`, then run `python3 shaders.py shaders.h`.
Building the checks does not need Python.

`modules.h` holds what [glslang](https://github.com/KhronosGroup/glslang) makes of
the shaders in `glsl/`, as they are and after its optimizer. The tests of the
compiler and of the Vulkan driver read this file, too. After a change run
`python3 glsl.py /path/to/glslang modules.h`.

`compute.h` has the checks of compute shaders that both APIs share, with the text
of their shaders. `compute_gl.h` and `compute_vk.h` bring the functions for it and
the checks that only one API has. `kernels.h` holds the modules of these shaders
for Vulkan. After a change of a shader run
`python3 kernels.py /path/to/glslang kernels.h`, which needs a C compiler. A check
whose shader is missing there says so.
