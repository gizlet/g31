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
`./glcheck stencil- depth`. Each check runs in a process of its own. The exit
status is 0 when nothing failed or crashed that is not in
[known-gaps.txt](known-gaps.txt). The kernel log should have no new line from
panfrost afterwards. The checks submit GPU jobs and some keep the GPU busy on
purpose, so use a board that nobody plays on. They show nothing on the screen.

The results say nothing about conformance and do not count as evidence for
[qualification](../../profiles/README.md).

## Known gaps

| Checks | What is missing |
| --- | --- |
| `*-rgb10a2*` | RGB10_A2 cannot be rendered to |
| `blend-rg16f-*`, `blend-rgba16f-*`, `opaque-rg16f` | Blend shaders exist for RGBA8 only, so blending and color masks give wrong values in half-float targets |
| `blend-srgb8a8-{min,max}` | The same blend shaders compare encoded values |
| `types-*` | Upload formats without a conversion |
| `cube-level*` | `textureLod` on a cube map is refused, and only level 0 is sampled |
| `copybits-rg16f-rgba8` | Copies between half-float and 8-bit textures |
| `patches-indirect` | `glDrawArraysIndirect` loses the context |
| `vid-indirect*`, `iid-indirect` | Indirect draws with general graphics pipelines |
| `push` | Push constants in graphics pipelines |
| `inputs-six-mrt` | More than four vertex inputs with several color targets |
| `limit-*` | Limits below what Vulkan 1.0 requires, because the features are missing |

## Changing the shaders of vkcheck

`shaders.h` holds the SPIR-V modules and is generated. Edit `shaders.py`, which
uses the small builder in `spv.py`, then run `python3 shaders.py shaders.h`.
Building the checks does not need Python.
