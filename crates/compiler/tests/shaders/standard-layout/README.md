# Uniform buffer standard layout fixtures

All 19 compute sources write `x * factor + bias` for global invocation X.
Each reads two words of an ordinary or inline uniform block at set 0,
binding 3 and writes a storage buffer at set 0, binding 0. The local size
is 7 × 1 × 1. The 114 modules cover Vulkan 1.1, 1.2 and 1.3, with and
without optimization. All table offsets are in bytes from the start of
the descriptor.

| Source stem | std430 factor, bias | std140 factor, bias | Declaration being tested |
| --- | --- | --- | --- |
| uint4 | 4, 12 | 16, 48 | Four unsigned integers, stride 4 or 16 |
| uvec2 | 12, 16 | 20, 32 | Two-component vector array, stride 8 or 16 |
| nested | 8, 12 | 32, 36 | Nested member offsets and explicit gaps |
| rows | 12, 16 | 20, 32 | Array of two-word records |
| tail | 4, 8 | 4, 16 | Padding after a record |
| aligned | 4, 28 | 4, 28 | Both layouts use a 16-byte vector array stride |
| scalar | 0, 4 | 0, 4 | Both layouts use adjacent scalar fields |
| latent | 0, 4 | 0, 4 | Unread compact array removed by optimization |
| straddle | 20, 24 | 52, 64 | A scalar array followed by a vector array |

The [standard buffer layout rules](https://docs.vulkan.org/spec/latest/chapters/interfaces.html#interfaces-resources-layout)
apply to every member of a declared Uniform Block. All std140 cases,
both aligned and scalar variants, and the optimized latent variant
pass default validation. This accounts for 69 binaries. The remaining
39 std430 binaries require the
[uniformBufferStandardLayout feature](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceUniformBufferStandardLayoutFeatures.html)
when scalar block layout is disabled. The GLSL extension in these sources
allows glslang to parse std430 UBOs. The layout requirement depends on the
actual SPIR-V instructions.

The six `straddle-scalar` binaries intentionally require scalar block layout.
The vector array starts at byte 12. Its first element crosses a 16-byte
boundary. Both ordinary and standard validation must fail. The G31
compiler must reject them. Do not dispatch them.

## Reproduction

Use glslang 16.7.0 and SPIRV-Tools 2026.4 from this directory. For each
`.comp` file set `name` to the stem including its layout suffix. Repeat
for `env` equal to `vulkan1.1`, `vulkan1.2` and `vulkan1.3`.

```console
name=uint4-std430
env=vulkan1.2
glslang -V --target-env "$env" -o "$name-$env-raw.spv" "$name.comp"
glslang -V --target-env "$env" -g0 -Os -o "$name-$env-opt.spv" "$name.comp"
```

Validate each module in all three modes. For the example above the first
command after the assignment should report an array stride error and the
other two should pass. Repeat with `mode=opt`.

```console
mode=raw
spirv-val --target-env "$env" "$name-$env-$mode.spv"
spirv-val --target-env "$env" --uniform-buffer-standard-layout "$name-$env-$mode.spv"
spirv-val --target-env "$env" --scalar-block-layout "$name-$env-$mode.spv"
cargo test --offline --locked -p g31-compiler --test standard_layout
```
