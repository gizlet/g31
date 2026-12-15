# Compute subgroup ballot fixtures

These single-entry shaders use Logical GLSL450 and a write-only std430 storage
buffer at set 0, binding 0. The compiler verifies the typed operations and
their data flow into the record at `gl_GlobalInvocationID.x`. All accepted
cases require the BASIC and BALLOT subgroup operations in compute.

| Source | Vulkan targets | Broadcast operand | `subgroupBroadcastDynamicId` |
| --- | --- | --- | --- |
| `fixed.comp` | 1.1, 1.2, 1.3 | Literal lane 1 | No |
| `static-spec.comp` | 1.2 | Direct specialization constant 29, default 1 | No |
| `static-spec.spvasm` | 1.1 | Direct specialization constant 29 in SPIR-V 1.3 | No |
| `runtime-constant.comp` | 1.2 | Function-local load of 1 in raw, direct constant in opt | Raw only |
| `ballot.comp` | 1.2, 1.3 | Push word 0 | Yes |
| `specialized.comp` | 1.2, 1.3 | Push word 0 | Yes |
| `types.comp` | 1.2, 1.3 | Push word 0 | Yes |
| `nonuniform.comp` | 1.2, 1.3 | Each invocation's lane ID | Rejected even when enabled |

The [broadcast instruction](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformBroadcast)
requires a constant instruction before SPIR-V 1.5. Later versions also allow a
dynamically uniform index when the
[Vulkan feature is enabled](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-RuntimeSpirv-subgroupBroadcastDynamicId-06277).
A load stays subject to that feature check even if the compiler can prove
the loaded value. `nonuniform` passes structural validation but violates
dynamic uniformity. Use it only for compiler rejection tests. Never dispatch it.

The workgroup dimensions default to 8 × 1 × 1. In `specialized`, a single
specialization map entry for ID 5 sets X in the supported range 1 through 64.
The Vulkan 1.2 modules use
[WorkgroupSize](https://docs.vulkan.org/refpages/latest/refpages/source/WorkgroupSize.html).
The Vulkan 1.3 modules use `LocalSizeId` and additionally require `maintenance4`.

## Checked outputs

The ballot cases use an eight-byte push range. Byte offset 4 holds the
predicate mask. Constant-source shaders leave the first word unused.
The raw declarations still include the unused source member at byte 0, so
their pipeline layouts must cover bytes 0 through 7. In the optimized
constant-source modules only the member at byte 4 remains. A four-byte
range starting at byte 4 covers the entire optimized declaration.
Each 128-byte record holds the lane ID, selected and first payloads,
the four ballot words, inverse and extract results, three bit counts,
two bit positions and five comparison masks. The final 13 words must
retain their guard values. Skip comparisons for the two bit positions
on an empty ballot.

The packed case uses a four-byte push range. Each 64-byte record holds
five selected words and three first-lane words, followed by eight untouched
guard words. The operations use four 8-bit integers, two 16-bit integers,
two half floats and one 64-bit integer. They require
`shaderSubgroupExtendedTypes`, `shaderInt8`, `shaderInt16`, `shaderFloat16`
and `shaderInt64`.

On G31 a source ID must be in 0 through 3. If its lane is inactive in a
particular subgroup, only the selected payload is undefined. Keep checking
the other defined fields and the guards in that subgroup.

## Reproduction

Use glslang 16.7.0 and SPIRV-Tools 1.4.363.0 from this directory.
For each GLSL source and target in the table, set `name` to the source stem
and `env` to the Vulkan target. Both forms must pass validation.

```console
name=ballot
env=vulkan1.2
glslang -V --target-env "$env" -o "$name-$env-raw.spv" "$name.comp"
glslang -V --target-env "$env" -g0 -Os -o "$name-$env-opt.spv" "$name.comp"
spirv-val --target-env "$env" "$name-$env-raw.spv"
spirv-val --target-env "$env" "$name-$env-opt.spv"
```

The Vulkan 1.2 `ballot-zero` and `types-zero` variants check that optimizing
away XOR with zero preserves each payload, including both halves of the
64-bit value. To regenerate them, run these commands once for `name=ballot`
and once for `name=types`.

```console
name=ballot
sed -E 's/0x[[:xdigit:]]+u/0u/g' "$name.comp" | glslang --stdin -S comp -V --target-env vulkan1.2 -o "$name-zero-vulkan1.2-raw.spv"
sed -E 's/0x[[:xdigit:]]+u/0u/g' "$name.comp" | glslang --stdin -S comp -V --target-env vulkan1.2 -g0 -Os -o "$name-zero-vulkan1.2-opt.spv"
spirv-val --target-env vulkan1.2 "$name-zero-vulkan1.2-raw.spv"
spirv-val --target-env vulkan1.2 "$name-zero-vulkan1.2-opt.spv"
```

The assembly fixture isolates the direct specialization operand in SPIR-V 1.3.

```console
spirv-as --target-env vulkan1.1 --preserve-numeric-ids -o assembly-vulkan1.1-opt.spv static-spec.spvasm
spirv-val --target-env vulkan1.1 assembly-vulkan1.1-opt.spv
cargo test --offline --locked -p g31-compiler --test ballot
```
