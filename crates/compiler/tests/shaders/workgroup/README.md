# Zero-initialized workgroup exchange

Each invocation reads the shared word of its reversed peer before any
invocation writes, synchronizes, stores global X plus the push constant at
its own local X, synchronizes again, then reads the same peer. Both barriers
have Workgroup execution and memory scope with AcquireRelease and
WorkgroupMemory semantics. The first read relies on the explicit
[`OpConstantNull` workgroup initializer](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-RuntimeSpirv-shaderZeroInitializeWorkgroupMemory-06372).
The assignment at the start of each workgroup must precede that read.

For group index `g`, local X `i` and local size `n`, the two uints at byte
offset `8 * (g * n + i)` in set 0 binding 0 are zero and
`g * n + (n - 1 - i) + bias`, with 32-bit wrapping. The bias is a single
uint at push offset zero. All three inputs use the compute entry `main`.

| Source | Vulkan targets | Coverage |
| --- | --- | --- |
| `wls.comp` | 1.1, 1.2, 1.3 | Seven invocations, literal array size and peer bound |
| `specialized.comp` | 1.1, 1.2, 1.3 | Specialization ID 5 sets X, array length and peer bound together, default 7 |
| `vectors.comp` | 1.3 | Same specialization, whole-vector ID loads and a local result vector |

The first two sources form the twelve-module loader and software reference
matrix. The vector pair supplements the compiler tests. Raw glslang output
stores the vectors in local variables. Optimized output extracts X directly
from each loaded vector. A local component pointer must still observe any
reassignment between taking its address and loading the component.

The older targets use a specialized `WorkgroupSize` composite for the
variable-length case. The Vulkan 1.3 specialized shaders use
[`LocalSizeId`](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-RuntimeSpirv-LocalSizeId-06434)
and require `maintenance4`. Shader execution also requires
`shaderZeroInitializeWorkgroupMemory`.

## Reproduction

Use glslang 16.7.0 and SPIRV-Tools v2026.4 from this directory. Substitute
the corresponding source name and target from the table.

```console
glslang -V --target-env vulkan1.3 -o vectors-vulkan1.3-raw.spv vectors.comp
glslang -V --target-env vulkan1.3 -g0 -Os -o vectors-vulkan1.3-opt.spv vectors.comp
spirv-val --target-env vulkan1.3 vectors-vulkan1.3-raw.spv
spirv-val --target-env vulkan1.3 vectors-vulkan1.3-opt.spv
```

The [compiler tests](../../workgroup.rs) mutate operands in memory.
Subgroup-only synchronization and empty memory semantics can pass structural
validation while failing to establish the exchange. These variants remain
offline rejection tests.
