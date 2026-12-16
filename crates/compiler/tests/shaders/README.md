# Scalar compute fixtures

The two GLSL ES sources are inputs to glslang 16.7.0. Their committed
SPIR-V modules remain usable on hosts without the SDK. SPIRV-Tools
1.4.363.0 validated both binaries. Reproduce from this directory with
the following commands.

```console
glslang -g0 -V --target-env vulkan1.1 -o mad.spv mad.comp
spirv-val --target-env vulkan1.1 mad.spv
glslang -g0 -V --target-env vulkan1.3 -o fused.spv fused.comp
spirv-val --target-env vulkan1.3 fused.spv
```

The first module exercises SPIR-V 1.3, wrapping unsigned arithmetic
and SpecId 3. The second uses SPIR-V 1.6, entry-point interface IDs
and GLSL.std.450 Fma. Both write a single word to set 0, binding 0.
Tests mutate the modules in memory and never submit malformed data.

The `-es.comp` fixtures use the OpenGL ES dialect with explicit uniform
locations. These sources were also independently checked by glslang and
the SPIR-V validator. The OpenGL binaries are transient reference output.

```console
glslang -g0 -G -o additive-es.spv additive-es.comp
spirv-val --target-env opengl4.5 additive-es.spv
glslang -g0 -G -o fused-es.spv fused-es.comp
spirv-val --target-env opengl4.5 fused-es.spv
```

The graphics pairs are GLSL ES 3.00 with a smooth color varying and
desktop GLSL 3.30 Core with a uniform color. Check the reference compiler
and linker independently with the same glslang version.

```console
glslang -l gradient.vert gradient.frag
glslang -l flat.vert flat.frag
```

The host tests inspect the emitted instructions and evaluate their ALU
results. Rendering and interpolation still require a physical G31 device.

The `mvp.vert` variant takes a column-major mat4 and links with
`gradient.frag`. The reference check is `glslang -l mvp.vert gradient.frag`.
Tests include asymmetric transforms, non-unit and negative W, zero,
matrix composition and row-vector multiplication. Clip space is mapped to
window XYZ and reciprocal W before the SNAP4 write. See the Mali conventions
in [viewport lowering](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/compiler/nir/nir_lower_viewport_transform.c)
and [Bifrost model flags](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/panfrost/compiler/bifrost/bi_quirks.h).

The explicit sampled probe pair is independently linked with
`glslang -l sampled.vert sampled.frag`. It binds a single normalized
2D texture and uses smooth UVs. Only the opt-in sampled frontend accepts
this fragment shader. The generic GL parser rejects sampler uniforms
until the GL binding implementation can supply their textures.

The two-attribute UI probes pack position and UV into one vec4 attribute
fetch, using the XY and ZW lanes independently. Explicit sampled linking
also accepts a single vec4 tint on either side of the texture fetch. The
two shader language profiles keep their own texture function names.

```console
glslang -l ui.vert sampled.frag
glslang -l ui-depth.vert sampled.frag
glslang -l textured-v1.vert textured-v1.frag
glslang -l textured-desktop.vert textured-desktop.frag
```

The desktop `clip.vert` and `clip.frag` pair declares eight clip distances
with two nonconstant outputs. Run `glslang -l clip.vert clip.frag` for an
independent link check. At runtime the selected plane mask controls which
distance lanes reach the fragment shader. Shader variants retain the same
uniform layout. The triangle probe also covers intersections with both
fixed depth planes, an entirely negative W and a mixture of W signs.

## Vulkan graphics fixtures

The graphics SPIR-V modules use the same glslang and SPIRV-Tools versions
as the compute modules. Rebuild and validate each stage from this directory.

```console
glslang -V --target-env vulkan1.0 -o vulkan.vert.spv vulkan.vert
glslang -V --target-env vulkan1.0 -o vulkan.frag.spv vulkan.frag
spirv-val --target-env vulkan1.0 vulkan.vert.spv
spirv-val --target-env vulkan1.0 vulkan.frag.spv
glslang -g0 -V --target-env vulkan1.3 -o vulkan-flat.vert.spv vulkan-flat.vert
glslang -g0 -V --target-env vulkan1.3 -o vulkan-flat.frag.spv vulkan-flat.frag
spirv-val --target-env vulkan1.3 vulkan-flat.vert.spv
spirv-val --target-env vulkan1.3 vulkan-flat.frag.spv
glslang -g0 -V --target-env vulkan1.2 --source-entrypoint main -e draw -o vulkan-named.vert.spv vulkan-named.vert
glslang -g0 -V --target-env vulkan1.2 --source-entrypoint main -e paint -o vulkan-named.frag.spv vulkan-named.frag
spirv-val --target-env vulkan1.2 vulkan-named.vert.spv
spirv-val --target-env vulkan1.2 vulkan-named.frag.spv
spirv-as --target-env vulkan1.0 -o vulkan-position.spv vulkan-position.spvasm
spirv-val --target-env vulkan1.0 vulkan-position.spv
```

The first pair retains debug names that differ across the location 0
interface. The second pair strips names and uses homogeneous W of 2
with a constant color. The third pair uses named entries, vector shuffles,
component loads and fused arithmetic. The standalone assembly fixture
declares BuiltIn Position without a block. Host tests decode the emitted
instructions with positive viewport height. Vulkan depth is Z/W and
the shader preserves Y. The tests check numeric stage values only.

## Vulkan combined image sampling

The sampled vertex shaders consume one vec2 position at location 0 and
write a smooth vec2 at location 0. The `-y` variant flips V while keeping
the same clip position. The regular and signed fragment shaders use a
combined image sampler at set 0, binding 0. The signed variant maps each
component of the fetched vector from [-1, 1] to [0, 1].

The stripped `vulkan-binding.frag` uses set 1, binding 3 and a local copy
of the incoming coordinates. Its SPIR-V 1.6 entry point lists the sampler.
The SPIR-V 1.0 samples list only the stage inputs and outputs. The shader
tests check both interface contracts and decode the emitted v7 texture
message, viewport arithmetic and post-sample arithmetic.

```console
glslang -V --target-env vulkan1.0 -o vulkan-sampled.vert.spv vulkan-sampled.vert
glslang -V --target-env vulkan1.0 -o vulkan-sampled-y.vert.spv vulkan-sampled-y.vert
glslang -V --target-env vulkan1.0 -o vulkan-sampled.frag.spv vulkan-sampled.frag
glslang -V --target-env vulkan1.0 -o vulkan-signed.frag.spv vulkan-signed.frag
glslang -g0 -V --target-env vulkan1.3 -o vulkan-binding.frag.spv vulkan-binding.frag
spirv-val --target-env vulkan1.0 vulkan-sampled.vert.spv
spirv-val --target-env vulkan1.0 vulkan-sampled-y.vert.spv
spirv-val --target-env vulkan1.0 vulkan-sampled.frag.spv
spirv-val --target-env vulkan1.0 vulkan-signed.frag.spv
spirv-val --target-env vulkan1.3 vulkan-binding.frag.spv
```

## Vulkan maintenance4 varying widths

The vec3 pair supplies a middle width for checking leading-component
matches. The vec3 vertex shader also feeds the sampler's vec2 input. The
vec4 vertex shader above can supply either narrower input. These cases
require the logical device to enable maintenance4.

```console
glslang -g0 -V --target-env vulkan1.3 -o vulkan-vec3.vert.spv vulkan-vec3.vert
glslang -g0 -V --target-env vulkan1.3 -o vulkan-vec3.frag.spv vulkan-vec3.frag
spirv-val --target-env vulkan1.3 vulkan-vec3.vert.spv
spirv-val --target-env vulkan1.3 vulkan-vec3.frag.spv
```

## LocalSizeId

The Vulkan compute fixture uses specialization ID 5 for the X workgroup
size. The module without optimization includes a second specialization
constant with the same ID and a composite workgroup size. Both variants
use the same storage descriptor, index and push values.

```console
glslang -V -g0 -Os --target-env vulkan1.3 -o local-size-id.spv local-size-id.comp
glslang -V -g0 --target-env vulkan1.3 -o local-size-id-raw.spv local-size-id.comp
spirv-val --target-env vulkan1.3 local-size-id.spv
spirv-val --target-env vulkan1.3 local-size-id-raw.spv
```

## Vulkan uniform and inline blocks

These fixtures use glslang 16.7.0 and SPIRV-Tools 1.4.363.0. Inline
uniform blocks and buffer-backed uniform blocks use the same SPIR-V
`Uniform` storage class and `Block` decoration. The descriptor layout
chooses how the submitted words are fetched.

`uniform-vk.spv` and its unoptimized `-raw` counterpart read factor and
bias from bytes 4 and 252 of set 0, binding 3. The `-set1` module moves
the input to set 1. All three write one uint per global X invocation to
set 0, binding 0 with seven invocations per group.

The named `-mixed` module uses an eight-byte push prefix, two uniform
blocks in set 0 and another at binding 3 in set 1. Its multiplier occupies
the last full word of a 16 KiB descriptor. The second load of factor
shares the first packed input. The scalar `-float` module is a compiler
boundary test. It reads a word starting at byte 16,384, beyond the ICD's
maximum uniform range, so that reflection must retain that full offset.

```console
glslang -g0 -Os -V --target-env vulkan1.1 -o uniform-vk.spv uniform-vk.comp
glslang -g0 -V --target-env vulkan1.1 -o uniform-vk-raw.spv uniform-vk.comp
glslang -g0 -Os -V --target-env vulkan1.1 -o uniform-vk-set1.spv uniform-vk-set1.comp
glslang -V --target-env vulkan1.2 -o uniform-vk-mixed.spv uniform-vk-mixed.comp
glslang -V --target-env vulkan1.2 -o uniform-vk-float.spv uniform-vk-float.comp
spirv-val --target-env vulkan1.1 uniform-vk.spv
spirv-val --target-env vulkan1.1 uniform-vk-raw.spv
spirv-val --target-env vulkan1.1 uniform-vk-set1.spv
spirv-val --target-env vulkan1.2 uniform-vk-mixed.spv
spirv-val --target-env vulkan1.2 uniform-vk-float.spv
```

## Vulkan buffer device addresses

These compute shaders use `GL_EXT_buffer_reference` with the
`PhysicalStorageBuffer64 GLSL450` memory model. The source and destination
arrays carry 4-byte aligned uint elements. The pointer table carries two
8-byte aligned addresses. The publish shader writes both addresses in a
single invocation. The direct and indirect shaders store one wrapping
multiply-add per global X invocation, using addresses from the push
constants and the GPU-written table respectively.

| Shader | Push offsets in bytes | Local size |
| --- | --- | --- |
| `address-publish` | table 0, source 8, destination 16 | 1 × 1 × 1 |
| `address-direct` | source 0, destination 8, factor 16, bias 20 | 7 × 1 × 1 |
| `address-indirect` | table 0, factor 8, bias 12 | 7 × 1 × 1 |

Use glslang 16.7.0 and SPIRV-Tools 1.4.363.0 from this directory.
The `-raw` variants retain debug names, local variables and redundant
push reads. Both variants target SPIR-V 1.5.

```console
glslang -V --target-env vulkan1.2 -g0 -Os -o address-publish.spv address-publish.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o address-direct.spv address-direct.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o address-indirect.spv address-indirect.comp
glslang -V --target-env vulkan1.2 -o address-publish-raw.spv address-publish.comp
glslang -V --target-env vulkan1.2 -o address-direct-raw.spv address-direct.comp
glslang -V --target-env vulkan1.2 -o address-indirect-raw.spv address-indirect.comp
spirv-val --target-env vulkan1.2 address-publish.spv
spirv-val --target-env vulkan1.2 address-direct.spv
spirv-val --target-env vulkan1.2 address-indirect.spv
spirv-val --target-env vulkan1.2 address-publish-raw.spv
spirv-val --target-env vulkan1.2 address-direct-raw.spv
spirv-val --target-env vulkan1.2 address-indirect-raw.spv
```

For ordinary compute and graphics stages, see the [Vulkan memory model build instructions](vmm.md).

## Vulkan memory visibility

The producer and consumer use
[GL_KHR_memory_scope_semantics](https://github.com/KhronosGroup/GLSL/blob/main/extensions/khr/GL_KHR_memory_scope_semantics.txt)
with `#pragma use_vulkan_memory_model`. Set 0 binding 0 contains a std430
runtime array of 16-byte records. Each invocation uses global X to select
one record. Each group has seven X invocations.

| Byte | Field | Producer | Consumer |
| --- | --- | --- | --- |
| 0 | data | Store X × factor + bias | Read after acquire |
| 4 | flag | Atomically add ticket | Atomically add zero and retain the prior value |
| 8 | observed | Untouched | Store the acquired data |
| 12 | seen | Untouched | Store the prior flag value |

Factor, bias and ticket are uint push constants at byte offsets 0, 4 and
8. The consumer has no push block. All non-atomic record accesses use
`NonPrivatePointer`. The two `OpAtomicIAdd` instructions use UniformMemory
with Release and MakeAvailable (0x2044) or Acquire and MakeVisible
(0x4042). The default shaders use Device scope (1) and declare
`VulkanMemoryModelDeviceScope`. The `-family` shaders use QueueFamily (5)
and require only the base Vulkan memory model in addition to Shader.

The [Vulkan memory model](https://docs.vulkan.org/spec/latest/appendices/memorymodel.html)
requires an appropriate release sequence for the acquire to observe.
Order the producer dispatch before the consumer with an execution
dependency. Check both `seen` and `observed` against their expected
wrapping uint values.

Run these commands in this directory using glslang 16.7.0 and
SPIRV-Tools 1.4.363.0. The `-raw` versions keep local variables and debug
names. All eight modules target SPIR-V 1.5.

```console
glslang -V --target-env vulkan1.2 -g0 -Os -o visibility-producer.spv visibility-producer.comp
glslang -V --target-env vulkan1.2 -o visibility-producer-raw.spv visibility-producer.comp
glslang -V --target-env vulkan1.2 -DQUEUE_FAMILY=1 -g0 -Os -o visibility-producer-family.spv visibility-producer.comp
glslang -V --target-env vulkan1.2 -DQUEUE_FAMILY=1 -o visibility-producer-family-raw.spv visibility-producer.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o visibility-consumer.spv visibility-consumer.comp
glslang -V --target-env vulkan1.2 -o visibility-consumer-raw.spv visibility-consumer.comp
glslang -V --target-env vulkan1.2 -DQUEUE_FAMILY=1 -g0 -Os -o visibility-consumer-family.spv visibility-consumer.comp
glslang -V --target-env vulkan1.2 -DQUEUE_FAMILY=1 -o visibility-consumer-family-raw.spv visibility-consumer.comp
spirv-val --target-env vulkan1.2 visibility-producer.spv
spirv-val --target-env vulkan1.2 visibility-producer-raw.spv
spirv-val --target-env vulkan1.2 visibility-producer-family.spv
spirv-val --target-env vulkan1.2 visibility-producer-family-raw.spv
spirv-val --target-env vulkan1.2 visibility-consumer.spv
spirv-val --target-env vulkan1.2 visibility-consumer-raw.spv
spirv-val --target-env vulkan1.2 visibility-consumer-family.spv
spirv-val --target-env vulkan1.2 visibility-consumer-family-raw.spv
```

## Indexed GLSL ES compute

These std430 shaders store exactly one 32-bit word at each global X
invocation. `indexed-es.comp` needs five uniform words, including gaps
before factor (location 1) and bias (location 4). `indexed-local-es.comp`
uses a seven-lane workgroup, an index alias and wrapping arithmetic.
`indexed-fma-es.comp` exercises ES 3.20 fused float arithmetic, an automatic
uniform location and an array store whose value is independent of X.

The host tests interpret the actual Bifrost clauses for each invocation.
To validate the input language separately, use glslang and SPIRV-Tools.
The generated OpenGL SPIR-V files are transient reference output.

```console
glslang -g0 -G --auto-map-locations -o indexed-es.spv indexed-es.comp
glslang -g0 -G --auto-map-locations -o indexed-local-es.spv indexed-local-es.comp
glslang -g0 -G --auto-map-locations -o indexed-fma-es.spv indexed-fma-es.comp
spirv-val --target-env opengl4.5 indexed-es.spv
spirv-val --target-env opengl4.5 indexed-local-es.spv
spirv-val --target-env opengl4.5 indexed-fma-es.spv
```

## Physical addresses with the Vulkan memory model

The `address-vmm-*` programs use the same record layouts, physical pointer
sources and arithmetic as the earlier address fixtures. They declare
`PhysicalStorageBufferAddresses` and `VulkanMemoryModel` with
`OpMemoryModel PhysicalStorageBuffer64 Vulkan`. The `nonprivate` qualifiers
on individual members make glslang 16.7.0 emit
`Aligned|NonPrivatePointer` for both data (4 bytes) and table (8 bytes).
They perform no automatic availability or visibility operations. The API
dependency between publication and the indirect dispatch remains required.

```console
glslang -V --target-env vulkan1.2 -g0 -Os -o address-vmm-direct.spv address-vmm-direct.comp
glslang -V --target-env vulkan1.2 -o address-vmm-direct-raw.spv address-vmm-direct.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o address-vmm-publish.spv address-vmm-publish.comp
glslang -V --target-env vulkan1.2 -o address-vmm-publish-raw.spv address-vmm-publish.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o address-vmm-indirect.spv address-vmm-indirect.comp
glslang -V --target-env vulkan1.2 -o address-vmm-indirect-raw.spv address-vmm-indirect.comp
spirv-val --target-env vulkan1.2 address-vmm-direct.spv
spirv-val --target-env vulkan1.2 address-vmm-direct-raw.spv
spirv-val --target-env vulkan1.2 address-vmm-publish.spv
spirv-val --target-env vulkan1.2 address-vmm-publish-raw.spv
spirv-val --target-env vulkan1.2 address-vmm-indirect.spv
spirv-val --target-env vulkan1.2 address-vmm-indirect-raw.spv
```

## Explicit release and acquire barriers

The Vulkan [synchronizes-with rules](https://docs.vulkan.org/spec/latest/appendices/memorymodel.html)
also cover a release barrier before an atomic write and an acquire barrier
after the corresponding atomic read. The flag operations must be mutually
ordered and the read must observe the published value or its release
sequence. The barrier scopes match the atomic scopes and both barriers
cover the buffer storage class. The non-atomic accesses remain nonprivate.

`tests/visibility_barrier.rs` inserts `OpMemoryBarrier` in the existing
visibility fixtures and validates the resulting dataflow. The loader
and software ICD also exercise modules built directly from the GLSL
with `EXPLICIT_BARRIER`. Use the same glslang and SPIRV-Tools versions
as for the visibility fixtures.

```console
glslang -V --target-env vulkan1.2 -g0 -Os -DEXPLICIT_BARRIER=1 -o visibility-producer-barrier.spv visibility-producer.comp
spirv-val --target-env vulkan1.2 visibility-producer-barrier.spv
glslang -V --target-env vulkan1.2 -g0 -Os -DEXPLICIT_BARRIER=1 -DQUEUE_FAMILY=1 -o visibility-producer-family-barrier.spv visibility-producer.comp
spirv-val --target-env vulkan1.2 visibility-producer-family-barrier.spv
glslang -V --target-env vulkan1.2 -g0 -Os -DEXPLICIT_BARRIER=1 -o visibility-consumer-barrier.spv visibility-consumer.comp
spirv-val --target-env vulkan1.2 visibility-consumer-barrier.spv
glslang -V --target-env vulkan1.2 -g0 -Os -DEXPLICIT_BARRIER=1 -DQUEUE_FAMILY=1 -o visibility-consumer-family-barrier.spv visibility-consumer.comp
spirv-val --target-env vulkan1.2 visibility-consumer-family-barrier.spv
```

## Compute subgroups

The [workgroup exchange fixtures](workgroup/README.md) cover zero
initialization and communication across subgroups. They use local invocation
coordinates and do not assume any particular subgroup or lane numbering.

The BASIC shaders write one 32-byte std430 record per global X invocation
to set 0 binding 0. Their only group operation is
[OpGroupNonUniformElect](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpGroupNonUniformElect).
Each record holds five uint results and three guard words.

| Byte offset | Value |
| --- | --- |
| 0 | Subgroup size |
| 4 | Number of subgroups in this workgroup |
| 8 | Subgroup ID within the workgroup |
| 12 | Invocation ID within the subgroup |
| 16 | Election result, 1 for the elected invocation and 0 otherwise |
| 20, 24, 28 | Left unchanged |

The fixed cases use local X sizes 4, 7, 8 and 16. Validate election
separately in each subgroup of each workgroup. An elected invocation has
the smallest participating lane ID in this straight-line program. Lane ID
has [no guaranteed relationship to local X](https://docs.vulkan.org/spec/latest/chapters/interfaces.html#interfaces-builtin-variables-sgli).

`subgroup-id.comp` uses specialization ID 5 and defaults to four X
invocations. The Vulkan 1.3 target emits `LocalSizeId`, which requires
`maintenance4`. Its raw module applies SpecId 5 to two declarations.
Supply one specialization map entry for both. The Vulkan 1.1 target uses
a specialized [WorkgroupSize](https://docs.vulkan.org/refpages/latest/refpages/source/WorkgroupSize.html)
composite, which takes precedence over the literal local size.

`subgroup-barrier.comp` places subgroup memory and control barriers
between the fourth store and the election. This single converged block
has no external reads or cross-lane data dependencies. Its ordered stores
write only the calling invocation's row. Other scopes and explicit
availability and visibility requests are outside this subset.

`subgroup-vmm.comp` selects the Logical Vulkan memory model with
`#pragma use_vulkan_memory_model`. Its eight X invocations use the same
record layout. The five storage writes carry `NonPrivatePointer`. The
barrier before election uses Subgroup scope and AcquireRelease with
UniformMemory (0x48). The shader requires `vulkanMemoryModel` and
`GroupNonUniform`. It uses no device-scope operations.

From this directory, use glslang 16.7.0 and SPIRV-Tools 1.4.363.0.

```console
glslang -V --target-env vulkan1.2 -g0 -Os -o subgroup-4.spv subgroup-4.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o subgroup-7.spv subgroup-7.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o subgroup-8.spv subgroup-8.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o subgroup-16.spv subgroup-16.comp
glslang -V --target-env vulkan1.1 -o subgroup-7-raw.spv subgroup-7.comp
glslang -V --target-env vulkan1.3 -g0 -Os -o subgroup-id.spv subgroup-id.comp
glslang -V --target-env vulkan1.3 -o subgroup-id-raw.spv subgroup-id.comp
glslang -V --target-env vulkan1.1 -g0 -Os -o subgroup-id-legacy.spv subgroup-id.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o subgroup-barrier.spv subgroup-barrier.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o subgroup-vmm.spv subgroup-vmm.comp
spirv-val --target-env vulkan1.2 subgroup-4.spv
spirv-val --target-env vulkan1.2 subgroup-7.spv
spirv-val --target-env vulkan1.2 subgroup-8.spv
spirv-val --target-env vulkan1.2 subgroup-16.spv
spirv-val --target-env vulkan1.1 subgroup-7-raw.spv
spirv-val --target-env vulkan1.3 subgroup-id.spv
spirv-val --target-env vulkan1.3 subgroup-id-raw.spv
spirv-val --target-env vulkan1.1 subgroup-id-legacy.spv
spirv-val --target-env vulkan1.2 subgroup-barrier.spv
spirv-val --target-env vulkan1.2 subgroup-vmm.spv
```

## Signed scalar compute

[signed-vk.comp](signed-vk.comp) reads signed push and uniform words,
specializes a signed factor at ID 3 and stores into one runtime array at
the exact global X. The unsuffixed module is SPIR-V 1.3. The other
suffixes identify SPIR-V versions. Keep local variables in the 1.0 and
1.6 inputs to exercise both storage classes and both entry interface rules.

From this directory with glslang 16.7.0 and SPIRV-Tools 1.4.363.0

```console
glslang -V -g0 --target-env vulkan1.0 -o signed-vk-1.0.spv signed-vk.comp
glslang -V -g0 -Os --target-env vulkan1.1 -o signed-vk.spv signed-vk.comp
glslang -V -g0 -Os --target-env vulkan1.2 -o signed-vk-1.5.spv signed-vk.comp
glslang -V -g0 --target-env vulkan1.3 -o signed-vk-1.6.spv signed-vk.comp
spirv-val --target-env vulkan1.0 signed-vk-1.0.spv
spirv-val --target-env vulkan1.1 signed-vk.spv
spirv-val --target-env vulkan1.2 signed-vk-1.5.spv
spirv-val --target-env vulkan1.3 signed-vk-1.6.spv
```

## Subgroup ballot and broadcast

The [ballot fixture matrix](ballot/README.md) documents the source operand,
specialization, required features, record layout and reproduction commands
for each raw and optimized module. The nonuniform cases are compiler
negatives only.
