# Logical Vulkan memory model fixtures

These ordinary shaders use the [Vulkan memory model](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_vulkan_memory_model.html)
with the same operations as their GLSL450 counterparts. The extension
requires SPIR-V 1.3 or later. SPIR-V 1.5 incorporates it into the core
instruction set. The fixtures cover both the extension declaration in
1.3 and the core capability in 1.5 and 1.6.

Use glslang 16.7.0 and SPIRV-Tools 1.4.363.0. Copy these files to a
temporary directory, keeping their names and stage suffixes.

| Source | Output | SPIR-V |
|---|---|---|
| `mad.comp` | `vmm-mad.spv` | 1.3 |
| `indexed-vk.comp` | `vmm-indexed.spv` | 1.3 |
| `uniform-vk.comp` | `vmm-uniform.spv` | 1.5 |
| `vulkan.vert` | `vmm-vulkan.vert.spv` | 1.3 |
| `vulkan.frag` | `vmm-vulkan.frag.spv` | 1.5 |
| `vulkan-sampled.vert` | `vmm-sampled.vert.spv` | 1.3 |
| `vulkan-sampled.frag` | `vmm-sampled.frag.spv` | 1.6 |

Insert both lines immediately after the existing `#version` directive
in each temporary copy. Leave the rest of every source unchanged.

```glsl
#extension GL_KHR_memory_scope_semantics : require
#pragma use_vulkan_memory_model
```

Run these commands in the temporary directory.

```console
glslang -V --target-env vulkan1.1 -g0 -Os -o vmm-mad.spv mad.comp
glslang -V --target-env vulkan1.1 -g0 -Os -o vmm-indexed.spv indexed-vk.comp
glslang -V --target-env vulkan1.2 -g0 -Os -o vmm-uniform.spv uniform-vk.comp
glslang -V --target-env vulkan1.1 -o vmm-vulkan.vert.spv vulkan.vert
glslang -V --target-env vulkan1.2 -o vmm-vulkan.frag.spv vulkan.frag
glslang -V --target-env vulkan1.1 -o vmm-sampled.vert.spv vulkan-sampled.vert
glslang -V --target-env vulkan1.3 -o vmm-sampled.frag.spv vulkan-sampled.frag
spirv-val --target-env vulkan1.1 vmm-mad.spv
spirv-val --target-env vulkan1.1 vmm-indexed.spv
spirv-val --target-env vulkan1.2 vmm-uniform.spv
spirv-val --target-env vulkan1.1 vmm-vulkan.vert.spv
spirv-val --target-env vulkan1.2 vmm-vulkan.frag.spv
spirv-val --target-env vulkan1.1 vmm-sampled.vert.spv
spirv-val --target-env vulkan1.3 vmm-sampled.frag.spv
```

Compare the regenerated files byte-for-byte with the checked-in
`vmm-*.spv` files. Run `cargo test --offline --locked -p g31-compiler --test spirv_memory_model`
from the workspace root to compare resource reflection, linked v7
instructions and compute job bytes. The negative cases check feature
declarations, scoped accesses and image operands. The dedicated
visibility tests cover the atomic release and acquire programs.
