# Integer dot product fixtures

Each GLSL kernel writes six 32-bit dot results followed by two untouched guard words. The first push word is XORed with the global invocation's X coordinate. The compiler must prove the source of each component, the exact descriptor layout and the six store destinations before choosing the corresponding signed, unsigned and mixed operations. Packed scalar operands and explicit 8-bit vectors exercise separate capability sets.

The reference tools are glslang 16.7.0 and SPIRV-Tools v2026.4. From this directory, the following commands reproduce one optimized module.

```console
glslang -V --target-env vulkan1.2 -g0 -Os -o packed-vulkan1.2-opt.spv packed.comp
spirv-val --target-env vulkan1.2 packed-vulkan1.2-opt.spv
```

The `packed`, `specialized` and nine `vNiW` sources use targets Vulkan 1.0, 1.1, 1.2 and 1.3. The raw variants use `-Od`. These targets produce SPIR-V 1.0, 1.3, 1.5 and 1.6 respectively. For `packed-spirv1.X` add `--target-env spirv1.X` after `--target-env vulkan1.2`, for X = 1, 2, 4. Validate with the Vulkan 1.2 target. The 64-bit shader is a valid Vulkan 1.3 optimized input outside the supported execution shapes.

Two assembled variants isolate SPIR-V version rules. Disassemble the indicated input with `spirv-dis`, apply the single change and reassemble with `spirv-as`.

| Output | Input | Change | Assembly target | Validation target |
| --- | --- | --- | --- | --- |
| `packed-core.spv` | `packed-vulkan1.3-opt.spv` | Remove `OpExtension "SPV_KHR_integer_dot_product"` | `spv1.6` | `vulkan1.3` |
| `packed-storage.spv` | `packed-vulkan1.1-opt.spv` | Append `OpExtension "SPV_KHR_storage_buffer_storage_class"` just after the integer dot extension | `spv1.0` | `vulkan1.0` |

The operand checks follow [SPV_KHR_integer_dot_product](https://github.khronos.org/SPIRV-Registry/extensions/KHR/SPV_KHR_integer_dot_product.html) and the [core SPIR-V instructions](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#OpSDot). The fixtures exercise code selection only. They do not establish native speedup or device conformance.
