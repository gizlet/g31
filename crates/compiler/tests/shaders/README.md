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
