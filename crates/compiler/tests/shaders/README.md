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
