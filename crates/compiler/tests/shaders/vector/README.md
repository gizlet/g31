# Two-dimensional vector storage fixtures

The adjacent GLSL 450 sources generate SPIR-V 1.0 with Naga 30.0.2.
Use `naga::front::glsl::Frontend` with `ShaderStage::Compute`, compact
with `KeepUnused::No`, and validate with all flags and capabilities.
Use `naga::back::spv::write_vec` for `main` with an identity binding map,
`WriterFlags::empty()`, and `fake_missing_bindings`, `force_loop_bounding`
and `emit_int_div_checks` disabled. Other options use their defaults.

`rows` addresses one uniform block and a storage descriptor in different
sets. `exchange` uses compute input wrappers, a cooperative workgroup
clear, a peer read and a pitched RGBA8 image destination. The host tests
check descriptor reflection, access spans and malformed instructions.
