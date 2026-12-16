# Atomic compute fixtures

The [source](counter.comp) uses one storage descriptor, push constants
and seven X invocations per group. Word zero holds the shared counter.
The optional old value stream starts at word one.

Build from this directory with glslang 16.7.0 and verify the SPIR-V 1.3
outputs with SPIRV-Tools 1.4.363.0. For example, these commands reproduce
the signed returning CAS and unsigned discard-only addition cases.

```console
glslang -V -g0 -Os --target-env vulkan1.1 -DSCALAR=int -DCAS -o int-cas-return.spv counter.comp
spirv-val --target-env vulkan1.1 int-cas-return.spv
glslang -V -g0 -Os --target-env vulkan1.1 -DSCALAR=uint -DDROP -o uint-add-discard.spv counter.comp
spirv-val --target-env vulkan1.1 uint-add-discard.spv
```

Select `SCALAR=int` or `SCALAR=uint`, define `CAS` for compare-exchange,
and define `DROP` to discard old values. Use all eight combinations.
[The test helper](fixture.rs) reads instruction lengths, verifies the sole
atomic instruction and substitutes the matching opcode in the Add modules.
To reproduce each variant independently, define `RMW` as one of
`atomicMin`, `atomicMax`, `atomicAnd`, `atomicOr`, `atomicXor` or
`atomicExchange`. The CAS modules retain a separate operand and a separate
memory-semantics field for the unsuccessful comparison.


The unused-prefix fixture adds a leading uint before the live operand.
Build it with the same compiler and no optimization to keep the declaration.

```console
glslang -g0 -V --target-env vulkan1.1 -DUNUSED=1 -o uint-add-unused.spv counter.comp
spirv-val --target-env vulkan1.1 uint-add-unused.spv
```
