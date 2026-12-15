# G31 descriptor vectors

These are original hand-assembled little-endian reference images for the
board probes. They fix the job GPU address at 0x02000000, the code at
0x03000000 and the output at 0x04000000. They are data for offline tests.
They do not contain a GPU capture or prove execution on a device.

| File | Input and expected layout |
| --- | --- |
| js0-clear.bin | 32×32 linear RGBA8 at 128 bytes/row. Clear 11 55 c9 ff in hex. FBD offset 64, RT offset 192, sample locations offset 256. Clean tile writes and output dithering enabled. |
| js1-write.bin | WRITE_VALUE immediate 64, value 0x4d616c6947333121 |
| js1-timestamp.bin | WRITE_VALUE system timestamp, selector 2. The caller also sets the submit cycle-count flag. |
| js1-compute.bin | 1×1×1 dispatch with a 1×1×1 local size. Task split 3 and JM barrier. The 192-byte job references a 64-byte state, 32-byte local storage descriptor and 3 pairs of push words. The last pair has a zero high word. |
| mad.bin | Three uniform moves, IMUL, IADD and one global STORE of 91 × 37 + 12. Each instruction occupies a separate format-0 clause with one active ALU. The last 112 bytes provide prefetch padding. |

The descriptor fields were independently checked against the positions,
sizes and modifiers in [v7.xml](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/panfrost/genxml/v7.xml)
at SHA-256 `0d86661a755b749fd49ac3645e10ea8222a3618bb2b25167be8bb91ef5507f36`.
The sample array and raw push words are payloads outside those XML fields.
The relevant submission and field choices are in
[pan_jm.c](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/gallium/drivers/panfrost/pan_jm.c),
[pan_desc.c](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/panfrost/lib/pan_desc.c)
and [pan_samples.c](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/panfrost/lib/pan_samples.c).

Opcode assignments for the scalar clauses follow
[ISA.xml](https://github.com/chaotic-cx/mesa-mirror/blob/mesa-26.2.8/src/panfrost/compiler/bifrost/bifrost/ISA.xml)
at SHA-256 `aaf343120bb3b65d92fa9c090409afe8b252344e82313d1231fcb6f36822afeb`.
The tests in crates/compiler independently interpret the packed words
and compare arithmetic results, including exceptional floating-point inputs.
