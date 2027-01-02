# Driver and package boundaries

The shared core owns render files, GPU memory, submission progress, GL
shader objects and the GBM image registry. The four other DSOs require
`libg31_core.so.1` through DT_NEEDED. Each checks the core header before
reading any callback. The core has DF_1_NODELETE. Only the allocating
library frees a handle. See [C ABI](../abi/include/g31_core.h) and
[the matching Rust table](../crates/abi/src/lib.rs).

| Archive | Contents |
| --- | --- |
| g31-runtime-aarch64.tar | Core, EGL vendor, GBM provider, Vulkan ICD, EGL and Vulkan JSON, notices |
| g31-weston-aarch64.tar | GLX vendor for the same build and notices |
| g31-sdk-aarch64.tar | Public Linux C headers, GNU ld inputs, pkg-config metadata, application examples and separate driver ABI checks |
| g31-symbols-aarch64.tar | Separate debug files indexed by GNU build ID |
| g31-fixtures-aarch64.tar | The standalone board probe, loader and compute probe sources, test shaders and notices |

Use the SHA-256 of graphics.json to select one generation. The manifest
names each archive and its members. The SDK's private check.c and g31
headers are for driver tests. [Application examples](../packaging/sdk/README.md)
link through the standard public libraries.
Applications continue to use the public GLVND, Vulkan and GBM interfaces.
Implementation and test modules serve different parts of the pipeline.

1. [Compiler](../crates/compiler/src/lib.rs) parses a limited set of GLSL ES,
   desktop GLSL and SPIR-V. Typed SSA is lowered to Bifrost instructions.
   Programs that run out of physical registers can spill to bounded
   per-thread storage. The scheduler can overlap independent fills with
   arithmetic while preserving memory order and waiting for any slot or word
   conflict. Unsupported types and incompatible stages produce diagnostics.
   Host fixtures also cover scalar, indexed and vector compute kernels.
2. [Execution](../crates/execution/src/lib.rs) models versioned updates,
   per-submission bindings, ordering, timelines, binary synchronization and
   in-flight resource ownership. Each [job chain](../crates/execution/src/chain.rs)
   must account for GPU-visible addresses in the render file.
3. [Linux](../crates/linux/src/lib.rs) checks actual DRM identity and
   capabilities. Accepted work retains the BOs until retirement. Error,
   unobservable completion and pending work are separate states. The
   existing KMS owner supplies the flip events. The library opens no
   competing display-event reader. Each submission verifies the render file,
   handle, allocation generation, address, length and reservation identity
   for each live buffer. Recognized PRIME aliases share the reservation of
   their first observed mapping, even when another file uses a different
   handle. Logical device-address eligibility stays local to each use.
   [Draw admission](../crates/linux/src/triangle/batch/draw.rs) performs
   the same check before retaining an indirect graph. The [alias registry](../crates/linux/src/memory/image.rs)
   tracks recognized imports and exports within the process.
4. [EGL](../crates/egl/src/lib.rs) and [GLX](../crates/glx/src/lib.rs) own
   their window-system bindings. A GBM lease has a generation and a ticket.
   Publishing makes a buffer available for an application to lock. It does
   not prove that KMS selected it. Shader state is shared only when explicitly
   requested. A source edit cannot mutate code held by an earlier draw.
5. [Vulkan](../crates/vulkan/src/lib.rs) has one diagnostic queue and a
   [limited native graphics path](vulkan.md). The vertex and fragment
   SPIR-V modules are lowered directly to graphics SSA and Bifrost clauses.
   The [sampling path](vulkan.md#sampled-images-and-blits) sends a combined
   descriptor and a checked array of mip offsets and row pitches through
   the private graphics table. The core shares the texture codecs and
   hardware descriptors with GL. Normal enumeration exposes no physical devices. The opt-in diagnostic
   device reports API version zero.

## Triangle lists

For a cleared single-sample RGBA8 target, the [GL recorder](../crates/core/src/gl/vertex.rs)
preserves application draw boundaries. The [pass planner](../crates/linux/src/triangle/batch/packed.rs)
can submit one vertex and tiler job pair per draw. The supported inputs
are XY with UV, and XYZ with UV and color. Each list draws in order with
one program, uniform snapshot, sampler and raster state. The
[list encoder](../crates/bifrost/src/triangle/list.rs) places the vertex
input and each writable output in separate aligned ranges. Both hardware
chains retain the backing buffer through retirement.

By default the planner accepts 2 to 64 triangles per draw, at most 64 draws and
2,048 triangles per pass. Above 1,024 triangles it also limits the sum
of tile coverage bounds from each scissor to the equivalent of 1,024
full-target triangles. This bounds the estimate, with actual tiler memory
usage dependent on the geometry. Queries, mixed clears, primitive IDs,
instancing, generated geometry, unsupported formats and incompatible state
keep the original path. A failed submission is never replayed.
Set `G31_GL_PACKED=0` before creating the context to compare with individual
triangle jobs. The CPU still assembles the original triangle data.

With packing enabled, `G31_DIAGNOSTIC=1 G31_GL_PACK_ARRAYS=1` lets
eligible textured passes of at least 64 triangles supply the frozen
attribute arrays directly to the list encoder. This avoids building a
temporary draw record per triangle. Both paths retain the same draw
boundaries, validate each vertex, charge the same tile and heap budgets
and check both physical submission graphs. A decline before submission
uses the original row path.

### Whole passes in one buffer

Release builds hand most passes to one
[encoder](../crates/linux/src/triangle/batch/direct.rs). It writes every draw once,
straight into the memory that the GPU reads. Shader states, windows and texture
tables that several draws have in common are there once. Vertices and indices stay
in the buffers of the application where the shader can read them there. A pass can
have up to eight color targets, depths and stencils, one or four samples and where
to resolve them, clears between the draws and sample queries.

The encoder gets [the images, the clears and the
draws](../crates/linux/src/triangle/batch/direct/ops.rs) of a pass. The draws come
one after the other from where they were recorded, and nobody makes a list of them
in between. Vulkan has [one way](../crates/core/src/graphics/vk_fast/pass.rs) for
all its render passes and blits. OpenGL has [one for the thread of the
application](../crates/core/src/gl/vertex/whole.rs) and [one for the
workers](../crates/core/src/gl/vertex/handoff.rs), which encode the passes of
framebuffers. The encoder brings the old contents of the images into the tiles, and
leaves out the tiles that no draw can reach. It also divides what is too large:

- Passes with more than 4,096 draws or about a million triangles become several.
  Each of them goes on with what the one before it has stored.
- If the fragment shaders may take longer than a quarter of a second, the tiles are
  divided into [bands](../crates/linux/src/triangle/batch/direct/bands.rs). Each
  band has a fragment job of its own, and all of them go through the same lists of
  the tiler. The kernel ends every job after half a second.

What the encoder does not take, such as vertices that a geometry shader makes, goes
the older ways that the other sections describe.

A handheld draws hundreds of small meshes in a frame, and what the driver does
for each of them adds up. Most of the time is not the number of instructions but
memory that is not in the cache. So the less a draw reads and writes, the
better:

- A draw that differs from the one before only in vertices, uniforms and textures
  [takes everything else over](../crates/core/src/gl/objects/repeat.rs), also if a
  new pass begins between the two. It also knows the textures of a few draws before,
  since programs go back and forth between them. Shader programs that take turns
  each find their own last draw, as long as nothing else changes. A sample query may
  begin or end in between. Other draws [share their
  state](../crates/core/src/gl/vertex/recent.rs) with an earlier draw of the pass.
  Later steps then know from the address alone that they have seen a state, a
  program or an image.
- What only few draws do, such as a logic operation or a sample query, is
  [noted for the whole pass](../crates/core/src/gl/vertex/facts.rs) when they are
  recorded. The steps that care about it do not go through all draws to find
  none.
- Draws that read parts of the same buffers share one table of inputs, see
  [below](#vertices-that-change-with-every-draw).
- The [jobs](../crates/bifrost/src/draw.rs) go line by line straight into memory
  that the CPU does not cache. Nothing builds them somewhere else first, and no
  byte is written twice.
- This memory is a [ring](../crates/linux/src/triangle/batch/store.rs) that all
  passes of a context share. The code of the shaders and their descriptors are there
  once for all of them, and a pass only says where.
- Vulkan programs often have another state or new uniforms for each draw. If a pass
  has hundreds of them, [two more threads](../crates/linux/src/crew.rs) take a part
  each.

Most of the time that a vertex takes goes into the memory for its outputs. So
they are [as small](../crates/compiler/src/glsl/graphics/emit/general/varyings.rs)
as the fragment shader allows. Short varyings share a vector, lanes that no
pixel reads are not there, and numbers that the fragment shader wants only with
the medium precision have 16 bits. A varying that a position in a texture
depends on keeps 32, since 16 cannot tell the texels of a large texture apart.
Registers have 32 bits in any case, and the descriptors say what is in memory.
The older encoders store four floats for each vector.

The compiler also makes two halves of a vertex shader. The hardware runs
the first one for all vertices, to find their positions, and the other one only
for the vertices of triangles that can be seen. This saves work where triangles
face away or lie outside of the window. It costs some where a mesh is small,
where there is only one varying, and where both halves would compute much of the
same, such as the bones of a figure. The encoder
[decides](../crates/linux/src/triangle/batch/direct.rs) for each draw from the
number of its vertices and varyings and the size of the halves.

Builds for tests and with debug assertions use the older paths, which check
each job a second time. The [checks on a board](../tests/device/README.md)
cover the encoder.

### Vertices that change with every draw

To make a buffer object the kernel clears its memory and enters it into the
page tables of the GPU. On an RK3326 that takes up to a millisecond while the
GPU draws, longer than hundreds of draws. Nothing that a program does in every
frame may need a new one.

What a program writes into a buffer that it keeps changing therefore goes into a
[ring](../crates/linux/src/memory.rs) of slabs. The buffer
[remembers](../crates/core/src/gl/vertex/uploads.rs) which of its bytes the ring
has. A draw that reads them gets their address there. Arrays and indices in the
memory of the application, and buffers that are new with every draw, go into the
ring as well, as many bytes as the draw needs. A buffer that is drawn often without
a change gets a buffer object of its own. One of up to 16 KiB that the program calls
static (`GL_STATIC_DRAW`) gets a place in a slab at its first draw.

A slab has room for what a program writes in eight frames, at least 1 MiB and at
most 8. Most programs need three of the small ones. A slab is used again when
neither a draw nor a buffer refers to it. If none is free, the buffers leave the
oldest one, unless much of what they have is only there and the ring can still
grow. The CPU reads this memory at 100 MB per second, which must not stop a
frame. The bytes therefore go back bit by bit while the program writes others.
What comes into a part of a buffer for the first time may be there to stay, so
the CPU keeps it as well. The zeros with which programs with raylib fill dozens
of buffers at the start go nowhere, since new buffers are zeros already. Slabs
that 120 frames have not needed go back, except for one.

A [mesh](../crates/core/src/gl/vertex/vao/direct.rs) has points, lines or
triangles. It can take each attribute from another place: a buffer, the ring, a
constant, or the numbers of the vertices for shaders with `gl_VertexID`. Strips
and fans without indices share a list with the indices of their
[primitives](../crates/linux/src/memory.rs). Those with indices, and loops of
lines, are turned into a list for the draw. The CPU reads every vertex where the
GPU has no format for an attribute, and in strips and fans of triangles when the
first vertex decides about flat colors. The checks `shapes-*` of `glcheck` and
`thin-*` of `vkcheck` draw points and lines in all of these ways.

The shader decides whether an attribute is an integer. It has an instruction of
its own to load one, and the
[descriptor](../crates/bifrost/src/triangle/list.rs) has a format with integers.
Loaded as a float, some integers would change: the GPU sets a bit in those that
look like a signaling NaN, such as many packed colors. The checks `integers-*`
of `glcheck` look for that.

Programs that draw many images, such as those with raylib, fill their buffers
once and then draw one part after the other, each with another texture. The
[last mesh](../crates/core/src/gl/vertex/vao/direct.rs) of the array object knows
where the GPU finds the buffers. As long as nobody writes to them or changes the
array object, the next draw is a part of it. It only says how many vertices
further on it starts, what they are a list of, and where its indices are. The
[encoder](../crates/linux/src/triangle/batch/direct/vertices.rs) makes one table
of inputs for all parts of a mesh, and the hardware adds the number of the first
vertex of each draw. The checks `part-*` of `glcheck` look for that. Some of them
mix all shapes, textures and changes of the buffers at random.

Programs without buffers draw each small picture with vertices in their own memory.
These get places one after the other in a
[room](../crates/core/src/gl/vertex/vao/rooms.rs), a part of the ring that is one
mesh for the GPU. A draw that differs from the one before only in its vertices goes
on with the same job. The checks `clients-*` of `glcheck` mix such draws with
others.

A draw that asks for the same as the last one with its array object, such as the
rectangle of a filter in every frame, [gets the same
mesh](../crates/core/src/gl/vertex/vao/again.rs) without a look at the arrays, as
long as no buffer has changed.

In OpenGL ES 3.1 an attribute can name a
[binding](../crates/core/src/gl/vertex/vao/bindings.rs), which has the buffer,
its offset, the stride and the divisor. An array object gets its bindings when
a program sets one. They pass on what they have to their attributes, so that a
draw does not need to know about them.

A mesh in buffers that do not change is copied once, without the vertices that
its indices leave out. The copy
[stays with the array object](../crates/core/src/gl/vertex/vao/indexed.rs) for
the next draws. Small ones share [slabs](../crates/linux/src/memory/meshes.rs)
of 1 MiB, which belong to their meshes and to the jobs that read them. When a
buffer is deleted or gets other data, no draw can use the copy again. The array
object then looks at some of its meshes at the end of each frame, and at four of
them for each new one, and drops those. A game that goes from level to level so
needs the memory for one of them.

Other memory that is needed again and again is kept as well. The storage of a
pass goes to [the next pass](../crates/linux/src/triangle/batch/pool.rs) of
about the same size, up to 64 MiB for each thread that submits, or twice as
much while passes with very many vertices follow each other. For 16 MiB of new
memory the kernel needs up to 90 ms while the program is busy, and a program
that loads a world draws a little more with every frame. What the vertex shaders
of large passes store is therefore divided into
[pieces](../crates/linux/src/triangle/batch/pool/pieces.rs) of 2 MiB, which all
threads share. A pass makes two new ones at most, and then waits for the passes
before it. Textures and descriptors that are gone leave their memory to
[new ones](../crates/linux/src/memory/cache.rs) of the same size for two
seconds. When the kernel has no memory left, the driver gives back what it
keeps and tries again.

## General shaders

A program that the smaller front ends below do not know goes to the
[general one](../crates/compiler/src/glsl/graphics/general.rs). It reads a
shader once and makes a graph of scalar values of it.

- Functions are put in the place of their calls. They can change parameters and
  outputs, return early, discard and take samplers.
- What only one arm of an `if` needs is a
  [block](../crates/compiler/src/glsl/graphics/emit/general/skips.rs) that
  pixels can jump over, if that saves more than the jump costs. Both arms of a
  short `if` are computed, and a selection takes one of the results. A lookup
  finds its level from the coordinates of the neighbors. With one in the block,
  the four pixels of a quad jump together or not at all, so that they still get
  the right level at the border of an arm. The checks `skip-*` of `glcheck` look
  for that.
- A loop with few iterations is copied. Any other loop runs on the GPU if
  nothing speaks against it.
- Structures, arrays, also of arrays, and matrices are sets of up to 4096
  scalars. An index that is known only at run time selects between them.
- A lookup can have an offset, a bias, a level or gradients, and compare depths,
  in every kind of texture that the language allows. Its level and its layer are
  [words in the graph](../crates/compiler/src/glsl/graphics/opt/operands.rs), so
  that several lookups can share them. With gradients the texture
  unit first finds the level and then looks up with it. On a cube, the steps of
  the direction become [steps on the side](../crates/compiler/src/glsl/graphics/general/textures.rs)
  that it meets. The checks `images-*` of `glcheck` and `lookup-*` of `vkcheck`
  look for that.
- The hardware reverses the bits of a word, counts its ones and finds the highest
  one. The [functions on bits](../crates/compiler/src/glsl/graphics/general/integers.rs)
  of GLSL ES 3.10, such as `findLSB`, `bitfieldInsert` and `umulExtended`, are a
  few instructions around that. The checks `bits-*` of `glcheck` cover them.
- Up to 56 words of uniforms are constants of the draw. The shader loads the
  others from memory, as it does with uniform blocks.
- A shader gets 28 registers, or 60 if those are not enough. If those are not
  enough either, values that are needed late
  [leave their register](../crates/compiler/src/glsl/graphics/emit/general/spill.rs)
  and wait in the private memory of the thread, or are computed again if they
  cost a few instructions on uniforms. Such a value keeps its place in memory.
  So it can go and come back in every block and every round of a loop, without
  another store. The checks `spill-*` of `glcheck` look for that.
- An index that only the running shader knows is a choice between all elements of
  an array. If a shader does not fit like that, the compiler
  [tries again](../crates/compiler/src/glsl/graphics/general/private.rs) with arrays
  and other large variables in the private memory of the thread, and in the end with
  all variables there. Values that a loop changes can be in memory as well. All
  attempts mean the same. If a shader has to go to memory often, or has many
  choices, the compiler makes more than one version and takes the one that
  [costs least](../crates/compiler/src/glsl/graphics/emit/general/cost.rs).
- A loop can go on for as long as it likes. One without any way out runs once,
  because its thread has no result.
- A variable that is read before it has a value is zero.
- Messages to other units of the GPU overlap where the
  [scheduler](../crates/bifrost/src/isa/schedule/general.rs) finds room, except
  loads of varyings. Each one waits for the one before. Two at a time gave a few
  pixels in a thousand the value of a neighbor, and only when a lookup was on its
  way too. The checks `together-varyings*` of `glcheck` look for that.

| At most | |
| --- | ---: |
| attributes | 16 |
| vectors between the stages | 16 |
| samplers of both stages | 16 |
| texture lookups in a shader | 128 |
| loops of a shader that run on the GPU | 64 |
| values that these loops change | 1,024 |
| copies of loops in a function | 128 |
| elements of an array | 1,024 |
| bytes of variables in private memory | 16,384 |

A shader beyond a limit is refused, and the info log names the reason.
`glGetActiveUniform` and the functions like it show the names that the shader
declares. Uniforms that the shader gives a location have it, up to 1,024 of
them, and the others get
[numbers above](../crates/core/src/gl/objects/uniforms.rs) those. A sampler can
name its texture unit.

The [tests](../crates/compiler/src/glsl/graphics/general/tests.rs) execute the
graph, the instructions and the clauses of a program and compare the results.

### From instructions to clauses

A pixel shader takes about as long as it has tuples. A tuple has one instruction
for each of the two pipes, and a clause has up to eight tuples and one message to
another unit. The [scheduler](../crates/bifrost/src/isa/schedule/general.rs) puts
the instructions into them:

- A comparison becomes a part of the selection that reads it. If a selection asks
  for two of them, with *and* or *or* in between, it becomes two selections, each
  with a comparison of its own.
- Other conditions are the numbers zero and one. Then both pipes can select.
- A message can share the tuple of an instruction that computes one of its
  operands. Lookups and `discard` can also read constants, and a lookup with a
  level has room behind other instructions.
- A branch shares the tuple of its comparison. Its distance is a half of a
  constant, and an instruction can use the other half.
- Instructions between two messages [move](../crates/bifrost/src/isa/schedule/general.rs)
  across one of them if the clauses on both sides get shorter together. Trials
  have a limit for each shader, so that it compiles in the same time as before.
- A value that only the next tuple or the same one reads needs no register.

An instruction that gets a part of another one must still find the operands of
it. The [tests of these rules](../crates/bifrost/src/isa/schedule/general/rules.rs)
run thousands of random blocks before and after. A
[model of the clauses](../crates/bifrost/src/isa/schedule/general/model.rs) knows
when a tuple sees what the ones in front of it have written, and refuses what the
GPU would not do. The tests of the compiler run all their shaders on it.

### Programs of earlier runs

A program takes tens of milliseconds to compile on a Cortex-A35, and an
application often wants dozens before its first picture. The
[library](../crates/core/src/gl/objects/library.rs) keeps the sources of the
programs that an application has linked, up to 256 of them, in a
[file](../crates/cache/src/lib.rs) below `XDG_CACHE_HOME`. When the first
context of the next run is made, up to three threads with a lower priority
compile them in the order in which the application linked them. The application
finds the result in memory, or waits for the thread that is at it. Another
thread writes the file when no new program has come for three seconds, or
fifteen seconds after the first new one.

The file has sources and no code. So it stays useful after an update of the
driver, and a file that somebody else has changed can do no more than the
application could with `glShaderSource`. Without `XDG_CACHE_HOME`, or with
`G31_GL_LIBRARY=0`, there is no file.

### Program pipelines

The stages of a draw can come from different programs. The GPU needs them in
one, because the place of a varying depends on both. The first draw with two
stages [links them](../crates/core/src/gl/objects/pipelines.rs) from their
sources, and a context remembers the last 64 pairs. A pipeline knows its own pair
until one of its stages changes. In such a pair the names of
uniforms, samplers and blocks belong to one stage, so that both can use the same
name for something else.

Each program keeps the values of its uniforms and counts how often they change.
A draw copies them into the pair if that count is not the one of the last draw
with it. A separable program with one stage is also
[linked alone](../crates/compiler/src/glsl/graphics/separate.rs), with a partner
made from its interface. So its uniforms have locations before it meets another
stage, and queries have answers. The compiler
[lists what the stage exchanges](../crates/compiler/src/glsl/graphics/variables.rs)
with others: the names, types and locations of what it reads or writes. Each
member of a structure is a variable of its own there.

If the program of the vertex stage has captured outputs, the pair has them too.
Such a program can also run without any fragment stage. Transform feedback then
captures the vertices, and nothing is drawn.

## Extensions of OpenGL ES

Many programs look at the names of the extensions and take a slower or poorer
path without one, or do not start. Most extensions brought something to an old
version that every later one has. So a context names all those whose functions,
formats and rules are there:

- [The names](../crates/core/src/gl/extensions.rs) for ES and for desktop
  contexts. Formats that the GPU may lack depend on the device.
- [Second names of commands](../crates/abi/src/commands.rs). `glDrawArraysInstancedEXT`
  is `glDrawArraysInstanced`, and `eglGetProcAddress` finds both.
- [Names in shaders](../crates/compiler/src/glsl/graphics/extensions.rs). Each has
  a macro, because shaders of ES 2.0 ask with
  `#ifdef GL_OES_standard_derivatives`. What changes the language is only there
  for shaders that ask for it: implicit conversions, atomic functions on images,
  textures of buffers, a second color, and declarations for advanced blending.
  `#extension` with `require` refuses a name that is not in the list.

`glcheck extension-*` uses the functions, formats and macros.

### Messages and labels

With `GL_KHR_debug`, a context can [tell of each error](../crates/core/src/gl/debug.rs)
with the name of the command, and of what the application itself says. Messages
go to the callback of the application, on the thread and before the end of the
command that caused them, or to a log with room for 64 of them. Filters, groups
and labels work as the extension describes. In a context without the debug flag
nothing of this happens until the application enables `GL_DEBUG_OUTPUT`. Only a
command that fails looks at it, so it costs nothing in a draw.

Lookups and accesses to buffers never leave their memory in any context.
`GL_KHR_robustness` adds [the queries](../crates/core/src/gl/robust.rs) that know
how much room they have, and `glGetGraphicsResetStatus`, which says that a context
is lost if the application has asked for that when it made the context.

## Four vertex attributes and long fragment shaders

The [four-input path](../crates/compiler/tests/four_attributes.rs)
reads a position and three more float attributes from a 64-byte vertex.
It can combine vertex and instance data, including when the linker
reorders locations. Direct triangles normally use the streaming path.
By default the CPU expands indices and instances before submission. Large meshes
can span multiple batches with color and depth snapshots.

During a single [VBO read](../crates/core/src/gl/vertex/vao.rs), the
recorder decodes a divisor attribute once for all instances sharing that
element. Repeated per-vertex indices can reuse a full-index match in a
bounded local cache. The cache expires before the buffer lock is released.
Client pointer reads keep their original order and frequency.
Single-instance triangles that share indices in the first two faces
can use eight local entries. Collisions always recheck the full index.

The [fixed-function compatibility path](../crates/core/src/gl/legacy_draw.rs)
can capture a group of textured triangles with one texture view and one
matrix while retaining per-vertex positions, color and UVs. The group
must have more than two triangles, unit position W, unit texture Q,
one draw target and no polygon expansion. Display lists still resolve
the current matrices, colors and texture at execution.

The [legacy alpha test](../crates/core/src/gl/legacy/alpha.rs) defaults
to disabled, ALWAYS and a zero reference. The eight comparison functions
operate on the alpha of color zero after shading. The
[fragment emitter](../crates/compiler/src/glsl/graphics/emit/alpha.rs)
inserts the comparison before coverage publication and blending.
Discarded fragments preserve color, depth, stencil and occlusion results.
Display lists replay the state change in the calling context. A recorded
draw keeps its own reference, including when a later call changes the
reference without changing the comparison. The private input follows
the public uniform values, including capture-only values, and precedes
uniform block data. It does not change uniform reflection.

On a diagnostic board the [profile probe](../crates/egl/tests/gl-probe.h)
uses default desktop EGL attributes for compatibility and verifies a
matrix push and pop. The [alpha fixture](../crates/egl/tests/alpha.c)
also requests 3.1 explicitly and checks that this path rejects the legacy
state, as do Core and ES. The profile selection checks exercise behavior
only. No API version or compatibility extension is qualified by them.
The current alpha path handles normalized targets with primary color
zero or a broadcast legacy color. Dual-source outputs and geometry
shader variants remain outside this path.

The [server attribute stack](../crates/core/src/gl/legacy/attrib.rs)
holds up to 16 entries. `GL_ENABLE_BIT` restores supported enable flags,
including the per-unit texture enables and the alpha test enable.
`GL_CURRENT_BIT` restores current conventional and generic attributes.
Client array bindings stay unchanged. A display list records the mask
and reads the saved state from the context when the push executes.
Other groups, including `GL_COLOR_BUFFER_BIT`, are rejected. Generic
attribute zero inside a begin/end pair cannot yet emit a legacy vertex.

Set `G31_DIAGNOSTIC=1` and `G31_GL_PACKED=mesh` before creating the GL
context to try [larger lists](../crates/linux/src/triangle/batch/packed.rs).
A cleared, single-sample pass with four-input geometry can also contain
untextured XYZ draws with one varying and the ordinary textured layouts.
The recorder preserves draw boundaries and instance order. An eligible
program cannot observe primitive or instance IDs. Each list holds up to
1,024 complete primitives. A linear list charges one entry for each
point, pair of line vertices or triple of triangle vertices. Indexed and
general mesh layouts require triangles. A packed pass is limited to 32,768
primitives. Unsupported passes retain the existing path. A successful packed
pass uses one geometry chain and one fragment chain without intermediate
attachment snapshots.

The recorder passes [assembled attribute arrays](../crates/linux/src/triangle/batch/packed/arrays.rs)
to the list writer with one raster state per draw. It checks column lengths
and instance boundaries before materializing list heads. Only a pre-submit
decline can return to the ordinary path. Both representations use the same
command validation and buffer lifetime rules.

The [heap budget](../crates/linux/src/triangle/batch/packed/heap.rs)
reserves GPU address space for the tiler's lists, the larger of two amounts:

- 2 MiB per 1,024 primitives, rounded up, with a 64 MiB maximum.
- What the lists take if every primitive covers the whole target: for each
  32×32 pixels 192 bytes, and 16 more per primitive. This is rounded up to
  2, 4, 8 or 16 MiB.

A list that outgrows its heap ends the job with an out-of-memory fault and
leaves the picture incomplete. With 2 MiB, a G31 drew 69 of 150 squares over
a 1024×768 target. The `layers-*` [checks on a board](../tests/device/README.md)
cover this. The kernel backs a heap in steps of 2 MiB when the GPU first
writes to them, so unused room costs no memory. In a release build a pass may
get any retired heap with enough room, the smallest first. Both submission and
graph validation compute the length from the lists and the size of the target.

Run `cargo test --locked --offline --release -p g31-linux --lib
mesh_command_profile -- --ignored --nocapture` to compare host command
construction and validation for individual triangles, lists built from
triangle records and lists built from arrays. It uses identical assembled
input, the two job chain checks and rotating order. It excludes GL recording,
device uploads, kernel submission, GPU execution and presentation.

### Compact two-buffer vertex uploads

For a validated compact mesh, the [upload writer](../crates/linux/src/triangle/batch/packed/general.rs)
first checks for an interleaved single buffer. It can also repack two
streams by copying fixed-size slices from each selected row. The table
lists byte ranges in destination order. The last eight bytes always come
from the second stream, which has an eight-byte stride.

| First stride | Ranges from the first stream | Output stride |
| ---: | --- | ---: |
| 24 | `12..24`, `0..12` | 32 |
| 28 | `16..28`, `0..12` | 32 |
| 36 | `24..36`, `12..24`, `0..12` | 44 |

The writer checks buffer identities, field widths, strides and offsets
once per draw. It verifies complete source rows for the dense range or
all sparse IDs before the first write. A mismatch leaves the destination
untouched for the general attribute writer. Both paths preserve attribute
formats, snapshot lifetimes and sparse vertex order. They share the same
index and alignment writer.

### Indexed instancing on v7

With `G31_DIAGNOSTIC=1` and `G31_GL_PACKED=indexed`, eligible indexed
triangle draws can retain a [compact snapshot](../crates/core/src/gl/vertex/vao/indexed.rs).
The first two enabled VBO attributes supply positions and normals. The
next two supply instance data. The recorder reads only referenced
elements, remaps their indices to a dense zero-based u16 range and
resolves instance divisors once. It retains no client pointers. Queries,
shader-visible IDs and other unsupported inputs stay on the earlier
paths. A later pre-submit decline expands the frozen snapshot without
consulting the current VAO or buffer contents.

The [native encoder](../crates/bifrost/src/triangle/native.rs) uses one
vertex job and one tiler job. Both launch the real vertex range and
instance count. Only the tiler consumes the element array. Per-instance
position and varying storage uses the hardware's padded vertex count.
The tiler heap still accounts for every rasterized primitive.
The [reference graph](../crates/linux/src/triangle/batch/packed/addresses/native.rs)
checks the two input tables, index bounds, divisor fields, launch and
both output ranges. The host copies job headers and the input spans
into private storage. Vertex shader output ranges stay GPU writable.
For native indexed draws the host staging vector stops after the
immutable input prefix. The separately checked GPU arena still includes
both complete output arrays. Reusing a private allocation clears its
previous outputs before execution.

In a diagnostic context, `G31_GL_MESH_ALU=1` tries a joint vertex
schedule for the four-attribute path. It keeps the position and varying
roots live together, reuses a resident attribute and can share identical
ordered computations. All input reads must finish before the attribute
bank is reused. The candidate must keep the original push words and
projection tail, fit the original register bank and reduce the instruction
count. Unsupported inputs or a failed allocation retain the old program.

For a separate diagnostic run, add `G31_GL_LIST_TRACE=1` to either
list setting. Eligible passes emit `G31_LIST_TRACE` records on stderr.
Each record contains submission IDs, layout sizes, counts computed from
the verified descriptors and three GPU-written system timestamps.
`triangles` counts only complete triangles. `primitives` includes points
and lines and is the total used for tiler heap accounting.
The two ordered intervals include queueing, dependencies and marker
overhead. They do not give active shader cycles. Keep the trace disabled
for throughput comparisons because it adds submissions and a terminal wait.

On a completed standalone system timestamp job, the G31 can write a
nonzero word at header offset 8. The [reader](../crates/linux/src/timing/marker.rs)
requires a successful fence, COMPLETE status, zero incomplete task, the
expected job, destination and intact guards. A nonzero writeback must fit
the interval from the sampled tick through the final clock observation.
The guarded output slot remains the sole timestamp source.

The [GLSL front end](../crates/compiler/src/glsl/graphics/loops.rs)
accepts bounded ascending fragment loops with a total budget of 64
iterations. It unrolls these loops and preserves the sequence of dependent
assignments. [Arithmetic checks](../crates/compiler/tests/graphics/loops.rs)
exercise range reduction, sine and cosine tables, and live accumulators.

The [joint fragment scheduler](../crates/compiler/src/glsl/graphics/emit/joint.rs)
can reuse equal pure expressions. Keys include exact literal bits,
types and operand order. If sharing extends live ranges beyond the
register budget the compiler discards the tentative schedule and retries
without sharing. Eligible floating-point operations can read a single
push word through the fast access unit (FAU). Other sources retain their
original order and arithmetic semantics.

Two independent GL diagnostics can shorten the
[sample sequence](../crates/compiler/src/glsl/graphics/emit/samples/compact.rs)
after scalar register assignment. Enable `G31_DIAGNOSTIC=1` before
creating the context. The executable retains both settings at link time.

* `G31_GL_SAMPLE_REUSE=1` lets consecutive texture lookups share an
  already rounded FP32 product used to compute their coordinates. The
  source register, FAU word and operand order must agree. The result
  needs a free register that survives all intervening operations and
  both offset additions.
* `G31_GL_SAMPLE_EXPORT=1` lets the final arithmetic operation write
  its output component directly when the temporary dies at the copy
  and the change cannot affect another read or write.

This path handles a single color output with an initial interpolation
and a supported sequence of two or more GLSL lookups. The compiler
keeps the texture operations, FP32 rounding points and coverage tests.
Tile work estimates include removed instructions. Executable storage
is charged for the actual generated bytes.

For a diagnostic GL context, `G31_GL_DUAL_ALU=1` together with
`G31_DIAGNOSTIC=1` enables [FP32 forwarding](../crates/bifrost/src/isa/forward.rs).
The scheduler can place two adjacent dependent operations in the FMA
and ADD slots of a single tuple. The first result must die at that use,
including all output references. The ADD slot reads the rounded value
and is the sole register writer. Incompatible FAU pairs, extra register
ports and unsupported consumers keep separate instructions. The setting
is captured on link and also applies to later variants of that executable.

An independent diagnostic option, `G31_GL_FAU_PAIRS=1`, lets an existing
FP32 FMA read both halves of one FAU pair. Only two distinct fresh
literal words can reserve a new aligned pair. The compiler never moves
an existing word or pads the table for this optimization. The emitter
removes only the two temporary loads for that exact instruction after
checking operand order, registers and the two literal slots. All four
option combinations are checked against the same [dynamic loop](../crates/compiler/tests/graphics/loops.rs).

For diagnostic GL links, `G31_GL_CONST_FOLD=1` enables a
[literal-only fragment pass](../crates/compiler/src/glsl/graphics/emit/joint/fold.rs).
It accounts for the existing 64-word push limit and ranks disjoint
constant expressions by the arithmetic that disappears when all their
uses converge. Supported operations retain their FP32 rounding points,
including the signed-zero operand of multiplication. Uniform inputs,
table operations, reciprocals and unsupported floating-point values stay
in the shader. The compiler requires an already valid baseline and keeps
the new schedule only if it emits fewer instructions. Comparing schedules
costs extra link time. This option is independent of FAU pairing and
intra-tuple forwarding and is captured by the linked executable.

### Device-measured constant expressions

With diagnostics and constant folding enabled, `G31_GL_TRIG_FOLD=1`
requests one [periodic table measurement](../crates/linux/src/feedback/trig.rs)
before the first valid program link on a render file associated with the
context. The probe submits one vertex-only job with private storage. It
waits outside context and share-group locks. Two inputs per phase must
agree bit for bit. The probe checks all 64 pairs for phase order, unit
length and quadrants, retaining signed zeros. A missing or rejected
measurement leaves table operations in the shader. Device loss still
fails the link. The public probe tool can capture the same values
separately with `--submit --trig`.

The executable and its later variants share the measured words. Only
literal-dependent expressions may use them. Dynamic arguments retain
the shader's range reduction and polynomial, with the same FP32 operations
and rounding. A candidate must preserve the push table and use fewer
physical instruction words than the existing schedule. Excess constants
can occupy an [embedded constant](../crates/bifrost/src/isa/literal.rs)
after an arithmetic tuple. The Linux interface verifier checks both
quadwords and the successor message. It counts one execution tuple
while the tile budget charges both quadwords.

The next two switches require `G31_DIAGNOSTIC=1`, `G31_GL_CONST_FOLD=1`
and `G31_GL_TRIG_FOLD=1`. The fragment shader must have a foldable
expression using a measured table entry. A program containing only
dynamic phases cannot enter this path.

Adding `G31_GL_DUAL_ALU=1` and `G31_GL_UNIFORM_ALU=1` allows an
embedded-constant FMA to feed the adjacent ADD through the
tuple bypass. The compiler checks the last use of the temporary and
the physical register ports. Each operation keeps its own FP32 rounding
point. Validation covers the immutable push layout, the arithmetic
quadword and its constant quadword.

If the embedded schedule already saves instruction words,
`G31_GL_TRIG_SHARE=1` tries a second schedule for paired sine and cosine
evaluations with the same reduced argument.
The two odd polynomial terms have opposite signs. In the reduced interval
the coefficient is nonzero, so reversing the product sign in the consuming
FMA also preserves signed zero. The schedule keeps both dynamic table
reads. It may retain a repeated uniform in a register and must reduce
the complete instruction size without expanding the push table.

With `G31_DIAGNOSTIC=1`, `G31_GL_REUSE_LITERALS=1` tries a
[final constant placement pass](../crates/compiler/src/glsl/graphics/emit/literals.rs)
after staging the entire fragment shader. It considers only private literal
words without any remaining readers. Every other push entry keeps its
location and value, including uniforms, both halves of an active pair
and forwarded operands. The pass ranks repeated embedded words by use
count, replaces eligible EC0 reads with FAU reads, and keeps all FP32
operations, destinations and rounding points. An unsupported instruction
form leaves the original stage intact. The submission planner adds back
the saved constant quadwords before choosing fragment bands.

The independent `G31_GL_PORT_SCHEDULE=1` diagnostic tries
[eight-tuple Bifrost clauses](../crates/bifrost/src/isa/schedule.rs)
within straight-line fragment arithmetic. Reverse liveness runs to the
next message or unrecognized instruction, where every staging register
is conservatively live. The scheduler can issue a table lookup or
rounding operation alongside an independent FMA. It drops a physical
destination only when the immediately following tuple consumes the
forwarded result and no later read needs the register before overwrite.
No multiply and add are contracted. Messages, scoreboard waits, register
limits, push bindings and the prefetch tail stay in force.

The [decoder](../crates/bifrost/src/isa/schedule/audit.rs) verifies
the encoded clauses, original logical destinations, read masks and
physical write enables. For each scheduled tuple it also compares the
push pair number and the low or high word selected at each operand
against the plan. This catches swaps even when both words are in range
and the set of reads stays the same. A suppressed destination stays
invalid until a real write restores it. The work estimate adds back
saved constant and instruction words, including when literal reuse is
enabled.
Changes to either option affect newly linked programs only.

With port scheduling enabled, `G31_GL_PORT_CONSTANTS=1` can place up
to two more literal pairs in a single format-12 continuation. The
[constant packer](../crates/bifrost/src/isa/schedule/constants.rs)
keeps the low bits in the FAU selectors and adjusts the pair order
when necessary to avoid a hardware constant modifier. The decoder
checks the exact continuation position, selectors, referenced words
and unused lanes. Admission still charges the original uncompressed
work. This setting alone cannot activate scheduling.

For long single-sample fragment programs, the [submission planner](../crates/linux/src/triangle/batch/tiles.rs)
estimates work from fragment instruction words, primitive count and
the target's 16 × 16 tiles. A qualifying clear pass shares a single
polygon list across up to 32 serialized fragment jobs. Each job owns a
disjoint range of whole tile rows. The last row can be partial. The
final fence covers geometry and every row, including earlier errors.
The geometry is encoded once. Each band has a distinct 64-byte-aligned
job header, framebuffer descriptor and sample table in one private
allocation. The encoder validates the initial full-frame record before
relocating its internal pointers. Each job's address graph checks its
actual offset against the full allocation. Upload and reservation of
the entire sequence precede the first submit. With the batch pool
enabled, storage is reusable only after successful completion of the
last fragment and its predecessors. A hit rewrites all geometry and
all fragment records, including the job status words.
Dimensions, shader instructions, depth and sample count stay unchanged.
GL rejects an oversized direct pass if it requires unsupported state
such as a depth restore, texture sampling or a query. A failed submit
cannot retry through the ordinary path.

Set both `G31_DIAGNOSTIC=1` and `G31_GL_TILE_ROWS=force` before creating
a test context to require partitioning for a lightweight coverage check.
Use a compatible, sufficiently large cleared RGBA8 target. This mode
rejects passes that cannot use multiple tile rows.
For an already partitioned workload a positive integer such as
`G31_GL_TILE_ROWS=2` instead caps the height of each fragment job.
The cap cannot increase the original work limit. If applying it would
require more than 32 jobs, the original partition is retained.

## Offscreen framebuffer handoff

Set `G31_DIAGNOSTIC=1` and `G31_GL_FBO_HANDOFF=1` when creating a test
context to overlap CPU recording with completion of one previous user
framebuffer. EGL and GLX negotiate the optional `G31_GL_FRAME_HANDOFF`
tail of the framebuffer table. Older tables retain ordinary synchronous
binding. Only a pre-submit decline can retry through the existing bind.

Release builds default to paired handoff. The [binding check](../crates/core/src/gl/framebuffer/handoff.rs)
accepts transitions between existing local single-sample texture targets
and back to framebuffer zero. Read-only binds leave the draw target in
place. A pass that keeps previous pixels may use a nearest preload of the
old color and, where needed, a depth or stencil restore. A framebuffer with
nothing but a depth texture is [a pass with depths only](#passes-with-depths-only).
Clears inside
a pass are draws for the worker. A pass that only clears gets a draw of one
pixel, because a list of draws cannot be empty. Observed passes and ineligible
draws take the ordered path.

The [completion service](../crates/linux/src/submit/streams.rs) observes
the submitted fence without reserving another hardware job. The
[context](../crates/core/src/gl/vertex/handoff.rs) holds sampled leases
and write ownership through completion. In mode `1`, each submission
joins its predecessor. An availability poll can retry without marking
a default surface as submitted.

`G31_GL_FBO_HANDOFF=2` selects paired mode explicitly. Draw recording
can overlap worker preparation and GPU execution. The queue compares
color, depth and sampled buffer reservations before transferring ownership.
When an earlier pass wrote the sampled texture, the consumer can acquire
its lease and attach the producer fence to the fragment job. A later
writer must also account for outstanding readers. Unresolved ownership
conflicts drain the required prefix. A bounded queue limits both active
writers and chained jobs. Explicit finishes join outstanding passes.

A pass can sample an image that it also writes: another level of a texture
whose levels share a buffer after `glGenerateMipmap`, or the depth buffer that
its draws are tested against. Such a pass waits for the earlier ones, and its
own write lease covers the read. A draw that samples the texels it is about
to replace has no defined result, but it does no harm to the context.

Passes with fewer than eight draws all go to the same worker. Those that wait there
go to the kernel together, as [small passes of
Vulkan](vulkan.md#small-passes-in-one-chain) do. Programs that blur an image in many
steps, or draw each letter into an atlas, have hundreds of such passes.

This permits earlier submission without removing either job chain's
kernel references. Shared texture buffers may still serialize work
in the kernel. A shorter CPU wait alone does not prove GPU overlap.

For ordinary GLES draws the release [recorder](../crates/core/src/gl/vertex.rs)
counts assembled primitives across instances. This includes points, lines,
line loops, strips, triangle lists and fans. It reserves two triangles for
each potential color or depth/stencil reload against the limit of 32,768
primitives. When the next draw crosses the limit, the recorder can finish
an existing mesh batch on a local single-sample offscreen target with
paired or batch handoff. It waits for attachment publication before
recording the next draw so the next pass can reload the stored contents.

The same split protects a mesh batch larger than 2,048 primitives when
the next linked program cannot use packed lists. For example, a position
shader with no interpolators may require the ordinary path. The recorder
checks the captured program before opening rollback state for the next
draw. A compatible program still needs the usual raster, image and
resource checks at submission.

The split preserves draw boundaries and the 64 MiB tiler heap limit.
A pre-submit decline leaves the recorded draws on the original path.
Observed draws, restart indices, pending server waits, inline clears,
forced tile rows and audited lists retain their existing handling.

### Changing what a framebuffer has

Many programs use one framebuffer for several textures and attach another one
before every pass. The [driver](../crates/core/src/gl/framebuffer.rs) then hands
over what it has recorded, and the pass keeps the images that it draws to. So
nothing has to wait for the GPU when an attachment changes, or when a
framebuffer, a renderbuffer or its storage goes away. The checks `attach-*` of
`glcheck` look for that.

EGL leaves open what the depth and stencil of a window are after a swap. The
last pass of a frame therefore leaves them in the tile memory of the GPU. A
program that calls `glFlush` before the swap does not gain anything, because
that pass has gone ahead with the depth.

### Leaving a context

`eglMakeCurrent` and `eglReleaseThread` [flush](../crates/egl/src/state.rs)
the context that the thread leaves, and do not wait for the GPU. Passes in
flight stay with their context and hold the images that they use. The thread
can go on with another context, or destroy this one with its surface. Flutter
releases its context after every frame, so a wait here would keep the CPU and
the GPU from working at the same time. Leaving a pbuffer still waits.

### When a pass or a job fails

A worker submits a pass after the GL call has returned, so it cannot hand
an error back. [It tries again](../crates/core/src/gl/vertex/handoff/attempt.rs)
while something is only in the way for a moment: an image that is in use,
or memory that finished passes keep for later ones. A pass that still cannot
be submitted is left out and its images keep what they show. The next pass
goes ahead.

The kernel ends a job that faults or runs for more than half a second, and
[goes on](../crates/linux/src/submit.rs) with the next one. The picture of
that job is incomplete. Jobs whose result is checked or read by a later job
report the failure instead. Only ENODEV and EIO mean that the GPU connection
is gone, and only then is the context or the Vulkan device lost. Waits do not
count [the time](../crates/linux/src/countdown.rs) for which the process was
stopped.

Neither API can say why a draw is missing. The driver therefore writes
[a message](../crates/linux/src/report.rs) to the error stream that starts
with `g31:` and names the reason, usually with its place in the source. Each
text appears once, and one process writes at most 64 of them.

Contexts that share an image do not wait for the GPU when one draws it and the other
samples it, because [jobs that use the same buffer](#the-order-of-jobs) run in the
order of their submission. A worker may still be preparing a pass, though. Such
passes are [listed](../crates/core/src/gl/vertex/handoff/others.rs) with their
images as soon as their context shares objects, and a pass of another context that
uses the same image waits until they have been submitted. A program that switches
between two contexts on one thread relies on this order. Two contexts that draw the
same image take turns.

### Coverage and texture reuse

A replacement formed by two triangles can skip the old color only after
both triangles pass the raster and shader checks. The shared [coverage
proof](../crates/core/src/preload.rs) requires three distinct clip-square
corners per triangle and a common diagonal. Triangles sharing an outer
edge can include all four corners and still leave a hole. Internal opaque
copies use a separate rectangle proof. A partial tile preserves its old
texels and an overly fragmented preload falls back to a full load.

For small homogeneous transforms the [vertex bounds](../crates/core/src/gl/vertex/stream/tiles.rs)
can narrow the fragment job inside a larger scissor. Unknown inputs retain
the original execution range. This bound cannot authorize a clear. Static
indexed XY and UV pairs can share one hardware vertex fetch when the
validated compact mesh matches the linked attribute layout.

The v7 fragment compiler can request two FP32 preload messages. A direct
2D sample with a uniform bias can use implicit sampling only for an exact
zero. The original sampler, implicit derivatives and texture levels stay
active. Other bias values retain the biased sample. The compiler can also
issue independent volume, array or comparison samples before their results
are consumed. The dependency analysis includes the layer, Z and reference
operands as well as XY.

A textured fragment program without other guards can use a single
specialization bit for a scalar FP32 uniform used as a divisor and in at
least two products. Only an exact value of positive one replaces that lane
with a literal before the ordinary optimizer runs. Adjacent floats, signed
zeros, negative values, infinities and NaNs keep the general path. Other
lanes, the external uniform layout and the sampler bindings remain live.

### Returning to a private depth attachment

Paired mode can keep one [depth pass](../crates/core/src/gl/vertex/handoff/continuation.rs)
open across a draw to a different color target. Both targets must be local.
The intervening draw must return directly to the original framebuffer,
use immutable inputs and have no depth or stencil access. The renderer
checks the color, depth, sampled reservations and original wait set before
continuing. New dependencies, explicit flushes, observations and resource
conflicts force submission of the earlier packets. The waiting worker slot
cannot be exported as a dependency until the work has been dispatched.

At most four segments, 64 draw packets and 16,384 triangles share one
pass. The first segment keeps ownership of its attachments and original
completion token. Later segments append all their draw packets in order.
The combined pass checks shader and storage limits and the fragment job
budget again. Only the redundant internal color and depth reloads between
segments disappear.

The first intervening color draw can also keep its own queue entry and
original dependencies. Each later crossing rechecks that its target is
independent of the depth pass, that the same private planes and generation
remain bound, and that no new server wait or observable operation has
appeared. At most three such color draws share a pass. They retain their
order even where their scissor rectangles overlap. A read, sampling either
result, a target change, a flush or a failed admission dispatches the
retained work before continuing. Cancellation fails both completion tokens.

### Repeated clears and opaque overdraw

With diagnostics enabled, `G31_GL_FBO_HANDOFF=batch` keeps up to two
[open passes](../crates/core/src/gl/vertex/handoff/batch.rs) for local
framebuffers. A pass can resume only with the same render file,
reservation and generation of each plane, extent, pitch, offset and
depth/stencil attachment selection. Its write leases cover recording
through GPU completion. Sampling a rendered level, an explicit finish
or a conflicting attachment forces the older work to be submitted.
The first clear is the attachment load. Later clears expand to two
triangles each, in the recorded order. Color, depth and stencil
remain observable across intervening draws.

Admission requires room for at least two passes of the initial size.
Per target the limits are 64 draw packets, 128 triangles including
clears, 2 MiB of packet data and the [tile work limit](../crates/linux/src/triangle/batch/tiles.rs).
The bounds are independent of expected hidden pixels. Long fragment
programs, programmable blending, query draws, nonlocal reads and
indirect operations use the existing submission paths.

In batch mode the optional `G31_GL_RETAIN_PASSES=1` diagnostic separates
the number of open local targets from the two hardware submission
streams. The recorder checks the color and depth reservations of every
target, including aliases. It can retain up to 32 independent targets,
subject to the original combined limits of 4 MiB, 128 packets and 256
triangles. Extra targets count toward the byte limit. Every individual
pass also has to fit its own tile and storage budgets.

Each [stream](../crates/core/src/gl/vertex/handoff/batch/lane.rs)
reserves one permit. The next job in that stream starts only after the
preceding fence succeeds. All captured images and write leases survive
until the stream terminates. A later conflicting draw waits for a
multi-target stream in full. A failing stream cannot publish its
results or retry previously submitted work. The option does not remove
intermediate draws or clears.

With retention enabled, `G31_GL_CONTINUE_PASSES=1` allows a full local
target to start a new physical segment on the same stream. The new
segment needs a full clear and must independently pass the fresh batch
checks. The stream keeps one set of output write leases, one completion
deadline and one final publication. The previous segment cannot accept
new commands. A later segment can start only after all preceding work
on its stream has succeeded.

The recorder counts every segment against the 32-entry limit and the
aggregate recording budgets. Exhausting a global limit still drains the
recording. The adaptive estimates count per-target splits without
closing partly filled peers. They cannot relax actual admission checks.
Sampling, readback and other observation points keep their usual
ordering. Leave this diagnostic disabled for a whole-queue comparison.

### Shared tiler list for repeated full clears

Set `G31_GL_BAND_PASSES=1` together with the continuation and adaptive
corner diagnostics to try [joining a sealed stream](../crates/core/src/gl/vertex/handoff/batch/bands.rs).
All segments must have the same private target, including its depth
view. Only the initial clear stays in the framebuffer descriptor.
Each subsequent load clear becomes two triangles at the original boundary.
The recording limits include those triangles. All snapshots remain live
through the last fragment fence.

The [row proof](../crates/linux/src/triangle/batch/tiles/opaque/bands.rs)
counts the covered tiles separately for both vertical orientations,
including the final viewport flip. It uses the original one-tile margin
and retains diagonal equality. Every band must fit 524,288 work units.
One vertex/tiler job and two through five disjoint fragment jobs must
fit the existing single-target permit, with no more submissions than
the original segments. An incompatible numeric `G31_GL_TILE_ROWS` cap,
including a two-row cap on a 30-row framebuffer, keeps the segment path.
Leave the numeric cap unset in both arms when comparing automatic bands.

All bands share a single polygon list. The tiler must have room for
the whole list before the first fragment job runs. Only the joined
path reserves one 2 MiB heap granule per 32,768 triangle and tile
combinations, rounded up. It charges every expanded record against
the full 16×16 tile grid. For example, 46 records at 640×480 are
charged for 55,200 combinations. This is an experimental reservation
policy. Actual polygon list occupancy can differ. The graph checks the size
again from the final record count and relocated framebuffer extent.
The 64 MiB heap ceiling and existing cache budgets still apply.

The Linux backend rebuilds each complete fragment record at its final
address, verifies the UV and fragment push words, checks all buffer
references and reserves the entire chain before submission. The first
submission depends on no external work. A fragment job always depends
on its immediate predecessor. A failed submit cannot replay the stream
or publish partial results to the cache. The original tiled path for
unrelated long shaders keeps its own admission rules.

`G31_GL_FPK=1`, the default of release builds, selects a device view that
can enable [forward pixel kill](../crates/bifrost/src/raster/forward.rs)
on a single color target: the GPU drops a fragment that waits for its shader
once a later one is certain to cover it. The state of each draw decides, in
every pass, also where the pass keeps its old picture or contains clears.
Opaque replacements can both cover and be covered. Blended and masked draws,
stencil tests and shaders that discard can only be covered. Blend shaders,
shaders that write depth, queries, several targets and multisampling receive
no permission. A covered draw still stores its depth and stencil, which
the `hidden-*` [checks on a board](../tests/device/README.md) verify. The
final descriptor check enforces the selected permissions. Each draw remains
in the command stream regardless of this setting.

The packaged [EGL board example](../crates/egl/tests/board.c) checks
both GLES and desktop GL. Run it with `--submit` and diagnostics enabled
on a dedicated render node, once with handoff disabled and once in
each mode. It checks every pixel on two independent targets, then
binds a third framebuffer that reuses the first color image and the
second depth buffer. A final draw at an intermediate depth must pass
on one target and fail on the other. These checks cover visibility
after both an explicit finish and a readback without that finish.
The example also detaches each D24S8 aspect in turn and checks the
other aspect after reattachment. A second full clear followed by a
scissored draw tests sampling both halves without an intervening finish.

The same example alternates two 16×16 RGBA8 targets with independent
D24S8 attachments. Each target receives 62 triangles, a full clear,
62 triangles, another full clear and a scissored triangle. Including
the intervening clear pair, the first segment uses 126 triangles.
Adding the last visit would require 129. Two separate successors bring
the total to 254. Readback checks both halves on both targets. A second
round reverses target order and swaps the halves after an observation.
Run `--reference` on llvmpipe for the same window check without a render
node. For a device comparison use `--submit --windows`, `G31_DIAGNOSTIC=1`,
`G31_GL_FBO_HANDOFF=batch`, `G31_GL_RETAIN_PASSES=1` and the default
packed path. Compare the default with `G31_GL_CONTINUE_PASSES=1`.
The images verify observable results. Submission grouping requires a
separate trace.

## GL batch checks

Set `G31_DIAGNOSTIC=1` and `G31_GL_BATCH_POOL=1` before creating a GL
context to exercise the
[private scratch pool](../crates/linux/src/triangle/batch/pool.rs).
Each context can retain two complete sets of geometry, fragment, code
and tiler-heap buffers. Their combined page-rounded capacity and the CPU
copy of each executable are limited to 8 MiB. The switch is opt-in.
The pool only applies to direct single-sample, single-target packed
lists with no external vertex stream, query report, timing markers or
incoming dependency. Large mesh heaps retain their full allocation and
stay outside the pool when a set exceeds the limit.

With `G31_GL_BATCH_POOL=1` and `G31_GL_FBO_HANDOFF=batch`, the diagnostic
switch `G31_GL_CLEAR_POOL=1` extends this pool to eligible
[ordered color passes](../crates/linux/src/triangle/batch/pool/ordered.rs).
The pass must start and end with a draw. Intervening full clears keep
their position in the command stream. Masked or scissored clears, query
reports and unsupported state take the ordinary allocation path.

The two slots can hold different layouts. When a second submission of
one kind would evict the only slot of the other kind, the pool can
defer that eviction once. An isolated cold allocation following two
reused slots does not get this preference. Only the eviction order
changes. Checkout still checks the exact program, allocation sizes,
render file, exclusive ownership and successful retirement.

### Coverage of opaque ordered batches

The diagnostic `G31_GL_CLEAR_WORK=1` requires `G31_GL_FBO_HANDOFF=batch`
and `G31_GL_FPK=1`. Once the ordinary full-target estimate would split a
batch, a [coverage check](../crates/linux/src/triangle/batch/tiles/opaque.rs)
can admit another bounded pass. This does not depend on pool reuse.
The compiler must prove that the vertex stage emits the exact input XY
and constant Z=0, W=1. Coordinates must be in clip space with a contained
viewport. This path excludes derived positions, multidraw meshes,
discard, query side effects and partial replacements.

For a target of W by H tiles, an in-bounds triangle occupies at most
half the rectangle's area. Expand its footprint by two tiles on every
side to bound the number of intersected tiles, including edge rounding
and helper quads. The conservative count is the lesser of WH and
`ceil(WH / 2) + 4(W + H) + 16`. Each primitive, including both triangles
of every intervening clear, is charged separately at the original shader
cost. The 524,288 work-unit ceiling and long-shader limits stay fixed.
No assumed overdraw elimination is deducted.

Admission uses frozen draw inputs. Before submission the backend verifies
the final single-sample framebuffer, 16 × 16 tiles, job extents, program
and state, preload fields, positions, push words and both address graphs.
Unsupported inputs keep the ordinary split. A mismatched encoded pass
cannot be submitted. These units estimate fragment work, and must not be
reported as measured cycles, physical memory traffic or executed samples.

`G31_GL_CLIP_BUDGET=1` additionally clips the coverage estimate to the
framebuffer. It requires the ordered work check above. For an exact
full-size viewport on whole 16 × 16 tiles, the recorder tests all four
diagonal directions of the actual input triangle. In normalized window
coordinates, each support line bounds the triangle. Move the line outward
by `2/W + 2/H` for the existing margin and round the excluded area down.
Only the largest single excluded corner can be subtracted. The resulting
bound cannot exceed the earlier one. The backend recomputes it using
the verified draw records. Partial tiles, non-full viewports and clear
triangles keep their previous charges.

For example, at 640 × 480 a triangle along the full diagonal is charged
733 tiles instead of 896. A complete intervening clear still costs two
896-tile triangles. The [boundary tests](../crates/linux/src/triangle/batch/tiles/opaque/tests.rs)
exercise a one-ULP change that crosses the original work ceiling.

With adaptive scheduling enabled, `G31_GL_CORNER_BUDGET=1` can use
a [closed tile count](../crates/linux/src/triangle/batch/tiles/opaque/corners.rs)
when every triangle has three distinct exact viewport corners. Each
dimension must consist of at least three whole tiles. The viewport
must cover the target. Verified intermediate clear pairs must use
the built-in full-size geometry and the default viewport. The original
clipped total is accumulated alongside the discrete count. A later
non-corner triangle cancels the new estimate for the entire batch,
including earlier clears.

Reflect a right triangle until the interior satisfies
`xH + yW <= WH` in tile coordinates. A tile at integer origin (i,j)
can intersect the triangle with a full extra tile of guard on every
edge only if `(i-1)H + (j-1)W <= WH`. Count equality. This accounts
for the full extent of each closed tile and an additional tile for
snapping, helper invocations and sample placement. The vertex shader,
code cost, job references and the work ceiling are unchanged.

With `G31_GL_CLIP_BUDGET=1`, `G31_GL_ADAPT_BUDGET=1` compares the
ordinary and clipped capacities using the previous complete window of
similar passes. The optional corner bound adds a third candidate while
retaining both earlier choices. It [simulates each partition](../crates/core/src/gl/vertex/handoff/batch/burst.rs)
with the observed target order. When one fills, every nonempty slot
contributes to the predicted submission count. The first draw uses the
attachment load. Additional passes each pay for their separating clear.
The packet, memory and primitive limits apply to every estimate.

A cold window may try the clipped capacity. On a matching window the
least expansive bound with the fewest predicted submissions wins.
For example, a repeated ten-pass sequence split into 5+5 takes the
same number of submissions as 6+4. The scheduler keeps 5+5.
An external drain seals the observation. A capacity split continues it
only after the following append succeeds. Changes of cost, attachment
generation, aliases or an unexpected peer can discard the prediction.
The two common target identities are inline. With retained passes and
an additional corner capacity, more identities can be recorded if
all simulated groups could fill under the global recording limits.
The table never exceeds 32 entries and holds no command, BO or texture
references. A failed metadata reservation disables the prediction.
Prediction cannot postpone a flush or skip
the real admission and hardware-packet checks. The previous window
does not predict a workload change or guarantee a shorter frame.

With indexed lists and the pool enabled, `G31_GL_MESH_POOL=1` allows a
large indexed pass to retain only the private geometry, fragment and
executable buffers. A heap of 8 MiB or more is allocated at its full size
on every use and retired after the fragment fence. The retained resources
still share the original two slots and 8 MiB budget. A heap allocation
under memory pressure can evict the idle cache before a single retry.

Adding `G31_GL_MESH_HEAP_REUSE=1` to that configuration permits eligible
large heaps to stay with their retired slots. Each heap is limited to
48 MiB. The separate 96 MiB per-context allowance charges the complete
reservation, regardless of how many backing pages are resident. Both
job chains continue to reference their own heap. A matching allocation
must have no external owners or observers and its final fence must have
succeeded. New work resets the allocation cursors. Heaps above the
per-slot maximum remain transient.

With the pool enabled, `G31_GL_SPARSE_UPLOAD=1` skips CPU zeroing only
for private position and varying bytes completely written by the vertex
shader before any read. Every input is copied. Padding between instances
and at the ends of records is cleared using the current validated layout.
Small and heavily padded batches retain the full clear, as do ordered
clear passes. The same ownership and retirement checks apply.

Reuse requires a successful terminal fence, the original render file,
an exact size and code match and exclusive ownership of every buffer.
The executable stays immutable. Each new submission rewrites the job
and attachment records, clears stale vertex output, resets the tiler
cursors and validates the current address graph. Busy buffers never delay
a checkout. A miss uses the ordinary allocator. Shared GL objects do not share this cache.

Direct checks are the default. Setting `G31_GL_BATCH_CHECKS=threaded`
before creating a desktop GL or GLES context opts it into an experimental
[CPU worker](../crates/execution/src/batch.rs). The setting follows
the context across thread handoff. Shared GL objects and other users of
the same render file, including Vulkan queues, retain their own mode.
A requested worker that cannot start causes context creation to fail.

The worker verifies the final address graph of both job chains as one
unit. It receives only the owned mappings and edges. The caller can
upload private geometry, code and fragment data while the worker checks
addresses. Both checks must succeed before either job can be submitted.
The caller still checks buffer leases at submission. The GL owner resolves
the result in order. No completion callback or application pointer runs
on this worker.

[Large batches](../crates/linux/src/triangle/batch/verify.rs) with at
least 128 draw slots are eligible. Small batches, external vertex streams,
indirect patches and polygon source batches stay on the caller. One worker
per loaded driver shares one waiting slot across devices. On saturation
the caller keeps the original graph and performs both checks directly.
The last client drains and joins the worker. The independent timeline and
fence service remains available even with the waiting slot occupied.

Each distinct descriptor source range in a [chain](../crates/execution/src/chain.rs)
has a private traversal index. Both modes use one visited flag per source.
The checker still resolves each encoded target against the selected device,
generation and byte range before following it. Repeated references to the
same target must each carry a valid address. Overlapping source ranges
remain distinct even if their starting addresses coincide.

Run the [CPU comparison](../crates/linux/src/triangle/batch/tests/threaded.rs)
in isolation with the following command.

```console
cargo test --offline --locked --release -p g31-linux --lib triangle::batch::tests::threaded::batch_check_profile -- --ignored --exact --nocapture
```

The two arms alternate and include a host memory copy. Each emits raw
nanoseconds after four warmup pairs. The test forces both modes even
below 128 slots to allow review of the experimental cutoff. Host tests
have yet to show a consistent benefit. This switch covers address
verification only. Drawing, descriptor encoding, GPU waits and presentation
remain outside the worker. Target throughput and latency require board
measurements.

## Uniform buffer objects

The [GLSL front end](../crates/compiler/src/glsl/graphics/blocks.rs) keeps
the declared block layout separate from the words read by a shader. A
`std140` block can contain 32-bit scalars, vectors, matrices, arrays, and
named structures. Matrix storage can be row-major or column-major. Shared
layout uses the same offsets and retains its own linking rules. Reflection
includes unused members. An instance name is local to its shader. API
names use the block prefix for instanced blocks, and unqualified member
names for blocks without an instance.

[GL 3.3 section 2.11.4](https://registry.khronos.org/OpenGL/specs/gl/glspec33.core.pdf#page=74)
and [ES 3.2 section 7.6](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=123)
define the uniform interface. The [query code](../crates/core/src/gl/resources/uniform.rs)
enumerates ordinary uniforms, a sampler when present, and then block
members. Active indices are independent of locations. Only default-block
uniforms have writable locations. For a single array resource, `tint`
and `tint[0]` select the same entry. A nonzero element must have its own
enumerated resource to match. See [ES 3.2 section 7.3.1](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=102).
Some llvmpipe versions also return the array index for a nonzero element
of a single resource. The software arm records this difference. G31's
recording and board probes require the strict result.

A [successful link](../crates/core/src/gl/objects/blocks.rs) installs new
block assignments, initially zero or the language's explicit binding.
Contexts that still have an older executable installed retain that
generation. Indexed bindings are per context. The implementation has
36 desktop and 72 ES points, 16-byte offset alignment and a 16 KiB
maximum block. Vertex and fragment stages each allow 12 blocks. Other
stages currently have no block inputs of their own.

Recording takes a [single snapshot](../crates/core/src/gl/vertex/storage/uniform/fetch.rs)
of all used ranges in store identity order. Programs bind buffers that
are shorter than their block, because the size of a block is rounded up,
or none at all if the shader does not need the block in the end. What is
not there is zero. Static
member reads select only the required words. An array indexed at run
time contributes the selector and the requested lanes of each candidate.
Aliased words are fetched
once. The shared program, store and name locks are released before waiting
on GPU producers. Each requested byte comes from its last writer, using
the captured physical stream projection for transform feedback. The
deadline covers the whole draw. A failed read publishes no partial input.

One CPU-backed block of up to 16 live words with ordered destination
slots can use a stack snapshot. The source offsets may still be sparse.
A pending GPU producer, another block or a reordered destination selects
the general gather. Set `G31_GL_UBO_GATHER=general` before creating a
context to force this path for comparison. CI repeats the complete
packaged recording in both modes and compares the results.

The [linker](../crates/compiler/src/glsl/graphics/emit/inputs.rs) compacts
the live values after raster and capture programs have selected their
ordinary uniforms. The shader pair has up to 112 input words. Each stage
uses at most 64 hardware push words including built-ins and literals.
The vertex viewport and depth range alone occupy six. A single static
read near the end of a 16 KiB block uses one live word. When geometry
or tessellation expansion intervenes, the original vertex and fragment
programs use a common input layout. A GPU-written UBO can incur a
synchronous read of the selected values at draw time.

One array dimension may use an integer or unsigned integer selector
from a uniform block. The [v7 selection sequence](../crates/compiler/src/glsl/graphics/emit/inputs.rs)
tests the raw integer with CSEL and decrements a temporary with ISUB.
The CPU does not choose an element or compile a new shader for a different
selector. The eligible array length depends on the other live words,
registers and stage. In the [isolated fragment test](../crates/compiler/tests/graphics/dynamic.rs)
15 vec4 entries fit and 16 exceed the push limit. Larger logical blocks
are still available through static indexing. The
[general front end](#general-shaders) has none of these limits. It loads
members of structures, arrays with several indices and matrices from the
buffer, and arrays of blocks with a constant index. Packed blocks and blocks
declared in geometry, tessellation or compute shaders are not supported.

[The application fixture](../crates/egl/tests/uniforms.c) has an 80-byte
block with a matrix, shift, scale and color array, plus a default uniform.
Four draws change the program binding, replace a range with a base binding
and orphan the store. The three profiles run against the packaged core
without a device, then separately against two llvmpipe widths. Only the
latter arm reads software-rendered images. A [host-only clause test](../crates/core/src/gl/framebuffer/application/uniforms.rs)
also decodes the instructions and push words of the recorded draws and
checks all 256 fixture pixel centers. A second 48-byte block contains
two colors and an integer selector. The same fragment program must render
four adjacent stripes as the selector changes. The reference comparison
covers both scenes. Physical GPU execution and timings require independent
board evidence.

## Buffer textures

A [buffer texture](../crates/core/src/gl/texture/buffer.rs) keeps the
attached buffer object alive. Binding another buffer for editing leaves
the texture alone. Recreating a deleted name gives the application a
different object. A whole-buffer view follows storage replacements. An
ES range keeps its requested offset and size, so a draw must recheck the
current storage even after a successful size query. G31 uses 64-byte
range alignment and exposes at most 65,536 complete texels per view.

The fragment shader can use one buffer sampler and a single
`texelFetch` with a signed literal or a signed integer from a uniform
block. The sampler unit selects the view. Filtering and mip settings do
not apply. Floating-point samplers support the following inputs.

| Profiles | Components | Storage |
| --- | --- | --- |
| GL 3.1 compatibility, GL 3.3 core and ES 3.2 | R, RG, RGBA | 8-bit normalized or 16-bit and 32-bit floating point |
| Desktop GL | R, RG, RGBA | 16-bit normalized |
| ES 3.2 | RGB | 32-bit floating point |

[General shaders](#general-shaders) have such samplers in every stage, with any
index, and `imageBuffer` in compute shaders. In ES 3.1 `GL_EXT_texture_buffer`
brings them. The texture unit reads the buffer as a picture with a single row,
and a compute shader as memory. `glcheck texels-*` covers both.

The [integer path](../crates/compiler/src/glsl/graphics/buffer.rs)
uses `isamplerBuffer` for signed data and `usamplerBuffer` for unsigned
data. The desktop and ES profiles accept R, RG and RGBA with 8, 16
or 32 bits per channel. ES also accepts RGB32I and RGB32UI. The GL
binding, linked program and final job graph check the same class.
The buffer target has its own binding on every texture unit. A
mismatched sampler and view fail the draw before enqueue.

LD_CVT extends narrow values to 32 bits. A missing color component
reads as zero and missing alpha reads as integer one. The bounds mask
can still replace all four components with zero. Integer-to-float
conversion uses S32_TO_F32 or U32_TO_F32. An explicit constructor
works in all three profiles. Desktop GLSL allows an implicit conversion
to floating point on assignment. See [GLSL 1.40 §§4.1.10 and 5.8](https://registry.khronos.org/OpenGL/specs/gl/GLSLangSpec.1.40.pdf),
[GLSL 3.30 §4.1.10](https://registry.khronos.org/OpenGL/specs/gl/GLSLangSpec.3.30.pdf#page=31)
and [ESSL 3.20 §4.1](https://registry.khronos.org/OpenGL/specs/es/3.2/GLSL_ES_Specification_3.20.pdf#page=32).
[The integer application](../crates/egl/tests/integers.c) exercises literal
coordinates, indexed uniform blocks and a flat vertex attribute.
The tests check both the declared sampler type and the retrieved
values, including the high bit of a 32-bit component.

For integer buffer samplers, local scalars and vectors preserve the
raw 32-bit lanes through addition, subtraction, multiplication, bitwise
AND, OR, XOR and shifts. A decimal integer or a constant expression
must supply each shift count in the range 0 through 31. A signed
left operand uses arithmetic right shift. An unsigned left operand
uses logical right shift. The expression tree records the conversion
point separately, so two large integers can cancel before any loss of
precision. The [word tests](../crates/compiler/tests/texel_buffer/integers.rs)
also split each R32UI value into four bytes before converting to color.
The application updates two neighboring words in three writes of three,
two and three bytes. The middle update crosses their boundary.

This path supports a single fetch and floating-point color outputs.
It does not yet implement arbitrary control flow, integer attachment
exports, or dynamic shift counts.

The [recorder](../crates/core/src/gl/texture/buffer/capture.rs) freezes the
complete visible slice. It can reuse a live CPU snapshot of the same
format and bytes. Pending GPU writes may require readback. The recorder
waits outside the storage lock and uses the last writer of each byte.
Mapped, empty, detached and truncated sources currently fail the draw.
A texture range that ends in a partial texel excludes the partial texel.

[Upload](../crates/linux/src/triangle/raster/texels.rs) places the frozen
bytes and a 40-byte fragment attribute table in separate allocations.
Both are charged to the texture budget through retirement. The shader
uses the pushed texel count to select a bounded index. On v7 the
fragment instruction pair selects the primary attribute table with
`DTSEL_IMM.attribute_1` and forwards the index through T to
`LEA_ATTR_IMM.auto`. The following `LD_CVT.v4` loads the texel. The
submission check validates this exact pair and both scoreboard waits.
An out-of-range coordinate reads from the
start of the valid view and returns zero. [Both job chains](../crates/linux/src/triangle/texel.rs)
retain the table and the exact data interval. The batch validator checks
the descriptor bytes, ownership, renderer state and relocations.

The [application test](../crates/egl/tests/texels.c) draws ten rows using
two instances per call, replaces storage, reuses a deleted buffer name
and changes the selector. A second fragment program only queries
`textureSize`. Before the single readback it draws four more rows for
A, B, resized B and A again. The red bytes must be 3, 9, 5 and 3 even
after A grows to 13 texels and both stores are deleted. The last two
rows must retain the clear. CI records both texture-size paths in
both UBO modes without a device. Its separate llvmpipe checks use two
vector widths and cannot supply hardware evidence.

For board readback, run the packaged selector fixture with `--board`
for desktop core and GLES, and `--compat-board` for desktop compatibility.
Supply the explicit render node in both cases. Run each with
`G31_GL_TEXEL_EXTENT` unset and again with `G31_GL_TEXEL_EXTENT=full`.
Only the board modes report the requested path after pixel comparison.
The [batch test](../crates/linux/src/triangle/batch/tests/texels.rs)
decodes the chained fragment jobs. A separate [indexed application](../crates/egl/tests/flat.c)
uses different positions per instance.

The fragment shader can also cast `textureSize(src)` to float, either
directly or through an integer local. The size and the fetch share a
single count. If the shader only queries size, the recorder validates the bound
view and captures the number of complete texels. It skips producer
waits, copying, GPU upload and the attribute descriptor. A job with
an extent must have no physical texture references. To compare CPU
capture and residency with the full path, set
`G31_GL_TEXEL_EXTENT=full` before linking. The program and its variants
then retain the full view even though the instructions still issue
no texel load. Vertex texture fetches, arbitrary index expressions and
combinations with other samplers still require separate work.

## Indexed instances and flat integer inputs

Direct GL draws can use `float(gl_InstanceID)` in a vertex expression.
[Primitive assembly](../crates/core/src/gl/vertex/polygon.rs) derives
the instance ordinal and primitive number from the original draw.
An index restart discards the unfinished primitive. Job slicing leaves
the ordinal intact, and a new draw starts again at zero. Each vertex
job that needs the ordinal receives it as an integer. The shader converts
it to a float with S32_TO_F32. Vulkan draw parameters use their own
slots.

For a buffer texture lookup, a direct triangle draw can pass one signed
integer attribute through a flat varying. The attribute has its own
logical location. [The VAO reader](../crates/core/src/gl/vertex/vao/integer.rs)
uses the original bytes, sign extends narrow signed values and keeps
all 32 bits of an int. A float conversion could select a different texel
for values outside the exact integer range of a float. Position and
integer data interleaved in a single buffer use one pinned read.

Each raster job covers one assembled primitive. When the only consumer
of the flat varying is the texel index, the linker can forward the
provoking vertex's attribute word directly to the fragment push bank.
This path also accepts an instance offset with a nonnegative signed
decimal stride. [The compiler](../crates/compiler/src/glsl/graphics/integer.rs)
keeps the stride, input and instance ordinal separate. The fragment
program computes the final index before checking the view's bounds.
It uses the same integer bits for the first and last provoking vertex
conventions. Triangle lists, strips and fans preserve the selected
vertex when their positions rotate for rasterization.

An active instance or flat integer input is limited to the implemented
direct paths. Capture through transform feedback or generated geometry,
polygon expansion and external indirect streams have separate data
requirements. The linker and draw checks reject unsupported combinations.
Compatibility display lists save integer constants at compile time.
Instanced draws during list compilation raise INVALID_OPERATION.

## Sampling and pixel transfers

For unsigned byte uploads, GLES accepts matching `GL_ALPHA`,
`GL_LUMINANCE` and `GL_LUMINANCE_ALPHA` base formats. The
[unpacker](../crates/core/src/gl/texture/upload.rs) respects the source
row width and alignment. The sample channels are (0,0,0,A), (L,L,L,1)
and (L,L,L,A), respectively. This includes transparency in grayscale
font atlases. These formats cannot serve as render targets. A copy from a
framebuffer takes L from red and A from alpha.

The [texture implementation](../crates/core/src/gl/texture.rs) keeps
object names in a share group. Each context selects its own active unit,
textures and sampler bindings. A draw captures the selected mip levels,
filter, wrap, LOD range, border color and desktop bias. Two sampler views
can share one pixel allocation while earlier draws retain their immutable
descriptors. The sampler object never overrides texture base and maximum
levels. The legacy path resolves texture names during list replay and
retains the unpacked image data from compilation.

For direct triangles the [fragment compiler](../crates/compiler/src/glsl/graphics/lookups.rs)
supports up to four independent 2D lookups across two active samplers.
Coordinates can use different expressions of the same interpolated UV.
The draw retains both bindings, including when they alias the same image.
Dependent reads and two-sampler polygon expansion are unsupported.
The [sampler tests](../crates/compiler/tests/graphics/samples.rs)
cover inactive bindings, swizzles and values kept across successive reads.
With enough free registers the compiler saves the interpolated coordinates
in r14 and r15 across independent texture messages. If other live values
need these slots the compiler reverts to per-lookup interpolation. Both
paths keep lookup order and implicit derivatives. Linux checks each
immutable mip span once and records the same dependency on both GPU
chains, including both samplers when present.

Before submitting geometry the [Linux batch](../crates/linux/src/triangle/batch.rs)
reserves one shared read per distinct external sampled plane. Fragment
jobs keep those reservations even after the application stops waiting.
If the fence result is unknown, the [retirement queue](../crates/linux/src/submit.rs)
waits for proof that the job has stopped before releasing the storage.
Cached descriptors hold no read lock. Internal pass loads use their own
ordering and attachment reservations to avoid reacquiring a writer's
image as an external sampler.

An R8 or RG8 base contributes zero for each missing color component.
Formats without alpha supply one. The same rule applies to the captured
border, leaving the shared sampler's query values unchanged. The texture
unit chooses between the filters for magnification and minification by the
LOD that the limits of the sampler leave. These limits end at the last level,
because a filter would take the time for two behind it, but at 1/256 at least.
Otherwise a texture with one level would always be magnified.

The sampler has [the words of the border](../crates/bifrost/src/texture/format.rs)
in the form of the texels: whole numbers for textures of integers, and floats for
all others, limited to what the format can have. So a border with infinite
numbers stays one in a texture of floats. `GL_TEXTURE_SRGB_DECODE_EXT` chooses
between two descriptors of the same texels.

Both linear and tiled sampling use the v7 renderer's Shader contains
barrier bit for implicit LOD. It enables helper lanes so the GPU can
compute derivatives when a 2×2 pixel group straddles a primitive edge.
The [encoder and verifier](../crates/bifrost/src/raster/forward.rs) check
this independently of the forward pixel kill permissions. A plain clear
or buffer fetch does not request these lanes. The explicit depth/stencil
restore shader uses them for its 2D stencil sample.

The packed restore with explicit UV coordinates preloads the two views of
D24S8 at level zero. The RGBA8 view delivers stencil in r3 and the Z24X8
view delivers depth in r4. Both messages complete before conversion of
the stencil byte and the usual late depth/stencil export. The two texture
headers have matching nearest samplers and point to the same 16-byte
surface entry at offset 128. A depth-only preload binds the second header
as texture zero. The explicit two-view shader still uses sampler zero for
both lookups.

[16 × 16 U-interleaved uploads](../crates/linux/src/triangle/raster/utiled.rs)
serve normalized textures with a complete chain of levels from zero on, and
single levels of at least 32 × 32 texels. `G31_GL_UTILED=0` turns them off.
Every selected level must still be the original private host snapshot.
Materialized external images, rendered planes, partial chains and samplers
with a border retain their ordinary paths. Recording captures the selection
and retains the original CPU mip data for later reads and updates.
A cached sampler view may only reuse the same generation, file, encoding
and texel ordering.

Host memory has four bytes for each texel, whatever the format is. The upload
looks at the colors and takes the smallest form that has room for all of them:
one channel for gray, or for one color with an alpha value such as the glyphs
of a font, 16 bits for RGB565, RGBA4 and RGB5_A1, two channels for gray with
alpha, and 32 bits otherwise. The swizzle of the descriptor puts the channels
in their places. The GPU then reads a half or a quarter as much, and the
picture stays the same. Textures in sRGB always have 32 bits.

Loading a texture is work for the CPU alone, and memory is what it waits for
most. The [conversions](../crates/core/src/gl/texture/convert.rs) have a loop of
their own for each layout, which the compiler turns into vector instructions.
The upload goes through the rows of host memory in their order and writes
sixteen of them at once, also in order. Tile by tile it would take four times
as long, because each row of a tile lies in another page. Host memory that a
level fills completely is not cleared before.

The GPU upload reserves the page-rounded bytes of the descriptor and all
padded mip levels against the shared texture budget. Rebinding a sampler
keeps that source alive and charges the new descriptor separately.
Each physical row spans sixteen logical rows, including when the last
level contains only one texel. Both job graphs retain every padded level.
The [CPU decoder](../crates/linux/src/triangle/raster/utiled/tests.rs)
checks the inverse tile mapping and the unused edge bytes independently.
The shader, sampler parameters, job budget and number of lookups are
unchanged.

Normalized 2D uploads cover R8, RG8, RGB8, RGBA8, SRGB8 and SRGB8_ALPHA8.
The sRGB descriptor requests hardware decoding. Generated mip colors are
averaged in linear light with independent alpha. A read from an uploaded
texture through a user framebuffer keeps its data and mip chain intact.
For a rendered base, regenerating or assembling a chain can require a
synchronized CPU copy of the source rows. Its allocation counts against
the texture storage budget.

Pack and unpack buffers interpret the client argument as a byte offset.
The [readback path](../crates/abi/src/pixel.rs) checks row skips, alignment,
clipping and the final active byte before writing. It stages all source
rows so that a failed transfer cannot publish a partial result. EGL and
GLX negotiate `G31_GL_PIXEL_TRANSFER` before using the appended synchronous
GL callback. The private C check injects a second-row failure against a
real core pack buffer.

The [sampler application](../crates/egl/tests/sampler.c) compares
desktop GL 3.3 Core and GLES 3.2 behavior on llvmpipe. It checks guarded
framebuffer reads, mapped and undersized buffers, mip selection, sampler
replacement, border channel defaults, forced filter selection on a
one-level black and white image, sRGB decoding and alpha. A 96×80
two-triangle draw selects mip 1 by implicit derivatives. The test
checks every pixel, including the 48 quads that cross the diagonal,
and reports errors on and off that edge separately. Core tests use the
application's shader sources to check linking and recording without a render file.
Hardware filtering and render-to-texture results still need a board.
The GL fragment path supports up to two sampled 2D inputs and 8-bit
framebuffer color readback. sRGB texture uploads do not
enable rendering to sRGB attachments. Attachment queries inspect user
framebuffers and reject unsupported default framebuffer queries.

### Smaller levels

A texture that the program has loaded gets its levels when a draw needs it. The [GPU
makes them](../crates/linux/src/triangle/batch/direct/levels.rs) if the sides are
powers of two and there are at least 128 × 128 texels. Each level is a fragment job.
Its tiles start with a picture of the level in front of it, half as large, with a
linear filter that looks between four texels. This takes no vertices and no tiler,
and all levels go to the kernel together. The texels in the memory of the program
[come into being](../crates/core/src/gl/texture/stored.rs) only when somebody looks
at them. Smaller textures, and those with other sides, get averages from the CPU.
Textures whose texels have 16 bits keep that size on the GPU, if the program has
loaded them as `GL_UNSIGNED_SHORT_5_6_5` or `GL_UNSIGNED_SHORT_5_5_5_1`. The checks
`levels-*` of `glcheck` compare all levels with averages, for twelve formats.

Where a pass has drawn the first level, `glGenerateMipmap` first submits that pass,
because the level gets its image on the GPU only then. All levels are in one buffer
afterwards. A [compute shader](../crates/bifrost/src/mip.rs) averages four texels of
one level for each of the next one, in one submission for all levels. It has no
exact sRGB curve, but an area of a single color keeps it, so that the levels do not
become brighter one after the other. Where a level is an odd number of texels wide
or high, or has half floats, the CPU averages what each texel covers. The checks
`drawnmipmap-*` of `glcheck` compare all levels in all formats.

### Textures that stay the same

Where a large picture is shown smaller than it is and has no mipmaps, each pixel
needs texels from another place, and the speed is that of the main memory. So a
texture with 32 bits for each texel, a single level and at least 128 × 128 texels
gets a [compressed copy](../crates/core/src/compress.rs) (AFBC) when passes have
read it for 100 ms without a change. In Vulkan this is after
[four passes](vulkan.md#images-on-the-boards).

A thread of its own sees to that, since the kernel takes some milliseconds for new
memory. The GPU writes the copy in [a pass](../crates/linux/src/triangle/raster/compress.rs).
The headers of the blocks then tell how much of the texels is left. If it is more
than 60%, the texture stays in tiles, which are faster for noise. Otherwise later
passes read the copy, and the memory of the tiles is given back. The next change of
the texture starts again with tiles.

`glcheck settled-` and `vkcheck settled-` show textures of both kinds for a while on
a board, and then change a part or all of them.

### Changing a part of a texture

A draw keeps the texels that it was recorded with. A texture whose texels lie
in host memory is therefore copied as a whole when it changes while a draw still
needs them, and uploaded again. For a cache of glyphs with 1024 × 1024 texels
that would take longer than a frame, so the
[upload path](../crates/core/src/gl/texture/upload.rs) does it in other ways if
the texture has at least 64 KiB there:

* If all draws are done, only the tiles with new texels are written, in host
  memory and in that of the GPU. Before that, the context forgets the samples
  that it keeps for the next draws. If the GPU is still at work on a texture of
  1 MiB or more, the context waits for it once in a while.
* If draws that are recorded need the old texels, or if the context had to wait
  a moment ago, a draw moves the texture to memory that later changes can be
  drawn into. This is for a texture without mipmaps, in a format of 8 bits per
  channel or RGB565.

A smaller texture moves there with its second change after a draw. A texture
that is filled piece by piece before its first draw stays in host memory and
gets the tiled layout.

While draws or passes in flight still read the texture, the new texels are
drawn into it, in a pass of their own. The recorded pass of the framebuffer
[stands aside](../crates/core/src/gl/vertex.rs) for that and goes on with the
next draw. If it has sampled the texture, or draws to it, it is submitted
first. The pass of a window cannot be split. In that case, and for formats that
cannot be drawn to, the texture gets new storage with a copy of its texels.

Passes in flight also hold levels that have been replaced since. An allocation
that exceeds the texture budget waits for these passes and is tried again.
To delete a texture does not wait for them, unless a framebuffer that is bound
has it as an attachment.

### Textures of several images

The sides of a cube map, the layers of an array and the slices of a volume are
[2D textures of their own](../crates/core/src/gl/texture/layers.rs) that no
name refers to. Uploads, copies, passes and mipmaps work with one of them as
with any other texture. An array has up to 256 layers. Arrays and cube maps can
have block formats and depths, volumes cannot. They all have mipmaps, also those
that `glGenerateMipmap` makes.

A draw needs all images in one descriptor. It takes the levels from the base
level on, checks that they belong together, and
[puts them into one allocation](../crates/linux/src/triangle/raster/images.rs)
behind the descriptor. The texture keeps this until one of its images changes.
The images and the texture share the number that counts these changes, so that
an upload does not need to know which texture it belongs to. Another sampler
only gets descriptors of its own. Arrays and cube maps with eight bits per
channel are stored in tiles and in the smallest form that has room for all
colors, as 2D textures are.

The [descriptor](../crates/bifrost/src/texture/layers.rs) says whether the
images are pictures, the sides of a cube or slices of a volume. It names a table
with 16 bytes for each surface: all levels of the first image, then those of the
next one. All slices of a level of a volume are one surface. A shader finds the
side of a cube and the position on it with
[ordinary arithmetic](../crates/compiler/src/glsl/graphics/general/textures.rs).
The number of the side takes the place of the upper three bits of the first
coordinate. Filters go on across the edges of a cube. The position has to stay
between 0 and 1: the texture unit never answers for some places that rounding
brings just below 0 at an edge, and the GPU then hangs until the kernel ends the
pass.

A pass leaves its picture in the memory of the image that it has drawn to. The
first draw that samples the texture after that waits for the pass and reads the
image back. If this happens again, all images of the texture move into
[one piece of GPU memory](../crates/core/src/gl/texture/image/texels.rs), as rows
of texels. From then on passes draw there, `glCopyTexSubImage3D` copies there, and
lookups read it there. Nothing is copied or waited for on the CPU, and the
descriptor of the texture stays the same. A texture that a shader has used
[as an image](#images-of-a-dispatch) is in such a piece of memory from the start.
Depths still come back over the CPU.

`GL_TEXTURE_BASE_LEVEL` and `GL_TEXTURE_MAX_LEVEL` belong to the texture, but a
framebuffer looks at a single image. So the images get the two limits as well.

### Textures of integers

All integer formats of OpenGL ES 3.1 are textures, and all except those with
three channels are color targets as well. A
[table](../crates/core/src/gl/texture/integers.rs) says what each of them holds,
in which form a program uploads it, and which format the hardware has for it. A
level keeps the texels as they are uploaded. The texture unit has no formats with
three channels of 8 or 16 bits, so these get a fourth one, which is one.

The type of the sampler decides whether a shader gets floats, signed or unsigned
integers, and a lookup [says so](../crates/compiler/src/glsl/graphics/lookups.rs)
to the texture unit. If the texture does not have what the sampler wants, or a
filter would have to mix its texels, the texture counts as incomplete: the shader
finds zeros and an alpha of one.

A tile holds the texels of such a target as they are in memory, like those of
half floats. The [raw formats](../crates/bifrost/src/raster.rs) name the registers
that the blend unit reads, with floats or integers. A number that is too large or
too small for the target becomes the nearest one that fits. Blending has no effect
on integers, and a draw with a color mask runs a blend program. A pass with such a
target always takes the path for several targets, because the shaders of the other
one know only colors. If the pass has to keep what is there, a
[program for the kind of numbers](../crates/linux/src/triangle/pass.rs) brings it
back into the tiles.

Copies and blits convert between the integer formats of one kind, and
`glCopyImageSubData` keeps the bits. `glReadPixels` reads four integers of 32 bits
or the texels as they are. The checks `intimage-*` of `glcheck` compare uploads,
lookups, draws, clears, copies and blits in all formats with a model on the CPU.

### Textures of floats

All float formats of OpenGL ES 3.1 are textures. A
[table](../crates/core/src/gl/texture/floats.rs) says what each of them holds and
converts single texels. A level keeps the texels as they are uploaded, except that
three half floats get a fourth one, because the texture unit has no format with
three. RGB9_E5 is a texture as well. The texture unit filters all of them, so the
driver offers `GL_OES_texture_float_linear`.

R16F, RGB16F, R11F_G11F_B10F and the formats with one, two or four floats of 32 bits
are targets with [raw tiles](#textures-of-integers), as integers are. A texel of
RGB16F has room for an alpha that reads as one. RG16F and RGBA16F have formats of
their own. A program returns half floats by default, which would lose bits of a
target with floats of 32 bits. A draw into one therefore uses the variant of its
program that has 32 bits in its registers, the same as for blend programs. Blending
works in all of these formats.

The formats with one, two or four signed bytes for numbers from −1 to 1, such as
RGBA8_SNORM, are treated like floats: the same table converts them, and
`GL_EXT_render_snorm` makes them targets with raw tiles. The program that
[blends](#tile-blending) limits colors and the constant to these
numbers first. It does not limit the factors, just as Mesa: one minus a color of −1
is two.

`glReadPixels` returns floats of 32 or 16 bits with all four channels, or the texels
as they are. Signed bytes come back as such. The checks `floats-*` of `glcheck`
compare every bit of what programs upload, draw, clear, copy, blend and read with a
model on the CPU, and `signed-*` do so for signed bytes, with all pairs of blend
factors.

### Depths

Textures and renderbuffers have [depths in one of three forms](../crates/core/src/gl/texture/depths.rs),
the same in the memory of the CPU and in that of the GPU. Most formats become words
with 24 bits of depth and the stencil in the upper byte, also those with 16 bits.
`GL_DEPTH_COMPONENT32F` keeps the floats of the application, which uploads limit to
the range from zero to one. `GL_DEPTH32F_STENCIL8` has a second word behind each
float for the stencil. A comparison reads both as floats with one or two channels.

Passes with floats as depths go the way of passes with several targets, which
is the only one that knows them. They are not compressed. No shader can write a
whole stencil, so where a pass has to go on with the stencil beside floats, it
[draws nine times](../crates/linux/src/triangle/pass/depths.rs) before the first
command: once for the depth, with a stencil of zero, and once for each bit. Blits
move the words as integers.

The checks `float-depth-*` of `glcheck` use depths that 24 bits cannot tell from each
other. They cover textures, arrays, cube maps and renderbuffers, with one sample and
with four, blits and comparisons. `depth-upload-*` cover uploads of all formats
from memory and from a buffer.

### The stencil of a texture

A texture with both depth and stencil gives its shaders the depth, or the stencil
with `GL_DEPTH_STENCIL_TEXTURE_MODE`. For
[lookups in the stencil](../crates/core/src/gl/texture/stencil.rs) the GPU reads a
packed word as four bytes, or a float and its stencil as two integers. The channels
that the application has chosen are taken from the one with the stencil. The levels
stay where they are, also those that passes have drawn and that are compressed. The sampler has to be one for
unsigned integers. The checks `stencil-lookup-*` of `glcheck` cover textures with
levels, arrays and cube maps, from uploads and from passes.

### Framebuffer copies to textures

The [copy path](../crates/core/src/gl/framebuffer/blit/copy.rs) resolves
`GL_READ_FRAMEBUFFER` and its selected color attachment. Binding another
draw FBO does not redirect the source. The EGL read surface and GLX
read drawable use top-down storage. FBOs and destination texture levels
use lower-left coordinates. Copies clip only the source intersection
and keep the corresponding destination offset. Pixel store settings,
pack and unpack buffers, the viewport and the scissor do not take part.

[GL 3.3 section 3.8.4](https://registry.khronos.org/OpenGL/specs/gl/glspec33.core.pdf#page=168)
and [ES 3.2 section 8.6](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=191)
have separate conversion rules. Copies go into all formats of normalized colors
and floats except RGB9_E5. In ES, a new level needs the kind of numbers that the
framebuffer has, and one of a sized format its component sizes, too. Desktop GL can
also define SRGB8 and SRGB8_ALPHA8 from a linear source. Both profiles can update
those existing sRGB levels. Stored bytes are preserved through the copy. Sampling
a resulting sRGB level decodes RGB once and leaves alpha unchanged. A
multisampled read FBO requires an explicit resolve first. Compressed and depth
copies are outside this path. A side of a cube map, a layer of an array and a
slice of a volume are 2D textures of their own and take the same path.

[Integers](#textures-of-integers) and colors cannot be mixed. CopyTexImage2D
needs an integer format of the same kind, signed or not, whose components are as
large as those of the framebuffer. CopyTexSubImage2D keeps the destination format
and stores the nearest number that it has. A pass does the copy, except into
formats that no pass can draw to. The CPU converts the texels of those. A copy
with its own destination level attached for reading has undefined application
behavior under [ES 3.2 section 8.6.1](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=195).
Tests check that this driver isolates the prior generation in that case.

A [texture generation](../crates/core/src/gl/texture/copy.rs) pins one
absolute mip level. If both images are host-backed, a private replacement
gets the exact selected rows. For normalized copies from a
rendered image or default surface, the GPU blit uses nearest sampling. Partial copies first preserve
the destination's untouched pixels. The new level becomes visible after
the final fence and an identity check. An imported subimage updates the
existing sibling storage. GPU-backed levels charge the padded row pitch
and rounded page allocation until the last driver reference retires.
[Host uploads](../crates/linux/src/memory/rows.rs) use one image lease
and cache synchronization interval for all rows in a rectangle.

The core negotiates two independent table tails after the original
56-byte framebuffer prefix. `GL_COPY_TEX` provides the immediate operation.
`GL_COPY_LIST` additionally enables [compatibility list playback](../crates/core/src/gl/legacy/replay.rs).
Compiled copies store the command arguments. During replay the core releases
its state lock at the copy instruction, asks the current vendor to supply
the read surface, and checks that the original owner is still current
before moving to the next instruction. Neither the callback nor the surface
is stored in a list. Compiling a list does not acquire a read surface.
As specified for [GL 3.1 with ARB_compatibility](https://registry.khronos.org/OpenGL/specs/gl/glspec31undep.pdf#page=440),
copy argument errors are reported on each execution. A compile-and-execute
list also reports them during its initial execution.

[The packaged probe](../crates/egl/tests/copy.c) checks 21 images of
16 × 16 pixels in each profile using distinct read and draw bindings,
mutable and immutable levels, undersized PBOs, errors and channel rules.
The GLES integer cases check 16 format and command combinations, including
six clamped pixels and ten errors with unchanged destinations. They read
180 words across all cases. The software reference runs twice, with the
two llvmpipe vector widths.
Only an explicit board run can test G31 execution and actual display memory.

### Framebuffer blits

`glBlitFramebuffer` accepts every color format that can be rendered to, as
its source and as its target. Components that the source lacks read as zero,
alpha as one. OpenGL ES decodes an sRGB source and encodes for an sRGB
target. OpenGL copies the stored bytes, because the driver does not have
`GL_FRAMEBUFFER_SRGB`.

A color blit from one single-sample image to another is
[recorded as a draw](../crates/core/src/gl/framebuffer/blit.rs) in the pass of
its target, and the application does not wait for the GPU. The source is a
texture or a renderbuffer of this process, the target also the window. The
vendor describes the window with every blit. When the core cannot record one,
it declines before anything has happened. The vendor then finishes the pass of
the window and asks again.

Blits of depth or stencil, to several targets, of multisampled images and of
images from other processes are direct copies, which wait. So are blits whose
source is the window.

### Copies between images

`glCopyImageSubData` copies [between all kinds of images](../crates/core/src/gl/framebuffer/blit/images.rs):
2D textures, layers, sides, slices and renderbuffers. It keeps the bits, also
between two formats whose texels have the same size. A block of a compressed
format counts as one texel of 8 or 16 bytes, so that a program can write blocks as
integers and copy them into a compressed texture.

If both images can be color targets or have depths, a pass copies them. Copies
between RGBA8 textures are draws like blits, and the application does not wait. All
others are done by the CPU, which takes and gives
[the texels as a program would](../crates/core/src/gl/texture/given.rs). A
renderbuffer is only within reach of the GPU, so another image stands between. The
checks `image-copy-*` of `glcheck` copy between all kinds in several formats.

## Compressed 2D textures

The [GL level store](../crates/core/src/gl/texture/blocks.rs) retains
the exact input blocks through display-list playback, sampler changes
and device-specific materialization. GLES accepts the ten ETC2/EAC formats
and 14 ASTC LDR footprints in both linear and sRGB encodings, and as
extensions S3TC, RGTC and, if the GPU has it, BPTC. Desktop core and
compatibility contexts accept the four signed and unsigned RGTC formats.

Each mip is a full rectangle of blocks, rounded up separately in X and Y.
A subimage must start on a block boundary and may end on a partial block
only at the corresponding level edge. Compressed client and PBO transfers
use the exact encoded byte count. A captured draw retains its old blocks
when a later upload changes the texture. Textures with mismatched block
formats cannot form a complete mip chain. A compressed image cannot be a
color attachment.

The [render-node probe](../tools/probe/src/formats.rs) reports the raw
texture feature words and per-format native support for sampling, filtering,
rendering and storage. The [Linux upload path](../crates/linux/src/triangle/raster/upload.rs)
checks the requested usage on the selected device. V7 compressed
descriptors use linear block rows, 64-byte pitch alignment and explicit
ASTC footprint tags. Validation checks each mip against the retained
allocation after removing those address tags. The unit reads texels in
groups of four rows. Behind blocks with five, six or ten rows of texels a
group can reach the row of blocks after the last one, so allocations of such
textures end with one more row. Without memory there the GPU stops with a
page fault.

On devices missing the required native sampling capability, the
[Rust decoder](../crates/blocks/src/lib.rs) prepares a temporary level
chain from the original bytes. EAC and RGTC expand to one or two
16-bit normalized channels with the original signedness. Linear ASTC
uses RGBA16F. ETC2 and sRGB ASTC use RGBA8. The sampler performs the
sRGB transfer. The 96 MiB share-group texture budget includes the original
blocks, temporary expanded levels and page-rounded GPU storage. New
sampler views share the texel allocation. A submission retains its storage
charge even after a client timeout and cache eviction.

Desktop `glGetCompressedTexImage` returns the stored blocks. Ordinary
RGTC readback instead decodes at most four rows at once and preserves
negative values for signed and floating destinations. For ordinary byte
uploads to RGTC and generated mip levels the driver uses a lossy
[RGTC encoder](../crates/blocks/src/encode.rs). It recompresses only
affected blocks on an update. GLES callers supply their compressed mip
levels explicitly.

The [public workload](../crates/egl/tests/blocks.c) checks sampled
pixels through GLVND, PBO offsets, malformed transfers, edge updates and
mips. It uses desktop-only compressed readback on core and compatibility
contexts. The [ASTC regression](../crates/blocks/tests/astc_reference.rs)
uses synthetic inputs and reference hashes. The
[ETC2/EAC and RGTC checks](../crates/blocks/tests/etc_reference.rs)
compare individual texels with stored CPU reference values. Device
capabilities, real G31 filtering, memory pressure and sampling rates still
need physical-board validation.

## Fragment discard and late depth tests

The graphics parser supports a [single identifier](../crates/compiler/src/glsl/graphics/directives.rs)
as the replacement in an object-like GLSL macro. It applies definitions
in source order within each stage. Nested replacements, function macros
and conflicting redefinitions remain unsupported.

The GL dither enable starts on in every context. It follows compatibility
display list execution. Current normalized render targets retain the full
eight bits of each stored tile channel. Enabling dithering therefore leaves
their quantization unchanged.

The GLSL and GLSL ES [fragment reader](../crates/compiler/src/glsl/graphics/discard.rs)
accepts unconditional discard, and a top-level `if` whose body contains
one discard, with or without braces. It accepts scalar float comparisons
(`<`, `<=`, `>`, `>=`, `==`, `!=`), boolean literals, grouped comparisons
joined by `||`, and multiple discard statements. A local float or vector
initialized from a texture lookup can supply both a comparison and a
color export. This subset does not implement arbitrary branches, conjunctions,
assignment to a local after initialization or user-written fragment depth.
See [GLSL 3.30 §6.4](https://registry.khronos.org/OpenGL/specs/gl/GLSLangSpec.3.30.pdf#page=73)
and [ESSL 3.20 §6.4](https://registry.khronos.org/OpenGL/specs/es/3.2/GLSL_ES_Specification_3.20.pdf#page=130).

The [emitter](../crates/compiler/src/glsl/graphics/emit.rs) marks both sides
of every comparison live. It emits each FP32 discard before alpha testing
and before any blend call. Swapping the operands handles greater-than and
greater-or-equal. One coverage decision applies to all fragment outputs.
A program that uses discard with no assigned colors terminates with an
opaque alpha test and no blend message. It still participates in depth
and stencil testing. Polygon expansion removes its own clip comparisons
while retaining user discard.

The [raster state](../crates/bifrost/src/raster.rs) marks coverage changes
and forces late depth and stencil processing for fragment discard. With
[forward pixel kill](../crates/bifrost/src/raster/forward.rs) the test runs
before the shader if the draw stores neither depth nor stencil. Otherwise it
stays late: an early test would wait for the late store of every earlier
fragment of its pixel, and terrain with cut-outs ran at 0.64 of its speed on
a G31. The submission checks compare the recorded properties with the linked
variant, including after indirect argument patching. Clear and attachment
restoration jobs retain their own coverage and depth rules.

### Comparing direct and staged texels

For a single unmodified texture output at location zero and a comparison
of scalar leaves, the compiler can keep the sample in the four color
registers until blend. The [threshold sample](../crates/egl/tests/discard.c)
uses six instruction clauses on this path and fifteen when staging the
sample. To force the latter, set `G31_GL_DISCARD=staged` before creating
the context used for linking. That choice stays with the linked executable,
including its lazily compiled clip and broadcast variants. Computed
operands, multiple color targets, dual-source colors and buffer textures
retain the staging path. Clause counts alone do not establish a speedup.

An independent path handles a single color output where each sampled
component multiplies a corresponding FP32 uniform. The emitter keeps
the texture result in the color registers and reads the uniform words
directly. Discard, reordered components, extra outputs, buffer textures
and SPIR-V inputs keep the general path. Use `G31_GL_TINT=staged` before
context creation to compare both paths with identical shader text.

The [instruction tests](../crates/compiler/tests/graphics/discard.rs)
check neighboring floats, signed zero, NaN, live uniforms and block inputs,
point coordinates, clipping and preserved alpha. The software probe runs
GL 3.3 core and GLES 3.2 at two llvmpipe vector widths. Each profile and
width runs 39 scenes with 351 visibility queries and 49,920 RGBA8 pixel
checks. Separate draws distinguish preserved and modified D24S8 values.
This fixture runs only on the software reference. A board still needs
independent coverage, early/late test and render-target checks.

## Sample queries

Desktop GL counts passing samples through `GL_SAMPLES_PASSED`. GL 3.3
core and ES 3.2 also support `GL_ANY_SAMPLES_PASSED`. ES accepts its
conservative variant and uses the exact Boolean result. The
[object table](../crates/core/src/gl/vertex/query/occlusion.rs) belongs to
one context. Each begin creates a fresh counter generation. Cleared,
deleted or reused names cannot redirect earlier draws. A full clear
preserves previous queried draws even when it overwrites all their pixels.

The [Linux report](../crates/linux/src/triangle/occlusion.rs) is allocated
on demand and reused across pass splits and attachment changes. Reports
[share buffers](../crates/linux/src/triangle/occlusion/places.rs), because the
kernel takes longer to make a buffer than the GPU for the draws of most
queries. Each has lines of the GPU's cache to itself. The CPU clears it before
its first job, reads it after the fence of its last one, and never waits for
the jobs of its neighbors. Only the fragment job of a pass names these buffers,
so that the vertices of the next pass can run beside it. The
[hardware layout](../crates/bifrost/src/occlusion.rs) spans every core slot
up to the highest present core, including holes. Each slot holds a
little-endian 64-bit sample count. Only application draw descriptors name
the report. Clear, copy, expansion, attachment restore and helper jobs
do not increment it. Failed submissions and invalid reads remain errors.

When the vendor and core negotiate `G31_GL_OCCLUSION`, a result request
can flush the current framebuffer. Polling availability checks dependencies
without a GPU wait. A [deferred stream](../crates/core/src/gl/vertex/stream.rs)
pins the recorded packets and attachment leases while the existing
[completion service](../crates/linux/src/submit/streams.rs) advances
ready batches. Each step reserves room for up to six jobs for a single
target or 27 for multiple targets. A later step retains the exact
predecessor fence. The ordinary blocking path drains the same
in-flight pass before using its destination again.

The [comparison](../crates/egl/tests/occlusion.c) covers a full clear over
a queried draw, empty draws, sample masks, depth, stencil, discard, query
reuse and an interval spanning three targets. The host runs llvmpipe at
two vector widths for GL 3.3 core, GL compatibility and ES 3.2. CPU tests
also exercise queue saturation, polling, loss and malformed reports.
Physical counter values, cache visibility, progress under load and timing
still need independent validation on a board.

## Multisample framebuffers

Renderbuffers and textures have a storage mode with four samples for all
colors that can be drawn to and for all formats of depths and stencils. A
positive minimum of up to four selects four samples. Ordinary storage reports
zero. Color and depth/stencil sample counts must agree. A draw captures its
sample mask and coverage settings. Masked clears and fullscreen restoration use
their own state. Normalized colors with fewer than four bytes are stored as
RGBA8. Integers and floats of all sizes keep the texels of their format, and a
resolve draws them with a
[program of its own](../crates/core/src/gl/framebuffer/blit/transfer.rs): it
averages floats and takes the first sample of integers.

For passes a [texture with samples](../crates/core/src/gl/texture/samples.rs) is
a renderbuffer that belongs to the texture. For a shader the planes of its
samples are the
[layers of an array](../crates/linux/src/triangle/raster/samples.rs), and the
last argument of `texelFetch` says which one.

The [four-sample pass](../crates/linux/src/triangle/pass/msaa.rs) stores
four separate planes at a spacing of pitch times height. To resume a pass,
the GPU snapshots each retained attachment and redraws one masked sample
at a time. The [GL blit path](../crates/core/src/gl/framebuffer/blit.rs)
can resolve the full color image to another allocation. The
[four-plane shader](../crates/linux/src/triangle/pass/msaa/average.rs)
uses a single fullscreen triangle and four integer texel fetches per
pixel. It averages all RGBA channels, of sRGB colors the decoded ones, and
leaves the original planes available for another blit or draw. The source read and destination
write leases remain held through completion. The native four-sample
writeback path is the fallback and the control for the
[board comparison](../crates/linux/src/triangle/pass/msaa/average/tests.rs).
A full GLES color resolve from a private renderbuffer into an idle private
RGBA8 texture can start the destination draw list. Its first draw averages
all four stored planes. A later color draw can share the same pass, and the
source remains available for another resolve. The layer views retain the
original storage, with their byte ranges checked before recording. In the
default paired handoff mode the pass detaches like any other FBO pass: it
takes the four-sample producer's leases and waits on its fence in the
fragment job. A fully cleared private four-sample pass (single RGBA8
renderbuffer, reset or absent depth, unshared context) also detaches. It
takes the reader's leases back and waits on that reader's fence in its own
fragment job, so a later renderbuffer write cannot race the samplers. If
the leases cannot be chained, the queue drains first. Every fence is
resolved before submission. Other modes finish the resolve pass
synchronously on a target switch. Shared contexts, pending server waits,
multiple destinations, and clipped or scaled rectangles use the ordinary
paths.

A scissored resolve uses a private single-sample image, then writes only the surviving
rectangle. Depth and stencil copies preserve the other channels of the
packed storage. A depth or stencil reduction selects sample zero. EGL and
GLX pin the default surfaces for the duration of each blit.

The [PASS-03 application](../crates/egl/tests/msaa.c) starts each of 22
coverage cases with a full clear so the release driver can pack the draws.
It checks all 16 complementary mask pairs, both coverage endpoints with
and without inversion, and both alpha-to-coverage endpoints. State changes
before the resolve must leave earlier draws intact. The next pass resolves
a sloped edge and a masked patch, continues drawing with retained depth
and stencil, and resolves to a second texture with a protected border. It
checks that the first result is unchanged and samples the results in
order with blending. The software reference and host descriptor checks
cannot establish correct hardware sample positions, coverage, depth
restoration or throughput. Per-sample shading remains unsupported.

### Framebuffers without images

An application can give a framebuffer
[a size](../crates/core/src/gl/framebuffer/defaults.rs) instead of images, for
draws that count samples or write to buffers. Such a pass draws to an image of
the driver that nobody sees, like a pass with nothing but depth.

## Multiple color outputs

The diagnostic GL and GLES paths can route up to eight `vec4` fragment
outputs to equal-sized RGBA8 render targets. A framebuffer owns its read
selector and the mapping from shader locations to attachments. Desktop
GL allows a permutation. ES requires a matching location or `GL_NONE`.
Recorded [draws and clears](../crates/core/src/gl/vertex.rs) retain their
component masks. Changing a permutation flushes the previous mapping
before installing the next one. Readback uses only the selected image.
A color blit broadcasts to all enabled draw images.

The [compiler](../crates/compiler/src/glsl/graphics/emit.rs) emits one
alpha test and a sequence of blend operations for the active outputs.
The [Linux pass](../crates/linux/src/triangle/mrt.rs) submits each
application triangle once, even for sparse outputs. Colors have independent
stores and blend state. The pass shares one depth/stencil attachment and
holds every destination until the last fence. A pass with no color writes
uses a temporary plane for the tiler. GL 3.3 checks for missing selected
read and draw attachments. The ES path discards writes to unbound slots.
Two simultaneous destinations sharing a write lease are unsupported.

The tile memory holds 4 KiB of colors for each tile, so that more than 16
bytes for a pixel make the [tiles](../crates/bifrost/src/tile.rs) smaller than
the 16×16 blocks of compressed images and depths. A pass loads and stores such
a block once for each tile in it. Its descriptor tells the GPU to do that in
order, or else a tile reads a block that its neighbor is just storing. The
checks `keptcolors-*` of `glcheck` look for that.

The [PIPE-17 application](../crates/egl/tests/mrt.c) compares all eight
images after masked writes, a stencil increment, sparse draws and a
scissored broadcast. It also tests four-sample resolves, desktop
alpha-to-one and indexed ES blend factors. Host tests compile the same
shader strings and inspect captured commands. The llvmpipe run checks
the application's pixel expectations independently. Native writeback,
sample restoration and stencil behavior still need board readback.

## Passes with depths only

A pass for a shadow map has no color image, in OpenGL and in Vulkan. The tiles
need a place for a color nevertheless. Its buffer is
[a range of addresses](../crates/linux/src/memory.rs) without any memory
(`MemoryKind::Unseen`), and the [frame](../crates/bifrost/src/frame.rs) does not
store it (`leave_out_colors`). So it does not matter what was there before, and
the pass takes the same ways as one that clears its color.

A draw that stores no color goes [without its fragment
shader](../crates/bifrost/src/raster.rs) (`leave_out_shader`), unless the shader
can discard fragments or writes their depth. The GPU starts threads for a shader
even if it does nothing. That holds for such draws in all passes.

If the pass keeps what it has, a draw brings the old depths into the tiles. For an
image without a stencil that takes one lookup instead of two, and only the tiles
inside of the viewports and scissors of the draws are loaded and stored. The
checks `shadow-pass-*` of `glcheck` and `pass-shadow-*` of `vkcheck` look at all
of this.

## Small changes of large images

A pass that keeps what its images have brings it into the tiles first and stores it
again afterwards. Programs that copy from the screen, draw and copy again do that
for a whole screen each time, and change a small part of it. The GPU only has to go
through the tiles that the draws can reach. Viewports and scissors say little about
that in most programs, so the CPU computes where the vertices go.

The linker keeps the [part of the vertex shader](../crates/compiler/src/glsl/graphics/emit/general/positions.rs)
that makes `gl_Position`, with the same operations as the tests have for whole
shaders. For draws with up to 16 vertices the CPU reads these back from the
[buffers](../crates/linux/src/triangle/batch/packed/general.rs) and runs it. It does
not look at vertices that a job writes, and not at shaders with lookups, loops or
more than 96 operations for the position. Then the pass takes all tiles. The checks
`keptplace-*` of `glcheck` and `vkcheck` draw rectangles whose place comes to the
shader in different ways.

## Tile blending

The [GL state](../crates/core/src/gl/raster/indexed.rs) captures the
RGB and alpha equations, factors, constant and write mask for each draw.
The desktop path also supports the 16 logical operations on RGBA8.
The common replace, alpha and additive combinations use fixed-function
descriptors. Other combinations use a [Bifrost blend program](../crates/bifrost/src/isa/blend.rs)
that reads the current sample with `LD_TILE`, preserves masked channels
and writes through an immediate opaque `BLEND` descriptor. Both convert as the
[format of the target](../crates/bifrost/src/raster.rs) says: the equations get
linear colors, also for sRGB, and the logical operations get the bits of the
tile, eight for each channel or ten and two for alpha. A four-sample
draw with a programmable blend and multisampling enabled requests
sample-frequency execution and the sample ID preload.

The blend unit has one constant for all targets and takes it from the
descriptor of target 0, also if nothing is drawn there. A target that needs
another one gets a program. Targets without alpha read one in its place: the
[state of a draw](../crates/core/src/gl/raster.rs) knows which these are and
replaces the factors before it chooses the equation.

The blend unit can store half floats, but it cannot blend them or leave some of
their channels as they are. All draws into RG16F and RGBA16F except those that
replace whole colors use a blend program, and so do clears with a color mask. The
same holds for [targets with integers](#textures-of-integers), which never blend.
Nothing limits the colors, the blend constant and the result to the range from
zero to one there, and logical operations have no effect. The state of a draw
knows these targets as well, because the fragment
program also has to return its color in registers of 32 bits then. In the same
pass other targets use the blend unit as usual. The checks `floatmix-*` of
`glcheck` compare random draws and clears with a model on the CPU.

Desktop GLSL 3.30 can assign two vectors to location zero through explicit
indices or `glBindFragDataLocationIndexed`. Both feed one blend operation.
The limit for secondary sources is one draw buffer. Ordinary draws can
still use eight. The [linker](../crates/linux/src/triangle/batch/blends.rs)
shares identical blend programs within a batch while keeping each caller's
return address. It places the fragment and blend programs in one executable
buffer and checks both job graphs, including the prefetch range. The last
call returns to address zero.

The [blend application](../crates/egl/tests/blend.c) exercises one and four
samples, logic operations, separate arithmetic, indexed ES state and both
forms of desktop dual-source binding. The [instruction tests](../crates/bifrost/tests/blend_isa.rs)
decode and evaluate emitted clauses independently on the host. Neither the
host model nor a successful llvmpipe run qualifies the GPU. Real tile data,
rounding and coverage need device checks.

## Clear colors

A clear color keeps the 32 bits of each channel until the format of the target
is known. [`Color::of`](../crates/bifrost/src/frame.rs) then chooses the nearest
color that the target can hold, because the framebuffer descriptor takes the
bits of the tile and nothing converts them: an sRGB target needs encoded bytes,
RGB565 and RGB10_A2 their own numbers of bits, and half floats have no limits.
Clears between the draws of a pass are draws and get the same numbers as the
constants of their shader. `glClearBufferiv` and `glClearBufferuiv` bring the same
32 bits as integers. The checks `clearcolor-*` of `glcheck` and
`exactclear-*` of `vkcheck` compare every way to clear with the exact color.

## Advanced ES blending

The ES 3.2 diagnostic path implements the eleven separable and four HSL
equations in [§15.1.5.3](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=407).
The linked fragment shader retains its `blend_support_*` declarations.
Enabling an advanced equation requires a matching declaration or
`blend_support_all_equations`. Draw validation checks the selected buffers
before filtering unattached images or masked components. Only output zero
can be active. Separate RGB and alpha equation commands reject advanced modes.

The [tile program](../crates/bifrost/src/isa/blend/advanced.rs) computes
the intersection in premultiplied coordinates. It then adds the portions
covered only by the source or destination. HSL modes retain all three
input channels until the output mask can be applied. XR24 and XB24 use
an implicit destination alpha of one. Each batch seeds that channel to
one and each restore, draw or clear preserves it.

`glBlendBarrier` records a position between complete operations. A clear
can be the first operation, and a full load clear can precede position
zero. Duplicate positions are coalesced. The
[MRT stream](../crates/linux/src/triangle/mrt/stream.rs) ends the current
batch at that position, waits for its fence before restoring all live
samples, and keeps destination leases until the final fence. A trailing
barrier never creates an extra batch. The implementation makes no claim
of coherent blending across overlapping draws without a barrier.

The [public application](../crates/egl/tests/advanced.c) checks
premultiplied color pairs, transparent endpoints, an untouched column,
a second overlapping blend and a pbuffer with zero alpha bits. Its
llvmpipe reference uses double-precision straight colors. Separate
[host tests](../crates/bifrost/tests/advanced.rs) decode the generated
Bifrost clauses, including per-sample selection. Neither checks Mali
rounding in silicon or the cost of splitting a frame on the target.

## Transform feedback and primitive queries

The [linker](../crates/compiler/src/glsl/graphics/emit/feedback.rs) retains
selected vertex results even if the fragment shader does not consume them.
It builds a vertex program that exports the requested float vectors in
binding order. `gl_Position` is captured in homogeneous clip coordinates
before division, viewport conversion or clipping. Desktop GL can link a
vertex-only capture program. A non-separable ES program includes a fragment
stage even when rasterizer discard skips fragment execution.

The [GL recorder](../crates/core/src/gl/vertex/feedback.rs) expands strips,
fans, loops and instances into complete primitives. Indexed restarts split
the stream before adding the base vertex. The shortest bound range limits
every output. Once a primitive no longer fits, none of its vertices are
written. The [two counters](../crates/core/src/gl/vertex/query.rs) distinguish
primitives generated and primitives successfully captured. They saturate
at 32 bits and exclude driver-generated clears, restores and blits.
ES objects retain their append cursor and executable while paused.
Pause, resume and named feedback objects are unavailable on desktop 3.3
without the corresponding extension.

Without geometry or tessellation stages the [native path](../crates/linux/src/feedback.rs) issues linked JS1
vertex jobs for up to 196,608 expanded vertices per call. One fence covers
all streams. Private output buffers remain pinned until GPU completion.
Mapping or reading the affected GL range waits for preceding writes and
preserves untouched bytes. With rasterization enabled the current
side-effect-free vertex stage runs a capture variant and a raster variant
from the same attribute snapshot. The draw is counted once. Geometry
programs use a separate single-execution path described below.
Point, line and triangle capture also work with rasterization enabled.

Programs of the general linker have a
[form of the vertex shader](../crates/compiler/src/glsl/graphics/emit/general/capture.rs)
for transform feedback alone. It stores the words that the application has asked
for and nothing for the tiler. [Vertex jobs](../crates/linux/src/triangle/batch/direct/capture.rs)
run it on arrays that stay in their buffers, with every uniform, texture and
instance that a draw can have. A draw itself is the same with and without
feedback. Each capture writes to [memory](../crates/linux/src/spares.rs) that
nothing reads any more, so that earlier draws still read the old bytes. A later
draw whose vertices all come from the last capture reads them there, and the
kernel puts the two jobs in order. The CPU copies them only when the application
maps or changes the buffer, and it collects the inputs of a capture only if the
GPU does not know their format or if they are in more than six places. Points, lines and triangles without
indices can be captured this way, which are all that ES allows without a geometry
stage. The checks `capture-*` of `glcheck` compare every word.

The [public program](../crates/egl/tests/feedback.c) checks interleaved and
four-stream layouts, indexed restart, instancing, short ranges, ES object
switches and simultaneous triangle rendering. A separate
[host decoder](../crates/compiler/tests/feedback_application.rs) evaluates
its emitted instructions against the corresponding v7 job descriptors and
compares the complete guarded byte arrays. llvmpipe validates the public
workload independently. GPU writeback, fence timing and board performance
remain unqualified.

## Desktop timer queries

The [Core 3.3 timer implementation](../crates/core/src/gl/vertex/query/clock.rs)
shares the primitive-query object namespace. It accepts
`glQueryCounter(id, GL_TIMESTAMP)`, plus
`glBeginQuery` and `glEndQuery` for `GL_TIME_ELAPSED`. The compatibility
and ES paths do not gain these desktop timer commands.

The [EGL](../crates/egl/src/gl.rs) and
[GLX](../crates/glx/src/context.rs) entry points finish preceding
framebuffer and feedback work at each ordered timer boundary. Starting an
interval waits for the first marker. The end marker or a timestamp query
can remain pending. Reading availability polls that marker without waiting.
A result request, a new timing boundary or `glFinish` retires it. Deleting
the name cannot attach a late result to another object. This first
implementation serializes timer boundaries and keeps at most one pending
result per context.

`glGetInteger64v(GL_TIMESTAMP)` instead samples the GL server clock without
waiting for framebuffer completion. The [Linux marker](../crates/linux/src/timing/marker.rs)
retains the low 56 system-counter bits for desktop conversion and the
existing 36-bit API for Vulkan. The driver checks the frequency and uses
wide arithmetic for nanoseconds. Host clocks bound an interval and detect
suspend or a discontinuity. They never supply the GPU result. Without a
qualified clock the diagnostic implementation reports zero counter bits
and integer zero. The [timer query rules](https://registry.khronos.org/OpenGL/extensions/ARB/ARB_timer_query.txt)
also require a nonzero width of at least 30 and saturation for narrow
integer result getters.

The [feedback test](../crates/egl/tests/feedback.c) alternates two busy
frames and an empty frame. It checks all four integer getter widths,
availability, object reuse, deletion and readback of the clear or draw.
The software vendor only validates the workload. Frequency stability and
actual cross-slot completion around long fragments need board evidence.

## Points, lines and flat interpolation

GL and GLES expand strips, loops and fans at primitive boundaries. Native
[v7 descriptors](../crates/bifrost/src/raster/primitive.rs) carry the actual
primitive type and one, two or three vertex invocations. A record has room
for three vertices. Fetch and feedback counts exclude unused entries. Lines
use the line width and ignore face culling. Desktop GL selects fixed or
shader point size with `GL_PROGRAM_POINT_SIZE`. ES uses the shader value.
The tiler receives the point size as R16F. Feedback retains the original
f32 value of `gl_PointSize` even in fixed-size mode.

The [GL state](../crates/core/src/gl/raster/primitive.rs) keeps requested
sizes for queries. The point range is 1 to 4,094 and the line range is
1 to 4,095. The point limit fits the tiler's half-float stream. The fragment
shader reads `gl_PointCoord` with a dedicated varying load. The raster
descriptor accounts for the point sprite origin and destination orientation.
The depth-bias path applies slope and constant offsets to filled polygons.

For a flat varying, the hardware selects the provoking vertex. In desktop
first-vertex mode the [recorder](../crates/core/src/gl/vertex/vao.rs)
cyclically rotates the raster copy of alternating strip triangles and
every fan triangle after feedback capture. Restart and instance boundaries
reset the sequence. The [application](../crates/egl/tests/primitives.c)
checks pixels, feedback components, counts, masks, point size, flat color
and D24 depth tests. The llvmpipe reference also accepts its observed
cyclic rotation of first-vertex triangle feedback. The G31 test checks
the original order.

Device checks remain necessary for edge coverage and depth precision.
The strict Vulkan path accepts triangle lists only.

## Range-restricted indexed draws

The [GL and GLES dispatch](../crates/core/src/gl/vertex.rs) routes
`glDrawRangeElements` and the supported base-vertex forms through the
ordinary indexed path. The supplied interval applies to the unsigned
elements before adding a signed base. The element buffer pointer is a
byte offset. Restart detection also uses the original element. A reversed
interval is invalid even for an empty draw. Empty and incomplete primitives
still validate array and element-buffer mapping state without consuming
index or attribute data. The 3.1 compatibility path records range draws
in display lists and rejects the newer base-vertex command.

The [range tests](../crates/core/src/gl/framebuffer/application/ranges.rs)
exercise byte, halfword and word indices, signed displacement, restart
and integer wrap. The [feedback workload](../crates/egl/tests/feedback.c)
checks both primitive counts and the order of all six captured vertices
across two range draws.

### Desktop multi-draw

The [multi-draw path](../crates/core/src/gl/vertex/multi.rs) captures
parallel parameter tables while the client still owns them. It checks
counts, index-buffer spans and primitive state before emitting the first
active row. Empty rows preserve the ordinals of later offsets and bases.
Each active row resets primitive assembly. The compatibility context
supports arrays and ordinary indexed draws, including display lists.
The signed base-vertex form is limited to the desktop Core profile.
[Direct dispatch tests](../crates/core/src/gl/framebuffer/application/multi.rs)
exercise malformed later rows, mapped buffers and restart boundaries.
The GL reference checks six primitives and all 18 feedback vertices.

## Clipped polygon boundaries

Desktop GL accepts `glPolygonMode` for both faces together. Compatibility
contexts also support distinct front and back modes, immediate and array
edge flags, and display lists. Two different modes produce complementary
culling passes per source triangle. The [recorder](../crates/core/src/gl/vertex/polygon.rs)
suppresses diagonals introduced by splitting quads or convex polygons.
Primitive IDs follow the source sequence across restart boundaries and
reset at each instance. The fragment compiler currently accepts the
explicit conversion `float(gl_PrimitiveID)`.

The application captures feedback before clipping. A private vertex job
evaluates the supported side-effect-free vertex program and stores clip
coordinates, up to two varyings, point size and user distances. A second
[GPU job](../crates/linux/src/triangle/polygon.rs) clips the triangle in
homogeneous coordinates. The [kernel](../crates/compiler/src/polygon.rs)
assigns one lane to each original edge, each of six canonical planes and
each enabled user plane. Each surviving segment yields a line or its
starting point. Inactive slots are placed beyond the far plane. Flat data
comes from the original provoking vertex even if it was clipped away.
The kernel computes face culling and depth slope before expansion and
applies the line or point offset once. Raster jobs fetch the generated
vertices directly from the fenced buffer.

Slices contain up to 4 MiB of raw and expanded vertices each. A queue
reserves up to 64 MiB of page-rounded output and allows at most 16
expansions in flight before waiting. The 32 MiB host queue budget includes
all slice records and the largest transient vertex array.

The [public GL test](../crates/egl/tests/polygon.c) checks clipped edges,
points, shared edges, culling, primitive IDs, depth, query counts and
guarded feedback bytes. In reference mode the test logs when llvmpipe
omits an entire edge introduced by a canonical plane. Partial omissions
and missing user-plane edges fail. The board path requires every edge.
The [decoded program tests](../crates/compiler/tests/boundary.rs) also
require the correct endpoints and direction on all six canonical planes
for both windings.
An [independent double-precision clipper](../crates/compiler/tests/polygon_oracle.rs)
checks the decoded v7 instructions. Device execution, sample coverage
and precision remain unverified.

## Geometry shaders

The diagnostic [GS compiler](../crates/compiler/src/glsl/geometry.rs)
accepts a subset of GLSL 330 core and ES 320. A position-only vertex
stream feeds a geometry stage with point, line or triangle input. It
can emit points, line strips or triangle strips with one vec4 varying.
There are up to 64 emitted vertices per invocation and up to 32 invocations
per source primitive on ES. Constant-bound loops, branches, early return,
`EmitVertex` and `EndPrimitive` work within the compiler's expansion budget.
The GS can use the input primitive ID and invocation index. Each instance
restarts input IDs. A single ES uint SSBO at binding zero may be incremented
unconditionally at the start of main. The counter starts with the bound
word and is updated by the GS itself, including for zero-output invocations.

The [pipeline](../crates/compiler/src/geometry.rs) orders the following
[JS1 submissions](../crates/linux/src/triangle/geometry.rs).

1. The application VS exports homogeneous positions. The GS executes
   once per input primitive and invocation and owns a fixed output segment.
   It assembles complete primitives in strip order. Each record retains
   clip position, varying, point size and primitive ID.
2. A four-word summary counts emitted vertices, complete primitives,
   list vertices and invocations. An inclusive prefix scan with doubling
   lookback reads and writes summaries only. Two private buffers alternate.
3. Each destination vertex locates the first prefix greater than its
   ordinal. The gather handles runs of empty segments and never reads
   past a declared allocation. The final summary produces a GPU-resident
   `DrawArraysIndirectCommand` and four unsigned counters.
4. A [count consumer](../crates/linux/src/triangle/batch/indirect.rs)
   reads this command on the GPU in groups of 64 potential primitives.
   Active entries retain their viewport and depth transforms. Inactive
   entries receive an out-of-range depth. Job pointers and fetch ranges
   stay immutable. This reserves raster jobs for the worst case, so
   sparse draws still pay for inactive slots.

The CPU never picks the raster workload from a count readback. An active
primitive query or feedback append can synchronously read the 32-byte
summary after its fence. [Feedback views](../crates/core/src/gl/vertex/storage/geometry.rs)
project the requested fields on first CPU access and retain a shared
reservation for the packed buffer. Only complete output primitives fit
the shortest binding. A draw is limited to 65,535 invocation segments,
exact 24-bit word indices and the context's 64 MiB expansion budget.
The program cache retains up to 16 sets of immutable internal kernels.

The [GL and ES workload](../crates/egl/tests/geometry.c) checks pixels,
variable output, empty draws, strip breaks, counters and guarded feedback.
The [offline tests](../crates/compiler/src/geometry/tests.rs) execute
the generated instructions, including padded lanes and non-power-of-two
grids. Board validation of atomics, memory visibility and raster coverage
is pending. Adjacency, layered output, reading the GS
primitive ID in the fragment stage, non-fill GS triangle rasterization
and general application-supplied indirect commands remain unsupported.

## ES tessellation

The diagnostic GLES 3.2 path supports `GL_PATCHES`, `glPatchParameteri`
and a subset of GLSL ES 320 control and evaluation shaders. Patch size
belongs to the current context and starts at three vertices. The
[assembler](../crates/core/src/gl/vertex/vao.rs) removes incomplete input
patches at every restart before repeating the ordered list for each instance.
The control shader selects its own output size. Both sizes are in 1..32.
The [linked program](../crates/core/src/gl/objects/patches.rs) reuses
immutable compiled programs for up to four input patch sizes.

Each control invocation writes a position. Invocation zero supplies the
four outer and two inner levels. The [GPU generator](../crates/compiler/src/tessellation/domain.rs)
subdivides triangles into concentric rings, quads into a grid with
independently subdivided borders, and isolines into horizontal strips. It
also supports point mode, both windings, equal spacing and fractional
odd or even spacing. Nonpositive or NaN levels discard the patch when
they affect a required outer edge. The maximum generation level is 64.
Coordinates on a shared edge use the same half-edge evaluated in either
direction and reflected about its midpoint. The perpendicular distances
of triangular rings use the same binary grid to keep thin triangles
from changing winding through independent rounding.

The [pipeline](../crates/compiler/src/tessellation.rs) sizes output from a
conservative bound on the control expressions. Unknown levels reserve
the maximum. Each physical lane produces at most one complete point,
line or triangle. The evaluation shader runs on its parameter coordinates
and can read the original patch levels and control points. It has no
storage side effects in this implementation. Its invocation count can
differ from the unique vertex count. An optional GS uses an extra prefix
scan to assign consecutive IDs to live input primitives per instance.
A single uint SSBO increment can be enabled in the control or geometry
stage. Padding contributes zero to the counter. The last internal summary
word records physical segment capacity for validation, independently of
application-visible counts.

The [GL recorder](../crates/core/src/gl/vertex/geometry.rs) plans all
batches before user side effects. It normally groups up to 4,096 slots
at once. Larger individual patches stay intact. With a GS, whole instances
stay together so the prefix scan sees the complete ID sequence. The
65,535-segment dispatch limit and the context memory and raster budgets
still apply. The recorder rejects draws outside those bounds. It checks
all feedback ranges against the atomic word before the first submission.
The context retains up to two outstanding final generation fences across
draws and drains them at finish, including discard-only draws.

The [public workload](../crates/egl/tests/tessellation.c) checks adjacent
patches at different levels, seams, winding, clipping, instancing, XFB,
queries and atomic counts. It includes a 66-instance draw that crosses a
batch boundary. The tested llvmpipe build forwards patch IDs to the GS.
Only reference mode permits that exact sequence and still checks the
rest of the output. G31 requires consecutive generated primitive IDs.
The [independent tests](../crates/compiler/tests/tessellation_oracle.rs)
check the decoded v7 topology and reverse shared edges bit for bit.
The end-to-end diagnostic still requires a board to verify raster coverage,
physical memory visibility and performance.

The shader subset currently uses position-only patch inputs, a single
final vec4 varying and bounded expressions. Evaluation-stage storage
writes, arbitrary control barriers, multiple SSBOs and general user patch
interfaces remain unsupported. There is no Vulkan tessellation claim.

## GLES compute

A compute shader goes to the [general compiler](#general-shaders) first. It
takes storage blocks, shared variables, images, atomic counters and functions,
barriers, textures and uniform blocks, with any control flow. What it refuses can
still have one of a
[few forms](#compute-shaders-of-a-few-forms).

### General compute shaders

Expressions of the graph have no order, but accesses to memory that other
threads see do. A list of these
[acts](../crates/compiler/src/glsl/graphics/general/acts.rs) stands beside the
graph, in the order of the source code. The
[instructions](../crates/compiler/src/glsl/graphics/emit/general/acts.rs) keep
the order of all changes. A load waits until somebody needs its value, but at
most until the next change. Changes that only some threads make are in a block
that the others jump over, together with everything that nobody else needs.

The driver puts the address and the size of each buffer into words of the
uniforms. An access never leaves its buffer: an offset beyond the end becomes the
last one with enough bytes behind it. A block without a buffer has 16 bytes of
zeros. An index into the memory of a workgroup is limited to its array.

- Buffers and the memory of a workgroup have the same messages for loads, stores
  and exchanges, with one bit that tells them apart. The other atomic operations
  take a global address only. `SEG_ADD` makes one for the memory of a workgroup.
  It has to be in both halves of its tuple, or the job ends with
  `INSTR_INVALID_ENC`.
- An access waits for an earlier one if one of the two is a change and both are
  in the same kind of memory. The first one behind a memory barrier waits for
  all. `barrier()` also waits for all messages and has the slot 7.
- The hardware fills registers from r55 on with the numbers of a thread. The
  [job](../crates/bifrost/src/draw.rs) of a dispatch has six numbers for the
  grid, which need 32 bits together at most.

- An [atomic counter](../crates/compiler/src/glsl/graphics/general/counters.rs)
  is a word of a buffer. Each of the eight binding points for them has an address
  and a size among the uniforms, as storage blocks have. The checks
  `compute-counters*` of `glcheck` look at that.

| At most | |
| --- | ---: |
| threads of a workgroup | 128 |
| threads along each axis | 128, 128, 64 |
| workgroups along each axis | 65,535 |
| bytes that a workgroup shares | 32,768 |
| storage blocks | 16 |
| buffers with counters, and counters | 8, 1,024 |
| accesses in a shader, with those in copies of loops | 2,048 |

The [tests](../crates/compiler/src/glsl/graphics/general/tests/kernels.rs) run
all threads of a workgroup at once, on the graph and on the instructions, and
compare random shaders with a model of their source code.

### Buffers of a dispatch

A shader changes a [buffer object](../crates/core/src/gl/vertex/storage/kernel.rs)
in place. The GPU then has the newest bytes, and draws, uniform blocks and other
dispatches read them there without a wait of the CPU. If a draw that is still to
be submitted needs the old bytes, the dispatch works on a copy.

What the program does to such a buffer costs as little as possible. If it reads
a part, only that part comes back. If it changes a part, the GPU keeps the
others: the new bytes go to the same memory, at once if no job uses it, and
otherwise with a copy that the GPU makes. If it changes all, nobody waits. The
memory has a cache, which makes reading ten times as fast. A buffer that the
shader only reads takes the way of vertices, so that small changes go through the
ring.

The checks `compute-*` of `glcheck` cover all this.

### Images of a dispatch

A shader has up to eight images: flat ones, arrays, cubes and volumes in the 13
formats of GLSL ES 3.10. Their texels are ordinary memory for it. The driver puts
six numbers for each image into the uniforms: where its first texel is, the
length of the three axes, and how far rows and layers are apart. The
[front end](../crates/compiler/src/glsl/graphics/general/images.rs) computes the
address of a texel with them and converts the texel. A load outside of the image
finds zeros, and a store there does nothing. An image unit without a usable
texture has an image without texels. The atomic functions of
`GL_OES_shader_image_atomic` are those of buffers.

The images and levels of a texture usually have memory of their own, with tiles
or compressed. At the first use as an image, they all
[move](../crates/core/src/gl/texture/image/texels.rs) into one piece of memory
where texels are in rows. In front of them is the table of surfaces that
[textures of several images](#textures-of-several-images) need. So shaders
change the texture where passes draw to it and where draws and dispatches sample
it, without a copy. The texture stays there. It only moves on if a shader changes
it while a draw that is still to be submitted samples it.

An image unit takes any texture whose texels have as many bytes as those of its
format. Copies between such formats keep all bits, for which a
[compute job](../crates/linux/src/blit/rows.rs) moves words.

The kernel runs jobs that use the same memory in the order of their submission.
All passes before a dispatch are therefore submitted first, and the dispatch
[takes over](../crates/core/src/gl/vertex/handoff/jobs.rs) their leases on the
images that it changes. Dispatches in a row are one entry in the queue of passes,
which is done when the last one of them is. `glMemoryBarrier` has nothing to do,
because every job writes its caches back.

The checks `image-*` of `glcheck` compare loads, stores and atomic functions in
all formats and kinds with a model on the CPU, look at the results with draws,
dispatches, framebuffers and copies, and change images in turns with all of these.

### Compute shaders of a few forms

The [compute linker](../crates/core/src/gl/compute.rs) accepts a single
GLSL ES 3.10 or 3.20 stage. Its scalar uniforms use up to 62 words including
explicit location gaps. One std430 output block can select one of eight
binding points. Its member holds a single 32-bit float or uint, or a
trailing array. Ordinary indexed stores use `gl_GlobalInvocationID.x`.
The scalar indexed path supports 1–64 invocations per group and up to
65,535 groups along X. Y and Z must both be one for nonempty scalar work.

The [vector frontend](../crates/compiler/src/glsl/compute/vector.rs) also
accepts direct 2D grids over one std430 `vec4[]` descriptor. It lowers
unsigned index arithmetic, FP32 scalar and vector expressions, swizzles,
uniforms, workgroup-local vectors and unconditional `barrier()` calls.
`memoryBarrierShared()` immediately followed by `barrier()` uses one
workgroup interlock. The terminal effect is one vec4 SSBO store or one
RGBA8 `imageStore` at global XY. The workgroup has up to 64 invocations
and up to 64 shared vectors. The driver reports 1 KiB of shared storage
only when the render file confirms full-register residency for 64 lanes.

The [common encoder](../crates/bifrost/src/vector.rs) verifies every
indexed span over the actual grid. Unsupported bounds, partial terminal
pixels and indirect vector dispatches fail before submission. The
[Linux path](../crates/linux/src/image/vector.rs) retains all allocations
through the Panfrost fence. Reuse of mutable job or workgroup memory
requires successful retirement and exclusive ownership. A dense SSBO
write can replace the preceding generation without a copy. Sparse writes
preserve untouched words. An image reader pins the producing GPU buffer
or assembles overlapping writes by GPU transfer. The new image becomes
visible only after its own fence succeeds.

Direct and indirect SSBO dispatch share range and mapping checks. Each job
owns its GPU output until completion. The [buffer store](../crates/core/src/gl/vertex/storage.rs)
tracks written intervals across sharing, rebinding and deletion. A CPU
read, indirect command or vertex read waits for earlier writes covering
the requested bytes. EGL drains preceding work before publishing a fence
or completing a client wait. The private `G31_GL_COMPUTE` feature guards
the appended GL completion callback. Older GL table prefixes keep their
offsets. No change to advertised API versions follows from this feature.

On a render device [indirect submission](../crates/core/src/gl/vertex/storage/indirect.rs)
passes the command BO to the same [v7 patch program](../crates/bifrost/src/indirect.rs)
used by Vulkan. A single covering GPU write can supply all three dimensions
directly. For mixed sources, GPU copies overlay the relevant writes on an
initial snapshot of the CPU shadow in issue order. These transfers wait for
their fences. The CPU does not read GPU-written group counts. The consumer
operates within the bound output range. Its private output starts with
the previous contents so a smaller or empty grid preserves the suffix.
The memory cost of that snapshot and the cost of waiting for copies still
need board measurements.

The [application test](../crates/egl/tests/compute.c) uses public EGL and
GLES calls to query the linked resources, dispatch three and five groups,
then check all 824 output words and 198 neighboring guard words. A second
sequence uses a compute shader to produce the next indirect command.
It changes the dispatch from one group to five, zero and two. The first
command comes entirely from a GPU write. Subsequent commands straddle the
GPU-written X count and two CPU-initialized dimensions. The test checks
the complete output and guards after each dispatch, then checks the
argument buffer. The
software run logs Mesa's block size and stage-reference flags separately.
It accepts 16-byte padded blocks and a missing compute flag for anonymous
blocks only on the reference driver. The diagnostic G31 path expects a
four-byte minimum block and active compute references. It requires an
explicit render node, the packaged vendor manifest and diagnostic mode.
No board runs as part of the CPU check. A separate ABI test rejects a
nonempty submission on a G31 context without a render file.

### GLES storage buffer atomics

The [compute parser](../crates/compiler/src/glsl/compute/atomic.rs) accepts
one highp integer atomic operation per invocation. The read/write
std430 block contains an int or uint counter, either a scalar or element
zero in an unsized array. The index must evaluate to zero without any
uniforms or invocation inputs. The optional old value goes to element
one plus global X. A discarded return still executes the operation.
The [v7 compiler](../crates/bifrost/src/atomic.rs) supports atomicAdd,
atomicMin, atomicMax, atomicAnd, atomicOr, atomicXor, atomicExchange
and atomicCompSwap. Compare comes before replacement. See
[ESSL 3.10 §8.11](https://registry.khronos.org/OpenGL/specs/es/3.1/GLSL_ES_Specification_3.10.pdf#page=139)
and [ESSL 3.20 §8.11](https://registry.khronos.org/OpenGL/specs/es/3.2/GLSL_ES_Specification_3.20.pdf#page=167).
Both operands of a compare-and-swap must match the counter type.
Signed min and max use operation codes 8 and 9 in both the atomic
message and its return processing. Unsigned min and max use 10 and 11.
The other operations use the same 32-bit representation for both types.
Expressions allow int and uint literals in decimal, octal or hexadecimal,
integer constructors, scalar uniforms and up to 64 live terms of wrapping
addition, subtraction and multiplication. Explicit integer conversions
preserve all bits. Signed GL uniforms use glUniform1i or glUniform1iv
and retain the full range through queries and program switches.
The linker keeps active locations, including sparse ones. The dispatch
takes a snapshot of these invocation-invariant inputs. The read,
modification and optional return of the shared word execute on JS1.

[GL storage](../crates/core/src/gl/vertex/storage/atomic.rs) pins the
prior overlapping GPU writes and releases the store lock before waiting
or importing a shared buffer. It copies the relevant ranges on the GPU
in producer order. After rechecking the history, it fills only the
remaining gaps from the CPU shadow. A changed history can restart
preparation before submission. An accepted update is never replayed.
Ordinary direct grids need only the counter as input. A history merge
also preserves neighbors. An indirect grid starts with the entire
writable range initialized so a short or empty grid leaves the suffix
unchanged. Consumers acquire the covering fences after a storage barrier.
See [ES 3.2 memory barriers](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=143).

[The GPU argument helper](../crates/bifrost/src/indirect/atomic.rs)
uses a count limit derived from the space for complete workgroups after
the counter. A discard-only operation needs one word regardless of the
group count. It is unsafe to trim a live group because every invocation
has a side effect. Insufficient space causes a fault. With no complete
counter the helper can only retire a legal empty command, using a private
four-byte placeholder. Nonempty storage dispatches require Y and Z to be
one. When X or Z is zero, GLES permits the full advertised Y range.
Vulkan retains its independent limits. [Submission](../crates/linux/src/records/indirect/atomic.rs)
checks the opcode, operands, physical ranges, executable and private job
writeback. A failed audit prevents readback and loses the GL context.

The [EGL application](../crates/egl/tests/compute.c) checks all eight
operations at a nonzero binding offset, including unsigned wraparound,
a successful compare-and-swap and a failed comparison. It verifies the
multiset of returned values without requiring a particular workgroup
order. Each unsigned ESSL case checks 287 returns and 21 updates with
discarded results. The latter feed an indirect dispatch without a CPU
read in between. [Host instruction tests](../crates/compiler/tests/atomic.rs)
decode the same shaders. Software reference results, disassembly and
simulated serialization do not establish physical atomicity, cache
visibility or contention cost.

To compare GPU copies when preparing atomic counters and result arrays,
set `G31_GL_ATOMIC_COPY=prune` before context creation. The default
copies each overlapping predecessor in issue order. The opt-in path
skips a transfer only when a single later write covers every byte that
earlier write would supply. The [preparation loop](../crates/core/src/gl/vertex/storage/atomic.rs)
still waits for that producer, propagates errors, retains its lifetime
and checks the same generation history. Both paths use the same CPU
gap filling and memory budgets. Fewer transfers in an offline test do
not establish a performance improvement on a device.

### Compute image stores

The [image compiler](../crates/compiler/src/glsl/image.rs) accepts GLSL
ES 3.10 and 3.20 direct and indirect dispatches with one write-only highp RGBA8
image2D and an optional read-only highp RGBA8 image2D. Each invocation
reads its own XY texel with imageLoad before the final imageStore at
the same coordinates. Repeated loads share one memory operation. The four
channels can use constant or uniform floats, global coordinates, vector
swizzles, arithmetic and ES 3.20 fma. The linker checks declared image
bindings before omitting dead loads and inactive uniforms. Active image
units are fixed at link time. The image unit namespace is separate
from the texture sampling unit and the SSBO binding point.

There are eight [image units](../crates/core/src/gl/texture/image.rs).
The current executable limits are two compute image uniforms, two combined
image uniforms and zero fragment image uniforms. These are below the ES
3.2 minimums. An image must select an accessible level of immutable 2D
RGBA8 storage. A missing level or unbound destination discards the write.
A missing level or unbound source selects code with no memory read or
source buffer reference. Invalid loads yield zero RGB. The implementation
also returns zero alpha, which [ES 3.2 §8.23](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=236)
leaves undefined. The application writes its own alpha.
Unit queries preserve the full signed mip index. A name reserved by
glGenTextures remains invalid until it identifies an object. An invalid
access enum yields INVALID_ENUM. The reference driver can differ on
these errors. See [ES 3.2 §§7.6, 7.11, 8.23](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=235)
and [ESSL 3.20 workgroup layout](https://registry.khronos.org/OpenGL/specs/es/3.2/GLSL_ES_Specification_3.20.pdf#page=76).

For complete RGBA8 overwrites, a share group can keep one superseded
private linear image as a spare. It retains its existing budget charge.
Reuse requires exclusive ownership of the level and backing allocation,
retired GPU access, matching layout and the same device and budget. The
current image stays observable until successful publication. Partial writes
keep the original preservation path.

The [v7 job](../crates/bifrost/src/image.rs) uses two-dimensional groups.
A missing local axis defaults to one. The local product is at most 64,
group counts along X and Y are at most 65,535 per axis, and Z is one.
Any zero group count suppresses dispatch after limit validation.
Nonempty jobs must fit the v7 invocation descriptor's 32 packed bits.
Image dimensions are at most 4,096 per axis on this path. The shader
[checks the source coordinates](../crates/bifrost/src/image/emit/load.rs)
before the load. Out-of-range coordinates select the first valid word
and mask the result to zero. A split reciprocal and a fused operation
convert every input byte to the nearest float to its value divided by 255.
The store converts the resulting color to normalized RGBA8. Every invocation
outside the target is redirected to its own private word. No extra
allocation is needed for fully covered rectangular grids with no excess
invocations. [Submission](../crates/linux/src/image.rs) validates the
source and target strides, byte ranges, code and any edge allocation
before the kernel receives the complete handle list. The source read
lease and destination write leases last through completion. Texture
storage and edge allocations are charged in whole pages.

A [source snapshot](../crates/core/src/gl/texture/image/load.rs) reuses
a GPU plane directly or caches a page-charged upload for its CPU generation.
The queue retains the source level so a later CPU update copies on write.
Even when both units select the same mip, each dispatch reads the old
plane and writes a distinct one. A partial write first initializes
the untouched texels from the prior level. The [completion queue](../crates/core/src/gl/vertex/storage/image.rs)
retains the captured object, mip and generation. Rebinding the image
unit cannot redirect a pending read or write. A new dispatch waits for
pending writers of either mip, then captures both published levels again.
The image, texture fetch, texture update and framebuffer barriers drain
pending image stores. A successful fence allows publication only if
the old level still belongs to the captured object. A stale level cannot
overwrite a newer one or prevent another completed mip from publishing.
A failed fence loses the context. Final context destruction drains
remaining image work. Ordinary context changes can keep it queued.

[The application](../crates/egl/tests/images.c) writes two textures over
three mip levels. Its first scene checks three empty grids and five
nonempty writes. The second chains a producer and six transformations,
including a smaller source, same-mip aliasing, an unbound unit and an
undefined level. It checks 291 writes, 93 clipped invocations and 65
zero-RGB inputs per profile. Each scene samples all six levels three
times. The third scene repeats the transforms with indirect commands.
The packaged core checks bindings, reflection and rejection of
nonempty submissions without a render device. The [instruction model](../crates/compiler/tests/image/load.rs)
decodes the actual shaders and follows the chain across distinct pitches.
llvmpipe separately checks the sampled pixels at both vector widths.
Physical visibility and timing remain for board tests. This RGBA8
path is distinct from the integer operations below. Layered images
and general addressing remain unsupported.

### Indirect image dispatch

For glDispatchComputeIndirect the [GL path](../crates/core/src/gl/vertex/storage/image.rs)
validates a four-byte aligned, unmapped 12-byte command even if the
destination is missing. It [captures the argument range](../crates/core/src/gl/vertex/storage/frozen/upload.rs)
and its page charge under the buffer lock, then releases the lock before
waiting for producers. One covering GPU write supplies the command directly.
Otherwise GPU copies overlay the host shadow in issue order. Only a
device-free context can validate group counts directly from a CPU-only
command. It cannot dispatch a nonempty grid to a real destination.

The [two-job chain](../crates/bifrost/src/image/indirect.rs) gives every
submission a private helper descriptor and consumer descriptor. The helper
suppresses prefetch. Job 2 depends on job 1 and starts as NOT_STARTED.
The [integer program](../crates/bifrost/src/image/indirect/program.rs)
reads X, Y and Z from GPU memory, writes the invocation pair at bytes
32–39 and then selects the job type at byte 16. The limits are 65,535
groups per horizontal axis and one along Z. Any zero axis in a valid
command selects NULL. A count above a limit selects NULL with a distinct
failure marker. Integer shifts preserve all 26 bits required by a
4096 × 4096 image with 3 × 5 local invocations.

Only this shader subset permits clipping entire groups beyond the target.
The sole side effect is a store to the invocation's own XY coordinate.
Hardware bounds and scratch allocation cover the smallest whole-group
rectangle containing the target. A smaller live rectangle still uses
those same pitches and edge addresses. The driver always seeds a fresh
plane from its predecessor. A partial dispatch preserves untouched texels.
A legal NULL retires without replacing the current level.

[Linux submission](../crates/linux/src/image/indirect.rs) checks the
helper's executable, command range and patch window together with every
consumer address. Both read leases and all output leases span the final
audit. Only private JM records are inspected after completion. A failed
fence or inconsistent writeback prevents publication and loses the context.
The waits for overlay copies and the cost of seeding still need measurements.

The [application](../crates/egl/tests/images.c) prepares nine commands
at nonzero offsets. Nine SSBO dispatches produce 19 words. The host
provides eight others. Three commands are empty, one for each axis.
Six live commands produce 200 visible and 56 clipped writes following
the initial direct pattern. The application checks all 27 command words
and 133 guards after the last consumer. The [compiler regression](../crates/compiler/tests/scalar/image_dispatch.rs)
decodes producer stores, helper execution and the resulting image jobs.
The software reference and descriptor models cannot establish prefetch,
cache visibility or NULL retirement on a board.

### Integer image atomics

The [integer image compiler](../crates/compiler/src/glsl/compute/word.rs)
accepts ESSL 3.20 imageAtomicAdd, Min, Max, And, Or, Xor, Exchange and
CompSwap on one r32i highp iimage2D or r32ui highp uimage2D. Optional
old values go to a matching std430 int or uint array indexed by global X
starting at element zero. An ivec2 constructor takes one or two scalar
integer expressions. Coordinates and operands share the same uniform
snapshot before any waits for earlier writes. Both support the integer
expressions used for [SSBO atomics](#gles-storage-buffer-atomics).
Invocation-dependent addresses are outside this subset.
A standalone atomic keeps its side effect. Reading the red component
with imageLoad is available in this subset in ESSL 3.10 and 3.20. See [ESSL 3.20 §8.12](https://registry.khronos.org/OpenGL/specs/es/3.2/GLSL_ES_Specification_3.20.pdf#page=168).

Immutable R32I, R32UI and RGBA8 textures retain their original storage
format when written through a compatible four-byte image view, following
[ES 3.2 §8.23](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=238).
The image view determines how comparisons interpret the shared word. The storage
format determines [filter completeness](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf#page=224).
For R32I and R32UI use NEAREST magnification and NEAREST or
NEAREST_MIPMAP_NEAREST minification. Missing or incomplete images,
absent mip levels and out-of-bounds texels return zero to the stream
without touching an image. The [v7 program](../crates/bifrost/src/word.rs)
has no image memory instruction in the invalid case. Atomic access
requires READ_WRITE. A load can also use READ_ONLY.

[Submission](../crates/linux/src/records/indirect/word.rs) validates the
exact four-byte pixel reference separately from the result window.
The direct and indirect grids are one-dimensional with up to 65,535
groups of 1–64 invocations. Every invocation that targets a valid pixel
must execute even when the image has only one texel. No clipping by
image size is permitted. An insufficient result range cannot reduce
the number of side effects. The helper can retire an empty command
with no result binding. A NULL or failed command cannot publish a mip.
The [queue](../crates/core/src/gl/vertex/storage/image.rs) uses one
checked fence for both the result stream and the captured image.
A write starts from an exact copy of all visible texel words. The
[GPU row copy](../crates/linux/src/blit/rows.rs) handles both pitches
and leaves padding untouched. There is no normalized color conversion.

Integer uploads use RED_INTEGER with INT for R32I or UNSIGNED_INT for
R32UI. The [readback path](../crates/abi/src/pixel.rs) supports RED_INTEGER
and RGBA_INTEGER with the corresponding component type, returning
(r, 0, 0, 1) for an expanded texel. Row skips, packing, clipped regions,
buffer offsets and bounded read limits include the full integer width.
Every level of a mip chain must match the component type at its base.
Draws, copies and blits treat them like all other
[textures of integers](#textures-of-integers).

The [application](../crates/egl/tests/compute.c) exercises unsigned
views of R32UI and RGBA8 with a 13 × 7 texture, three levels, and all groups contending at
(2, 1) in level 1. Each format checks 287 returned values, 21 discarded
updates, two add-zero queries, one load, six invalid accesses, 1,798
stream guards and 2,576 framebuffer pixels. The indirect arguments
include an empty grid and GPU-written counts.

The [signed cases](../crates/compiler/tests/atomic/signed.rs) exercise
SSBOs in ESSL 3.10 and 3.20, plus R32I and RGBA8 storage in 3.20.
Each checks 245 old values, 14 discarded updates, one query and 1,194
guard words. The final value is −16,777,217. Each signed image case
also checks 1,792 framebuffer pixels. The host tests cannot
establish actual cache visibility, prefetch or physical contention.

## Fences

The fences of OpenGL ES 3.0 are the
[sync objects](../crates/egl/src/sync/objects.rs) of EGL. All work before
`glFenceSync` goes to the kernel with the fence. `glWaitSync` makes later work
of a context wait, not the CPU. GLX has no fences yet.

## The order of jobs

The GPU has one lane for vertex, tiler and compute jobs, and one for fragment jobs.
Each of them runs the jobs of a render file in the order in which the kernel has got
them. The fragment job of a pass also waits for its vertex job.

The kernel can put more in order: jobs that name the same buffer run one after the
other. But it does not know which of them only read, and every name takes the CPU
some microseconds. So the driver only names buffers that other processes or drivers
use as well, such as the images of windows. All other buffers [have a
note](../crates/linux/src/submit/order.rs) of the last jobs that use them, and a
submission looks at the notes of its buffers. Two cases are left that the lanes do
not put in order, where the kernel gets a fence to wait for:

- A vertex or compute job waits for the fragment jobs that write what it reads, or
  that use what it writes.
- A pass without vertices waits for the compute jobs that use its images.

A job keeps its buffers until it has ended, whether the kernel knows them or not. If
a submission fails, the driver waits until all others have ended, as the notes may
name jobs that do not exist.

## Waiting for the GPU

A [thread](../crates/linux/src/submit.rs) of the driver waits for all jobs, gives
back what they have used and wakes those who wait for them. If the thread that has
submitted a job waits for it right away, as with `glFinish`, `glReadPixels` or
`vkWaitForFences`, that takes two changes of threads more than necessary. Such a
thread [keeps its job](../crates/linux/src/submit/own.rs) and does all this itself.

The last job of a small pass writes a word to memory when everything before it is
there. The thread looks at it for up to 400 µs before it sleeps, unless the last
wait has taken longer. To be woken by the kernel takes about 100 µs.

## Offscreen submission timeline

The [render-node probe](../tools/probe/src/timeline.rs) accepts
`--submit --timeline FRAMES DEPTH` and `--submit --untraced FRAMES DEPTH`
after the render node. The workload uses 1–4096 measured frames, one or
two in flight, four warmup frames, and two alternating 640 × 480 RGBA8
targets. A frame changes both the background and triangle color. Each
returned frame ID maps to one draw batch. The caller drains the FIFO
inside the measured interval and checks the latest image and trailing
guard of both targets afterward. This short diagnostic does not meet the
full qualification sampling protocol.

An optional final argument selects code placement. The default `fresh`
uploads the fixed shaders for each draw. Use `shared` to upload once for
both targets, or `split` for two identical private copies, one per target.
Both retained variants allocate and initialize code before warmup. They
keep the same geometry, fragment work, color sequence, draw count, target
rotation, FIFO depth and final drain. A traced run checks each executable
against both submission graphs. Adjacent frames must share exactly the
code reservation in shared mode, and none in split or fresh mode. Compare
times only at the same depth and record tracing overhead separately.

The [recorder](../crates/linux/src/trace.rs) belongs to the selected
device view. Labels follow the view through worker handoffs. Every
attempt to enter SUBMIT gets the ID of its own fence. The input IDs,
allocation generations, byte capacities and process-local reservation
identities come from the checked pins. A repeated reservation is evidence
of sharing. Determining why the kernel ordered two jobs requires additional
evidence. No virtual address, raw handle or descriptor is exported.
The recorder is bounded to 8192 submissions and 256 allocation and
dependency references per submission. Truncation invalidates the capture
without changing ioctl results.

The two chains in a successful frame must contain the original three JS1
and five JS0 objects, the JS1 dependency and the correct output image.
All wall times use CLOCK_MONOTONIC in nanoseconds. Thread CPU deltas around
the ioctl use CLOCK_THREAD_CPUTIME_ID. The first terminal sync_file read
can precede dependency resolution or postflight checks. `published_ns`
marks the start of publishing the resulting status. `fence_seen_ns` follows
the caller's successful wait. The recorder adds no GPU markers or waits.
GPU execution intervals stay null. Neither these host windows nor a gain
in drained throughput establishes simultaneous hardware execution.

### Ordered GPU clock experiment

The separate `--submit --markers FRAMES 1 [fresh|shared|split]` mode
accepts 1–1638 frames. Each application draw creates five actual
submissions on the same traced device view, with independent fences.
The 8192-record limit includes the three extra submissions per frame.
Warmup uses the same marker schedule with no capture.

| Index | Job | Prerequisites by index | Requirements |
| --- | --- | --- | --- |
| 0 | W0 time sample | None | 2 |
| 1 | Vertex and tiler | 0 | 0 |
| 2 | W1 time sample | 1 | 2 |
| 3 | Fragment | 1 and 2 | 1 |
| 4 | W2 time sample | 3 | 2 |

The [marker owner](../crates/linux/src/triangle/markers.rs) checks
all five final statuses, the three guarded writes, and the full time
window. A missing sample, discontinuity, ambiguous wrap or corrupt guard
fails the run. Repeated successful reads retain the original result.
The [probe](../tools/probe/src/timeline/markers.rs) checks the exact
dependency lists, requirements, marker allocations and measured IDs
against the physical trace. In this mode `render_submit_id` is JS0
and `submit_id` is W2. `gpu_intervals.frames` retains the original
56-bit ticks, both modular differences, and each interval converted
to nanoseconds with the device clock frequency. The full hardware
counter samples are retained for completed header validation across a
wrap. Client timestamps keep their specified width. In marker mode,
`marker_read_end_ns` follows each guarded read. The wall interval and
caller CPU accounting both include the final read. `drain_ns` still
ends at the last observed fence. The two windows include
queueing, submission gaps and marker overhead. They cannot establish
exclusive shader time, or overlap between JS0 and JS1.

## GLES indirect draws

The diagnostic ES path accepts `glDrawArraysIndirect` and
`glDrawElementsIndirect`. Both commands use a bound
`GL_DRAW_INDIRECT_BUFFER`. In [OpenGL ES 3.2 §10.5](https://registry.khronos.org/OpenGL/specs/es/3.2/es_spec_3.2.pdf)
the pointer denotes a four-byte-aligned offset. The command occupies
16 or 20 bytes. Indexed draws interpret firstIndex in elements, add a
signed base vertex and accept unsigned 8-, 16- or 32-bit indices. These
commands do not add indirect drawing to the desktop 3.3 or 3.1 profiles.

The tiler of this GPU takes no numbers from memory. The CPU
[reads them](../crates/core/src/gl/vertex/indirect.rs) during the call and
goes on with an ordinary draw, so every program, state and primitive that
works with direct draws works here. If a dispatch or a feedback pass fills
the buffer, the call waits for it, as it does for vertices and indices.
Later changes of the buffer do not affect the draw. An offset that is not a
multiple of four, a missing or mapped buffer, a command beyond the end of the
buffer and an enabled array without a buffer give the errors of the
specification.

The [packaged application](../crates/egl/tests/indirect.c) alternates
two compute writers with both draw forms. It changes offsets in an
A/B/A sequence and interleaves zero-vertex and zero-instance records.
The [compiler test](../crates/compiler/tests/scalar/indirect.rs) uses
the C fixture's source and feeds actual emitted command words to the
[v7 decoder](../crates/compiler/tests/scalar/indirect_stream.rs).
Each software reference width checks 60 dispatches, 30 array and 30
indexed draws, 7,680 pixels, 270 command words and 4,530 guard words.
Only the independent software vendor checks 45 generated primitives.
The `indirect-*` [checks on a board](../tests/device/README.md) draw with
commands from the CPU, commands that change between draws and commands from
a compute shader.

## Integration status

The OS development target `//runtime:gizlet-runtime-1-g31-dev` consumes the
runtime tar using `G31_DIST_URL` and `G31_MANIFEST_SHA256` as explicit Bazel
repository inputs. Build this in the matching integration branch of
gizlet/os. A normal Runtime 1 build remains on the existing driver. Keep
the matching Weston archive separate. Avoid copying it into the base
image or mixing its vendor libraries with a different core.

The isolated loader fixtures, compiler checks and mocked event streams
are host tests. Full rendering API coverage, device qualification, real
display timing, legacy games, application runtimes and update recovery
remain subject to the [P0 matrix](../profiles/p0.toml). A successful
development build alone must never update a device or a performance baseline.
