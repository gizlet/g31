# Vulkan diagnostic coverage

The ICD is in development. Device enumeration is off by default. The
diagnostic device reports API version zero and is outside the production
path. Loading an ICD through a Vulkan 1.3 loader does not qualify a device.

## What the tests measure

| Check | Inputs and observation | Limit |
| --- | --- | --- |
| `cargo xtask registry` | Reads the locked Vulkan XML and checks the [feature inventory](../registry/vulkan-features.inc) against the C SDK field offsets | Checks structure layout |
| `cargo test --locked --offline -p g31-vulkan` | Public function signatures, resource ownership, submission ordering, failure cases and command replay | No hardware commands |
| `cargo xtask probe-vk-commands` | A Linux child loads libvulkan and the actual dispatch functions through direct driver loading. The recorder retains the shader compiler and captures transfer, compute, sampled-image, blit, draw and resolve arguments at the last ABI boundary | No G31 pixels |
| `cargo xtask probe-wsi` | A test-only headless surface exercises the Vulkan loader, binary waits, render-pass transitions and image reuse. A private Xvfb session exercises Present events and shutdown. | Xvfb lacks DRI3 hardware |
| `cargo xtask probe-wayland-wire` | Private libwayland sockets exercise v3/v4 dma-buf negotiation, feedback tables, FIFO pacing, mailbox commits and late release | Test compositor and test storage |
| `cargo xtask probe-vk-reference` | Separate ARM64 Linux processes select Lavapipe and the Khronos validation layer. Both render modes run the [draw workload](../crates/vulkan/src/device/tests/draw.rs). An [XCB workload](../crates/vulkan/src/device/tests/draw/reference/present.rs) presents, resizes, replaces the swapchain and checks the virtual screen. | Validates the workload and software reference pixels only |

The [loader recorder](../crates/vulkan/src/device/tests/loader.rs) uses
four independent test processes. Each fixture has a 120-second limit
and must exit successfully after its own child reports completion.
`cargo xtask probe-vk-commands` checks all four logs and runs the separate
pipeline cache fixture. Computation, descriptor updates and indirect
dispatch keep their shared observation history. Attachment draws, direct
and indexed draws with shared secondaries, and indirect graphics draws
run separately. These processes have no render node or GPU access.

To reproduce one group on Linux AArch64, run the following command with
the suffix `compute`, `attachments`, `draw` or `indirect`. The original
`submit` suffix replays all cases in one process for diagnosis.

```console
timeout 120 cargo test --offline --locked -p g31-vulkan device::tests::loader::loader_vk04_compute -- --exact --ignored --nocapture --test-threads=1
```

For the last check, install the distribution's Mesa Vulkan drivers and
Vulkan validation layers in the test environment. The command looks for
one `lvp_icd.*json` under `/usr/share/vulkan/icd.d`. Use an absolute
`G31_REFERENCE_LVP` path for a separate Lavapipe installation. Supplying
that variable also selects the reference check during `cargo xtask accept`.
The reference loader is separate from all deployment artifacts. The XCB
check needs Xvfb. It verifies the entire root-window region at 64 by 48
and 111 by 73, including the first visible frame after replacement.

The draw targets a 16 by 8 linear image and a strided vertex buffer. At each
pixel center an integer edge test determines coverage. Thirty samples receive
the gradient. The remaining 98 must match the clear value exactly. Each
interpolated byte is allowed one unit of quantization error. The traditional
pass writes RGBA and the dynamic pass writes BGRA. Readback uses the queried
memory type, binding alignment, subresource offset and row pitch.

## Presentation

The [swapchain](../crates/vulkan/src/device/swapchain.rs) keeps one
ownership record per image. Recording may precede acquisition. Queue
admission checks the current owner and projected layout. Present consumes
the application's binary waits, then passes the image to its platform.
The next acquisition requires **both** the ticket for that wait and the
native consumer's release. A render fence by itself never releases a slot.
Replacement retires the old chain even when constructing its successor
fails. An already acquired image on the old chain may still be presented.

The diagnostic ICD uses exclusive, single-layer, linear swapchain images
and one queue family. A surface advertises its negotiated format and
composite alpha. The driver checks the actual native objects again when
registering each image.

| Path | Requirements and ownership | Release evidence |
| --- | --- | --- |
| [Direct display](../crates/vulkan/src/wsi/display.rs) | Supply the existing DRM master or lease to `vkGetDrmDisplayEXT` and `vkAcquireDrmDisplayEXT`. The caller enables atomic mode, provides an active, unmirrored, full-screen primary plane and keeps the previous framebuffer alive. The driver duplicates the same open file and imports its scanout buffers. | A private CRTC output fence releases the previous scanout. The driver leaves the caller's event stream and master ownership alone. |
| [Wayland](../crates/vulkan/src/wsi/wayland.rs) | Borrow the specified display and surface, use a dedicated event queue, and require a successful compositor import. The attach and commit requests are issued before the present call returns. FIFO uses frame callbacks. MAILBOX permits superseding commits. | A matching `wl_buffer.release` makes the buffer reusable. A frame callback only governs pacing. |
| [XCB and Xlib](../crates/vulkan/src/wsi/x11.rs) | Require a local Linux server, verified Unix peer, matching Xauthority, visual, geometry, DRI3 support and linear import. A private connection isolates protocol traffic from the application. Anonymous and remote transports are unsupported. | Present completion governs FIFO pacing. Reuse also requires the matching idle notification and fence. |

[Display release](../crates/vulkan/src/wsi/display/session/restore.rs)
holds the scanout images until the last wait. The [private fence wait](../crates/vulkan/src/wsi/display/drm/wait.rs)
retries interrupted poll and status calls against one monotonic deadline
of one second per fence. A negative fence status is a terminal error.
A submitted atomic flip is never retried. The driver rechecks ownership
and framebuffer identity before restoring the previous route. If another
owner took over or the connector went away, it leaves that state alone.
A failed wait or restore on a still-owned route reaches
[the release entry point](https://docs.vulkan.org/refpages/latest/refpages/source/vkReleaseDisplayEXT.html)
as `VK_ERROR_UNKNOWN`. CPU tests exercise ordering and error reporting.
Actual scanout release still requires board validation.

With libwayland-client 1.23 or newer, `G31_TEST_WAYLAND_WIRE=1` includes
the private Wayland tests in `cargo xtask accept`. The headless Vulkan
surface is compiled only into the test harness. Normal deployment does
not expose a synthetic display or a software ICD.

## Current scope

The diagnostic device uses a single queue across compute, transfer and
graphics. Queue submissions copy the application arrays, track command
buffer generations and retain the resolved allocations through completion.
An unsuccessful admission leaves the previous layout at the queue tail.
A successful admission advances the projected layout. Visibility to a host
reader still requires synchronization and completion.

* `VK_KHR_get_physical_device_properties2` is there, because applications need it
  to ask for other extensions.
* Structures in a chain that belong to extensions which the driver does not have
  are skipped, as Vulkan asks for. Layers and engines put them there without
  looking.
* **VK-04** covers dynamic offsets, inline uniform blocks, uniform buffers
  and update-after-bind descriptors in separate sets. The compute path accepts a scalar store or an indexed
  store using the X component of the global invocation ID.
* **VK-ASYNC** exercises legacy and synchronization2 commands, future timeline
  waits, binary dependencies, empty batches and allocator callback scope.
  Event waits require a prior host signal or an ordered matching device set.
  Image event dependencies retain their ranges and layout transitions
  separately from ordinary pipeline barriers.
* **VK-QUEUE** includes byte-addressed buffer copies, fills, inline updates,
  color clears and pitched transfers. Each image has one 2D layer.
  RGBA8 UNORM and BGRA8 UNORM support color attachments at mip zero.
  RGBA8 UINT and SINT are linear transfer formats. Queue admission
  tracks layouts per mip and assumes exclusive ownership.
* **Graphics** accepts triangle lists with one strided RG32F vertex input,
  a full viewport, one static or dynamic scissor, one unblended color output
  and one or four samples. Indirect draws require a full-target scissor.
  The current SPIR-V subset supports a single basic block, an optional
  smooth color varying or one textured fragment. Both render-pass forms
  and dynamic rendering share the JS1 vertex fetch and JS0 color path.
  The core reads the vertex BO on the GPU. There is no CPU rasterizer in
  the ICD. Unsupported stage and attachment combinations are rejected.

## Render passes

On a board, a render pass becomes one pass of the GPU for each
[subpass](../crates/vulkan/src/device/rendering/pass/sequence.rs) and each layer.
The first subpass that uses an image clears or loads it, and from then on the
image stays in memory. Images that no subpass uses are left alone. Color slots can
be empty, and a pass can have no image at all: then it draws into a plane that
nobody sees.

Images can be larger than the framebuffer, and the render area can be smaller than
that. What lies outside keeps its contents. The form of a compressed image depends
on the size of the pass, so an image that is larger than its framebuffer
[gets rows](../crates/vulkan/src/device/image.rs) without compression.

The core orders passes by the memory that they read and write. So dependencies
between subpasses, and with the commands around the pass, say nothing that it does
not know. Nobody waits for the GPU because of them. A pass without any command that keeps
what its images have is left out.

An input attachment is a [fetch of the texel](../crates/compiler/src/glsl/graphics/spirv_glsl.rs)
under the pixel, from the memory of the image. This works for colors, integers,
depths and stencils, with one and four samples. A subpass finds what the earlier
ones have drawn. Shaders can also read what their own subpass has drawn, if there is
a barrier behind those draws: the driver
[splits the pass](../crates/vulkan/src/device/graphics/vk_fast/recorded.rs) at the
barrier, and the second part goes on with what the first one has stored. A pass
that starts with a clear and reads that image is split behind the clear as well.
The core says with `GRAPHICS_VK_INPUT` (bit 51) that it knows these fetches.

`vkcheck pass- input-` tests this on a board, and
[host tests](../crates/vulkan/src/device/rendering/tests/subpass.rs) look at the
passes that come out of it.

## Submissions in flight

The [scheduler](../crates/execution/src/queue.rs) splits a submission into two
parts. The first one encodes: it starts when the wait semaphores have their signals
and every earlier submission has been encoded, and it ends when only the GPU is left
to do something. The second one follows the GPU and then signals the semaphores and
the fence, in the order of the queue. So the driver encodes the next frame while the
GPU still draws the last. Two threads do this, `g31-encode` and `g31-progress`. A
submission of up to 32 draws is encoded inside `vkQueueSubmit` if nothing is ahead
of it, which saves waking a thread. If a program always waits for its submissions at
once, the same thread also follows the GPU. A present belongs to the second part. It
waits for the picture and does not hold back later submissions.

Only passes, blits, clears and image copies of the general graphics path,
[transfers between buffers](#copies-updates-and-fills-of-buffers) and
[dispatches of the general compiler](#compute-shaders) stay in flight, at most 32
of them. The [session](../crates/core/src/graphics/vk_fast.rs) in the core keeps
the last fence of every image and has the GPU wait where commands depend on each
other, no matter which submission they come from. For buffers the kernel does
that: it runs jobs that name the same buffer one after the other.
Everything else waits for the whole session first: compute shaders of a special
form, timestamps and events.
[Queries that count samples](#queries-that-count-samples) wait only when a
command copies their results.

Barriers outside of render passes
[do nothing](../crates/vulkan/src/device/command.rs), since the core knows these
dependencies, and no image changes with its layout. So it does not matter either
if an application is wrong about a stage, an access or a range.

The end of a submission is a [mark](../crates/core/src/graphics/vk_fast/mark.rs),
a list of the fences in flight at that moment. `GRAPHICS_VK_MARK` (bit 57)
adds marks to the core's table. Asked too early, a mark arranges for a call
when the last of its fences signals, so nobody polls. Without the feature the
driver waits at the end of each submission.

The CPU reads and writes some data itself. These rules keep it from
overtaking the GPU:

| Access | Rule |
| --- | --- |
| Copy of a texture in tiles | The CPU makes it after the last command on the image. If the upload belongs to the same submission, it reads the staging buffer, which the program must leave alone until the submission ends. |
| Buffer that a dispatch or a transfer uses | The session keeps the last ones of each buffer. It waits for them before the CPU reads vertices, uniforms or the numbers of an indirect command there. |
| Block-compressed texture | The GPU samples it in place. Passes record the image as read, so an update waits for them. |
| Copy between an image and a buffer | The GPU makes it [like a copy between buffers](#copies-between-images-and-buffers). Only stencils alone, and depths of compressed images, go through the CPU after everything that is in flight. |
| Copies of up to 4 KiB at the end of a submission | They [wait](../crates/core/src/graphics/vk_fast/transfers/asked.rs) for the next command, in front of which the GPU makes them. If none has come when the GPU has nothing left to do, the CPU makes them. The submission ends after that. |

`vkcheck overlap- fences many tails-` tests this on a board.

### Small passes in one chain

The kernel takes the vertex jobs and the fragment jobs of a pass in two calls. For
a pass with one or two draws these take the CPU longer than everything else, and
they push the code of the driver out of its caches. So the small passes of a
submission wait for each other, and [go to the kernel together](../crates/linux/src/submit/chain.rs):
all their vertex jobs are one chain, all their fragment jobs another one, and they
have one fence. The GPU keeps the jobs of a chain in order. Between two fragment
jobs lies one that [makes the texture unit forget its texels](../crates/bifrost/src/chain.rs),
since a pass can read what the one before it has drawn.

If the GPU has nothing else to do, the first pass goes there at once. A chain ends

* after 16 passes, or earlier if their fragment shaders take some milliseconds,
* before a pass whose vertex shaders read what the chain draws, because all vertex
  jobs of a chain run before its fragment jobs,
* before all other work: larger passes, dispatches, transfers,
* before the CPU waits for it or asks whether a buffer is in use,
* at the end of the submission.

The passes of a chain share the heap of the tiler, which would be 2 MiB for each of
them otherwise. Each pass has [a part](../crates/linux/src/triangle/batch/packed/heap.rs)
for its size and its triangles. The tiler wants about 146 KiB to be left at any time.

Passes that record their checksums go alone. So do those with images that other
processes know, and all passes in debug builds.

`vkcheck chain-` tests this on a board with random passes, blits, copies and clears
that read each other's pictures.

## Draws of the general graphics path

All render passes and blits go to the GPU [the same
way](../crates/core/src/graphics/vk_fast/pass.rs). The core looks at the images and
at what the pass has to wait for. Then the [encoder that OpenGL
uses](architecture.md#whole-passes-in-one-buffer) writes the draws. Vertices and
indices stay where the application has them if a draw has a list of triangles, or a
strip or fan without indices. If an indexed draw takes its vertices from places that
are far apart, the core makes a vertex for each corner.

A draw in a command buffer is [a few
numbers](../crates/vulkan/src/device/graphics/vk_fast/recorded.rs): those of its
command, and the places of its state, its numbers, its descriptors and its push
constants in tables of the pass. The numbers are what a command can change between
draws with the same pipeline, such as the viewport, the scissor, the depth bias and
the blend constants. The command buffer counts its changes, so that a draw knows
whether it has to look at more than new push constants. If it does, the last eight
entries of a table may already have what it needs. This is the case if an
application binds the same things again, or takes turns between a few pipelines or
materials. `vkcheck states-` changes all of this at random.

The submission passes these tables on. The
[core](../crates/core/src/graphics/vk_fast/draws.rs) looks at each entry once: at a
program with its raster state, at textures, and at the contents of uniform buffers.
Draws from the same vertex buffers have a mesh in common, of which each takes a
part. Only the words of the uniforms are apart for each draw that changes them. If
there are hundreds of draws, [up to three threads](../crates/linux/src/crew.rs) look
at a part of them each, and write their jobs.

A pipeline layout can give each stage several ranges of push constants. For the
shader they are uniforms: some are constants of the draw, the others are loaded
from memory. Each draw keeps the bytes that its pipeline reads, so a later
`vkCmdPushConstants` changes only the draws after it.

The numbers of an indirect draw are [read by the CPU](../crates/vulkan/src/device/graphics/vk_fast/arguments.rs)
when its pass is about to go to the core, since the tiler of this GPU takes no
numbers from memory. It waits for the passes, dispatches and transfers that use
the same memory, those of the same submission too. A command can have 65,535 draws. The forms
with a count read that at the same time.

The images that a pass draws into can lie in one allocation, with the depth and
with whatever else the application keeps there. Only their bytes must not
overlap. An image that the driver compresses is the exception, but it only does
that if the allocation has nothing else in it.

Pipelines can have a depth bias, fixed or dynamic. Its constant part counts in the
smallest steps of the depths. OpenGL counts in two of them, and so does the
structure for the hardware. A limit for the whole offset (`depthBiasClamp`) is a
depth.

Lines are rectangles around the ideal line (`strictLines`), not the diamonds of
OpenGL, and can be up to 4095 pixels wide. Points have the size that the vertex
shader gives them, up to 4094 pixels, or one pixel. `gl_PointCoord` starts at the
top left. `vkcheck points- lines- depthbias-` tests these.

A pipeline can read 16 attributes from 16 buffers, in all formats of 8, 16 and 32
bits per component that Vulkan has, normalized, scaled or whole, and in those of 10
bits. `gl_VertexIndex` takes none of these places. Each state of a pass has
[a list](../crates/core/src/graphics/vk_fast/draws.rs) of its buffers and attributes.
`vkcheck inputs-sixteen` tests that.

A pipeline can go without a fragment shader, for a pass that only writes depths,
and it can discard all of its triangles. `vkcheck pipeline-` tests that.

Both stages can read textures. A texture that both read is one entry in the
table of the draw. Only the encoder above has a table for vertex shaders.

`vkcheck push indirect- depthbias- samples4- input- pulled- repeat- turns-` tests
this on a board, and `vkcheck -s` runs all checks in a single allocation. In
`turns-*` each of 600 draws comes behind a random change of the state.

### Shaders of these draws

The [translator](../crates/compiler/src/glsl/graphics/spirv_glsl.rs) writes the
modules of a pipeline as text for the
[general compiler](architecture.md#general-shaders). Functions stand where they
are called. [Statements](../crates/compiler/src/glsl/graphics/spirv_glsl/flow.rs)
follow the merge blocks of SPIR-V:

- Blocks become `if`, `while` and `switch`. A branch out of them becomes `break`,
  `continue` or `return`, with a variable where that does not leave enough
  statements at once.
- What a loop does before its next iteration stands behind `continue:`. GLSL does
  not have this label, but the compiler takes it in translated text.
- SPIR-V declares all variables of a function at its start. Each iteration of a
  loop would carry them. Those that no iteration and nothing behind the loop
  [reads](../crates/compiler/src/glsl/graphics/spirv_glsl/live.rs) are declared in
  the loop.
- Blocks can use what an earlier block has computed, even if the braces around
  its text are closed. The variables of such values are declared in front of
  everything else.
- Each location between the stages is [one vector](../crates/compiler/src/glsl/graphics/spirv_glsl/stages.rs),
  whatever lies there: a block, a part of a structure, an element of an array, a
  column of a matrix, or several variables with a few components each. The vertex
  shader fills the vectors at its end, and the fragment shader takes them apart at
  its start.
- A module can forbid that an operation becomes one with others
  (`NoContraction`, which is `precise` in GLSL). In the text such an operation stands
  in `_exact()`, which [stays in the graph](../crates/compiler/src/lib.rs) as
  `Expr::Exact`, so that it rounds its own result.
- `gl_SampleMaskIn` and `gl_SampleMask` are the samples that the triangle covers,
  and those that the shader leaves of them. The shader changes the register of the
  coverage in front of its last test. `vkcheck samplemask-` tests that.

[glslang](https://github.com/KhronosGroup/glslang) can check all of this with
random programs. The test compares the results with a model of their source code,
for the plain modules and for those that its optimizer has changed:

```console
G31_GLSLANG=/path/to/glslang G31_PROGRAMS=1000 cargo test --release \
    -p g31-compiler --lib random_programs_survive -- --nocapture
```

### Secondary command buffers in passes

Draws and clears of a secondary command buffer that continues a pass go into a
[list of its own](../crates/vulkan/src/device/graphics/vk_fast/recorded.rs) (`Inside`). It
knows the subpass, the formats and the number of samples from the render pass
that the application names, but no image. `vkCmdExecuteCommands` adds this list
to that of the pass, which has to be compatible, and limits the draws to the
render area. From there on nothing tells these draws from others. The primary
buffer also keeps the identity of the secondary one, so that it becomes invalid
when that is recorded again. Dynamic rendering takes no secondary buffers, and
no query goes on in them.

`vkcheck parted-` tests this on a board, and `vkcheck -2` puts the commands of
every pass of the other checks into a secondary buffer.

An index into a uniform block or into push constants can be known at run time only,
for elements of any size, columns, rows and single components.
`vkcheck lanes` tests that.

## Compute shaders

The same translator and compiler take compute shaders. A shader can have storage
and uniform buffers, textures, texel buffers, push constants, specialization
constants, also for the size of a workgroup, shared memory, atomic operations,
barriers and any control flow. The [compilers for special forms](#current-scope)
only get what this one refuses: subgroups, device addresses and integers of 8, 16
and 64 bits.

- [Buffers](../crates/compiler/src/glsl/graphics/spirv_glsl/memory.rs) are arrays
  of words in the translated text, and an access has the sum of the offsets that
  the module declares. Accesses outside of a buffer never leave it, whether the
  application has asked for `robustBufferAccess` or not. The shader reads uniform
  buffers from memory, too.
- [Pipelines](../crates/vulkan/src/device/pipeline/general.rs) keep the compiled
  shader and the sets that it reads. The cache of graphics pipelines has them as
  well, on disk too.
- `GRAPHICS_VK_KERNELS` (bit 60) adds the calls to the
  [core](../crates/core/src/graphics/vk_fast/kernel.rs). Dispatches that follow
  each other in a submission go there together, and to the GPU as one chain of up
  to 256 jobs. Each job waits for the one before it, so barriers between them cost
  nothing more.
- The CPU reads the numbers of an indirect dispatch.
- [Storage images](../crates/compiler/src/glsl/graphics/spirv_glsl/images.rs) and
  storage texel buffers are memory for a shader, as
  [in OpenGL ES](architecture.md#images-of-a-dispatch). They work in the 16 formats
  that every device must have, in all shapes, with atomic functions for `r32ui`
  and `r32i`. Texels of such images are always in rows, never compressed. The
  texture unit can still have old texels when a dispatch samples what an earlier
  one of the same chain has stored, so [a new chain](../crates/core/src/graphics/vk_fast/kernel.rs)
  starts there.

A stage can have 16 storage buffers, 12 uniform buffers, 16 textures, 16 samplers
and 16 storage images, in any mixture of sets. Buffers start at multiples of 16
bytes. Workgroups can have 128 threads and share 32 KB, and there can be 65,535 of
them along each axis.

The stages of a draw can have as many buffers. The CPU reads the contents of up to
eight uniform buffers and makes constants of the draw of them, and the shaders
[load all others](../crates/compiler/src/glsl/graphics/spirv_glsl/memory.rs), and all
storage buffers, from memory (`vk_program_buffers`). The pass waits for dispatches
and transfers that write to them. Draws cannot store anything yet, and have no
storage images.

`vkcheck compute- storage-` tests this on a board, most of the dispatches with the
shaders that `glcheck compute-` has.

## Arrays of descriptors

A binding can be an array. Each element is [a binding of its own](../crates/compiler/src/glsl/graphics/spirv_glsl.rs)
for the compiler and the core, with the number of the element in the upper bits
(`NEXT_ELEMENT`), so nothing behind the translation has to know arrays. Shaders
choose elements with constants, as Vulkan 1.0 allows without further features.
Descriptors of a stage count one by one towards its limits.

A layout can bring the samplers itself. [They stay with it](../crates/vulkan/src/device/binding/layout.rs),
the sets have none of their own in these places, and updates leave them alone.

`vkcheck arrays-` tests this on a board, in draws and dispatches.

## Texel buffers

A [view](../crates/vulkan/src/device/texels.rs) of a buffer is a texture with a
single row of up to 65,536 texels. `texelFetch` in all stages reads them where
they are, so whatever the application has written to the memory before the
submission counts. Views start at multiples of 64 bytes, and buffers for them
have the same alignment. There are 43 formats: all that Vulkan asks for, and
the normalized ones of 16 bits. Shaders read whole numbers with
`isamplerBuffer` and `usamplerBuffer`. Compute shaders can also load and store the
texels of a view.

`vkcheck texels- storage-` tests this on a board.

## Copies, updates and fills of buffers

`vkCmdCopyBuffer`, `vkCmdUpdateBuffer` and `vkCmdFillBuffer` are
[dispatches of the core](../crates/core/src/graphics/vk_fast/transfers.rs). So
they stay in flight between the passes, and nobody waits for the GPU. The
commands that follow each other in a submission go there together
(`transfer_vk`). Regions like the rows of a picture, which have the same
distance, become one dispatch. The data of an update goes to the GPU in a
staging buffer. There are eight shaders: for copies and fills, for single words
and whole vectors, and for one piece or several rows.

The CPU takes what it can do at once: copies of up to 4 KiB and writes of up to
64 KiB, if nothing in flight uses the buffers. It also takes copies that do not
have whole words, after everything that is in flight.

`vkcheck transfer- changed overlap-` tests this on a board. `transfer-*` puts
random transfers between passes that draw from the same buffers.

### Copies between images and buffers

An image is a buffer with its texels in rows, so a copy between the two is one of
[several rows](../crates/core/src/graphics/vk_fast/transfers.rs) with a distance
of their own on each side. Offsets, pitches, layers, slices and blocks of
compressed formats make no difference.

Two kinds of images have no such rows: compressed ones, and those with depths and
stencils in one word, of which an upload changes only one. The GPU draws these
texels where they belong. The buffer serves as an image for that if its offset
and its pitch are multiples of 64 bytes. A pass writes whole rows, so a buffer
that receives texels also has to have nothing between them. In all other cases
there is a plane in between.

`vkcheck copy-parts-` tests random copies in both directions on a board, with
13 formats, and with passes that draw to the same image.

## Memory for the CPU

The CPU can map all memory, and the GPU is as fast with one type as with the other.
Writes to the first type go straight to the memory. Reads from there are slow, at
about 100 MB per second. The second one is for what the CPU reads (`HOST_CACHED`).
It is about ten times as fast, but not coherent: `vkFlushMappedMemoryRanges` and
`vkInvalidateMappedMemoryRanges` [bring caches and memory
together](../crates/linux/src/memory.rs). This needs Panfrost 1.6, and older kernels
have only the first type. All buffers and images with linear tiling can use both.

`vkcheck copy-parts-*-cached` tests this on a board.

## Clears of images

`vkCmdClearColorImage` and `vkCmdClearDepthStencilImage` work on any levels and
layers. If a pass can draw to the image, the [clear](../crates/vulkan/src/device/image_ops/clear.rs)
is a pass without draws. The GPU does it in the order of the other passes, and
it leaves a compressed image compressed. A clear of depth or stencil alone
keeps the other. Other images, levels and layers get their texels from the CPU
or the copy job, like an upload.

A pass that loads the image right behind the clear [starts with it](../crates/vulkan/src/device/graphics/vk_fast/resolved.rs)
instead (`start_with`). Barriers and clears of other images may lie between the
two, and the draws must not read the image.

Copies between images with 8 bits for each channel are passes, too, and so are
those between images with depth and stencil. A copy of one of the two leaves the
bytes of the other in the texels as they are (`BLIT_KEEPS`).

`vkcheck clear- starts-` tests this on a board. `starts-*` has random clears,
passes and copies of depths and stencils. The color of a clear has a table of its
own on the way to the core (`GraphicsVkClearWords`), with 32 bits for each
channel. A core without this table gets eight.

## What passes draw to

Passes and blits write [every color format](../crates/core/src/graphics/vk_fast/targets.rs)
that Vulkan asks for, and a few more: normalized numbers with 8 and 16 bits, also
with a sign, RGB565, RGB5A1, RGB10A2, integers and floats with 8 to 32 bits for a
channel, R11G11B10, and sRGB with red or blue first. The tiles hold some of them in
a form of their own, and all others as they are in memory,
[as in OpenGL ES](architecture.md#textures-of-integers). Blending works in all but
the integers.

Images with eight bits for each channel have the shortest ways to the GPU, and only
they can be compressed. All other formats go the way that passes with several
targets take. The colors of clears and borders can be any numbers.

`vkcheck target-` tests each format on a board, with draws, blending, masks and
loads.

## Levels and layers

An image has a layout for each level of each layer. Passes and blits know only
plain images, so they get one level of one layer as an
[image of its own](../crates/vulkan/src/device/image.rs). It shares the memory,
the layout and the count of changes with the whole image, which also keeps it.
So a view of any level and layer can be an attachment. Blits, copies and
resolves take any number of layers, and do them one after the other.

The GPU samples a view of a single layer where it is, like a plain image. For a
view of several layers the core reads back what passes have drawn and makes a
texture of it, which takes much longer.

`vkcheck parts-` tests this on a board.

## Draw-uniform branches

For supported translated fragment shaders, the [variant cache](../crates/compiler/src/glsl/graphics/spirv_glsl/variants.rs)
records at most six binary branch outcomes. Each draw reads current uniform
values and checks the exact comparison or conversion before selecting a
variant. The base program defines descriptor validation and image hazards.
The selected program receives its live values and sampler bindings in link
order. A failed relink, incompatible interface or uncertain condition keeps
the original program. The mesh cache keys include the linked program identity
and the ends of the bound vertex and index ranges.

## Copy destinations and color attachment loads

A successful GPU image blit marks its destination binding and advances
its generation. A compatible sampled view can then reference the live
image plane. The core tracks its reservation through the fragment fence,
including any later writer. One-time buffer uploads can still use the
static texture cache. The `TRANSFER_DST` usage bit alone does not identify
a GPU-rendered copy destination.

A single-sample color `LOAD` pass without depth or stencil can prepend a
nearest preload to its packed draw list. The [coverage check](../crates/core/src/graphics/vk_fast/keep.rs)
uses the union of the application scissors. Direct clip-space XY positions
with a full viewport may further restrict that union to a padded bound of
the validated mesh. Missing or unsupported proofs retain the scissor or
full target. Each selected tile loads its old color, including any gaps or
partially covered edges. Draw order, blending and per-channel masks still
apply to the original geometry. Clear operations and depth initialization
keep their own coverage rules.

## Volume images and depth-only passes

`GRAPHICS_VK_VOLUME` (bit 50) enables single-level 3D images and comparison
samplers. Buffer copies account for every Z slice, including row and image
height padding. A 3D view uses a single surface with an independent slice
stride and W address mode. The fragment compiler preserves the floating-point
Z coordinate for hardware filtering. `OpImageSampleDrefImplicitLod` takes a
separate reference value and returns the scalar comparison result. Linear
filtering performs percentage-closer filtering on the texture unit.

`GRAPHICS_VK_DEPTH_ONLY` (bit 53) accepts a full-area single-sample D24S8
subpass with zero color attachments. Use a depth-aspect view to sample the
result after transitioning to `SHADER_READ_ONLY_OPTIMAL`. The tiles get a
private color without any memory, which nobody stores, see
[passes with depths only](architecture.md#passes-with-depths-only). When the
extent changes, the session retires it before replacing it. A packed depth-only D24S8 pass cannot mix LOAD and CLEAR
across the two aspects.

### Single-sample D16 attachments

`GRAPHICS_VK_D16` (bit 55) selects the native depth format. The ICD requires
that bit, comparison sampling, depth-only rendering and the ordered clear
callback `GRAPHICS_VK_DEPTH_CLEAR` (bit 56) with its complete table prefix.
The ICD then exposes `DEPTH_STENCIL_ATTACHMENT` for optimal 2D
`D16_UNORM` images, including combined `SAMPLED` usage. The image has one
mip, one layer and one sample. Use `DEPTH` for attachment and sampling
views. Stencil load and store operations are ignored. Stencil tests,
transient D16 attachments and multisampling are unsupported. A core with
only bit 50 retains D16 sampling and buffer transfers. The ABI reuses one
reserved byte of `DepthAttachment` for the format tag. Zero keeps D24S8.

The [native frame](../crates/linux/src/triangle/raster.rs) stores Z16 at
two bytes per pixel, with 64-byte row and binding alignment. A 17 × 3 image
uses 192 bytes and a 128 × 128 image uses 32768 bytes. The texture unit reads
the same plane for filtering and depth comparisons. A full-area CLEAR sets
the depth value in the framebuffer descriptor. A LOAD is a triangle in front of
the other draws, whose [shader](../crates/linux/src/triangle/pass/d16.rs) reads
the plane with `texelFetch` and writes it to `gl_FragDepth`. The older encoders
copy the plane on JS1 first. No CPU readback or pixel conversion occurs during
rendering or sampling.

The [host tests](../crates/vulkan/src/device/rendering/tests/depth_only.rs)
check both render-pass APIs, feature negotiation, external shader-read
dependencies, colorless pipeline recording, depth views, suballocations
and view lifetime. The [job tests](../crates/linux/src/triangle/batch/tests/msaa.rs)
verify both job slots and reject altered formats, pitches and spans.

## In-pass attachment clears

The [attachment clear recorder](../crates/vulkan/src/device/rendering/clear.rs)
accepts one `vkCmdClearAttachments` attachment and one or more rectangles
in layer zero. Every nonempty rectangle must lie within the active render
area. A single-sample D16 depth clear in an inline render pass records its
value, framebuffer rectangle and position in the draw stream. The core
checks the complete list and emits scissored depth writes at those positions,
including before the first draw and after the last. These writes use the
pass's original load, store and dependency chain, with color writes disabled.
The callback also handles depth-only passes with zero application draws.
Stencil and packed D24S8 rectangle clears are unsupported.

The color path accepts an RGBA8 or BGRA8 UNORM attachment at index zero
in an inline render pass or dynamic rendering, with one or four samples.

The optional `G31_GRAPHICS_CLEAR` feature (bit 46) appends a callback
after the counted draw table. Each operation copies its rectangle and
logical RGBA bytes at recording. The command stream applies any pending
load clear once, preserves draw order and resolves at the end of the pass.
The [Linux backend](../crates/linux/src/triangle/vertices.rs) preserves all
samples for a partial rectangle using a GPU snapshot and scissored clear
triangles. The queue tracks the full backing range as a color read/write.
The clear ignores the bound pipeline's sample mask.

The [replay workload](../crates/vulkan/src/device/tests/draw/msaa/workload/clear.rs)
submits two primaries in A/B/A order. It clears before and after a draw,
including a single corner pixel, and tests a partial sample mask. The
loader checks the ordered private callbacks. Lavapipe and the separate
board test `device::tests::board::packaged_clear_attachments` compare all
128 pixels and both allocation guards on each replay.

## Partial render areas and scissors

A nonempty render area can start at an offset inside a full-size
framebuffer or dynamic rendering target. Single-subpass general graphics
intersects every static or dynamic scissor with that area while retaining
the original viewport. Whole-surface load operations use LOAD so pixels
outside the area survive writeback. On the single-color linear UNORM path,
a partial CLEAR or DONT_CARE records a GPU rectangle before any draw.
On the general graphics path the area keeps its contents for DONT_CARE, and a
partial CLEAR is the first command of the pass. Clear
rectangles must fit the render area and ignore the pipeline scissor.
At pass end, the optional four-sample resolve
copies only the matching destination rectangle. Both images retain
color-attachment usage, even when their allocation lacks transfer usage.

The optional `G31_GRAPHICS_SCISSOR` feature (bit 47) adds one callback
after the [clear table](../abi/include/g31_core.h). The old prefix and
full-target submission paths are unchanged. Direct and indexed draws
capture the intersection of the scissor and render area in framebuffer
coordinates. An empty intersection skips rasterization and preserves
any pending load. A nonempty partial draw needs the new capability.
Setting a viewport or scissor that the bound pipeline defines statically
requires rebinding that pipeline before drawing, even for the same value
([VUID-vkCmdDraw-None-08608](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdDraw.html#VUID-vkCmdDraw-None-08608)).
The [vertex batch](../crates/linux/src/triangle/vertices.rs) applies
the bounded scissor to the application primitives. Attachment restores
and load clears remain independent of that state.

The [replay test](../crates/vulkan/src/device/tests/draw/msaa/workload/clear.rs)
seeds the four-sample source red and the single-sample destination blue.
A full-image resolve would overwrite the blue border. Static and dynamic
scissors, both UNORM orders, two independently masked four-sample axes
and a single-sample window run through the loader and software reference.
Each replay compares 128 pixels with a geometric oracle and checks both
allocation guards. The loader recorder checks callbacks only.

The staged ICD test `device::tests::board::packaged_partial_area` also
checks simultaneous X and Y clipping with sample mask 5. Its separate
software counterpart is
`device::tests::draw::reference::software_msaa_scissor_edge`. One
Lavapipe configuration included a sample on row 1 above the scissor
starting at y=2. The extra reference keeps the strict geometric check.
A successful pair of axis tests does not establish that result.

The [indexed sampling workload](../crates/vulkan/src/device/tests/draw/sampled/workload.rs)
combines a nonzero render area, static or dynamic scissor, two mip views
and nonzero base vertex and instance values. The application changes
the 16-bit indices between A/B/A submissions of one command buffer.
The loader records the gather offsets and draw parameters. The software
reference and `device::tests::board::packaged_partial_sampled` check both
16×8 output images, including the original border, clear rectangle and
nearest or linear samples. They also check the input data, padding and
allocation guards. This combined case is single-sampled.

## Image event dependencies

The [event recorder](../crates/vulkan/src/device/sync/event.rs) retains
weak binding generations, access and stage masks, queue family indices
and the original subresource ranges. Matching a Sync2 wait checks the
set's exact scope, including remaining-level and remaining-layer sentinels.
The legacy path takes its barriers at `vkCmdWaitEvents`. It checks the
union of the producer stages, including HOST for a prior host signal,
and rejects a mismatched Sync2 set. Both paths attach transitions to the
wait. A queue submission can validate later commands against the projected
layouts of all levels and layers while the wait is blocked. A rejected or
cancelled wait must not publish those layouts.
Queue family ownership transfers remain outside this single-family path.

The [image workload](../crates/vulkan/src/device/tests/draw/events.rs)
uploads a patterned image, sets an event and waits in a second primary
before copying a rectangle onto a blue background. Replaying A/B/A
checks both images, the border, row padding and allocation guards. A
separate loader trace checks the actual G31 command path. Testing on
Lavapipe validates the expected pixels and synchronization rules.

## Draw parameters

The diagnostic graphics device implements `shaderDrawParameters` for
its supported vertex programs. The standalone and Vulkan 1.1 feature
forms require the optional `G31_GRAPHICS_PARAMETERS` callbacks. A disabled
logical device rejects a shader declaring DrawParameters, including on
pipeline cache import. The original graphics table remains 80 bytes.
The extended table adds separate compile and submit callbacks. The shader
program can outlive its input bytecode and is shared across draws.

For `vkCmdDraw` the [command stream](../crates/vulkan/src/device/graphics/draw.rs)
captures [BaseVertex](https://docs.vulkan.org/refpages/latest/refpages/source/BaseVertex.html)
from firstVertex and [BaseInstance](https://docs.vulkan.org/refpages/latest/refpages/source/BaseInstance.html)
from firstInstance. [DrawIndex](https://docs.vulkan.org/refpages/latest/refpages/source/DrawIndex.html)
is zero. Each instance starts again at the same vertex byte offset.
The supported input rate is per vertex. Built-in values retain all 32 bits
until shader conversion. Internal attachment restores, repeated command
buffers, batch splitting and the private tail used for robust vertex fetch
do not change these values.

The [offline compiler tests](../crates/compiler/tests/graphics/draw.rs)
include signed conversion, high instance bits, inactive inputs and exact
VS push locations. The [draw workload](../crates/vulkan/src/device/tests/draw/direct.rs)
spans a 3,072-vertex draw, several instances, empty draws and a short
vertex buffer. The [loader recorder](../crates/vulkan/src/device/tests/loader/graphics/direct.rs)
checks the actual callback arguments. Lavapipe checks pixels independently
in classic and dynamic rendering, with both color formats.

## Indexed triangle lists

`vkCmdBindIndexBuffer` and `vkCmdDrawIndexed` accept unsigned 16-bit and
32-bit indices on the same RG32F triangle path. The maximum advertised
index is 0x00ffffff. Primitive restart, instance-rate vertex input
and `fullDrawIndexUint32` remain disabled.
A signed vertexOffset supplies BaseVertex. The byte offset of the index
binding, firstIndex in elements and batch position each apply once.

Within a single direct, single-slice indexed draw, consecutive instances
of the standard XY pipeline can share the first checked gather. The
[queue](../crates/vulkan/src/queue.rs) resolves each instance and checks
the complete request, both source allocations and the scratch allocation
before reusing that result. All raster commands remain in order. A new
draw, barrier, different command, multi-slice input, indirect command,
sampled pipeline, draw parameters or a source sharing the target
allocation keeps separate gathers. Replaying a command buffer starts a
fresh run. This optimization concerns input preparation only.

The ICD negotiates `G31_GRAPHICS_INDEXED` before accessing the 104-byte
graphics table. Its first 96 bytes retain the draw-parameter ABI.
Each submission resolves both source bindings again. The current alias
check rejects a color target overlapping any part of the vertex binding,
even if the actual indices would use a disjoint subset. Copies and their
INDEX_INPUT dependencies retire before [GPU gathering](../crates/bifrost/src/gather.rs).
The JS1 program loads fresh indices, checks a signed address window and
writes tightly packed XY bits to a 40 KiB private buffer. In robust mode
a missing XY pair reads as zero. An ordinary out-of-bounds lane fails the
submission. [Linux](../crates/linux/src/gather.rs) checks job completion,
guards and per-lane status before passing the stream to the vertex shader.
The CPU never needs to read back either input or the expanded positions.
The queue reuses the stream only after its draw retires.

[Reference replays](../crates/vulkan/src/device/tests/draw/direct/indexed.rs)
change index contents after recording and split a visible quad across a
batch boundary. Each software vector width covers 32 combinations of
features, rendering modes, color formats, index widths and direct or
staged uploads. The loader fixture observes the calls and simulates the
two buffer operations. Only the isolated software ICD checks those pixels
in CI. Real JS1 execution, cache visibility and JM-15 validation still
require the selected board.

### Explicit vertex bindings

`vkCmdBindVertexBuffers2` accepts a byte size or `VK_WHOLE_SIZE`. The
existing single binding can have a zero-length visible interval. Dynamic
stride requires a pipeline declaring `VERTEX_INPUT_BINDING_STRIDE` and
a valid setter. A static pipeline bind invalidates this dynamic value.
Strides in this input profile are zero or four-byte aligned. For dynamic
nonzero stride the complete attribute must fit within one stride.
[Recording tests](../crates/vulkan/src/device/graphics/robust/tests/gather/bind2.rs)
exercise changing and restoring the stride, short attributes, invalid
ranges, aliasing and replay after object destruction.

## GPU indirect triangle batches

The diagnostic ICD supports `vkCmdDrawIndirect` and `vkCmdDrawIndexedIndirect`
for its untextured triangle lists. The core negotiates
`G31_GRAPHICS_INDIRECT` before exposing the 112-byte graphics table. The
104-byte indexed prefix is unchanged. Only providers with this callback
report `multiDrawIndirect` and `drawIndirectFirstInstance`. The
[feature contract](https://docs.vulkan.org/spec/latest/chapters/features.html#features-multiDrawIndirect)
sets the count limit to one without multi-draw support. The diagnostic
limit with support is 64 records.

With the 120-byte `G31_GRAPHICS_COUNT` table and an enabled
`drawIndirectCount`, the core [array](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdDrawIndirectCount.html)
and [indexed count](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdDrawIndexedIndirectCount.html)
commands retain a second four-byte span. Recording checks the complete
`maxDrawCount` argument extent and stride, then bounds the schedule by
the diagnostic limit. Each GPU invocation compares the count with the
original ordinal before its first command load. Disabled slots redirect
that load to an immutable zero record inside the private job. The count
may lie in argument padding or in a separate allocation. Independent
[decoder tests](../crates/bifrost/tests/draw_indirect/count.rs) inspect
all addresses, including redirected index and vertex reads.

The [recorder](../crates/vulkan/src/device/graphics/indirect.rs) retains
the argument BO, its 16- or 20-byte span, the source bindings and the
command ordinal. It neither maps the arguments nor caches their contents.
An empty API call records no draw and leaves the load clear pending.
A nonempty call reserves eight slices per record, even if its device
arguments turn out to be empty. This experimental budget covers four
instances and 1,024 complete triangles per instance, with up to two
unused trailing vertices. Nonempty requests exceeding the budget fail
at retirement. This limit and the cost of empty slots preclude a general
Vulkan version or performance claim.

| Samples | First slice | Second slice | Reserved restore triangles |
| --- | ---: | ---: | ---: |
| 1 | 3,066 vertices | 6 vertices | 2 |
| 4 | 3,048 vertices | 24 vertices | 8 |

A [v7 JS1 program](../crates/bifrost/src/draw_indirect.rs) owns one
physical triangle per invocation. Before reading any application index or
position it selects a legal address or a private zero pair. It writes the
XY stream, one status per triangle and only the live base values. DrawIndex
comes from the original ordinal, including skipped records. Empty slots
turn both the vertex and tiler job into NULL. Clearing the source vertices
alone would still allow a shader to produce visible geometry.

The [Linux path](../crates/linux/src/triangle/batch/draw.rs) checks the
graph before arming the private geometry and uploading it once. It waits
for successful helper retirement and validates the private writeback
before submitting geometry, then links fragment work to that geometry.
An absent audit, damaged guards, a missing status or device loss prevents
successful completion. The progress thread reuses immutable checked
chains and validates the actual BO handles, generations, addresses and
sizes again before each kernel submission.

The [shared-secondary test](../crates/vulkan/src/device/tests/draw/direct/jm.rs)
records two dependent compute producers, a device event and an indirect
draw per primary. Two primaries reuse a simultaneous-use secondary on one
queue. The active slot alternates over three paired submissions. In the
counted variant a zero count leaves a fully visible decoy command in the
argument buffer. Executing it would overwrite the clear. Each variant
runs 78 simulated loader fences and checks 768 Lavapipe pixels per vector
width. A [test observer](../crates/vulkan/src/queue/sealed.rs) hashes the
G31 secondary at recording and checks it after each pair. The digest
includes local object identities, push bytes, ranges and event scopes.
Only equality within that recording is meaningful. It excludes GPU data,
live descriptor contents and queue state. The [multi-draw reference](../crates/vulkan/src/device/tests/draw/direct/indexed/indirect.rs)
additionally compares fixed and GPU-counted calls on Lavapipe.
These software references alone cannot establish NULL-job behavior or
coherency on physical hardware.

### GPU command producers

The optional `G31_COMPUTE_SCATTER` suffix supports a single direct
invocation over one storage buffer. The [SPIR-V frontend](../crates/compiler/src/spirv/scatter.rs)
accepts static word addresses, equality, selection, guarded stores and
bounded structured branches. Reads and writes must be disjoint. Limits
are 256 nodes, 64 destination words, 4 KiB of addressed storage and
64 bytes of push constants. Cache imports recompile the module.
The caller must supply the full reflected range, including on robust
devices. Larger grids and indirect dispatch of this profile are rejected.

The [Bifrost program](../crates/bifrost/src/scatter.rs) evaluates live
inputs on each submission. Its temporary values and the sink for inactive
stores live in a separate private allocation. The draw helper consumes
the resulting records after the compute dependency, with no host patch
of the argument or count words.

On Linux AArch64 the ignored [board tests](../crates/vulkan/src/device/tests/board.rs)
require a staged diagnostic package and the system Vulkan loader. Set
`G31_DIAGNOSTIC=1`, point `G31_RENDER_NODE` at the selected render node,
set both `VK_DRIVER_FILES` and `VK_ICD_FILENAMES` to the same absolute
staged JSON path, and set `VK_LOADER_LAYERS_DISABLE=~implicit~`. Use the
staged library directory and clear display, preload and layer overrides.
Run the exact test `device::tests::board::packaged_producer` with
`--ignored --exact --test-threads=1` before
`device::tests::board::packaged_indirect_draw`. Require exactly one
passing test per invocation to catch an empty filter.
The first checks six command buffers with three changing phases each,
including all 80 words and guards. The second also checks rendered pixels,
timeline progress and both fixed and counted commands. The diagnostic
device continues to report API version zero.

## Robust buffer access

The diagnostic device reports `robustBufferAccess` through both base
feature queries. Each logical device opts in independently. The two
descriptor indexing property structures report
`robustBufferAccessUpdateAfterBind`. A late binding is resolved again
at admission. Range changes cannot alter an already admitted command.
An indirect dispatch reads its three counts on the GPU when it executes,
including on replay.

| Resource | G31 policy |
| --- | --- |
| Uniform buffer | Resolve the live binding and the dynamic offset first. Substitute zero for a 32-bit load that does not fit completely. Read valid words after preceding work retires. |
| Storage buffer | Keep every complete word at its original address. Incomplete or out-of-range operations use zeroed private storage. A partial record can retain some fields. In-range atomics still target the actual flag. |
| Vertex buffer | The current vertex interface has one RG32F attribute. A missing or incomplete pair supplies two zeroes. Complete triangles keep their original layout. |
| Physical storage pointer | The explicit address registration and lifetime checks continue to apply. The pointer has no descriptor length. |

A positive descriptor length can cover only one, two or three bytes.
Zero length, invalid binding, stale allocation and a dynamic shift outside
the original buffer still fail. The complete indirect command must fit.
Declared uniform blocks must fit the device limit even when the shader
reads only a small prefix. The caps are 16,384 bytes for uniform buffers
and 256 for inline blocks. The implementation makes no claim for
`robustBufferAccess2`, null descriptors, index fetches or image robustness.

The [G31 guard encoder](../crates/bifrost/src/robust.rs) compares global X
to a word-specific limit before selecting the final address. For a
descriptor length L, record stride S and field displacement k, the limit
is `floor(L/S) + (k + 4 <= L % S)`. The condition remains valid even if
an unused intermediate address would have wrapped at 4 GiB. The current
programs have independent rows and never observe the total grid size.
The backend can drop whole groups past the descriptor while preserving
the last participating group's full local size, lane masks and election.

The [Linux backend](../crates/linux/src/records/robust.rs) provides a
private zeroed scratch allocation of 64 rows per guarded job. Up to
64 consecutive invocations can need it. Their low six X bits uniquely
select the temporary rows. The submission graph checks the embedded
addresses, complete executable image and prefetch tail against the actual
allocations. Programs containing a scratch address never enter a shared
template. The two phases of a visibility dispatch keep their fence
dependency, write reservation and failure handling. Full ranges use the
existing job encoders. The `G31_COMPUTE_ROBUST` ABI tail takes an exact
byte range while retaining the original compiler tokens and the first
232 bytes of the compute table.

The [vertex path](../crates/vulkan/src/device/graphics/robust.rs) uses
a GPU fill and at most two eight-byte GPU copies to assemble one boundary
triangle in a private 24-byte buffer. A submission can reuse this buffer
only after the preceding draw retires. The queue counts the extra work
against its command budget. Vertices may share an allocation with a
disjoint color target. Overlap with a written plane still fails. The
current vertex shaders have no side effects, so an entirely missing
suffix cannot create additional coverage. Load clears still execute.

The [compute workload](../crates/vulkan/src/device/tests/compute_cases/robust.rs)
checks all supported descriptor-based compute profiles, static and
dynamic offsets, short uniforms, late rewrites and 3 → 4 → 0 indirect
replay. The [vertex workload](../crates/vulkan/src/device/tests/draw/robust.rs)
uses complete, missing, partially present and empty input with both
rendering modes. The system loader checks dispatch and transfer arguments.
The independent software ICD may choose other results permitted by
[Vulkan robust buffer access](https://docs.vulkan.org/spec/latest/chapters/shaders.html#shaders-robust-buffer-access).
The tests count those differences separately, always check memory outside
the binding, and require strict G31 results on the opt-in board path.
Physical instruction execution, hardware scheduling and CTS remain open.

## Pipeline caches and Vulkan 1.3 object features

The [shared workload](../crates/vulkan/src/device/tests/promotion.rs)
runs through the system loader and independently on Lavapipe. The device
reports the following features through the aggregate Vulkan 1.3 structure
and their individual feature structures. Device creation records the
requested subset.

| Feature | Behavior checked |
| --- | --- |
| `maintenance4` | Pre-creation buffer and image requirements agree with ordinary queries, including dedicated allocation hints. Sparse image queries return zero entries. The tests release the original pipeline layout, specialize `LocalSizeId` to 1, 7 and 13, and use a vec4 vertex output with a vec3 fragment input in both render modes. |
| `privateData` | Two independent slots hold 64-bit values for a device, queue, buffer, image and pipeline cache. Values start at zero. Object destruction, implicit pool release and slot destruction remove the appropriate data before address reuse. |
| `pipelineCreationCacheControl` | Compute and graphics batches support fail-on-compile-required and early return. Empty caches, hits, merge, partial output, import, feedback and lifetimes are checked. Both the cached draw and the cached compute dispatch run after destroying the cache. |

All commands of Vulkan 1.0 have an entry point. No resource is sparse: queries
for sparse memory return nothing, and `vkQueueBindSparse` accepts only empty
binds, whose semaphores and fence take their turn.

Memory requirement queries use the same validation and layout calculations
as resource creation. The new query commands work independently of shader
feature enablement. Within the supported shader subset, enabling maintenance4
also allows missing push words and matching a wider floating-point vector
output to a narrower input at location zero.

### Program reuse

The [cache](../crates/vulkan/src/device/cache.rs) stores immutable compiled
programs. The key contains the complete per-stage SPIR-V, stage identity,
entry names and sorted specialization values. The compiler operates only
on these inputs. Pipeline creation rechecks resource layouts, reflected
bindings and fixed state on every request. Cache hits produce independent
pipeline handles. The reported creation feedback measures whole-pipeline
time. Per-stage feedback stays invalid.

The cache format records whether the accepted module needed the optional
scatter compiler. A provider without that suffix can skip those entries
and retain other inputs, even for an unbranched program with a single
store. The tag can only exclude a record. The parser checks the digest,
sizes and duplicate keys before filtering, and every retained input
must compile again on the receiving device.

Each cache holds up to 128 programs and 8 MiB of encoded inputs. A pending
compilation uses its own synchronization cell. Other keys can proceed in
parallel. A fail-on-compile-required request returns immediately on a miss.
Applications can merge caches on the same logical device or export a
version-one Vulkan header and complete records. A short output can be
imported again. The cache UUID includes the GPU product, revision, build
target, compiler sources and format version. The private graphics table
requires `G31_GRAPHICS_REVISION` before reading the new revision callback.

### Disk warmup

With an existing private, absolute `XDG_CACHE_HOME`, a diagnostic device
can prewarm its internal cache for pipelines created without a Vulkan
cache handle. The [file layer](../crates/cache/src/lib.rs)
separates applications using executable path, user and group, Vulkan
application and engine metadata, and available Flatpak or Steam IDs.
The folder has to belong to the user and be closed to others. The way to it
may lead through links and through folders that the user cannot list, as on
Gizlet OS.
It keeps four generations per application under `g31-vulkan`. Shutdown
writes a temporary file, synchronizes it and atomically replaces the old
generation. Missing directories, read-only storage, write contention
and write failures still allow in-memory compilation.

Both disk warmup and application imports validate the header, lengths,
SHA-256 and record structure. They recompile the retained inputs using
the current feature gates. External bytes never become GPU instructions
directly. A single background worker handles internal warmup and stops
at device destruction. Only an application cache hit sets the Vulkan
application-cache feedback bit.

`cargo xtask probe-vk-commands` also launches seven isolated processes.
They check cold creation, application and revision separation, warm
lookup, damaged input, recovery and memory-only use. Logged preload
times include opening storage and joining the warmup worker for the
test. They are host observations and cannot establish a frame-time gain.

## Sampled images and blits

The [SPIR-V linker](../crates/compiler/src/glsl/graphics/spirv.rs) accepts
one combined 2D sampler and a single implicit-LOD lookup in the fragment
stage. The vertex shader computes a smooth vec2 from its position. The
pipeline checks the reflected set and binding against its layout. A set
can hold a combined sampler alongside compute uniform bindings. The sampler
may be immutable. Ordinary updates
invalidate recorded uses. With sampled-image update-after-bind enabled,
the queue resolves the latest view and sampler at admission and checks
every visible mip against its projected layout. The submission retains
the bound storage until its fence retires.

| Optimal 2D sampling and blit sources | Formats | Limits |
| --- | --- | --- |
| RGBA8 and BGRA8 | UNORM and sRGB, 4 total | The two UNORM formats also allow linear tiling and blit destinations |
| BC1 through BC5 | 12 variants | BC6H and BC7 are unavailable, so the BC family feature stays off |
| ETC2 and EAC | 6 ETC2 and 4 EAC variants | Enable `textureCompressionETC2` |
| ASTC LDR | 14 footprints in UNORM and sRGB | Enable `textureCompressionASTC_LDR` |

The [format table](../crates/vulkan/src/device/image/format.rs) controls
both queries and image creation. The sampled sources support nearest and
linear filtering. Optimal images can have several mips, each with its own
64-byte-aligned row pitch. Buffer copies preserve compressed bytes and
permit partial blocks only at image edges. The two blit commands accept
scaling and reversed axes. Shared allocations require disjoint source
and destination levels across all regions in a single command.

The `G31_GRAPHICS_SAMPLED` flag guards reflection, draw and blit callbacks.
Native sampling uses the original allocation. If the device lacks a block
format, the [core](../crates/core/src/graphics/sampling.rs) decodes into
temporary storage and uploads a private texture for GPU sampling.
A process-wide 96 MiB budget covers CPU staging and live fallback uploads.
Compressed sampling and transfer sources are capped at 2048 by 2048 with
up to 12 levels. This bounds one worst-case decode. Concurrent fallback
uploads still compete for that budget.

The [workload](../crates/vulkan/src/device/tests/draw/sampled.rs) uses a
9 by 5 image, a 4 by 2 mip, two sampler views, pitched block transfers
and a flipped, scaled blit with an untouched border. The system loader
recorder checks all 54 formats in both rendering modes. It also checks
descriptor replacement after recording and a vertex buffer sharing a
disjoint allocation with a color target. The separate Lavapipe check
requires the four unpacked formats and twelve BC formats. It reports
unsupported ETC2, EAC and ASTC cases individually. A separate pass uses
the Rust decoders for all 50 compressed formats and has Lavapipe sample
and blit the resulting unpacked textures. Expected colors come from
the source block endpoints. These checks cover the decoded values and
software rendering. Skipped direct formats contribute no compressed
sampling evidence. Native G31 pixels still need board tests.

### Images on the boards

What has been said so far is about the diagnostic path. On a board,
[one table](../crates/vulkan/src/device/image/format.rs) says for each format how
many bytes a texel has, and whether shaders, filters, blits, passes and depth tests
can use it. All formats that Vulkan 1.0 asks for can be sampled, also integers,
half floats, shared exponents and depths, and all compressed formats that the GPU
knows. Images can have one, two or three dimensions, 256 layers and all their
levels, and views can be cubes. Images with linear tiling have a single level and
layer, in all formats for plain colors, and can be used like the others.

An image with `VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT` can have views in all formats
with texels of the same size, for lookups and for passes. Each of them is an
[image of its own](../crates/vulkan/src/device/image.rs) that shares the memory.

Shaders read the texels
[where the application has them](../crates/core/src/graphics/vk_fast/textures.rs):
the descriptor names the rows of each level, layer and slice. Nobody waits for the
passes or copies that have filled the image. Rows are slow for the texture cache,
though. If an image in a format of eight bits has been the same for four passes, it
seems to be complete, and gets a copy in tiles with the smallest texels that have
room for its colors. The CPU makes these copies, so each pass starts at most a
megabyte of them, or one larger image. Images that are shown once or change again
and again never get one. The next change of an image drops its copy. A large image in
RGBA8 gets [a compressed copy](architecture.md#textures-that-stay-the-same) instead if
its texels are easy to compress.

Images in RGBA8 and depths with 24 bits are compressed if nothing speaks against
it. Lookups read them like that. If such an image turns out to need rows, for views
in another format for example, the GPU
[takes it apart](../crates/core/src/graphics/vk_fast.rs) behind all commands that
have used it so far (`image_to_rows`).

Depths in `D16_UNORM` and `D32_SFLOAT` are compressed as well if an image is only drawn
to and looked up, as a shadow map is (`mark_compressed_depths`). Copies need the rows of
all others. `vkcheck shadow-` draws to all and to a part of such an image and looks at
every texel.

A sampler can take its coordinates in texels, look up to 16 times along the longer
side of a pixel, and mirror a texture once. `vkcheck sampler-` tests these three.

`sampler2DMS` reads single samples of a color target with four samples, which lie
side by side in memory. Without a level of detail, such a lookup is
[a fetch with the number of the sample](../crates/compiler/src/glsl/graphics/spirv_glsl.rs).

A blit is a draw that samples the source in the same way, so it reads every format
that a shader can read with a filter. Its target is one that a pass could have.
If a blit scales a volume in depth, each slice of the target is a
[draw that reads the volume](../crates/core/src/graphics/vk_fast/mix.rs) at the
place in between.

Copies between a compressed image and a plain one take a block as a texel of the
same size, in both directions.

Depths with 24 bits take the first three bytes of a word. `D24_UNORM_S8_UINT` has
the stencil in the last one, `X8_D24_UNORM_PACK32` has nothing there. Copies of the
depth or the stencil of such an image
[leave the other one as it is](../crates/core/src/graphics/vk_fast.rs): a blit with
a mask brings the bytes to the image from a plane in between.

`vkcheck image- blit-from- samples4- depth- owndepth-` tests all of this: each
format, five shapes in nine formats, and copies of depths and stencils.

## Imageless framebuffers

The diagnostic graphics path exposes `imagelessFramebuffer` through both
the Vulkan 1.2 and standalone feature structures. It is disabled at device
creation unless requested. This uses the promoted commands and makes no
extension or API version claim.

An [imageless framebuffer](../crates/vulkan/src/device/rendering/framebuffer.rs)
retains its pass compatibility and per-slot requirements. No image has to
exist at framebuffer creation. Both render pass begin commands select views
by attachment index for that recording. Reusing the framebuffer cannot
redirect an already recorded draw. A compatible pass may supply different
load, store or layout choices. The accepted scope is one full-size, single
layer RGBA8 or BGRA8 UNORM target with one or four samples and an optional
single-sample resolve. Images have immutable formats. An explicit nonempty
image format list must contain exactly the image format. Empty attachment
metadata, mutable images and additional layers are unsupported.

The [rotation test](../crates/vulkan/src/device/tests/draw/imageless.rs)
creates the framebuffer first, records the last pass first and submits A,
B and A in order. For four samples the resolve is attachment zero. The
loader verifies buffer identities, offsets and clears. Lavapipe checks
pixels and guards, including that B survives the final draw into A.

## Images with four samples

All formats for colors and depths can have four samples, with layers as well. The
samples lie in four planes behind each other. A pass loads, clears and stores them
like others, and shaders read single ones.

If a pass draws to an image with four samples that nobody needs later, and resolves
it into another one with eight bits for each channel, the tiles write the mean
themselves. In all other cases a
[draw behind the pass](../crates/core/src/graphics/vk_fast/mix.rs) reads the four
samples of each pixel and writes their mean, or the first one of integers. This is
also what `vkCmdResolveImage` does. It is in line with the other commands, and
nobody waits for the GPU.

The rest of this section is about the older paths for a single color.

### Four-sample color and D24S8

The general Vulkan draw path negotiates `GRAPHICS_VK_MSAA` (bit 49)
with the core. With this callback, a full-area render pass can use one
four-sample RGBA8 or BGRA8 UNORM color attachment, matching D24S8 and
an optional one-sample color resolve. Both attachment images may be
transient. Depth storage occupies four pitched planes, with an aligned
byte offset in a separate BO. Multisample depth sampling, transfers,
depth resolves and sample shading remain unsupported.

The [Vulkan pass recorder](../crates/vulkan/src/device/rendering/tests/msaa/depth.rs)
checks both render-pass APIs, color and depth clears, per-draw masks,
alpha-to-coverage, blend state and the resolve order. Eligible clear passes
use packed draw lists. With `GRAPHICS_VK_TILE_RESOLVE` (bit 54), a full
packed pass with discarded, transient color and optional discarded,
transient D24S8 can average four tile samples directly into a separate
single-sample linear or AFBC destination. The hardware keeps depth and
stencil on chip. All three images retain their write leases and predecessor
fences. Queue admission still checks both recorded operations, their
layouts and lifetimes. The queue consumes the adjacent resolve only after
the core acknowledges direct submission.

Loads, restores and shapes that cannot use packed draw lists use the
streamed renderer. A layered render job
writes the four color and depth samples. The queue retires its writes
before the GPU resolve reads the four color planes and averages them at
writeback. A subsequent `LOAD` restores individual samples from a GPU
snapshot. Older cores keep the original Vulkan ABI and color-only resolve.

The diagnostic device accepts optimal RGBA8 and BGRA8 UNORM color
and transfer images at one or four samples. Linear transfer and presentation
images stay single-sampled. Image requirements include the complete
padded storage of all four planes. Optimal tiling exposes no subresource
row layout to the application.

Render pass versions one and two and dynamic rendering can average four
samples into an independent, same-format single-sample image. Layout
transitions and recorded references cover both attachments. The resolve
follows the last draw or deferred load clear and precedes final layout
transitions. A later draw restores the previous samples individually.
The vertex path records the sample mask and supports alpha-to-coverage at
four samples. The private `G31_GRAPHICS_MSAA4` capability guards the two
appended GPU callbacks.

The [reference workload](../crates/vulkan/src/device/tests/draw/msaa.rs)
renders to the same four-sample image twice, resolving into two distinct
targets. Lavapipe and the validation layer check both rendering styles,
both channel orders, pixel coverage, alpha, unchanged padding and the
contents of the first resolve after the second. A separate loader
recorder checks the G31 draw arguments and command order. Native G31
sample coverage and timing remain unverified.

`vkCmdResolveImage` and `vkCmdResolveImage2` record their regions by value.
Each nonempty 2D region needs matching formats, a four-sample transfer
source and a single-sample transfer destination. The device validates
both origins and the full suballocation ranges, including row padding.
The `G31_GRAPHICS_RESOLVE_REGIONS` ABI tail passes each region to the core.
For partial resolves a [private single-sample image](../crates/linux/src/triangle/pass/msaa/region.rs)
holds the full source reduction. A dependent GPU copy writes just the
selected runs of bytes in the destination. The intermediate costs one
additional source-sized image per active region. Its performance on
the handhelds remains unmeasured.

The [region workload](../crates/vulkan/src/device/tests/draw/msaa/workload/regions.rs)
uses two rectangles, unequal source and destination sizes and nonzero
origins. Both API forms run on both channel orders. The software check
verifies the untouched pixels and padding alongside the resolved pixels.
The loader trace verifies the copied region data after the caller has
overwritten its original arrays.

## Timestamp queries

The diagnostic ICD supports timestamp pools with up to 65,536 slots,
host and queue resets, both timestamp write commands, host results and
buffer copies. `hostQueryReset` must be enabled through the standalone
or Vulkan 1.2 feature structure before calling `vkResetQueryPool`.
`vkCmdWriteTimestamp2` requires synchronization2. Pipeline statistics and
calibrated timestamp extensions remain unsupported.

### Device clock

The optional `G31_COMPUTE_TIMESTAMP` tail follows the workgroup table.
The [Linux backend](../crates/linux/src/timing/marker.rs) checks the
device and kernel interface, counter frequency and advancing system
counter at open. Missing support or an older core leaves
`timestampValidBits` at zero. A device without a clock can still create
and reset a pool. It cannot record timestamp writes.

The single hardware queue exposes the low 36 bits when the clock is
available. The implementation uses the minimum nonzero width allowed
by [Vulkan](https://docs.vulkan.org/refpages/latest/refpages/source/VkQueueFamilyProperties.html)
and checks the sample in the low 56 bits of the
[Arm system counter](https://github.com/torvalds/linux/blob/master/drivers/clocksource/arm_arch_timer.c#L63-L76).
The [Panfrost frequency](https://github.com/torvalds/linux/blob/master/drivers/gpu/drm/panfrost/panfrost_drv.c#L95-L106)
determines `timestampPeriod` in nanoseconds per tick. Query results
contain raw ticks. Compute elapsed ticks modulo the reported width
within an ordered, unambiguous interval.

The timestamp job uses JS1 WRITE_VALUE with the per-submit clock
requirement. The driver dedicates a buffer and job to each marker.
It checks the successful fence, completed header, destination, guard
bytes and clock interval before publishing the GPU-written value.
Kernel clock reads bound that interval. They cannot supply a missing
GPU result. This path still needs real G31 execution, including long
JS0 fragment work and the full CLOCK-23 checks.

### Reset, visibility and replay

The [queue](../crates/vulkan/src/device/sync/query/state.rs) reserves
slot transitions on every submission, including secondary replay.
Rejected submissions unwind their reservations. A pending queue reset
leaves the prior result visible until execution reaches the reset.
Host reset takes effect immediately on an idle range. Recording an
in-pass timestamp flushes a deferred load clear once. The queue waits
for preceding operations to retire before issuing the marker.

The [result layout](../crates/vulkan/src/device/sync/query/layout.rs)
uses 32- or 64-bit words, optionally followed by same-width availability.
A host read without WAIT preserves unavailable result words in this
implementation, clears their availability and returns `VK_NOT_READY`.
Portable consumers must use the availability or return status before
reading a result. GPU copies require earlier writers and preserve
destination padding. Both paths accept a byte range ending exactly at
the last result. The [Vulkan query rules](https://docs.vulkan.org/spec/latest/chapters/queries.html#queries-timestamps)
also allow equal timestamps.

The [shared workload](../crates/vulkan/src/device/tests/timestamp.rs)
submits 21 compute dispatches in three feature configurations. Nine
reads use WAIT before waiting on the fence. Two additional graphics
submissions bracket load clears and draws in classic and dynamic rendering.
Each also checks the legacy and synchronization2 HOST pseudo-stage. HOST
requires [no queue capability](https://docs.vulkan.org/spec/latest/chapters/synchronization.html#synchronization-pipeline-stages-supported).
It uses the same device clock. These extra markers are excluded from the
draw ordering comparison.
The loader injects known clock values and records transfer payloads.
Lavapipe independently checks the pixels, compute output, copied query
bytes and guards at two software vector widths. Neither source measures
G31 performance.

## Queries that count samples

`GRAPHICS_VK_COUNT` (bit 58) adds a table with
[counters](../crates/core/src/graphics/vk_fast/count.rs) and a call for passes
whose draws add to them. A [query](../crates/vulkan/src/device/sync/query/samples.rs)
of the type `OCCLUSION` gets a new counter each time a submission begins it.
So a query that is used in every frame never makes one frame wait for the one
before. The counts are exact, with four samples too, and `occlusionQueryPrecise`
is reported.

The queue goes through resets and ends in the order of the commands while it
hands the passes to the GPU. After an end the query has its counter, which knows
by itself when the passes are done. `vkGetQueryPoolResults` asks the counters.
`vkCmdCopyQueryPoolResults` is work for the CPU and waits for everything in front
of it. A query must begin and end in the same subpass, or
outside of all passes. Commands of secondary buffers inside of a query are
refused.

`vkcheck query-` tests this on a board.

## Direct vector compute

The optional `G31_COMPUTE_VECTOR` bit 52 appends a 40-byte tail to the
456-byte `G31_COMPUTE_SCATTER` table. The callbacks compile a vector
program, check the required SSBO span for an exact XY grid, submit the
job, release the token and query the full-register workgroup limit.
The [SPIR-V reader](../crates/compiler/src/spirv/vector.rs) accepts one
GLCompute entry, nonrecursive single-use helpers and one std430 vec4
runtime array. A single vec4 UBO and a write-only RGBA8 storage image
are optional. The [fixtures](../crates/compiler/tests/shaders/vector/README.md)
include private entry-wrapper variables and shared-array initialization.

With the complete compute table, native Vulkan image support, transfers
and 64-lane hardware residency, the diagnostic device reports a maximum
of 65,535 × 512 × 1 groups, at most 64 × 64 × 1 on individual local axes
and at most 64 total invocations. The local and group coordinates must fit
the 32-bit v7 invocation field. One workgroup can use 1 KiB of shared
storage. The original scalar and indirect paths retain their X-only limits.

One storage image binding can accompany the SSBO and dynamic UBO. The
image must be an optimal `R8G8B8A8_UNORM` 2D resource of at most 4096 ×
4096, one mip, one sample and one layer. Transfer and sampled uses are
permitted. The view uses identity swizzles and `GENERAL` layout at the
write. [Replay](../crates/vulkan/src/device/pipeline/vector.rs) checks
the complete descriptor span, rejects out-of-bounds writes and retains
the backing allocation. The worker publishes the new texture generation
after successful fence completion. The host tests cover descriptor
revision, dynamic offsets, skipped transitions and stale storage views.

## Zero-initialized workgroup memory

The diagnostic compute path accepts a [shared array exchange](../crates/compiler/tests/shaders/workgroup/README.md)
with a single explicitly zero-initialized uint per local invocation.
Local X can be 1 through 64. The first word of each output row records
the reversed peer's initial value. The next records that peer's global X
plus a 32-bit bias. The two observations are separated by a barrier,
a write by each invocation and a second barrier. The [SPIR-V checks](../crates/compiler/src/workgroup.rs)
require the declared initializer, matching specialized extents, full
workgroup scope and the required memory semantics.

The optional `G31_COMPUTE_WORKGROUP` table extends the robust compute
prefix. An older core can still serve the earlier commands. The ICD
reports `shaderZeroInitializeWorkgroupMemory` and at least 256 bytes of
shared storage only with the complete table and a device limit of at
least 64 invocations for this program. The feature must be enabled at
device creation. A specialization using `LocalSizeId` also needs
`maintenance4`. These checks apply when importing cache entries too.

The [Linux submission path](../crates/linux/src/records/workgroup.rs)
uses the shader core mask and thread properties to size the private
workgroup allocation. Physical slots can be reused within one dispatch.
The [v7 program](../crates/bifrost/src/workgroup.rs) therefore starts
every group with cooperative zero stores and a barrier before the first
peer read. Short SSBO ranges keep all lanes of each participating group.
Guarded output stores can use a separate private allocation after all
three barriers. The job retains both allocations through retirement.

The [workload](../crates/vulkan/src/device/tests/compute_cases/workgroup.rs)
checks 12 modules, both feature forms and command replay through the
loader and independently on Lavapipe. Each software width runs 1,170
ordinary and 1,752 robust dispatches. The 582 short spans have a second
CPU check when the reference device exposes `VK_EXT_robustness2`.
G31 does not expose that extension. Physical scheduling, shared-memory
visibility and pixel or compute results on a handheld remain unverified.

## Compute subgroups

The diagnostic G31 device reports a fixed subgroup size of four for
compute and exposes BASIC and BALLOT operations on that stage. Its Vulkan 1.1
properties match the standalone subgroup properties. Its Vulkan 1.3
properties match the standalone size control properties. With a maximum
of 64 X invocations, a workgroup can contain up to 16 subgroups.
These limits are specific to this diagnostic device. The
[Arm G31 counter guide](https://arm-software.github.io/libGPUCounters/mali-g31_counter_reference.html)
describes a four-thread hardware warp. Other Bifrost GPUs may differ.

The [stage checks](../crates/vulkan/src/device/subgroup.rs) apply on
every creation, including reuse of previously compiled code. The fixed
width means these options never select a different executable.

| Stage option | Enablement and checks |
| --- | --- |
| No size option | BASIC compute instructions do not require either optional device switch. A partial last subgroup is legal. |
| Required size | Enable `subgroupSizeControl`. Only the compute stage and size 4 are accepted. Reject duplicate requests and combinations with varying size. |
| Varying subgroup size | Enable `subgroupSizeControl`. The minimum and maximum remain 4. |
| Full subgroups | Enable `computeFullSubgroups` independently. Require a compute stage and a multiple of four X invocations after specialization. |

See the [pipeline stage rules](https://docs.vulkan.org/refpages/latest/refpages/source/VkPipelineShaderStageCreateInfo.html)
and the [full subgroup rules](https://docs.vulkan.org/spec/latest/chapters/shaders.html#shaders-full-subgroups).
The driver checks the final grid for ordinary compute, physical pointers,
release and acquire programs and the new subgroup programs. It honors
`LocalSizeId` with `maintenance4` and specialized `WorkgroupSize` in the
[legacy subgroup fixture](../crates/compiler/tests/shaders/README.md#compute-subgroups).

The [compiler](../crates/compiler/src/subgroup.rs) accepts a straight-line
program writing size, count, workgroup-relative subgroup ID, hardware lane
and election to one storage record per invocation. The 32-byte stride
includes three untouched words. A restricted set of subgroup barriers is
accepted only for ordered, disjoint writes with no external load or branch.
The Vulkan memory model variant requires its own feature. The
[JS1 program](../crates/bifrost/src/subgroup.rs) uses local and global X
preloads, the hardware lane ID and a four-lane active mask. Bit reversal
and leading-zero count select the lowest active lane. Submission uses
the negotiated `G31_COMPUTE_SUBGROUP` tail of the core ABI. The first
152 bytes of the table remain unchanged.

The [shared workload](../crates/vulkan/src/device/tests/subgroups.rs)
specializes every X size from 1 to 64. It replays indirect commands with
zero, partial and full dispatch counts. The loader verifies the ABI calls.
An independent negative test on the recorder expands an indirect dispatch
from three to four groups with space for only three in its descriptor.
The backing allocation is large enough for four. The helper must suppress
the unsafe consumer and the fence must report failure.
The [readback checks](../crates/vulkan/src/device/tests/subgroups/output.rs)
track unique lanes, the elected lane and all padding without assuming
that the local X order is the physical lane order. The reference probe
starts Lavapipe separately at 128 and 256 vector bits and checks that
the observed subgroup sizes are four and eight respectively. Each of
these processes disables Mesa's shader disk cache to prevent a program
compiled with one vector width from being reused with the other.

The [Linux submission layer](../crates/linux/src/records.rs) lazily retains
up to sixteen immutable subgroup code templates, one per possible subgroup
count, and four templates for release and acquire steps. The job,
executable BO and output addresses remain private to each dispatch. The
backend verifies the complete staged code and control graph on every use.
Programs with caller-selected XOR constants use separately generated code.

The ignored [CPU comparison](../crates/linux/src/records/tests/templates.rs)
measures staging, job construction, descriptor validation and address
graph checks. It uses synthetic mappings and excludes allocations on
the GPU, kernel calls and waits. Its test-only selector accepts
`G31_RECORDS_ARM=A` for fresh encoding and `G31_RECORDS_ARM=B` for
reuse. With the selector unset, it alternates both paths.

```console
cargo test --release --offline --locked -p g31-linux --lib -- --ignored --exact records::tests::templates::graph_profile --nocapture
```

### Broadcast and ballot

The [ballot compiler](../crates/compiler/src/ballot.rs) follows each
broadcast's source ID through the typed instruction stream. The host
checks every enabled feature again after cache reuse. A literal or a
direct specialization constant selects a fixed source. A runtime ID
must be dynamically uniform within the subgroup, requires SPIR-V 1.5
or newer and needs `subgroupBroadcastDynamicId`. An unoptimized load
of a constant can therefore require an extra feature. A per-lane ID
fails validation even when structural validation of the module passes.
See the [Vulkan SPIR-V rules](https://docs.vulkan.org/spec/latest/appendices/spirvenv.html#VUID-RuntimeSpirv-subgroupBroadcastDynamicId-06277)
and the [reproducible shader matrix](../crates/compiler/tests/shaders/ballot/README.md).

| Compute operation | Record contents | Additional gates |
| --- | --- | --- |
| Broadcast, broadcast-first and ballot | 128 bytes per global X. The first 19 words contain lane ID, broadcasts, a four-word ballot, inverse and extract, reduction, inclusive and exclusive counts, low and high set bits and five lane masks. | An ID supplied through a push constant needs dynamic broadcast. Specializing `LocalSizeId` also needs `maintenance4`. |
| Packed broadcasts | 64 bytes per global X. The first eight words preserve the bit patterns of 4 × 8-bit integers, 2 × 16-bit integers, 2 × half floats and a split 64-bit integer. | `shaderSubgroupExtendedTypes`, `shaderInt8`, `shaderInt16`, `shaderFloat16` and `shaderInt64` are independently checked for the mixed-type shader. |

The [G31 encoder](../crates/bifrost/src/ballot.rs) uses the four-lane
`CLPER_OLD` instruction and subgroup masks. The CPU never infers the
active lane set from X. This diagnostic rejects a broadcast ID outside
0 through 3. An inactive source in a partial subgroup leaves its broadcast
value undefined. The new `G31_COMPUTE_BALLOT` ABI tail follows the
unchanged 176-byte subgroup prefix.

The [shared tests](../crates/vulkan/src/device/tests/ballots.rs) request
full subgroups and sweep every broadcast ID and predicate mask on
four- and eight-lane software devices. The empty ballot only excludes the
two undefined find results. The [readback](../crates/vulkan/src/device/tests/ballots/output.rs)
checks bit patterns, per-group membership and all padding. Only the
ballot record includes a hardware lane ID. For the packed variant, a
single readback cannot distinguish every consistent permutation of
nonzero lanes. The independent instruction decoder checks lane selection.

The current diagnostic compiler accepts the described straight-line
programs. It does not yet support general subgroup control flow, arbitrary
arithmetic on extended types, or the separate VOTE and SHUFFLE operations.
Real G31 lane scheduling, masks, cache behavior and output require
physical readback.

### Push ranges and specialization maps

Pipeline creation checks that the declared block fits the stage range.
Command recording tracks the layout of each written word. A fixed source
may leave a shader reading only the predicate at offset four. A later
write to a disjoint range preserves that predicate. A conflicting writer
to the same word invalidates its use until a compatible update.

The [specialization filter](../crates/vulkan/src/device/pipeline/specializations.rs)
checks every ID and byte interval before retaining the constants declared
by the stage. Application-wide maps may contain up to 4096 entries.
The core receives at most 62 selected four-byte scalars. Unrelated
entries neither cause reads of application data nor change the cache
key. See [VkSpecializationMapEntry](https://docs.vulkan.org/refpages/latest/refpages/source/VkSpecializationMapEntry.html).

## Integer storage buffer atomics

One invocation updates word zero of a read/write int or uint storage array.
The optional return stores the previous value at word one plus global X.
The [compiler](../crates/compiler/src/spirv/atomic.rs) requires a four-byte
array stride and one Logical GLSL450 entry. It accepts addition, signed
and unsigned minimum and maximum, bitwise AND, OR and XOR, exchange and
compare-exchange. The opcode determines how a minimum or maximum compares
the words. [SPIR-V atomics](https://registry.khronos.org/SPIR-V/specs/unified1/SPIRV.html#_atomic_instructions)
supply the replacement before the comparator. The supported scope is Device,
with Relaxed semantics for both outcomes. The separate [Vulkan memory
model path](#vulkan-memory-model) handles scoped visibility programs.

Each operand must come from a literal, a specialization constant or a
32-bit push word. The counter address and result index are checked before
lowering. The driver records a bit per statically read push word. It checks
the [declared ranges](https://docs.vulkan.org/spec/latest/chapters/interfaces.html#interfaces-resources-pushconst)
against those bits and clears unused words in the submitted block. An unused
word before or after the argument does not require an application write.
The size of the block includes its last declared byte and is capped at 248.

### ABI and submission

`G31_COMPUTE_ATOMIC` is bit 42. The [compute table](../abi/include/g31_core.h)
keeps its 400-byte indirect prefix. The extension adds compile, direct
submit, indirect submit and destroy slots. Each token stays with its own
compiler. A client checks the complete preceding feature set before
reading the extension. The old table still handles ordinary programs.
[Cache import](../crates/vulkan/src/device/cache.rs) checks the device
features and recomputes the reflection from SPIR-V.

A returning direct grid needs four bytes for the counter and four per
invocation. A discarded result needs only the counter. The
[Linux path](../crates/linux/src/records/indirect/atomic/vulkan.rs) keeps
every invocation when a robust descriptor is short. With fewer than four
bytes, it redirects the entire operation to a private counter. With four
through seven bytes, the counter updates but the old values have no
writable destination. For a partial stream, the shader selects a distinct
private word for each out-of-range old value. An indirect grid may need
almost 16 MiB of private storage at the maximum size. The GPU reads the
count after its dependencies and snapshots the arguments on aliasing.
A legal zero group count retires without running a counter operation.
The GLES empty-grid limits remain independent.

### Independent checks

The [one-source fixtures](../crates/compiler/tests/shaders/atomic/README.md)
produce 32 programs. Each of the two software vector widths checks
36 direct calls and 72 indirect calls, including 36 empty commands.
The [software implementation](../crates/vulkan/src/device/tests/compute_cases/atomic_reference.rs)
compares the old values as a multiset and inspects the counter, guards and
indirect commands. The [loader recorder](../crates/vulkan/src/device/tests/loader/atomic.rs)
checks the selected module, program ownership, descriptor range, argument
address and captured push data. It leaves the storage contents untouched.
The decoder and software checks cannot establish real G31 cache visibility,
contention, hardware execution order or completion.

## Vulkan memory model

The diagnostic device reports `vulkanMemoryModel` and
`vulkanMemoryModelDeviceScope` through both Vulkan 1.2 and the standalone
feature structure. The application enables each feature it uses. The
pipeline checks each stage before cache lookup and reconstructs the same
requirements from serialized SPIR-V during import. A device-scope module
needs both features. Availability and visibility chains stay disabled.
The ICD requires a core with `G31_COMPUTE_VISIBILITY` and the preceding
compute capabilities. The first 128 bytes of the compute table are
unchanged. The three new callbacks compile, destroy and submit scoped
programs.

The ordinary logical compute and graphics paths accept
[modules using the Vulkan memory model](../crates/compiler/tests/shaders/vmm.md)
within their existing instruction limits. Physical pointer programs also
accept aligned non-private accesses. They still require
`bufferDeviceAddress`. The [scoped compiler](../crates/compiler/src/visibility.rs)
checks the precise dataflow of a one-dimensional producer and consumer.
Each invocation owns a 16-byte storage record. The producer writes the
payload and atomically increments a flag. The consumer adds zero to the
flag, saves the previous value and reads the payload. The
[fixtures](../crates/compiler/tests/shaders/README.md#vulkan-memory-visibility)
use either release and acquire on the atomics or explicit barriers around
relaxed atomics. Both paths require the corresponding make-available
and make-visible semantics and non-private payload accesses.

The [Linux backend](../crates/linux/src/visibility.rs) splits each dispatch
into two JS1 submissions. Before submitting either job, it reserves both
queue slots, sync objects and spare file descriptors, and validates both
command chains. The second submission depends on the first fence. This places the [v7 atomic instructions](../crates/bifrost/src/visibility.rs)
on the opposite side of a job boundary from the ordinary payload access.
The design relies on the [Panfrost job cache configuration in Linux 7.1.2](https://github.com/gregkh/linux/blob/v7.1.2/drivers/gpu/drm/panfrost/panfrost_job.c#L233-L268).
A fence orders jobs without guaranteeing cancellation of the successor
on a fault. The driver holds an exclusive write reservation and only
publishes the result after both jobs succeed.

The [shared workload](../crates/vulkan/src/device/tests/visibility.rs)
runs 1, 19 and 29 groups of seven invocations at QueueFamily and Device
scope with both legacy commands and synchronization2. Between dispatches
the API memory barriers cover only the four-byte flags. The payload relies
on the shader [synchronization rules](https://docs.vulkan.org/spec/latest/appendices/memorymodel.html).
The loader recorder checks the ordered ABI calls, descriptor offsets,
ranges, parameters and final copy. Lavapipe independently checks every
storage and readback word, including guards. A second workload uses a
GPU-written pointer table with the Vulkan memory model. Hardware cache
visibility and atomic returns still require physical readback. Arbitrary
memory operations, control flow and general barrier programs remain open.

## Buffer device addresses

The diagnostic device accepts the core `bufferDeviceAddress` feature
through the Vulkan 1.2 or the individual feature structure. Capture and
replay of opaque addresses and multi-device addressing remain disabled.
The new `G31_COMPUTE_ADDRESS` bit guards a tail after the existing
96-byte compute and uniform table.

Address queries require an address-capable buffer bound to an allocation
created with `VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT`. The returned GPU
address includes the binding offset. Each logical device has an independent
[registry](../crates/vulkan/src/device/address.rs) with up to 4,096 address
allocations. A recording retains weak allocation identities for its explicit
roots. Overlapping buffer aliases can cover the same address. Submission
checks for a live covering range on the same allocation generation. Reuse
of the same numerical VA by a replacement allocation fails that check.

The [physical-storage compiler](../crates/compiler/src/address.rs)
checks the SPIR-V type graph, push layout, memory operations and value
flow. The current straight-line profile accepts three programs. Each has
a dedicated [v7 instruction sequence](../crates/bifrost/src/address.rs).

| Program | Work | Data references in the loader test |
| --- | --- | --- |
| Direct | Read and write one u32 per global X invocation with wrapping multiply and add | The two pushed data roots |
| Publish | One invocation stores the source and destination pointers in a 16-byte table | The table and both address values |
| Indirect | Load both 64-bit pointers from the table on the GPU and perform the indexed calculation | All four address-capable allocations, including one never bound to a buffer |

A transfer or compute write can precede a dispatch. The GPU reads indirect
dispatch counts after earlier commands retire. The ICD never reads the
pointer table to infer which allocations to keep.
Table dispatches pin address-capable storage at admission. The worker
also includes newly available allocations after timeline waits and freezes
the list through kernel acceptance. Programs with only explicit roots can
use the smaller verified set. The [Linux backend](../crates/linux/src/address.rs)
adds the job and executable buffers to each submission, checks the final
descriptor graph and holds all references through retirement. This protects
the lifetime of legal targets. Applications remain responsible for the
validity and synchronization of the addresses they put in GPU memory.
The largest live addressable binding limits a table dispatch. That bound
cannot prove the spans of the individual dynamic pointers. For explicit
source and destination addresses, both available lengths and any separation
limit the number of safe groups. A stale explicit root reduces the valid
domain to zero. The worker must still execute the helper to distinguish
an empty dispatch from an invalid positive count.

The [reference workloads](../crates/vulkan/src/device/tests/address.rs)
use nonzero binding and pointer offsets, a producer-to-consumer barrier,
shared allocations and a short alias surviving destruction of an overlapping
buffer. Lavapipe checks the table contents, every result and guard words.
The G31 recorder checks the ABI parameters and exact allocation lists.
The host timing tests below use synthetic allocations and CPU callbacks.
The first includes command resolution and the recorder. The second encodes
the job and checks the Linux address graph. Neither issues a render ioctl.

```console
cargo test --release --locked --offline -p g31-vulkan --lib -- --ignored --exact device::address::tests::execution::address_snapshot_profile --nocapture
cargo test --release --locked --offline -p g31-linux --lib -- --ignored --exact address::tests::address_graph_profile --nocapture
```

## Compute uniform inputs

The compute [SPIR-V frontend](../crates/compiler/src/spirv.rs) reflects
each scalar block load by set, binding and byte offset. It packs distinct
32-bit inputs after the declared push block. The current compiler accepts
up to 62 input words in total. Repeated reads share a slot and gaps in a
uniform block cost no extra input words. This path supports constant member
indices and scalar fields in the existing straight-line compute profile.

The [integer lowering path](../crates/compiler/src/spirv/scalar.rs) handles
32-bit signed and unsigned literals, specialization constants, push constants,
uniform reads and storage output. Integer addition, subtraction, multiplication
and negation preserve the low 32 bits. A width-preserving integer bitcast
changes how later instructions interpret the word. The indexed destination
still requires the X component of the global invocation ID. Runtime changes
to descriptor offsets cannot change the compiled element stride.

The [signed compute shader](../crates/compiler/tests/shaders/signed-vk.comp)
uses seven local invocations and a single storage array. The [Vulkan case](../crates/vulkan/src/device/tests/compute_cases/signed.rs)
runs five groups with three choices of SpecId 3, reading the signed uniform
at member offset 16. Each command uses A, B and A again on both ordinary
and dynamic buffer bindings. Lavapipe checks all 35 results and five
untouched suffix words per dispatch. The device-free G31 recorder checks
its command inputs and the untouched destination. [Compiler tests](../crates/compiler/tests/scalar/spirv_i32.rs)
exercise equivalent raw and optimized SPIR-V and invalid type declarations.
The offline [indirect tests](../crates/linux/src/records/indirect/tests/signed.rs)
also decode storage addresses for short and misaligned byte lengths.

| Descriptor | When this driver captures it |
| --- | --- |
| Static or dynamic uniform buffer | The command copies dynamic offsets in binding and array order. Submission pins the buffer range. Queue execution reads the referenced words after earlier jobs finish, including an earlier `vkCmdUpdateBuffer`. |
| Inline uniform block | Writes copy the application bytes immediately. Aligned partial writes and copies preserve neighboring words. Each submitted dispatch has a private snapshot. Unwritten words read as zero in this implementation. |
| Update-after-bind | Pipeline creation checks the declared type and range. Queue admission resolves each current descriptor. Updating a fixed binding invalidates the older recording even when a sibling allows late writes. |

The diagnostic limits include 16 KiB per uniform buffer range, four-byte
dynamic offset alignment, twelve uniform buffers per shader stage and up
to eight dynamic uniform buffers per pipeline layout. With
`inlineUniformBlock` enabled, a layout supports four inline blocks of up
to 256 bytes each. The two uniform update-after-bind features are enabled
separately. Dynamic descriptors and late descriptors use different sets.
A layout can also contain one storage output or combined sampler. The
private `G31_COMPUTE_UNIFORMS` capability protects the extended compute
table while preserving the original 80-byte prefix.

[Update templates](../crates/vulkan/src/device/template.rs) retain a layout
and checked entry spans, for buffers, images, samplers and texel buffers.
Ordinary descriptors honor the source stride.
Inline descriptors consume contiguous bytes. Pools account separately for
set count, descriptor types, inline bytes and inline bindings. Failed batch
allocation rolls back all handles before returning. The release-build
timing test uses the same public PFNs as the correctness tests.

```console
cargo test --offline --locked --release -p g31-vulkan --lib -- --ignored --exact device::binding::tests::profile::descriptor_pool_profile --nocapture
```

The [uniform workload](../crates/vulkan/src/device/tests/uniform.rs)
checks seven modes with factors at byte 4 and biases at byte 252. Late
updates replay two instances of the same command buffer in each submit.
The loader checks both sparse layouts and layouts with explicit empty
bindings. The software reference declares zero-count entries at bindings
1 and 2 between active bindings 0 and 3 in the single-set case. This avoids
a crash observed with Mesa 25.0.7 Lavapipe on the sparse inline case.
Optional late modes are reported separately if the reference ICD lacks
the feature. Host measurements and software readbacks do not qualify GPU
memory visibility or real-device performance.

### Standard uniform buffer layout

The [layout checker](../crates/compiler/src/spirv/layout.rs) validates
fixed arrays, scalar and vector members and nested records. It computes
occupied byte intervals and valid starts for each type, including the tail
of a nested structure. It checks the entire declared uniform block before
following constant member indices. An unread array can still require
`uniformBufferStandardLayout` when it remains in the SPIR-V. A scalar
placed at byte 8 after a two-word nested record can require the same
feature even without an array. See the [Vulkan layout rules](https://docs.vulkan.org/spec/latest/chapters/interfaces.html#interfaces-resources-layout).

The diagnostic ICD accepts the Vulkan 1.2 aggregate and the separate
feature structure. The core's `G31_COMPUTE_LAYOUT` entry returns an
ordinary compute token and the reflected requirement. The original
compiler entry rejects modules that need the feature. On cache import
the ICD skips a disabled layout without removing other usable programs.
It rechecks the requirement on every pipeline creation.

The [114 fixtures](../crates/compiler/tests/shaders/standard-layout/README.md)
cover Vulkan 1.1 through 1.3 with and without optimization. The default
layout accepts 69. Standard layout admits another 39. The six remaining
fixtures require scalar block layout and are negative cases for G31.
Software drivers exposing scalar block layout can also run those inputs
as a separate control. The [workload](../crates/vulkan/src/device/tests/compute_cases/layouts.rs)
uses ordinary and dynamic uniform buffers and 128-byte inline blocks.
It changes buffer contents after recording, replays static bindings and
checks disjoint dynamic offsets, partial inline rewrites and guard words.

## Integer dot products

The [dot frontend](../crates/compiler/src/dot.rs) checks six integer
operations in the same compute dispatch. The program writes signed,
unsigned and signed-by-unsigned dot products, followed by the three
saturating accumulations. Each invocation owns a 32-byte storage record
and leaves its last two words untouched. All six results are 32-bit.
The current [shaders](../crates/compiler/tests/shaders/dot/README.md) use
push operands and XOR the first word with the global X index.

| Input | Required feature in addition to `shaderIntegerDotProduct` |
| --- | --- |
| Two packed 4 × 8-bit words | None |
| Two-, three- and four-component byte vectors | `shaderInt8` |
| Two-, three- and four-component 16-bit vectors | `shaderInt16` |
| Two-, three- and four-component 32-bit vectors | None |

`LocalSizeId` independently requires `maintenance4`. The [G31 encoder](../crates/bifrost/src/dot.rs)
uses scalar sign or zero extension, multiplication and addition. Only
the final addition saturates. All 30 [acceleration properties](https://docs.vulkan.org/refpages/latest/refpages/source/VkPhysicalDeviceShaderIntegerDotProductProperties.html)
remain false in both query forms. Nine immutable code templates cover
the supported vector shapes, with fresh dispatch data and checked GPU
allocations for each job. The new `G31_COMPUTE_DOT` tail follows the
layout extension. The first 200 bytes of the compute table are unchanged.

The [reference workload](../crates/vulkan/src/device/tests/compute_cases/dots.rs)
checks 4,800 dispatches. It covers all X sizes 1 through 64, legacy and
promoted SPIR-V encodings, ignored padding bits and both saturation
boundaries. An independent i128 calculation verifies that all component
products and partial sums are defined before dispatch. The Linux loader
recorder checks the ABI parameters and bounds. Lavapipe verifies numerical
results and untouched words. General arithmetic programs, narrow or 64-bit
result widths, other widening combinations and real G31 readback remain
open.

## Indexed compute

The [SPIR-V tests](../crates/compiler/tests/spirv_indexed.rs) exercise
versions 1.0, 1.3, 1.5 and 1.6 of a seven-lane kernel. The linker verifies
a single storage descriptor, four-byte array stride, constant workgroup
size and the source of the store index. It rejects data-dependent indices.
The X dimension allows 1–64 invocations per group and 1–65,535 groups.
The Y and Z dimensions each support a single invocation and group.

`vkCmdDispatch` captures push data when recorded. Static descriptors are
checked during recording and rechecked on submission. Update-after-bind
descriptors resolve at submission. A direct zero grid needs no GPU job.

## GPU indirect dispatch

`vkCmdDispatchIndirect` retains a 12-byte argument span, the effective
descriptor range and all other resources through submission. The
`G31_COMPUTE_INDIRECT` table provides typed entry points for scalar and
indexed stores, subgroup, ballot, visibility, dot, workgroup and physical
address programs. Each replay builds a private job pair. The ICD never
maps an argument buffer to determine the work count.

The [G31 helper](../crates/bifrost/src/indirect.rs) runs one lane on JS1.
Its job suppresses prefetch of a dependent NOT_STARTED job. It reads three
words from the argument BO, then patches the consumer header and invocation
fields. A valid zero dimension produces a NULL job. Invalid dimensions or
unsafe ordinary writes also suppress execution and leave a failure marker.
Robust programs retain all lanes of the last required workgroup. The
[Linux submit path](../crates/linux/src/records/indirect.rs) checks the
complete graph before upload. Two-phase visibility dispatches share a
GPU snapshot of the argument words. A single phase also uses a snapshot
when the descriptor covers the argument span of the same BO. An ordinary
range shorter than a workgroup gets a protected placeholder. Only an
empty dispatch can succeed with that binding. Workgroup memory is sized for the
largest admitted execution. After a successful kernel fence the driver
checks the two private job images before publishing a successful result.

The self-hosted job runs the complete model sweep separately in release mode.

```console
cargo test --offline --locked --release -p g31-bifrost --test indirect
```

The sweep covers X from 0 through 65,535 and local X from 1 through 64.
Suppression of early descriptor fetch, cache visibility, NULL completion
status and header contents following preemption require board validation.

The loader recorder covers both dispatch forms, including command data
written after recording and late failures. The separate
[Lavapipe test](../crates/vulkan/src/device/tests/indexed.rs) runs
1, 19 and 4,093 groups and verifies every result and the surrounding
guard words under the Khronos validation layer. Neither test establishes
that a G31 executed these instructions.

The explicitly ignored `hardware_direct_readback`, `hardware_image_event_readback`, `hardware_indexed_readback`, `hardware_shared_secondary_readback`, `hardware_timestamp_readback`, `hardware_workgroup_readback`,
`hardware_robust_reference`, `hardware_vertex_reference`,
`hardware_arithmetic_reference`, `hardware_ballot_reference`, `hardware_subgroup_reference`, `hardware_visibility_reference`, `hardware_address_reference`, `hardware_spirv_readback`, `hardware_uniform_readback`,
`hardware_transfer_compute_readback`,
`hardware_linear_image_transfer_readback`, `hardware_graphics_readback`,
`hardware_msaa_readback` and `hardware_imageless_readback`
tests submit real work only on a selected G31 render node. The host
workflow never runs these tests. Physical readback, general pointer programs,
full feature and limit coverage, native presentation qualification, display timing and CTS
remain open. See the [P0 evidence rules](../profiles/README.md).
