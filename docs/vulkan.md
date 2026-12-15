# Vulkan diagnostic coverage

The ICD is in development. Device enumeration is off by default. The
diagnostic device reports API version zero and is outside the production
path. Loading an ICD through a Vulkan 1.3 loader does not qualify a device.

## What the tests measure

| Check | Inputs and observation | Limit |
| --- | --- | --- |
| `cargo xtask registry` | Reads the locked Vulkan XML and checks the [feature inventory](../registry/vulkan-features.inc) against the C SDK field offsets | Checks structure layout |
| `cargo test --locked --offline -p g31-vulkan` | Public function signatures, resource ownership, submission ordering, failure cases and command replay | No hardware commands |
| `cargo test --locked --offline -p g31-vulkan loader_vk04_submit -- --ignored` | A Linux child loads libvulkan and the actual dispatch functions through direct driver loading. The recorder retains the shader compiler and captures transfer, compute and draw arguments at the last ABI boundary | No G31 pixels |
| `cargo xtask probe-vk-reference` | A separate ARM64 Linux process selects Lavapipe and the Khronos validation layer. Traditional and dynamic rendering both run the [draw workload](../crates/vulkan/src/device/tests/draw.rs) | Validates the workload and CPU reference pixels only |

For the last check, install the distribution's Mesa Vulkan drivers and
Vulkan validation layers in the test environment. The command looks for
one `lvp_icd.*json` under `/usr/share/vulkan/icd.d`. Use an absolute
`G31_REFERENCE_LVP` path for a separate Lavapipe installation. Supplying
that variable also selects the reference check during `cargo xtask accept`.
The reference loader is separate from all deployment artifacts.

The draw targets a 16 by 8 linear image and a strided vertex buffer. At each
pixel center an integer edge test determines coverage. Thirty samples receive
the gradient. The remaining 98 must match the clear value exactly. Each
interpolated byte is allowed one unit of quantization error. The traditional
pass writes RGBA and the dynamic pass writes BGRA. Readback uses the queried
memory type, binding alignment, subresource offset and row pitch.

## Current scope

The diagnostic device uses a single queue across compute, transfer and
graphics. Queue submissions copy the application arrays, track command
buffer generations and retain the resolved allocations through completion.
An unsuccessful admission leaves the previous layout at the queue tail.
A successful admission advances the projected layout. Visibility to a host
reader still requires synchronization and completion.

* **VK-04** covers dynamic offsets and late storage-buffer descriptor updates
  in separate sets. The compute path supports the existing scalar kernel subset.
* **VK-ASYNC** exercises legacy and synchronization2 commands, future timeline
  waits, binary dependencies, empty batches and allocator callback scope.
  Event waits require a prior host signal or an ordered matching device set.
  Image transitions inside event dependencies remain unsupported.
* **VK-QUEUE** includes byte-addressed buffer copies, fills, inline updates,
  color clears and pitched transfers. Images have one 2D linear subresource.
  RGBA8 UNORM and BGRA8 UNORM can be color attachments. RGBA8 UINT and
  SINT are transfer formats. Layout tracking assumes exclusive ownership.
* **Graphics** accepts triangle lists with one strided RG32F vertex input,
  full viewport and scissor, a single unblended color output and one sample.
  The current SPIR-V subset supports a single basic block, no shader
  resources and an optional smooth color varying. Both render-pass forms
  and dynamic rendering share the JS1 vertex fetch and JS0 color path.
  The core reads the vertex BO on the GPU. There is no CPU rasterizer in
  the ICD. Unsupported stage and attachment combinations are rejected.

The explicitly ignored `hardware_transfer_compute_readback`,
`hardware_linear_image_transfer_readback` and `hardware_graphics_readback`
tests submit real work only on a selected G31 render node. The host
workflow never runs these tests. Physical readback, device addresses,
full feature and limit coverage, WSI, display timing and CTS qualification
remain open. See the [P0 evidence rules](../profiles/README.md).
