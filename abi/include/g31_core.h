#ifndef G31_CORE_H
#define G31_CORE_H
#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include "g31_surface.h"
#include "g31_interop.h"
#ifdef __cplusplus
extern "C" {
#endif
struct g31_header { uint16_t major, minor; uint32_t bytes; uint64_t features; };
enum { G31_BUSY = -2, G31_NO_MEMORY = -3, G31_INVALID_LAYOUT = -4 };
enum { G31_LINEAR = 1, G31_PRIME = 2, G31_CLEAR_RGBA8 = 4, G31_SURFACES = 8, G31_ASYNC_CLEAR = 16, G31_DEVICE_PINS = 32 };
enum { G31_SHADER_OBJECTS = 64, G31_CONDITIONAL_BIND = 128, G31_LINEAR_DRAWS = 256 };
enum { G31_INTEROP = 512 };
enum { G31_RASTER = 1024 };
enum { G31_COMPUTE = 2048 };
enum { G31_FRAMEBUFFER = 4096 };
enum { G31_SURFACE_DEPTH = 8192 };
enum { G31_LEGACY_STATE = 16384, G31_DESKTOP_COMPAT = 0x10030a2 };
enum { G31_BUFFER_TRANSFER = 32768 };
enum { G31_GRAPHICS = 65536 };
enum { G31_GL_COMPUTE = 131072 };
enum { G31_COMPUTE_1D = 262144 };
enum { G31_GL_PIXEL_TRANSFER = 524288 };
enum { G31_GL_FRAME_BLIT = 1048576 };
enum { G31_GRAPHICS_MSAA4 = 2097152 };
enum { G31_GRAPHICS_RESOLVE_REGIONS = 4194304 };
enum { G31_GRAPHICS_SAMPLED = 8388608 };
enum { G31_GRAPHICS_REVISION = 16777216 };
enum { G31_COMPUTE_UNIFORMS = 33554432 };
enum { G31_COMPUTE_ADDRESS = 67108864 };
enum { G31_COMPUTE_VISIBILITY = 134217728 };
enum { G31_COMPUTE_SUBGROUP = 268435456, G31_SUBGROUP_SIZE = 4, G31_SUBGROUP_STRIDE = 32 };
enum { G31_COMPUTE_BALLOT = 536870912 };
#define G31_COMPUTE_LAYOUT (UINT64_C(1) << 30)
#define G31_COMPUTE_DOT (UINT64_C(1) << 31)
#define G31_COMPUTE_ROBUST (UINT64_C(1) << 32)
#define G31_COMPUTE_WORKGROUP (UINT64_C(1) << 33)
#define G31_COMPUTE_TIMESTAMP (UINT64_C(1) << 34)
#define G31_GRAPHICS_PARAMETERS (UINT64_C(1) << 35)
#define G31_COMPUTE_INDIRECT (UINT64_C(1) << 36)
#define G31_GRAPHICS_INDEXED (UINT64_C(1) << 37)
#define G31_GRAPHICS_INDIRECT (UINT64_C(1) << 38)
#define G31_GRAPHICS_COUNT (UINT64_C(1) << 39)
#define G31_GL_COPY_TEX (UINT64_C(1) << 40)
#define G31_GL_COPY_LIST (UINT64_C(1) << 41)
#define G31_COMPUTE_ATOMIC (UINT64_C(1) << 42)
#define G31_GL_OCCLUSION (UINT64_C(1) << 43)
#define G31_GL_FRAME_HANDOFF (UINT64_C(1) << 44)
#define G31_COMPUTE_SCATTER (UINT64_C(1) << 45)
#define G31_COMPUTE_VECTOR (UINT64_C(1) << 52)
enum { G31_VECTOR_UNIFORM = 1, G31_VECTOR_IMAGE = 2 };
#define G31_GRAPHICS_CLEAR (UINT64_C(1) << 46)
#define G31_GRAPHICS_SCISSOR (UINT64_C(1) << 47)
#define G31_FRAME_DECLINED 1
enum { G31_OCCLUSION_PENDING = 1, G31_OCCLUSION_RETRY = 2 };
#define G31_INDIRECT_VERTICES 3072u
#define G31_INDIRECT_INSTANCES 4u
#define G31_INDIRECT_DRAWS 64u
#define G31_GATHER_BYTES UINT64_C(40960)
#define G31_GATHER_OFFSET UINT64_C(64)
#define G31_WORKGROUP_STRIDE UINT64_C(8)
enum { G31_DOT_STRIDE = 32 };
enum {
    G31_BALLOT_DYNAMIC = 1, G31_BALLOT_EXTENDED = 2, G31_BALLOT_INT8 = 4,
    G31_BALLOT_INT16 = 8, G31_BALLOT_FLOAT16 = 16, G31_BALLOT_INT64 = 32,
    G31_BALLOT_MAINTENANCE4 = 64
};
enum { G31_ADDRESS_PUBLISH = 1, G31_ADDRESS_DIRECT = 2, G31_ADDRESS_INDIRECT = 3 };
struct g31_blit_request {
    int32_t src[4], dst[4];
    uint32_t mask, filter;
};
struct g31_blit_target {
    void *storage, *depth;
    uint32_t size[2], stride, format;
};
struct g31_frame_api {
    bool (*associate)(void *context, void *device);
    bool (*bound)(bool read);
    int (*flush)(void);
    void (*read)(int x, int y, int width, int height, unsigned format, unsigned type, void *pixels);
    void (*bind)(unsigned target, unsigned framebuffer);
    int (*flush_depth)(void *device, void *color, uint32_t width, uint32_t height,
                       uint32_t stride, uint32_t format, void *depth, bool preserve);
    /* GL_FRAME_BLIT borrows supplied default surfaces only through return.
     * Pass NULL for user FBOs. Both rectangles are in GL window coordinates.
     * Optional written receives the GL mask of planes actually updated.
     * Errors and fully clipped or otherwise empty copies report zero. */
    uint32_t (*blit)(struct g31_blit_request, const struct g31_blit_target *read,
                     const struct g31_blit_target *draw, uint32_t *written);
};
/* G31_GL_COPY_TEX extends the framebuffer table. rect holds x, y,
 * width, height in the current read buffer. For subimages set internal
 * and border to zero. Definitions have dst = {0, 0}. */
struct g31_copy_request {
    uint32_t target;
    int32_t level;
    uint32_t internal;
    int32_t border, rect[4], dst[2];
    bool sub;
};
struct g31_frame_copy {
    struct g31_frame_api base;
    /* Borrow the default read target until return, or NULL for an FBO.
     * Returns a GL error or zero. */
    uint32_t (*copy_tex)(struct g31_copy_request, const struct g31_blit_target *read);
};
/* GL_COPY_LIST borrows apply only during the command. A display list
 * retains GL arguments alone. At execution the vendor resolves the
 * current read surface and calls base.copy_tex synchronously. */
typedef void (*g31_apply_copy)(struct g31_copy_request);
struct g31_frame_replay {
    struct g31_frame_copy base;
    void (*copy)(struct g31_copy_request, g31_apply_copy apply);
    void (*call)(uint32_t name, g31_apply_copy apply);
    void (*calls)(int32_t n, uint32_t type, const void *names, g31_apply_copy apply);
};
/* Optional G31_GL_FRAME_HANDOFF tail. A vendor can try a binding change
 * only with no pending markers, dependencies, indirect draw or poll.
 * Zero means bound. Only G31_FRAME_DECLINED permits the standard flush and
 * bind. Negative flush status must not replay the request. A detached pass
 * remains pending until finish_compute or another synchronization point. */
struct g31_frame_handoff {
    struct g31_frame_replay base;
    int32_t (*try_bind)(uint32_t target, uint32_t name);
};
struct g31_compute {
    void *(*compile)(const uint32_t *spirv, size_t words, const char *entry,
                     const uint32_t *specialization, size_t pair_count);
    bool (*reflect)(void *kernel, uint32_t *set, uint32_t *binding, uint32_t *push_bytes);
    void (*destroy)(void *kernel);
    void *(*submit)(void *device, void *kernel, const uint8_t *push, size_t push_bytes,
                    void *destination, uint64_t offset);
    uint8_t *(*map)(void *bo, uint64_t offset, size_t bytes);
    void (*unmap)(void *bo);
    uint32_t (*gpu_id)(void *device);
    /* G31_COMPUTE_1D. The first seven callbacks keep their original layout.
     * The writable range is in bytes after the effective descriptor offset.
     * read_dispatch copies three counts after earlier queue work retires. */
    bool (*grid)(void *kernel, uint32_t *local_x, uint32_t *indexed);
    void *(*submit_1d)(void *device, void *kernel, const uint8_t *push, size_t push_bytes,
                       void *bo, uint64_t offset, uint32_t groups_x, uint64_t range);
    bool (*read_dispatch)(void *device, void *bo, uint64_t offset, uint32_t groups[3]);
};
/* Only after negotiating G31_COMPUTE_UNIFORMS, cast api->compute()
 * to const struct g31_compute_uniforms *. The original prefix is intact.
 * reflect() returns the declared push size. For submit() and submit_1d(),
 * append count little-endian words in reflection order to that prefix,
 * and pass the combined byte size. */
struct g31_uniform_word {
    uint32_t set, binding, offset; /* Byte offset relative to descriptor. */
};
struct g31_uniforms {
    uint32_t count;
    struct g31_uniform_word words[62];
};
struct g31_compute_uniforms {
    struct g31_compute base;
    bool (*uniforms)(void *kernel, struct g31_uniforms *out);
    /* Read one word after prior GPU work retires. Offset is absolute in bo. */
    bool (*read_uniform)(void *device, void *bo, uint64_t offset, uint32_t *out);
};
struct g31_address_info { uint32_t operation, local_x, push_bytes; };
/* Requires G31_COMPUTE_ADDRESS in addition to the compute and uniform
 * prefixes. Address program handles must use this tail's destroy function.
 * All program inputs and the complete device allocation list are borrowed
 * through return. The returned fence owns the accepted work. */
struct g31_compute_address {
    struct g31_compute_uniforms base;
    uint64_t (*buffer_address)(void *device, void *bo);
    void *(*compile_address)(const uint32_t *spirv, size_t words, const char *entry,
                             const uint32_t *specs, size_t pairs, struct g31_address_info *info);
    void (*destroy_address)(void *kernel);
    void *(*submit_address)(void *device, void *kernel, const uint8_t *push,
                            size_t bytes, uint32_t groups, void *const *bos, size_t count);
};
struct g31_visibility_info {
    uint32_t set, binding, local_x, producer, device_scope;
};
/* Requires G31_COMPUTE_VISIBILITY and all preceding compute capabilities.
 * A program handle is valid only for these callbacks. The writable buffer
 * contains 16 bytes per global X lane. The producer takes 3 little-endian
 * uint32_t values. The consumer takes no push bytes. */
struct g31_compute_visibility {
    struct g31_compute_address base;
    void *(*compile_visibility)(const uint32_t *spirv, size_t words, const char *entry,
                                const uint32_t *specs, size_t pairs, struct g31_visibility_info *info);
    void (*destroy_visibility)(void *program);
    void *(*submit_visibility)(void *device, void *program, const uint8_t *push,
                               size_t bytes, void *bo, uint64_t offset,
                               uint32_t groups, uint64_t range);
};
struct g31_subgroup_info { uint32_t set, binding, local_x; };
/* Requires G31_COMPUTE_SUBGROUP and the entire visibility prefix.
 * Each invocation stores size, count, subgroup ID, lane and election
 * flag as uint32_t, preserving the last three words of the record. */
struct g31_compute_subgroup {
    struct g31_compute_visibility base;
    void *(*compile_subgroup)(const uint32_t *spirv, size_t words, const char *entry,
                              const uint32_t *specs, size_t pairs, struct g31_subgroup_info *info);
    void (*destroy_subgroup)(void *program);
    void *(*submit_subgroup)(void *device, void *program, void *bo, uint64_t offset,
                             uint32_t groups, uint64_t range);
};
struct g31_ballot_info {
    uint32_t set, binding, local_x, stride, push_bytes, requirements;
    uint32_t push_mask; /* Bit i selects a statically used push word. */
    uint32_t declared_push_mask; /* Includes members declared but unused. */
};
/* Requires G31_COMPUTE_BALLOT and the full subgroup prefix. Only use
 * this table's callbacks with its program tokens. Validate the per-program
 * G31_BALLOT_* requirements and the reflected layout on every cache hit. */
struct g31_compute_ballot {
    struct g31_compute_subgroup base;
    void *(*compile_ballot)(const uint32_t *spirv, size_t words, const char *entry,
                            const uint32_t *specs, size_t pairs, struct g31_ballot_info *info);
    void (*destroy_ballot)(void *program);
    void *(*submit_ballot)(void *device, void *program, const uint8_t *push,
                           size_t bytes, void *bo, uint64_t offset, uint32_t groups,
                           uint64_t range);
};
/* The layout extension returns ordinary compute tokens. The output flag
 * is 1 only when base alignment is required by a declared uniform block.
 * Clients must enable uniformBufferStandardLayout before using such a token. */
struct g31_compute_layout {
    struct g31_compute_ballot base;
    void *(*compile_layout)(const uint32_t *spirv, size_t words, const char *entry,
                            const uint32_t *specs, size_t pairs, uint32_t *needs_standard);
};
struct g31_dot_info {
    uint32_t set, binding, local_x, width, components, packed, maintenance4;
};
/* Dot program tokens belong to these callbacks. Push words contain the
 * low component first within each vector, followed by one accumulator.
 * Each 32-byte row keeps its last eight bytes untouched. */
struct g31_compute_dot {
    struct g31_compute_layout base;
    void *(*compile_dot)(const uint32_t *spirv, size_t words, const char *entry,
                         const uint32_t *specs, size_t pairs, struct g31_dot_info *info);
    void (*destroy_dot)(void *program);
    void *(*submit_dot)(void *device, void *program, const uint8_t *push,
                        size_t bytes, void *bo, uint64_t offset, uint32_t groups,
                        uint64_t range);
};
/* A robust submit takes an executable from the corresponding original
 * table and its usual inputs. Supply the effective descriptor byte range
 * after dynamic offsets, including a final incomplete word. The standard
 * slot also handles scalars (groups=1). Physical pointers use their own ABI. */
typedef void *(*g31_robust_submit)(void *device, void *program,
                                   const uint8_t *inputs, size_t bytes,
                                   void *bo, uint64_t offset, uint32_t groups,
                                   uint64_t range);
struct g31_uniform_block { uint32_t set, binding, bytes; };
struct g31_compute_robust {
    struct g31_compute_dot base;
    g31_robust_submit standard, visibility, subgroup, ballot, dot;
    /* Query a standard compute token's complete declarations by index.
     * Returns 1 for a record, 0 at end and -1 for an invalid argument. */
    int32_t (*uniform_block)(void *program, uint32_t index, struct g31_uniform_block *out);
};
struct g31_workgroup_info {
    uint32_t set, binding, local_x, maintenance4;
};
/* A zero limit disables workgroup-local memory on this device.
 * Submit takes one 32-bit bias and the effective SSBO length in bytes.
 * Output rows are two uints, the initial and published peer values. */
struct g31_compute_workgroup {
    struct g31_compute_robust base;
    uint32_t (*workgroup_limit)(void *device);
    void *(*compile_workgroup)(const uint32_t *spirv, size_t words, const char *entry,
                               const uint32_t *specs, size_t pairs, struct g31_workgroup_info *info);
    void (*destroy_workgroup)(void *program);
    g31_robust_submit submit_workgroup;
};
struct g31_timestamp_info {
    uint64_t frequency_hz;
    uint32_t valid_bits, reserved;
};
/* write_timestamp returns a regular fence and an independent marker.
 * Read raw ticks after fence success. Release each token exactly once. */
struct g31_compute_timestamp {
    struct g31_compute_workgroup base;
    bool (*timestamp_info)(void *device, struct g31_timestamp_info *out);
    void *(*write_timestamp)(void *device, void **marker);
    bool (*read_timestamp)(void *marker, uint64_t *ticks);
    void (*destroy_timestamp)(void *marker);
};
/* The count words are read by a GPU helper on each submission. Offset
 * is relative to the command BO. The output range is in bytes. */
struct g31_indirect_dispatch {
    void *arguments;
    uint64_t offset;
    uint32_t robust, reserved;
};
typedef void *(*g31_indirect_submit)(void *device, void *program,
                                    const uint8_t *inputs, size_t bytes,
                                    void *bo, uint64_t offset, uint64_t range,
                                    const struct g31_indirect_dispatch *command);
struct g31_compute_indirect {
    struct g31_compute_timestamp base;
    g31_indirect_submit standard, visibility, subgroup, ballot, dot, workgroup;
    void *(*address)(void *device, void *program, const uint8_t *inputs,
                     size_t bytes, uint32_t max_groups, void *const *list,
                     size_t count, const struct g31_indirect_dispatch *command);
};
struct g31_atomic_info {
    uint32_t set, binding, local_x, push_bytes, return_values, reserved;
    uint64_t push_mask; /* Bit i selects byte offset 4*i. */
};
/* Word zero is the counter. When return_values is one, word 1 + global X
 * receives the old value. Short robust ranges must preserve all atomics. */
struct g31_compute_atomic {
    struct g31_compute_indirect base;
    void *(*compile_atomic)(const uint32_t *spirv, size_t words, const char *entry,
                            const uint32_t *specs, size_t pairs, struct g31_atomic_info *info);
    g31_robust_submit submit_atomic;
    g31_indirect_submit submit_atomic_indirect;
    void (*destroy_atomic)(void *program);
};
struct g31_scatter_info {
    uint32_t set, binding, push_bytes, push_mask, required_bytes, maintenance4;
};
/* Optional tail after G31_COMPUTE_ATOMIC. One GPU invocation, fixed
 * word accesses and the full reflected storage range are required.
 * Only a live token from compile_scatter may be passed to submit_scatter
 * or destroy_scatter. Destroy once after the last submission call. */
struct g31_compute_scatter {
    struct g31_compute_atomic base;
    void *(*compile_scatter)(const uint32_t *spirv, size_t words, const char *entry,
                             const uint32_t *specs, size_t pairs, struct g31_scatter_info *info);
    g31_robust_submit submit_scatter;
    void (*destroy_scatter)(void *program);
};
/* G31_COMPUTE_VECTOR appends to the 456-byte scatter table. Descriptors
 * are [set,binding] pairs. Missing bindings and sizes must be zeroed. */
struct g31_vector_info {
    uint32_t storage[2], uniform[2], image[2], local[2], shared_bytes, flags;
};
struct g31_vector_dispatch {
    void *storage;
    uint64_t offset, range;
    void *image;
    uint64_t image_offset;
    uint32_t size[2], stride, groups[2], word_count, words[4];
};
struct g31_compute_vector {
    struct g31_compute_scatter base;
    void *(*compile_vector)(const uint32_t *spirv, size_t words, const char *entry,
                            const uint32_t *specs, size_t pairs, struct g31_vector_info *info);
    uint64_t (*vector_storage_bytes)(void *program, uint32_t groups_x, uint32_t groups_y);
    void *(*submit_vector)(void *device, void *program, const struct g31_vector_dispatch *dispatch);
    void (*destroy_vector)(void *program);
    uint32_t (*vector_limit)(void *device);
};
struct g31_pixel_request {
    int32_t rect[4];
    uint32_t format, type;
    void *data;
};
struct g31_pixel_source {
    uint32_t size[2];
    uint64_t offset;
    uint32_t stride;
    bool top_down, bgra, opaque;
};
typedef uint32_t (*g31_fetch_row)(void *reader, uint64_t offset, uint8_t *row, size_t bytes);
struct g31_gl_api {
    void *(*create)(uint32_t client,void *share);
    void (*destroy)(void *context);
    bool (*bind)(void *context);
    const void *(*get_proc)(const char *name);
    void (*record_error)(uint32_t code);
    bool (*unbind)(void *expected);
    void (*begin)(uint32_t clear_rgba);
    bool (*pending)(void);
    int (*flush)(void *render, void *storage, uint32_t width, uint32_t height, uint32_t stride, uint32_t fourcc);
    bool (*is_current)(void *expected);
    void (*configure)(uint32_t width, uint32_t height, bool depth_stencil);
    uint32_t (*clear_mask)(uint32_t mask, uint32_t rgba);
    const struct g31_frame_api *(*framebuffer)(void);
    /* Requires G31_GL_COMPUTE. Returns a GL error or zero. */
    unsigned (*finish_compute)(void);
    /* G31_GL_PIXEL_TRANSFER. The caller lends reader and fetch for this
     * invocation only. Do not re-enter GL from fetch. Both callbacks
     * return a GL error or zero. Pack buffer offsets may be zero. */
    uint32_t (*read_pixels)(struct g31_pixel_request, struct g31_pixel_source,
                            void *reader, g31_fetch_row fetch);
};
/* G31_GL_OCCLUSION. The vendor checks this before a query result
 * request. True means that the current context still has raster work
 * to submit. Does not submit, wait or alter the current GL error. */
struct g31_gl_occlusion {
    struct g31_gl_api base;
    bool (*pending)(uint32_t query, bool desktop_only, bool wide);
    /* Borrow the default attachments as for flush_depth, or supply
     * zero for every argument when an application FBO is bound.
     * Zero means complete. PENDING means accepted but still running.
     * RETRY means no new work was accepted. Errors are negative. */
    int32_t (*poll)(void *render, void *storage, uint32_t width,
                    uint32_t height, uint32_t stride, uint32_t format,
                    void *depth, bool preserve);
};
/* Linear single-sample color. Byte offsets start at the bound BO's base.
 * vertices is a GPU buffer containing location 0 float pairs. Zero stride
 * repeats one vertex. clear points to RGBA bytes or is NULL to load color.
 * A clear without geometry uses NULL pipeline and vertices and zero vertex
 * fields. This record and clear are borrowed only through submit's return. */
struct g31_graphics_draw {
    void *vertices;
    uint64_t vertex_offset;
    uint32_t vertex_stride, vertex_count;
    void *target;
    uint64_t target_offset;
    uint32_t row_pitch, width, height, bgra;
    const uint8_t *clear;
};
struct g31_graphics_target {
    void *target;
    uint64_t target_offset;
    uint32_t row_pitch, width, height, bgra;
};
struct g31_graphics_region {
    uint32_t src[2], dst[2], extent[2];
};
/* A single-sample 2D source, 1..15 levels largest first. All offsets
 * are absolute from the BO base. Offset and pitch are 64-byte aligned.
 * Pitch measures bytes per row of texels or compression blocks. */
struct g31_graphics_mip {
    uint64_t offset;
    uint32_t row_pitch, reserved; /* reserved must be zero */
};
struct g31_graphics_sampling {
    void *source;
    const struct g31_graphics_mip *levels;
    uint32_t level_count, width, height, format; /* Vulkan VkFormat */
    uint32_t min_filter, mag_filter, mipmap_mode; /* nearest=0, linear=1 */
    uint32_t address_mode_u, address_mode_v, border_color; /* Vulkan enums */
    float min_lod, max_lod, mip_lod_bias;
    uint32_t samples, sample_mask, alpha_to_coverage; /* target coverage */
};
struct g31_graphics_blit {
    int32_t src[4], dst[4]; /* x0, y0, x1, y1, including reversed axes */
};
struct g31_graphics {
    void *(*compile)(const uint32_t *vs, size_t vwords, const char *ventry,
                     const uint32_t *fs, size_t fwords, const char *fentry);
    void (*destroy)(void *pipeline);
    void *(*submit)(void *device, void *pipeline, const struct g31_graphics_draw *draw);
    /* Requires G31_GRAPHICS_MSAA4. The render target uses four sample
     * planes spaced by row_pitch * height bytes. Resolve writes one plane.
     * Borrowed descriptors and handles must stay valid through return. */
    void *(*submit4)(void *device, void *pipeline, const struct g31_graphics_draw *draw,
                     uint32_t sample_mask, uint32_t alpha_to_coverage);
    void *(*resolve4)(void *device, const struct g31_graphics_target *src,
                      const struct g31_graphics_target *dst);
    /* Requires G31_GRAPHICS_RESOLVE_REGIONS. Origins and extent in pixels.
     * Both full target records and the region are borrowed through return. */
    void *(*resolve_region4)(void *device, const struct g31_graphics_target *src,
                            const struct g31_graphics_target *dst,
                            const struct g31_graphics_region *region);
    /* Requires G31_GRAPHICS_SAMPLED. The query writes both indices for
     * a sampled program (1), neither for a solid program (0) or error (-1).
     * Submit and blit borrow all tokens and arrays until return and yield a
     * fence or NULL. The queue must retire earlier writes first. Separate
     * suballocations of one BO are allowed. Reads cannot overlap writeback.
     * Blit takes one mip, matching min/mag filters, clamp-to-edge and one
     * output sample. All rectangle endpoints must lie within the images.
     * Equal source coordinates select a constant axis, including the edge. */
    int32_t (*sampled_binding)(void *pipeline, uint32_t *set, uint32_t *binding);
    void *(*submit_sampled)(void *device, void *pipeline,
                           const struct g31_graphics_draw *draw,
                           const struct g31_graphics_sampling *sampling);
    void *(*blit_sampled)(void *device, const struct g31_graphics_sampling *source,
                         const struct g31_graphics_target *dst,
                         const struct g31_graphics_blit *region);
    /* Requires G31_GRAPHICS_REVISION. The handle is borrowed for this
     * call. Returns the raw kernel GPU revision or zero for NULL. */
    uint32_t (*gpu_revision)(void *device);
};
/* Keep original draw values across split batches. An indexed base vertex
 * uses the bit pattern of its signed offset. The sampling pointer is NULL
 * for programs without a sampled image. Tokens use base.destroy. */
struct g31_draw_values {
    uint32_t base_vertex, base_instance, draw_index;
    uint32_t samples, sample_mask, alpha_to_coverage;
};
struct g31_graphics_parameters {
    struct g31_graphics base;
    void *(*compile_draw)(const uint32_t *vs, size_t vwords, const char *ventry,
                          const uint32_t *fs, size_t fwords, const char *fentry);
    void *(*submit_draw)(void *device, void *pipeline,
                         const struct g31_graphics_draw *draw,
                         const struct g31_draw_values *values,
                         const struct g31_graphics_sampling *source);
};
/* index_offset includes firstIndex and preceding batches. width is 2 or
 * 4 bytes. vertex_offset and vertex_bytes describe the original binding.
 * gather returns a regular fence. The scratch BO holds an RG32F stream
 * with stride 8 at G31_GATHER_OFFSET once that fence succeeds. */
struct g31_vertex_gather {
    uint64_t index_offset, vertex_offset, vertex_bytes;
    uint32_t width, count;
    int32_t base;
    uint32_t attribute, stride, robust;
};
struct g31_graphics_indexed {
    struct g31_graphics_parameters base;
    void *(*gather)(void *device, void *indices, void *vertices, void *scratch,
                    const struct g31_vertex_gather *request);
};
/* One private triangle-list batch per callback. The argument span
 * holds a single 16- or 20-byte command. Offsets are absolute bytes.
 * Draw.vertex_count is zero. first_lane and count describe reserved
 * vertex slots. first_instance enables nonzero firstInstance values.
 * index_width is 0/2/4. The sampling pointer must currently be NULL.
 * Only the first physical batch may own an attachment clear. */
struct g31_indirect_draw {
    void *arguments;
    uint64_t argument_offset;
    void *indices;
    uint64_t index_offset, index_bytes, vertex_bytes;
    uint32_t attribute, index_width, draw_index, robust;
    uint32_t first_instance, samples, sample_mask, alpha_to_coverage;
    uint32_t first_lane, count, instance, reserved;
};
struct g31_graphics_indirect {
    struct g31_graphics_indexed base;
    void *(*submit_indirect)(void *device, void *pipeline,
                             const struct g31_graphics_draw *draw,
                             const struct g31_indirect_draw *command,
                             const struct g31_graphics_sampling *source);
};
/* The device compares base.draw_index with the u32 at count_offset
 * (absolute bytes). The first slot still owns any attachment clear. */
struct g31_count_draw {
    struct g31_indirect_draw base;
    void *count_buffer;
    uint64_t count_offset;
};
struct g31_graphics_count {
    struct g31_graphics_indirect base;
    void *(*submit_count)(void *device, void *pipeline,
                          const struct g31_graphics_draw *draw,
                          const struct g31_count_draw *command,
                          const struct g31_graphics_sampling *source);
};
/* Optional G31_GRAPHICS_CLEAR tail. Use [x,y,width,height] and logical
 * RGBA bytes, independent of target storage order. Borrow through return.
 * The returned fence covers preservation and all samples of the clear. */
struct g31_attachment_clear {
    uint32_t rect[4];
    uint8_t color[4];
    uint32_t samples;
};
struct g31_graphics_clear {
    struct g31_graphics_count base;
    void *(*clear_attachment)(void *device, const struct g31_graphics_target *target,
                              const struct g31_attachment_clear *clear);
};
/* Optional G31_GRAPHICS_SCISSOR tail. Borrow descriptors until return.
 * Rect is a nonempty [x,y,width,height] in framebuffer coordinates.
 * A load clear still covers the entire target, independently of rect. */
struct g31_scissored_draw {
    struct g31_draw_values values;
    uint32_t rect[4];
};
struct g31_graphics_scissor {
    struct g31_graphics_clear base;
    void *(*submit_scissored)(void *device, void *pipeline,
                              const struct g31_graphics_draw *draw,
                              const struct g31_scissored_draw *clip,
                              const struct g31_graphics_sampling *source);
};
struct g31_api_v1 {
    struct g31_header header;
    void *(*open)(int fd);
    void (*close)(void *device);
    void *(*create)(void *device, uint32_t bytes);
    void *(*import_fd)(void *device, int fd, uint64_t min_bytes);
    void (*destroy)(void *bo);
    uint32_t (*handle)(void *bo);
    int (*export_fd)(void *bo);
    int (*transfer)(void *bo, uint64_t offset, uint8_t *data, size_t bytes, bool write);
    int (*clear)(void *device, void *bo, uint32_t width, uint32_t height, uint32_t stride, uint32_t rgba);
    const struct g31_surface_registry *(*surfaces)(void);
    void *(*clear_async)(void *device, void *bo, uint32_t width, uint32_t height, uint32_t stride, uint32_t rgba);
    int (*fence_status)(void *fence);
    void (*fence_destroy)(void *fence);
    const struct g31_gl_api *(*gl)(void);
    const struct g31_interop *(*interop)(void);
    const struct g31_compute *(*compute)(void);
    /* BUFFER_TRANSFER appends to the original 144-byte prefix. Supply src
     * for a byte copy, data for a staged update, or neither for a u32 fill.
     * Unused fields must be zero. Fill/update use aligned 4-byte units,
     * updates at most 65536 bytes. Copy ranges must not overlap.
     * data is borrowed through return. NULL result means rejection.
     * Use fence_status/fence_destroy on the accepted submission. */
    void *(*transfer_buffer)(void *device, void *src, uint64_t src_offset,
                             void *dst, uint64_t dst_offset, uint64_t bytes,
                             uint32_t pattern, const uint8_t *data);
    const struct g31_graphics *(*graphics)(void);
};
const struct g31_header *g31_get_api_v1(uint16_t major, uint16_t minor, uint32_t bytes, uint64_t features);
#ifdef __cplusplus
}
#endif
#endif
