// Correctness checks for a Vulkan 1.0 driver. All drawing goes to images in
// memory; nothing is shown on a screen. harness.h describes the options.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>
#include "harness.h"
#include "shaders.h"
#include "modules.h"
#include "glsl/flow.inc"
#include "glsl/memory.inc"

enum { W = 64, H = 64, CELL = 16 }; // four by four cells
typedef float color[4];

#define INSTANCE_CALLS(X) \
    X(vkEnumeratePhysicalDevices) X(vkGetPhysicalDeviceProperties) X(vkGetPhysicalDeviceFeatures) \
    X(vkGetPhysicalDeviceMemoryProperties) X(vkGetPhysicalDeviceFormatProperties) \
    X(vkGetPhysicalDeviceQueueFamilyProperties) X(vkCreateDevice) X(vkGetDeviceProcAddr) \
    X(vkGetPhysicalDeviceImageFormatProperties)
#define DEVICE_CALLS(X) \
    X(vkCmdExecuteCommands) \
    X(vkGetDeviceQueue) X(vkCreateCommandPool) X(vkAllocateCommandBuffers) X(vkBeginCommandBuffer) \
    X(vkEndCommandBuffer) X(vkResetCommandBuffer) X(vkQueueSubmit) X(vkCreateFence) X(vkWaitForFences) \
    X(vkResetFences) X(vkCreateBuffer) X(vkGetBufferMemoryRequirements) X(vkAllocateMemory) X(vkMapMemory) \
    X(vkBindBufferMemory) X(vkCreateImage) X(vkGetImageMemoryRequirements) X(vkBindImageMemory) \
    X(vkCreateImageView) X(vkCreateRenderPass) X(vkCreateFramebuffer) X(vkCreateShaderModule) \
    X(vkCreatePipelineLayout) X(vkCreateGraphicsPipelines) X(vkCreateComputePipelines) \
    X(vkCreateDescriptorSetLayout) X(vkCreateDescriptorPool) X(vkAllocateDescriptorSets) \
    X(vkUpdateDescriptorSets) X(vkCreateSampler) X(vkCmdPipelineBarrier) X(vkCmdBeginRenderPass) \
    X(vkCmdEndRenderPass) X(vkCmdBindPipeline) X(vkCmdBindVertexBuffers) X(vkCmdBindIndexBuffer) \
    X(vkCmdBindDescriptorSets) X(vkCmdPushConstants) X(vkCmdDraw) X(vkCmdDrawIndexed) X(vkCmdDrawIndirect) \
    X(vkCmdDrawIndexedIndirect) X(vkCmdCopyImageToBuffer) X(vkCmdCopyBufferToImage) X(vkCmdCopyBuffer) \
    X(vkCmdUpdateBuffer) X(vkCmdFillBuffer) X(vkCmdDispatch) X(vkCmdDispatchIndirect) X(vkCmdClearColorImage) X(vkCmdBlitImage) \
    X(vkCmdClearAttachments) X(vkCmdSetDepthBias) X(vkCmdSetDepthBounds) X(vkCmdSetLineWidth) X(vkCmdSetViewport) X(vkCmdSetScissor) X(vkCmdCopyImage) X(vkDeviceWaitIdle) X(vkQueueWaitIdle) \
    X(vkGetFenceStatus) X(vkCreateSemaphore) X(vkDestroyImage) X(vkDestroyImageView)
#define DECLARE(name) static PFN_##name name;
INSTANCE_CALLS(DECLARE)
DEVICE_CALLS(DECLARE)

static VkInstance instance;
static VkPhysicalDevice gpu;
static VkPhysicalDeviceProperties about;
static VkPhysicalDeviceFeatures has;
static VkPhysicalDeviceMemoryProperties memory;
static VkDevice dev;
static VkQueue queue;
static VkCommandPool pool;
static VkCommandBuffer cmd, cmds[2];
static VkFence fence;

static int ok(VkResult r, const char *what) {
    if (r != VK_SUCCESS) fail("%s gives %d", what, r);
    return r == VK_SUCCESS;
}
// A step that all later ones need.
static void must(VkResult r, const char *what) {
    if (!ok(r, what)) finish();
}

static PFN_vkCmdDrawIndirectCount vkCmdDrawIndirectCount;
static void *lib;
static const char *const *extensions; // that the next device has
static uint32_t extension_count;

static void share_memory(VkDeviceSize size);
static void open_device(uint32_t version, const void *more) {
    lib = dlopen("libvulkan.so.1", RTLD_NOW);
    if (!lib) skip("no libvulkan.so.1: %s", dlerror());
    PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    PFN_vkCreateInstance create = (PFN_vkCreateInstance)get(0, "vkCreateInstance");
    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO, .pApplicationName = "vkcheck", .apiVersion = version};
    VkInstanceCreateInfo info = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, .pApplicationInfo = &app};
    must(create(&info, 0, &instance), "vkCreateInstance");
#define LOAD(name) if (!(name = (PFN_##name)get(instance, #name))) skip("no " #name);
    INSTANCE_CALLS(LOAD)
    uint32_t n = 1;
    VkResult r = vkEnumeratePhysicalDevices(instance, &n, &gpu);
    if (r < 0 || !n) skip("no device (%d)", r);
    vkGetPhysicalDeviceProperties(gpu, &about);
    vkGetPhysicalDeviceFeatures(gpu, &has);
    vkGetPhysicalDeviceMemoryProperties(gpu, &memory);
    float one = 1;
    VkDeviceQueueCreateInfo q = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, .queueCount = 1, .pQueuePriorities = &one};
    VkPhysicalDeviceFeatures want = {.robustBufferAccess = has.robustBufferAccess, .drawIndirectFirstInstance = has.drawIndirectFirstInstance,
                                     .multiDrawIndirect = has.multiDrawIndirect, .independentBlend = has.independentBlend, .textureCompressionETC2 = has.textureCompressionETC2,
                                     .occlusionQueryPrecise = has.occlusionQueryPrecise, .samplerAnisotropy = has.samplerAnisotropy, .imageCubeArray = has.imageCubeArray,
                                     .largePoints = has.largePoints, .wideLines = has.wideLines, .depthBiasClamp = has.depthBiasClamp};
    VkDeviceCreateInfo d = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, .pNext = more, .queueCreateInfoCount = 1, .pQueueCreateInfos = &q, .pEnabledFeatures = &want,
                            .enabledExtensionCount = extension_count, .ppEnabledExtensionNames = extensions};
    must(vkCreateDevice(gpu, &d, 0, &dev), "vkCreateDevice");
#define LOAD_DEVICE(name) if (!(name = (PFN_##name)vkGetDeviceProcAddr(dev, #name))) skip("no " #name);
    DEVICE_CALLS(LOAD_DEVICE)
    vkGetDeviceQueue(dev, 0, 0, &queue);
    VkCommandPoolCreateInfo p = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT};
    must(vkCreateCommandPool(dev, &p, 0, &pool), "vkCreateCommandPool");
    VkCommandBufferAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 2};
    must(vkAllocateCommandBuffers(dev, &a, cmds), "vkAllocateCommandBuffers");
    cmd = cmds[0];
    VkFenceCreateInfo f = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    must(vkCreateFence(dev, &f, 0, &fence), "vkCreateFence");
    if (share) share_memory(64 << 20);
}
static void start(void) { open_device(VK_API_VERSION_1_0, 0); }

// Change to a device that takes the number of draws from a buffer, if there is one.
static int counted_draws(VkPhysicalDeviceVulkan12Features *f) {
    PFN_vkGetInstanceProcAddr get = (PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr");
    PFN_vkEnumerateInstanceVersion versions = (PFN_vkEnumerateInstanceVersion)get(0, "vkEnumerateInstanceVersion");
    uint32_t v = VK_API_VERSION_1_0;
    if (!versions || versions(&v) || v < VK_API_VERSION_1_2) return 0;
    open_device(VK_API_VERSION_1_2, 0);
    PFN_vkGetPhysicalDeviceFeatures2 features = (PFN_vkGetPhysicalDeviceFeatures2)get(instance, "vkGetPhysicalDeviceFeatures2");
    VkPhysicalDeviceFeatures2 all = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = f};
    if (!features) return 0;
    features(gpu, &all);
    if (!f->drawIndirectCount) return 0;
    *f = (VkPhysicalDeviceVulkan12Features){.sType = f->sType, .drawIndirectCount = 1};
    open_device(VK_API_VERSION_1_2, f);
    vkCmdDrawIndirectCount = (PFN_vkCmdDrawIndirectCount)vkGetDeviceProcAddr(dev, "vkCmdDrawIndirectCount");
    return !!vkCmdDrawIndirectCount;
}

// Memory.
static uint32_t memory_type(uint32_t allowed, VkMemoryPropertyFlags wanted) {
    for (int strict = 1; strict >= 0; strict--)
        for (uint32_t i = 0; i < memory.memoryTypeCount; i++)
            if (allowed >> i & 1 && (!strict || (memory.memoryTypes[i].propertyFlags & wanted) == wanted)) return i;
    fail("no memory type in 0x%x", allowed);
    finish();
}
static VkDeviceMemory allocate(VkDeviceSize size, uint32_t type) {
    VkMemoryAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = size, .memoryTypeIndex = type};
    VkDeviceMemory m;
    must(vkAllocateMemory(dev, &a, 0, &m), "vkAllocateMemory");
    return m;
}
// One allocation for all that fits in, the way the allocators of games do it.
static struct { VkDeviceMemory m; char *map; VkDeviceSize size, used; uint32_t type; } arena;
static void share_memory(VkDeviceSize size) {
    arena.type = memory_type(~0u >> (32 - memory.memoryTypeCount), VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    arena.size = size;
    arena.m = allocate(size, arena.type);
    must(vkMapMemory(dev, arena.m, 0, VK_WHOLE_SIZE, 0, (void **)&arena.map), "vkMapMemory");
}
static VkDeviceMemory back(const VkMemoryRequirements *q, VkMemoryPropertyFlags wanted, VkDeviceSize *at) {
    VkDeviceSize grain = q->alignment > about.limits.bufferImageGranularity ? q->alignment : about.limits.bufferImageGranularity;
    *at = (arena.used + grain - 1) / grain * grain;
    if (arena.m && q->memoryTypeBits >> arena.type & 1 && *at + q->size <= arena.size) {
        arena.used = *at + q->size;
        return arena.m;
    }
    *at = 0;
    return allocate(q->size, memory_type(q->memoryTypeBits, wanted));
}

// Buffers. All of them are visible to the program.
struct buffer { VkBuffer b; VkDeviceMemory m; void *map; VkDeviceSize size; };

static struct buffer buffer(VkDeviceSize size, VkBufferUsageFlags usage, const void *data) {
    struct buffer r = {.size = size};
    VkBufferCreateInfo i = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
    must(vkCreateBuffer(dev, &i, 0, &r.b), "vkCreateBuffer");
    VkMemoryRequirements q;
    vkGetBufferMemoryRequirements(dev, r.b, &q);
    VkDeviceSize at;
    r.m = back(&q, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &at);
    must(vkBindBufferMemory(dev, r.b, r.m, at), "vkBindBufferMemory");
    if (r.m == arena.m) r.map = arena.map + at;
    else must(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map), "vkMapMemory");
    if (data) memcpy(r.map, data, size);
    return r;
}
enum { VERTICES = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, INDICES = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT };

// Formats and images.
struct format { const char *name; VkFormat f; int parts, tol, srgb, bytes; };
static const struct format formats[] = {
    {"rgba8", VK_FORMAT_R8G8B8A8_UNORM, 4, 1, 0, 4},
    {"bgra8", VK_FORMAT_B8G8R8A8_UNORM, 4, 1, 0, 4},
    {"abgr8", VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4, 1, 0, 4},
    {"srgb8a8", VK_FORMAT_R8G8B8A8_SRGB, 4, 2, 1, 4},
    {"rgb565", VK_FORMAT_R5G6B5_UNORM_PACK16, 3, 5, 0, 2},
    {"r8", VK_FORMAT_R8_UNORM, 1, 1, 0, 1},
    {"rg8", VK_FORMAT_R8G8_UNORM, 2, 1, 0, 2},
    {"rg16f", VK_FORMAT_R16G16_SFLOAT, 2, 1, 0, 4},
    {"rgba16f", VK_FORMAT_R16G16B16A16_SFLOAT, 4, 1, 0, 8},
    {"rgba4", VK_FORMAT_R4G4B4A4_UNORM_PACK16, 4, 9, 0, 2},
    {"rgb10a2", VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 1, 0, 4},
};
enum { FORMATS = sizeof formats / sizeof *formats, RGBA8 = 0, BGRA8 = 1, SRGB = 3, R8 = 5, RG16F = 7, RGBA16F = 8 };
static const struct format depth_formats[] = {
    {"d16", VK_FORMAT_D16_UNORM, 1, 1, 0, 2}, {"d24s8", VK_FORMAT_D24_UNORM_S8_UINT, 1, 1, 0, 4}, {"d32f", VK_FORMAT_D32_SFLOAT, 1, 1, 0, 4},
    {"x8d24", VK_FORMAT_X8_D24_UNORM_PACK32, 1, 1, 0, 4},
};
enum { DEPTHS = 4 };

static VkFormatFeatureFlags can(const struct format *f) {
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(gpu, f->f, &p);
    return p.optimalTilingFeatures;
}
static float half(uint16_t h) {
    int e = h >> 10 & 31, m = h & 1023;
    float v = e == 0 ? ldexpf(m, -24) : e == 31 ? (m ? NAN : INFINITY) : ldexpf(m + 1024, e - 25);
    return h >> 15 ? -v : v;
}
static void decode(const struct format *f, const uint8_t *p, color out) {
    uint16_t s[4];
    uint32_t w;
    memcpy(s, p, f->bytes > 8 ? 8 : f->bytes);
    memcpy(&w, p, f->bytes > 4 ? 4 : f->bytes);
    out[0] = out[1] = out[2] = 0, out[3] = 1;
    switch (f->f) {
    case VK_FORMAT_B8G8R8A8_UNORM: for (int i = 0; i < 4; i++) out[i] = p[i == 3 ? 3 : 2 - i] / 255.f; break;
    case VK_FORMAT_R5G6B5_UNORM_PACK16: out[0] = (s[0] >> 11) / 31.f, out[1] = (s[0] >> 5 & 63) / 63.f, out[2] = (s[0] & 31) / 31.f; break;
    case VK_FORMAT_R4G4B4A4_UNORM_PACK16: for (int i = 0; i < 4; i++) out[i] = (s[0] >> (12 - 4 * i) & 15) / 15.f; break;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: for (int i = 0; i < 4; i++) out[i] = i == 3 ? (w >> 30) / 3.f : (w >> 10 * i & 1023) / 1023.f; break;
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT: for (int i = 0; i < f->parts; i++) out[i] = half(s[i]); break;
    default: for (int i = 0; i < f->parts; i++) out[i] = p[i] / 255.f;
    }
}
static float to_srgb(float c) { return c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1 / 2.4f) - 0.055f; }

struct image {
    VkImage i;
    VkDeviceMemory m;
    VkDeviceSize m_at;
    VkImageView v;
    const struct format *f;
    int w, h, samples;
    VkImageAspectFlags aspect;
    VkImageLayout at;
    color want[H][W];
};
// The memory of an earlier image can serve this one.
static struct image *image_in(struct image *old, const struct format *f, int w, int h, VkImageUsageFlags usage, int samples) {
    struct image *r = calloc(1, sizeof *r);
    r->f = f, r->w = w, r->h = h, r->samples = samples;
    r->aspect = f->f == VK_FORMAT_D16_UNORM || f->f == VK_FORMAT_D32_SFLOAT || f->f == VK_FORMAT_X8_D24_UNORM_PACK32 ? VK_IMAGE_ASPECT_DEPTH_BIT
              : f->f == VK_FORMAT_D24_UNORM_S8_UINT ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f->f, .extent = {w, h, 1},
        .mipLevels = 1, .arrayLayers = 1, .samples = samples, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    VkImageFormatProperties limits;
    if (vkGetPhysicalDeviceImageFormatProperties(gpu, f->f, c.imageType, c.tiling, usage, 0, &limits) || !(limits.sampleCounts & samples))
        skip("%s has no images for this", f->name);
    must(vkCreateImage(dev, &c, 0, &r->i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, r->i, &q);
    if (old) r->m = old->m, r->m_at = old->m_at;
    else r->m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &r->m_at);
    must(vkBindImageMemory(dev, r->i, r->m, r->m_at), "vkBindImageMemory");
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = r->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f->f,
        .subresourceRange = {r->aspect, 0, 1, 0, 1}};
    if (usage & ~(VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)) must(vkCreateImageView(dev, &v, 0, &r->v), "vkCreateImageView");
    return r;
}
static struct image *image(const struct format *f, VkImageUsageFlags usage, int samples) { return image_in(0, f, W, H, usage, samples); }
static struct image *target(const struct format *f) {
    if (!(can(f) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) skip("%s is not a color target", f->name);
    return image(f, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
}
static struct image *depth_image(const struct format *f, VkImageUsageFlags more) {
    if (!(can(f) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) skip("%s is not a depth format here", f->name);
    return image(f, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | more, 1);
}

// Commands.
static void begin(void) {
    VkCommandBufferBeginInfo b = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    must(vkResetCommandBuffer(cmd, 0), "vkResetCommandBuffer");
    must(vkBeginCommandBuffer(cmd, &b), "vkBeginCommandBuffer");
}
static void end(void) { must(vkEndCommandBuffer(cmd), "vkEndCommandBuffer"); }
static void submit(int count) {
    VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = count, .pCommandBuffers = count == 1 ? &cmd : cmds};
    must(vkQueueSubmit(queue, 1, &s, fence), "vkQueueSubmit");
    must(vkWaitForFences(dev, 1, &fence, 1, 10000000000ull), "vkWaitForFences");
    must(vkResetFences(dev, 1, &fence), "vkResetFences");
}
static void run(void) {
    end();
    submit(1);
}
static void sync_all(void) {
    VkMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &b, 0, 0, 0, 0);
}
static void move(struct image *t, VkImageLayout to) {
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = t->at, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = t->i, .subresourceRange = {t->aspect, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    t->at = to;
}

// A render pass with its framebuffer. Pipelines are for one of its steps, with `samples` if
// these are not those of the first color.
struct pass { VkRenderPass rp; VkFramebuffer fb; struct image *c[2], *z; VkImageLayout z_at; int colors, load, samples; uint32_t w, h, step; };

static struct pass make_pass_at(struct image *a, struct image *b, struct image *z, VkImageLayout l, int load) {
    struct image *any = a ? a : z;
    struct pass p = {.c = {a, b}, .z = z, .z_at = l, .colors = !!a + !!b, .load = load, .w = any->w, .h = any->h};
    VkAttachmentDescription d[3] = {0};
    VkAttachmentReference r[2], zr;
    VkImageView views[3];
    int n = 0;
    for (; n < p.colors; n++) {
        d[n] = (VkAttachmentDescription){.format = p.c[n]->f->f, .samples = p.c[n]->samples, .loadOp = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR,
            .storeOp = VK_ATTACHMENT_STORE_OP_STORE, .stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = load ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        r[n] = (VkAttachmentReference){n, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        views[n] = p.c[n]->v;
    }
    if (z) {
        VkAttachmentLoadOp op = load ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        d[n] = (VkAttachmentDescription){.format = z->f->f, .samples = z->samples, .loadOp = op, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = z->aspect & VK_IMAGE_ASPECT_STENCIL_BIT ? op : VK_ATTACHMENT_LOAD_OP_DONT_CARE,
            .stencilStoreOp = z->aspect & VK_IMAGE_ASPECT_STENCIL_BIT ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = load ? l : VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = l};
        zr = (VkAttachmentReference){n, l};
        views[n++] = z->v;
    }
    VkSubpassDescription s = {.colorAttachmentCount = p.colors, .pColorAttachments = r, .pDepthStencilAttachment = z ? &zr : 0};
    VkRenderPassCreateInfo i = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = n, .pAttachments = d, .subpassCount = 1, .pSubpasses = &s};
    must(vkCreateRenderPass(dev, &i, 0, &p.rp), "vkCreateRenderPass");
    VkFramebufferCreateInfo f = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = p.rp, .attachmentCount = n, .pAttachments = views,
        .width = p.w, .height = p.h, .layers = 1};
    must(vkCreateFramebuffer(dev, &f, 0, &p.fb), "vkCreateFramebuffer");
    return p;
}
static struct pass make_pass(struct image *a, struct image *b, struct image *z, int load) {
    return make_pass_at(a, b, z, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL, load);
}
static const color GRAY = {0.2f, 0.2f, 0.2f, 1};

// Command buffers with a part of a pass. The option -2 puts the commands of each pass into one.
static VkCommandBuffer outer;
static VkCommandBuffer part(void) {
    VkCommandBufferAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .level = VK_COMMAND_BUFFER_LEVEL_SECONDARY, .commandBufferCount = 1};
    VkCommandBuffer c;
    must(vkAllocateCommandBuffers(dev, &a, &c), "vkAllocateCommandBuffers");
    return c;
}
static void go_in(VkCommandBuffer c, struct pass *p, int named, VkCommandBufferUsageFlags flags) {
    VkCommandBufferInheritanceInfo i = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO, .renderPass = p->rp, .subpass = p->step, .framebuffer = named ? p->fb : 0};
    VkCommandBufferBeginInfo b = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT | flags, .pInheritanceInfo = &i};
    outer = cmd, cmd = c;
    must(vkBeginCommandBuffer(cmd, &b), "vkBeginCommandBuffer of a part");
}
static VkCommandBuffer go_out(void) {
    VkCommandBuffer c = cmd;
    must(vkEndCommandBuffer(cmd), "vkEndCommandBuffer of a part");
    cmd = outer, outer = 0;
    return c;
}

static void enter_with(struct pass *p, const color c, float depth, uint32_t stencil) {
    VkClearValue v[3] = {0};
    for (int i = 0; i < p->colors; i++) {
        memcpy(v[i].color.float32, c, sizeof(color));
        if (!p->load)
            for (int j = 0; j < W * H; j++) memcpy(p->c[i]->want[j / W][j % W], c, sizeof(color));
        p->c[i]->at = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    v[p->colors].depthStencil = (VkClearDepthStencilValue){depth, stencil};
    if (p->z) p->z->at = p->z_at;
    VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = p->rp, .framebuffer = p->fb, .renderArea = {{0, 0}, {p->w, p->h}},
        .clearValueCount = p->colors + !!p->z, .pClearValues = v};
    vkCmdBeginRenderPass(cmd, &b, split ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE);
    static int parts;
    if (split) go_in(part(), p, parts++ & 1, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
}
static void enter(struct pass *p) { enter_with(p, GRAY, 1, 0); }
static void leave(void) {
    if (outer) {
        VkCommandBuffer c = go_out();
        vkCmdExecuteCommands(cmd, 1, &c);
    }
    vkCmdEndRenderPass(cmd);
    sync_all();
}

// Pipelines.
struct pipe {
    const uint32_t *vs, *fs;
    size_t vs_size, fs_size;
    const VkSpecializationInfo *vspec, *fspec;
    VkPrimitiveTopology topology;
    int bindings, attrs;
    VkVertexInputBindingDescription b[16];
    VkVertexInputAttributeDescription a[16];
    VkPipelineColorBlendAttachmentState blend;
    VkPipelineDepthStencilStateCreateInfo ds;
    VkPipelineLayout layout;
    VkViewport view; // the whole target if empty
    VkRect2D clip; // the same
    float bias, slope, limit;
    float width; // of lines, 1 if nothing is given
    int dynamic; // the depth bias, the width of lines and the depth bounds
    VkSampleMask mask; // the samples to write, or 0 for all
    int nothing; // its triangles end before they are pixels
};
#define PIPE(VS, FS) {.vs = VS, .vs_size = sizeof VS, .fs = FS, .fs_size = sizeof FS, .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, .blend = {.colorWriteMask = 15}}

static VkPipelineLayout layout_with(VkDescriptorSetLayout set, int pushed) {
    VkPushConstantRange r = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, 48};
    VkPipelineLayoutCreateInfo i = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = !!set, .pSetLayouts = &set, .pushConstantRangeCount = pushed, .pPushConstantRanges = &r};
    VkPipelineLayout l;
    must(vkCreatePipelineLayout(dev, &i, 0, &l), "vkCreatePipelineLayout");
    return l;
}
static VkPipelineLayout layout(VkDescriptorSetLayout set) { return layout_with(set, 0); }
static VkShaderModule module(const uint32_t *code, size_t size) {
    static struct { const uint32_t *code; VkShaderModule m; } made[32];
    int i = 0;
    for (; made[i].code; i++)
        if (made[i].code == code) return made[i].m;
    VkShaderModuleCreateInfo c = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    must(vkCreateShaderModule(dev, &c, 0, &made[i].m), "vkCreateShaderModule");
    made[i].code = code;
    return made[i].m;
}
static VkPipeline build(struct pipe *p, struct pass *pass) { // without a fragment shader if there is none
    if (!p->layout) p->layout = layout(0);
    VkPipelineShaderStageCreateInfo st[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = module(p->vs, p->vs_size), .pName = "main", .pSpecializationInfo = p->vspec},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = p->fs ? module(p->fs, p->fs_size) : 0, .pName = "main", .pSpecializationInfo = p->fspec}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = p->bindings,
        .pVertexBindingDescriptions = p->b, .vertexAttributeDescriptionCount = p->attrs, .pVertexAttributeDescriptions = p->a};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = p->topology};
    VkViewport view = {0, 0, pass->w, pass->h, 0, 1};
    if (p->view.width) view = p->view;
    VkRect2D all = {{0, 0}, {pass->w, pass->h}};
    if (p->clip.extent.width) all = p->clip;
    VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &view, .scissorCount = 1, .pScissors = &all};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = p->width ? p->width : 1, .rasterizerDiscardEnable = !!p->nothing,
        .depthBiasEnable = p->dynamic || p->bias || p->slope, .depthBiasConstantFactor = p->bias, .depthBiasSlopeFactor = p->slope, .depthBiasClamp = p->limit};
    static const VkDynamicState states[] = {VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_LINE_WIDTH, VK_DYNAMIC_STATE_DEPTH_BOUNDS};
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .dynamicStateCount = 3, .pDynamicStates = states};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = pass->samples ? pass->samples : pass->colors ? pass->c[0]->samples : 1,
        .pSampleMask = p->mask ? &p->mask : 0};
    VkPipelineColorBlendAttachmentState blends[2] = {p->blend, p->blend};
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = pass->colors, .pAttachments = blends};
    p->ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    VkGraphicsPipelineCreateInfo i = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 1 + !!p->fs, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia,
        .pViewportState = &vp, .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb, .pDepthStencilState = &p->ds, .pDynamicState = p->dynamic ? &dy : 0, .layout = p->layout, .renderPass = pass->rp, .subpass = pass->step};
    VkPipeline r = 0;
    must(vkCreateGraphicsPipelines(dev, 0, 1, &i, 0, &r), "vkCreateGraphicsPipelines");
    return r;
}
static void use(VkPipeline p) { vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p); }
static void bind(int slot, struct buffer *b, VkDeviceSize offset) { vkCmdBindVertexBuffers(cmd, slot, 1, &b->b, &offset); }

// Expected pictures.
static void fill(struct image *t, int x0, int y0, int x1, int y1, const color c) {
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) memcpy(t->want[y][x], c, sizeof(color));
}
static void cell(struct image *t, int n, const color c) {
    int x = n % 4 * CELL, y = n / 4 % 4 * CELL;
    fill(t, x, y, x + CELL, y + CELL, c);
}
static void tint(struct image *t, int n, int swapped) {
    color c = {n % 4 / 3.f, n / 4 % 4 / 3.f, 1, 1}, s = {c[1], c[0], 1, 1};
    cell(t, n, swapped ? s : c);
}
static struct buffer fetch(struct image *t) {
    struct buffer b = buffer(t->w * t->h * t->f->bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    memset(b.map, 0xa5, b.size);
    begin();
    VkImageLayout back = t->at;
    move(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy c = {.imageSubresource = {t->aspect & ~VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1}, .imageExtent = {t->w, t->h, 1}};
    vkCmdCopyImageToBuffer(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.b, 1, &c);
    move(t, back);
    sync_all();
    run();
    return b;
}
static void compare(struct image *t, const char *what) {
    struct buffer b = fetch(t);
    int wrong = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            color got;
            decode(t->f, (uint8_t *)b.map + (y * W + x) * t->f->bytes, got);
            int bad = 0;
            for (int i = 0; i < t->f->parts; i++) {
                float w = t->want[y][x][i];
                if (t->f->srgb && i < 3) w = to_srgb(w);
                bad |= !(fabsf(got[i] - w) <= (t->f->tol + 0.51f) / 255);
            }
            if (bad && !wrong++)
                fail("%s: pixel %d,%d is %.3f %.3f %.3f %.3f, not %.3f %.3f %.3f %.3f", what, x, y, got[0], got[1], got[2], got[3],
                     t->want[y][x][0], t->want[y][x][1], t->want[y][x][2], t->want[y][x][3]);
        }
    if (wrong) {
        size_t n = strlen(why);
        if (n < sizeof why - 20 && failures == 1) snprintf(why + n, sizeof why - n, " (%d wrong)", wrong);
    }
}

// Vertex and instance numbers.
enum { ATTR = 1, INDEX16 = 2, INDEX32 = 4, OFFSET = 8, STRIP = 16, FAN = 32, MRT = 64, TWO_CHANNELS = 128, FAR = 256, INSTANCE = 512, WHERE = 1024, SHALLOW = 2048, INDIRECT = 4096, SPREAD = 8192 };
static const struct ids { const char *name; int how; } ids[] = {
    {"vid-list", 0}, {"vid-index16", INDEX16}, {"vid-index32", INDEX32}, {"vid-offset", INDEX16 | OFFSET}, {"vid-strip", STRIP}, {"vid-strip-offset", STRIP | INDEX16 | OFFSET},
    {"vid-fan", FAN}, {"vid-far", FAR}, {"vid-far-index32", FAR | INDEX32}, {"vid-far-offset", FAR | INDEX16 | OFFSET}, {"vid-spread", SPREAD | INDEX32}, {"vid-indirect", INDIRECT}, {"vid-indirect-offset", INDIRECT | INDEX16 | OFFSET},
    {"vid-attr", ATTR}, {"vid-attr-index16", ATTR | INDEX16}, {"vid-attr-offset", ATTR | INDEX16 | OFFSET}, {"vid-attr-index32", ATTR | INDEX32}, {"vid-attr-spread", ATTR | SPREAD | INDEX16},
    {"vid-mrt", MRT}, {"vid-offset-mrt", INDEX16 | OFFSET | MRT}, {"vid-attr-mrt", ATTR | MRT}, {"vid-attr-offset-mrt", ATTR | INDEX16 | OFFSET | MRT}, {"vid-strip-mrt", STRIP | MRT}, {"vid-fan-mrt", FAN | MRT},
    {"vid-rg16f", TWO_CHANNELS}, {"vid-attr-rg16f", ATTR | TWO_CHANNELS}, {"vid-offset-rg16f", TWO_CHANNELS | INDEX16 | OFFSET}, {"vid-d16", SHALLOW}, {"vid-attr-d16", ATTR | SHALLOW}, {"vid-offset-d16", SHALLOW | INDEX16 | OFFSET},
    {"iid-list", INSTANCE}, {"iid-index16", INSTANCE | INDEX16}, {"iid-far", INSTANCE | FAR}, {"iid-indirect", INSTANCE | INDIRECT}, {"iid-attr", INSTANCE | ATTR}, {"iid-attr-index16", INSTANCE | ATTR | INDEX16}, {"iid-attr-offset", INSTANCE | ATTR | INDEX16 | OFFSET},
    {"iid-where", INSTANCE | ATTR | WHERE}, {"iid-where-index16", INSTANCE | ATTR | WHERE | INDEX16}, {"iid-where-far", INSTANCE | ATTR | WHERE | FAR},
    {"iid-mrt", INSTANCE | MRT}, {"iid-attr-mrt", INSTANCE | ATTR | MRT}, {"iid-where-mrt", INSTANCE | ATTR | WHERE | MRT}, {"iid-attr-rg16f", INSTANCE | ATTR | TWO_CHANNELS}, {"iid-attr-d16", INSTANCE | ATTR | SHALLOW},
};
enum { IDS = sizeof ids / sizeof *ids };

static const float corners[6][2] = {{0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1}};

static void numbers(int arg) {
    int how = ids[arg].how, per = how & (STRIP | FAN) ? 4 : 6, base = how & FAR ? 16 * 40 : 0;
    struct image *t = target(&formats[how & TWO_CHANNELS ? RG16F : RGBA8]), *u = how & MRT ? target(&formats[RGBA8]) : 0;
    struct image *z = how & SHALLOW ? depth_image(&depth_formats[0], 0) : 0;
    struct pass pass = make_pass(t, u, z, 0);
    struct pipe p = PIPE(VID_LIST_VS, COLOR_FS);
#define VS(name) p.vs = name, p.vs_size = sizeof name
    if (how & STRIP) VS(VID_STRIP_VS), p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    if (how & FAN) VS(VID_FAN_VS), p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    if (how & ATTR) VS(VID_ATTR_VS);
    if (how & INSTANCE) VS(IID_LIST_VS);
    if ((how & INSTANCE) && (how & ATTR)) VS(IID_ATTR_VS);
    if (how & WHERE) VS(IID_BOTH_VS);
    if (how & MRT) p.fs = COLOR2_FS, p.fs_size = sizeof COLOR2_FS;
    int cells = base + 16, vertices = cells * per;
    float (*v)[2] = calloc(vertices, sizeof *v), *w = calloc(cells, sizeof *w);
    for (int i = 0; i < vertices; i++) memcpy(v[i], corners[i % 6], sizeof *v);
    for (int i = 0; i < cells; i++) w[i] = i % 16;
    struct buffer vb = buffer(vertices * sizeof *v, VERTICES, v), wb = buffer(cells * sizeof *w, VERTICES, w);
    if (how & ATTR) {
        p.b[p.bindings++] = (VkVertexInputBindingDescription){0, sizeof *v, VK_VERTEX_INPUT_RATE_VERTEX};
        p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    }
    if (how & WHERE) {
        p.b[p.bindings++] = (VkVertexInputBindingDescription){1, sizeof *w, VK_VERTEX_INPUT_RATE_INSTANCE};
        p.a[p.attrs++] = (VkVertexInputAttributeDescription){1, 1, VK_FORMAT_R32_SFLOAT, 0};
    }
    p.ds.depthTestEnable = p.ds.depthWriteEnable = !!z, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    static const int picks[] = {0, 3, 6, 13};
    // An index buffer: for each pick a run of its own, or one run for all with an offset.
    uint32_t index[4 * 6 * 2];
    int wide = how & INDEX32, count = 0;
    for (int i = 0; i < 4; i++)
        for (int k = 0; k < per; k++) {
            int c = how & (OFFSET | INSTANCE) ? 0 : base + picks[i];
            if (how & SPREAD && i % 2) c = base + picks[i]; // one draw below reads two far runs
            index[count++] = c * per + k;
        }
    uint16_t narrow[4 * 6 * 2];
    for (int i = 0; i < count; i++) narrow[i] = index[i];
    struct buffer ib = buffer(wide ? sizeof index : sizeof narrow, INDICES, wide ? (void *)index : (void *)narrow);
    uint32_t args[4][5];
    for (int i = 0; i < 4; i++) {
        int c = base + picks[i];
        if (how & (INDEX16 | INDEX32)) {
            uint32_t a[5] = {per, how & INSTANCE ? 2 : 1, i * per, how & OFFSET ? (how & INSTANCE ? 6 * 7 : c * per) : 0, how & INSTANCE ? c : 0};
            memcpy(args[i], a, sizeof a);
        } else {
            uint32_t a[5] = {per, how & INSTANCE ? 2 : 1, how & INSTANCE ? 0 : c * per, how & INSTANCE ? c : 0, 0};
            memcpy(args[i], a, sizeof a);
        }
    }
    struct buffer indirect = buffer(sizeof args, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, args);
    if (how & INDIRECT && how & INSTANCE && !has.drawIndirectFirstInstance) skip("no first instance in indirect draws");
    VkPipeline pipeline = build(&p, &pass);
    for (int round = 0; round < 3; round++) {
        begin();
        enter(&pass);
        use(pipeline);
        if (how & ATTR) bind(0, &vb, 0);
        if (how & WHERE) bind(1, &wb, 0);
        if (how & (INDEX16 | INDEX32)) vkCmdBindIndexBuffer(cmd, ib.b, 0, wide ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
        for (int i = 0; i < 4; i++) {
            if (how & SPREAD) {
                if (i % 2) continue;
                vkCmdDrawIndexed(cmd, 2 * per, 1, i * per, 0, 0);
            } else if (how & INDIRECT) {
                if (how & INDEX16) vkCmdDrawIndexedIndirect(cmd, indirect.b, i * sizeof *args, 1, 0);
                else vkCmdDrawIndirect(cmd, indirect.b, i * sizeof *args, 1, 0);
            } else if (how & (INDEX16 | INDEX32)) {
                vkCmdDrawIndexed(cmd, args[i][0], args[i][1], args[i][2], args[i][3], args[i][4]);
            } else {
                vkCmdDraw(cmd, args[i][0], args[i][1], args[i][2], args[i][3]);
            }
        }
        leave();
        run();
        for (int i = 0; i < 4; i++)
            for (int k = 0; k <= !!(how & INSTANCE); k++) {
                tint(t, picks[i] + k, 0);
                if (u) tint(u, picks[i] + k, 1);
            }
        char what[40];
        snprintf(what, sizeof what, "round %d", round);
        compare(t, what);
        if (u) compare(u, "second target");
    }
}

// Specialization constants.
static VkPipeline special(const uint32_t *fs, size_t size, struct pass *pass, const VkSpecializationInfo *vspec, const VkSpecializationInfo *fspec) {
    struct pipe p = PIPE(SPEC_VS, SPEC_FS);
    p.fs = fs, p.fs_size = size, p.vspec = vspec, p.fspec = fspec;
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    return build(&p, pass);
}
enum { SPEC_NONE, SPEC_VALUES, SPEC_EMPTY, SPEC_OTHER, SPEC_COMPUTED, SPECS };
static const char *const specs[] = {"default", "values", "empty", "other", "computed"};

static void special_constants(int arg) {
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    // Four pipelines of the same two modules, each with values of its own.
    struct values { float r; int32_t g; uint32_t b; int32_t cell; } v[4] = {{0.75f, 3, 1, 1}, {0.5f, 4, 0, 6}, {0, 0, 1, 11}, {1, 2, 0, 12}};
    static const VkSpecializationMapEntry map[] = {{3, 12, 4}, {0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {77, 0, 4}};
    VkPipeline pipelines[4];
    VkSpecializationInfo info[4];
    for (int i = 0; i < 4; i++) {
        info[i] = (VkSpecializationInfo){5, map, sizeof v[i], &v[i]};
        if (arg == SPEC_EMPTY) info[i].mapEntryCount = 0;
        if (arg == SPEC_OTHER) info[i].mapEntryCount = 1, info[i].pMapEntries = &map[4];
        const VkSpecializationInfo *s = arg == SPEC_NONE ? 0 : &info[i];
        pipelines[i] = arg == SPEC_COMPUTED ? special(SPEC_OP_FS, sizeof SPEC_OP_FS, &pass, s, s) : special(SPEC_FS, sizeof SPEC_FS, &pass, s, s);
    }
    begin();
    enter(&pass);
    bind(0, &vb, 0);
    for (int i = 0; i < 4; i++) {
        use(pipelines[i]);
        vkCmdDraw(cmd, 6, 1, 0, 0);
        int n = v[i].g;
        color given = {v[i].r, v[i].g / 4.f, v[i].b, 1}, plain = {0.25f, 0.25f, 0, 1};
        color computed = {(n * 2 + 1) / 16.f, n > 2 ? 0.75f : 0.375f, n > 2, 1};
        if (arg == SPEC_VALUES || arg == SPEC_COMPUTED) cell(t, v[i].cell, arg == SPEC_VALUES ? given : computed);
        else cell(t, 0, plain);
    }
    leave();
    run();
    compare(t, "picture");
}

// A buffer that changes between two passes of one submission.
static const char *const changes[] = {"update", "copy", "image", "compute", "host", "fill"};
enum { UPDATE, COPY, FROM_IMAGE, COMPUTE, HOST, FILL, CHANGES };
static const char *const kinds[] = {"vertices", "indices", "constants", "strip"};
enum { VERTEX_DATA, INDEX_DATA, CONSTANT_DATA, STRIP_DATA, KINDS };

struct vertex { float p[3]; color c; };
static void quad_at(struct vertex v[6], int x0, int y0, int x1, int y1, float z, const color c) {
    for (int i = 0; i < 6; i++) {
        v[i].p[0] = (corners[i][0] ? x1 : x0) * 2.f / W - 1;
        v[i].p[1] = (corners[i][1] ? y1 : y0) * 2.f / H - 1;
        v[i].p[2] = z;
        memcpy(v[i].c, c, sizeof(color));
    }
}
static void quad(struct vertex v[6], int cell, const color c) {
    int x = cell % 4 * CELL, y = cell / 4 * CELL;
    quad_at(v, x, y, x + CELL, y + CELL, 0.5f, c);
}
static void vertex_input(struct pipe *p) {
    p->b[p->bindings++] = (VkVertexInputBindingDescription){0, sizeof(struct vertex), VK_VERTEX_INPUT_RATE_VERTEX};
    p->a[p->attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0};
    p->a[p->attrs++] = (VkVertexInputAttributeDescription){1, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 12};
}
// Draw a rectangle with vertices of its own.
static void rect(int x0, int y0, int x1, int y1, const color c, float z) {
    static struct buffer b;
    static int used;
    if (!b.b) b = buffer(256 * 6 * sizeof(struct vertex), VERTICES, 0);
    quad_at((struct vertex *)b.map + used * 6, x0, y0, x1, y1, z, c);
    bind(0, &b, 0);
    vkCmdDraw(cmd, 6, 1, 6 * used++, 0);
}
static VkDescriptorSetLayout set_layout(int n, VkDescriptorType type, VkShaderStageFlags stages) {
    VkDescriptorSetLayoutBinding b[4];
    for (int i = 0; i < n; i++) b[i] = (VkDescriptorSetLayoutBinding){i, type, 1, stages, 0};
    VkDescriptorSetLayoutCreateInfo c = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = n, .pBindings = b};
    VkDescriptorSetLayout l;
    must(vkCreateDescriptorSetLayout(dev, &c, 0, &l), "vkCreateDescriptorSetLayout");
    return l;
}
static VkDescriptorSet descriptors(VkDescriptorSetLayout l, int n, VkDescriptorType type) {
    VkDescriptorPoolSize s = {type, n};
    VkDescriptorPoolCreateInfo c = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &s};
    VkDescriptorPool p;
    must(vkCreateDescriptorPool(dev, &c, 0, &p), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = p, .descriptorSetCount = 1, .pSetLayouts = &l};
    VkDescriptorSet d;
    must(vkAllocateDescriptorSets(dev, &a, &d), "vkAllocateDescriptorSets");
    return d;
}
static void describe(VkDescriptorSet s, int slot, VkDescriptorType type, struct buffer *b) {
    VkDescriptorBufferInfo i = {b->b, 0, VK_WHOLE_SIZE};
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = slot, .descriptorCount = 1, .descriptorType = type, .pBufferInfo = &i};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
}
static VkPipeline compute(const uint32_t *code, size_t size, VkPipelineLayout l) {
    VkComputePipelineCreateInfo i = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module(code, size), .pName = "main"}, .layout = l};
    VkPipeline p = 0;
    VkResult r = vkCreateComputePipelines(dev, 0, 1, &i, 0, &p);
    if (r) skip("the compute shader is refused (%d)", r);
    return p;
}

// Draws a quad, changes the data it reads, draws it again.
static void changed(int arg) {
    int how = arg % CHANGES, kind = arg / CHANGES % KINDS, split = arg / CHANGES / KINDS, strip = kind == STRIP_DATA;
    if (strip) kind = VERTEX_DATA;
    if (how == HOST && split != 1) skip("the program cannot write in the middle of a submission");
    if ((how == FROM_IMAGE || how == COMPUTE || how == FILL) && kind != VERTEX_DATA && !(how == FILL && kind == CONSTANT_DATA)) skip("not made");
    if (how == FILL && kind == VERTEX_DATA) skip("not made");
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), second = make_pass(t, 0, 0, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    if (strip) p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    VkDescriptorSet set = 0;
    enum { ROUNDS = 6 };
    static const color A = {0.8f, 0.2f, 0.6f, 1}, B = {0.4f, 0.8f, 0.2f, 1};
    VkBufferUsageFlags use_bits = VERTICES | INDICES | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    struct vertex v[16][6], w[6];
    uint16_t idx[16][6];
    for (int c = 0; c < 16; c++) {
        quad(v[c], c, c % 2 ? B : A);
        for (int k = 0; k < 6; k++) idx[c][k] = c * 6 + k;
        if (strip) v[c][3] = v[c][5], v[c][4] = v[c][5]; // corners 0 1 2 5
    }
    struct buffer all = buffer(sizeof v, VERTICES, v);
    struct buffer data = buffer(256, use_bits, 0), from = buffer(256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    if (kind == CONSTANT_DATA) {
        VkDescriptorSetLayout l = set_layout(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, VK_SHADER_STAGE_FRAGMENT_BIT);
        p.layout = layout(l), p.fs = UBO_FS, p.fs_size = sizeof UBO_FS;
        set = descriptors(l, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
        describe(set, 0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, &data);
    }
    VkPipeline pipeline = build(&p, &first), mover = 0;
    VkDescriptorSet moving = 0;
    VkPipelineLayout ml = 0;
    if (how == COMPUTE) {
        VkDescriptorSetLayout l = set_layout(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
        ml = layout(l);
        mover = compute(MOVE_CS, sizeof MOVE_CS, ml);
        moving = descriptors(l, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        describe(moving, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &from);
        describe(moving, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &data);
    }
    struct image *stage = how == FROM_IMAGE ? image(&formats[RGBA8], VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1) : 0;
    for (int round = 0; round < ROUNDS; round++) {
        int cells[2] = {round, 15 - round};
        color colors[2] = {{round / 8.f, 0.5f, 0.25f, 1}, {0.75f, round / 8.f, 0.5f, 1}};
        uint32_t filled = 0;
        begin();
        for (int half = 0; half < 2; half++) {
            const void *bytes = kind == VERTEX_DATA ? (void *)memcpy(w, v[cells[half]], sizeof w) : kind == INDEX_DATA ? (void *)idx[cells[half]] : (void *)colors[half];
            size_t size = kind == VERTEX_DATA ? sizeof w : kind == INDEX_DATA ? sizeof idx[0] : sizeof(color);
            if (half && split) {
                end();
                if (split == 1) submit(1), begin();
                else cmd = cmds[1], begin();
            }
            if (!half && round == 0) {
                memcpy(data.map, bytes, size);
            } else if (how == HOST) {
                memcpy(data.map, bytes, size);
            } else if (how == UPDATE || (!half && how != FILL)) {
                vkCmdUpdateBuffer(cmd, data.b, 0, size, bytes);
            } else if (how == FILL) {
                float f = (round + half * 3) / 16.f;
                memcpy(&filled, &f, 4);
                vkCmdFillBuffer(cmd, data.b, 0, 16, filled);
                for (int i = 0; i < 4; i++) colors[half][i] = f;
            } else {
                memcpy(from.map, bytes, size);
                VkBufferCopy c = {0, 0, size};
                VkBufferImageCopy ic = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {size / 4, 1, 1}};
                if (how == COPY) vkCmdCopyBuffer(cmd, from.b, data.b, 1, &c);
                if (how == FROM_IMAGE) {
                    move(stage, VK_IMAGE_LAYOUT_GENERAL);
                    vkCmdCopyBufferToImage(cmd, from.b, stage->i, VK_IMAGE_LAYOUT_GENERAL, 1, &ic);
                    sync_all();
                    vkCmdCopyImageToBuffer(cmd, stage->i, VK_IMAGE_LAYOUT_GENERAL, data.b, 1, &ic);
                }
                if (how == COMPUTE) {
                    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mover);
                    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ml, 0, 1, &moving, 0, 0);
                    vkCmdDispatch(cmd, (size + 15) / 16, 1, 1);
                }
            }
            sync_all();
            enter(half ? &second : &first);
            use(pipeline);
            if (set) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 1, &set, 0, 0);
            bind(0, kind == VERTEX_DATA ? &data : &all, 0);
            if (kind == INDEX_DATA) {
                vkCmdBindIndexBuffer(cmd, data.b, 0, VK_INDEX_TYPE_UINT16);
                vkCmdDrawIndexed(cmd, 6, 1, 0, 0, 0);
            } else {
                vkCmdDraw(cmd, 6, 1, kind == VERTEX_DATA ? 0 : cells[half] * 6, 0);
            }
            leave();
            cell(t, cells[half], kind == CONSTANT_DATA ? colors[half] : cells[half] % 2 ? B : A);
        }
        end();
        submit(split == 2 ? 2 : 1);
        cmd = cmds[0];
        char what[40];
        snprintf(what, sizeof what, "round %d", round);
        compare(t, what);
    }
}

// Formats without alpha have an alpha of one.
struct push { float rect[4], color[4], z[4]; };
static void push(VkPipelineLayout l, int x0, int y0, int x1, int y1, const color c, float z) {
    struct push p = {{x0 * 2.f / W - 1, y0 * 2.f / H - 1, x1 * 2.f / W - 1, y1 * 2.f / H - 1}, {c[0], c[1], c[2], c[3]}, {z, 0, 0, 0}};
    vkCmdPushConstants(cmd, l, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof p, &p);
}
static void target_alpha(int arg) {
    const struct format *f = &formats[arg % FORMATS];
    int two = arg / FORMATS;
    if (!(can(f) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT)) skip("%s does not blend", f->name);
    struct image *t = target(f), *u = two ? target(f) : 0;
    struct pass pass = make_pass(t, u, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    if (two) p.fs = SAME2_FS, p.fs_size = sizeof SAME2_FS;
    vertex_input(&p);
    p.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_OP_ADD,
                                                    VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 15};
    VkPipeline pipeline = build(&p, &pass);
    static const color back = {0.6f, 0.4f, 0.8f, 0.25f}, src = {0.2f, 0.8f, 0.4f, 0.5f};
    int tenbit = f->f == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    float a = tenbit ? 1 / 3.f : f->parts == 4 ? back[3] : 1;
    begin();
    enter_with(&pass, back, 1, 0);
    use(pipeline);
    rect(8, 8, 40, 48, src, 0.5f);
    rect(20, 20, 60, 60, src, 0.5f);
    leave();
    run();
    color c;
    for (int i = 0; i < 3; i++) c[i] = src[i] * a + back[i] * (1 - a);
    c[3] = tenbit ? 2 / 3.f : src[3];
    if (tenbit)
        for (int i = 0; i < W * H; i++) t->want[i / W][i % W][3] = a, (u ? u : t)->want[i / W][i % W][3] = a;
    for (int i = 0; i < 1 + two; i++) {
        struct image *x = i ? u : t;
        float left = tenbit ? 2 / 3.f : f->parts == 4 ? src[3] : 1;
        color over;
        fill(x, 8, 8, 40, 48, c);
        fill(x, 20, 20, 60, 60, c);
        for (int k = 0; k < 4; k++) over[k] = k == 3 ? c[3] : src[k] * left + c[k] * (1 - left);
        fill(x, 20, 20, 40, 48, over);
    }
    compare(t, "picture");
    if (u) compare(u, "second target");
}

// Clears, draws in two passes, and clears inside a pass.
static void drawn(int arg) {
    const struct format *f = &formats[arg % FORMATS];
    int two = arg / FORMATS;
    struct image *t = target(f), *u = two ? target(f) : 0;
    struct pass first = make_pass(t, u, 0, 0), second = make_pass(t, u, 0, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    if (two) p.fs = SAME2_FS, p.fs_size = sizeof SAME2_FS;
    vertex_input(&p);
    VkPipeline pipeline = build(&p, &first);
    static const color back = {0.6f, 0.4f, 0.8f, 1}, c1 = {0.2f, 0.8f, 0.4f, 1}, c2 = {0.8f, 0.2f, 0.6f, 1}, c3 = {0.4f, 0.6f, 0.2f, 1};
    begin();
    enter_with(&first, back, 1, 0);
    use(pipeline);
    rect(3, 5, 40, 48, c1, 0.5f);
    leave();
    enter(&second);
    use(pipeline);
    rect(20, 21, 61, 63, c2, 0.5f);
    VkClearAttachment ca[2] = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color = {.float32 = {c3[0], c3[1], c3[2], 1}}}}, {VK_IMAGE_ASPECT_COLOR_BIT, 1, {.color = {.float32 = {c3[0], c3[1], c3[2], 1}}}}};
    VkClearRect r = {{{30, 2}, {20, 30}}, 0, 1};
    vkCmdClearAttachments(cmd, 1 + two, ca, 1, &r);
    leave();
    run();
    for (int i = 0; i < 1 + two; i++) {
        struct image *x = i ? u : t;
        fill(x, 3, 5, 40, 48, c1);
        fill(x, 20, 21, 61, 63, c2);
        fill(x, 30, 2, 50, 32, c3);
        compare(x, i ? "second target" : "picture");
    }
}

// Depth: clear, test and write, keep between passes.
static void depth(int arg) {
    const struct format *f = &depth_formats[arg % DEPTHS];
    int color_format = arg / DEPTHS ? RG16F : RGBA8;
    struct image *z = depth_image(f, 0), *t = target(&formats[color_format]);
    struct pass first = make_pass(t, 0, z, 0), second = make_pass(t, 0, z, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline pipeline = build(&p, &first);
    static const color c1 = {0.2f, 0.8f, 0.4f, 1}, c2 = {0.8f, 0.2f, 0.6f, 1}, c3 = {0.4f, 0.6f, 0.2f, 1}, c4 = {1, 1, 0, 1};
    begin();
    enter_with(&first, GRAY, 0.75f, 0);
    use(pipeline);
    rect(0, 0, 40, 40, c1, 0.5f);
    rect(20, 20, 64, 64, c2, 0.6f); // behind the first, before the clear
    rect(0, 50, 64, 64, c4, 0.8f); // behind the clear
    leave();
    enter(&second);
    use(pipeline);
    rect(10, 10, 50, 50, c3, 0.55f); // between the two
    leave();
    run();
    fill(t, 20, 20, 64, 64, c2);
    fill(t, 10, 10, 50, 50, c3);
    fill(t, 0, 0, 40, 40, c1);
    compare(t, "picture");
}

// Reads past the end of a buffer give zeros or other data of it, nothing worse.
static void pushed_all(int arg) {
    (void)arg;
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    struct pipe p = PIPE(PUSH_VS, PUSH_FS);
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p.layout = layout_with(0, 1);
    VkPipeline pipeline = build(&p, &pass);
    static const color c1 = {0.2f, 0.8f, 0.4f, 1}, c2 = {0.8f, 0.2f, 0.6f, 1};
    begin();
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    push(p.layout, 4, 4, 30, 40, c1, 0.5f);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    push(p.layout, 32, 8, 60, 50, c2, 0.5f);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    fill(t, 4, 4, 30, 40, c1);
    fill(t, 32, 8, 60, 50, c2);
    compare(t, "picture");
}

enum { PUSH_ALL, PUSH_PARTS, PUSH_STAGES, PUSH_ARRAY, PUSH_ARRAYS, PUSHES };
static const char *const pushes[] = {"", "-parts", "-stages", "-array", "-arrays"};

// Values that change between draws, a part at a time, and in ranges that the
// stages share in part. Those of the first pass are still there in the second.
static void pushed(int arg) {
    if (split) skip("the constants of one part are not there in the next");
    if (arg == PUSH_ALL) {
        pushed_all(0);
        return;
    }
    VkShaderStageFlags vs = VK_SHADER_STAGE_VERTEX_BIT, fs = VK_SHADER_STAGE_FRAGMENT_BIT, both = vs | fs;
    int arrays = arg >= PUSH_ARRAY;
    VkPushConstantRange ranges[2] = {{both, 0, arrays ? 112 : 48}};
    if (arg == PUSH_STAGES) ranges[0] = (VkPushConstantRange){vs, 0, 48}, ranges[1] = (VkPushConstantRange){fs, 16, 16};
    VkPipelineLayoutCreateInfo i = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = arg == PUSH_STAGES ? 2 : 1, .pPushConstantRanges = ranges};
    VkPipelineLayout l;
    must(vkCreatePipelineLayout(dev, &i, 0, &l), "vkCreatePipelineLayout");
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0), again = make_pass(t, 0, 0, 1);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    struct pipe p = PIPE(PUSH_VS, PUSH_FS);
    if (arrays) {
        p.vs = PUSH_ARRAY_VS, p.vs_size = sizeof PUSH_ARRAY_VS, p.fs = PUSH_LAST_FS, p.fs_size = sizeof PUSH_LAST_FS;
        if (arg == PUSH_ARRAYS) p.fs = PUSH_ARRAY_FS, p.fs_size = sizeof PUSH_ARRAY_FS;
    } else {
        p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
        p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    }
    p.layout = l;
    VkPipeline pipeline = build(&p, &pass);
    for (int round = 0; round < 3; round++) {
        color c[7];
        for (int k = 0; k < 7; k++)
            for (int j = 0; j < 4; j++) c[k][j] = j == 3 ? 1 : (k * 37 + j * 91 + round * 53) % 256 / 255.f;
        begin();
        enter(&pass);
        use(pipeline);
        if (arrays) {
            vkCmdPushConstants(cmd, l, both, 0, sizeof c, c);
            for (int n = 0; n < 16; n++) {
                if (n == 8) {
                    leave();
                    enter(&again);
                    use(pipeline);
                    // From here on another color for two of the cells.
                    memcpy(c[3], c[6], sizeof c[3]);
                    vkCmdPushConstants(cmd, l, both, 3 * sizeof c[0], sizeof c[0], c[3]);
                }
                vkCmdDraw(cmd, 6, 1, 6 * n, 0);
                const float *other = arg == PUSH_ARRAYS ? c[n % 5 + 1] : c[5];
                color mixed;
                for (int j = 0; j < 4; j++) mixed[j] = (c[n % 5][j] + other[j]) / 2;
                cell(t, n, mixed);
            }
        } else {
            float z[4] = {0.5f};
            bind(0, &vb, 0);
            vkCmdPushConstants(cmd, l, arg == PUSH_STAGES ? vs : both, 32, sizeof z, z);
            for (int n = 0; n < 16; n++) {
                float r[4] = {n % 4 * 0.5f - 1, n / 4 * 0.5f - 1, n % 4 * 0.5f - 0.5f, n / 4 * 0.5f - 0.5f};
                // Every third cell keeps the color of the one before.
                if (n % 3 != 2) vkCmdPushConstants(cmd, l, both, 16, sizeof c[0], c[n % 7]);
                vkCmdPushConstants(cmd, l, arg == PUSH_STAGES ? vs : both, 0, sizeof r, r);
                if (n == 8) {
                    leave();
                    enter(&again);
                    use(pipeline);
                    bind(0, &vb, 0);
                }
                vkCmdDraw(cmd, 6, 1, 0, 0);
                cell(t, n, c[(n - (n % 3 == 2)) % 7]);
            }
        }
        leave();
        run();
        char what[40];
        snprintf(what, sizeof what, "round %d", round);
        compare(t, what);
    }
}

// Many draws in one command, each with a cell of its own. The last ones win.
static void many_indirect(int draws) {
    if (!has.multiDrawIndirect) skip("one indirect draw at a time");
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(IID_LIST_VS, COLOR_FS);
    VkPipeline pipeline = build(&p, &pass);
    if (!has.drawIndirectFirstInstance) skip("no first instance in indirect draws");
    uint32_t (*w)[4] = calloc(draws, sizeof *w);
    for (int i = 0; i < draws; i++) memcpy(w[i], (uint32_t[]){6, 1, 0, i * 7 % 13}, sizeof *w);
    struct buffer args = buffer(draws * sizeof *w, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, w);
    begin();
    enter(&pass);
    use(pipeline);
    vkCmdDrawIndirect(cmd, args.b, 0, draws, sizeof *w);
    leave();
    run();
    for (int i = 0; i < 13; i++) tint(t, i, 0);
    compare(t, "picture");
}

// Draws whose numbers are in a buffer.
enum { I_MULTI, I_STRIDE, I_WIDE, I_INDEXED, I_COUNTED, I_UPDATED, I_COPIED, I_DISPATCHED, I_REWRITTEN, I_EMPTY, I_NONE, I_CLEARED, INDIRECTS };
static const char *const indirects[] = {"multi", "stride", "wide", "indexed", "counted", "updated", "copied", "dispatched", "rewritten", "empty", "none", "cleared"};

static void indirect(int arg) {
    enum { DRAWS = 5 };
    static const int cells[2][DRAWS] = {{0, 3, 6, 10, 13}, {1, 4, 9, 12, 15}};
    int what = arg % INDIRECTS, shallow = arg / INDIRECTS;
    int stride = what == I_INDEXED ? 20 : what == I_STRIDE ? 28 : what == I_WIDE ? 256 : 16, shown = DRAWS;
    if (!has.multiDrawIndirect) skip("one indirect draw at a time");
    if (what == I_COUNTED) {
        VkPhysicalDeviceVulkan12Features f = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
        if (about.apiVersion < VK_API_VERSION_1_2 || !counted_draws(&f)) skip("no counted draws");
        shown = 3;
    }
    struct image *t = target(&formats[RGBA8]), *z = shallow ? depth_image(&depth_formats[shallow - 1], 0) : 0;
    struct pass pass = make_pass(t, 0, z, 0), again = what == I_REWRITTEN ? make_pass(t, 0, z, 1) : pass;
    struct pipe p = PIPE(VID_LIST_VS, COLOR_FS), over = PIPE(RECT_VS, COLOR_FS);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = !!z, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    over.ds = p.ds;
    vertex_input(&over);
    VkPipeline pipeline = build(&p, &pass), second = build(&over, &pass);
    uint16_t order[6] = {0, 1, 2, 3, 4, 5};
    struct buffer ib = buffer(sizeof order, INDICES, order);
    // The records start behind something else, and the gaps are not draws.
    static uint32_t words[2][64 + DRAWS * 64];
    for (int set = 0; set < 2; set++) {
        for (int i = 0; i < 64 + DRAWS * 64; i++) words[set][i] = 0xdeadbeef;
        for (int i = 0; i < DRAWS; i++) {
            uint32_t first = 6 * cells[set][i], *w = words[set] + 4 + i * stride / 4;
            int empty = what == I_NONE || (what == I_EMPTY && i % 2);
            uint32_t plain[4] = {empty && i != 3 ? 0 : 6, empty && i == 3 ? 0 : 1, first, 0}, indexed[5] = {6, 1, 0, first, 0};
            if (what == I_INDEXED) memcpy(w, indexed, sizeof indexed);
            else memcpy(w, plain, sizeof plain);
        }
    }
    int late = what == I_UPDATED || what == I_COPIED || what == I_DISPATCHED;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    struct buffer args = buffer(sizeof words[0], usage, late ? 0 : words[0]), counter = buffer(8, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, (uint32_t[]){99, 3});
    struct buffer from = buffer(sizeof words[0], VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, words[0]);
    VkPipeline mover = 0;
    VkPipelineLayout ml = 0;
    VkDescriptorSet ms = 0;
    if (what == I_DISPATCHED) {
        VkDescriptorSetLayout sl = set_layout(2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, VK_SHADER_STAGE_COMPUTE_BIT);
        ml = layout(sl);
        ms = descriptors(sl, 2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
        describe(ms, 0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &from);
        describe(ms, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, &args);
        mover = compute(MOVE_CS, sizeof MOVE_CS, ml);
    }
    for (int round = 0; round < 3; round++) {
        begin();
        if (late) memset(args.map, 0, args.size);
        if (what == I_REWRITTEN) memcpy(args.map, words[0], sizeof words[0]);
        if (what == I_UPDATED) vkCmdUpdateBuffer(cmd, args.b, 0, sizeof words[0], words[0]);
        if (what == I_COPIED) vkCmdCopyBuffer(cmd, from.b, args.b, 1, &(VkBufferCopy){0, 0, sizeof words[0]});
        if (what == I_DISPATCHED) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, mover);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ml, 0, 1, &ms, 0, 0);
            vkCmdDispatch(cmd, sizeof words[0] / 16, 1, 1);
        }
        sync_all();
        enter(&pass);
        use(pipeline);
        vkCmdBindIndexBuffer(cmd, ib.b, 0, VK_INDEX_TYPE_UINT16);
        if (what == I_INDEXED) vkCmdDrawIndexedIndirect(cmd, args.b, 16, DRAWS, stride);
        else if (what == I_COUNTED) vkCmdDrawIndirectCount(cmd, args.b, 16, counter.b, 4, DRAWS, stride);
        else vkCmdDrawIndirect(cmd, args.b, 16, DRAWS, stride);
        for (int i = 0; i < shown; i++)
            if (what != I_NONE && !(what == I_EMPTY && i % 2)) tint(t, cells[0][i], 0);
        if (what == I_REWRITTEN) {
            leave();
            vkCmdUpdateBuffer(cmd, args.b, 0, sizeof words[1], words[1]);
            sync_all();
            enter(&again);
            use(pipeline);
            vkCmdDrawIndirect(cmd, args.b, 16, DRAWS, stride);
            for (int i = 0; i < DRAWS; i++) tint(t, cells[1][i], 0);
        }
        if (what == I_CLEARED) {
            // A clear, a second time the same draws, a clear and a plane behind them.
            static const color red = {1, 0, 0, 1}, blue = {0, 0, 1, 1};
            VkClearAttachment ca = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color = {.float32 = {1, 0, 0, 1}}}}, cz = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, {.depthStencil = {1, 0}}};
            VkClearRect one = {{{48, 0}, {16, 16}}, 0, 1}, two = {{{32, 16}, {16, 16}}, 0, 1}, all = {{{0, 0}, {W, H}}, 0, 1};
            vkCmdClearAttachments(cmd, 1, &ca, 1, &one);
            if (z) vkCmdClearAttachments(cmd, 1, &cz, 1, &all);
            vkCmdDrawIndirect(cmd, args.b, 16, 1, stride);
            vkCmdClearAttachments(cmd, 1, &ca, 1, &two);
            if (z) vkCmdClearAttachments(cmd, 1, &cz, 1, &two);
            fill(t, 48, 0, 64, 16, red);
            fill(t, 32, 16, 48, 32, red);
            use(second);
            rect(0, 0, 40, 24, blue, 0.7f);
            fill(t, 0, 0, 40, 24, blue);
            // It lies behind the first cell, which was drawn again.
            if (z) tint(t, 0, 0);
        }
        leave();
        run();
        char text[40];
        snprintf(text, sizeof text, "round %d", round);
        compare(t, text);
    }
}

// Three planes at the same depth, or along a slope. The second one is in front
// and the third one behind only because of the bias.
static void depth_bias(int how) {
    static const color a = {0.8f, 0.2f, 0.2f, 1}, b = {0.2f, 0.8f, 0.2f, 1}, c = {0.2f, 0.2f, 0.8f, 1};
    int dynamic = how & 1, sloped = how & 2, format = how / 4;
    struct image *t = target(&formats[RGBA8]), *z = depth_image(&depth_formats[format], 0);
    struct pass pass = make_pass(t, 0, z, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    vertex_input(&p);
    VkPipeline plain = build(&p, &pass), front, back;
    p.dynamic = dynamic;
    if (!dynamic) p.bias = sloped ? 0 : -8, p.slope = sloped ? -2 : 0;
    front = build(&p, &pass);
    if (!dynamic) p.bias = -p.bias, p.slope = -p.slope;
    back = build(&p, &pass);
    struct vertex v[18];
    for (int i = 0; i < 3; i++) quad_at(v + 6 * i, 8 * i, 0, 8 * i + 32, H, 0.5f, i == 0 ? a : i == 1 ? b : c);
    if (sloped) for (int i = 0; i < 18; i++) v[i].p[2] = 0.5f + v[i].p[0] * 0.4f;
    struct buffer vb = buffer(sizeof v, VERTICES, v);
    begin();
    enter(&pass);
    use(plain);
    bind(0, &vb, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    use(front);
    if (dynamic) {
        vkCmdSetLineWidth(cmd, 1);
        vkCmdSetDepthBounds(cmd, 0, 1);
        vkCmdSetDepthBias(cmd, sloped ? 0 : -8, 0, sloped ? -2 : 0);
    }
    vkCmdDraw(cmd, 6, 1, 6, 0);
    use(back);
    if (dynamic) vkCmdSetDepthBias(cmd, sloped ? 0 : 8, 0, sloped ? 2 : 0);
    vkCmdDraw(cmd, 6, 1, 12, 0);
    leave();
    run();
    fill(t, 16, 0, 48, H, c);
    fill(t, 0, 0, 32, H, a);
    fill(t, 8, 0, 40, H, b);
    compare(t, "planes in one place");
}

// Four samples in each pixel, which the end of the pass turns into one color.
enum { S_DIRECT, S_INDIRECT, S_CLEARED, S_PART, S_EDGE, S_FIRST, S_ALONE, S_WAYS };
static const char *const sampled_ways[] = {"direct", "indirect", "cleared", "part", "edge", "cleared-first", "cleared-alone"};
static void clear_corner(struct image *t, const float c[4]) {
    VkClearAttachment a = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color = {.float32 = {c[0], c[1], c[2], c[3]}}}};
    vkCmdClearAttachments(cmd, 1, &a, 1, &(VkClearRect){{{0, 0}, {24, 20}}, 0, 1});
    fill(t, 0, 0, 24, 20, c);
}
static void multisampled(int how) {
    static const color red = {1, 0, 0, 1}, blue = {0, 0, 1, 1};
    struct image *t = target(&formats[RGBA8]), *m = image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 4);
    struct pass pass = make_pass(m, 0, 0, 0);
    VkAttachmentDescription d[2] = {
        {.format = m->f->f, .samples = 4, .loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR, .storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL},
        {.format = t->f->f, .samples = 1, .loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
         .finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkAttachmentReference r[2] = {{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}, {1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL}};
    VkSubpassDescription one = {.colorAttachmentCount = 1, .pColorAttachments = r, .pResolveAttachments = r + 1};
    VkRenderPassCreateInfo i = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = 2, .pAttachments = d, .subpassCount = 1, .pSubpasses = &one};
    must(vkCreateRenderPass(dev, &i, 0, &pass.rp), "vkCreateRenderPass");
    VkImageView views[] = {m->v, t->v};
    VkFramebufferCreateInfo f = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = pass.rp, .attachmentCount = 2, .pAttachments = views, .width = W, .height = H, .layers = 1};
    must(vkCreateFramebuffer(dev, &f, 0, &pass.fb), "vkCreateFramebuffer");
    struct pipe p = PIPE(VID_LIST_VS, COLOR_FS), plain = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&plain);
    VkPipeline cells = build(&p, &pass), rects = build(&plain, &pass);
    static const uint32_t records[3][4] = {{6, 1, 0, 0}, {6, 1, 36, 0}, {6, 1, 78, 0}};
    struct buffer args = buffer(sizeof records, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, records);
    for (int round = 0; round < 2; round++) {
        begin();
        if (how == S_PART) { // everything outside of the area keeps its color
            move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            vkCmdClearColorImage(cmd, t->i, t->at, &(VkClearColorValue){.float32 = {0, 0, 1, 1}}, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
            move(t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            fill(t, 0, 0, W, H, blue);
        }
        VkClearValue v = {.color = {.float32 = {GRAY[0], GRAY[1], GRAY[2], GRAY[3]}}};
        VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = pass.rp, .framebuffer = pass.fb, .renderArea = {{0, 0}, {W, H}},
            .clearValueCount = 1, .pClearValues = &v};
        if (how == S_PART) b.renderArea = (VkRect2D){{0, 0}, {W, 2 * CELL}};
        vkCmdBeginRenderPass(cmd, &b, VK_SUBPASS_CONTENTS_INLINE);
        fill(t, 0, 0, W, how == S_PART ? 2 * CELL : H, GRAY);
        if (how >= S_FIRST) clear_corner(t, blue);
        if (how == S_ALONE) goto end;
        use(cells);
        if (how == S_INDIRECT && has.multiDrawIndirect) vkCmdDrawIndirect(cmd, args.b, 0, 3, 16);
        else if (how == S_INDIRECT) for (int k = 0; k < 3; k++) vkCmdDrawIndirect(cmd, args.b, 16 * k, 1, 16);
        else for (int k = 0; k < 3; k++) vkCmdDraw(cmd, 6, 1, records[k][2], 0);
        for (int k = 0; k < 3; k++)
            if (how != S_PART || k < 2) tint(t, records[k][2] / 6, 0);
        if (how == S_CLEARED) clear_corner(t, red);
        use(rects);
        rect(40, 4, 60, 28, blue, 0.5f);
        fill(t, 40, 4, 60, 28, blue);
        if (how == S_EDGE) { // two of the four samples of a column are to the left of its middle
            static struct buffer half;
            struct vertex h[6];
            quad_at(h, 0, 40, 32, 48, 0.5f, red);
            for (int k = 0; k < 6; k++) if (corners[k][0]) h[k].p[0] = 20.5f * 2 / W - 1;
            if (!half.b) half = buffer(sizeof h, VERTICES, h);
            bind(0, &half, 0);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            fill(t, 0, 40, 20, 48, red);
            for (int y = 40; y < 48; y++)
                for (int c = 0; c < 4; c++) t->want[y][20][c] = (red[c] + t->want[y][21][c]) / 2;
        }
    end:
        vkCmdEndRenderPass(cmd);
        sync_all();
        t->at = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        run();
        compare(t, "the average");
    }
}

// Queries that count samples.
#define QUERY_CALLS(X) \
    X(vkCreateQueryPool) X(vkDestroyQueryPool) X(vkGetQueryPoolResults) X(vkCmdResetQueryPool) X(vkCmdBeginQuery) \
    X(vkCmdEndQuery) X(vkCmdCopyQueryPoolResults)
QUERY_CALLS(DECLARE)
#define NEED(name) if (!(name = (PFN_##name)vkGetDeviceProcAddr(dev, #name))) { fail("no " #name); finish(); }

static VkQueryPool counters(int count) {
    QUERY_CALLS(NEED)
    VkQueryPoolCreateInfo i = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = count};
    VkQueryPool q = 0;
    must(vkCreateQueryPool(dev, &i, 0, &q), "vkCreateQueryPool");
    return q;
}
static void count_from(VkQueryPool q, int n) { vkCmdBeginQuery(cmd, q, n, has.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0); }
// Without the feature for exact numbers, any other than zero may stand for some samples.
static int same_count(uint64_t got, uint64_t want) { return has.occlusionQueryPrecise ? got == want : !got == !want; }

enum { Q_PLAIN, Q_D24S8, Q_D16, Q_MRT, Q_SAMPLES, Q_NO_COLOR, QUERIES };
static const char *const queries[] = {"plain", "d24s8", "d16", "mrt", "samples4", "depthonly"};
static void counted(int how) { // draws of a known size
    int four = how == Q_SAMPLES;
    struct image *z = how == Q_D24S8 || how == Q_NO_COLOR ? depth_image(&depth_formats[1], 0) : how == Q_D16 ? depth_image(&depth_formats[0], 0) : 0;
    struct image *t = how == Q_NO_COLOR ? 0 : four ? image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 4) : target(&formats[RGBA8]);
    struct pass pass = make_pass(t, how == Q_MRT ? target(&formats[RGBA8]) : 0, z, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    if (how == Q_MRT) p.fs = COLOR2_FS, p.fs_size = sizeof COLOR2_FS;
    vertex_input(&p);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = !!z, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline pipeline = build(&p, &pass);
    VkQueryPool q = counters(6);
    static const color c = {0.8f, 0.4f, 0.2f, 1};
    for (int round = 0; round < 3; round++) {
        begin();
        vkCmdResetQueryPool(cmd, q, 0, 6);
        enter(&pass);
        use(pipeline);
        rect(0, 0, 32, 64, c, 0.3f); // this one is for no query
        count_from(q, 0);
        rect(40, 10, 50, 30, c, 0.5f);
        vkCmdEndQuery(cmd, q, 0);
        count_from(q, 1);
        vkCmdEndQuery(cmd, q, 1);
        count_from(q, 2);
        rect(16, 0, 48, 64, c, 0.6f); // half of it is behind the first one, and 200 behind the second
        vkCmdEndQuery(cmd, q, 2);
        count_from(q, 3);
        rect(52, 0, 60, 8, c, 0.2f);
        rect(52, 20, 60, 28, c, 0.2f);
        vkCmdEndQuery(cmd, q, 3);
        count_from(q, 4);
        rect(64, 0, 80, 64, c, 0.1f); // outside
        vkCmdEndQuery(cmd, q, 4);
        leave();
        run();
        uint64_t got[6][2];
        const uint64_t hidden = z ? 16 * 64 + 8 * 20 : 0, want[] = {200, 0, 32 * 64 - hidden, 128, 0};
        VkResult r = vkGetQueryPoolResults(dev, q, 0, 5, sizeof got, got, sizeof *got, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (r) fail("results after the fence give %d", r);
        for (int i = 0; i < 5; i++)
            if (!got[i][1] || !same_count(got[i][0], want[i] * (four ? 4 : 1)))
                fail("round %d, query %d: %u samples instead of %u, available %u", round, i, (unsigned)got[i][0], (unsigned)want[i] * (four ? 4 : 1), (unsigned)got[i][1]);
        // The last one has never begun.
        got[0][0] = 77;
        r = vkGetQueryPoolResults(dev, q, 5, 1, sizeof got, got, sizeof *got, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        if (r != VK_NOT_READY || got[0][0] != 77 || got[0][1]) fail("a query without a result gives %d, %u, %u", r, (unsigned)got[0][0], (unsigned)got[0][1]);
    }
}

enum { L_PASSES, L_AGAIN, L_WAIT, L_COPY, L_MANY, L_WAYS };
static const char *const long_ways[] = {"passes", "again", "wait", "copy", "many"};
static void counted_long(int how) {
    enum { SLOTS = 600 };
    if (split && how == L_PASSES) skip("no query goes on in secondary command buffers");
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), next = make_pass(t, 0, 0, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline pipeline = build(&p, &first);
    VkQueryPool q = counters(SLOTS);
    static const color c = {0.8f, 0.4f, 0.2f, 1};
    static uint32_t got[SLOTS];
    if (how == L_AGAIN) { // the same recording three times, the last two in one submission
        VkCommandBufferBeginInfo b = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT};
        must(vkBeginCommandBuffer(cmd, &b), "vkBeginCommandBuffer");
        vkCmdResetQueryPool(cmd, q, 0, 2);
        enter(&first);
        use(pipeline);
        count_from(q, 1);
        rect(5, 5, 10, 12, c, 0.5f);
        vkCmdEndQuery(cmd, q, 1);
        leave();
        end();
        for (int round = 1; round < 3; round++) {
            VkCommandBuffer both[] = {cmd, cmd};
            VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = round, .pCommandBuffers = both};
            must(vkQueueSubmit(queue, 1, &s, fence), "vkQueueSubmit");
            must(vkWaitForFences(dev, 1, &fence, 1, 10000000000ull), "vkWaitForFences");
            must(vkResetFences(dev, 1, &fence), "vkResetFences");
            must(vkGetQueryPoolResults(dev, q, 1, 1, sizeof got, got, 4, 0), "vkGetQueryPoolResults");
            if (!same_count(got[0], 35)) fail("round %d: %u samples instead of 35", round, got[0]);
        }
        return;
    }
    static struct vertex v[SLOTS][6];
    for (int i = 0; i < SLOTS; i++) quad_at(v[i], i % 56, i / 56 * 5, i % 56 + i % 8, i / 56 * 5 + 3, 0.5f, c);
    struct buffer vb = buffer(sizeof v, VERTICES, v), out = buffer(4096, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    for (int round = 0; round < 4; round++) {
        memset(out.map, 0xa5, out.size);
        begin();
        vkCmdResetQueryPool(cmd, q, 0, SLOTS);
        if (how == L_PASSES) { // begins and ends outside, with another one that stays inside in front
            enter(&first);
            use(pipeline);
            count_from(q, 0);
            rect(0, 0, 3, 3, c, 0.5f);
            vkCmdEndQuery(cmd, q, 0);
            leave();
            count_from(q, 3);
            for (int i = 0; i < 3; i++) {
                enter(&next);
                use(pipeline);
                rect(0, 0, 10 + round, 4 + i, c, 0.5f);
                leave();
            }
            vkCmdEndQuery(cmd, q, 3);
        } else {
            enter(&first);
            use(pipeline);
            bind(0, &vb, 0);
            for (int i = 0; i < (how == L_MANY ? SLOTS : 8); i++) {
                count_from(q, i);
                vkCmdDraw(cmd, 6, 1, 6 * i, 0);
                vkCmdEndQuery(cmd, q, i);
            }
            leave();
        }
        if (how == L_COPY) {
            vkCmdCopyQueryPoolResults(cmd, q, 0, 8, out.b, 16, 24, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT | VK_QUERY_RESULT_WAIT_BIT);
            vkCmdCopyQueryPoolResults(cmd, q, 3, 6, out.b, 1024, 4, VK_QUERY_RESULT_PARTIAL_BIT);
            sync_all();
        }
        end();
        VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        must(vkQueueSubmit(queue, 1, &s, fence), "vkQueueSubmit");
        if (how == L_WAIT) must(vkGetQueryPoolResults(dev, q, 0, 8, sizeof got, got, 4, VK_QUERY_RESULT_WAIT_BIT), "vkGetQueryPoolResults that waits");
        must(vkWaitForFences(dev, 1, &fence, 1, 10000000000ull), "vkWaitForFences");
        must(vkResetFences(dev, 1, &fence), "vkResetFences");
        if (how == L_PASSES) {
            must(vkGetQueryPoolResults(dev, q, 0, 1, sizeof got, got, 4, 0), "vkGetQueryPoolResults");
            must(vkGetQueryPoolResults(dev, q, 3, 1, sizeof got, got + 1, 4, 0), "vkGetQueryPoolResults");
            uint32_t all = (10 + round) * (4 + 5 + 6);
            if (!same_count(got[0], 9) || !same_count(got[1], all)) fail("round %d: %u and %u samples instead of 9 and %u", round, got[0], got[1], all);
            continue;
        }
        int count = how == L_MANY ? SLOTS : 8;
        if (how != L_WAIT) must(vkGetQueryPoolResults(dev, q, 0, count, sizeof got, got, 4, 0), "vkGetQueryPoolResults");
        for (int i = 0; i < count; i++)
            if (!same_count(got[i], i % 8 * 3)) fail("round %d, query %d: %u samples instead of %d", round, i, got[i], i % 8 * 3);
        for (int i = 0; i < 8 && how == L_COPY; i++) {
            uint64_t row[3], blank;
            memset(&blank, 0xa5, sizeof blank);
            memcpy(row, (char *)out.map + 16 + 24 * i, sizeof row);
            if (!same_count(row[0], i % 8 * 3) || row[1] != 1 || row[2] != blank) fail("round %d: copy %d is %u, %u, %u", round, i, (unsigned)row[0], (unsigned)row[1], (unsigned)row[2]);
        }
        const uint32_t *few = (uint32_t *)((char *)out.map + 1024);
        for (int i = 0; i < 6 && how == L_COPY; i++)
            if (!same_count(few[i], i < 5 ? (i + 3) * 3 : 0)) fail("round %d: small copy %d is %u", round, i, few[i]);
    }
}

// Clears outside of a pass.
static void cleared(int arg) {
    const struct format *f = &formats[arg % FORMATS];
    int drawn = arg / FORMATS; // a target that has something on it already
    if (!(can(f) & VK_FORMAT_FEATURE_TRANSFER_DST_BIT)) skip("%s is no destination", f->name);
    struct image *t = drawn ? target(f) : image(f, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
    struct pass pass, more;
    VkPipeline pipeline = 0;
    if (drawn) {
        struct pipe p = PIPE(VID_LIST_VS, COLOR_FS);
        pass = make_pass(t, 0, 0, 0), more = make_pass(t, 0, 0, 1), pipeline = build(&p, &pass);
    }
    static const color all[] = {{0.8f, 0.4f, 0.2f, 1}, {0.002f, 1, 0.6f, 1 / 3.f}, {0, 0, 0, 0}};
    for (int round = 0; round < 3; round++) {
        begin();
        if (drawn) {
            enter(&pass);
            use(pipeline);
            vkCmdDraw(cmd, 96, 1, 0, 0);
            leave();
        }
        VkImageLayout l = round == 1 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        move(t, l);
        VkClearColorValue v;
        memcpy(v.float32, all[round], sizeof v.float32);
        vkCmdClearColorImage(cmd, t->i, l, &v, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS});
        fill(t, 0, 0, W, H, all[round]);
        if (drawn) { // and something on top of it
            move(t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            enter(&more);
            use(pipeline);
            vkCmdDraw(cmd, 6, 1, 6 * (5 + round), 0);
            tint(t, 5 + round, 0);
            leave();
        }
        run();
        compare(t, "the cleared image");
    }
}

static void cleared_parts(int kind) { // levels and layers, or a large target
    enum { LEVELS = 3, LAYERS = 4 };
    int large = kind == 1, w = large ? 320 : 40, h = large ? 240 : 24, levels = large ? 1 : LEVELS, layers = large ? 1 : LAYERS;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {w, h, 1},
        .mipLevels = levels, .arrayLayers = layers, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    struct image t = {.aspect = VK_IMAGE_ASPECT_COLOR_BIT};
    must(vkCreateImage(dev, &c, 0, &t.i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, t.i, &q);
    t.m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &t.m_at);
    must(vkBindImageMemory(dev, t.i, t.m, t.m_at), "vkBindImageMemory");
    struct buffer out = buffer(w * h * 4 * 2 * layers, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    begin();
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = t.i,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    // Everything, then two layers, then a level of all, and one more part.
    const VkImageSubresourceRange ranges[] = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers}, {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 1, 2},
                                              {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, 0, VK_REMAINING_ARRAY_LAYERS}, {VK_IMAGE_ASPECT_COLOR_BIT, 2, 1, 3, 1}};
    int want[LEVELS][LAYERS] = {{0}};
    for (int i = 0; i < (large ? 1 : 4); i++) {
        VkClearColorValue v = {.float32 = {(i + 1) / 5.f, 0.2f, 0.4f, 1}};
        vkCmdClearColorImage(cmd, t.i, VK_IMAGE_LAYOUT_GENERAL, &v, 1, &ranges[i]);
    }
    for (int l = 0; l < levels; l++)
        for (int k = 0; k < layers; k++) want[l][k] = l == 2 && k == 3 ? 4 : l == 1 ? 3 : k == 1 || k == 2 ? 2 : 1;
    sync_all();
    VkBufferImageCopy copies[LEVELS];
    size_t at = 0, starts[LEVELS];
    for (int l = 0; l < levels; l++) {
        starts[l] = at;
        copies[l] = (VkBufferImageCopy){.bufferOffset = at, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, layers}, .imageExtent = {w >> l, h >> l, 1}};
        at += (size_t)(w >> l) * (h >> l) * 4 * layers;
    }
    vkCmdCopyImageToBuffer(cmd, t.i, VK_IMAGE_LAYOUT_GENERAL, out.b, levels, copies);
    sync_all();
    run();
    for (int l = 0; l < levels; l++)
        for (int k = 0; k < layers; k++) {
            size_t size = (size_t)(w >> l) * (h >> l) * 4;
            const uint8_t *p = (uint8_t *)out.map + starts[l] + size * k, pixel[4] = {want[l][k] * 51, 51, 102, 255};
            for (size_t i = 0; i < size; i++)
                if (abs(p[i] - pixel[i % 4]) > 1) {
                    fail("level %d of layer %d: byte %d is %d instead of %d", l, k, (int)i, p[i], pixel[i % 4]);
                    break;
                }
        }
}

// A clear gives a target the color that is nearest among those it can hold.
enum { BY_LOAD, BY_LOAD_OF_TWO, IN_PASS, IN_PART, OF_IMAGE, OF_AREA, CLEAR_WAYS };
static const char *const clear_ways[CLEAR_WAYS] = {"load", "two", "inpass", "part", "image", "area"};
static void exact(struct image *t) {
    static const int halves[] = {31, 63, 31}, tens[] = {1023, 1023, 1023, 3};
    struct buffer b = fetch(t);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            color got;
            decode(t->f, (uint8_t *)b.map + (y * W + x) * t->f->bytes, got);
            for (int k = 0; k < t->f->parts; k++) {
                float w = t->want[y][x][k], off;
                if (t->f->f == VK_FORMAT_R16G16_SFLOAT || t->f->f == VK_FORMAT_R16G16B16A16_SFLOAT) {
                    off = fmaxf(fabsf(w), 1 / 16384.f) / 1024; // rounded either way
                } else {
                    w = fminf(fmaxf(w, 0), 1);
                    if (t->f->srgb && k < 3) w = to_srgb(w);
                    off = 0.52f / (t->f->f == VK_FORMAT_R5G6B5_UNORM_PACK16 ? halves[k] : t->f->f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ? tens[k] : t->f->f == VK_FORMAT_R4G4B4A4_UNORM_PACK16 ? 15 : 255);
                }
                if (!(fabsf(got[k] - w) <= off)) return fail("%s: part %d of pixel %d,%d is %.7g instead of %.7g", t->f->name, k, x, y, got[k], w);
            }
        }
}
static void exact_clear(int arg) {
    static const color colors[] = {{0.002f, 0.0031f, 0.01f, 0.5001f}, {0.1f, 0.333f, 0.9f, 0.25f}, {1.5f, -2, 1000, 0.75f}, {0.0004f, 0.6004f, 0.75f, 1}};
    int way = arg % CLEAR_WAYS, rows = way == IN_PART ? H - 8 : H;
    struct image *t = target(&formats[arg / CLEAR_WAYS]), *other = way == BY_LOAD_OF_TWO ? target(&formats[SRGB]) : 0;
    struct pass pass = make_pass(t, other, 0, 0);
    for (int i = 0; i < 4; i++) {
        VkClearValue v;
        memcpy(v.color.float32, colors[i], sizeof(color));
        begin();
        enter_with(&pass, way <= BY_LOAD_OF_TWO ? colors[i] : GRAY, 1, 0);
        if (way == IN_PASS || way == IN_PART)
            vkCmdClearAttachments(cmd, 1, &(VkClearAttachment){VK_IMAGE_ASPECT_COLOR_BIT, 0, v}, 1, &(VkClearRect){{{0, 0}, {W, rows}}, 0, 1});
        leave();
        if (way == OF_IMAGE) {
            move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            vkCmdClearColorImage(cmd, t->i, t->at, &v.color, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
            move(t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
        if (way == OF_AREA) {
            VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = pass.rp, .framebuffer = pass.fb,
                .renderArea = {{8, 4}, {40, 48}}, .clearValueCount = 1, .pClearValues = &v};
            vkCmdBeginRenderPass(cmd, &b, VK_SUBPASS_CONTENTS_INLINE);
            vkCmdEndRenderPass(cmd);
            sync_all();
            fill(t, 8, 4, 48, 52, colors[i]);
        } else fill(t, 0, 0, W, rows, colors[i]);
        run();
        exact(t);
        if (other) exact(other);
    }
}

enum { C_BOTH, C_DEPTH, C_STENCIL, C_D16, C_KINDS };
static const char *const zs_clears[] = {"d24s8", "d24s8-depth", "d24s8-stencil", "d16"};
static void cleared_depth(int how) {
    PFN_vkCmdClearDepthStencilImage vkCmdClearDepthStencilImage;
    NEED(vkCmdClearDepthStencilImage)
    int depth = how != C_STENCIL, stencil = how == C_BOTH || how == C_STENCIL, packed = how != C_D16;
    struct image *t = target(&formats[RGBA8]), *z = depth_image(&depth_formats[packed], VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct pass first = make_pass(t, 0, z, 0), second = make_pass(t, 0, z, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkStencilOpState mark = {VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 255, 255, 5};
    p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    p.ds.stencilTestEnable = packed, p.ds.front = p.ds.back = mark;
    VkPipeline marks = build(&p, &first), tests[3];
    static const color c[] = {{0.8f, 0.4f, 0.2f, 1}, {0.2f, 0.6f, 0.8f, 1}, {0.4f, 1, 0.4f, 1}, {1, 0.2f, 0.6f, 1}};
    p.ds.depthWriteEnable = p.ds.stencilTestEnable = 0;
    tests[0] = build(&p, &second);
    for (int i = 1; i < 3; i++) { // where the stencil is 9, or still 5
        p.ds.depthTestEnable = 0, p.ds.stencilTestEnable = packed;
        p.ds.front = p.ds.back = (VkStencilOpState){0, 0, 0, VK_COMPARE_OP_EQUAL, 255, 0, i == 1 ? 9 : 5};
        tests[i] = build(&p, &second);
    }
    for (int round = 0; round < 2; round++) {
        begin();
        enter(&first);
        use(marks);
        rect(0, 0, 32, 64, c[0], 0.25f);
        fill(t, 0, 0, 32, 64, c[0]);
        leave();
        move(z, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceRange r = {(depth ? VK_IMAGE_ASPECT_DEPTH_BIT : 0) | (stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0), 0, 1, 0, 1};
        vkCmdClearDepthStencilImage(cmd, z->i, z->at, &(VkClearDepthStencilValue){0.5f, 9}, 1, &r);
        move(z, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        enter(&second);
        use(tests[0]);
        rect(0, 0, 64, 20, c[1], 0.4f);
        rect(0, 20, 64, 40, c[1], 0.6f);
        fill(t, depth ? 0 : 32, 0, 64, 20, c[1]);
        if (!depth) fill(t, 32, 20, 64, 40, c[1]);
        for (int i = 1; i < 3 && packed; i++) {
            use(tests[i]);
            rect(0, i == 1 ? 40 : 52, 64, i == 1 ? 52 : 64, c[1 + i], 0.5f);
        }
        if (stencil) fill(t, 0, 40, 64, 52, c[2]);
        else if (packed) fill(t, 0, 52, 32, 64, c[3]);
        leave();
        run();
        compare(t, "what the tests let through");
    }
}

// Passes that take their draws from secondary command buffers. Each of these goes
// to several passes, which are only like the one that it knows.
enum { G_NAMED = 1, G_DEPTH = 2, G_MRT = 4, G_AREA = 8, G_KINDS = 16 };
struct step { int kind, box[4]; float z; color c; };
static void enter_for_parts(struct pass *p, const int in[4]) {
    VkClearValue v[3] = {0};
    for (int i = 0; i < p->colors; i++) {
        memcpy(v[i].color.float32, GRAY, sizeof GRAY);
        if (!p->load) fill(p->c[i], 0, 0, W, H, GRAY);
        p->c[i]->at = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    }
    v[p->colors].depthStencil.depth = 1;
    if (p->z) p->z->at = p->z_at;
    VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = p->rp, .framebuffer = p->fb,
        .renderArea = {{in[0], in[1]}, {in[2] - in[0], in[3] - in[1]}}, .clearValueCount = p->colors + !!p->z, .pClearValues = v};
    vkCmdBeginRenderPass(cmd, &b, VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS);
}
static void grouped(int arg) {
    enum { PARTS = 4, STEPS = 5, PLAIN = 0, MASKED, CLEAR, CLEAR_DEPTH, KINDS };
    static struct step steps[PARTS][STEPS];
    static float zs[H][W];
    struct image *t = target(&formats[RGBA8]), *other = arg & G_MRT ? target(&formats[RG16F]) : 0;
    struct image *z = arg & G_DEPTH ? depth_image(&depth_formats[arg & G_MRT ? 1 : 0], 0) : 0;
    struct pass first = make_pass(t, other, z, 0), more = make_pass(t, other, z, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    if (other) p.fs = COLOR2_FS, p.fs_size = sizeof COLOR2_FS;
    vertex_input(&p);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = !!z, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline pipes[2] = {build(&p, &first)};
    p.blend.colorWriteMask = 5;
    pipes[1] = build(&p, &more);
    VkCommandBuffer parts[PARTS];
    for (int i = 0; i < PARTS; i++) parts[i] = part();
    static const int all[4] = {0, 0, W, H}, area[4] = {8, 16, 48, 56}, *in;
    in = arg & G_AREA ? area : all;
    unsigned seed = 5 + arg;
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    begin();
    enter_for_parts(&first, all); // and nothing in it
    leave();
    run();
    for (int i = 0; i < W * H; i++) zs[i / W][i % W] = 1;
    for (int round = 0; round < 6; round++) {
        for (int i = 0; i < PARTS; i++) {
            if (round && RANDOM(2)) continue; // it stays as it is
            must(vkResetCommandBuffer(parts[i], 0), "vkResetCommandBuffer");
            go_in(parts[i], RANDOM(2) ? &first : &more, arg & G_NAMED, VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT);
            for (int n = 0; n < STEPS; n++) {
                struct step *s = &steps[i][n];
                s->kind = RANDOM(z ? KINDS : KINDS - 1), s->z = RANDOM(16) / 16.f;
                for (int k = 0; k < 2; k++) {
                    s->box[k] = in[k] + RANDOM((in[k + 2] - in[k]) / 4 - 1) * 4;
                    s->box[k + 2] = s->box[k] + 4 + RANDOM((in[k + 2] - s->box[k]) / 4) * 4;
                }
                for (int k = 0; k < 4; k++) s->c[k] = k == 3 ? 1 : RANDOM(6) / 5.f;
                if (s->kind >= CLEAR) {
                    VkClearRect r = {{{s->box[0], s->box[1]}, {s->box[2] - s->box[0], s->box[3] - s->box[1]}}, 0, 1};
                    VkClearAttachment a[2] = {{.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT}, {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = 1}};
                    for (int k = 0; k < 2; k++) memcpy(a[k].clearValue.color.float32, s->c, sizeof(color));
                    if (s->kind == CLEAR_DEPTH) a[0] = (VkClearAttachment){.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .clearValue.depthStencil = {s->z, 0}};
                    vkCmdClearAttachments(cmd, s->kind == CLEAR && other ? 2 : 1, a, 1, &r);
                } else {
                    use(pipes[s->kind]);
                    rect(s->box[0], s->box[1], s->box[2], s->box[3], s->c, s->z);
                }
            }
            go_out();
        }
        begin();
        for (int n = 0; n < 2; n++) {
            VkCommandBuffer list[4];
            int count = 1 + RANDOM(4);
            enter_for_parts(&more, in);
            for (int k = 0; k < count; k++) {
                int i = RANDOM(PARTS);
                list[k] = parts[i];
                for (int j = 0; j < STEPS; j++) {
                    const struct step *s = &steps[i][j];
                    for (int y = s->box[1]; y < s->box[3]; y++)
                        for (int x = s->box[0]; x < s->box[2]; x++) {
                            if (s->kind == CLEAR_DEPTH) zs[y][x] = s->z;
                            if (s->kind == CLEAR_DEPTH || (s->kind < CLEAR && z && !(s->z < zs[y][x]))) continue;
                            if (s->kind < CLEAR && z) zs[y][x] = s->z;
                            for (int c = 0; c < 4; c++)
                                if (s->kind != MASKED || (5 >> c & 1)) {
                                    t->want[y][x][c] = s->c[c];
                                    if (other) other->want[y][x][c] = s->c[s->kind < CLEAR && c < 2 ? 1 - c : c]; // as the shader has it
                                }
                        }
                }
            }
            if (count > 2) vkCmdExecuteCommands(cmd, 2, list), vkCmdExecuteCommands(cmd, count - 2, list + 2);
            else vkCmdExecuteCommands(cmd, count, list);
            leave();
        }
        run();
        compare(t, "what the parts have drawn");
        if (other) compare(other, "the second target");
    }
#undef RANDOM
}

// Queries in secondary command buffers, and copies in some that are in no pass.
static void grouped_others(int how) {
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline pipeline = build(&p, &pass);
    VkCommandBuffer parts[3];
    for (int i = 0; i < 3; i++) parts[i] = part();
    if (how) {
        struct buffer from = buffer(256, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), to = buffer(256, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
        for (int i = 0; i < 64; i++) ((uint32_t *)from.map)[i] = 77 * i, ((uint32_t *)to.map)[i] = 1;
        for (int i = 0; i < 3; i++) {
            VkCommandBufferInheritanceInfo none = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
            must(vkBeginCommandBuffer(parts[i], &(VkCommandBufferBeginInfo){.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .pInheritanceInfo = &none}), "vkBeginCommandBuffer");
            vkCmdCopyBuffer(parts[i], from.b, to.b, 1, &(VkBufferCopy){.srcOffset = 64 * i, .dstOffset = 64 * (3 - i), .size = 64});
            must(vkEndCommandBuffer(parts[i]), "vkEndCommandBuffer");
        }
        begin();
        vkCmdExecuteCommands(cmd, 3, parts);
        sync_all();
        run();
        for (int i = 0; i < 64; i++) {
            uint32_t want = i < 16 ? 1 : 77 * (i % 16 + 16 * (3 - i / 16)), got = ((uint32_t *)to.map)[i];
            if (got != want) return fail("word %d is %u instead of %u", i, got, want);
        }
        return;
    }
    PFN_vkCreateQueryPool vkCreateQueryPool;
    PFN_vkCmdResetQueryPool vkCmdResetQueryPool;
    PFN_vkCmdBeginQuery vkCmdBeginQuery;
    PFN_vkCmdEndQuery vkCmdEndQuery;
    PFN_vkGetQueryPoolResults vkGetQueryPoolResults;
    NEED(vkCreateQueryPool)
    NEED(vkCmdResetQueryPool)
    NEED(vkCmdBeginQuery)
    NEED(vkCmdEndQuery)
    NEED(vkGetQueryPoolResults)
    VkQueryPool q;
    must(vkCreateQueryPool(dev, &(VkQueryPoolCreateInfo){.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_OCCLUSION, .queryCount = 6}, 0, &q), "vkCreateQueryPool");
    int area[6];
    for (int i = 0; i < 3; i++) {
        go_in(parts[i], &pass, 1, 0);
        use(pipeline);
        for (int k = 0; k < 2; k++) {
            int w = 4 + 8 * i, h = 8 + 16 * k;
            area[2 * i + k] = w * h;
            vkCmdBeginQuery(cmd, q, 2 * i + k, has.occlusionQueryPrecise ? VK_QUERY_CONTROL_PRECISE_BIT : 0);
            rect(0, 0, w, h, GRAY, 0.5f);
            vkCmdEndQuery(cmd, q, 2 * i + k);
            rect(0, 0, W, H, GRAY, 0.5f); // does not count
        }
        go_out();
    }
    begin();
    vkCmdResetQueryPool(cmd, q, 0, 6);
    enter_for_parts(&pass, (const int[]){0, 0, W, H});
    vkCmdExecuteCommands(cmd, 3, parts);
    leave();
    run();
    uint32_t got[6];
    must(vkGetQueryPoolResults(dev, q, 0, 6, sizeof got, got, 4, 0), "vkGetQueryPoolResults");
    for (int i = 0; i < 6; i++)
        if (has.occlusionQueryPrecise ? got[i] != (uint32_t)area[i] : !got[i]) return fail("query %d is %u instead of %d", i, got[i], area[i]);
}

// Views of buffers.
enum { UNORM, SNORM, FLOATS, UINTS, SINTS };
static const struct row { const char *name; VkFormat f; int parts, bits, kind; } rows[] = {
    {"r8", VK_FORMAT_R8_UNORM, 1, 8, UNORM}, {"r8snorm", VK_FORMAT_R8_SNORM, 1, 8, SNORM}, {"r8ui", VK_FORMAT_R8_UINT, 1, 8, UINTS}, {"r8i", VK_FORMAT_R8_SINT, 1, 8, SINTS},
    {"rg8", VK_FORMAT_R8G8_UNORM, 2, 8, UNORM}, {"rg8snorm", VK_FORMAT_R8G8_SNORM, 2, 8, SNORM}, {"rg8ui", VK_FORMAT_R8G8_UINT, 2, 8, UINTS}, {"rg8i", VK_FORMAT_R8G8_SINT, 2, 8, SINTS},
    {"rgba8", VK_FORMAT_R8G8B8A8_UNORM, 4, 8, UNORM}, {"rgba8snorm", VK_FORMAT_R8G8B8A8_SNORM, 4, 8, SNORM}, {"rgba8ui", VK_FORMAT_R8G8B8A8_UINT, 4, 8, UINTS}, {"rgba8i", VK_FORMAT_R8G8B8A8_SINT, 4, 8, SINTS},
    {"bgra8", VK_FORMAT_B8G8R8A8_UNORM, 4, 8, UNORM}, {"abgr8", VK_FORMAT_A8B8G8R8_UNORM_PACK32, 4, 8, UNORM}, {"abgr8snorm", VK_FORMAT_A8B8G8R8_SNORM_PACK32, 4, 8, SNORM},
    {"abgr8ui", VK_FORMAT_A8B8G8R8_UINT_PACK32, 4, 8, UINTS}, {"abgr8i", VK_FORMAT_A8B8G8R8_SINT_PACK32, 4, 8, SINTS},
    {"rgb10a2", VK_FORMAT_A2B10G10R10_UNORM_PACK32, 4, 0, UNORM}, {"rgb10a2ui", VK_FORMAT_A2B10G10R10_UINT_PACK32, 4, 0, UINTS}, {"r11g11b10f", VK_FORMAT_B10G11R11_UFLOAT_PACK32, 3, 0, FLOATS},
    {"r16", VK_FORMAT_R16_UNORM, 1, 16, UNORM}, {"r16snorm", VK_FORMAT_R16_SNORM, 1, 16, SNORM}, {"r16ui", VK_FORMAT_R16_UINT, 1, 16, UINTS}, {"r16i", VK_FORMAT_R16_SINT, 1, 16, SINTS}, {"r16f", VK_FORMAT_R16_SFLOAT, 1, 16, FLOATS},
    {"rg16", VK_FORMAT_R16G16_UNORM, 2, 16, UNORM}, {"rg16snorm", VK_FORMAT_R16G16_SNORM, 2, 16, SNORM}, {"rg16ui", VK_FORMAT_R16G16_UINT, 2, 16, UINTS}, {"rg16i", VK_FORMAT_R16G16_SINT, 2, 16, SINTS}, {"rg16f", VK_FORMAT_R16G16_SFLOAT, 2, 16, FLOATS},
    {"rgba16", VK_FORMAT_R16G16B16A16_UNORM, 4, 16, UNORM}, {"rgba16ui", VK_FORMAT_R16G16B16A16_UINT, 4, 16, UINTS}, {"rgba16i", VK_FORMAT_R16G16B16A16_SINT, 4, 16, SINTS}, {"rgba16f", VK_FORMAT_R16G16B16A16_SFLOAT, 4, 16, FLOATS},
    {"r32ui", VK_FORMAT_R32_UINT, 1, 32, UINTS}, {"r32i", VK_FORMAT_R32_SINT, 1, 32, SINTS}, {"r32f", VK_FORMAT_R32_SFLOAT, 1, 32, FLOATS},
    {"rg32ui", VK_FORMAT_R32G32_UINT, 2, 32, UINTS}, {"rg32i", VK_FORMAT_R32G32_SINT, 2, 32, SINTS}, {"rg32f", VK_FORMAT_R32G32_SFLOAT, 2, 32, FLOATS},
    {"rgba32ui", VK_FORMAT_R32G32B32A32_UINT, 4, 32, UINTS}, {"rgba32i", VK_FORMAT_R32G32B32A32_SINT, 4, 32, SINTS}, {"rgba32f", VK_FORMAT_R32G32B32A32_SFLOAT, 4, 32, FLOATS},
};
enum { ROWS = sizeof rows / sizeof *rows, ROW_RGBA8 = 8, ROW_RG8UI = 6 };
static int row_bytes(const struct row *r) { return r->bits ? r->parts * r->bits / 8 : 4; }

static uint16_t to_half(float v) { // from 1/63 to 1, or zero
    int e;
    float m = frexpf(v, &e);
    return v > 0 ? ((e + 14) << 10) + lrintf((m * 2 - 1) * 1024) : 0;
}
// Texel n, and the color that the shaders make of it.
static void put_texel(const struct row *r, uint8_t *p, int n, color c) {
    const float v[4] = {n % 64 / 63.f, n / 64 % 64 / 63.f, n * 7 % 64 / 63.f, n * 5 % 64 / 63.f};
    int whole = r->kind == UINTS || r->kind == SINTS;
    c[0] = c[1] = c[2] = 0, c[3] = whole ? 1 / 255.f : 1;
    uint32_t w = 0;
    if (r->f == VK_FORMAT_B10G11R11_UFLOAT_PACK32)
        for (int i = 0; i < 3; i++) {
            int lost = i == 2 ? 5 : 4;
            uint32_t bits = to_half(v[i]) >> lost;
            w |= bits << 11 * i, c[i] = half(bits << lost);
        }
    else if (!r->bits)
        for (int i = 0; i < 4; i++) {
            int most = i == 3 ? 3 : whole ? 255 : 1023;
            uint32_t bits = lrintf(v[i] * most);
            w |= bits << 10 * i, c[i] = bits / (whole ? 255.f : most);
        }
    if (!r->bits) memcpy(p, &w, 4);
    for (int i = 0; i < r->parts && r->bits; i++) {
        int at = r->f == VK_FORMAT_B8G8R8A8_UNORM && i < 3 ? 2 - i : i, bytes = r->bits / 8;
        uint32_t most = r->kind == SNORM ? (1u << (r->bits - 1)) - 1 : (1ull << r->bits) - 1, bits;
        c[i] = v[i];
        if (whole) { // the upper bits say something else
            bits = lrintf(v[i] * 255), c[i] = bits / 255.f;
            bits |= (r->kind == SINTS ? 0xfffffa00 : 0x35a00) & most;
        } else if (r->kind == FLOATS && r->bits == 16) bits = to_half(v[i]);
        else if (r->kind == FLOATS) memcpy(&bits, &v[i], 4);
        else bits = lrintf(v[i] * most);
        memcpy(p + at * bytes, &bits, bytes);
    }
}

#define ROW_CALLS(X) X(vkCreateBufferView) X(vkDestroyBufferView)
ROW_CALLS(DECLARE)
enum { TEXELS = VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT };
static VkBufferView row_view(const struct row *r, struct buffer *b, VkDeviceSize offset, VkDeviceSize range) {
    VkFormatProperties can;
    vkGetPhysicalDeviceFormatProperties(gpu, r->f, &can);
    if (!(can.bufferFeatures & VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT)) skip("%s is not for buffers", r->name);
    ROW_CALLS(NEED)
    VkBufferViewCreateInfo i = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = b->b, .format = r->f, .offset = offset, .range = range};
    VkBufferView v = 0;
    must(vkCreateBufferView(dev, &i, 0, &v), "vkCreateBufferView");
    return v;
}
static void bind_row(VkDescriptorSet s, int slot, VkBufferView v) {
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = slot, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, .pTexelBufferView = &v};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
}
// Draw with the first texel that the shaders are to look at.
static void draw_rows(struct pass *pass, VkPipeline p, VkPipelineLayout l, VkDescriptorSet s, int first, int vertices) {
    static struct buffer vb;
    if (!vb.b) vb = buffer(sizeof corners, VERTICES, corners);
    int32_t words[12] = {first};
    enter(pass);
    use(p);
    bind(0, &vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, l, 0, 1, &s, 0, 0);
    vkCmdPushConstants(cmd, l, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof words, words);
    vkCmdDraw(cmd, vertices, 1, 0, 0);
    leave();
}
static void row_layout(struct pipe *p, int count, VkDescriptorSet *s) {
    VkDescriptorSetLayout l = set_layout(count, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT);
    *s = descriptors(l, count, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER);
    p->b[p->bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p->a[p->attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p->layout = layout_with(l, 1);
}

static void row_formats(int arg) {
    const struct row *r = &rows[arg];
    int bytes = row_bytes(r), start = 3 * 64;
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct buffer b = buffer(start + W * H * bytes + 100, TEXELS, 0);
    memset(b.map, 0x55, b.size);
    VkBufferView v = row_view(r, &b, start, W * H * bytes);
    struct pipe floats = PIPE(PLACE_VS, ROW_FS), ints = PIPE(PLACE_VS, ROW_INT_FS), uints = PIPE(PLACE_VS, ROW_UINT_FS);
    struct pipe *p = r->kind == UINTS ? &uints : r->kind == SINTS ? &ints : &floats;
    VkDescriptorSet s;
    row_layout(p, 1, &s);
    bind_row(s, 0, v);
    VkPipeline pipeline = build(p, &pass);
    begin();
    draw_rows(&pass, pipeline, p->layout, s, 0, 6);
    for (int i = 0; i < W * H; i++) put_texel(r, (uint8_t *)b.map + start + i * bytes, i, t->want[i / W][i % W]);
    run();
    compare(t, "the texels of the buffer");
}

enum { R_VERTEX, R_SIZE, R_LAST, R_AGAIN, R_COPIED, R_TWO, R_OUTSIDE, R_WAYS };
static const char *const row_ways[] = {"vertex", "size", "last", "again", "copied", "two", "outside"};
static void row_uses(int how) {
    const struct row *rgba8 = &rows[ROW_RGBA8];
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe plain = PIPE(PLACE_VS, ROW_FS), size = PIPE(PLACE_VS, ROW_SIZE_FS), two = PIPE(PLACE_VS, ROW_TWO_FS), pulled = PIPE(ROW_VS, COLOR_FS);
    struct pipe *p = how == R_SIZE ? &size : how == R_TWO ? &two : how == R_VERTEX ? &pulled : &plain;
    VkDescriptorSet s;
    row_layout(p, how == R_TWO ? 2 : 1, &s);
    if (how == R_VERTEX) p->bindings = p->attrs = 0;
    VkPipeline pipeline = build(p, &pass);
    int most = about.limits.maxTexelBufferElements < 65536 ? about.limits.maxTexelBufferElements : 65536;
    struct buffer b = buffer(65536 * 4, TEXELS, 0);
    uint8_t *texels = b.map;
    if (how == R_VERTEX) {
        static const color c[] = {{1, 0.4f, 0.2f, 1}, {0.2f, 0.6f, 1, 1}};
        float (*v)[4] = b.map;
        for (int i = 0; i < 16; i++) // squares in every cell
            for (int k = 0; k < 6; k++) {
                float place[4] = {(i % 4 + corners[k][0]) / 4, (i / 4 + corners[k][1]) / 4, 0, 0};
                memcpy(v[(i * 6 + k) * 2 + 8], place, 16), memcpy(v[(i * 6 + k) * 2 + 9], c[i % 2], 16);
            }
        bind_row(s, 0, row_view(&rows[ROWS - 1], &b, 0, VK_WHOLE_SIZE));
        begin();
        draw_rows(&pass, pipeline, p->layout, s, 8, 96);
        for (int i = 0; i < 16; i++) cell(t, i, c[i % 2]);
        run();
        compare(t, "vertices from a view");
    } else if (how == R_SIZE) {
        const int sizes[] = {1, 300, most};
        for (int i = 0; i < 3; i++) {
            bind_row(s, 0, row_view(rgba8, &b, i ? 0 : 128, sizes[i] * 4));
            begin();
            draw_rows(&pass, pipeline, p->layout, s, 0, 6);
            fill(t, 0, 0, W, H, (color){(sizes[i] & 255) / 255.f, (sizes[i] >> 8 & 255) / 255.f, (sizes[i] >> 16) / 255.f, 1});
            run();
            compare(t, "the number of texels");
        }
    } else if (how == R_TWO) {
        struct buffer other = buffer(W * H * 2, TEXELS, 0);
        bind_row(s, 0, row_view(rgba8, &b, 0, W * H * 4));
        bind_row(s, 1, row_view(&rows[ROW_RG8UI], &other, 0, VK_WHOLE_SIZE));
        begin();
        draw_rows(&pass, pipeline, p->layout, s, 0, 6);
        for (int i = 0; i < W * H; i++) {
            color c, d;
            put_texel(rgba8, texels + i * 4, i, c), put_texel(&rows[ROW_RG8UI], (uint8_t *)other.map + i * 2, i * 3, d);
            memcpy(t->want[i / W][i % W], (color){c[0], c[1], d[0], d[1]}, sizeof c);
        }
        run();
        compare(t, "texels of two buffers");
    } else {
        // The end of the longest view, or much less than the shader wants.
        int count = how == R_OUTSIDE ? 100 : most, first = how == R_OUTSIDE ? 0 : most - W * H;
        bind_row(s, 0, row_view(rgba8, &b, 0, count * 4));
        for (int round = 0; round < 3; round++) {
            static uint32_t data[W * H];
            uint8_t *to = how == R_COPIED ? (uint8_t *)data : texels + first * 4;
            static color made[H][W];
            for (int i = 0; i < W * H; i++) put_texel(rgba8, to + i * 4, i + round * 77, made[i / W][i % W]);
            begin();
            if (how == R_COPIED) {
                vkCmdUpdateBuffer(cmd, b.b, first * 4, sizeof data, data);
                sync_all();
            }
            draw_rows(&pass, pipeline, p->layout, s, first, 6);
            memcpy(t->want, made, sizeof made);
            run();
            if (how == R_OUTSIDE) { // what comes from outside of the view can be anything
                struct buffer got = fetch(t);
                for (int i = count; i < W * H; i++) decode(t->f, (uint8_t *)got.map + i * 4, t->want[i / W][i % W]);
            }
            compare(t, "texels written since");
            if (how == R_LAST) break;
        }
    }
}

// Vertices from a texture, in passes of every kind.
struct pulled { VkPipeline p; VkPipelineLayout l; VkDescriptorSet s; };
static struct pulled pull(struct pass *pass, struct pipe p) {
    struct pulled r;
    struct buffer b = buffer(16 * 6 * 32, TEXELS, 0);
    float (*v)[4] = b.map;
    for (int i = 0; i < 16; i++)
        for (int k = 0; k < 6; k++) {
            float place[4] = {(i % 4 + corners[k][0]) / 4, (i / 4 + corners[k][1]) / 4, 0, 0}, c[4] = {i % 4 / 3.f, i / 4 / 3.f, 1, 1};
            memcpy(v[(i * 6 + k) * 2], place, 16), memcpy(v[(i * 6 + k) * 2 + 1], c, 16);
        }
    row_layout(&p, 1, &r.s);
    p.bindings = p.attrs = 0;
    bind_row(r.s, 0, row_view(&rows[ROWS - 1], &b, 0, VK_WHOLE_SIZE));
    r.p = build(&p, pass), r.l = p.layout;
    return r;
}
static void pull_cells(struct pulled *q, int first, int count) {
    int32_t words[12] = {first * 12};
    use(q->p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, q->l, 0, 1, &q->s, 0, 0);
    vkCmdPushConstants(cmd, q->l, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof words, words);
    vkCmdDraw(cmd, count * 6, 1, 0, 0);
}
enum { V_ONE, V_MANY, V_LOAD, V_MRT, V_CLEARED, V_BLENDED, V_D24S8, V_D24S8_LOAD, V_MRT_D24S8_LOAD, V_D16, V_D16_LOAD, V_MRT_D16_LOAD, V_WAYS };
static const char *const pulled_ways[] = {"one", "many", "load", "mrt", "cleared", "blended", "d24s8", "d24s8-load", "mrt-d24s8-load", "d16", "d16-load", "mrt-d16-load"};
static void pulled(int how) {
    int two = how == V_MRT || how == V_MRT_D24S8_LOAD || how == V_MRT_D16_LOAD;
    struct image *t = target(&formats[RGBA8]), *u = two ? target(&formats[RGBA8]) : 0;
    struct image *z = how >= V_D24S8 ? depth_image(&depth_formats[how < V_D16], 0) : 0;
    int load = how == V_LOAD || how == V_D24S8_LOAD || how == V_D16_LOAD || (two && z);
    struct pass first = make_pass(t, u, z, 0), pass = load ? make_pass(t, u, z, 1) : first;
    struct pipe plain = PIPE(RECT_VS, COLOR_FS), p = PIPE(ROW_VS, COLOR_FS);
    vertex_input(&plain);
    if (u) plain.fs = p.fs = SAME2_FS, plain.fs_size = p.fs_size = sizeof SAME2_FS;
    if (z) {
        p.ds.depthTestEnable = plain.ds.depthTestEnable = plain.ds.depthWriteEnable = 1;
        p.ds.depthCompareOp = plain.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    }
    if (how == V_BLENDED) {
        p.blend.blendEnable = 1, p.blend.srcColorBlendFactor = p.blend.dstColorBlendFactor = VK_BLEND_FACTOR_CONSTANT_ALPHA;
        p.blend.srcColorBlendFactor = VK_BLEND_FACTOR_ONE, p.blend.dstColorBlendFactor = VK_BLEND_FACTOR_ONE;
        p.blend.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
    }
    struct pulled cells = pull(&pass, p);
    VkPipeline rects = build(&plain, &first);
    static const color blue = {0, 0, 1, 1}, red = {1, 0, 0, 1};
    for (int round = 0; round < 2; round++) {
        begin();
        enter(&first);
        if (how != V_ONE) { // a square in front of some cells
            use(rects);
            rect(8, 8, 40, 24, blue, 0.25f);
            fill(t, 8, 8, 40, 24, blue);
        }
        if (load) leave(), enter(&pass);
        for (int i = 0; i < (how == V_ONE ? 1 : 4); i++) {
            int n = (i * 5 + round) % 16;
            pull_cells(&cells, n, 1);
            for (int y = n / 4 * CELL; y < n / 4 * CELL + CELL; y++)
                for (int x = n % 4 * CELL; x < n % 4 * CELL + CELL; x++) {
                    float *c = t->want[y][x], old[3] = {c[0], c[1], c[2]};
                    if (z && x >= 8 && x < 40 && y >= 8 && y < 24) continue;
                    memcpy(c, (color){n % 4 / 3.f, n / 4 / 3.f, 1, 1}, sizeof(color));
                    for (int k = 0; k < 3 && how == V_BLENDED; k++) c[k] = fminf(1, c[k] + old[k]);
                }
            if (how == V_CLEARED && i == 1) {
                VkClearAttachment ca = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color = {.float32 = {1, 0, 0, 1}}}};
                vkCmdClearAttachments(cmd, 1, &ca, 1, &(VkClearRect){{{20, 0}, {30, 64}}, 0, 1});
                fill(t, 20, 0, 50, 64, red);
            }
        }
        leave();
        run();
        compare(t, "cells from a view");
        if (u) memcpy(u->want, t->want, sizeof t->want), compare(u, "the same in the second image");
    }
}

// The same formats in vertex buffers, a color for each cell.
static void input_formats(int arg) {
    const struct row *r = &rows[arg];
    VkFormatProperties can;
    vkGetPhysicalDeviceFormatProperties(gpu, r->f, &can);
    if (!(can.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT)) skip("%s is not for vertices", r->name);
    int bytes = row_bytes(r), stride = 8 + (bytes < 4 ? 4 : bytes);
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct buffer b = buffer(96 * stride, VERTICES, 0);
    struct pipe floats = PIPE(INPUT_VS, COLOR_FS), ints = PIPE(INPUT_INT_VS, COLOR_FS), uints = PIPE(INPUT_UINT_VS, COLOR_FS);
    struct pipe *p = r->kind == UINTS ? &uints : r->kind == SINTS ? &ints : &floats;
    p->b[p->bindings++] = (VkVertexInputBindingDescription){0, stride, VK_VERTEX_INPUT_RATE_VERTEX};
    p->a[p->attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p->a[p->attrs++] = (VkVertexInputAttributeDescription){1, 0, r->f, 8};
    VkPipeline pipeline = build(p, &pass);
    begin();
    enter(&pass);
    use(pipeline);
    bind(0, &b, 0);
    vkCmdDraw(cmd, 96, 1, 0, 0);
    leave();
    for (int i = 0; i < 16; i++) {
        color c;
        for (int k = 0; k < 6; k++) {
            uint8_t *v = (uint8_t *)b.map + (i * 6 + k) * stride;
            memcpy(v, (float[2]){(i % 4 + corners[k][0]) / 4, (i / 4 + corners[k][1]) / 4}, 8);
            put_texel(r, v + 8, i * 269 + 3, c);
        }
        cell(t, i, c);
    }
    run();
    compare(t, "colors of the vertices");
}

enum { FAR_VERTEX, FAR_INDEX, FAR_FETCH, FAR_INSTANCE, FARS };
static const char *const fars[] = {"vertex", "index", "fetch", "instance"};
static void out_of_range(int arg) {
    int kind = arg % FARS, two = arg / FARS;
    if (!has.robustBufferAccess) skip("no robust buffer access");
    struct image *t = target(&formats[RGBA8]), *u = two ? target(&formats[RGBA8]) : 0;
    struct pass pass = make_pass(t, u, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    if (two) p.fs = COLOR2_FS, p.fs_size = sizeof COLOR2_FS;
    vertex_input(&p);
    if (kind == FAR_INSTANCE) p.b[0].inputRate = VK_VERTEX_INPUT_RATE_INSTANCE;
    VkPipeline pipeline = build(&p, &pass);
    p.b[0].inputRate = VK_VERTEX_INPUT_RATE_VERTEX;
    VkPipeline plain = kind == FAR_INSTANCE ? build(&p, &pass) : pipeline;
    static const color c = {0.2f, 0.8f, 0.4f, 1}, d = {0.8f, 0.2f, 0.4f, 1};
    struct vertex v[6];
    quad(v, 5, c);
    struct buffer vb = buffer(sizeof v, VERTICES, v);
    static const uint16_t index[] = {0, 1, 2, 3, 4, 5, 900, 901, 902, 60000, 2, 7};
    struct buffer ib = buffer(sizeof index, INDICES, index);
    for (int round = 0; round < 2; round++) {
        begin();
        enter(&pass);
        use(pipeline);
        bind(0, &vb, 0);
        vkCmdBindIndexBuffer(cmd, ib.b, 0, VK_INDEX_TYPE_UINT16);
        if (kind == FAR_VERTEX) vkCmdDraw(cmd, 3000, 1, 0, 0);
        if (kind == FAR_INDEX) vkCmdDrawIndexed(cmd, 12, 1, 0, 0, 0);
        if (kind == FAR_FETCH) vkCmdDrawIndexed(cmd, 600, 1, 0, 0, 0);
        if (kind == FAR_INSTANCE) vkCmdDraw(cmd, 3, 500, 0, 0);
        leave();
        run();
    }
    // The device still works, and a good draw in the pass of a bad one is right.
    begin();
    enter(&pass);
    use(plain);
    bind(0, &vb, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    cell(t, 5, c);
    if (u) cell(u, 5, d);
    compare(t, "picture afterwards");
    if (u) compare(u, "second target afterwards");
}

// The first vertex of a primitive gives flat values, in a fan the second one.
static void flat(int arg) {
    static const VkPrimitiveTopology kinds[] = {VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN};
    int kind = arg % 3, indexed = arg / 3 % 2, two = arg / 6;
    struct image *t = target(&formats[RGBA8]), *u = two ? target(&formats[RGBA8]) : 0;
    struct pass pass = make_pass(t, u, 0, 0);
    struct pipe p = PIPE(FLAT_VS, FLAT_FS);
    if (two) skip("not made");
    vertex_input(&p);
    p.topology = kinds[kind];
    VkPipeline pipeline = build(&p, &pass);
    // Two triangles that share an edge from corner to corner.
    static const float at[3][6][2] = {{{-1, -1}, {1, -1}, {-1, 1}, {1, 1}, {-1, 1}, {1, -1}}, {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}}, {{-1, 1}, {-1, -1}, {1, -1}, {1, 1}}};
    static const int first[3][2] = {{0, 3}, {0, 1}, {1, 2}};
    int count = kind ? 4 : 6;
    struct vertex v[6];
    for (int i = 0; i < count; i++) v[i] = (struct vertex){{at[kind][i][0], at[kind][i][1], 0.5f}, {i / 5.f, 1 - i / 5.f, 0.25f, 1}};
    static const uint16_t index[6] = {0, 1, 2, 3, 4, 5};
    struct buffer vb = buffer(sizeof v, VERTICES, v), ib = buffer(sizeof index, INDICES, index);
    begin();
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdBindIndexBuffer(cmd, ib.b, 0, VK_INDEX_TYPE_UINT16);
    if (indexed) vkCmdDrawIndexed(cmd, count, 1, 0, 0, 0);
    else vkCmdDraw(cmd, count, 1, 0, 0);
    leave();
    run();
    // The first triangle is above the diagonal, except that of a fan, which is
    // left out near its own diagonal like the others.
    struct buffer b = fetch(t);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int above = kind == 2 ? x < W - 1 - y || x > y : 0, side;
            (void)above;
            if (kind == 2) {
                // The triangles are (0 1 2) and (0 2 3); the diagonal runs from 0 to 2.
                if (abs(x + y - (W - 1)) < 2) continue;
                side = x + y > W - 1;
            } else {
                if (abs(x + y - (W - 1)) < 2) continue;
                side = x + y > W - 1;
            }
            color got;
            decode(t->f, (uint8_t *)b.map + (y * W + x) * 4, got);
            float *w = v[first[kind][side]].c;
            if (fabsf(got[0] - w[0]) > 0.01f) {
                fail("pixel %d,%d is %.2f, not %.2f", x, y, got[0], w[0]);
                return;
            }
        }
}

// Inputs that are whole numbers, or not a number at all.
static void odd_inputs(int arg) {
    int two = arg & 1, wide = arg >> 1;
    struct image *t = target(&formats[RGBA8]), *u = two ? target(&formats[RGBA8]) : 0;
    struct pass pass = make_pass(t, u, 0, 0);
    struct pipe p = PIPE(INT_VS, COLOR_FS);
    if (wide) p.vs = WIDE_VS, p.vs_size = sizeof WIDE_VS;
    if (two) p.fs = SAME2_FS, p.fs_size = sizeof SAME2_FS;
    struct { float p[3]; int32_t n[2]; uint32_t u; float x; } v[6];
    struct { float p[3], x[5]; } w[6];
    for (int i = 0; i < 6; i++) {
        float x = corners[i][0] - 0.5f, y = corners[i][1] - 0.5f;
        v[i].p[0] = w[i].p[0] = x, v[i].p[1] = w[i].p[1] = y, v[i].p[2] = w[i].p[2] = 0.5f;
        v[i].n[0] = -1, v[i].n[1] = -69996, v[i].u = 0xc0000000, v[i].x = NAN;
        for (int k = 0; k < 5; k++) w[i].x[k] = k == 4 ? 1 : k / 4.f;
    }
    p.bindings = 1;
    static const VkVertexInputAttributeDescription ints[] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32_SINT, 12}, {2, 0, VK_FORMAT_R32_UINT, 20}, {3, 0, VK_FORMAT_R32_SFLOAT, 24}};
    p.b[0] = (VkVertexInputBindingDescription){0, wide ? sizeof *w : sizeof *v, VK_VERTEX_INPUT_RATE_VERTEX};
    p.attrs = wide ? 6 : 4;
    memcpy(p.a, ints, sizeof ints);
    for (int k = 1; wide && k < 6; k++) p.a[k] = (VkVertexInputAttributeDescription){k, 0, VK_FORMAT_R32_SFLOAT, 8 + 4 * k};
    VkPipeline pipeline = build(&p, &pass);
    struct buffer vb = wide ? buffer(sizeof w, VERTICES, w) : buffer(sizeof v, VERTICES, v);
    begin();
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    color c = {0.5f, 0.5f, 0.75f, 0.5f}, d = {0.25f, 0.5f, 0.75f, 1};
    for (int i = 0; i < 1 + two; i++) {
        struct image *x = i ? u : t;
        fill(x, 16, 16, 48, 48, wide ? d : c);
        compare(x, i ? "second target" : "picture");
    }
}

// An image that was rendered to is sampled, blitted or copied to another.
enum { SAMPLED, SAMPLED_SWIZZLED, BLITTED, SCALED, COPIED, USES };
static const char *const uses[] = {"sample", "swizzle", "blit", "scale", "copy"};
static void reused(int arg) {
    const struct format *f = &formats[arg / USES];
    int how = arg % USES;
    VkFormatFeatureFlags have = can(f);
    if (!(have & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT) || !(have & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s is not rendered and sampled", f->name);
    if ((how == BLITTED || how == SCALED) && (!(have & VK_FORMAT_FEATURE_BLIT_SRC_BIT) || !(have & VK_FORMAT_FEATURE_BLIT_DST_BIT))) skip("%s is not blitted", f->name);
    struct image *s = image(f, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
    struct image *t = target(how == COPIED || how == BLITTED ? f : &formats[RGBA8]);
    struct pass first = make_pass(s, 0, 0, 0), second = make_pass(t, 0, 0, 0);
    struct pipe draw = PIPE(RECT_VS, COLOR_FS), show = PIPE(PLACE_VS, TEXTURE_FS);
    vertex_input(&draw);
    VkPipeline drawing = build(&draw, &first);
    static const color back = {0.6f, 0.4f, 0.8f, 1}, c1 = {0.2f, 0.8f, 0.4f, 1}, c2 = {0.8f, 0.2f, 0.6f, 1};
    begin();
    enter_with(&first, back, 1, 0);
    use(drawing);
    rect(0, 0, 32, 48, c1, 0.5f);
    rect(32, 16, 64, 32, c2, 0.5f);
    leave();
    fill(s, 0, 0, 32, 48, c1);
    fill(s, 32, 16, 64, 32, c2);
    if (how == SAMPLED || how == SAMPLED_SWIZZLED) {
        move(s, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        VkDescriptorSetLayout l = set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
        VkDescriptorSet set = descriptors(l, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
        VkSamplerCreateInfo sc = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
        VkImageViewCreateInfo vc = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = s->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f->f, .subresourceRange = {s->aspect, 0, 1, 0, 1}};
        if (how == SAMPLED_SWIZZLED) vc.components = (VkComponentMapping){VK_COMPONENT_SWIZZLE_G, VK_COMPONENT_SWIZZLE_B, VK_COMPONENT_SWIZZLE_R, VK_COMPONENT_SWIZZLE_ONE};
        VkDescriptorImageInfo ii = {0, 0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        must(vkCreateSampler(dev, &sc, 0, &ii.sampler), "vkCreateSampler");
        must(vkCreateImageView(dev, &vc, 0, &ii.imageView), "vkCreateImageView");
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
        struct buffer vb = buffer(sizeof corners, VERTICES, corners);
        show.b[show.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
        show.a[show.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
        show.layout = layout(l);
        VkPipeline showing = build(&show, &second);
        enter(&second);
        use(showing);
        bind(0, &vb, 0);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, show.layout, 0, 1, &set, 0, 0);
        vkCmdDraw(cmd, 6, 1, 0, 0);
        leave();
    } else {
        move(s, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageSubresourceLayers one = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        VkImageBlit b = {.srcSubresource = one, .srcOffsets = {{0, 0, 0}, {how == SCALED ? W / 2 : W, how == SCALED ? H / 2 : H, 1}}, .dstSubresource = one, .dstOffsets = {{0, 0, 0}, {W, H, 1}}};
        VkImageCopy c = {.srcSubresource = one, .dstSubresource = one, .extent = {W, H, 1}};
        if (how == COPIED) vkCmdCopyImage(cmd, s->i, s->at, t->i, t->at, 1, &c);
        else vkCmdBlitImage(cmd, s->i, s->at, t->i, t->at, 1, &b, VK_FILTER_NEAREST);
        sync_all();
    }
    run();
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float *from = how == SCALED ? s->want[y / 2][x / 2] : s->want[y][x], *to = t->want[y][x];
            color have_it = {from[0], f->parts > 1 ? from[1] : 0, f->parts > 2 ? from[2] : 0, 1};
            for (int i = 0; i < 4; i++) to[i] = have_it[how == SAMPLED_SWIZZLED && i < 3 ? (i + 1) % 3 : i];
        }
    struct format loose = *t->f;
    loose.tol = f->tol + 1;
    t->f = &loose;
    compare(t, "picture");
    s->at = how == SAMPLED || how == SAMPLED_SWIZZLED ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    compare(s, "the source");
}

// Points and lines with the smallest size.
static void thin(int arg) {
    static const VkPrimitiveTopology kinds[] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP};
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(POINT_VS, COLOR_FS);
    vertex_input(&p);
    p.topology = kinds[arg];
    VkPipeline pipeline = build(&p, &pass);
    static const color c = {0.2f, 0.8f, 0.4f, 1};
    // Pixel centers for points; ends of horizontal and vertical lines.
    static const float at[3][4][2] = {{{8.5f, 8.5f}, {20.5f, 40.5f}, {63.5f, 0.5f}, {33.5f, 33.5f}}, {{8.f, 8.5f}, {40.f, 8.5f}, {20.5f, 10.f}, {20.5f, 60.f}}, {{8.f, 8.5f}, {40.f, 8.5f}, {40.f, 8.5f}, {60.f, 8.5f}}};
    struct vertex v[4];
    for (int i = 0; i < 4; i++) {
        v[i].p[0] = at[arg][i][0] * 2 / W - 1, v[i].p[1] = at[arg][i][1] * 2 / H - 1, v[i].p[2] = 0.5f;
        memcpy(v[i].c, c, sizeof c);
    }
    struct buffer vb = buffer(sizeof v, VERTICES, v);
    begin();
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdDraw(cmd, 4, 1, 0, 0);
    leave();
    run();
    if (arg == 0)
        for (int i = 0; i < 4; i++) {
            int x = at[0][i][0], y = at[0][i][1];
            fill(t, x, y, x + 1, y + 1, c);
        }
    if (arg == 1) fill(t, 8, 8, 40, 9, c), fill(t, 20, 10, 21, 60, c);
    if (arg == 2) fill(t, 8, 8, 60, 9, c);
    compare(t, "picture");
}

// The same, read in other ways or among other draws. The lines go through the
// whole picture, and what joins them in a strip is outside.
enum { THIN_INDEX16, THIN_INDEX32, THIN_FLAT, THIN_INSTANCES, THIN_WIDE, THIN_BIASED, THIN_SHALLOW, THIN_AMONG, THIN_TWO, THIN_WAYS };
static const char *const thin_kinds[] = {"points", "lines", "linestrip"}, *const thin_ways[] = {"index16", "index32", "flat", "instances", "wide", "biased", "d16", "among", "mrt"};
static void thin_way(int arg) {
    enum { COUNT = 8, AHEAD = 3 };
    static const VkPrimitiveTopology kinds[] = {VK_PRIMITIVE_TOPOLOGY_POINT_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_LIST, VK_PRIMITIVE_TOPOLOGY_LINE_STRIP};
    static const color wrong = {1, 0, 1, 1}, before = {0, 0, 1, 1}, after = {1, 1, 0, 1};
    int kind = arg / THIN_WAYS, way = arg % THIN_WAYS, indexed = way <= THIN_INDEX32, deep = way == THIN_BIASED || way == THIN_SHALLOW;
    struct image *t = target(&formats[RGBA8]), *u = way == THIN_TWO ? target(&formats[RGBA8]) : 0;
    struct image *z = deep ? depth_image(&depth_formats[way == THIN_BIASED], 0) : 0;
    struct pass pass = make_pass(t, u, z, 0);
    struct pipe p = PIPE(POINT_VS, COLOR_FS);
    if (u) p.fs = SAME2_FS, p.fs_size = sizeof SAME2_FS;
    vertex_input(&p);
    if (deep) p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline plain = build(&p, &pass);
    p.topology = kinds[kind];
    if (way == THIN_BIASED) p.bias = -1e7f; // polygons would come to the front
    if (way == THIN_FLAT) p.vs = FLAT_VS, p.vs_size = sizeof FLAT_VS, p.fs = FLAT_FS, p.fs_size = sizeof FLAT_FS;
    if (way == THIN_WIDE) {
        p.vs = WIDE_VS, p.vs_size = sizeof WIDE_VS, p.attrs = 6;
        for (int k = 1; k < 6; k++) p.a[k] = (VkVertexInputAttributeDescription){k, 0, VK_FORMAT_R32_SFLOAT, 4 + 4 * k};
    }
    if (way == THIN_INSTANCES) {
        p.b[p.bindings++] = (VkVertexInputBindingDescription){1, sizeof(color), VK_VERTEX_INPUT_RATE_INSTANCE};
        p.a[1] = (VkVertexInputAttributeDescription){1, 1, VK_FORMAT_R32G32B32A32_SFLOAT, 0};
    }
    VkPipeline pipeline = build(&p, &pass);
    static const color each[4] = {{0, 1, 0, 1}, {1, 0.2f, 0, 1}, {0.4f, 0.6f, 1, 1}, {1, 1, 1, 1}};
    struct vertex v[AHEAD + COUNT];
    uint32_t wide[COUNT];
    uint16_t narrow[COUNT];
    memset(v, 0, sizeof v);
    for (int i = 0; i < COUNT; i++) {
        struct vertex *at = &v[AHEAD + (indexed ? COUNT - 1 - i : i)];
        int row = i / 2, right = kind == 2 ? (row + i) % 2 : i % 2;
        at->p[0] = kind ? right ? 1.25f : -1.25f : (4.5f + 7 * i) * 2 / W - 1;
        at->p[1] = (kind ? 5.5f + 14 * row : 3.5f + 7 * i) * 2 / H - 1;
        at->p[2] = 0.5f;
        memcpy(at->c, kind && way == THIN_FLAT && i % 2 ? wrong : each[kind ? row : i % 4], sizeof(color));
        narrow[i] = wide[i] = COUNT - 1 - i;
    }
    struct buffer vb = buffer(sizeof v, VERTICES, v), colors = buffer(sizeof each, VERTICES, each);
    struct buffer ib = way ? buffer(sizeof wide, INDICES, wide) : buffer(sizeof narrow, INDICES, narrow);
    begin();
    enter(&pass);
    use(plain);
    if (deep || way == THIN_AMONG) rect(0, 0, W / 4, H, before, 0.25f);
    use(pipeline);
    bind(0, &vb, 0);
    if (way == THIN_INSTANCES) bind(1, &colors, 0);
    vkCmdBindIndexBuffer(cmd, ib.b, 0, way ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16);
    if (indexed) vkCmdDrawIndexed(cmd, COUNT, 1, 0, AHEAD, 0);
    else if (way == THIN_INSTANCES) vkCmdDraw(cmd, COUNT, 2, AHEAD, 1);
    else vkCmdDraw(cmd, COUNT, 1, AHEAD, 0);
    use(plain);
    if (way == THIN_AMONG) rect(W / 2, 0, W * 3 / 4, H, after, 0.25f);
    leave();
    run();
    for (int two = 0; two < 1 + !!u; two++) {
        struct image *x = two ? u : t;
        if (deep || way == THIN_AMONG) fill(x, 0, 0, W / 4, H, before);
        for (int i = 0; i < COUNT; i++) {
            int left = deep ? W / 4 : 0, row = kind ? 5 + 14 * (i / 2) : 3 + 7 * i, column = 4 + 7 * i;
            const float *c = each[way == THIN_INSTANCES ? 2 : kind ? i / 2 : i % 4];
            if (kind) fill(x, left, row, W, row + 1, c);
            else if (column >= left) fill(x, column, row, column + 1, row + 1, c);
        }
        if (way == THIN_AMONG) fill(x, W / 2, 0, W * 3 / 4, H, after);
        compare(x, two ? "second target" : "picture");
    }
}

// Many draws in one pass that differ only in the vertices they read, as games
// draw their maps. Every cell of 8 by 8 pixels has a draw, after another one
// with a wrong color.
enum { E_LIST, E_STRIP, E_FAN, E_SHAPES };
enum { E_BARE, E_INDEX16, E_INDEX32, E_KINDS };
enum { E_SAME, E_INSTANCES, E_CLEARS, E_CHANGES, E_COUNTED, E_WAYS };
static const char *const repeat_shapes[] = {"list", "strip", "fan"}, *const repeat_kinds[] = {"", "-index16", "-index32"};
static const char *const repeat_ways[] = {"", "-instances", "-clears", "-changes", "-counted"};
static void repeated(int arg) {
    enum { SIDE = 8, N = SIDE * SIDE, SIZE = W / SIDE, QUADS = 2 * N + 1 };
    int shape = arg % E_SHAPES, kind = arg / E_SHAPES % E_KINDS, way = arg / E_SHAPES / E_KINDS;
    if (way == E_COUNTED && !has.occlusionQueryPrecise) skip("no exact counts");
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS), add = p;
    vertex_input(&p), vertex_input(&add);
    p.topology = add.topology = shape == E_LIST ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST : shape == E_STRIP ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    add.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 15};
    VkPipeline plain = build(&p, &pass), adding = build(&add, &pass);
    // Four vertices for each quad, or six for lists without indices. The half
    // of a quad lies far away from all others.
    static const int around[3][6] = {{0, 1, 2, 2, 1, 5}, {0, 1, 2, 5}, {0, 1, 5, 2}};
    int per = shape == E_LIST && !kind ? 6 : 4, count = shape == E_LIST ? 6 : 4;
    enum { FAR_AWAY = 40000 };
    struct buffer vb = buffer((FAR_AWAY + 6) * sizeof(struct vertex), VERTICES, 0), ib = buffer(QUADS * 6 * 4 + 64, INDICES, 0);
    struct vertex *v = vb.map;
    VkQueryPool q = way == E_COUNTED ? counters(4) : 0;
    for (int round = 0; round < 3; round++) {
        color want[2 * N];
        for (int n = 0; n < 2 * N; n++) {
            int at = n % N, x = at % SIDE * SIZE, y = at / SIDE * SIZE;
            color c = {(at * 5 + round) % 32 / 31.f, (at * 11 + 7) % 32 / 31.f, n < N ? 0.f : (at * 3 + round * 4) % 32 / 31.f, 1};
            memcpy(want[n], c, sizeof c);
            struct vertex all[6];
            quad_at(all, x, y, x + SIZE, y + SIZE, 0.5f, c);
            for (int k = 0; k < per; k++) v[n * per + k] = all[kind ? around[E_STRIP][k] : around[shape][k]];
            if (n == 2 * N - 1) // its second half has vertices of its own
                for (int k = 0; k < 6; k++) v[FAR_AWAY + k] = all[k];
        }
        // The indices of a quad start at another number each time.
        int shift[2 * N], start[2 * N];
        for (int n = 0; n < 2 * N; n++) {
            shift[n] = (n * 7 + round) % 5 * 3, start[n] = (2 * N - 1 - n) * 6;
            for (int k = 0; k < count; k++) {
                int corner = around[shape][k], index = shift[n] + (corner == 5 ? 3 : corner);
                if (n == 2 * N - 1 && shape == E_LIST && k > 2) index = FAR_AWAY - n * 4 + shift[n] + corner;
                if (kind == E_INDEX16) ((uint16_t *)ib.map)[start[n] + k] = index;
                else ((uint32_t *)ib.map)[start[n] + k] = index;
            }
        }
        begin();
        if (q) vkCmdResetQueryPool(cmd, q, 0, 4);
        enter(&pass);
        use(plain);
        bind(0, &vb, 0);
        if (kind) vkCmdBindIndexBuffer(cmd, ib.b, 0, kind == E_INDEX16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
        for (int k = 0; k < 2 * N; k++) {
            int n = k < N ? k : N + (k - N) * 27 % N; // the second half in another order
            int instances = way == E_INSTANCES && k % 5 == 3 ? 3 : 1, first = way == E_INSTANCES ? k % 7 : 0;
            if (way == E_COUNTED && k % 32 == 0) count_from(q, k / 32);
            if (way == E_CLEARS && k % 16 == 9) { // of the cells before and behind this one
                VkClearAttachment c = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {{{1, 1, 0, 1}}}};
                int row = k % N / SIDE * SIZE;
                VkClearRect r = {{{0, row}, {W, SIZE}}, 0, 1};
                vkCmdClearAttachments(cmd, 1, &c, 1, &r);
                fill(t, 0, row, W, row + SIZE, (color){1, 1, 0, 1});
            }
            int adds = way == E_CHANGES && k >= N && k / 4 % 3 == 1;
            if (way == E_CHANGES && k % 4 == 0) {
                use(adds ? adding : plain);
                if (k / 4 % 2) bind(0, &vb, 0); // the same again
            }
            if (kind) vkCmdDrawIndexed(cmd, count, instances, start[n], n * 4 - shift[n], first);
            else vkCmdDraw(cmd, count, instances, n * per, first);
            if (k % 13 == 5) { // nothing
                if (kind) vkCmdDrawIndexed(cmd, k % 3, 1, 0, 0, 0);
                else vkCmdDraw(cmd, k % 3, 1, 0, 0);
            }
            int x = n % N % SIDE * SIZE, y = n % N / SIDE * SIZE;
            color c;
            for (int i = 0; i < 4; i++) c[i] = fminf(1, want[n][i] + (adds && i < 3 ? t->want[y][x][i] : 0));
            fill(t, x, y, x + SIZE, y + SIZE, c);
            if (way == E_COUNTED && k % 32 == 31) vkCmdEndQuery(cmd, q, k / 32);
        }
        leave();
        run();
        compare(t, "picture");
        uint32_t got[4] = {0};
        if (q) must(vkGetQueryPoolResults(dev, q, 0, 4, sizeof got, got, 4, 0), "vkGetQueryPoolResults");
        for (int i = 0; i < 4 && q; i++)
            if (got[i] != 32 * SIZE * SIZE) fail("round %d: %u samples in quarter %d", round, got[i], i);
    }
}

// A texture written by a copy, then sampled.
enum { WRONG_LAYOUT = 1 << 8 }; // no barrier brings the image into the layout of its descriptor
static void sampled(int arg) {
    const struct format *f = &formats[arg & ~WRONG_LAYOUT];
    if (!(can(f) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s is not sampled", f->name);
    if (f->f == VK_FORMAT_R16G16_SFLOAT || f->f == VK_FORMAT_R16G16B16A16_SFLOAT || f->srgb) skip("not made");
    struct image *t = target(&formats[RGBA8]), *tex = image(f, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
    struct pass pass = make_pass(t, 0, 0, 0);
    uint8_t *data = malloc(W * H * f->bytes);
    for (int i = 0; i < W * H * f->bytes; i++) data[i] = i * 37 + i / 64 * 11;
    struct buffer from = buffer(W * H * f->bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data), vb = buffer(sizeof corners, VERTICES, corners);
    VkDescriptorSetLayout l = set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set = descriptors(l, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    VkSamplerCreateInfo s = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkDescriptorImageInfo ii = {0, tex->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    must(vkCreateSampler(dev, &s, 0, &ii.sampler), "vkCreateSampler");
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    struct pipe p = PIPE(PLACE_VS, TEXTURE_FS);
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p.layout = layout(l);
    VkPipeline pipeline = build(&p, &pass);
    begin();
    move(tex, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
    vkCmdCopyBufferToImage(cmd, from.b, tex->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    move(tex, arg & WRONG_LAYOUT ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 1, &set, 0, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    for (int i = 0; i < W * H; i++) decode(f, data + i * f->bytes, t->want[i / W][i % W]);
    compare(t, "picture");
}

// What a shader can do besides a plain lookup, in a texture with seven levels.
#define WAY(NAME) LOOKUP_##NAME##_FS, sizeof LOOKUP_##NAME##_FS
enum { U_OFFSET, U_BIAS, U_LEVEL, U_STEPS, U_STEPS_OFFSET, U_DIVIDED, U_GATHER, U_GATHER_OFFSET, U_LEVELS, U_FITTING, U_WAYS };
static const struct { const char *name; const uint32_t *fs; size_t size; int level, gathers, moved; } lookup_ways[] = {
    {"offset", WAY(OFFSET), 0, 0, 1}, {"bias", WAY(BIAS), 2, 0, 0}, {"level-offset", WAY(LEVEL), 1, 0, 1},
    {"steps", WAY(STEPS), 2, 0, 0}, {"steps-offset", WAY(STEPS_OFFSET), 2, 0, 1}, {"divided", WAY(DIVIDED), 0, 0, 0},
    {"gather", WAY(GATHER), 0, 2, 0}, {"gather-offset", WAY(GATHER_OFFSET), 0, 3, 1}, {"levels", WAY(LEVELS), 0, 0, 0},
    {"fitting", WAY(FITTING), 0, 0, 0},
};
static void level_texel(int level, int x, int y, uint8_t c[4]) {
    int size = W >> level;
    x = x < 0 ? 0 : x < size ? x : size - 1, y = y < 0 ? 0 : y < size ? y : size - 1;
    uint32_t v = (level * 104729u + y * 1299709u + x * 15485863u + 12345u) * 2654435761u;
    for (int i = 0; i < 4; i++) c[i] = v >> (8 * i);
}
static void looked_up(int way) {
    enum { LEVELS = 7 };
    const struct format *f = &formats[RGBA8];
    struct image *t = target(f);
    struct pass pass = make_pass(t, 0, 0, 0);
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f->f, .extent = {W, H, 1}, .mipLevels = LEVELS,
        .arrayLayers = 1, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VkImage i;
    must(vkCreateImage(dev, &c, 0, &i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, i, &q);
    VkDeviceSize at;
    VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &at);
    must(vkBindImageMemory(dev, i, m, at), "vkBindImageMemory");
    const VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, LEVELS, 0, 1};
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f->f, .subresourceRange = all};
    VkSamplerCreateInfo s = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = LEVELS};
    VkDescriptorImageInfo ii = {.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    must(vkCreateImageView(dev, &v, 0, &ii.imageView), "vkCreateImageView");
    must(vkCreateSampler(dev, &s, 0, &ii.sampler), "vkCreateSampler");
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set = descriptors(l, 1, type);
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    struct pipe p = PIPE(PLACE_VS, TEXTURE_FS);
    p.fs = lookup_ways[way].fs, p.fs_size = lookup_ways[way].size;
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p.layout = layout(l);
    VkPipeline pipeline = build(&p, &pass);
    struct buffer from = buffer(2 * W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), vb = buffer(sizeof corners, VERTICES, corners);
    VkBufferImageCopy copies[LEVELS];
    uint8_t *to = from.map;
    for (int k = 0; k < LEVELS; k++) {
        int size = W >> k;
        copies[k] = (VkBufferImageCopy){.bufferOffset = to - (uint8_t *)from.map, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, k, 0, 1}, .imageExtent = {size, size, 1}};
        for (int n = 0; n < size * size; n++, to += 4) level_texel(k, n % size, n / size, to);
    }
    begin();
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = i, .subresourceRange = all};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    vkCmdCopyBufferToImage(cmd, from.b, i, b.newLayout, LEVELS, copies);
    b.oldLayout = b.newLayout, b.newLayout = ii.imageLayout, b.srcAccessMask = b.dstAccessMask, b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 1, &set, 0, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    int level = lookup_ways[way].level, component = lookup_ways[way].gathers - 1, dx = lookup_ways[way].moved * 3, dy = lookup_ways[way].moved * -2;
    for (int n = 0; n < W * H; n++) {
        static const int order[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
        uint8_t got[4], one[4];
        int x = (n % W >> level) + dx, y = (n / W >> level) + dy;
        level_texel(level, x, y, got);
        for (int k = 0; k < 4 && component >= 0; k++) level_texel(0, x + order[k][0], y + order[k][1], one), got[k] = one[component];
        if (way == U_LEVELS) memcpy(got, (uint8_t[]){LEVELS, 0, 0, 255}, 4);
        // Sixteenths: level 2 fits, and then level 9, of which there is none.
        if (way == U_FITTING) memcpy(got, (uint8_t[]){32, 32, 96, 143}, 4);
        decode(f, got, t->want[n / W][n % W]);
    }
    compare(t, "picture");
}

// A texture that only the vertex shader reads, or one for each stage.
static void stage_textures(int count) {
    const struct format *f = &formats[RGBA8];
    struct image *t = target(f), *tex[2];
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(TEXTURE_VS, COLOR_FS), shaded = PIPE(TEXTURE_VS, SHADE_FS);
    if (count == 2) p = shaded;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayoutBinding b[2] = {{0, type, 1, VK_SHADER_STAGE_VERTEX_BIT, 0}, {1, type, 1, VK_SHADER_STAGE_FRAGMENT_BIT, 0}};
    VkDescriptorSetLayoutCreateInfo c = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = count, .pBindings = b};
    VkDescriptorSetLayout l;
    must(vkCreateDescriptorSetLayout(dev, &c, 0, &l), "vkCreateDescriptorSetLayout");
    VkDescriptorSet set = descriptors(l, count, type);
    VkSamplerCreateInfo s = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkSampler nearest;
    must(vkCreateSampler(dev, &s, 0, &nearest), "vkCreateSampler");
    p.layout = layout(l);
    VkPipeline pipeline = build(&p, &pass);
    begin();
    for (int i = 0; i < count; i++) {
        static uint8_t data[W * H][4];
        for (int at = 0; at < W * H; at++) {
            int x = at % W, y = at / W, dark = x < W / 2 ? 255 : 51;
            uint8_t colors[4] = {y / CELL * 85, x / CELL * 85, 255, 255}, shades[4] = {dark, dark, dark, dark};
            memcpy(data[at], i ? shades : colors, 4);
        }
        struct buffer from = buffer(sizeof data, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data);
        tex[i] = image(f, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        VkDescriptorImageInfo ii = {nearest, tex[i]->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .dstBinding = i, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
        move(tex[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy copy = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
        vkCmdCopyBufferToImage(cmd, from.b, tex[i]->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        move(tex[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    enter(&pass);
    use(pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 1, &set, 0, 0);
    vkCmdDraw(cmd, 96, 1, 0, 0);
    leave();
    run();
    for (int i = 0; i < 16; i++) tint(t, i, 1);
    for (int i = 0; i < W * H && count == 2; i++)
        for (int k = 0; k < 4 && i % W >= W / 2; k++) t->want[i / W][i % W][k] *= 0.2f;
    compare(t, "picture");
}

// Images whose levels and layers are drawn, copied and shrunk one by one. Each
// part has one color, and another one in its upper left quarter.
enum { P_DRAWN, P_BLITS, P_PASSES, P_LAYERS, P_COPIES, P_WITHIN, P_MIXED, P_CUBE, P_WAYS };
static const char *const part_ways[] = {"drawn", "blits", "passes", "layers", "copies", "within", "mixed", "cube"};
enum { PART_LEVELS = 7 };
struct parts {
    VkImage i;
    int layers;
    struct image *one[PART_LEVELS][6]; // each part as a picture
    VkImageView show[2];               // all levels, and all but the first
    color look[PART_LEVELS][6][2];
};
static VkImageView part_view(VkImage i, const struct format *f, VkImageViewType type, int level, int levels, int layer, int layers) {
    VkImageViewCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = type, .format = f->f,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, levels, layer, layers}};
    VkImageView v;
    must(vkCreateImageView(dev, &c, 0, &v), "vkCreateImageView");
    return v;
}
static struct parts *parts_of(const struct format *f, int layers, VkImageUsageFlags usage) {
    struct parts *p = calloc(1, sizeof *p);
    p->layers = layers;
    int cube = layers == 6;
    usage |= VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0, .imageType = VK_IMAGE_TYPE_2D,
        .format = f->f, .extent = {W, H, 1}, .mipLevels = PART_LEVELS, .arrayLayers = layers, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    must(vkCreateImage(dev, &c, 0, &p->i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, p->i, &q);
    VkDeviceSize at;
    VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &at);
    must(vkBindImageMemory(dev, p->i, m, at), "vkBindImageMemory");
    for (int l = 0; l < PART_LEVELS; l++)
        for (int k = 0; k < layers; k++) {
            struct image *o = p->one[l][k] = calloc(1, sizeof *o);
            *o = (struct image){.i = p->i, .f = f, .w = W >> l, .h = H >> l, .samples = 1, .aspect = VK_IMAGE_ASPECT_COLOR_BIT};
            o->v = part_view(p->i, f, k % 2 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, l, 1, k, 1);
        }
    VkImageViewType type = cube ? VK_IMAGE_VIEW_TYPE_CUBE : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    for (int i = 0; i < 2; i++) p->show[i] = part_view(p->i, f, type, i, PART_LEVELS - i, 0, layers);
    return p;
}
static void turn(struct parts *p, int level, int levels, int layer, int layers, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = p->i,
        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, levels, layer, layers}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
}
static void part_color(int n, color c) {
    c[0] = (n * 7 + 3) % 32 / 31.f, c[1] = (n * 11 + 5) % 32 / 31.f, c[2] = (n * 13 + 9) % 32 / 31.f, c[3] = 1;
}
// The color that is left of one in a small format.
static void stored(const struct format *f, const color in, color out) {
    int short_ = f->f == VK_FORMAT_R4G4B4A4_UNORM_PACK16, mixed = f->f == VK_FORMAT_R5G6B5_UNORM_PACK16;
    memcpy(out, (color){0, 0, 0, 1}, sizeof(color));
    for (int i = 0; i < f->parts; i++) {
        float most = short_ ? 15 : i == 1 ? 63 : 31;
        out[i] = short_ || mixed ? roundf(in[i] * most) / most : in[i];
    }
}
static void look_like(struct parts *p, int level, int layer, int n) {
    part_color(n, p->look[level][layer][0]);
    part_color(n + 17, p->look[level][layer][1]);
}
static void mix_last(struct parts *p, int layer) { // the last level is a single texel
    float *a = p->look[PART_LEVELS - 1][layer][0], *b = p->look[PART_LEVELS - 1][layer][1];
    for (int i = 0; i < 4; i++) a[i] = b[i] = (a[i] * 3 + b[i]) / 4;
}

struct part_tools {
    struct pipe cells, copy;
    VkPipeline cell[PART_LEVELS], again[PART_LEVELS]; // for the size of each level
    VkDescriptorSetLayout l;
    VkSampler nearest, linear;
    struct buffer vb;
};
static VkSampler part_sampler(VkFilter f) {
    VkSamplerCreateInfo s = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .minFilter = f, .magFilter = f, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = PART_LEVELS};
    VkSampler r;
    must(vkCreateSampler(dev, &s, 0, &r), "vkCreateSampler");
    return r;
}
static VkDescriptorSet part_set(struct part_tools *t, VkImageView v, VkSampler s) {
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSet set = descriptors(t->l, 1, type);
    VkDescriptorImageInfo i = {s, v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &i};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    return set;
}
static void part_place(struct pipe *p, VkDescriptorSetLayout l) {
    p->b[p->bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p->a[p->attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p->layout = layout(l);
}
static struct part_tools part_tools(void) {
    struct pipe cells = PIPE(RECT_VS, COLOR_FS), copy = PIPE(PLACE_VS, TEXTURE_FS);
    struct part_tools t = {.cells = cells, .copy = copy, .l = set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT),
        .nearest = part_sampler(VK_FILTER_NEAREST), .linear = part_sampler(VK_FILTER_LINEAR), .vb = buffer(sizeof corners, VERTICES, corners)};
    vertex_input(&t.cells);
    part_place(&t.copy, t.l);
    return t;
}
static void whole_target(VkPipeline p, VkPipelineLayout l, VkDescriptorSet set, struct buffer *vb) {
    use(p);
    bind(0, vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, l, 0, 1, &set, 0, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
}
// Clear a part and draw its quarter. With a set, it starts as another part.
static void draw_part(struct parts *p, struct part_tools *t, int level, int layer, VkDescriptorSet from) {
    struct pass pass = make_pass(p->one[level][layer], 0, 0, 0);
    if (!t->cell[level]) t->cell[level] = build(&t->cells, &pass), t->again[level] = build(&t->copy, &pass);
    enter_with(&pass, p->look[level][layer][0], 1, 0);
    if (from) whole_target(t->again[level], t->copy.layout, from, &t->vb);
    if (level < PART_LEVELS - 1) { // a single texel has no quarter
        use(t->cell[level]);
        rect(0, 0, W / 2, H / 2, p->look[level][layer][1], 0.5f);
    } else if (!from) memcpy(p->look[level][layer][1], p->look[level][layer][0], sizeof(color));
    leave();
}
// A shader that reads the samples of a pixel one by one. Each has a color of its own.
enum { ONE_PASS, ONE_AGAIN, ONE_BGRA, ONE_KEPT, ONE_WAYS };
static const char *const one_ways[] = {"rgba8", "rgba8-again", "bgra8", "rgba8-kept"};
static void single_samples(int how) {
    const struct format *f = &formats[how == ONE_BGRA ? BGRA8 : RGBA8];
    struct image *t = target(&formats[RGBA8]), *m = image(f, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 4);
    struct pass draws = make_pass(m, 0, 0, 0), more = make_pass(m, 0, 0, 1), reads = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS), q = PIPE(PLACE_VS, SAMPLES_FS);
    vertex_input(&p);
    VkPipeline write[4], read;
    for (int s = 0; s < 4; s++) p.mask = 1u << s, write[s] = build(&p, &draws);
    VkDescriptorSetLayout l = set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    struct part_tools tools = {.l = l};
    part_place(&q, l);
    read = build(&q, &reads);
    VkDescriptorSet set = part_set(&tools, m->v, part_sampler(VK_FILTER_NEAREST));
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    color want[4][2];
    for (int round = 0; round < (how == ONE_PASS ? 1 : 3); round++) {
        begin();
        int first = how == ONE_KEPT && round ? round : 0; // the others keep what they have
        enter(first ? &more : &draws);
        for (int s = first; s < 4; s++) {
            part_color(8 * round + 2 * s, want[s][0]), part_color(8 * round + 2 * s + 1, want[s][1]);
            use(write[s]);
            rect(0, 0, W, H, want[s][0], 0.5f);
            rect(8, 4, W - 8, H - 4, want[s][1], 0.5f);
        }
        leave();
        move(m, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        enter(&reads);
        whole_target(read, q.layout, set, &vb);
        leave();
        move(m, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int inside = x >= 8 && x < W - 8 && y >= 4 && y < H - 4;
                for (int c = 0; c < 4; c++) {
                    float sum = 0;
                    for (int s = 0; s < 4; s++) sum += want[s][inside][c] * (float)(s + 1);
                    t->want[y][x][c] = y < 32 ? want[x / 16][inside][c] : sum / 10;
                }
            }
        compare(t, "the samples");
    }
}

// All parts in two pictures, as a shader sees them.
static void show_parts(struct parts *p, struct part_tools *t, struct image *out, int round) {
    static struct pass pass;
    static VkPipeline seen;
    static struct pipe show;
    int cube = p->layers == 6;
    if (!seen) {
        struct pipe layers = PIPE(PLACE_VS, LAYERS_FS), sides = PIPE(PLACE_VS, SIDES_FS);
        show = cube ? sides : layers;
        part_place(&show, t->l);
        pass = make_pass(out, 0, 0, 0);
        seen = build(&show, &pass);
    }
    for (int i = 0; i < 2; i++) {
        if (i) begin();
        enter(&pass);
        whole_target(seen, show.layout, part_set(t, p->show[i], t->nearest), &t->vb);
        leave();
        run();
        for (int n = 0; n < 16; n++) {
            int level = i + (cube ? n / 8 * 2 : n / 4 * 2), layer = cube ? n % 8 % 6 : n % 4, x = n % 4 * CELL, y = n / 4 * CELL;
            if (level >= PART_LEVELS) level = PART_LEVELS - 1;
            for (int k = 0; k < 2; k++) {
                color c;
                int size = k ? CELL / 2 : CELL;
                stored(p->one[0][0]->f, p->look[level][layer][k], c);
                fill(out, x, y, x + size, y + size, c);
            }
        }
        char what[80];
        snprintf(what, sizeof what, "round %d, levels from %d", round, i);
        compare(out, what);
    }
}
static void parted(int arg) {
    int way = arg % P_WAYS, layers = way == P_CUBE ? 6 : 4;
    const struct format *f = &formats[arg / P_WAYS];
    struct image *out = target(&formats[RGBA8]);
    if (!(can(f) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) skip("%s is not a color target", f->name);
    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (way == P_BLITS || way == P_WITHIN || way == P_COPIES) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (way == P_BLITS || way == P_WITHIN || way == P_MIXED) usage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    struct parts *p = parts_of(f, layers, usage), *copy = way == P_COPIES ? parts_of(f, layers, VK_IMAGE_USAGE_TRANSFER_DST_BIT) : 0;
    struct part_tools t = part_tools();
    const VkImageLayout drawn = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, read = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, from = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
        to = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, any = VK_IMAGE_LAYOUT_GENERAL, none = VK_IMAGE_LAYOUT_UNDEFINED;
    VkDescriptorSet before[PART_LEVELS][6] = {{0}};
    for (int l = 0; l < PART_LEVELS; l++)
        for (int k = 0; k < layers; k++) before[l][k] = part_set(&t, part_view(p->i, f, VK_IMAGE_VIEW_TYPE_2D, l, 1, k, 1), t.linear);
    for (int round = 0; round < 3; round++) {
        for (int l = 0; l < PART_LEVELS; l++)
            for (int k = 0; k < layers; k++) look_like(p, l, k, l * layers + k + round * 5);
        begin();
        switch (way) {
        case P_DRAWN: case P_CUBE:
            for (int l = PART_LEVELS; l--;)
                for (int k = 0; k < layers; k++) draw_part(p, &t, l, k, 0);
            turn(p, 0, PART_LEVELS, 0, layers, drawn, read);
            break;
        case P_BLITS: // all layers of a level at once
            for (int k = 0; k < layers; k++) draw_part(p, &t, 0, k, 0);
            turn(p, 0, 1, 0, layers, drawn, from);
            for (int l = 1; l < PART_LEVELS; l++) {
                turn(p, l, 1, 0, layers, none, to);
                VkImageBlit b = {{VK_IMAGE_ASPECT_COLOR_BIT, l - 1, 0, layers}, {{0}, {W >> (l - 1), H >> (l - 1), 1}}, {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, layers}, {{0}, {W >> l, H >> l, 1}}};
                vkCmdBlitImage(cmd, p->i, from, p->i, to, 1, &b, VK_FILTER_LINEAR);
                turn(p, l, 1, 0, layers, to, from);
                memcpy(p->look[l], p->look[0], sizeof p->look[l]);
            }
            for (int k = 0; k < layers; k++) mix_last(p, k);
            turn(p, 0, PART_LEVELS, 0, layers, from, read);
            break;
        case P_PASSES: // each level from the one before it
            for (int l = 0; l < PART_LEVELS; l++)
                for (int k = 0; k < layers; k++) {
                    if (l) memcpy(p->look[l][k][0], p->look[l - 1][k][0], sizeof(color));
                    if (l == PART_LEVELS - 1) memcpy(p->look[l][k][1], p->look[l - 1][k][1], sizeof(color)), mix_last(p, k);
                    draw_part(p, &t, l, k, l ? before[l - 1][k] : 0);
                    turn(p, l, 1, k, 1, drawn, read);
                }
            break;
        case P_LAYERS: // each layer from the one before it
            for (int l = 0; l < PART_LEVELS; l++)
                for (int k = 0; k < layers; k++) {
                    if (k) memcpy(p->look[l][k][0], p->look[l][k - 1][0], sizeof(color));
                    if (k && l == PART_LEVELS - 1) memcpy(p->look[l][k][1], p->look[l][k - 1][1], sizeof(color));
                    draw_part(p, &t, l, k, k ? before[l][k - 1] : 0);
                    turn(p, l, 1, k, 1, drawn, read);
                }
            break;
        case P_COPIES: case P_WITHIN: {
            int within = way == P_WITHIN, count = within ? layers / 2 : layers;
            struct parts *q = within ? p : copy;
            for (int l = 0; l < PART_LEVELS; l++)
                for (int k = 0; k < count; k++) draw_part(p, &t, l, k, 0);
            VkImageCopy all[PART_LEVELS];
            for (int l = 0; l < PART_LEVELS; l++)
                all[l] = (VkImageCopy){{VK_IMAGE_ASPECT_COLOR_BIT, l, 0, count}, {0}, {VK_IMAGE_ASPECT_COLOR_BIT, l, layers - count, count}, {0}, {W >> l, H >> l, 1}};
            turn(p, 0, PART_LEVELS, 0, count, drawn, within ? any : from);
            turn(q, 0, PART_LEVELS, layers - count, count, none, within ? any : to);
            vkCmdCopyImage(cmd, p->i, within ? any : from, q->i, within ? any : to, PART_LEVELS, all);
            turn(q, 0, PART_LEVELS, 0, layers, within ? any : to, read);
            for (int l = 0; l < PART_LEVELS; l++) memcpy(q->look[l][layers - count], p->look[l][0], count * sizeof q->look[l][0]);
            break;
        }
        case P_MIXED: // every other layer comes from a buffer
            for (int l = 0; l < PART_LEVELS; l++)
                for (int k = 0; k < layers; k++) {
                    if ((k + round) % 2) {
                        draw_part(p, &t, l, k, 0);
                        turn(p, l, 1, k, 1, drawn, read);
                        continue;
                    }
                    int w = W >> l;
                    struct buffer b = buffer(w * w * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
                    for (int n = 0; n < w * w * 4; n++) ((uint8_t *)b.map)[n] = roundf(p->look[l][k][n / 4 % w < w / 2 && n / 4 / w < w / 2][n % 4] * 255);
                    if (w == 1) memcpy(p->look[l][k][1], p->look[l][k][0], sizeof(color));
                    VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, k, 1}, .imageExtent = {w, w, 1}};
                    turn(p, l, 1, k, 1, none, to);
                    vkCmdCopyBufferToImage(cmd, b.b, p->i, to, 1, &c);
                    turn(p, l, 1, k, 1, to, read);
                }
            break;
        }
        show_parts(copy ? copy : p, &t, out, round);
    }
}

// An image whose texels the program writes itself between two submissions, as emulators do with
// each of their pictures. No command says that they are new.
static void host_texels(int format) {
    const struct format *f = &formats[format];
    VkFormatProperties able;
    vkGetPhysicalDeviceFormatProperties(gpu, f->f, &able);
    if (!(able.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("no linear images in %s", f->name);
    PFN_vkGetImageSubresourceLayout vkGetImageSubresourceLayout;
    NEED(vkGetImageSubresourceLayout)
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f->f, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1,
        .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_SAMPLED_BIT, .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED};
    VkImage i;
    must(vkCreateImage(dev, &c, 0, &i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, i, &q);
    VkDeviceSize at;
    VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &at);
    must(vkBindImageMemory(dev, i, m, at), "vkBindImageMemory");
    char *map = arena.map + at;
    if (m != arena.m) must(vkMapMemory(dev, m, 0, VK_WHOLE_SIZE, 0, (void **)&map), "vkMapMemory");
    VkSubresourceLayout place;
    vkGetImageSubresourceLayout(dev, i, &(VkImageSubresource){VK_IMAGE_ASPECT_COLOR_BIT, 0, 0}, &place);
    VkImageViewCreateInfo vc = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f->f, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkImageView v;
    must(vkCreateImageView(dev, &vc, 0, &v), "vkCreateImageView");
    struct part_tools t = part_tools();
    VkDescriptorSet set = part_set(&t, v, t.nearest);
    struct image *out = target(&formats[RGBA8]);
    struct pass pass = make_pass(out, 0, 0, 0);
    VkPipeline p = build(&t.copy, &pass);
    for (int round = 0; round < 3; round++) {
        for (int n = 0; n < W * H; n++) {
            uint8_t *to = (uint8_t *)map + place.offset + (VkDeviceSize)(n / W) * place.rowPitch + n % W * 4;
            const uint8_t rgb[3] = {(uint8_t)(n % W * 4), (uint8_t)(n / W * 4), (uint8_t)(round * 90)};
            for (int k = 0; k < 3; k++) to[f->f == VK_FORMAT_B8G8R8A8_UNORM ? 2 - k : k] = rgb[k];
            to[3] = 255;
        }
        VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_HOST_WRITE_BIT, .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
            .oldLayout = round ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PREINITIALIZED, .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = i, .subresourceRange = vc.subresourceRange};
        begin();
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_HOST_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, 0, 0, 0, 1, &b);
        enter(&pass);
        whole_target(p, t.copy.layout, set, &t.vb);
        leave();
        b.srcAccessMask = 0, b.dstAccessMask = VK_ACCESS_HOST_WRITE_BIT, b.oldLayout = b.newLayout, b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, 0, 0, 0, 1, &b);
        run();
        for (int n = 0; n < W * H; n++) memcpy(out->want[n / W][n % W], (color){n % W * 4 / 255.f, n / W * 4 / 255.f, round * 90 / 255.f, 1}, sizeof(color));
        char what[20];
        snprintf(what, sizeof what, "picture %d", round + 1);
        compare(out, what);
    }
}

// Draws that read the depth buffer they are tested against, as soft particles do.
static void own_depth(int arg) {
    const struct format *f = &depth_formats[arg % DEPTHS];
    if (!(can(f) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s is not sampled", f->name);
    if (arg >= DEPTHS) share_memory(8 << 20);
    struct image *z = depth_image(f, VK_IMAGE_USAGE_SAMPLED_BIT), *t = target(&formats[RGBA8]);
    VkImageLayout l = VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL;
    struct pass first = make_pass(t, 0, z, 0), second = make_pass_at(t, 0, z, l, 1);
    struct pipe draw = PIPE(RECT_VS, COLOR_FS), show = PIPE(PLACE_VS, TEXTURE_FS);
    vertex_input(&draw);
    draw.ds.depthTestEnable = draw.ds.depthWriteEnable = show.ds.depthTestEnable = 1;
    draw.ds.depthCompareOp = show.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout sl = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set = descriptors(sl, 1, type);
    VkSamplerCreateInfo sc = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkImageViewCreateInfo vc = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = z->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f->f, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
    VkDescriptorImageInfo ii = {0, 0, l};
    must(vkCreateSampler(dev, &sc, 0, &ii.sampler), "vkCreateSampler");
    must(vkCreateImageView(dev, &vc, 0, &ii.imageView), "vkCreateImageView");
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    show.b[show.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    show.a[show.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    show.layout = layout(sl);
    VkPipeline drawing = build(&draw, &first), showing = build(&show, &second);
    static const color near = {0.2f, 0.8f, 0.4f, 1}, far = {0.8f, 0.2f, 0.6f, 1}, seen = {0.6f, 0, 0, 1}, back = {0.8f, 0, 0, 1};
    for (int n = 0; n < 3; n++) {
        begin();
        enter_with(&first, GRAY, 0.8f, 0);
        use(drawing);
        rect(0, 0, 40, 40, near, 0.25f);
        rect(20, 20, 64, 64, far, 0.6f);
        leave();
        move(z, l);
        enter(&second); // at a depth of 0.5
        use(showing);
        bind(0, &vb, 0);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, show.layout, 0, 1, &set, 0, 0);
        vkCmdDraw(cmd, 6, 1, 0, 0);
        leave();
        run();
        fill(t, 0, 0, W, H, back);
        fill(t, 20, 20, 64, 64, seen);
        fill(t, 0, 0, 40, 40, near);
        compare(t, "picture");
    }
}

// Submissions that the program does not wait for, a few at a time.
enum { FRAMES = 24, RING = 3 };
enum { SAME = 1, READ = 2, CHAIN = 4, WAIT = 8, TEXTURE = 16, SMALL = 32, ODD = 64, BLOCKS = 128, FRESH = 256, SHARED = 512 };
static const struct { const char *name; int how; } overlaps[] = {
    {"targets", 0}, {"same-target", SAME}, {"readback", SAME | READ}, {"chain", CHAIN}, {"semaphores", CHAIN | WAIT},
    {"texture", TEXTURE}, {"palette", TEXTURE | SMALL}, {"odd-rows", TEXTURE | ODD}, {"blocks", TEXTURE | BLOCKS},
    {"fresh-texture", TEXTURE | FRESH}, {"fresh-palette", TEXTURE | SMALL | FRESH}, {"fresh-odd-rows", TEXTURE | ODD | FRESH}, {"fresh-blocks", TEXTURE | BLOCKS | FRESH},
};
enum { OVERLAPS = sizeof overlaps / sizeof *overlaps };

static VkCommandBuffer command_buffer(void) {
    VkCommandBufferAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool, .commandBufferCount = 1};
    VkCommandBuffer c;
    must(vkAllocateCommandBuffers(dev, &a, &c), "vkAllocateCommandBuffers");
    return c;
}
static VkFence new_fence(void) {
    VkFenceCreateInfo i = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f;
    must(vkCreateFence(dev, &i, 0, &f), "vkCreateFence");
    return f;
}
static void await(VkFence f) { must(vkWaitForFences(dev, 1, &f, 1, 10000000000ull), "vkWaitForFences"); }

// Squares over the whole target that change nothing and take the GPU a while.
static struct { struct buffer b; VkPipeline p; int count; } load;
static void prepare_load(struct pass *pass, int squares) {
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    p.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, 15};
    load.p = build(&p, pass);
    load.count = squares * 6;
    load.b = buffer(load.count * sizeof(struct vertex), VERTICES, 0);
    static const color none = {0, 0, 0, 0};
    for (int i = 0; i < squares; i++) quad_at((struct vertex *)load.b.map + i * 6, 0, 0, W, H, 0.5f, none);
}
static void draw_load(void) {
    use(load.p);
    bind(0, &load.b, 0);
    vkCmdDraw(cmd, load.count, 1, 0, 0);
}

// The texture of one frame: its bytes, and what it shows on every pixel.
static void texels(int how, int frame, const struct format *f, int w, int h, uint8_t *data, struct image *t) {
    if (how & BLOCKS) {
        for (int i = 0; i < W * H / 16; i++) {
            // Two halves of one color each, both with the smallest step up.
            int c[3] = {(i % (W / 4) + frame) & 15, (i / (W / 4) + 3 * frame) & 15, frame & 15};
            for (int k = 0; k < 8; k++) data[i * 8 + k] = k < 3 ? c[k] * 17 : 0;
            color x = {0, 0, 0, 1};
            for (int k = 0; k < 3; k++) x[k] = (c[k] * 17 + 2 > 255 ? 255 : c[k] * 17 + 2) / 255.f;
            int bx = i % (W / 4) * 4, by = i / (W / 4) * 4;
            fill(t, bx, by, bx + 4, by + 4, x);
        }
        return;
    }
    for (int i = 0; i < w * h * f->bytes; i++) data[i] = i * 37 + i / 64 * 11 + frame * 53;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) decode(f, data + ((2 * y + 1) * h / (2 * H) * w + (2 * x + 1) * w / (2 * W)) * f->bytes, t->want[y][x]);
}

static void overlap(int arg) {
    int how = overlaps[arg % OVERLAPS].how | (arg / OVERLAPS ? SHARED : 0);
    static const struct format etc2 = {"etc2", VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, 3, 1, 0, 8};
    const struct format *tf = how & BLOCKS ? &etc2 : &formats[how & ODD ? R8 : RGBA8];
    int tw = how & ODD ? 61 : W, th = how & SMALL ? 1 : H;
    if (how & BLOCKS && !has.textureCompressionETC2) skip("no ETC2 textures");
    if (how & SHARED) share_memory(8 << 20);
    struct image *t[FRAMES], *tex[RING] = {0};
    struct pass clear[FRAMES], keep[FRAMES];
    for (int f = 0; f < FRAMES; f++) {
        t[f] = f && how & SAME ? t[0] : image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
        clear[f] = make_pass(t[f], 0, 0, 0), keep[f] = make_pass(t[f], 0, 0, 1);
    }
    prepare_load(&keep[0], 1000);
    struct pipe p = PIPE(RECT_VS, COLOR_FS), q = PIPE(PLACE_VS, TEXTURE_FS);
    vertex_input(&p);
    VkPipeline cells = build(&p, &clear[0]);
    VkDescriptorSetLayout l = set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT);
    q.b[q.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    q.a[q.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    q.layout = layout(l);
    VkPipeline textured = build(&q, &clear[0]);
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkSampler sampler;
    must(vkCreateSampler(dev, &si, 0, &sampler), "vkCreateSampler");
    struct buffer vb = buffer(RING * 96 * sizeof(struct vertex), VERTICES, 0), square = buffer(sizeof corners, VERTICES, corners);
    struct buffer from = buffer(RING * (VkDeviceSize)(W * H * 4), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), to = buffer(FRAMES * (VkDeviceSize)(W * H * 4), VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    VkDescriptorSet sets[RING];
    VkFence done[RING];
    VkCommandBuffer own[RING];
    VkSemaphore sems[FRAMES];
    for (int i = 0; i < RING; i++) sets[i] = descriptors(l, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER), done[i] = new_fence(), own[i] = command_buffer();
    static color shown[FRAMES][H][W];
    for (int f = 0; f < FRAMES; f++) {
        int slot = f % RING;
        if (f >= RING) {
            await(done[slot]);
            must(vkResetFences(dev, 1, &done[slot]), "vkResetFences");
        }
        // From here on the program may change what this slot has used.
        struct vertex(*v)[6] = (struct vertex(*)[6])((struct vertex *)vb.map + slot * 96);
        for (int c = 0; c < 16; c++) {
            color x = {c / 15.f, (f + c) % 16 / 15.f, f / (float)FRAMES, 1};
            quad(v[c], c, x);
        }
        struct image *read = how & CHAIN && f ? t[f - 1] : 0;
        cmd = own[slot];
        begin();
        if (how & TEXTURE) {
            int at = how & FRESH ? slot : 0;
            VkDeviceSize source = slot * (VkDeviceSize)(W * H * 4);
            if (!tex[at] || how & FRESH) {
                struct image *old = tex[at];
                if (old) vkDestroyImageView(dev, old->v, 0), vkDestroyImage(dev, old->i, 0);
                tex[at] = image_in(old, tf, tw, th, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
            }
            read = tex[at];
            texels(how, f, tf, tw, th, (uint8_t *)from.map + source, t[f]);
            move(read, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            VkBufferImageCopy c = {.bufferOffset = source, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {tw, th, 1}};
            vkCmdCopyBufferToImage(cmd, from.b, read->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        }
        if (read) {
            move(read, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            VkDescriptorImageInfo ii = {sampler, read->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[slot], .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
            vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
        }
        struct image *want = t[f];
        color(*texture)[W] = memcpy(calloc(H * W, sizeof(color)), want->want, sizeof want->want);
        for (int k = 0; k < 4; k++) {
            if (k || (how & SAME && f)) enter(&keep[f]);
            else enter(&clear[f]);
            if (!k) draw_load();
            if (!k && read) {
                use(textured);
                bind(0, &square, 0);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, q.layout, 0, 1, &sets[slot], 0, 0);
                vkCmdDraw(cmd, 6, 1, 0, 0);
                memcpy(want->want, how & CHAIN ? read->want : texture, sizeof want->want);
            }
            use(cells);
            bind(0, &vb, 0);
            // Two squares in a pass, so that most of the last picture stays.
            for (int c = (f + k * 4) % 16, n = 0; n < 2; n++, c = (c + 1) % 16) {
                vkCmdDraw(cmd, 6, 1, slot * 96 + c * 6, 0);
                cell(want, c, v[c][0].c);
            }
            leave();
        }
        free(texture);
        if (how & READ) {
            move(want, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy c = {.bufferOffset = f * (VkDeviceSize)(W * H * 4), .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
            vkCmdCopyImageToBuffer(cmd, want->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.b, 1, &c);
            move(want, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            sync_all();
        }
        memcpy(shown[f], want->want, sizeof want->want);
        end();
        VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
        VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        if (how & WAIT) {
            VkSemaphoreCreateInfo i = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
            must(vkCreateSemaphore(dev, &i, 0, &sems[f]), "vkCreateSemaphore");
            s.signalSemaphoreCount = 1, s.pSignalSemaphores = &sems[f];
            if (f) s.waitSemaphoreCount = 1, s.pWaitSemaphores = &sems[f - 1], s.pWaitDstStageMask = &stage;
        }
        must(vkQueueSubmit(queue, 1, &s, done[slot]), "vkQueueSubmit");
    }
    for (int i = 0; i < RING; i++) await(done[i]);
    cmd = cmds[0];
    for (int f = 0; f < FRAMES; f++) {
        char what[40];
        snprintf(what, sizeof what, "frame %d", f);
        if (how & READ) {
            const uint8_t *got = (uint8_t *)to.map + f * W * H * 4;
            for (int i = 0; i < W * H * 4; i++)
                if (fabsf(got[i] / 255.f - shown[f][i / 4 / W][i / 4 % W][i % 4]) > 1.51f / 255) {
                    fail("%s: byte %d of pixel %d,%d is %d, not %.0f", what, i % 4, i / 4 % W, i / 4 / W, got[i], shown[f][i / 4 / W][i / 4 % W][i % 4] * 255);
                    break;
                }
        } else if (!(how & SAME) || f == FRAMES - 1) {
            compare(t[f], what);
        }
    }
}

// The fences of many submissions, none of which the program waits for.
static void fences(int arg) {
    (void)arg;
    enum { N = 40 };
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), next = make_pass(t, 0, 0, 1);
    prepare_load(&next, 1000);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline cells = build(&p, &first);
    VkFence f[2 * N];
    int busy = 0;
    for (int i = 0; i < N; i++) {
        cmd = command_buffer();
        begin();
        enter(i ? &next : &first);
        draw_load();
        use(cells);
        color c = {i / (float)N, (i * 7) % N / (float)N, 0.5f, 1};
        rect(i % 4 * CELL, i / 4 % 4 * CELL, i % 4 * CELL + CELL, i / 4 % 4 * CELL + CELL, c, 0.5f);
        cell(t, i % 16, c);
        leave();
        end();
        VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        must(vkQueueSubmit(queue, 1, &s, f[2 * i] = new_fence()), "vkQueueSubmit");
        busy += vkGetFenceStatus(dev, f[2 * i]) == VK_NOT_READY;
        // A fence without any work ends after all that came before it.
        must(vkQueueSubmit(queue, 0, 0, f[2 * i + 1] = new_fence()), "vkQueueSubmit of a fence");
    }
    if (busy < N / 2) fail("only %d of %d submissions came back before their work was done", busy, N);
    for (int seen = 0; seen < 2 * N;) {
        for (int i = seen; i < 2 * N; i++) {
            if (vkGetFenceStatus(dev, f[i]) != VK_SUCCESS) continue;
            for (; seen < i; seen++)
                if (vkGetFenceStatus(dev, f[seen]) != VK_SUCCESS) fail("fence %d ends after fence %d", seen, i);
            seen = i + 1;
        }
        usleep(200);
    }
    cmd = cmds[0];
    compare(t, "picture");
}

// More submissions than a queue may want to hold.
static void many(int arg) {
    (void)arg;
    enum { N = 400 };
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), next = make_pass(t, 0, 0, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline cells = build(&p, &first);
    struct buffer vb = buffer(N * 6 * sizeof(struct vertex), VERTICES, 0);
    VkCommandBuffer all[N];
    for (int i = 0; i < N; i++) {
        color c = {i % 256 / 255.f, i / 256, 0.5f, 1};
        quad((struct vertex *)vb.map + i * 6, i % 16, c);
        cmd = all[i] = command_buffer();
        begin();
        enter(i ? &next : &first);
        use(cells);
        bind(0, &vb, 0);
        // Enough draws that the driver cannot keep up.
        for (int k = 0; k < 40; k++) vkCmdDraw(cmd, 6, 1, i * 6, 0);
        leave();
        end();
        cell(t, i % 16, c);
    }
    for (int i = 0; i < N; i++) {
        VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &all[i]};
        VkResult r = vkQueueSubmit(queue, 1, &s, i == N - 1 ? fence : 0);
        if (r) {
            fail("submission %d gives %d", i, r);
            return;
        }
    }
    await(fence);
    must(vkResetFences(dev, 1, &fence), "vkResetFences");
    cmd = cmds[0];
    compare(t, "picture");
}

// Squares over a whole target as large as a screen, each one step brighter.
// The GPU lists them in many bins, which takes several megabytes.
static const char *const layouts[] = {"one", "many", "instances", "frames"};
enum { LAYOUTS = 4 };
static void layers(int arg) {
    enum { N = 150, FRAMES = 6 };
    int frames = arg == 3 ? FRAMES : 1;
    struct image *t[FRAMES];
    struct pass pass[FRAMES];
    for (int i = 0; i < frames; i++) {
        t[i] = image_in(0, &formats[RGBA8], 1024, 768, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
        pass[i] = make_pass(t[i], 0, 0, 0);
    }
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    p.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, 15};
    VkPipeline add = build(&p, &pass[0]);
    static const color black = {0, 0, 0, 0}, step = {1 / 255.f, 1 / 255.f, 1 / 255.f, 1 / 255.f};
    struct buffer vb = buffer(N * 6 * sizeof(struct vertex), VERTICES, 0);
    for (int i = 0; i < N; i++) quad_at((struct vertex *)vb.map + i * 6, 0, 0, W, H, 0.5f, step);
    VkFence done[FRAMES];
    for (int i = 0; i < frames; i++) {
        cmd = command_buffer();
        done[i] = new_fence();
        begin();
        enter_with(&pass[i], black, 1, 0);
        use(add);
        bind(0, &vb, 0);
        if (arg == 1)
            for (int k = 0; k < N; k++) vkCmdDraw(cmd, 6, 1, k * 6, 0);
        else if (arg == 2) vkCmdDraw(cmd, 6, N, 0, 0);
        else vkCmdDraw(cmd, N * 6, 1, 0, 0);
        leave();
        end();
        VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        must(vkQueueSubmit(queue, 1, &s, done[i]), "vkQueueSubmit");
    }
    for (int i = 0; i < frames; i++) await(done[i]);
    cmd = cmds[0];
    for (int i = 0; i < frames; i++) {
        struct buffer b = fetch(t[i]);
        const uint8_t *got = b.map;
        int wrong = 0, first = 0;
        for (int k = 0; k < 1024 * 768 * 4; k++)
            if (got[k] != N && !wrong++) first = k;
        if (wrong) fail("picture %d, %d values wrong, first at %d,%d: %d instead of %d", i, wrong, first / 4 % 1024, first / 4096, got[first], N);
    }
}

// Many frames that depend on each other, a few passes each.
static void frames(int arg) {
    (void)arg;
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), second = make_pass(t, 0, 0, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline pipeline = build(&p, &first);
    struct vertex v[16][6];
    struct buffer vb = buffer(sizeof v, VERTICES, 0);
    for (int frame = 0; frame < 40; frame++) {
        for (int c = 0; c < 16; c++) {
            color x = {c / 15.f, (frame + c) % 16 / 15.f, frame / 40.f, 1};
            quad(v[c], c, x);
        }
        memcpy(vb.map, v, sizeof v);
        begin();
        for (int k = 0; k < 4; k++) {
            enter(k ? &second : &first);
            use(pipeline);
            bind(0, &vb, 0);
            for (int c = k; c < 16; c += 4) {
                vkCmdDraw(cmd, 6, 1, c * 6, 0);
                cell(t, c, v[c][0].c);
            }
            leave();
        }
        run();
        compare(t, "picture");
    }
}

// A viewport may start outside of the target and end outside of it.
static void viewport(int arg) {
    static const VkViewport views[] = {{-32, -16, 128, 96, 0, 1}, {-64, 0, 128, 64, 0, 1}, {16, 32, 96, 96, 0, 1},
                                       {-4000, -4000, 8000, 8000, 0, 1}, {8, 8, 16, 32, 0, 1}, {-8, 40, 16, 32, .25f, .75f}};
    enum { VIEWS = sizeof views / sizeof *views };
    const VkViewport *v = &views[arg % VIEWS];
    struct image *t = target(&formats[RGBA8]), *u = arg / VIEWS ? target(&formats[RGBA8]) : 0;
    struct pass pass = make_pass(t, u, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    if (u) p.fs = COLOR2_FS, p.fs_size = sizeof COLOR2_FS;
    vertex_input(&p);
    p.view = *v;
    VkPipeline pipeline = build(&p, &pass);
    static const color c1 = {0.2f, 0.8f, 0.4f, 1}, c2 = {0.8f, 0.2f, 0.6f, 1};
    // The rectangles are given in pixels of a viewport as large as the target.
    static const int rects[2][4] = {{0, 0, 40, 40}, {32, 24, 64, 64}};
    begin();
    enter(&pass);
    use(pipeline);
    for (int i = 0; i < 2; i++) rect(rects[i][0], rects[i][1], rects[i][2], rects[i][3], i ? c2 : c1, .5f);
    leave();
    run();
    for (int i = 0; i < 2; i++)
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float px = (x + .5f - v->x) / v->width * W, py = (y + .5f - v->y) / v->height * H;
                if (px >= rects[i][0] && px < rects[i][2] && py >= rects[i][1] && py < rects[i][3]) {
                    const float *c = i ? c2 : c1;
                    const color swapped = {c[1], c[0], c[2], c[3]};
                    fill(t, x, y, x + 1, y + 1, c);
                    if (u) fill(u, x, y, x + 1, y + 1, swapped);
                }
            }
    compare(t, "picture");
    if (u) compare(u, "second target");
}

// Nested statements. Every pixel takes another way through them.
static void flow_pixel(int x, int y, uint8_t c[4]) {
    if (x == y) {
        memcpy(c, (uint8_t[]){0, 255, 0, 255}, 4);
        return;
    }
    int sum = 40;
    for (int i = 0; i < 8; i++) {
        sum += i * x;
        if (sum > 3 * y + 200) {
            memcpy(c, (uint8_t[]){i, x, y, 255}, 4);
            return;
        }
        if (sum == 3 * y) return;
    }
    memcpy(c, (uint8_t[]){found(x, y & 3), section(y % 6, x), rounds(x & 15, y), 255}, 4);
}
// Compare every pixel with what a function gives for it.
static void same_pixels(struct image *t, void (*pixel)(int, int, uint8_t[4])) {
    struct buffer b = fetch(t);
    int wrong = 0;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            uint8_t want[4] = {51, 51, 51, 255}, *got = (uint8_t *)b.map + 4 * (y * W + x);
            pixel(x, y, want);
            if (memcmp(got, want, 4) && !wrong++) fail("pixel %d,%d is %d %d %d %d, not %d %d %d %d", x, y, got[0], got[1], got[2], got[3], want[0], want[1], want[2], want[3]);
        }
    if (wrong > 1) fail("%d pixels are wrong", wrong);
}
static void flow(int small) {
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe d = PIPE(FLOW_VS, FLOW_FS);
    if (small & 1) d.fs = FLOW_FSS, d.fs_size = sizeof FLOW_FSS;
    if (small & 2) d.vs = FLOW_VSS, d.vs_size = sizeof FLOW_VSS;
    VkPipeline p = build(&d, &pass);
    begin();
    enter(&pass);
    use(p);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    leave();
    run();
    same_pixels(t, flow_pixel);
}

// Elements, columns and components of uniform blocks that are known at run time.
static struct lanes { float w[4][4], r[4][4], c[3][4]; int32_t n[2][4]; float s[3][3][4]; } lane_block;
static struct { float few[8]; int32_t pairs[3][2]; } lane_push;
static void lane_pixel(int x, int y, uint8_t c[4]) {
    c[0] = (uint8_t)(lane_block.w[x >> 2 & 3][x & 3] + lane_block.r[x & 3][y & 3]);
    c[1] = (uint8_t)(lane_block.c[x % 3][y % 3] + (float)lane_block.n[y & 1][x & 3]);
    c[2] = (uint8_t)(lane_push.few[(x + y) & 7] + lane_block.s[x % 3][(x >> 3) % 3][y & 1]);
    c[3] = (uint8_t)lane_push.pairs[y % 3][x & 1];
}
static void lanes(int small) {
    for (int i = 0; i < 16; i++) lane_block.w[i / 4][i % 4] = (float)(i * 3), lane_block.r[i / 4][i % 4] = (float)(100 + i * 7);
    for (int i = 0; i < 9; i++) lane_block.c[i / 3][i % 3] = (float)(i * 11);
    for (int i = 0; i < 8; i++) lane_block.n[i / 4][i % 4] = 90 + i, lane_push.few[i] = (float)(i * 5);
    for (int i = 0; i < 18; i++) lane_block.s[i / 6][i / 2 % 3][i % 2] = (float)(50 + i * 9);
    for (int i = 0; i < 6; i++) lane_push.pairs[i / 2][i % 2] = 200 + i * 7;
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe d = PIPE(LANES_VS, LANES_FS);
    if (small) d.fs = LANES_FSS, d.fs_size = sizeof LANES_FSS;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set = descriptors(l, 1, type);
    struct buffer b = buffer(sizeof lane_block, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, &lane_block);
    describe(set, 0, type, &b);
    VkPushConstantRange r = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof lane_push};
    VkPipelineLayoutCreateInfo i = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &l, .pushConstantRangeCount = 1, .pPushConstantRanges = &r};
    must(vkCreatePipelineLayout(dev, &i, 0, &d.layout), "vkCreatePipelineLayout");
    VkPipeline p = build(&d, &pass);
    begin();
    enter(&pass);
    use(p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.layout, 0, 1, &set, 0, 0);
    vkCmdPushConstants(cmd, d.layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof lane_push, &lane_push);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    leave();
    run();
    same_pixels(t, lane_pixel);
}

#include "compute_vk.h"
#include "draws_vk.h"
#include "transfers_vk.h"
#include "starts_vk.h"
#include "images_vk.h"
#include "targets_vk.h"
#include "clears_vk.h"
#include "storage_vk.h"
#include "arrays_vk.h"
#include "passes_vk.h"
#include "views_vk.h"
#include "mixes_vk.h"
#include "stages_vk.h"
#include "vertices_vk.h"
#include "samples_vk.h"
#include "memory_vk.h"
#include "linear_vk.h"
#include "sizes_vk.h"
#include "kept_vk.h"
#include "copies_vk.h"
#include "chains_vk.h"
#include "settled_vk.h"
#include "shadows_vk.h"
#include "states_vk.h"
#include "tails_vk.h"

// The limits that Vulkan 1.0 asks of every device. Optional features that the
// device does not have need no limit.
struct limit { const char *name; double got, need; int most; };
static struct limit limit(int i, int *count) {
    const VkPhysicalDeviceLimits *l = &about.limits;
#define AT_LEAST(name, value) {#name, l->name, value, 0}
#define AT_MOST(name, value) {#name, l->name, value, 1}
    const struct limit all[] = {
        AT_LEAST(maxImageDimension1D, 4096), AT_LEAST(maxImageDimension2D, 4096), AT_LEAST(maxImageDimension3D, 256),
        AT_LEAST(maxImageDimensionCube, 4096), AT_LEAST(maxImageArrayLayers, 256), AT_LEAST(maxTexelBufferElements, 65536),
        AT_LEAST(maxUniformBufferRange, 16384), AT_LEAST(maxStorageBufferRange, 1 << 27), AT_LEAST(maxPushConstantsSize, 128),
        AT_LEAST(maxMemoryAllocationCount, 4096), AT_LEAST(maxSamplerAllocationCount, 4000), AT_MOST(bufferImageGranularity, 131072),
        AT_LEAST(maxBoundDescriptorSets, 4), AT_LEAST(maxPerStageDescriptorSamplers, 16), AT_LEAST(maxPerStageDescriptorUniformBuffers, 12),
        AT_LEAST(maxPerStageDescriptorStorageBuffers, 4), AT_LEAST(maxPerStageDescriptorSampledImages, 16),
        AT_LEAST(maxPerStageDescriptorStorageImages, 4), AT_LEAST(maxPerStageDescriptorInputAttachments, 4), AT_LEAST(maxPerStageResources, 48),
        // Three stages with the numbers above.
        AT_LEAST(maxDescriptorSetSamplers, 48), AT_LEAST(maxDescriptorSetUniformBuffers, 36), AT_LEAST(maxDescriptorSetUniformBuffersDynamic, 8),
        AT_LEAST(maxDescriptorSetStorageBuffers, 12), AT_LEAST(maxDescriptorSetStorageBuffersDynamic, 4),
        AT_LEAST(maxDescriptorSetSampledImages, 48), AT_LEAST(maxDescriptorSetStorageImages, 12), AT_LEAST(maxDescriptorSetInputAttachments, 4),
        AT_LEAST(maxVertexInputAttributes, 16), AT_LEAST(maxVertexInputBindings, 16), AT_LEAST(maxVertexInputAttributeOffset, 2047),
        AT_LEAST(maxVertexInputBindingStride, 2048), AT_LEAST(maxVertexOutputComponents, 64), AT_LEAST(maxFragmentInputComponents, 64),
        AT_LEAST(maxFragmentOutputAttachments, 4), AT_LEAST(maxFragmentCombinedOutputResources, 4), AT_LEAST(maxComputeSharedMemorySize, 16384),
        AT_LEAST(maxComputeWorkGroupCount[0], 65535), AT_LEAST(maxComputeWorkGroupCount[1], 65535), AT_LEAST(maxComputeWorkGroupCount[2], 65535),
        AT_LEAST(maxComputeWorkGroupInvocations, 128), AT_LEAST(maxComputeWorkGroupSize[0], 128), AT_LEAST(maxComputeWorkGroupSize[1], 128),
        AT_LEAST(maxComputeWorkGroupSize[2], 64), AT_LEAST(subPixelPrecisionBits, 4), AT_LEAST(subTexelPrecisionBits, 4),
        AT_LEAST(mipmapPrecisionBits, 4), AT_LEAST(maxDrawIndexedIndexValue, (1 << 24) - 1), AT_LEAST(maxDrawIndirectCount, has.multiDrawIndirect ? 65535 : 1),
        AT_LEAST(maxSamplerLodBias, 2), AT_LEAST(maxSamplerAnisotropy, 1), AT_LEAST(maxViewports, 1), AT_LEAST(maxViewportDimensions[0], 4096),
        AT_MOST(viewportBoundsRange[0], -8192), AT_LEAST(viewportBoundsRange[1], 8191), AT_LEAST(minMemoryMapAlignment, 64),
        AT_MOST(minTexelBufferOffsetAlignment, 256), AT_LEAST(minTexelBufferOffsetAlignment, 1), AT_MOST(minUniformBufferOffsetAlignment, 256),
        AT_LEAST(minUniformBufferOffsetAlignment, 1), AT_MOST(minStorageBufferOffsetAlignment, 256), AT_LEAST(minStorageBufferOffsetAlignment, 1),
        AT_MOST(minTexelOffset, -8), AT_LEAST(maxTexelOffset, 7), AT_LEAST(maxFramebufferWidth, 4096), AT_LEAST(maxFramebufferLayers, 256),
        AT_LEAST(maxColorAttachments, 4), AT_LEAST(maxSampleMaskWords, 1), AT_LEAST(discreteQueuePriorities, 2),
        AT_MOST(pointSizeRange[0], 1), AT_LEAST(pointSizeRange[1], has.largePoints ? 64 - l->pointSizeGranularity : 1), AT_MOST(lineWidthRange[0], 1), AT_LEAST(lineWidthRange[1], has.wideLines ? 8 - l->lineWidthGranularity : 1),
        AT_LEAST(optimalBufferCopyOffsetAlignment, 1), AT_LEAST(optimalBufferCopyRowPitchAlignment, 1),
        AT_LEAST(nonCoherentAtomSize, 1), AT_MOST(nonCoherentAtomSize, 256),
    };
    *count = sizeof all / sizeof *all;
    return all[i];
}
static void limits(int i) {
    int n;
    struct limit l = limit(i, &n);
    if (l.most ? l.got > l.need : l.got < l.need) fail("%s is %.0f, not %s %.0f", l.name, l.got, l.most ? "at most" : "at least", l.need);
}

static void idle(void) { must(vkDeviceWaitIdle(dev), "vkDeviceWaitIdle"); }

int main(int argc, char **argv) {
    for (int i = 0; i < IDS; i++) add(numbers, i, "%s", ids[i].name);
    for (int i = 0; i < SPECS; i++) add(special_constants, i, "spec-%s", specs[i]);
    for (int i = 0; i < 3 * CHANGES * KINDS; i++)
        add(changed, i, "changed-%s-%s%s", kinds[i / CHANGES % KINDS], changes[i % CHANGES], (const char *[]){"", "-submits", "-buffers"}[i / CHANGES / KINDS]);
    for (int i = 0; i < 2 * FORMATS; i++) add(target_alpha, i, "alpha-%s%s", formats[i % FORMATS].name, i < FORMATS ? "" : "-mrt");
    for (int i = 0; i < 2 * FORMATS; i++) add(drawn, i, "draw-%s%s", formats[i % FORMATS].name, i < FORMATS ? "" : "-mrt");
    for (int i = 0; i < 2 * DEPTHS; i++) add(depth, i, "depth-%s%s", depth_formats[i % DEPTHS].name, i < DEPTHS ? "" : "-rg16f");
    for (int i = 0; i < 2 * DEPTHS; i++) add(own_depth, i, "owndepth-%s%s", depth_formats[i % DEPTHS].name, i < DEPTHS ? "" : "-shared");
    for (int i = 0; i < 2 * FARS; i++) add(out_of_range, i, "range-%s%s", fars[i % FARS], i < FARS ? "" : "-mrt");
    add(thin, 0, "thin-points");
    add(thin, 1, "thin-lines");
    add(thin, 2, "thin-linestrip");
    for (int i = 0; i < 3 * THIN_WAYS; i++) add(thin_way, i, "thin-%s-%s", thin_kinds[i / THIN_WAYS], thin_ways[i % THIN_WAYS]);
    for (int i = 0; i < E_SHAPES * E_KINDS * E_WAYS; i++)
        add(repeated, i, "repeat-%s%s%s", repeat_shapes[i % E_SHAPES], repeat_kinds[i / E_SHAPES % E_KINDS], repeat_ways[i / E_SHAPES / E_KINDS]);
    for (int i = 0; i < FORMATS; i++) add(sampled, i, "sample-%s", formats[i].name);
    add(sampled, RGBA8 | WRONG_LAYOUT, "sample-wrong-layout");
    for (int i = 0; i < U_WAYS; i++) add(looked_up, i, "lookup-%s", lookup_ways[i].name);
    for (int i = 0; i < 6; i++) add(flat, i, "flat-%s%s", (const char *[]){"list", "strip", "fan"}[i % 3], i < 3 ? "" : "-indexed");
    add(odd_inputs, 0, "inputs-ints");
    add(odd_inputs, 1, "inputs-ints-mrt");
    add(odd_inputs, 2, "inputs-six");
    add(odd_inputs, 3, "inputs-six-mrt");
    for (int i = 0; i < USES * FORMATS; i++) add(reused, i, "reuse-%s-%s", formats[i / USES].name, uses[i % USES]);
    for (int i = 0; i < 12; i++) add(viewport, i, "viewport%d%s", i % 6, i < 6 ? "" : "-mrt");
    int n;
    for (int i = (limit(0, &n), 0); i < n; i++) add(limits, i, "limit-%s%s", limit(i, &n).name, limit(i, &n).most ? "-most" : "");
    add(frames, 0, "frames");
    for (int i = 0; i < LAYOUTS; i++) add(layers, i, "layers-%s", layouts[i]);
    for (int i = 0; i < 2 * OVERLAPS; i++) add(overlap, i, "overlap-%s%s", overlaps[i % OVERLAPS].name, i < OVERLAPS ? "" : "-shared");
    add(fences, 0, "fences");
    add(many, 0, "many");
    for (int i = 0; i < PUSHES; i++) add(pushed, i, "push%s", pushes[i]);
    for (int i = 0; i < INDIRECTS; i++) add(indirect, i, "indirect-%s", indirects[i]);
    for (int i = 0; i < 8; i++) add(depth_bias, i, "depthbias-%s%s-%s", i & 2 ? "slope" : "constant", i & 1 ? "-dynamic" : "", i / 4 ? "d24s8" : "d16");
    for (int i = 0; i < S_WAYS; i++) add(multisampled, i, "samples4-%s", sampled_ways[i]);
    for (int i = 0; i < ONE_WAYS; i++) add(single_samples, i, "samples4-one-by-one-%s", one_ways[i]);
    for (int i = 0; i < QUERIES; i++) add(counted, i, "query-%s", queries[i]);
    for (int i = 0; i < L_WAYS; i++) add(counted_long, i, "query-%s", long_ways[i]);
    for (int i = 0; i < 2 * FORMATS; i++) add(cleared, i, "clear-%s%s", formats[i % FORMATS].name, i < FORMATS ? "" : "-target");
    for (int i = 0; i < CLEAR_WAYS * FORMATS; i++) add(exact_clear, i, "exactclear-%s-%s", formats[i / CLEAR_WAYS].name, clear_ways[i % CLEAR_WAYS]);
    add(cleared_parts, 0, "clear-parts");
    add(cleared_parts, 1, "clear-large");
    for (int i = 0; i < C_KINDS; i++) add(cleared_depth, i, "clear-%s", zs_clears[i]);
    for (int i = 0; i < G_KINDS; i++) add(grouped, i, "parted-%s%s%s%s", i & G_NAMED ? "named" : "any", i & G_DEPTH ? "-depth" : "", i & G_MRT ? "-mrt" : "", i & G_AREA ? "-area" : "");
    add(grouped_others, 0, "parted-queries");
    add(grouped_others, 1, "parted-copies");
    for (int i = 0; i < ROWS; i++) add(row_formats, i, "texels-%s", rows[i].name);
    for (int i = 0; i < R_WAYS; i++) add(row_uses, i, "texels-%s", row_ways[i]);
    for (int i = 0; i < ROWS; i++) add(input_formats, i, "input-%s", rows[i].name);
    for (int i = 0; i < V_WAYS; i++) add(pulled, i, "pulled-%s", pulled_ways[i]);
    add(stage_textures, 1, "stages-vertex");
    add(stage_textures, 2, "stages-each");
    for (int i = 0; i < P_WAYS; i++) add(parted, i, "parts-%s", part_ways[i]);
    for (int i = 0; i < 2; i++) add(host_texels, i, "host-texels-%s", formats[i].name);
    for (int i = 1; i < FORMATS; i++) add(parted, i * P_WAYS + P_DRAWN, "parts-%s", formats[i].name);
    for (int i = 1; i < FORMATS; i++) add(parted, i * P_WAYS + P_COPIES, "parts-copies-%s", formats[i].name);
    for (int i = 0; i < 4; i++) add(flow, i, "flow%s%s", i & 1 ? "-small" : "", i & 2 ? "-smallvertex" : "");
    add(lanes, 0, "lanes");
    add(lanes, 1, "lanes-small");
    add_compute();
    add_draws();
    add_transfers();
    add_starts();
    add_images();
    add_targets();
    add_clears();
    add_storage();
    add_arrays();
    add_passes();
    add_views();
    add_mixes();
    add_stages();
    add_vertices();
    add_sizes();
    add_kept();
    add_samples();
    add_memory();
    add_linear();
    add_copies();
    add_chains();
    add_settled();
    add_shadows();
    add_states();
    add_tails();
    add(many_indirect, 65, "indirect-65");
    add(many_indirect, 1500, "indirect-1500");
    add(many_indirect, 12000, "indirect-12000");
    add(indirect, I_CLEARED + INDIRECTS, "indirect-cleared-d16");
    add(indirect, I_CLEARED + 2 * INDIRECTS, "indirect-cleared-d24s8");
    return run_checks(argc, argv, start, idle);
}
