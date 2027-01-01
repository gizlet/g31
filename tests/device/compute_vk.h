// Compute shaders in Vulkan, a part of vkcheck.c.
#include "compute.h"
#include "kernels.h"

// All shaders of compute.h have the same layout, and see the same sets.
enum { STORAGE_SLOTS = 7, TEXTURE_SLOT = 7, UNIFORM_SLOT = 8, SLOTS = 10 };
static struct {
    VkDescriptorSetLayout set;
    VkPipelineLayout layout;
    VkDescriptorPool pool;
    VkDescriptorBufferInfo slot[SLOTS];
    VkDescriptorImageInfo texture;
    VkDescriptorSet now; // none after a change
    uint32_t word;
    int open; // commands that nobody has submitted
    struct buffer buffers[500];
    VkPipeline pipelines[8];
    int count, kernels;
    unsigned current;
} cs;

static VkDescriptorType slot_type(unsigned slot) {
    return slot < STORAGE_SLOTS ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : slot == TEXTURE_SLOT ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
}
static void prepare_kernels(void) {
    if (cs.set) return;
    VkDescriptorSetLayoutBinding b[SLOTS];
    for (unsigned i = 0; i < SLOTS; i++) b[i] = (VkDescriptorSetLayoutBinding){i, slot_type(i), 1, VK_SHADER_STAGE_COMPUTE_BIT, 0};
    VkDescriptorSetLayoutCreateInfo c = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = SLOTS, .pBindings = b};
    must(vkCreateDescriptorSetLayout(dev, &c, 0, &cs.set), "vkCreateDescriptorSetLayout for compute shaders");
    VkPushConstantRange r = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 4};
    VkPipelineLayoutCreateInfo l = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &cs.set, .pushConstantRangeCount = 1, .pPushConstantRanges = &r};
    must(vkCreatePipelineLayout(dev, &l, 0, &cs.layout), "vkCreatePipelineLayout for compute shaders");
    enum { SETS = 256 };
    VkDescriptorPoolSize n[] = {{slot_type(0), SETS * STORAGE_SLOTS}, {slot_type(TEXTURE_SLOT), SETS}, {slot_type(UNIFORM_SLOT), SETS * (SLOTS - UNIFORM_SLOT)}};
    VkDescriptorPoolCreateInfo p = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = SETS, .poolSizeCount = 3, .pPoolSizes = n};
    must(vkCreateDescriptorPool(dev, &p, 0, &cs.pool), "vkCreateDescriptorPool");
    for (unsigned i = 0; i < SLOTS; i++) if (i != TEXTURE_SLOT) bind_none(i);
}
static struct buffer *numbered(unsigned b) { return &cs.buffers[b - 1]; }
static unsigned keep(VkDeviceSize bytes, const void *data) {
    if (cs.count == sizeof cs.buffers / sizeof *cs.buffers) abort();
    cs.buffers[cs.count] = buffer(bytes, VERTICES | INDICES | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, data);
    return (unsigned)++cs.count;
}
static void bind_part(unsigned binding, unsigned b, size_t at, size_t bytes) {
    cs.slot[binding] = (VkDescriptorBufferInfo){numbered(b)->b, at, bytes};
    cs.now = 0;
}
static void bind_none(unsigned binding) { // there is always something
    static unsigned none;
    static const uint32_t zeros[4];
    if (!none) none = keep(sizeof zeros, zeros);
    bind_part(binding, none, 0, sizeof zeros);
}
static unsigned storage(unsigned binding, size_t words, const void *data) {
    prepare_kernels();
    unsigned b = keep(4 * words, data);
    for (size_t i = 0; !data && i < words; i++) ((uint32_t *)numbered(b)->map)[i] = GUARD;
    bind_part(binding, b, 0, 4 * words);
    return b;
}
static void uniform_buffer(unsigned binding, size_t bytes, const void *data) {
    prepare_kernels();
    bind_part(binding, keep(bytes, data), 0, bytes);
}
static size_t offset_step(void) { return about.limits.minStorageBufferOffsetAlignment; }

// Take a module apart that kernels.py has packed.
static uint32_t next_number(const char **from, uint32_t *bits, int *have) {
    static const char digits[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    uint32_t value = 0;
    for (int shift = 0;; shift += 7) {
        while (*have < 8) *bits = *bits << 6 | (uint32_t)(strchr(digits, *(*from)++) - digits), *have += 6;
        *have -= 8;
        uint32_t byte = *bits >> *have & 255;
        value |= (byte & 127) << shift;
        if (byte < 128) return value;
    }
}
static uint32_t *unpack(const char *from, size_t words) {
    uint32_t *to = malloc(4 * words), bits = 0;
    int have = 0;
    for (size_t i = 0; i < 5; i++) to[i] = next_number(&from, &bits, &have);
    for (size_t i = 5; i < words;) {
        uint32_t what = next_number(&from, &bits, &have), length = next_number(&from, &bits, &have);
        to[i++] = length << 16 | what;
        while (--length) to[i++] = next_number(&from, &bits, &have);
    }
    return to;
}
static unsigned kernel(const char *text) {
    prepare_kernels();
    uint64_t n = 0xcbf29ce484222325u;
    for (const char *c = text; *c; c++) n = (n ^ (unsigned char)*c) * 0x100000001b3u;
    size_t i = 0, all = sizeof kernel_modules / sizeof *kernel_modules;
    while (i < all && kernel_modules[i].text != n) i++;
    if (i == all) {
        fail("kernels.h does not have this shader, run kernels.py");
        finish();
    }
    size_t words = kernel_modules[i].words;
    cs.pipelines[cs.kernels++] = compute(unpack(kernel_modules[i].packed, words), 4 * words, cs.layout);
    return cs.current = (unsigned)cs.kernels;
}
static void use_kernel(unsigned kernel) { cs.current = kernel; }
static void set_word(unsigned kernel, uint32_t value) { cs.current = kernel, cs.word = value; }

static void open_commands(void) {
    if (!cs.open) begin();
    cs.open = 1;
}
static void ready(void) { // for a dispatch
    open_commands();
    if (!cs.now) {
        VkDescriptorSetAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = cs.pool, .descriptorSetCount = 1, .pSetLayouts = &cs.set};
        must(vkAllocateDescriptorSets(dev, &a, &cs.now), "vkAllocateDescriptorSets");
        for (unsigned i = 0; i < SLOTS; i++) {
            if (i == TEXTURE_SLOT && !cs.texture.imageView) continue;
            VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = cs.now, .dstBinding = i, .descriptorCount = 1, .descriptorType = slot_type(i), .pBufferInfo = &cs.slot[i], .pImageInfo = &cs.texture};
            vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
        }
    }
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cs.pipelines[cs.current - 1]);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cs.layout, 0, 1, &cs.now, 0, 0);
    vkCmdPushConstants(cmd, cs.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &cs.word);
}
static void dispatch(int x, int y, int z) {
    ready();
    vkCmdDispatch(cmd, (uint32_t)x, (uint32_t)y, (uint32_t)z);
    sync_all();
}
static void dispatch_from(unsigned b, size_t at) {
    ready();
    vkCmdDispatchIndirect(cmd, numbered(b)->b, at);
    sync_all();
}
static void change(unsigned b, size_t at, size_t bytes, const void *data) {
    open_commands();
    vkCmdUpdateBuffer(cmd, numbered(b)->b, at, bytes, data);
    sync_all();
}
static void copy_part(unsigned from, size_t at, unsigned to, size_t to_at, size_t bytes) {
    VkBufferCopy c = {at, to_at, bytes};
    open_commands();
    vkCmdCopyBuffer(cmd, numbered(from)->b, numbered(to)->b, 1, &c);
    sync_all();
}
static const uint32_t *look_into(unsigned b, size_t first, size_t words) {
    (void)words;
    if (cs.open) run();
    cs.open = 0;
    return (uint32_t *)numbered(b)->map + first;
}
static void look_away(void) {}
static const char *careless(void) { return has.robustBufferAccess ? 0 : "no robustBufferAccess"; }

static VkSampler plain_sampler(VkFilter f) {
    VkSamplerCreateInfo c = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = f, .minFilter = f, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
        .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 1000};
    VkSampler s;
    must(vkCreateSampler(dev, &c, 0, &s), "vkCreateSampler");
    return s;
}
static void kernel_image(enum kind kind, int how, unsigned char (*texel)[16][16][4]) {
    prepare_kernels();
    uint32_t levels = kind == FLAT ? 5 : 1, layers = kind == LAYERED ? 4 : kind == CUBE ? 6 : 1, depth = kind == VOLUME ? 4 : 1;
    static const VkImageViewType types[] = {VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_3D, VK_IMAGE_VIEW_TYPE_CUBE};
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = kind == CUBE ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0, .imageType = kind == VOLUME ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
        .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {16, 16, depth}, .mipLevels = levels, .arrayLayers = layers, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    struct image i = {.aspect = VK_IMAGE_ASPECT_COLOR_BIT};
    must(vkCreateImage(dev, &c, 0, &i.i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, i.i, &q);
    i.m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &i.m_at);
    must(vkBindImageMemory(dev, i.i, i.m, i.m_at), "vkBindImageMemory");
    VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, levels, 0, layers};
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = i.i, .viewType = types[kind], .format = c.format, .subresourceRange = all};
    must(vkCreateImageView(dev, &v, 0, &i.v), "vkCreateImageView");
    struct buffer from = buffer(4 * sizeof *texel, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, texel);
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = 0, .dstAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = i.i, .subresourceRange = all};
    open_commands();
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    for (uint32_t n = 0; n < levels * layers; n++) {
        uint32_t level = levels > 1 ? n : 0, layer = layers > 1 ? n : 0;
        VkBufferImageCopy r = {.bufferOffset = n % 4 * sizeof *texel, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1}, .imageExtent = {16 >> level, 16 >> level, depth}};
        vkCmdCopyBufferToImage(cmd, from.b, i.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    }
    b.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT, b.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT, b.oldLayout = b.newLayout, b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    cs.texture = (VkDescriptorImageInfo){plain_sampler(how == 1 ? VK_FILTER_LINEAR : VK_FILTER_NEAREST), i.v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    cs.now = 0;
}

// Pictures from what a shader has written.
static const color kernel_colors[4] = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0.2f, 0.4f, 1, 1}, {1, 0.6f, 0, 1}};
static struct pipe drawn_pipe(VkDescriptorSet *set, struct buffer *tint) {
    struct pipe p = PIPE(DRAWN_VS, DRAWN_FS);
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_VERTEX_BIT);
    p.layout = layout(l);
    *set = descriptors(l, 1, type);
    describe(*set, 0, type, tint);
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 16, VK_VERTEX_INPUT_RATE_VERTEX};
    return p;
}
static void kernel_drawn(int way) {
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    unsigned p = kernel(DRAWN_KERNEL), b[4];
    memcpy(written.tint, kernel_colors, sizeof written.tint);
    for (int step = 0; step < 3; step++) {
        int number[64];
        drawn_squares(step, number);
        drawn_buffers(p, way, step, b);
        VkDescriptorSet set;
        struct pipe d = drawn_pipe(&set, numbered(b[3]));
        d.a[d.attrs++] = (VkVertexInputAttributeDescription){1, 0, VK_FORMAT_R32_UINT, 8};
        VkPipeline show = build(&d, &pass);
        enter(&pass);
        for (int n = 0; n < 64; n++) fill(t, n % 8 * 8, n / 8 * 8, n % 8 * 8 + 8, n / 8 * 8 + 8, kernel_colors[number[n]]);
        use(show);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.layout, 0, 1, &set, 0, 0);
        bind(0, numbered(b[0]), 0);
        vkCmdBindIndexBuffer(cmd, numbered(b[1])->b, 0, VK_INDEX_TYPE_UINT32);
        vkCmdDrawIndexedIndirect(cmd, numbered(b[2])->b, 0, 1, 20);
        leave();
        if (step == 1) continue; // the third one is in the same submission
        look_into(b[0], 0, 1);
        compare(t, step ? "after the third dispatch" : "after a dispatch");
    }
}
// Passes before and after a dispatch that changes their vertices.
static void kernel_between(int elements) {
    static const uint16_t list[] = {0, 1, 2, 2, 1, 3};
    static const uint32_t numbers[] = {0, 1, 2};
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), next = make_pass(t, 0, 0, 1);
    float at[4][4];
    memcpy(at, moved_square, sizeof at);
    unsigned moving = kernel(MOVE_KERNEL), b = storage(0, 16, at);
    struct buffer tint = buffer(sizeof kernel_colors, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, kernel_colors);
    struct buffer number = buffer(sizeof numbers, VERTICES, numbers), corner = buffer(sizeof list, INDICES, list);
    VkDescriptorSet set;
    struct pipe d = drawn_pipe(&set, &tint);
    if (!elements) d.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    d.a[d.attrs++] = (VkVertexInputAttributeDescription){1, 1, VK_FORMAT_R32_UINT, 0};
    d.b[d.bindings++] = (VkVertexInputBindingDescription){1, 4, VK_VERTEX_INPUT_RATE_INSTANCE};
    VkPipeline show = build(&d, &first);
    int x = 0, y = 0;
    for (uint32_t n = 0; n < 9; n++) {
        open_commands();
        enter(n ? &next : &first);
        use(show);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, d.layout, 0, 1, &set, 0, 0);
        bind(0, numbered(b), 0), bind(1, &number, 0);
        vkCmdBindIndexBuffer(cmd, corner.b, 0, VK_INDEX_TYPE_UINT16);
        if (elements) vkCmdDrawIndexed(cmd, 6, 1, 0, 0, n % 3);
        else vkCmdDraw(cmd, 4, 1, 0, n % 3);
        leave();
        fill(t, x, y, x + 32, y + 32, kernel_colors[n % 3]);
        set_word(moving, move_word((int)n));
        dispatch(1, 1, 1);
        x += 32 * moves[n % 4][0], y += 32 * moves[n % 4][1];
        if (n == 4) look_into(b, 0, 1); // the others are in a second submission
    }
    look_into(b, 0, 1);
    compare(t, "draws between dispatches");
    float *last = at[0];
    for (int k = 0; k < 4; k++) last[4 * k] += (float)x / 32, last[4 * k + 1] += (float)y / 32;
    expect(b, 16, at, "the vertices at the end");
}

// Several sets, dynamic offsets, 128 bytes of push constants, and values that come
// with the pipeline.
struct pushed { float m[4][4], v[3]; uint32_t n; int32_t p[3][2]; float last[6]; };
static VkPipeline special_kernel(const uint32_t *code, size_t size, VkPipelineLayout l, const VkSpecializationInfo *values) {
    VkComputePipelineCreateInfo i = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module(code, size), .pName = "main", .pSpecializationInfo = values}, .layout = l};
    VkPipeline p = 0;
    must(vkCreateComputePipelines(dev, 0, 1, &i, 0, &p), "vkCreateComputePipelines");
    return p;
}
static VkDescriptorSetLayout set_of(uint32_t n, const VkDescriptorSetLayoutBinding *b) {
    VkDescriptorSetLayoutCreateInfo c = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = n, .pBindings = b};
    VkDescriptorSetLayout l;
    must(vkCreateDescriptorSetLayout(dev, &c, 0, &l), "vkCreateDescriptorSetLayout");
    return l;
}
#define OUT VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC
#define PLAIN VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
#define BLOCK VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC
static void kernel_sets(int small) {
    enum { STAGE = VK_SHADER_STAGE_COMPUTE_BIT, X = 6, Y = 5, GX = 3, GY = 2, ALL = X * Y * GX * GY, COUNT = 7 };
    static const VkDescriptorSetLayoutBinding bindings[4][2] = {
        {{3, OUT, 1, STAGE, 0}}, {{0}}, {{9, PLAIN, 1, STAGE, 0}, {0, OUT, 1, STAGE, 0}}, {{1, BLOCK, 1, STAGE, 0}},
    };
    static const uint32_t used[4] = {1, 0, 2, 1};
    VkDescriptorSetLayout l[4];
    for (int i = 0; i < 4; i++) l[i] = set_of(used[i], bindings[i]);
    VkPushConstantRange r = {STAGE, 0, sizeof(struct pushed)};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 4, .pSetLayouts = l, .pushConstantRangeCount = 1, .pPushConstantRanges = &r};
    VkPipelineLayout layout;
    must(vkCreatePipelineLayout(dev, &li, 0, &layout), "vkCreatePipelineLayout");
    static const struct { uint32_t x, y, scale, negate; float shift; uint32_t count; } values = {X, Y, 11, 1, 2.25f, COUNT};
    VkSpecializationMapEntry entries[6];
    for (uint32_t i = 0; i < 6; i++) entries[i] = (VkSpecializationMapEntry){i, 4 * i, 4};
    VkSpecializationInfo special = {6, entries, sizeof values, &values};
    VkPipeline p = small ? special_kernel(SETS_CSS, sizeof SETS_CSS, layout, &special) : special_kernel(SETS_CS, sizeof SETS_CS, layout, &special);

    enum { ROUNDS = 3 };
    size_t step = (4 * ALL + 255) / 256 * 256, out_step = (16 * ALL + 255) / 256 * 256;
    enum { BLOCKS = 256 };
    VkBufferUsageFlags as = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    struct buffer out = buffer(ROUNDS * out_step + 256, as, 0), a = buffer(ROUNDS * step, as, 0), b = buffer(4 * ALL, as, 0), c = buffer(ROUNDS * BLOCKS, as, 0);
    for (size_t i = 0; i < out.size / 4; i++) ((uint32_t *)out.map)[i] = GUARD;
    for (uint32_t i = 0; i < a.size / 4; i++) ((uint32_t *)a.map)[i] = mixed(i) % 100;
    for (uint32_t i = 0; i < ALL; i++) ((uint32_t *)b.map)[i] = i * i;
    for (uint32_t i = 0; i < c.size / 4; i++) ((float *)c.map)[i] = (float)(mixed(i) % 50);
    VkDescriptorPoolSize sizes[] = {{OUT, 2}, {PLAIN, 1}, {BLOCK, 1}};
    VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 3, .poolSizeCount = 3, .pPoolSizes = sizes};
    VkDescriptorPool dp;
    must(vkCreateDescriptorPool(dev, &pi, 0, &dp), "vkCreateDescriptorPool");
    VkDescriptorSetLayout with[3] = {l[0], l[2], l[3]};
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 3, .pSetLayouts = with};
    VkDescriptorSet s[3];
    must(vkAllocateDescriptorSets(dev, &ai, s), "vkAllocateDescriptorSets");
    VkDescriptorBufferInfo info[4] = {{out.b, 256, 16 * ALL}, {a.b, 0, 4 * ALL}, {b.b, 0, VK_WHOLE_SIZE}, {c.b, 0, 16 * COUNT}};
    static const struct { int set; uint32_t binding; VkDescriptorType type; } writes[4] = {{0, 3, OUT}, {1, 0, OUT}, {1, 9, PLAIN}, {2, 1, BLOCK}};
    for (int i = 0; i < 4; i++) {
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s[writes[i].set], .dstBinding = writes[i].binding, .descriptorCount = 1, .descriptorType = writes[i].type, .pBufferInfo = &info[i]};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    }
    struct pushed push = {.v = {3, 5, 7}, .n = 13, .p = {{1, 20}, {2, 40}, {3, 80}}, .last = {0.25f, 0.75f, 1.5f, 2.5f, 3, 4}};
    for (int i = 0; i < 16; i++) push.m[i / 4][i % 4] = (float)(i % 5);
    begin();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdPushConstants(cmd, layout, STAGE, 0, sizeof push, &push);
    for (uint32_t n = 0; n < ROUNDS; n++) {
        uint32_t of_out = n * (uint32_t)out_step, others[2] = {n * (uint32_t)step, n * BLOCKS};
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &s[0], 1, &of_out);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 2, 2, &s[1], 2, others);
        vkCmdPushConstants(cmd, layout, STAGE, 76, 4, &n); // only one of them changes
        vkCmdDispatch(cmd, GX, GY, 1);
        sync_all();
    }
    run();
    const float *got = out.map;
    for (int i = 0; i < 64; i++) if (((uint32_t *)out.map)[i] != GUARD) fail("word %d in front of the block has changed", i);
    got += 64;
    for (uint32_t n = 0; n < ROUNDS; n++) for (uint32_t i = 0; i < ALL; i++) {
        uint32_t x = i % (X * GX), y = i / (X * GX), k = i % COUNT, sum = 0;
        const uint32_t *in = (uint32_t *)a.map + n * step / 4;
        const float *block = (float *)c.map + n * BLOCKS / 4 + 4 * k;
        for (uint32_t j = 0; j < ALL; j++) if (j % (X * GX) / X == x / X && j / (X * GX) / Y == y / Y && j % COUNT == k) sum += in[j] * 11;
        float want[4] = {push.v[0], push.v[1], push.v[2], push.last[i % 6]};
        for (int row = 0; row < 4; row++) for (int column = 0; column < 4; column++) want[row] += push.m[column][row] * block[column];
        want[0] += (float)sum + 2.25f;
        want[1] += (float)push.p[i % 3][1] - (float)(i * i);
        want[2] += (float)(n + X * 100 + Y);
        for (int j = 0; j < 4; j++) {
            float found = got[n * out_step / 4 + 4 * i + (uint32_t)j];
            if (found != -want[j]) { fail("round %u: component %d of element %u is %g instead of %g", n, j, i, found, -want[j]); return; }
        }
    }
}
#undef OUT
#undef PLAIN
#undef BLOCK

// A picture that a pass draws, a shader reads, and a copy brings back.
static void kernel_mixed(int small) {
    enum { STAGE = VK_SHADER_STAGE_COMPUTE_BIT };
    static const VkDescriptorSetLayoutBinding bindings[] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, STAGE, 0}, {1, VK_DESCRIPTOR_TYPE_SAMPLER, 1, STAGE, 0}, {2, VK_DESCRIPTOR_TYPE_SAMPLER, 1, STAGE, 0},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, STAGE, 0}, {4, VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 1, STAGE, 0}, {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, STAGE, 0},
    };
    VkDescriptorSetLayout l = set_of(6, bindings);
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &l};
    VkPipelineLayout layout;
    must(vkCreatePipelineLayout(dev, &li, 0, &layout), "vkCreatePipelineLayout");
    VkPipeline p = small ? special_kernel(MIXED_CSS, sizeof MIXED_CSS, layout, 0) : special_kernel(MIXED_CS, sizeof MIXED_CS, layout, 0);
    struct image *t = image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe d = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&d);
    VkPipeline cells = build(&d, &pass);
    static uint8_t row[37][4];
    static uint32_t words[16];
    for (uint32_t i = 0; i < 148; i++) row[i / 4][i % 4] = (uint8_t)mixed(i);
    for (uint32_t i = 0; i < 16; i++) words[i] = mixed(i) % 9;
    struct buffer rows = buffer(sizeof row, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, row), few = buffer(sizeof words, VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT, words);
    struct buffer out = buffer(W * H * 32, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    VkBufferView views[2];
    VkBufferViewCreateInfo vi[2] = {{.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = rows.b, .format = VK_FORMAT_R8G8B8A8_UNORM, .range = VK_WHOLE_SIZE},
                                    {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = few.b, .format = VK_FORMAT_R32_UINT, .range = VK_WHOLE_SIZE}};
    PFN_vkCreateBufferView create = (PFN_vkCreateBufferView)vkGetDeviceProcAddr(dev, "vkCreateBufferView");
    for (int i = 0; i < 2; i++) must(create(dev, &vi[i], 0, &views[i]), "vkCreateBufferView");
    VkDescriptorPoolSize sizes[] = {{VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1}, {VK_DESCRIPTOR_TYPE_SAMPLER, 2}, {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1}};
    VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 1, .poolSizeCount = 4, .pPoolSizes = sizes};
    VkDescriptorPool dp;
    must(vkCreateDescriptorPool(dev, &pi, 0, &dp), "vkCreateDescriptorPool");
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 1, .pSetLayouts = &l};
    VkDescriptorSet s;
    must(vkAllocateDescriptorSets(dev, &ai, &s), "vkAllocateDescriptorSets");
    VkDescriptorImageInfo images[3] = {{0, t->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}, {plain_sampler(VK_FILTER_NEAREST), 0, 0}, {plain_sampler(VK_FILTER_LINEAR), 0, 0}};
    VkDescriptorBufferInfo to = {out.b, 0, VK_WHOLE_SIZE};
    for (uint32_t i = 0; i < 6; i++) {
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = i, .descriptorCount = 1, .descriptorType = bindings[i].descriptorType,
            .pImageInfo = &images[i < 3 ? i : 0], .pTexelBufferView = &views[i == 4], .pBufferInfo = &to};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    }
    for (int round = 0; round < 2; round++) {
        begin();
        enter(&pass);
        use(cells);
        for (int i = round; i < 16; i += 2) {
            color c = {(float)((i + round) % 4) / 3.f, (float)(i / 4) / 3.f, 0.4f, 1};
            rect(i % 4 * CELL, i / 4 * CELL, i % 4 * CELL + CELL, i / 4 * CELL + CELL, c, .5f);
            cell(t, i, c);
        }
        leave();
        move(t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &s, 0, 0);
        vkCmdDispatch(cmd, W / 8, H / 8, 1);
        sync_all();
        run();
        const float *got = out.map;
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) for (int k = 0; k < 4; k++) {
            int n = x + W * y, x1 = x < W - 1 ? x + 1 : x, y1 = y < H - 1 ? y + 1 : y;
            float mean = (t->want[y][x][k] + t->want[y][x1][k] + t->want[y1][x][k] + t->want[y1][x1][k]) / 4;
            float word = k == 3 ? 1 : k ? 0 : (float)words[n & 15];
            float want[2] = {t->want[y][x][k] + (float)row[n % 37][k] / 255, mean + word + t->want[x][y][k]};
            for (int i = 0; i < 2; i++) {
                float found = got[8 * n + 4 * i + k];
                if (fabsf(found - want[i]) > 3 / 255.f) { fail("round %d: component %d of value %d at %d,%d is %g instead of %g", round, k, i, x, y, found, want[i]); return; }
            }
        }
    }
}

// Command buffers with dispatches: many without a wait, one that is submitted
// again, a secondary one, and copies to images.
enum { KC_SUBMITS, KC_AGAIN, KC_SECONDARY, KC_FILL, KC_PICTURE, KERNEL_COMMANDS };
static const char *const kernel_commands[] = {"submits", "again", "secondary", "fill", "picture"};
static void kernel_command(int way) {
    enum { N = STEP_WORDS };
    static uint32_t want[W * H];
    for (uint32_t i = 0; i < W * H; i++) want[i] = i;
    size_t words = way == KC_PICTURE ? W * H : N;
    unsigned p = kernel(STEP_KERNEL), b = storage(0, words, want);
    int groups = STEP_WORDS / 60;
    if (way == KC_SUBMITS || way == KC_AGAIN) {
        VkCommandBuffer all[40];
        for (uint32_t n = 0; n < 40; n++) {
            if (way == KC_SUBMITS || !n) {
                cmd = all[n] = command_buffer();
                VkCommandBufferBeginInfo i = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = way == KC_AGAIN ? VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT : 0};
                must(vkBeginCommandBuffer(cmd, &i), "vkBeginCommandBuffer");
                cs.open = 1;
                sync_all();
                STEP(n);
                end();
            } else all[n] = all[0];
            MODEL(way == KC_AGAIN ? 0 : n);
            VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &all[n]};
            must(vkQueueSubmit(queue, 1, &s, n == 39 ? fence : 0), "vkQueueSubmit");
        }
        await(fence);
        cs.open = 0, cmd = cmds[0];
    } else if (way == KC_SECONDARY) {
        VkCommandBuffer inner = part(), main = cmd;
        VkCommandBufferInheritanceInfo h = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
        VkCommandBufferBeginInfo i = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, .flags = VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT, .pInheritanceInfo = &h};
        must(vkBeginCommandBuffer(inner, &i), "vkBeginCommandBuffer");
        cmd = inner, cs.open = 1;
        for (uint32_t n = 0; n < 3; n++) STEP(n);
        end();
        cmd = main, cs.open = 0;
        STEP(5);
        MODEL(5);
        vkCmdExecuteCommands(cmd, 2, (VkCommandBuffer[]){inner, inner});
        for (uint32_t n = 0; n < 6; n++) MODEL(n % 3);
        STEP(6);
        MODEL(6);
    } else if (way == KC_FILL) {
        for (uint32_t n = 0; n < 4; n++) {
            STEP(n);
            MODEL(n);
            vkCmdFillBuffer(cmd, numbered(b)->b, 400 * n, 40 * n + 4, n * 0x01010101u);
            sync_all();
            for (uint32_t k = 0; k < 10 * n + 1; k++) want[100 * n + k] = n * 0x01010101u;
        }
        STEP(9);
        MODEL(9);
    } else { // the words become the texels of an image, and come back
        struct image *t = image(&formats[RGBA8], VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        STEP(3);
        for (uint32_t i = 0; i < N; i++) want[i] = want[i] * 3 + 3;
        VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
        move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdCopyBufferToImage(cmd, numbered(b)->b, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        move(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        unsigned other = storage(0, W * H, 0);
        vkCmdCopyImageToBuffer(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, numbered(other)->b, 1, &c);
        sync_all();
        STEP(4);
        expect(b, W * H, want, "the words that the image comes from");
        for (uint32_t i = 0; i < N; i++) want[i] = want[i] * 3 + 4;
        b = other;
    }
    (void)groups;
    expect(b, words, want, "the buffer at the end");
}

// Operations that the shader wants to round one by one. The sum of two products can be fused
// with the number that follows, so it has two right results.
#define STORAGE_TYPE VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
static void kernel_exact(int small) {
    enum { COUNT = 1024 };
    static float v[COUNT][4];
    unsigned seed = 7;
    for (int i = 0; i < COUNT; i++) {
        seed = seed * 1103515245 + 12345;
        float d = (float)(seed / 65536 % 8191 + 1) / (1 << 24);
        v[i][0] = 1 + 2 * d, v[i][1] = 1 - d, v[i][2] = (float)(seed / 65536 % 1000 * 1000), v[i][3] = -2;
    }
    VkDescriptorSetLayout l = set_layout(1, STORAGE_TYPE, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSet set = descriptors(l, 1, STORAGE_TYPE);
    struct buffer b = buffer(sizeof v, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, v);
    describe(set, 0, STORAGE_TYPE, &b);
    VkPipelineLayout pl = layout(l);
    VkPipeline p = small ? special_kernel(EXACT_CSS, sizeof EXACT_CSS, pl, 0) : special_kernel(EXACT_CS, sizeof EXACT_CS, pl, 0);
    begin();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, 0);
    vkCmdDispatch(cmd, COUNT / 4, 1, 1);
    sync_all();
    run();
    const float (*got)[4] = b.map;
    for (int i = 0; i < COUNT; i++) {
        volatile float product = v[i][0] * v[i][1], sum = v[i][2] + v[i][0], third = v[i][0] * 3;
        float want[3] = {product - 1, sum - v[i][2], third * 0.333333343f};
        for (int k = 0; k < 3; k++)
            if (got[i][k] != want[k]) fail("number %d of thread %d is %a, not %a", k, i, (double)got[i][k], (double)want[k]);
        if (!(fabsf(got[i][3] - (2 * v[i][0] * v[i][1] - 2)) < 1e-6f)) fail("the last number of thread %d is %a", i, (double)got[i][3]);
    }
}

static void add_compute(void) {
    add_kernels();
    add(kernel_exact, 0, "compute-exact");
    add(kernel_exact, 1, "compute-exact-small");
    for (int i = 0; i < KERNEL_DRAWS; i++) add(kernel_drawn, i, "compute-drawn-%s", kernel_draws[i]);
    add(kernel_between, 0, "compute-between");
    add(kernel_between, 1, "compute-between-elements");
    add(kernel_sets, 0, "compute-sets");
    add(kernel_sets, 1, "compute-sets-small");
    add(kernel_mixed, 0, "compute-mixed");
    add(kernel_mixed, 1, "compute-mixed-small");
    for (int i = 0; i < KERNEL_COMMANDS; i++) add(kernel_command, i, "compute-command-%s", kernel_commands[i]);
}
