// Copies between buffers and images with offsets, pitches and places of all kinds, also of
// images that passes draw to and with memory that the CPU reads through its caches. They come
// from random numbers, and a model on the CPU has the same bytes. A part of vkcheck.c.
static PFN_vkFlushMappedMemoryRanges vkFlushMappedMemoryRanges;
static PFN_vkInvalidateMappedMemoryRanges vkInvalidateMappedMemoryRanges;

enum { GRID_DRAWN = 1, GRID_VOLUME = 2, GRID_DEPTH = 4, GRID_STENCIL = 8 };
static const struct grid { const char *name; VkFormat f; int bytes, w, h, how; } grids[] = { // with the size of a block
    {"r8", VK_FORMAT_R8_UNORM, 1, 1, 1, 0},
    {"rg8", VK_FORMAT_R8G8_UNORM, 2, 1, 1, 0},
    {"rgba8", VK_FORMAT_R8G8B8A8_UNORM, 4, 1, 1, GRID_DRAWN},
    {"bgra8", VK_FORMAT_B8G8R8A8_UNORM, 4, 1, 1, GRID_DRAWN},
    {"rgb565", VK_FORMAT_R5G6B5_UNORM_PACK16, 2, 1, 1, GRID_DRAWN},
    {"rgba16f", VK_FORMAT_R16G16B16A16_SFLOAT, 8, 1, 1, GRID_DRAWN},
    {"rgba32ui", VK_FORMAT_R32G32B32A32_UINT, 16, 1, 1, 0},
    {"volume", VK_FORMAT_R8G8B8A8_UNORM, 4, 1, 1, GRID_VOLUME},
    {"etc2", VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, 8, 4, 4, 0},
    {"astc8x5", VK_FORMAT_ASTC_8x5_UNORM_BLOCK, 16, 8, 5, 0},
    {"d16", VK_FORMAT_D16_UNORM, 2, 1, 1, GRID_DRAWN | GRID_DEPTH},
    {"d32f", VK_FORMAT_D32_SFLOAT, 4, 1, 1, GRID_DRAWN | GRID_DEPTH},
    {"d24s8", VK_FORMAT_D24_UNORM_S8_UINT, 4, 1, 1, GRID_DRAWN | GRID_DEPTH | GRID_STENCIL},
};
enum { GRIDS = sizeof grids / sizeof *grids, GRID_TRAYS = 2, GRID_BYTES = 1 << 19, GRID_ROUNDS = 6, GRID_STEPS = 8, UNKNOWN = 256 };

// The image with its bytes, and the buffers with theirs.
static struct {
    const struct grid *g;
    struct image t;
    int levels, layers, d;
    uint16_t *bytes[3];
} sheet;
static struct tray { struct buffer b; uint16_t *want; int cached; } trays[GRID_TRAYS];

static int level_size(int size, int level) { return size >> level ? size >> level : 1; }
static int blocks_wide(int level) { return (level_size(sheet.t.w, level) + sheet.g->w - 1) / sheet.g->w; }
static int blocks_high(int level) { return (level_size(sheet.t.h, level) + sheet.g->h - 1) / sheet.g->h; }
static int slices(int level) { return sheet.g->how & GRID_VOLUME ? level_size(sheet.d, level) : sheet.layers; }
static uint16_t *sheet_block(int level, int x, int y, int z) {
    return sheet.bytes[level] + (((size_t)z * blocks_high(level) + y) * blocks_wide(level) + x) * sheet.g->bytes;
}
// Four bytes that are good for all formats. Passes may change those of halves that are no numbers.
static uint32_t some_word(void) {
    if (sheet.g->f == VK_FORMAT_D32_SFLOAT) return bits_of(roll(1025) / 1024.f);
    uint32_t word = (uint32_t)roll(1 << 16) << 16 | (uint32_t)roll(1 << 16);
    return sheet.g->f == VK_FORMAT_R16G16B16A16_SFLOAT ? word & 0xbfffbfff : word;
}

static void make_sheet(const struct grid *g, int drawn) {
    VkFormatProperties can_do;
    vkGetPhysicalDeviceFormatProperties(gpu, g->f, &can_do);
    if (!(can_do.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("no images in %s", g->name);
    int volume = g->how & GRID_VOLUME, large = g->bytes < 8 || g->w > 1;
    static struct format f;
    f = (struct format){g->name, g->f, 4, 0, 0, g->bytes};
    sheet.g = g, sheet.levels = drawn ? 1 : 3, sheet.layers = drawn || volume ? 1 : 3, sheet.d = volume ? 7 : 1;
    struct image *t = &sheet.t;
    t->f = &f, t->w = drawn ? 150 : volume ? 37 : large ? 93 : 47, t->h = drawn ? 83 : volume ? 29 : large ? 61 : 33, t->samples = 1;
    t->aspect = g->how & GRID_DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT | (g->how & GRID_STENCIL ? VK_IMAGE_ASPECT_STENCIL_BIT : 0) : VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (drawn) usage |= g->how & GRID_DEPTH ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = volume ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D, .format = g->f,
        .extent = {(uint32_t)t->w, (uint32_t)t->h, (uint32_t)sheet.d}, .mipLevels = (uint32_t)sheet.levels, .arrayLayers = (uint32_t)sheet.layers, .samples = 1,
        .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    must(vkCreateImage(dev, &c, 0, &t->i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, t->i, &q);
    t->m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &t->m_at);
    must(vkBindImageMemory(dev, t->i, t->m, t->m_at), "vkBindImageMemory");
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = g->f, .subresourceRange = {t->aspect, 0, 1, 0, 1}};
    if (drawn) must(vkCreateImageView(dev, &v, 0, &t->v), "vkCreateImageView");
    for (int l = 0; l < sheet.levels; l++) sheet.bytes[l] = malloc(sizeof(uint16_t) * (size_t)(slices(l) * blocks_high(l) * blocks_wide(l) * g->bytes));
}
static void sheet_is(VkImageLayout to) {
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = sheet.t.at, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = sheet.t.i,
        .subresourceRange = {sheet.t.aspect, 0, (uint32_t)sheet.levels, 0, (uint32_t)sheet.layers}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
    sheet.t.at = to;
}

// Memory that the CPU reads through its caches.
static struct buffer cached_buffer(VkDeviceSize size, VkBufferUsageFlags usage) {
    enum { SEEN = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT };
    struct buffer r = {.size = size};
    VkBufferCreateInfo i = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage};
    must(vkCreateBuffer(dev, &i, 0, &r.b), "vkCreateBuffer");
    VkMemoryRequirements q;
    vkGetBufferMemoryRequirements(dev, r.b, &q);
    uint32_t type = ~0u;
    for (uint32_t n = memory.memoryTypeCount; n--;) {
        VkMemoryPropertyFlags flags = memory.memoryTypes[n].propertyFlags;
        if (!(q.memoryTypeBits >> n & 1) || (flags & SEEN) != SEEN) continue;
        if (type == ~0u || !(flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) type = n;
    }
    if (type == ~0u) skip("no memory that the CPU reads through its caches");
    r.m = allocate(q.size, type);
    must(vkBindBufferMemory(dev, r.b, r.m, 0), "vkBindBufferMemory");
    must(vkMapMemory(dev, r.m, 0, VK_WHOLE_SIZE, 0, &r.map), "vkMapMemory");
    return r;
}
// What the CPU has written is for the GPU, or the other way round.
static void agree(struct tray *t, size_t from, size_t to, int read) {
    size_t grain = about.limits.nonCoherentAtomSize;
    if (!t->cached) return;
    from = from / grain * grain, to = (to + grain - 1) / grain * grain;
    VkMappedMemoryRange r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = t->b.m, .offset = from, .size = to >= GRID_BYTES ? VK_WHOLE_SIZE : to - from};
    must((read ? vkInvalidateMappedMemoryRanges : vkFlushMappedMemoryRanges)(dev, 1, &r), read ? "vkInvalidateMappedMemoryRanges" : "vkFlushMappedMemoryRanges");
}
static void new_words(struct tray *t, size_t from, size_t words) {
    for (size_t i = 0; i < words; i++) {
        uint32_t word = some_word();
        memcpy((uint8_t *)t->b.map + from + 4 * i, &word, 4);
        for (int k = 0; k < 4; k++) t->want[from + 4 * i + k] = word >> 8 * k & 255;
    }
    agree(t, from, from + 4 * words, 0);
}

// A part of the image in blocks, and its place in a buffer.
struct part { int level, x, y, z, w, h, d, row, rows, stencil, bytes, named; size_t at; };
static int some_part(struct part *p, int level, int z, int d, int stencil, size_t from, size_t room) {
    int wide = blocks_wide(level), high = blocks_high(level), all = !roll(3);
    *p = (struct part){.level = level, .z = z, .d = d, .stencil = stencil, .bytes = stencil ? 1 : sheet.g->bytes};
    p->x = all || roll(3) ? 0 : roll(wide), p->y = all || roll(3) ? 0 : roll(high);
    p->w = all || roll(3) ? wide - p->x : 1 + roll(wide - p->x), p->h = all || roll(3) ? high - p->y : 1 + roll(high - p->y);
    p->row = p->w + (roll(2) ? 0 : roll(40)), p->rows = p->h + (roll(2) ? 0 : roll(4));
    if (!roll(4)) p->row = (p->row * p->bytes + 63) / 64 * 64 / p->bytes; // the pitches of many renderers
    p->named = roll(2) || p->row != p->w || p->rows != p->h;
    size_t step = sheet.g->how & GRID_DEPTH && p->bytes < 4 ? 4 : (size_t)p->bytes, used = ((size_t)((d - 1) * p->rows + p->h - 1) * p->row + p->w) * p->bytes;
    if (used > room) return 0;
    p->at = from + roll((int)((room - used) / step) + 1) * step;
    if (!roll(3) && p->at / 64 * 64 >= from) p->at = p->at / 64 * 64;
    return 1;
}
static VkBufferImageCopy region_of(const struct part *p) {
    const struct grid *g = sheet.g;
    int w = level_size(sheet.t.w, p->level) - p->x * g->w, h = level_size(sheet.t.h, p->level) - p->y * g->h, volume = g->how & GRID_VOLUME;
    VkImageAspectFlags aspect = p->stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : g->how & GRID_DEPTH ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    return (VkBufferImageCopy){.bufferOffset = p->at, .bufferRowLength = p->named ? (uint32_t)(p->row * g->w) : 0, .bufferImageHeight = p->named ? (uint32_t)(p->rows * g->h) : 0,
        .imageSubresource = {aspect, (uint32_t)p->level, volume ? 0 : (uint32_t)p->z, volume ? 1 : (uint32_t)p->d},
        .imageOffset = {p->x * g->w, p->y * g->h, volume ? p->z : 0},
        .imageExtent = {(uint32_t)(p->w * g->w < w ? p->w * g->w : w), (uint32_t)(p->h * g->h < h ? p->h * g->h : h), volume ? (uint32_t)p->d : 1}};
}
// The same copy of the model. The depths of D24S8 have a fourth byte without a meaning.
static void model_part(const struct part *p, uint16_t *tray, int up) {
    int kept = sheet.g->how & GRID_STENCIL && !p->stencil ? 3 : p->bytes;
    for (int z = 0; z < p->d; z++)
        for (int y = 0; y < p->h; y++)
            for (int x = 0; x < p->w; x++) {
                uint16_t *a = sheet_block(p->level, p->x + x, p->y + y, p->z + z) + 3 * p->stencil;
                uint16_t *b = tray + p->at + ((size_t)(z * p->rows + y) * p->row + x) * p->bytes;
                memcpy(up ? a : b, up ? b : a, kept * sizeof *a);
                for (int i = kept; !up && i < p->bytes; i++) b[i] = UNKNOWN;
            }
}
static void copy_some(void) {
    enum { MOST = 3 };
    struct tray *t = &trays[roll(GRID_TRAYS)];
    struct part parts[MOST];
    VkBufferImageCopy c[MOST];
    int n = 0, up = roll(2), level = roll(sheet.levels), deep = slices(level), several = deep > 1 && roll(2);
    if (several) { // one for each of some layers, in parts of the buffer of their own
        int many = deep < MOST ? deep : MOST;
        for (int i = 0; i < many; i++)
            n += some_part(&parts[n], level, i, 1, 0, (size_t)i * (GRID_BYTES / MOST / 16 * 16), GRID_BYTES / MOST / 16 * 16);
    } else {
        int z = roll(deep);
        n = some_part(&parts[0], level, z, 1 + roll(deep - z), sheet.g->how & GRID_STENCIL && roll(2), 0, GRID_BYTES);
    }
    if (!n) return;
    for (int i = 0; i < n; i++) c[i] = region_of(&parts[i]), model_part(&parts[i], t->want, up);
    sheet_is(!roll(3) ? VK_IMAGE_LAYOUT_GENERAL : up ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    if (up) vkCmdCopyBufferToImage(cmd, t->b.b, sheet.t.i, sheet.t.at, (uint32_t)n, c);
    else vkCmdCopyImageToBuffer(cmd, sheet.t.i, sheet.t.at, t->b.b, (uint32_t)n, c);
    sync_all();
}

// A pass that keeps the image and changes some rectangles of it.
static void draw_some(struct pass *pass) {
    const struct grid *g = sheet.g;
    sheet_is(g->how & GRID_DEPTH ? pass->z_at : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    enter(pass);
    for (int i = roll(4); i >= 0; i--) {
        int x = roll(sheet.t.w), y = roll(sheet.t.h), w = 1 + roll(sheet.t.w - x), h = 1 + roll(sheet.t.h - y), n = roll(256), m = roll(256), first = 0, last = g->bytes;
        uint8_t texel[16] = {0};
        uint16_t shorts[4] = {0};
        VkClearAttachment a = {.aspectMask = sheet.t.aspect};
        float *c = a.clearValue.color.float32;
        switch (g->f) {
        case VK_FORMAT_R5G6B5_UNORM_PACK16:
            c[0] = (n & 31) / 31.f, c[1] = (m & 63) / 63.f, c[2] = (n >> 3) / 31.f;
            shorts[0] = (uint16_t)((n & 31) << 11 | (m & 63) << 5 | n >> 3);
            memcpy(texel, shorts, 2);
            break;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
            for (int k = 0; k < 4; k++) c[k] = (float[]){0, 0.5f, 1, -2}[n >> 2 * k & 3], shorts[k] = (uint16_t[]){0, 0x3800, 0x3c00, 0xc000}[n >> 2 * k & 3];
            memcpy(texel, shorts, 8);
            break;
        case VK_FORMAT_D16_UNORM:
            shorts[0] = (uint16_t)(n << 8 | m), a.clearValue.depthStencil.depth = shorts[0] / 65535.f;
            memcpy(texel, shorts, 2);
            break;
        case VK_FORMAT_D32_SFLOAT:
            a.clearValue.depthStencil.depth = n / 256.f;
            memcpy(texel, &a.clearValue.depthStencil.depth, 4);
            break;
        case VK_FORMAT_D24_UNORM_S8_UINT:
            a.clearValue.depthStencil = (VkClearDepthStencilValue){(float)(n & 1), (uint32_t)m};
            memset(texel, n & 1 ? 255 : 0, 3), texel[3] = (uint8_t)m;
            if (roll(2)) a.aspectMask = roll(2) ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_STENCIL_BIT;
            if (a.aspectMask == VK_IMAGE_ASPECT_DEPTH_BIT) last = 3;
            if (a.aspectMask == VK_IMAGE_ASPECT_STENCIL_BIT) first = 3;
            break;
        default:
            for (int k = 0; k < 4; k++) texel[g->f == VK_FORMAT_B8G8R8A8_UNORM && k < 3 ? 2 - k : k] = (uint8_t)(n * (k + 1) + m), c[k] = (uint8_t)(n * (k + 1) + m) / 255.f;
        }
        VkClearRect r = {{{x, y}, {(uint32_t)w, (uint32_t)h}}, 0, 1};
        vkCmdClearAttachments(cmd, 1, &a, 1, &r);
        for (int j = 0; j < w * h; j++)
            for (int k = first; k < last; k++) sheet_block(0, x + j % w, y + j / w, 0)[k] = texel[k];
    }
    leave();
}

static void same_trays(const char *when) {
    static uint8_t got[GRID_BYTES];
    for (int n = 0; n < GRID_TRAYS; n++) {
        struct tray *t = &trays[n];
        if (roll(2)) agree(t, 0, GRID_BYTES, 1);
        else
            for (size_t at = 0, next; at < GRID_BYTES; at = next) { // in pieces
                next = at + (1 + (size_t)roll(300)) * 256;
                agree(t, at, next, 1);
            }
        memcpy(got, t->b.map, GRID_BYTES);
        for (size_t i = 0; i < GRID_BYTES; i++)
            if (t->want[i] < UNKNOWN && got[i] != t->want[i]) {
                fail("byte %zu of buffer %d is %d instead of %d %s", i, n, got[i], t->want[i], when);
                return;
            }
    }
}
// The whole image in both directions. It starts with the bytes of a buffer.
static void whole_sheet(int up) {
    struct tray *t = &trays[0];
    for (int stencil = 0; stencil <= !!(sheet.g->how & GRID_STENCIL); stencil++)
        for (int l = 0; l < sheet.levels; l++)
            for (int z = 0; z < slices(l); z++) {
                begin();
                sheet_is(up ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
                struct part p = {.level = l, .z = z, .w = blocks_wide(l), .h = blocks_high(l), .d = 1, .row = blocks_wide(l), .rows = blocks_high(l), .stencil = stencil, .bytes = stencil ? 1 : sheet.g->bytes};
                VkBufferImageCopy c = region_of(&p);
                model_part(&p, t->want, up);
                if (up) vkCmdCopyBufferToImage(cmd, t->b.b, sheet.t.i, sheet.t.at, 1, &c);
                else vkCmdCopyImageToBuffer(cmd, sheet.t.i, sheet.t.at, t->b.b, 1, &c);
                sync_all();
                run();
                if (!up) same_trays("with the whole image");
            }
}
static void copied_parts(int arg) {
    int way = arg / GRIDS, drawn = way == 1;
    NEED(vkFlushMappedMemoryRanges)
    NEED(vkInvalidateMappedMemoryRanges)
    rolled = (uint32_t)arg * 7919 + 13;
    make_sheet(&grids[arg % GRIDS], drawn);
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    for (int i = 0; i < GRID_TRAYS; i++) {
        trays[i] = (struct tray){way == 2 ? cached_buffer(GRID_BYTES, usage) : buffer(GRID_BYTES, usage, 0), malloc(GRID_BYTES * sizeof(uint16_t)), way == 2};
        new_words(&trays[i], 0, GRID_BYTES / 4);
    }
    struct pass pass = {0};
    if (drawn) pass = sheet.g->how & GRID_DEPTH ? make_pass(0, 0, &sheet.t, 1) : make_pass(&sheet.t, 0, 0, 1);
    whole_sheet(1);
    for (int round = 0; round < GRID_ROUNDS; round++) {
        begin();
        for (int i = 0; i < GRID_STEPS; i++)
            if (drawn && roll(2)) draw_some(&pass);
            else copy_some();
        run();
        same_trays("after some copies");
        for (int i = roll(3); i >= 0; i--) { // the CPU writes as well
            size_t at = 4 * (size_t)roll(GRID_BYTES / 4);
            new_words(&trays[roll(GRID_TRAYS)], at, 1 + (size_t)roll((int)((GRID_BYTES - at) / 4)));
        }
    }
    whole_sheet(0);
}

static void add_copies(void) {
    static const char *const ways[] = {"", "-drawn", "-cached"};
    for (int i = 0; i < 3 * GRIDS; i++)
        if (i / GRIDS != 1 || grids[i % GRIDS].how & GRID_DRAWN) add(copied_parts, i, "copy-parts-%s%s", grids[i % GRIDS].name, ways[i / GRIDS]);
}
