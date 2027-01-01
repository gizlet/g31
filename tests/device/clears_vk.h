// Clears of all levels and layers of images in every format, a part of vkcheck.c.
static PFN_vkCmdClearDepthStencilImage vkCmdClearDepthStencilImage;
enum { CLEAR_W = 25, CLEAR_H = 22, CLEAR_LEVELS = 5, CLEAR_LAYERS = 2 };

// Whether two texels mean the same. Shared exponents have more than one form, and depths and
// half floats can be off by their last bit.
static int same_texel(int k, const uint8_t *a, const uint8_t *b) {
    uint32_t v[2] = {0};
    memcpy(&v[0], a, kind_bytes(k) < 4 ? (size_t)kind_bytes(k) : 4), memcpy(&v[1], b, kind_bytes(k) < 4 ? (size_t)kind_bytes(k) : 4);
    switch (kind_format(k)) {
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        for (int i = 0; i < 27; i += 9)
            if (ldexp(v[0] >> i & 511, (int)(v[0] >> 27)) != ldexp(v[1] >> i & 511, (int)(v[1] >> 27))) return 0;
        return 1;
    case VK_FORMAT_X8_D24_UNORM_PACK32: case VK_FORMAT_D24_UNORM_S8_UINT: v[0] &= 0xffffff, v[1] &= 0xffffff; // fall through
    case VK_FORMAT_D16_UNORM: return v[0] - v[1] + 1 < 3;
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R16G16B16A16_SFLOAT:
        for (int i = 0; i < kind_bytes(k); i += 2)
            if (abs((a[i] | a[i + 1] << 8) - (b[i] | b[i + 1] << 8)) > 1) return 0;
        return 1;
    default: return !memcmp(a, b, (size_t)kind_bytes(k));
    }
}
static void clear_range(struct shown *t, int k, int n, uint32_t count, const VkImageSubresourceRange *ranges) {
    if (k < TEXEL_DEPTHS) {
        VkClearColorValue v = kind_value(k, n);
        vkCmdClearColorImage(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, count, ranges);
    } else {
        VkClearDepthStencilValue v = {kind_value(k, n).float32[0], 0x5a};
        vkCmdClearDepthStencilImage(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &v, count, ranges);
    }
    sync_all();
}
static void clear_levels(int arg) {
    int k = arg % TEXEL_KINDS, drawn = arg / TEXEL_KINDS, depth = k >= TEXEL_DEPTHS, bytes = kind_bytes(k);
    NEED(vkCmdClearDepthStencilImage)
    if (drawn && !(kind_features(k) & (depth ? VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT))) skip("%s is no target", kind_name(k));
    VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (!drawn ? 0 : depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    struct shown t = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, (VkExtent3D){CLEAR_W, CLEAR_H, 1}, CLEAR_LAYERS, CLEAR_LEVELS, usage);
    struct buffer b = buffer((VkDeviceSize)(2 * CLEAR_LAYERS * CLEAR_W * CLEAR_H * bytes + 1024), VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    const VkImageSubresourceRange all = {t.all, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}, some = {t.all, 1, 3, 1, 1}, two[2] = {{t.all, 4, 1, 0, 2}, {t.all, 0, 1, 1, 1}};
    begin();
    turn_image(&t, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    clear_range(&t, k, 77, 1, &all);
    clear_range(&t, k, 1234, 1, &some);
    clear_range(&t, k, 501, 2, two);
    turn_image(&t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy copies[CLEAR_LEVELS * CLEAR_LAYERS];
    VkDeviceSize at = 0;
    for (int i = 0; i < CLEAR_LEVELS * CLEAR_LAYERS; i++) {
        uint32_t level = (uint32_t)i % CLEAR_LEVELS, w = CLEAR_W >> level, h = CLEAR_H >> level;
        copies[i] = (VkBufferImageCopy){.bufferOffset = at, .imageSubresource = {t.aspect, level, (uint32_t)i / CLEAR_LEVELS, 1}, .imageExtent = {w, h, 1}};
        at = (at + w * h * (uint32_t)bytes + 15) & ~(VkDeviceSize)15;
    }
    vkCmdCopyImageToBuffer(cmd, t.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.b, CLEAR_LEVELS * CLEAR_LAYERS, copies);
    sync_all();
    run();
    for (int i = 0; i < CLEAR_LEVELS * CLEAR_LAYERS; i++) {
        int level = i % CLEAR_LEVELS, layer = i / CLEAR_LEVELS, n = level == 4 || (!level && layer) ? 501 : level && layer ? 1234 : 77;
        const uint8_t *got = (uint8_t *)b.map + copies[i].bufferOffset;
        uint8_t want[16] = {0};
        color c;
        kind_texel(k, want, n, c);
        for (uint32_t j = 0; j < copies[i].imageExtent.width * copies[i].imageExtent.height; j++, got += bytes)
            if (!same_texel(k, got, want))
                fail("level %d of layer %d, texel %u has the bytes %02x %02x %02x %02x, not %02x %02x %02x %02x", level, layer, j, got[0], bytes > 1 ? got[1] : 0, bytes > 2 ? got[2] : 0, bytes > 2 ? got[3] : 0, want[0], want[1], want[2], want[3]);
    }
}

// Two images in one allocation. The second one is only cleared, always after a pass that has
// drawn in the other format.
static void clear_beside(int arg) {
    static const color tints[] = {{0.2f, 0.6f, 0.4f, 1}, {0.8f, 0.2f, 0.6f, 1}, {0, 1, 1, 0}};
    share_memory(8 << 20);
    struct image *drawn = target(&formats[arg]), *cleared = target(&formats[RGBA8]);
    struct pass draws = make_pass(drawn, 0, 0, 0), clears = make_pass(cleared, 0, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline draw = build(&p, &draws);
    for (int round = 0; round < 3; round++) {
        begin();
        for (int i = 0; i < 2; i++) {
            enter_with(&draws, tints[(round + i) % 3], 1, 0);
            use(draw);
            rect(7, 9, 41, 50, tints[(round + i + 1) % 3], 0.5f), fill(drawn, 7, 9, 41, 50, tints[(round + i + 1) % 3]);
            leave();
            enter_with(&clears, tints[(round + i + 2) % 3], 1, 0);
            leave();
        }
        run();
        compare(cleared, "the image that is only cleared");
        compare(drawn, "the other image");
    }
}

static void add_clears(void) {
    for (int i = 0; i < FORMATS; i++) add(clear_beside, i, "clear-beside-%s", formats[i].name);
    for (int i = 0; i < 2 * TEXEL_KINDS; i++) add(clear_levels, i, "clear-levels-%s%s", kind_name(i % TEXEL_KINDS), i < TEXEL_KINDS ? "" : "-drawn");
}
