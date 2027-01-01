// Images of every format and shape that shaders sample and blits read, a part of vkcheck.c.
static const struct small { const char *name; VkFormat f; int bytes; } smalls[] = { // beside those of buffers
    {"rgb565", VK_FORMAT_R5G6B5_UNORM_PACK16, 2}, {"rgba4", VK_FORMAT_R4G4B4A4_UNORM_PACK16, 2}, {"bgra4", VK_FORMAT_B4G4R4A4_UNORM_PACK16, 2},
    {"a1rgb5", VK_FORMAT_A1R5G5B5_UNORM_PACK16, 2}, {"rgb9e5", VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 4}, {"rgba8srgb", VK_FORMAT_R8G8B8A8_SRGB, 4},
    {"bgra8srgb", VK_FORMAT_B8G8R8A8_SRGB, 4}, {"abgr8srgb", VK_FORMAT_A8B8G8R8_SRGB_PACK32, 4}, {"d16", VK_FORMAT_D16_UNORM, 2},
    {"x8d24", VK_FORMAT_X8_D24_UNORM_PACK32, 4}, {"d32f", VK_FORMAT_D32_SFLOAT, 4}, {"d24s8", VK_FORMAT_D24_UNORM_S8_UINT, 4},
};
enum { SMALLS = sizeof smalls / sizeof *smalls, TEXEL_KINDS = ROWS + SMALLS, TEXEL_DEPTHS = ROWS + 8 };
static const char *kind_name(int k) { return k < ROWS ? rows[k].name : smalls[k - ROWS].name; }
static VkFormat kind_format(int k) { return k < ROWS ? rows[k].f : smalls[k - ROWS].f; }
static int kind_bytes(int k) { return k < ROWS ? row_bytes(&rows[k]) : smalls[k - ROWS].bytes; }
static float from_srgb(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }

// Texel n of a format, and the color that shaders find there.
static void kind_texel(int k, void *p, int n, color c) {
    if (k < ROWS) {
        put_texel(&rows[k], p, n, c);
        return;
    }
    const float v[4] = {n % 64 / 63.f, n / 64 % 64 / 63.f, n * 7 % 64 / 63.f, n * 5 % 64 / 63.f};
    static const struct { int most[4], at[4]; } packed[4] = {
        {{31, 63, 31, 0}, {11, 5, 0, 0}}, {{15, 15, 15, 15}, {12, 8, 4, 0}}, {{15, 15, 15, 15}, {4, 8, 12, 0}}, {{31, 31, 31, 1}, {10, 5, 0, 15}}};
    VkFormat f = kind_format(k);
    uint32_t w = 0;
    uint8_t *b = p;
    memcpy(c, (color){0, 0, 0, 1}, sizeof(color));
    switch (f) {
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        w = 15u << 27;
        for (int i = 0; i < 3; i++) {
            uint32_t bits = lrintf(v[i] * 511);
            w |= bits << 9 * i, c[i] = bits / 512.f;
        }
        break;
    case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_SRGB: case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        for (int i = 0; i < 4; i++) {
            uint8_t bits = (uint8_t)lrintf(v[i] * 255);
            b[f == VK_FORMAT_B8G8R8A8_SRGB && i < 3 ? 2 - i : i] = bits, c[i] = i < 3 ? from_srgb(bits / 255.f) : bits / 255.f;
        }
        return;
    case VK_FORMAT_D16_UNORM: w = lrintf(v[0] * 65535), c[0] = v[0]; break;
    case VK_FORMAT_D32_SFLOAT: memcpy(p, v, 4), c[0] = v[0]; return;
    case VK_FORMAT_X8_D24_UNORM_PACK32: case VK_FORMAT_D24_UNORM_S8_UINT: w = (uint32_t)lrint(v[0] * 16777215.0) | 0x5a000000, c[0] = v[0]; break;
    default:
        for (int i = 0; i < 4; i++) {
            int most = packed[k - ROWS].most[i];
            if (!most) continue;
            uint32_t bits = lrintf(v[i] * most);
            w |= bits << packed[k - ROWS].at[i], c[i] = bits / (float)most;
        }
    }
    memcpy(p, &w, kind_bytes(k));
}

struct shown { VkImage i; VkImageView v; VkImageAspectFlags all, aspect; int layers, levels; };
static struct shown show_image(int k, VkImageType type, VkImageViewType view, VkExtent3D size, int layers, int levels, VkImageUsageFlags usage) {
    VkFormat f = kind_format(k);
    struct shown r = {.layers = layers, .levels = levels, .aspect = k < TEXEL_DEPTHS ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT};
    r.all = r.aspect | (f == VK_FORMAT_D24_UNORM_S8_UINT ? VK_IMAGE_ASPECT_STENCIL_BIT : 0);
    VkImageCreateFlags flags = view == VK_IMAGE_VIEW_TYPE_CUBE ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0;
    VkImageFormatProperties limits;
    if (vkGetPhysicalDeviceImageFormatProperties(gpu, f, type, VK_IMAGE_TILING_OPTIMAL, usage, flags, &limits)) skip("%s has no images for this", kind_name(k));
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = flags, .imageType = type, .format = f, .extent = size, .mipLevels = (uint32_t)levels,
        .arrayLayers = (uint32_t)layers, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    must(vkCreateImage(dev, &c, 0, &r.i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, r.i, &q);
    VkDeviceSize at;
    VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &at);
    must(vkBindImageMemory(dev, r.i, m, at), "vkBindImageMemory");
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = r.i, .viewType = view, .format = f, .subresourceRange = {r.aspect, 0, (uint32_t)levels, 0, (uint32_t)layers}};
    if (usage & VK_IMAGE_USAGE_SAMPLED_BIT) must(vkCreateImageView(dev, &v, 0, &r.v), "vkCreateImageView");
    return r;
}
static void turn_image(struct shown *t, VkImageLayout from, VkImageLayout to) {
    VkImageMemoryBarrier b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT, .oldLayout = from, .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = t->i,
        .subresourceRange = {t->all, 0, (uint32_t)t->levels, 0, (uint32_t)t->layers}};
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, 0, 0, 0, 1, &b);
}
// Texels n, n + 1 ... of a picture with W columns.
static void load_image(struct shown *t, int k, struct buffer *b, int n) {
    for (int i = 0; i < W * H; i++) {
        color c;
        kind_texel(k, (uint8_t *)b->map + i * kind_bytes(k), i + n, c);
    }
    VkBufferImageCopy r = {.imageSubresource = {t->aspect, 0, 0, 1}, .imageExtent = {W, H, 1}};
    vkCmdCopyBufferToImage(cmd, b->b, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
}
static VkFormatFeatureFlags kind_features(int k) {
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(gpu, kind_format(k), &p);
    return p.optimalTilingFeatures;
}

// A pass that shows images with a shader of its own, which has one binding for each.
struct gallery { struct pass pass; VkPipeline p; VkPipelineLayout l; VkDescriptorSet set; struct buffer vb; };
static struct gallery gallery(struct image *t, struct pipe p, int count, const struct shown *images) {
    struct gallery g = {.pass = make_pass(t, 0, 0, 0), .vb = buffer(sizeof corners, VERTICES, corners)};
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout l = set_layout(count, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    g.set = descriptors(l, count, type);
    VkSampler s = part_sampler(VK_FILTER_NEAREST);
    for (int i = 0; i < count; i++) {
        VkDescriptorImageInfo ii = {s, images[i].v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = g.set, .dstBinding = (uint32_t)i, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    }
    part_place(&p, l);
    g.p = build(&p, &g.pass), g.l = p.layout;
    return g;
}
static void visit(struct gallery *g) {
    enter(&g->pass);
    whole_target(g->p, g->l, g->set, &g->vb);
    leave();
}

static void image_kinds(int k) {
    if (!(kind_features(k) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s is not sampled", kind_name(k));
    struct image *t = target(&formats[RGBA8]);
    struct shown from = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct buffer b = buffer((VkDeviceSize)(W * H * kind_bytes(k)), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    struct pipe floats = PIPE(PLACE_VS, TEXELS_FS), ints = PIPE(PLACE_VS, TEXELS_INT_FS), uints = PIPE(PLACE_VS, TEXELS_UINT_FS);
    int numbers = k < ROWS ? rows[k].kind : UNORM;
    struct gallery g = gallery(t, numbers == UINTS ? uints : numbers == SINTS ? ints : floats, 1, &from);
    for (int round = 0; round < 2; round++) { // the texels change once
        VkImageLayout last = round ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
        begin();
        turn_image(&from, last, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        load_image(&from, k, &b, round * 1000);
        turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        visit(&g);
        run();
        for (int i = 0; i < W * H; i++) {
            uint8_t texel[16];
            kind_texel(k, texel, i + round * 1000, t->want[i / W][i % W]);
        }
        compare(t, round ? "other texels" : "the texels of the image");
    }
}

// Five images with layers, levels and slices. The shader has the same places for their texels.
enum { SHAPES = 5 };
static const struct shape { VkImageType type; VkImageViewType view; VkExtent3D size; int layers, levels; } shapes[SHAPES] = {
    {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D, {64, 1, 1}, 1, 3}, {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D_ARRAY, {64, 1, 1}, 6, 2},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, {16, 12, 1}, 4, 2}, {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, {16, 16, 1}, 6, 2},
    {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, {16, 12, 8}, 1, 3},
};
static int shape_texel(int shape, int level, int layer, int x, int y) { return shape * 7919 + level * 1543 + layer * 389 + y * 67 + x * 3; }
static const int shape_rows[] = {ROW_RGBA8, 0, 5, 17, 19, 24, 33, 39, 42};
enum { SHAPE_ROWS = sizeof shape_rows / sizeof *shape_rows };
static void image_shapes(int which) {
    int k = shape_rows[which], bytes = kind_bytes(k);
    if (!(kind_features(k) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s is not sampled", kind_name(k));
    struct image *t = target(&formats[RGBA8]);
    struct shown images[SHAPES];
    struct buffer b = buffer(131072, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    VkBufferImageCopy copies[SHAPES][16];
    int counts[SHAPES] = {0};
    VkDeviceSize at = 0;
    for (int i = 0; i < SHAPES; i++) {
        const struct shape *s = &shapes[i];
        images[i] = show_image(k, s->type, s->view, s->size, s->layers, s->levels, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        for (int level = 0; level < s->levels; level++)
            for (int layer = 0; layer < s->layers; layer++) {
                int w = (int)s->size.width >> level, h = (int)s->size.height >> level, d = (int)s->size.depth >> level;
                w += !w, h += !h, d += !d;
                copies[i][counts[i]++] = (VkBufferImageCopy){.bufferOffset = at, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, (uint32_t)level, (uint32_t)layer, 1},
                    .imageExtent = {(uint32_t)w, (uint32_t)h, (uint32_t)d}};
                for (int z = 0; z < d; z++)
                    for (int y = 0; y < h; y++)
                        for (int x = 0; x < w; x++, at += (VkDeviceSize)bytes) {
                            color c;
                            kind_texel(k, (uint8_t *)b.map + at, shape_texel(i, level, layer + z, x, y), c);
                        }
                at = (at + 15) & ~(VkDeviceSize)15;
            }
    }
    struct pipe p = PIPE(PLACE_VS, SHAPES_FS);
    struct gallery g = gallery(t, p, SHAPES, images);
    begin();
    for (int i = 0; i < SHAPES; i++) {
        turn_image(&images[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdCopyBufferToImage(cmd, b.b, images[i].i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, (uint32_t)counts[i], copies[i]);
        turn_image(&images[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    }
    visit(&g);
    run();
    for (int py = 0; py < H; py++)
        for (int px = 0; px < W; px++) {
            int y = py % 12, part = px / 16, x = px % 16, side = px / 10, level = part % 3, l = side % 2;
            const int places[SHAPES][4] = {{y / 4, 0, px >> y / 4, 0}, {y / 6, y % 6, px >> y / 6, 0}, {part % 2, part, x >> part % 2, y >> part % 2},
                                           {l, side, px % 10 >> l, y >> l}, {level, (2 * part + 1) >> level, x >> level, y >> level}};
            float *c = t->want[py][px];
            uint8_t texel[16];
            if (py / 12 >= SHAPES || (py / 12 == 3 && side > 5)) memcpy(c, (color){0, 0, 0, 1}, sizeof(color));
            else {
                const int *to = places[py / 12];
                kind_texel(k, texel, shape_texel(py / 12, to[0], to[1], to[2], to[3]), c);
            }
        }
    compare(t, "images of five shapes");
}

// A blit from each format that is no depth and has no whole numbers.
static void blitted(int k) {
    if (!(kind_features(k) & VK_FORMAT_FEATURE_BLIT_SRC_BIT)) skip("%s is not blitted", kind_name(k));
    if (k < ROWS && (rows[k].kind == UINTS || rows[k].kind == SINTS)) skip("no target for whole numbers");
    struct image *t = target(&formats[RGBA8]);
    struct shown from = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct buffer b = buffer((VkDeviceSize)(W * H * kind_bytes(k)), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    for (int scale = 1; scale <= 2; scale++) {
        begin();
        turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        load_image(&from, k, &b, scale * 500);
        turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageBlit r = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0, 0, 0}, {W / scale, H / scale, 1}},
            .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {W, H, 1}}};
        vkCmdBlitImage(cmd, from.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r, VK_FILTER_NEAREST);
        sync_all();
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                uint8_t texel[16];
                kind_texel(k, texel, y / scale * W + x / scale + scale * 500, t->want[y][x]);
            }
        compare(t, scale > 1 ? "twice as large" : "of the same size");
    }
}

// Depths and stencils that come from buffers one after the other, into rows and into compressed planes.
static void packed_uploads(int compressed) {
    enum { D24S8 = TEXEL_KINDS - 1 };
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | (compressed ? 0 : VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    struct image *t = target(&formats[RGBA8]);
    struct shown from = show_image(D24S8, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, usage);
    struct buffer b = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), s = buffer(W * H, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), other = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    struct buffer depths = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0), stencils = buffer(W * H, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    static uint8_t want[H][W];
    for (int i = 0; i < W * H; i++) ((uint8_t *)s.map)[i] = want[i / W][i % W] = (uint8_t)(i * 7 + i / 64 * 3);
    struct pipe p = PIPE(PLACE_VS, TEXELS_FS);
    struct gallery g = gallery(t, p, 1, &from);
    begin();
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    load_image(&from, D24S8, &b, 0);
    VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_STENCIL_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
    vkCmdCopyBufferToImage(cmd, s.b, from.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    sync_all();
    // A part of the depths again, from rows of another length.
    for (int i = 0; i < 20 * 40; i++) {
        color c;
        kind_texel(D24S8, (uint8_t *)other.map + i * 4, i * 3, c);
    }
    r = (VkBufferImageCopy){.bufferRowLength = 40, .imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, .imageOffset = {5, 9, 0}, .imageExtent = {33, 20, 1}};
    vkCmdCopyBufferToImage(cmd, other.b, from.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    sync_all();
    if (!compressed) {
        turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        r = (VkBufferImageCopy){.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
        vkCmdCopyImageToBuffer(cmd, from.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depths.b, 1, &r);
        r.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
        vkCmdCopyImageToBuffer(cmd, from.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, stencils.b, 1, &r);
    }
    turn_image(&from, compressed ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    visit(&g);
    run();
    for (int i = 0; i < W * H; i++) {
        int x = i % W - 5, y = i / W - 9, n = x >= 0 && x < 33 && y >= 0 && y < 20 ? (y * 40 + x) * 3 : i;
        uint32_t texel, got;
        kind_texel(D24S8, &texel, n, t->want[i / W][i % W]);
        if (compressed) continue;
        memcpy(&got, (uint8_t *)depths.map + i * 4, 4);
        if ((got & 0xffffff) != (texel & 0xffffff)) fail("the depth of pixel %d,%d is 0x%x, not 0x%x", i % W, i / W, got & 0xffffff, texel & 0xffffff);
        if (((uint8_t *)stencils.map)[i] != want[i / W][i % W]) fail("the stencil of pixel %d,%d is %d, not %d", i % W, i / W, ((uint8_t *)stencils.map)[i], want[i / W][i % W]);
    }
    compare(t, "the depths");
}

static void add_images(void) {
    for (int k = 0; k < TEXEL_KINDS; k++) add(image_kinds, k, "image-%s", kind_name(k));
    for (int i = 0; i < SHAPE_ROWS; i++) add(image_shapes, i, "image-shapes-%s", kind_name(shape_rows[i]));
    for (int k = 0; k < TEXEL_DEPTHS; k++) add(blitted, k, "blit-from-%s", kind_name(k));
    add(packed_uploads, 0, "image-d24s8-halves");
    add(packed_uploads, 1, "image-d24s8-halves-compressed");
}
