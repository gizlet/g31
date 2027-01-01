// Copies between blocks and texels, volumes that a blit scales in depth, means of four samples
// in every format, and arrays of cubes. A part of vkcheck.c.
static PFN_vkCmdResolveImage vkCmdResolveImage;

static const struct block { const char *name; VkFormat f; int w, h, bytes; } blocks[] = {
    {"bc1", VK_FORMAT_BC1_RGB_UNORM_BLOCK, 4, 4, 8}, {"bc3", VK_FORMAT_BC3_UNORM_BLOCK, 4, 4, 16}, {"etc2", VK_FORMAT_ETC2_R8G8B8_UNORM_BLOCK, 4, 4, 8},
    {"etc2a8", VK_FORMAT_ETC2_R8G8B8A8_UNORM_BLOCK, 4, 4, 16}, {"astc4x4", VK_FORMAT_ASTC_4x4_UNORM_BLOCK, 4, 4, 16}, {"astc6x5", VK_FORMAT_ASTC_6x5_UNORM_BLOCK, 6, 5, 16},
};
enum { BLOCK_KINDS = sizeof blocks / sizeof *blocks };
// A level starts with other blocks, gets some from an image with whole numbers and goes to
// another one of these.
static void block_copies(int arg) {
    const struct block *b = &blocks[arg / 2];
    const uint32_t level = (uint32_t)arg & 1, size[2] = {50u >> level, 38u >> level}, across = (size[0] + (uint32_t)b->w - 1) / (uint32_t)b->w, down = (size[1] + (uint32_t)b->h - 1) / (uint32_t)b->h;
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageFormatProperties limits;
    if (vkGetPhysicalDeviceImageFormatProperties(gpu, b->f, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL, usage, 0, &limits)) skip("no images in %s", b->name);
    int k = kind_of(b->bytes == 8 ? VK_FORMAT_R32G32_UINT : VK_FORMAT_R32G32B32A32_UINT);
    struct shown from = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){20, 16, 1}, 1, 1, usage), to = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){20, 16, 1}, 1, 1, usage);
    struct shown t = {.all = VK_IMAGE_ASPECT_COLOR_BIT, .aspect = VK_IMAGE_ASPECT_COLOR_BIT, .layers = 1, .levels = 2};
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = b->f, .extent = {50, 38, 1}, .mipLevels = 2, .arrayLayers = 1,
        .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    must(vkCreateImage(dev, &c, 0, &t.i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, t.i, &q);
    VkDeviceSize at;
    VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &at);
    must(vkBindImageMemory(dev, t.i, m, at), "vkBindImageMemory");
    enum { CELLS = 20 * 16, WORDS = 4 * CELLS };
    static uint32_t first[WORDS], second[WORDS], want[WORDS];
    const uint32_t words = (uint32_t)b->bytes / 4;
    for (uint32_t i = 0; i < WORDS; i++) first[i] = i * 2654435761u, second[i] = ~i * 40503u;
    struct buffer old = buffer(sizeof first, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, first), new = buffer(sizeof second, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, second), got = buffer(sizeof want, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    begin();
    turn_image(&t, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    turn_image(&to, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    const VkImageSubresourceLayers plain = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, own = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
    VkBufferImageCopy whole = {.imageSubresource = own, .imageExtent = {size[0], size[1], 1}}, all = {.imageSubresource = plain, .imageExtent = {20, 16, 1}};
    vkCmdCopyBufferToImage(cmd, old.b, t.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    vkCmdCopyBufferToImage(cmd, new.b, from.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &all);
    vkCmdCopyBufferToImage(cmd, new.b, to.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &all);
    sync_all();
    turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    // All but two columns and a row of blocks, up to the corner.
    VkImageCopy in = {.srcSubresource = plain, .srcOffset = {1, 2, 0}, .dstSubresource = own, .dstOffset = {2 * b->w, b->h, 0}, .extent = {across - 2, down - 1, 1}};
    vkCmdCopyImage(cmd, from.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &in);
    turn_image(&t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkImageCopy out = {.srcSubresource = own, .dstSubresource = plain, .dstOffset = {3, 1, 0}, .extent = {size[0], size[1], 1}};
    vkCmdCopyImage(cmd, t.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &out);
    turn_image(&to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    vkCmdCopyImageToBuffer(cmd, to.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, got.b, 1, &all);
    sync_all();
    run();
    for (uint32_t y = 0; y < 16; y++)
        for (uint32_t x = 0; x < 20; x++) {
            uint32_t bx = x - 3, by = y - 1, *a = want + (y * 20 + x) * words;
            const uint32_t *b0 = second + (y * 20 + x) * words;
            if (bx < across && by < down) b0 = bx >= 2 && by >= 1 ? second + ((by + 1) * 20 + bx - 1) * words : first + (by * across + bx) * words;
            memcpy(a, b0, 4 * words);
            if (memcmp(a, (uint32_t *)got.map + (y * 20 + x) * words, 4 * words)) fail("texel %u,%u is 0x%x, not 0x%x", x, y, ((uint32_t *)got.map)[(y * 20 + x) * words], *a);
        }
}

// Colors that grow along the three axes.
enum { VOLUME_TWICE, VOLUME_FLIPPED, VOLUME_LINEAR, VOLUME_LINEAR_PART, VOLUME_WAYS };
static const char *const volume_ways[] = {"twice", "flipped", "linear", "linear-part"};
static void volume_blits(int how) {
    enum { SW = 16, SH = 12, SD = 8, DW = 32, DH = 24, DD = 16 };
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const int linear = how >= VOLUME_LINEAR, depth = linear ? 5 : DD;
    struct shown from = show_image(ROW_RGBA8, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, (VkExtent3D){SW, SH, SD}, 1, 1, usage), to = show_image(ROW_RGBA8, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, (VkExtent3D){DW, DH, (uint32_t)depth}, 1, 1, usage);
    struct buffer b = buffer(SW * SH * SD * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), got = buffer(DW * DH * DD * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    for (int i = 0; i < SW * SH * SD; i++) {
        const uint8_t texel[4] = {(uint8_t)(i % SW * 17), (uint8_t)(i / SW % SH * 23), (uint8_t)(i / SW / SH * 36), 255};
        memcpy((uint8_t *)b.map + i * 4, texel, 4);
    }
    const VkImageSubresourceLayers all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkBufferImageCopy in = {.imageSubresource = all, .imageExtent = {SW, SH, SD}}, out = {.imageSubresource = all, .imageExtent = {DW, DH, (uint32_t)depth}};
    VkImageBlit r = {all, {{0, 0, 0}, {SW, SH, SD}}, all, {{0, 0, 0}, {DW, DH, depth}}};
    if (how == VOLUME_FLIPPED) r.dstOffsets[0].z = depth, r.dstOffsets[1].z = 0, r.srcOffsets[0].x = SW, r.srcOffsets[1].x = 0;
    if (how == VOLUME_LINEAR_PART) r.srcOffsets[0] = (VkOffset3D){2, 1, 6}, r.srcOffsets[1] = (VkOffset3D){13, 10, 1}, r.dstOffsets[0] = (VkOffset3D){4, 3, 1}, r.dstOffsets[1] = (VkOffset3D){30, 20, 4};
    begin();
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    turn_image(&to, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(cmd, b.b, from.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &in);
    vkCmdClearColorImage(cmd, to.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &(VkClearColorValue){.float32 = {0, 0, 0, 0}}, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
    sync_all();
    turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    vkCmdBlitImage(cmd, from.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r, linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    turn_image(&to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    vkCmdCopyImageToBuffer(cmd, to.i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, got.b, 1, &out);
    sync_all();
    run();
    const int s0[3] = {r.srcOffsets[0].x, r.srcOffsets[0].y, r.srcOffsets[0].z}, s1[3] = {r.srcOffsets[1].x, r.srcOffsets[1].y, r.srcOffsets[1].z};
    const int d0[3] = {r.dstOffsets[0].x, r.dstOffsets[0].y, r.dstOffsets[0].z}, d1[3] = {r.dstOffsets[1].x, r.dstOffsets[1].y, r.dstOffsets[1].z};
    static const int size[3] = {SW, SH, SD}, step[3] = {17, 23, 36};
    for (int i = 0; i < DW * DH * depth; i++) {
        const int at[3] = {i % DW, i / DW % DH, i / DW / DH};
        float want[4] = {0, 0, 0, 255};
        int inside = 1;
        for (int a = 0; a < 3; a++) {
            inside &= at[a] >= (d0[a] < d1[a] ? d0[a] : d1[a]) && at[a] < (d0[a] < d1[a] ? d1[a] : d0[a]);
            float place = ((float)at[a] + 0.5f - (float)d0[a]) / (float)(d1[a] - d0[a]) * (float)(s1[a] - s0[a]) + (float)s0[a];
            want[a] = (float)step[a] * (linear ? fminf(fmaxf(place - 0.5f, 0), (float)size[a] - 1) : floorf(place));
        }
        if (!inside) want[0] = want[1] = want[2] = want[3] = 0;
        const uint8_t *p = (uint8_t *)got.map + i * 4;
        for (int c = 0; c < 4; c++)
            if (fabsf((float)p[c] - want[c]) > (linear ? 1.6f : 0.5f)) fail("channel %d of texel %d,%d,%d is %d, not %.1f", c, at[0], at[1], at[2], p[c], (double)want[c]);
    }
}

// Two samples keep the color of the clear, and two get another one. A pass gives their mean to
// one image, and a command that of a part to another.
static void mean_of_samples(int k) {
    if (!(kind_features(k) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) skip("%s is no target", kind_name(k));
    NEED(vkCmdResolveImage)
    int numbers = k < ROWS ? rows[k].kind : UNORM, whole = numbers == UINTS || numbers == SINTS;
    static struct format f, show;
    f = (struct format){kind_name(k), kind_format(k), 4, 1, 0, kind_bytes(k)};
    show = formats[RGBA8];
    // The mean has to fit into the format again.
    const int few = f.f == VK_FORMAT_A1R5G5B5_UNORM_PACK16 || f.f == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    const int four_bits = f.f == VK_FORMAT_R4G4B4A4_UNORM_PACK16 || f.f == VK_FORMAT_B4G4R4A4_UNORM_PACK16;
    show.tol = whole ? 1 : four_bits ? 9 : f.f == VK_FORMAT_R5G6B5_UNORM_PACK16 || few ? 5 : 2, show.parts = few ? 3 : 4;
    const VkImageUsageFlags moved = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    struct image *four = image(&f, moved, 4), *one = image(&f, moved | VK_IMAGE_USAGE_SAMPLED_BIT, 1), *two = image(&f, moved | VK_IMAGE_USAGE_SAMPLED_BIT, 1), *seen = target(&show);
    struct shown from = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct buffer b = buffer((VkDeviceSize)(W * H * kind_bytes(k)), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), vb = buffer(sizeof corners, VERTICES, corners);
    struct plan p = {.of = {{.t = four, .clear.color = kind_value(k, 77)}, {.t = one, .clear.color = kind_value(k, 0)}}, .steps = 1, .step = {{.color = {1}, .colors = 1, .resolve = 2}}};
    realize(&p);
    struct pass inside = step_of(&p, 0);
    struct pipe floats = PIPE(PLACE_VS, TEXELS_FS), ints = PIPE(PLACE_VS, THROUGH_INT_FS), uints = PIPE(PLACE_VS, THROUGH_UINT_FS);
    struct pipe draw = numbers == UINTS ? uints : numbers == SINTS ? ints : floats;
    struct gallery g = gallery(one, draw, 1, &from), see[2] = {kind_gallery(seen, k, one), kind_gallery(seen, k, two)};
    draw.mask = 12;
    part_place(&draw, set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT));
    VkPipeline pipeline = build(&draw, &inside);
    begin();
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    load_image(&from, k, &b, 300);
    turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    move(two, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkClearColorValue rest = kind_value(k, 1234);
    vkCmdClearColorImage(cmd, two->i, two->at, &rest, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
    set_off(&p, ALL);
    whole_target(pipeline, draw.layout, g.set, &vb);
    leave();
    move(four, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    const VkImageSubresourceLayers all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkImageResolve r = {all, {8, 4, 0}, all, {16, 12, 0}, {30, 40, 1}};
    vkCmdResolveImage(cmd, four->i, four->at, two->i, two->at, 1, &r);
    sync_all();
    move(one, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), move(two, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    for (int i = 0; i < 2; i++) {
        if (i) begin();
        visit(&see[i]);
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int from_x = i ? x - 8 : x, from_y = i ? y - 8 : y;
                color clear, drawn;
                uint8_t texel[16];
                float *c = seen->want[y][x];
                kind_texel(k, texel, 1234, c);
                if (i && (x < 16 || x >= 46 || y < 12 || y >= 52)) continue;
                kind_texel(k, texel, 77, clear), kind_texel(k, texel, 300 + from_y * W + from_x, drawn);
                for (int j = 0; j < 4; j++) c[j] = whole ? clear[j] : (clear[j] + drawn[j]) / 2;
            }
        compare(seen, i ? "the mean of a part" : "the mean of a pass");
    }
}

// Three cubes with a side of eight texels. The depths grow from one texel to the next.
static void cube_arrays(int depth) {
    enum { SIDE = 8, IMAGES = 18 };
    if (!has.imageCubeArray) skip("no arrays of cubes");
    int k = depth ? kind_of(VK_FORMAT_D16_UNORM) : ROW_RGBA8;
    const VkFormat format = kind_format(k);
    struct image *t = target(&formats[RGBA8]);
    struct shown from = {.all = depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, .layers = IMAGES, .levels = 1};
    from.aspect = from.all;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, .imageType = VK_IMAGE_TYPE_2D, .format = format, .extent = {SIDE, SIDE, 1}, .mipLevels = 1,
        .arrayLayers = IMAGES, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    must(vkCreateImage(dev, &c, 0, &from.i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, from.i, &q);
    VkDeviceSize at;
    VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &at);
    must(vkBindImageMemory(dev, from.i, m, at), "vkBindImageMemory");
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = from.i, .viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, .format = format, .subresourceRange = {from.aspect, 0, 1, 0, IMAGES}};
    must(vkCreateImageView(dev, &v, 0, &from.v), "vkCreateImageView");
    struct buffer b = buffer(IMAGES * SIDE * SIDE * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    static color look[IMAGES * SIDE * SIDE];
    for (int i = 0; i < IMAGES * SIDE * SIDE; i++) kind_texel(k, (uint8_t *)b.map + i * kind_bytes(k), i * 5, look[i]);
    struct pipe plain = PIPE(PLACE_VS, CUBES_FS), compares = PIPE(PLACE_VS, CUBES_DEPTH_FS);
    struct gallery g = gallery(t, depth ? compares : plain, 1, &from);
    if (depth) {
        VkSamplerCreateInfo s = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .compareEnable = 1, .compareOp = VK_COMPARE_OP_LESS};
        VkSampler sampler;
        must(vkCreateSampler(dev, &s, 0, &sampler), "vkCreateSampler");
        lay_view(g.set, 0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, from.v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sampler);
    }
    begin();
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy r = {.imageSubresource = {from.aspect, 0, 0, IMAGES}, .imageExtent = {SIDE, SIDE, 1}};
    vkCmdCopyBufferToImage(cmd, b.b, from.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    visit(&g);
    run();
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int cube = y / 16 < 3 ? y / 16 : 2; // the last one for all behind it
            const float *texel = look[((cube * 6 + x / 10) * SIDE + (int)(((float)(y % 16) + 0.5f) / 2)) * SIDE + (int)(((float)(x % 10) + 0.5f) * 0.8f)];
            float *c = t->want[y][x];
            if (x >= 60) memcpy(c, depth ? (color){0, 0, 0, 1} : (color){8 / 255.f, 8 / 255.f, 3 / 255.f, 1}, sizeof(color));
            else if (depth) memcpy(c, (color){texel[0] > 0.5f, 0, 1, 1}, sizeof(color));
            else memcpy(c, texel, sizeof(color));
        }
    compare(t, "the sides of three cubes");
}

static void add_mixes(void) {
    for (int i = 0; i < 2 * BLOCK_KINDS; i++) add(block_copies, i, "blocks-%s%s", blocks[i / 2].name, i & 1 ? "-level" : "");
    for (int i = 0; i < VOLUME_WAYS; i++) add(volume_blits, i, "blit-volume-%s", volume_ways[i]);
    for (int k = 0; k < TEXEL_DEPTHS; k++) add(mean_of_samples, k, "samples4-in-%s", kind_name(k));
    add(cube_arrays, 0, "cubes-array");
    add(cube_arrays, 1, "cubes-array-compare");
}
