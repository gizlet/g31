// Views of an image in a format that it does not have, a part of vkcheck.c.
static const struct { const char *name; VkFormat own, other; } view_pairs[] = {
    {"bgra8-of-rgba8", VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_B8G8R8A8_UNORM}, {"rgba8srgb-of-rgba8", VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB},
    {"rgba8-of-rg16f", VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R8G8B8A8_UNORM}, {"rg16f-of-rgba8", VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R16G16_SFLOAT},
    {"rgba8-of-r32ui", VK_FORMAT_R32_UINT, VK_FORMAT_R8G8B8A8_UNORM}, {"r32ui-of-rgba8", VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R32_UINT},
    {"rgba16f-of-rg32ui", VK_FORMAT_R32G32_UINT, VK_FORMAT_R16G16B16A16_SFLOAT}, {"r8-of-r8ui", VK_FORMAT_R8_UINT, VK_FORMAT_R8_UNORM},
    {"rgb565-of-rg8", VK_FORMAT_R8G8_UNORM, VK_FORMAT_R5G6B5_UNORM_PACK16}, {"rgba32ui-of-rgba32f", VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT},
};
enum { VIEW_PAIRS = sizeof view_pairs / sizeof *view_pairs };
static int kind_of(VkFormat f) {
    int k = 0;
    while (kind_format(k) != f) k++;
    return k;
}

// Texels come from a buffer and from a pass, and both times all that the shaders and the pass
// know of is the other format.
static void other_views(int arg) {
    VkFormat own = view_pairs[arg].own;
    int k = kind_of(view_pairs[arg].other), bytes = kind_bytes(k), numbers = k < ROWS ? rows[k].kind : UNORM;
    const VkFormatFeatureFlags needed = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT;
    if ((kind_features(k) & kind_features(kind_of(own)) & needed) != needed) skip("no such targets");
    static struct format f;
    f = (struct format){kind_name(k), kind_format(k), 4, 1, 0, bytes};
    struct image *t = calloc(1, sizeof *t), *seen = target(&formats[RGBA8]);
    t->f = &f, t->w = W, t->h = H, t->samples = 1, t->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, .imageType = VK_IMAGE_TYPE_2D, .format = own, .extent = {W, H, 1}, .mipLevels = 1,
        .arrayLayers = 1, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    must(vkCreateImage(dev, &c, 0, &t->i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, t->i, &q);
    t->m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &t->m_at);
    must(vkBindImageMemory(dev, t->i, t->m, t->m_at), "vkBindImageMemory");
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f.f, .subresourceRange = {t->aspect, 0, 1, 0, 1}};
    must(vkCreateImageView(dev, &v, 0, &t->v), "vkCreateImageView");
    struct shown all = shown_as(t), from = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct buffer b = buffer((VkDeviceSize)(W * H * bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), other = buffer(b.size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), raw = buffer(b.size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    struct pipe floats = PIPE(PLACE_VS, TEXELS_FS), ints = PIPE(PLACE_VS, THROUGH_INT_FS), uints = PIPE(PLACE_VS, THROUGH_UINT_FS);
    struct pipe draw = numbers == UINTS ? uints : numbers == SINTS ? ints : floats;
    struct gallery see = kind_gallery(seen, k, t), g = gallery(t, draw, 1, &from);
    struct pass more = make_pass(t, 0, 0, 1);
    struct buffer part = place_at(12, 20, 52, 50);
    begin();
    turn_image(&all, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    load_image(&all, k, &b, 400);
    turn_image(&all, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    visit(&see);
    run();
    uint8_t texel[16];
    for (int i = 0; i < W * H; i++) kind_texel(k, texel, i + 400, seen->want[i / W][i % W]);
    compare(seen, "texels from a buffer");
    begin();
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    load_image(&from, k, &other, 900);
    turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    turn_image(&all, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    enter(&more);
    whole_target(g.p, g.l, g.set, &part);
    leave();
    turn_image(&all, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy r = {.imageSubresource = {t->aspect, 0, 0, 1}, .imageExtent = {W, H, 1}};
    vkCmdCopyImageToBuffer(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, raw.b, 1, &r);
    turn_image(&all, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    visit(&see);
    run();
    for (int i = 0; i < W * H; i++) {
        int x = i % W, y = i / W;
        kind_texel(k, texel, i + (x >= 12 && x < 52 && y >= 20 && y < 50 ? 900 : 400), seen->want[y][x]);
        const uint8_t *got = (uint8_t *)raw.map + i * bytes;
        for (int j = 0; j < bytes; j++) // the curve of sRGB can be off by one
            if (abs(got[j] - texel[j]) > (f.f == VK_FORMAT_R8G8B8A8_SRGB)) fail("byte %d of texel %d,%d is 0x%x, not 0x%x", j, x, y, got[j], texel[j]);
    }
    compare(seen, "texels from a pass");
}

static void add_views(void) {
    for (int i = 0; i < VIEW_PAIRS; i++) add(other_views, i, "view-%s", view_pairs[i].name);
}
