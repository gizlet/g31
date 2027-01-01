// Images with linear tiling that the program writes itself, shaders sample and passes draw to.
// A part of vkcheck.c.
static PFN_vkGetImageSubresourceLayout vkGetImageSubresourceLayout;
static void linear_images(int arg) {
    const int k = arg % TEXEL_DEPTHS, drawn = arg / TEXEL_DEPTHS, bytes = kind_bytes(k);
    VkFormatProperties p;
    vkGetPhysicalDeviceFormatProperties(gpu, kind_format(k), &p);
    if (!(p.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s has no linear images", kind_name(k));
    if (drawn && !(p.linearTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) skip("%s has no linear targets", kind_name(k));
    NEED(vkGetImageSubresourceLayout)
    static struct format f;
    f = (struct format){kind_name(k), kind_format(k), 4, 1, 0, bytes};
    struct image *t = calloc(1, sizeof *t), *seen = target(&formats[RGBA8]);
    t->f = &f, t->w = W, t->h = H, t->samples = 1, t->aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f.f, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = 1,
        .tiling = VK_IMAGE_TILING_LINEAR, .usage = VK_IMAGE_USAGE_SAMPLED_BIT | (drawn ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0), .initialLayout = VK_IMAGE_LAYOUT_PREINITIALIZED};
    must(vkCreateImage(dev, &c, 0, &t->i), "vkCreateImage");
    VkMemoryRequirements q;
    vkGetImageMemoryRequirements(dev, t->i, &q);
    t->m = back(&q, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, &t->m_at);
    must(vkBindImageMemory(dev, t->i, t->m, t->m_at), "vkBindImageMemory");
    char *map = arena.map + t->m_at;
    if (t->m != arena.m) must(vkMapMemory(dev, t->m, 0, VK_WHOLE_SIZE, 0, (void **)&map), "vkMapMemory");
    VkSubresourceLayout place;
    vkGetImageSubresourceLayout(dev, t->i, &(VkImageSubresource){t->aspect, 0, 0}, &place);
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f.f, .subresourceRange = {t->aspect, 0, 1, 0, 1}};
    must(vkCreateImageView(dev, &v, 0, &t->v), "vkCreateImageView");
    struct shown all = shown_as(t);
    struct gallery see = kind_gallery(seen, k, t);
    for (int round = 0; round < 2; round++) { // the program changes the texels once
        static color look[W * H];
        for (int i = 0; i < W * H; i++) kind_texel(k, map + place.offset + (VkDeviceSize)(i / W) * place.rowPitch + i % W * bytes, i + round * 700, look[i]);
        begin();
        turn_image(&all, round ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_PREINITIALIZED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        visit(&see);
        turn_image(&all, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
        run();
        memcpy(seen->want, look, sizeof look);
        compare(seen, round ? "other texels" : "the texels of the program");
    }
    if (!drawn) return;
    struct pass pass = make_pass(t, 0, 0, 0);
    VkClearColorValue value = kind_value(k, 1234);
    begin();
    enter_with(&pass, value.float32, 1, 0);
    leave();
    turn_image(&all, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    sync_all();
    run();
    uint8_t want[16] = {0};
    color ignored;
    kind_texel(k, want, 1234, ignored);
    for (int i = 0; i < W * H; i++) {
        const uint8_t *got = (uint8_t *)map + place.offset + (VkDeviceSize)(i / W) * place.rowPitch + i % W * bytes;
        if (!same_texel(k, got, want)) fail("the program finds 0x%02x%02x in texel %d,%d after a pass, not 0x%02x%02x", got[bytes > 1], got[0], i % W, i / W, want[bytes > 1], want[0]);
    }
}

static void add_linear(void) {
    for (int i = 0; i < 2 * TEXEL_DEPTHS; i++) add(linear_images, i, "linear-%s%s", kind_name(i % TEXEL_DEPTHS), i < TEXEL_DEPTHS ? "" : "-drawn");
}
