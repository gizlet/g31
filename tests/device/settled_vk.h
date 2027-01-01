// Large images that stay the same for a while, which the driver may then keep in another form,
// until a command changes them. A part of vkcheck.c.
enum { SETTLED_W = 203, SETTLED_H = 138, SETTLED_PASSES = 14, SETTLED_ACROSS = (SETTLED_W + W - 1) / W, SETTLED_DOWN = (SETTLED_H + H - 1) / H };
static const struct settled { const char *name; VkFormat f; int blue, srgb; } settled_kinds[] = {
    {"rgba8", VK_FORMAT_R8G8B8A8_UNORM, 0, 0}, {"bgra8", VK_FORMAT_B8G8R8A8_UNORM, 1, 0}, {"srgb8a8", VK_FORMAT_R8G8B8A8_SRGB, 0, 1}, {"bgra8-srgb", VK_FORMAT_B8G8R8A8_SRGB, 1, 1},
};
static const char *const settled_looks[] = {"smooth", "cells", "noise"};
enum { SETTLED_KINDS = sizeof settled_kinds / sizeof *settled_kinds, SETTLED_LOOKS = 3 };
static uint8_t settled_want[SETTLED_H][SETTLED_W][4];

static void settled_texel(int look, int x, int y, int seed, uint8_t c[4]) {
    uint32_t n = (uint32_t)(x + 1) * 2654435761u ^ (uint32_t)(y + 7 + seed) * 2246822519u;
    n ^= n >> 15, n *= 3266489917u, n ^= n >> 13;
    for (int i = 0; i < 4; i++)
        c[i] = (uint8_t)(look == 2 ? (int)(n >> 8 * i & 255) : look == 1 ? (x / 24 * 41 + y / 17 * 67 + i * 50 + seed) : x / (i + 1) + y / 2 + 30 * i + seed);
}

static void settled(int arg) {
    const struct settled *k = &settled_kinds[arg % SETTLED_KINDS];
    int look = arg / SETTLED_KINDS;
    const struct format f = {k->name, k->f, 4, 1, 0, 4};
    if (!(can(&f) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) skip("%s is not sampled", k->name);
    struct image *t = target(&formats[RGBA8]), *from = image_in(0, &f, SETTLED_W, SETTLED_H, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
    struct pass pass = make_pass(t, 0, 0, 0);
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set = descriptors(l, 1, type);
    VkDescriptorImageInfo ii = {part_sampler(VK_FILTER_NEAREST), from->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii}, 0, 0);
    struct pipe p = PIPE(PLACE_VS, TEXTURE_FS);
    part_place(&p, l);
    VkPipeline shown[SETTLED_DOWN][SETTLED_ACROSS]; // each one a part of the image, with a pixel for each texel
    for (int i = 0; i < SETTLED_DOWN * SETTLED_ACROSS; i++) {
        p.view = (VkViewport){-(float)(i % SETTLED_ACROSS * W), -(float)(i / SETTLED_ACROSS * H), SETTLED_W, SETTLED_H, 0, 1};
        shown[i / SETTLED_ACROSS][i % SETTLED_ACROSS] = build(&p, &pass);
    }
    struct buffer vb = buffer(sizeof corners, VERTICES, corners), rows = buffer(SETTLED_W * SETTLED_H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    static const struct { int x0, y0, x1, y1, seed; const char *when; } changes[] = {
        {0, 0, SETTLED_W, SETTLED_H, 0, "new"}, {70, 33, 121, 90, 90, "with another part"}, {0, 100, 60, SETTLED_H, 33, "with two other parts"}, {0, 0, SETTLED_W, SETTLED_H, 140, "with other texels"}};
    for (int round = 0; round < 4 && !failures; round++) {
        int x0 = changes[round].x0, y0 = changes[round].y0, w = changes[round].x1 - x0, h = changes[round].y1 - y0;
        for (int i = 0; i < w * h; i++) {
            uint8_t *c = settled_want[y0 + i / w][x0 + i % w], *to = (uint8_t *)rows.map + 4 * i;
            settled_texel(look, x0 + i % w, y0 + i / w, changes[round].seed, c);
            for (int j = 0; j < 4; j++) to[k->blue && j < 3 ? 2 - j : j] = c[j];
        }
        begin();
        move(from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageOffset = {x0, y0, 0}, .imageExtent = {(uint32_t)w, (uint32_t)h, 1}};
        vkCmdCopyBufferToImage(cmd, rows.b, from->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        move(from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        for (int late = 0; late < 2; late++) {
            for (int i = 0; i < SETTLED_DOWN * SETTLED_ACROSS; i++) {
                int left = i % SETTLED_ACROSS * W, top = i / SETTLED_ACROSS * H;
                if (i || late) begin();
                enter(&pass);
                whole_target(shown[i / SETTLED_ACROSS][i % SETTLED_ACROSS], p.layout, set, &vb);
                leave();
                run();
                for (int y = top; y < top + H && y < SETTLED_H; y++)
                    for (int x = left; x < left + W && x < SETTLED_W; x++)
                        for (int j = 0; j < 4; j++) t->want[y - top][x - left][j] = k->srgb && j < 3 ? from_srgb(settled_want[y][x][j] / 255.f) : settled_want[y][x][j] / 255.f;
                char text[80];
                snprintf(text, sizeof text, "%s, %s", changes[round].when, late ? "after some time" : "at once");
                compare(t, text);
            }
            for (int i = 0; !late && i < SETTLED_PASSES; i++) {
                begin();
                enter(&pass);
                whole_target(shown[0][0], p.layout, set, &vb);
                leave();
                run();
                usleep(25000);
            }
        }
    }
}

// The same while passes that read two of them follow each other, a few in each submission.
static void settled_busy(int count) {
    enum { ACROSS = 1024, DOWN = 768, TOGETHER = 11 };
    struct image *t = target(&formats[RGBA8]), *from[2];
    struct pass pass = make_pass(t, 0, 0, 0);
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set[2];
    VkSampler sampler = part_sampler(VK_FILTER_NEAREST);
    struct pipe p = PIPE(PLACE_VS, TEXTURE_FS);
    part_place(&p, l);
    p.view = (VkViewport){0, 0, ACROSS, DOWN, 0, 1};
    VkPipeline shown = build(&p, &pass);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners), rows = buffer(2 * ACROSS * DOWN * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    begin();
    for (int i = 0; i < 2; i++) {
        from[i] = image_in(0, &formats[RGBA8], ACROSS, DOWN, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
        for (int j = 0; j < ACROSS * DOWN; j++) settled_texel(1, j % ACROSS, j / ACROSS, 90 * i, (uint8_t *)rows.map + 4 * (i * ACROSS * DOWN + j));
        move(from[i], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkBufferImageCopy c = {.bufferOffset = (VkDeviceSize)i * ACROSS * DOWN * 4, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {ACROSS, DOWN, 1}};
        vkCmdCopyBufferToImage(cmd, rows.b, from[i]->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
        move(from[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        set[i] = descriptors(l, 1, type);
        VkDescriptorImageInfo ii = {sampler, from[i]->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set[i], .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii}, 0, 0);
    }
    for (int i = 0; i < count && !failures; i++) {
        if (i) begin();
        for (int j = 0; j < TOGETHER; j++) {
            enter(&pass);
            whole_target(shown, p.layout, set[(i + j) & 1], &vb);
            leave();
        }
        run();
        if (i % (count / 8 - 1)) continue;
        for (int j = 0; j < W * H; j++) {
            uint8_t c[4];
            settled_texel(1, j % W, j / W, 90 * (i & 1), c);
            for (int n = 0; n < 4; n++) t->want[j / W][j % W][n] = c[n] / 255.f;
        }
        char text[40];
        snprintf(text, sizeof text, "after submission %d", i);
        compare(t, text);
    }
}

static void add_settled(void) {
    add(settled_busy, 200, "settled-busy");
    for (int i = 0; i < SETTLED_KINDS * SETTLED_LOOKS; i++) add(settled, i, "settled-%s-%s", settled_kinds[i % SETTLED_KINDS].name, settled_looks[i / SETTLED_KINDS]);
}
