// Passes with many draws, between which any part of the state can change. The
// changes come from random numbers, and a model on the CPU has the same state.
enum { T_DRAWS = 600, T_MASKS = 5, T_GROUPS = 4, T_CHECKS = 12, T_PLAIN = 2, T_KINDS };

static uint32_t rolled;
static int roll(int n) {
    rolled = rolled * 1664525 + 1013904223;
    return (int)((rolled >> 12) % (uint32_t)n);
}

// Whole steps of 1/255, so that products with masks and sums have no rest.
struct turns { float rect[4]; color c; float z, more; };
static const float masks[T_MASKS][4] = {{1, 1, 1, 1}, {1, 0, 1, 1}, {0, 1, 1, 1}, {1, 1, 0, 1}, {0, 0, 1, 1}};

static VkDescriptorSet mask_texture(VkDescriptorSetLayout l, int n) {
    struct image *t = image(&formats[RGBA8], VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
    VkSamplerCreateInfo s = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    VkDescriptorImageInfo i = {0, t->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    must(vkCreateSampler(dev, &s, 0, &i.sampler), "vkCreateSampler");
    VkDescriptorSet set = descriptors(l, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER);
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &i};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    VkClearColorValue c = {{masks[n][0], masks[n][1], masks[n][2], 1}};
    VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdClearColorImage(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &c, 1, &all);
    move(t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    return set;
}

static void turns(int arg) {
    int deep = arg & 1;
    rolled = arg * 7919 + 11;
    struct image *t = target(&formats[RGBA8]), *z = deep ? depth_image(&depth_formats[1], 0) : 0;
    struct pass pass = make_pass(t, 0, z, 0), again = make_pass(t, 0, z, 1);
    static float depths[H][W];

    // The masks lie apart in a buffer, and textures have the same ones.
    enum { APART = 256 };
    struct buffer tints = buffer(T_MASKS * APART, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0);
    for (int i = 0; i < T_MASKS; i++) memcpy(tints.map + i * APART, masks[i], sizeof *masks);
    VkDescriptorSetLayout l[2] = {
        set_layout(1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, VK_SHADER_STAGE_FRAGMENT_BIT),
        set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT)};
    VkDescriptorSet tint_set = descriptors(l[0], 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC), texture_set[T_MASKS];
    VkDescriptorBufferInfo whole = {tints.b, 0, 16};
    VkWriteDescriptorSet write = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = tint_set, .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, .pBufferInfo = &whole};
    vkUpdateDescriptorSets(dev, 1, &write, 0, 0);
    begin();
    for (int i = 0; i < T_MASKS; i++) texture_set[i] = mask_texture(l[1], i);
    run();

    VkShaderStageFlags both = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
    VkPushConstantRange range = {both, 0, sizeof(struct turns)};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 2, .pSetLayouts = l, .pushConstantRangeCount = 1, .pPushConstantRanges = &range};
    struct pipe p = PIPE(TURNS_VS, TURNS_FS), plain = PIPE(RECT_VS, COLOR_FS);
    must(vkCreatePipelineLayout(dev, &li, 0, &p.layout), "vkCreatePipelineLayout");
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, 8, VK_VERTEX_INPUT_RATE_VERTEX};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    vertex_input(&plain);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = plain.ds.depthTestEnable = plain.ds.depthWriteEnable = deep;
    p.ds.depthCompareOp = plain.ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    struct pipe adding = p;
    adding.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 15};
    VkPipeline pipes[T_KINDS] = {build(&p, &pass), build(&adding, &pass), build(&plain, &pass)};

    // The corners of a square several times, each time behind a stray vertex.
    float square[T_GROUPS * 7][2];
    uint16_t order[2 * 6 + 1];
    for (int i = 0; i < T_GROUPS * 7; i++)
        for (int k = 0; k < 2; k++) square[i][k] = i % 7 ? corners[i % 7 - 1][k] : 9;
    for (int i = 0; i < 6; i++) order[i] = i, order[7 + i] = 5 - i;
    order[6] = 0;
    struct buffer squares = buffer(sizeof square, VERTICES, square), indices = buffer(sizeof order, INDICES, order);
    struct buffer own = buffer(2 * T_DRAWS * 6 * sizeof(struct vertex), VERTICES, 0);
    int owned = 0;

    for (int round = 0; round < 2; round++) {
        struct turns now = {{0, 0, 0, 0}, {0, 0, 0, 1}, .5f, 0};
        int kind = 0, tint = 0, texture = 0, start = 0;
        begin();
        enter(round ? &again : &pass);
        if (!round)
            for (int i = 0; i < W * H; i++) depths[i / W][i % W] = 1;
        for (int n = 0; n < T_DRAWS; n++) {
            int first = !n, change = roll(12), x0 = roll(W - 1), y0 = roll(H - 1), x1 = x0 + 1 + roll(W - x0 < 24 ? W - x0 : 24), y1 = y0 + 1 + roll(H - y0 < 24 ? H - y0 : 24);
            if (first || change == 0) use(pipes[kind = first ? 0 : roll(T_KINDS)]);
            if (first || change == 1) {
                uint32_t offset = (tint = roll(T_MASKS)) * APART;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 1, &tint_set, 1, &offset);
            }
            if (first || change == 2) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 1, 1, &texture_set[texture = roll(T_MASKS)], 0, 0);
            if (first || change < 2 || change == 3) { // another offset, or the same buffer as before
                start = roll(T_GROUPS);
                if (kind == T_PLAIN) bind(0, &own, 0);
                else bind(0, &squares, start * 7 * 8);
            }
            if (first) {
                vkCmdBindIndexBuffer(cmd, indices.b, 0, VK_INDEX_TYPE_UINT16);
                vkCmdPushConstants(cmd, p.layout, both, 0, sizeof now, &now);
            }
            if (change == 4) {
                VkClearAttachment c = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {{{0, 1, 1, 1}}}};
                VkClearRect r = {{{x0, y0}, {x1 - x0, y1 - y0}}, 0, 1};
                vkCmdClearAttachments(cmd, 1, &c, 1, &r);
                // The driver of Mesa loses the index buffer here.
                if (arg & 2) vkCmdBindIndexBuffer(cmd, indices.b, 0, VK_INDEX_TYPE_UINT16);
                fill(t, x0, y0, x1, y1, (color){0, 1, 1, 1});
            }
            if (change >= 5 || first) { // some of the push constants
                for (int i = 0; i < 3; i++) now.c[i] = roll(6) * 17 / 255.f;
                vkCmdPushConstants(cmd, p.layout, both, offsetof(struct turns, c), 12, now.c);
            }
            if (change >= 8) {
                now.z = roll(9) / 8.f, now.more = roll(3) * 34 / 255.f;
                vkCmdPushConstants(cmd, p.layout, both, offsetof(struct turns, z), 8, &now.z);
            }
            if (change == 11) { // nothing
                vkCmdDraw(cmd, 0, 1, 0, 0);
                vkCmdDraw(cmd, 6, 0, 0, 0);
            }
            color c;
            if (kind == T_PLAIN) {
                memcpy(c, now.c, sizeof c);
                quad_at((struct vertex *)own.map + owned * 6, x0, y0, x1, y1, now.z, c);
                vkCmdDraw(cmd, 6, 1, 6 * owned++, 0);
            } else {
                float rect[4] = {x0 * 2.f / W - 1, y0 * 2.f / H - 1, x1 * 2.f / W - 1, y1 * 2.f / H - 1};
                if (memcmp(rect, now.rect, sizeof rect)) {
                    memcpy(now.rect, rect, sizeof rect);
                    vkCmdPushConstants(cmd, p.layout, both, 0, sizeof rect, rect);
                }
                int group = roll(T_GROUPS - start), way = roll(3); // counted from the bound offset
                if (way) vkCmdDrawIndexed(cmd, 6, 1, (way - 1) * 7, group * 7 + 1, 0);
                else vkCmdDraw(cmd, 6, 1, group * 7 + 1, 0);
                for (int i = 0; i < 4; i++) c[i] = now.c[i] * masks[tint][i] * masks[texture][i] + (i ? 0 : now.more);
            }
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    if (deep && now.z > depths[y][x]) continue;
                    depths[y][x] = now.z;
                    float *to = t->want[y][x];
                    for (int i = 0; i < 4; i++) to[i] = fminf(1, c[i] + (kind == 1 && i < 3 ? to[i] : 0));
                }
        }
        leave();
        run();
        compare(t, round ? "second pass" : "first pass");
    }
}

static void add_draws(void) {
    for (int i = 0; i < T_CHECKS; i++) add(turns, i, "turns-%d%s", i / 2, i & 1 ? "-deep" : "");
}
