// Descriptors in arrays, and samplers that belong to a layout, a part of vkcheck.c.
struct slots { uint32_t binding; VkDescriptorType type; uint32_t count; };
static VkDescriptorPool pool_for(const struct slots *s, int n) {
    VkDescriptorPoolSize sizes[8];
    for (int i = 0; i < n; i++) sizes[i] = (VkDescriptorPoolSize){s[i].type, s[i].count};
    VkDescriptorPoolCreateInfo i = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = (uint32_t)n, .pPoolSizes = sizes};
    VkDescriptorPool p;
    must(vkCreateDescriptorPool(dev, &i, 0, &p), "vkCreateDescriptorPool");
    return p;
}
static VkDescriptorSet set_from(VkDescriptorPool p, VkDescriptorSetLayout l) {
    VkDescriptorSetAllocateInfo a = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = p, .descriptorSetCount = 1, .pSetLayouts = &l};
    VkDescriptorSet s;
    must(vkAllocateDescriptorSets(dev, &a, &s), "vkAllocateDescriptorSets");
    return s;
}
static void put(VkDescriptorSet s, uint32_t binding, uint32_t first, uint32_t count, VkDescriptorType type, const VkDescriptorImageInfo *images, const VkDescriptorBufferInfo *buffers, const VkBufferView *views) {
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = binding, .dstArrayElement = first, .descriptorCount = count, .descriptorType = type,
        .pImageInfo = images, .pBufferInfo = buffers, .pTexelBufferView = views};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
}

// Each picture has texels of its own.
static struct shown own_picture(int k, int n, struct buffer *b, int w, int h, VkImageUsageFlags more) {
    struct shown t = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){(uint32_t)w, (uint32_t)h, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | more);
    *b = buffer((VkDeviceSize)(w * h * 4), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    for (uint32_t i = 0; i < (uint32_t)(w * h); i++) ((uint32_t *)b->map)[i] = mixed(i + 77777 * (uint32_t)n) >> (k == ROW_RGBA8 ? 0 : 8);
    return t;
}
static void bring(struct shown *t, struct buffer *b, int w, int h, VkImageLayout to) {
    VkBufferImageCopy r = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {(uint32_t)w, (uint32_t)h, 1}};
    turn_image(t, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(cmd, b->b, t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r);
    turn_image(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, to);
}
static void own_texel(const struct buffer *b, int x, int y, color c) {
    for (int k = 0; k < 4; k++) c[k] = ((uint8_t *)b->map)[4 * (W * (y % H) + x % W) + k] / 255.f;
}

enum { A_FIXED = 1, A_SMALL = 2, A_APART = 4, A_WAYS = 8 }; // samplers of the layout, other modules, one write for each descriptor
static void arrayed_draw(int how) {
    enum { IMAGES = 5, STAGE = VK_SHADER_STAGE_FRAGMENT_BIT };
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    VkSampler nearest = part_sampler(VK_FILTER_NEAREST), linear = part_sampler(VK_FILTER_LINEAR), fixed[3] = {nearest, nearest, nearest}, ways[2] = {nearest, linear};
    const struct slots slots[] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 3}, {2, VK_DESCRIPTOR_TYPE_SAMPLER, 2}, {4, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2}, {5, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 4}};
    VkDescriptorSetLayoutBinding first[] = {{2, slots[1].type, 2, STAGE, how & A_FIXED ? ways : 0}, {0, slots[0].type, 3, STAGE, how & A_FIXED ? fixed : 0}, {4, slots[2].type, 2, STAGE, 0}};
    VkDescriptorSetLayoutBinding second[] = {{5, slots[3].type, 4, STAGE, 0}};
    VkDescriptorSetLayout l[2] = {set_of(3, first), set_of(1, second)};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 2, .pSetLayouts = l};
    struct pipe big = PIPE(ARRAYS_VS, ARRAYS_FS), small = PIPE(ARRAYS_VSS, ARRAYS_FSS), *p = how & A_SMALL ? &small : &big;
    must(vkCreatePipelineLayout(dev, &li, 0, &p->layout), "vkCreatePipelineLayout");
    VkPipeline pipeline = build(p, &pass);
    VkDescriptorPool dp = pool_for(slots, 4);
    VkDescriptorSet s[2] = {set_from(dp, l[0]), set_from(dp, l[1])};
    struct shown images[IMAGES];
    struct buffer texels[IMAGES];
    VkDescriptorImageInfo info[IMAGES], samplers[2] = {{.sampler = nearest}, {.sampler = linear}};
    for (int i = 0; i < IMAGES; i++) {
        images[i] = own_picture(ROW_RGBA8, i, &texels[i], W, H, 0);
        info[i] = (VkDescriptorImageInfo){how & A_FIXED ? 0 : nearest, images[i].v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    enum { APART = 256, ROUNDS = 2 };
    struct buffer blocks = buffer(4 * APART * ROUNDS + APART, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0);
    for (uint32_t i = 0; i < blocks.size / 4; i++) ((float *)blocks.map)[i] = (float)(mixed(i) % 100) / 200;
    VkDescriptorBufferInfo parts[4];
    for (uint32_t i = 0; i < 4; i++) parts[i] = (VkDescriptorBufferInfo){blocks.b, (3 - i) * APART, 48};
    for (uint32_t i = 0; i < 3; i++) put(s[0], 0, i, 1, slots[0].type, &info[i], 0, 0);
    if (how & A_APART) for (uint32_t i = 0; i < 2; i++) put(s[0], 4, 1 - i, 1, slots[2].type, &info[4 - i], 0, 0);
    else put(s[0], 4, 0, 2, slots[2].type, &info[3], 0, 0);
    if (!(how & A_FIXED)) put(s[0], 2, 0, 2, slots[1].type, samplers, 0, 0);
    if (how & A_APART) for (uint32_t i = 0; i < 4; i++) put(s[1], 5, i, 1, slots[3].type, 0, &parts[i], 0);
    else put(s[1], 5, 0, 4, slots[3].type, 0, parts, 0);
    for (uint32_t round = 0; round < ROUNDS; round++) {
        uint32_t offsets[4];
        for (uint32_t i = 0; i < 4; i++) offsets[i] = round * 4 * APART + (round && i == 2 ? APART : 0);
        begin();
        for (int i = 0; i < IMAGES && !round; i++) bring(&images[i], &texels[i], W, H, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        enter(&pass);
        use(pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->layout, 0, 2, s, 4, offsets);
        vkCmdDraw(cmd, 3, 1, 0, 0);
        leave();
        run();
        const float *b[4];
        for (uint32_t i = 0; i < 4; i++) b[i] = (float *)((char *)blocks.map + parts[i].offset + offsets[i]);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            float *c = t->want[y][x];
            color q[4];
            switch (y / 8) {
            case 0: own_texel(&texels[0], x, y, c); break;
            case 1: own_texel(&texels[2], x, y, c); break;
            case 2: own_texel(&texels[4], x, y, c); break;
            case 3: // the mean of four, and the last column again at the edge
                for (int i = 0; i < 4; i++) own_texel(&texels[3], x + (i & 1) < W ? x + (i & 1) : x, y + i / 2, q[i]);
                for (int k = 0; k < 4; k++) c[k] = (q[0][k] + q[1][k] + q[2][k] + q[3][k]) / 4;
                break;
            case 4: for (int k = 0; k < 4; k++) c[k] = b[1][k] + b[2][4 + 4 * (x & 1) + k]; break;
            case 5: for (int k = 0; k < 4; k++) c[k] = b[3][k] * b[0][8 + k]; break;
            case 6: own_texel(&texels[4], y, x, c); break;
            default: own_texel(&texels[1], x, y, c);
            }
        }
        compare(t, round ? "other blocks" : "descriptors in arrays");
    }
}

static void arrayed_dispatch(int small) {
    enum { COUNT = 64, STAGE = VK_SHADER_STAGE_COMPUTE_BIT, R32UI = 34, APART = 256 };
    const struct slots slots[5] = {{0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC, 3}, {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 2}, {2, A_ROW, 2}, {3, AN_IMAGE, 2}, {4, A_PICTURE, 2}};
    VkDescriptorSetLayoutBinding b[5];
    for (int i = 0; i < 5; i++) b[i] = (VkDescriptorSetLayoutBinding){slots[i].binding, slots[i].type, slots[i].count, STAGE, 0};
    VkDescriptorSetLayout l = set_of(5, b);
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &l};
    VkPipelineLayout layout;
    must(vkCreatePipelineLayout(dev, &li, 0, &layout), "vkCreatePipelineLayout");
    VkPipeline p = small ? special_kernel(ARRAYS_CSS, sizeof ARRAYS_CSS, layout, 0) : special_kernel(ARRAYS_CS, sizeof ARRAYS_CS, layout, 0);
    VkDescriptorSet s = set_from(pool_for(slots, 5), l);
    VkBufferUsageFlags as = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    struct buffer data = buffer(7 * APART, as, 0), blocks = buffer(2 * APART, as, 0), rows_of = buffer(2 * APART, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, 0), back = buffer(4 * COUNT, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    struct buffer *all[3] = {&data, &blocks, &rows_of};
    uint32_t *was[3];
    for (uint32_t i = 0; i < 3; i++) {
        for (uint32_t j = 0; j < all[i]->size / 4; j++) ((uint32_t *)all[i]->map)[j] = mixed(j + 5000 * i);
        was[i] = memcpy(malloc(all[i]->size), all[i]->map, all[i]->size);
    }
    VkDescriptorBufferInfo parts[3], uniforms[2];
    for (uint32_t i = 0; i < 3; i++) parts[i] = (VkDescriptorBufferInfo){data.b, i * APART, APART - 16 * i};
    for (uint32_t i = 0; i < 2; i++) uniforms[i] = (VkDescriptorBufferInfo){blocks.b, (1 - i) * APART, 64};
    put(s, 0, 0, 3, slots[0].type, 0, parts, 0), put(s, 1, 0, 2, slots[1].type, 0, uniforms, 0);
    ROW_CALLS(NEED)
    VkBufferView views[2];
    struct shown images[4];
    struct buffer texels[4];
    VkDescriptorImageInfo info[4];
    for (uint32_t i = 0; i < 2; i++) {
        VkBufferViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = rows_of.b, .format = VK_FORMAT_R32_UINT, .offset = i * APART, .range = APART};
        must(vkCreateBufferView(dev, &vi, 0, &views[i]), "vkCreateBufferView");
    }
    put(s, 2, 0, 2, A_ROW, 0, 0, views);
    for (int i = 0; i < 4; i++) {
        images[i] = own_picture(R32UI, i, &texels[i], 8, 8, i < 2 ? VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0);
        info[i] = (VkDescriptorImageInfo){part_sampler(VK_FILTER_NEAREST), images[i].v, i < 2 ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    put(s, 3, 0, 2, AN_IMAGE, info, 0, 0), put(s, 4, 0, 2, A_PICTURE, &info[2], 0, 0);
    const uint32_t offsets[3] = {3 * APART, 0, 2 * APART};
    begin();
    for (int i = 0; i < 4; i++) bring(&images[i], &texels[i], 8, 8, info[i].imageLayout);
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &s, 3, offsets);
    vkCmdDispatch(cmd, COUNT / 4 - 2, 1, 1);
    sync_all();
    VkBufferImageCopy whole = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {8, 8, 1}};
    vkCmdCopyImageToBuffer(cmd, images[0].i, VK_IMAGE_LAYOUT_GENERAL, back.b, 1, &whole);
    sync_all();
    run();
    enum { DONE = COUNT - 8 };
#define NUMBER(of, part, i) (was[of][APART / 4 * (part) + (i)])
#define TEXEL(n, i) (((uint32_t *)texels[n].map)[i])
    for (uint32_t i = 0; i < DONE; i++) {
        const uint32_t want[4] = {NUMBER(0, 1, i) * 3 + NUMBER(1, 0, 4 * (i & 3) + (i >> 2 & 3)) + NUMBER(1, 1, 4 * (i & 3)), (APART - 16) / 4 + i, NUMBER(2, 0, i) + 1,
                                  TEXEL(1, i) * 2 + TEXEL(3, i) + TEXEL(2, i)};
        const uint32_t got[4] = {((uint32_t *)data.map)[APART / 4 * 3 + i], ((uint32_t *)data.map)[APART / 4 * 4 + i], ((uint32_t *)rows_of.map)[APART / 4 + i], ((uint32_t *)back.map)[i]};
        for (int k = 0; k < 4; k++) if (want[k] != got[k]) return fail("number %d of thread %u is %u instead of %u", k, i, got[k], want[k]);
    }
#undef NUMBER
#undef TEXEL
}

static void add_arrays(void) {
    static const char *const ends[A_WAYS] = {"", "-fixed", "-small", "-fixed-small", "-apart"};
    for (int i = 0; i < 5; i++) add(arrayed_draw, i, "arrays-draw%s", ends[i]);
    add(arrayed_dispatch, 0, "arrays-dispatch");
    add(arrayed_dispatch, 1, "arrays-dispatch-small");
}
