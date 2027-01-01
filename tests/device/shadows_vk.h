// Images with depths that only passes and lookups use, as shadow maps are. Passes draw to all of
// them, to parts and with smaller framebuffers, and shaders look at every texel. A part of vkcheck.c.
enum { SHADOW_W = 203, SHADOW_H = 138, SHADOW_ACROSS = (SHADOW_W + W - 1) / W, SHADOW_DOWN = (SHADOW_H + H - 1) / H, SHADOW_RECTS = 400 };
static float shadow_want[SHADOW_H][SHADOW_W];

static void shadow_rects(struct buffer *vb, int *used, int count, int w, int h) { // in a pass of this size
    bind(0, vb, 0);
    for (int n = 0; n < count; n++, ++*used) {
        int x0 = roll(w), y0 = roll(h), x1 = x0 + 1 + roll(w - x0), y1 = y0 + 1 + roll(h - y0);
        float z = (float)(1 + roll(14)) / 15;
        struct vertex *v = (struct vertex *)vb->map + *used * 6;
        for (int i = 0; i < 6; i++) {
            v[i].p[0] = (corners[i][0] ? (float)x1 : (float)x0) * 2 / (float)w - 1, v[i].p[1] = (corners[i][1] ? (float)y1 : (float)y0) * 2 / (float)h - 1, v[i].p[2] = z;
            memcpy(v[i].c, GRAY, sizeof(color));
        }
        vkCmdDraw(cmd, 6, 1, 6 * (uint32_t)*used, 0);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
                if (z < shadow_want[y][x]) shadow_want[y][x] = z;
    }
}
static struct pass part_of(struct pass p, int w, int h) { // the same images in a smaller framebuffer
    VkFramebufferCreateInfo f = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = p.rp, .attachmentCount = 1, .pAttachments = &p.z->v, .width = (uint32_t)w, .height = (uint32_t)h, .layers = 1};
    must(vkCreateFramebuffer(dev, &f, 0, &p.fb), "vkCreateFramebuffer");
    p.w = (uint32_t)w, p.h = (uint32_t)h;
    return p;
}
static void shadow_image(int arg) {
    const struct format *f = &depth_formats[arg % DEPTHS];
    int smaller = arg / DEPTHS, used = 0;
    rolled = (uint32_t)arg * 7919 + 71;
    if (!(can(f) & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) || !(can(f) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) skip("no shadows in %s", f->name);
    struct image *z = image_in(0, f, SHADOW_W, SHADOW_H, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, 1), *t = target(&formats[RGBA8]);
    VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = z->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f->f, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
    VkImageView depths;
    must(vkCreateImageView(dev, &v, 0, &depths), "vkCreateImageView");
    struct pass clear = make_pass(0, 0, z, 0), keep = make_pass(0, 0, z, 1), look = make_pass(t, 0, 0, 0), small = {0};
    struct pipe p = PIPE(RECT_VS, COLOR_FS), q = PIPE(PLACE_VS, TEXTURE_FS);
    vertex_input(&p);
    p.fs = 0, p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline whole = build(&p, &clear), part = 0;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkDescriptorSet set = descriptors(l, 1, type);
    VkDescriptorImageInfo ii = {part_sampler(VK_FILTER_NEAREST), depths, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    vkUpdateDescriptorSets(dev, 1, &(VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii}, 0, 0);
    part_place(&q, l);
    VkPipeline shown[SHADOW_DOWN][SHADOW_ACROSS]; // each one a part of the image, with a pixel for each texel
    for (int i = 0; i < SHADOW_DOWN * SHADOW_ACROSS; i++) {
        q.view = (VkViewport){-(float)(i % SHADOW_ACROSS * W), -(float)(i / SHADOW_ACROSS * H), SHADOW_W, SHADOW_H, 0, 1};
        shown[i / SHADOW_ACROSS][i % SHADOW_ACROSS] = build(&q, &look);
    }
    struct buffer vb = buffer(SHADOW_RECTS * 6 * sizeof(struct vertex), VERTICES, 0), square = buffer(sizeof corners, VERTICES, corners);
    for (int round = 0; round < 6 && !failures; round++) {
        begin();
        for (int i = 0; i < SHADOW_W * SHADOW_H && round % 3 == 0; i++) shadow_want[i / SHADOW_W][i % SHADOW_W] = 1;
        for (int n = roll(3), first = round % 3 == 0; n >= 0; n--, first = 0) { // the others keep what is there
            if (round) move(z, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            enter(first ? &clear : &keep);
            use(whole);
            shadow_rects(&vb, &used, roll(6), SHADOW_W, SHADOW_H);
            leave();
        }
        if (smaller && round > 1) {
            if (!part) small = part_of(keep, 110, 75), part = build(&p, &small);
            move(z, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
            enter(&small);
            use(part);
            shadow_rects(&vb, &used, 1 + roll(3), (int)small.w, (int)small.h);
            leave();
        }
        for (int i = 0; i < SHADOW_DOWN * SHADOW_ACROSS; i++) {
            int left = i % SHADOW_ACROSS * W, top = i / SHADOW_ACROSS * H;
            if (i) begin();
            move(z, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            enter(&look);
            whole_target(shown[i / SHADOW_ACROSS][i % SHADOW_ACROSS], q.layout, set, &square);
            leave();
            run();
            for (int y = top; y < top + H && y < SHADOW_H; y++)
                for (int x = left; x < left + W && x < SHADOW_W; x++) memcpy(t->want[y - top][x - left], (color){shadow_want[y][x], 0, 0, 1}, sizeof(color));
            char text[80];
            snprintf(text, sizeof text, "the depths from %d,%d on in round %d", left, top, round);
            compare(t, text);
        }
    }
}

static void add_shadows(void) {
    for (int i = 0; i < 2 * DEPTHS; i++) add(shadow_image, i, "shadow-%s%s", depth_formats[i % DEPTHS].name, i < DEPTHS ? "" : "-smaller");
}
