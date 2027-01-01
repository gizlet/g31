// Passes of several steps, with images that they use in part or not at all, and the pipelines
// and samplers that go with them. A part of vkcheck.c.

// The images of a pass, and what its steps do with them. They have numbers from one on, zero
// stands for none.
enum { PLAN_IMAGES = 6, PLAN_STEPS = 3 };
struct plan {
    struct { struct image *t; VkImageView v; int loads, keeps; VkClearValue clear; } of[PLAN_IMAGES]; // one with `keeps` is cleared within the area only
    struct { int color[2], colors, z, input[2], resolve; } step[PLAN_STEPS];
    int steps, again; // the second: a step reads what it has drawn
    uint32_t w, h, layers;
    struct pass pass; // in its current step
};
static PFN_vkCmdNextSubpass vkCmdNextSubpass;

static VkAttachmentReference place_of(int n, VkImageLayout l) {
    return n ? (VkAttachmentReference){(uint32_t)n - 1, l} : (VkAttachmentReference){VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED};
}
static VkImageLayout home(const struct image *t) {
    return t->aspect & VK_IMAGE_ASPECT_COLOR_BIT ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
}
static void realize(struct plan *p) {
    enum { WRITES = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
           WRITERS = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT };
    NEED(vkCmdNextSubpass)
    VkAttachmentDescription d[PLAN_IMAGES];
    VkImageView views[PLAN_IMAGES];
    VkAttachmentReference colors[PLAN_STEPS][2], inputs[PLAN_STEPS][2], ends[PLAN_STEPS][2], depths[PLAN_STEPS];
    VkSubpassDescription s[PLAN_STEPS];
    VkSubpassDependency waits[2 * PLAN_STEPS];
    uint32_t images = 0, count = 0;
    for (; images < PLAN_IMAGES && p->of[images].t; images++) {
        struct image *t = p->of[images].t;
        int loads = p->of[images].loads, stencil = !!(t->aspect & VK_IMAGE_ASPECT_STENCIL_BIT);
        VkAttachmentLoadOp op = loads ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        d[images] = (VkAttachmentDescription){.format = t->f->f, .samples = (VkSampleCountFlagBits)t->samples, .loadOp = op, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .stencilLoadOp = stencil ? op : VK_ATTACHMENT_LOAD_OP_DONT_CARE, .stencilStoreOp = stencil ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_DONT_CARE,
            .initialLayout = loads || p->of[images].keeps ? home(t) : VK_IMAGE_LAYOUT_UNDEFINED, .finalLayout = home(t)};
        views[images] = p->of[images].v ? p->of[images].v : t->v;
    }
    for (int k = 0; k < p->steps; k++) {
        const int *c = p->step[k].color, *in = p->step[k].input, z = p->step[k].z;
        int reads_depth = z && (z == in[0] || z == in[1]);
        for (int i = 0; i < 2; i++) {
            int reads = c[i] && (c[i] == in[0] || c[i] == in[1]), own = in[i] && (in[i] == c[0] || in[i] == c[1]);
            int color = in[i] && p->of[in[i] - 1].t->aspect & VK_IMAGE_ASPECT_COLOR_BIT;
            colors[k][i] = place_of(c[i], reads ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            inputs[k][i] = place_of(in[i], own ? VK_IMAGE_LAYOUT_GENERAL : color ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
            ends[k][i] = place_of(i ? 0 : p->step[k].resolve, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        }
        depths[k] = place_of(z, reads_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        s[k] = (VkSubpassDescription){.colorAttachmentCount = (uint32_t)p->step[k].colors, .pColorAttachments = colors[k], .pDepthStencilAttachment = &depths[k],
            .inputAttachmentCount = in[1] ? 2 : !!in[0], .pInputAttachments = inputs[k], .pResolveAttachments = p->step[k].resolve ? ends[k] : 0};
        VkSubpassDependency w = {(uint32_t)k, (uint32_t)k, WRITERS, WRITERS | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, WRITES,
            WRITES | VK_ACCESS_INPUT_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT};
        if (k) w.srcSubpass--, waits[count++] = w, w.srcSubpass++;
        w.dstStageMask = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, w.dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT;
        if (p->again) waits[count++] = w;
    }
    if (!p->w) p->w = W, p->h = H;
    p->layers += !p->layers;
    p->pass = (struct pass){.w = p->w, .h = p->h};
    VkRenderPassCreateInfo i = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = images, .pAttachments = d, .subpassCount = (uint32_t)p->steps, .pSubpasses = s,
        .dependencyCount = count, .pDependencies = waits};
    must(vkCreateRenderPass(dev, &i, 0, &p->pass.rp), "vkCreateRenderPass");
    VkFramebufferCreateInfo f = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = p->pass.rp, .attachmentCount = images, .pAttachments = views,
        .width = p->w, .height = p->h, .layers = p->layers};
    must(vkCreateFramebuffer(dev, &f, 0, &p->pass.fb), "vkCreateFramebuffer");
}
// What pipelines have to know of a step.
static struct pass step_of(const struct plan *p, int k) {
    struct pass r = p->pass;
    const int *c = p->step[k].color, any = c[0] ? c[0] : c[1] ? c[1] : p->step[k].z;
    r.step = (uint32_t)k, r.colors = p->step[k].colors, r.samples = any ? p->of[any - 1].t->samples : 1;
    return r;
}
static void fill_area(struct image *t, VkRect2D a, const color c) {
    fill(t, a.offset.x, a.offset.y, a.offset.x + (int)a.extent.width, a.offset.y + (int)a.extent.height, c);
}
static const VkRect2D ALL = {{0, 0}, {W, H}};
static void set_off(struct plan *p, VkRect2D area) {
    VkClearValue v[PLAN_IMAGES];
    uint32_t n = 0;
    for (; n < PLAN_IMAGES && p->of[n].t; n++) {
        struct image *t = p->of[n].t;
        v[n] = p->of[n].clear, t->at = home(t);
        if (!p->of[n].loads && t->aspect & VK_IMAGE_ASPECT_COLOR_BIT) fill_area(t, area, v[n].color.float32);
    }
    p->pass.step = 0;
    VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = p->pass.rp, .framebuffer = p->pass.fb, .renderArea = area, .clearValueCount = n, .pClearValues = v};
    vkCmdBeginRenderPass(cmd, &b, split ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE);
    if (split) go_in(part(), &p->pass, 1, 0);
}
static void next_step(struct plan *p) {
    if (outer) {
        VkCommandBuffer c = go_out();
        vkCmdExecuteCommands(cmd, 1, &c);
    }
    vkCmdNextSubpass(cmd, split ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE);
    p->pass.step++;
    if (split) go_in(part(), &p->pass, 1, 0);
}
static VkImageView aspect_view(const struct image *t, VkImageAspectFlags aspect) {
    VkImageViewCreateInfo i = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->i, .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = t->f->f, .subresourceRange = {aspect, 0, 1, 0, 1}};
    VkImageView v;
    must(vkCreateImageView(dev, &i, 0, &v), "vkCreateImageView");
    return v;
}
static void lay_view(VkDescriptorSet s, uint32_t slot, VkDescriptorType type, VkImageView v, VkImageLayout l, VkSampler sampler) {
    VkDescriptorImageInfo ii = {sampler, v, l};
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = slot, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
}
#define INPUTS VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT
#define TEXTURES VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
#define IN_FRAGMENTS VK_SHADER_STAGE_FRAGMENT_BIT
#define RGBA_OF(...) .clear.color.float32 = {__VA_ARGS__}

// Each rectangle adds its color to what is there already.
enum { OWN_CLEARED, OWN_LOADED, OWN_AREA, OWN_TWICE, OWN_WAYS };
static const char *const own_ways[] = {"", "-loaded", "-area", "-steps"};
static void own_color(int how) {
    static const int boxes[6][4] = {{0, 0, 40, 40}, {8, 8, 30, 50}, {20, 4, 64, 36}, {0, 30, 64, 64}, {16, 16, 48, 48}, {3, 5, 61, 59}};
    struct image *t = image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
    struct plan p = {.of = {{.t = t, .loads = how == OWN_LOADED, .keeps = how == OWN_AREA, RGBA_OF(0.2f, 0.2f, 0.2f, 1)}}, .steps = how == OWN_TWICE ? 2 : 1, .again = 1,
        .step = {{.color = {1}, .colors = 1, .input = {1}}, {.color = {1}, .colors = 1, .input = {1}}}};
    realize(&p);
    VkDescriptorSetLayout l = set_layout(1, INPUTS, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 1, INPUTS);
    lay_view(set, 0, INPUTS, t->v, VK_IMAGE_LAYOUT_GENERAL, 0);
    struct pipe adds = PIPE(PUSH_VS, ADD_INPUT_FS);
    part_place(&adds, l);
    adds.layout = layout_with(l, 1);
    VkPipeline pipeline[2];
    const VkRect2D area = how == OWN_AREA ? (VkRect2D){{12, 4}, {44, 50}} : ALL;
    adds.clip = area;
    for (int k = 0; k < p.steps; k++) {
        struct pass s = step_of(&p, k);
        pipeline[k] = build(&adds, &s);
    }
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    struct pass before = make_pass(t, 0, 0, 0);
    for (int round = 0; round < 2; round++) {
        begin();
        enter_with(&before, (color){0, 0.4f, 0.1f, 1}, 1, 0);
        leave();
        set_off(&p, area);
        for (int i = 0; i < 6; i++) {
            if (i == 3 && how == OWN_TWICE) next_step(&p);
            color c = {(float)(i * 3 % 7 * 5) / 255, (float)(i * 5 % 7 * 4) / 255, (float)((i + round) % 4 * 9) / 255, 0};
            const int *b = boxes[i];
            use(pipeline[i >= 3 && how == OWN_TWICE]);
            bind(0, &vb, 0);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, adds.layout, 0, 1, &set, 0, 0);
            VkMemoryBarrier m = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, .dstAccessMask = VK_ACCESS_INPUT_ATTACHMENT_READ_BIT};
            if (i && (i != 3 || how != OWN_TWICE)) // the clear of the pass is there without one
                vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_DEPENDENCY_BY_REGION_BIT, 1, &m, 0, 0, 0, 0);
            push(adds.layout, b[0], b[1], b[2], b[3], c, 0.5f);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            for (int y = b[1]; y < b[3]; y++)
                for (int x = b[0]; x < b[2]; x++)
                    for (int k = 0; k < 3; k++)
                        if (x >= area.offset.x && x < area.offset.x + (int)area.extent.width && y >= area.offset.y && y < area.offset.y + (int)area.extent.height) t->want[y][x][k] += c[k];
        }
        leave();
        run();
        compare(t, "the sum");
    }
}

// The second step shows the depth and the stencil of the first one.
static void depth_inputs(int arg) {
    const struct format *f = &depth_formats[arg % DEPTHS];
    int tested = arg / DEPTHS, stencil = f->f == VK_FORMAT_D24_UNORM_S8_UINT;
    struct image *z = depth_image(f, VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT), *c = target(&formats[RGBA8]), *seen = target(&formats[RGBA8]);
    struct plan p = {.of = {{.t = c, RGBA_OF(0, 0, 1, 1)}, {.t = z, .clear.depthStencil = {0.75f, 51}}, {.t = seen, RGBA_OF(0.5f, 0.5f, 0.5f, 1)}}, .steps = 2,
        .step = {{.color = {1}, .colors = 1, .z = 2}, {.color = {3}, .colors = 1, .z = tested ? 2 : 0, .input = {0, 2}}}};
    realize(&p);
    struct pass first = step_of(&p, 0), second = step_of(&p, 1);
    struct pipe draws = PIPE(RECT_VS, COLOR_FS), shows = PIPE(RECT_VS, DEPTH_INPUT_FS);
    if (stencil) shows.fs = STENCIL_INPUT_FS, shows.fs_size = sizeof STENCIL_INPUT_FS;
    vertex_input(&draws), vertex_input(&shows);
    draws.ds.depthTestEnable = draws.ds.depthWriteEnable = 1, draws.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    if (stencil) {
        VkStencilOpState marks = {.passOp = VK_STENCIL_OP_REPLACE, .compareOp = VK_COMPARE_OP_ALWAYS, .compareMask = 255, .writeMask = 255, .reference = 204};
        draws.ds.stencilTestEnable = 1, draws.ds.front = draws.ds.back = marks;
    }
    shows.ds.depthTestEnable = (VkBool32)tested, shows.ds.depthCompareOp = VK_COMPARE_OP_GREATER;
    VkDescriptorSetLayout l = set_layout(1 + stencil, INPUTS, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 1 + stencil, INPUTS);
    lay_view(set, 0, INPUTS, aspect_view(z, VK_IMAGE_ASPECT_DEPTH_BIT), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, 0);
    if (stencil) lay_view(set, 1, INPUTS, aspect_view(z, VK_IMAGE_ASPECT_STENCIL_BIT), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, 0);
    shows.layout = layout(l);
    VkPipeline draw = build(&draws, &first), show = build(&shows, &second);
    for (int round = 0; round < 2; round++) {
        static const color red = {1, 0, 0, 1};
        begin();
        set_off(&p, ALL);
        fill(seen, 0, 0, W, H, (color){0.75f, stencil ? 0.2f : 0, 0, 1});
        use(draw);
        rect(8, 8 * round, 40, 40, red, 0.25f), fill(seen, 8, 8 * round, 40, 40, (color){0.25f, stencil ? 0.8f : 0, 0, 1});
        rect(20, 30, 64, 60, red, 0.6f), fill(seen, 20, 40, 64, 60, (color){0.6f, stencil ? 0.8f : 0, 0, 1});
        fill(seen, 40, 30, 64, 40, (color){0.6f, stencil ? 0.8f : 0, 0, 1});
        rect(0, 0, 64, 8, red, 0.9f); // behind all
        next_step(&p);
        use(show);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shows.layout, 0, 1, &set, 0, 0);
        rect(0, 0, W, H, red, 0.5f); // tested: only in front of what is further away
        if (tested)
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++)
                    if (seen->want[y][x][0] >= 0.5f) memcpy(seen->want[y][x], (color){0.5f, 0.5f, 0.5f, 1}, sizeof(color));
        leave();
        run();
        compare(seen, "depth and stencil");
    }
}

// A later pass looks at both as textures, after a pass and after clears.
static void looked_through(int arg) {
    PFN_vkCmdClearDepthStencilImage clears;
    if (!(clears = (PFN_vkCmdClearDepthStencilImage)vkGetDeviceProcAddr(dev, "vkCmdClearDepthStencilImage"))) skip("no clears of depths");
    struct image *z = depth_image(&depth_formats[1], VK_IMAGE_USAGE_SAMPLED_BIT | (arg ? VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0)), *seen = target(&formats[RGBA8]);
    struct pass first = make_pass(0, 0, z, 0), second = make_pass(seen, 0, 0, 0);
    struct pipe draws = PIPE(RECT_VS, COLOR_FS), shows = PIPE(RECT_VS, STENCIL_FS);
    vertex_input(&draws), vertex_input(&shows);
    draws.ds.depthTestEnable = draws.ds.depthWriteEnable = draws.ds.stencilTestEnable = 1, draws.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    draws.ds.front = draws.ds.back = (VkStencilOpState){.passOp = VK_STENCIL_OP_REPLACE, .compareOp = VK_COMPARE_OP_ALWAYS, .compareMask = 255, .writeMask = 255, .reference = 204};
    VkDescriptorSetLayout l = set_layout(2, TEXTURES, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 2, TEXTURES);
    VkSampler s = part_sampler(VK_FILTER_NEAREST);
    for (int i = 0; i < 2; i++) lay_view(set, (uint32_t)i, TEXTURES, aspect_view(z, i ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT), VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL, s);
    shows.layout = layout(l);
    VkPipeline draw = build(&draws, &first), show = build(&shows, &second);
    for (int round = 0; round < 3; round++) {
        begin();
        float far = 0.75f, mark = 0.2f;
        if (round < 2) {
            enter_with(&first, GRAY, far, 51);
            use(draw);
            rect(8, 8 * round, 40, 40, GRAY, 0.25f);
            leave();
        } else if (arg) {
            far = 0.5f, mark = 0.4f;
            move(z, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            clears(cmd, z->i, z->at, &(VkClearDepthStencilValue){far, 102}, 1, &(VkImageSubresourceRange){z->aspect, 0, 1, 0, 1});
        }
        if (round == 2 && !arg) {
            run();
            break;
        }
        move(z, VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        enter(&second);
        use(show);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shows.layout, 0, 1, &set, 0, 0);
        rect(0, 0, W, H, GRAY, 0.5f);
        leave();
        run();
        fill(seen, 0, 0, W, H, (color){far, mark, mark, 1});
        if (round < 2) fill(seen, 8, 8 * round, 40, 40, (color){0.25f, 0.8f, 0.8f, 1});
        compare(seen, round < 2 ? "after a pass" : "after a clear");
    }
}

// One of two outputs of the shader goes nowhere.
static void empty_slot(int which) {
    struct image *t = target(&formats[RGBA8]);
    struct plan p = {.of = {{.t = t, RGBA_OF(0.2f, 0.2f, 0.2f, 1)}}, .steps = 1, .step = {{.color = {which, !which}, .colors = 2}}};
    realize(&p);
    struct pass s = step_of(&p, 0);
    struct pipe draws = PIPE(RECT_VS, COLOR2_FS);
    vertex_input(&draws);
    draws.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD, 15};
    VkPipeline draw = build(&draws, &s);
    begin();
    set_off(&p, ALL);
    use(draw);
    rect(4, 10, 50, 40, (color){0.6f, 0.1f, 0.9f, 1}, 0.5f);
    fill(t, 4, 10, 50, 40, which ? (color){0.6f, 0.1f, 0.9f, 1} : (color){0.1f, 0.6f, 0.9f, 1});
    rect(30, 20, 60, 60, (color){1, 0, 0, 0.5f}, 0.5f);
    for (int y = 20; y < 60; y++)
        for (int x = 30; x < 60; x++) {
            const color c = {which ? 1 : 0, which ? 0 : 1, 0, 1};
            float *w = t->want[y][x];
            for (int i = 0; i < 3; i++) w[i] = (w[i] + c[i]) / 2;
            w[3] = 0.5f;
        }
    VkClearAttachment a[2] = {{VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color.float32 = {0, 1, 0, 1}}}, {VK_IMAGE_ASPECT_COLOR_BIT, 1, {.color.float32 = {0, 1, 1, 1}}}};
    vkCmdClearAttachments(cmd, 2, a, 1, &(VkClearRect){{{0, 48}, {20, 16}}, 0, 1});
    fill(t, 0, 48, 20, 64, which ? (color){0, 1, 0, 1} : (color){0, 1, 1, 1});
    leave();
    run();
    compare(t, "the image");
}

// Images that no step uses keep what they have.
static void unused_images(int arg) {
    (void)arg;
    struct image *t = target(&formats[RGBA8]), *other = target(&formats[BGRA8]), *small = image_in(0, &formats[RGBA8], W, H, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 4), *z = depth_image(&depth_formats[0], 0);
    struct pass before = make_pass(other, 0, 0, 0);
    struct plan p = {.of = {{.t = other, .loads = 1}, {.t = t, RGBA_OF(0, 0, 1, 1)}, {.t = small, RGBA_OF(1, 1, 1, 1)}, {.t = z, .clear.depthStencil = {1, 0}}}, .steps = 1,
        .step = {{.color = {2}, .colors = 1}}};
    realize(&p);
    struct pass s = step_of(&p, 0);
    struct pipe draws = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&draws);
    VkPipeline draw = build(&draws, &before), more = build(&draws, &s);
    begin();
    enter(&before);
    use(draw);
    rect(10, 10, 30, 50, (color){1, 0.4f, 0, 1}, 0.5f), fill(other, 10, 10, 30, 50, (color){1, 0.4f, 0, 1});
    leave();
    set_off(&p, ALL);
    use(more);
    rect(20, 0, 64, 20, (color){0, 0.8f, 0, 1}, 0.5f), fill(t, 20, 0, 64, 20, (color){0, 0.8f, 0, 1});
    leave();
    run();
    compare(t, "the image in use");
    compare(other, "the image without a use");
}

// The framebuffer takes the first 40 pixels of 24 rows only.
enum { LARGE_COLOR, LARGE_DEPTH, LARGE_INPUT, LARGE_KINDS };
static const char *const large_kinds[] = {"color", "depth", "input"};
static void large_images(int arg) {
    int kind = arg % LARGE_KINDS, late = arg / LARGE_KINDS; // late: the framebuffer comes after the first picture
    enum { SMALL_W = 40, SMALL_H = 24 };
    VkImageUsageFlags moved = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    struct image *t = image(&formats[RGBA8], moved | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, 1), *z = kind == LARGE_DEPTH ? depth_image(&depth_formats[1], 0) : 0, *to = kind == LARGE_INPUT ? target(&formats[BGRA8]) : 0;
    struct pass whole = make_pass(t, 0, z, 0), again = make_pass(t, 0, z, 1), other = {0};
    if (to) other = make_pass(to, 0, 0, 0);
    struct plan p = {.of = {{.t = t, .loads = 1}, {.t = z ? z : to, .loads = 1}}, .steps = to ? 2 : 1, .w = SMALL_W, .h = SMALL_H,
        .step = {{.color = {1}, .colors = 1, .z = z ? 2 : 0}, {.color = {2}, .colors = 1, .input = {1}}}};
    struct pipe draws = PIPE(RECT_VS, COLOR_FS), adds = PIPE(PUSH_VS, ADD_INPUT_FS);
    vertex_input(&draws);
    draws.ds.depthTestEnable = draws.ds.depthWriteEnable = !!z, draws.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    draws.view = adds.view = (VkViewport){0, 0, W, H, 0, 1};
    VkPipeline draw = build(&draws, &whole), sum = 0;
    VkDescriptorSet set = 0;
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    if (!late) realize(&p);
    static const color blue = {0.1f, 0.2f, 0.9f, 1}, red = {0.7f, 0, 0.1f, 1}, green = {0, 0.5f, 0.3f, 1};
    begin();
    enter(&whole);
    use(draw);
    rect(30, 4, 60, 60, blue, 0.4f), fill(t, 30, 4, 60, 60, blue);
    leave();
    if (to) enter(&other), leave();
    run();
    if (late) realize(&p);
    struct pass first = step_of(&p, 0);
    VkPipeline small = build(&draws, &first);
    if (to) {
        struct pass second = step_of(&p, 1);
        VkDescriptorSetLayout l = set_layout(1, INPUTS, IN_FRAGMENTS);
        set = descriptors(l, 1, INPUTS);
        lay_view(set, 0, INPUTS, t->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0);
        part_place(&adds, l);
        adds.layout = layout_with(l, 1);
        sum = build(&adds, &second);
    }
    for (int round = 0; round < 2; round++) {
        begin();
        set_off(&p, (VkRect2D){{0, 0}, {SMALL_W, SMALL_H}});
        use(small);
        int x = 4 + round * 20, behind = z ? 30 : SMALL_W;
        rect(x, 10, W, H, red, 0.6f), fill(t, x, 10, behind, SMALL_H, red); // where the other one is not in front
        if (to) {
            next_step(&p);
            use(sum);
            bind(0, &vb, 0);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, adds.layout, 0, 1, &set, 0, 0);
            push(adds.layout, 2, 2, W, H, (color){0.1f, 0.1f, 0.1f, 0}, 0.5f);
            vkCmdDraw(cmd, 6, 1, 0, 0);
            for (int y = 2; y < SMALL_H; y++)
                for (int i = 2; i < SMALL_W; i++)
                    for (int k = 0; k < 4; k++) to->want[y][i][k] = t->want[y][i][k] + (k < 3 ? 0.1f : 0);
        }
        leave();
        run();
        compare(t, round ? "after the second pass" : "after the first pass");
        if (to) compare(to, "what the second step adds");
    }
    begin(); // and the whole image again
    enter(&again);
    use(draw);
    rect(0, 20, 64, 30, green, 0.5f);
    fill(t, 0, 20, z ? 30 : 64, 30, green);
    if (z) fill(t, 60, 20, 64, 30, green);
    leave();
    run();
    compare(t, "a pass over all of it");
}

// A pass clears all layers of its images. Draws go to the first one.
static void pass_layers(int with_depth) {
    enum { LAYERS = 3 };
    struct parts *p = parts_of(&formats[RGBA8], LAYERS, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    struct image *t = p->one[0][0], *seen = target(&formats[RGBA8]), *z = 0;
    struct plan q = {.of = {{.t = t, .v = part_view(p->i, t->f, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 0, 1, 0, LAYERS), RGBA_OF(0.2f, 0.4f, 0.6f, 1)}}, .steps = 1, .layers = LAYERS, .step = {{.color = {1}, .colors = 1}}};
    if (with_depth) {
        VkFormat f = depth_formats[1].f;
        z = calloc(1, sizeof *z);
        *z = (struct image){.f = &depth_formats[1], .w = W, .h = H, .samples = 1, .aspect = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT};
        VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f, .extent = {W, H, 1}, .mipLevels = 1, .arrayLayers = LAYERS, .samples = 1,
            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT};
        must(vkCreateImage(dev, &c, 0, &z->i), "vkCreateImage");
        VkMemoryRequirements need;
        vkGetImageMemoryRequirements(dev, z->i, &need);
        z->m = back(&need, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &z->m_at);
        must(vkBindImageMemory(dev, z->i, z->m, z->m_at), "vkBindImageMemory");
        VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = z->i, .viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY, .format = f, .subresourceRange = {z->aspect, 0, 1, 0, LAYERS}};
        must(vkCreateImageView(dev, &v, 0, &z->v), "vkCreateImageView");
        q.of[1].t = z, q.of[1].clear.depthStencil = (VkClearDepthStencilValue){0.5f, 0}, q.step[0].z = 2;
    }
    realize(&q);
    struct pass s = step_of(&q, 0);
    struct pipe draws = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&draws);
    draws.ds.depthTestEnable = !!z, draws.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline draw = build(&draws, &s);
    static color want[LAYERS][H][W];
    begin();
    set_off(&q, ALL);
    for (int k = 0; k < LAYERS; k++) memcpy(want[k], t->want, sizeof want[k]);
#define IN_LAYER(k, x0, y0, x1, y1, ...) \
    for (int y = y0; y < y1; y++) for (int x = x0; x < x1; x++) memcpy(want[k][y][x], (color){__VA_ARGS__}, sizeof(color));
    use(draw);
    rect(0, 0, 20, 30, (color){1, 0, 0, 1}, 0.25f);
    IN_LAYER(0, 0, 0, 20, 30, 1, 0, 0, 1)
    VkClearAttachment a = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color.float32 = {0, 1, 0, 1}}};
    VkClearRect r[2] = {{{{10, 10}, {20, 20}}, 1, 2}, {{{40, 4}, {8, 50}}, 0, 2}};
    vkCmdClearAttachments(cmd, 1, &a, 2, r);
    for (int k = 1; k < 3; k++) IN_LAYER(k, 10, 10, 30, 30, 0, 1, 0, 1)
    for (int k = 0; k < 2; k++) IN_LAYER(k, 40, 4, 48, 54, 0, 1, 0, 1)
    rect(44, 0, 60, 30, (color){0, 0, 1, 1}, 0.25f);
    IN_LAYER(0, 44, 0, 60, 30, 0, 0, 1, 1)
    rect(0, 50, 64, 64, (color){1, 1, 1, 1}, 0.75f); // behind the depth, if there is one
    if (!z) IN_LAYER(0, 0, 50, 64, 64, 1, 1, 1, 1)
    leave();
    run();
    for (int k = 0; k < LAYERS; k++) {
        begin();
        turn(p, 0, 1, k, 1, k ? VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL : t->at, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        move(seen, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkImageCopy c = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, (uint32_t)k, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {W, H, 1}};
        vkCmdCopyImage(cmd, p->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, seen->i, seen->at, 1, &c);
        sync_all();
        run();
        memcpy(seen->want, want[k], sizeof want[k]);
        compare(seen, (const char *[]){"the first layer", "the second layer", "the third layer"}[k]);
    }
}

// Nothing to draw on, only samples to count.
static void no_images(int four) {
    if (four && !(about.limits.framebufferNoAttachmentsSampleCounts & 4)) skip("no four samples without images");
    struct plan p = {.steps = 1, .w = 50, .h = 40};
    realize(&p);
    struct pass s = step_of(&p, 0);
    s.samples = four ? 4 : 1;
    struct pipe draws = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&draws);
    draws.view = (VkViewport){0, 0, W, H, 0, 1};
    VkPipeline draw = build(&draws, &s);
    VkQueryPool q = counters(2);
    begin();
    vkCmdResetQueryPool(cmd, q, 0, 2);
    set_off(&p, (VkRect2D){{0, 0}, {50, 40}});
    use(draw);
    count_from(q, 0);
    rect(10, 10, 30, 20, GRAY, 0.5f);
    rect(44, 34, 64, 64, GRAY, 0.5f);
    vkCmdEndQuery(cmd, q, 0);
    count_from(q, 1);
    vkCmdEndQuery(cmd, q, 1);
    leave();
    run();
    uint64_t got[2] = {7, 7}, want = (200 + 36) * (four ? 4 : 1);
    must(vkGetQueryPoolResults(dev, q, 0, 2, sizeof got, got, 8, VK_QUERY_RESULT_64_BIT), "vkGetQueryPoolResults");
    if (!same_count(got[0], want) || got[1]) fail("%u and %u samples, not %u and 0", (unsigned)got[0], (unsigned)got[1], (unsigned)want);
}

// The first step has four samples in each pixel and leaves their average too. The second one
// looks at the single samples.
static void sampled_steps(int apart) {
    struct image *m = image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT, 4), *t = target(&formats[RGBA8]), *seen = target(&formats[RGBA8]);
    struct plan p = {.of = {{.t = m, RGBA_OF(0.2f, 0.2f, 0.2f, 1)}, {.t = t}, {.t = seen}}, .steps = 2, .step = {{.color = {1}, .colors = 1, .resolve = 2}, {.color = {3}, .colors = 1, .input = {1}}}};
    realize(&p);
    struct pass first = step_of(&p, 0), second = step_of(&p, 1);
    struct pipe draws = PIPE(RECT_VS, COLOR_FS), shows = PIPE(RECT_VS, SAMPLE_INPUT_FS);
    vertex_input(&draws), vertex_input(&shows);
    VkPipeline draw[4], show;
    for (int s = 0; s < 4; s++) draws.mask = apart ? 1u << s : 15, draw[s] = build(&draws, &first);
    VkDescriptorSetLayout l = set_layout(1, INPUTS, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 1, INPUTS);
    lay_view(set, 0, INPUTS, m->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0);
    shows.layout = layout(l);
    show = build(&shows, &second);
    static color sample[4][H][W];
    for (int round = 0; round < 2; round++) {
        begin();
        set_off(&p, ALL);
        for (int s = 0; s < 4; s++) fill(t, 0, 0, W, H, GRAY), memcpy(sample[s], t->want, sizeof sample[s]);
        for (int i = 0; i < 4; i++) {
            color c;
            part_color(8 * round + i, c);
            use(draw[i]);
            rect(4 * i, 10 * i, 40 + 6 * i, 40 + 6 * i, c, 0.5f);
            for (int s = 0; s < 4; s++)
                for (int y = 10 * i; y < 40 + 6 * i; y++)
                    for (int x = 4 * i; x < 40 + 6 * i; x++)
                        if (!apart || s == i) memcpy(sample[s][y][x], c, sizeof c);
        }
        next_step(&p);
        use(show);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, shows.layout, 0, 1, &set, 0, 0);
        rect(0, 0, W, H, GRAY, 0.5f);
        leave();
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++)
                for (int k = 0; k < 4; k++) {
                    t->want[y][x][k] = (sample[0][y][x][k] + sample[1][y][x][k] + sample[2][y][x][k] + sample[3][y][x][k]) / 4;
                    seen->want[y][x][k] = sample[x / 4 % 4][y][x][k];
                }
        compare(t, "the average");
        compare(seen, "single samples");
    }
}

// The area of a pass holds for all its steps.
static void area_of_steps(int with_depth) {
    struct image *a = image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_INPUT_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1), *b = target(&formats[BGRA8]);
    struct image *z = with_depth ? depth_image(&depth_formats[1], 0) : 0;
    struct pass before = make_pass(a, b, z, 0);
    struct plan p = {.of = {{.t = a, .keeps = 1, RGBA_OF(0, 0, 0.5f, 1)}, {.t = b, .keeps = 1, RGBA_OF(0.5f, 0, 0, 1)}, {.t = z, .keeps = 1, .clear.depthStencil = {0.5f, 0}}}, .steps = 2,
        .step = {{.color = {1}, .colors = 1, .z = z ? 3 : 0}, {.color = {2}, .colors = 1, .z = z ? 3 : 0, .input = {1}}}};
    realize(&p);
    struct pass first = step_of(&p, 0), second = step_of(&p, 1);
    struct pipe draws = PIPE(RECT_VS, COLOR_FS), adds = PIPE(PUSH_VS, ADD_INPUT_FS);
    vertex_input(&draws);
    draws.ds.depthTestEnable = adds.ds.depthTestEnable = draws.ds.depthWriteEnable = !!z, draws.ds.depthCompareOp = adds.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkDescriptorSetLayout l = set_layout(1, INPUTS, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 1, INPUTS);
    lay_view(set, 0, INPUTS, a->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, 0);
    part_place(&adds, l);
    adds.layout = layout_with(l, 1);
    const VkRect2D area = {{9, 5}, {40, 42}};
    draws.clip = adds.clip = area;
    VkPipeline draw = build(&draws, &first), sum = build(&adds, &second);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    begin();
    enter(&before);
    leave();
    set_off(&p, area);
    use(draw);
    rect(0, 0, 30, 30, (color){0, 0.5f, 0, 1}, 0.3f), fill(a, 9, 5, 30, 30, (color){0, 0.5f, 0, 1});
    next_step(&p);
    use(sum);
    bind(0, &vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, adds.layout, 0, 1, &set, 0, 0);
    push(adds.layout, 0, 20, W, H, (color){0.3f, 0.1f, 0.1f, 0}, 0.4f); // behind the one of the first step
    vkCmdDraw(cmd, 6, 1, 0, 0);
    for (int y = 20; y < 47; y++)
        for (int x = 9; x < 49; x++)
            for (int k = 0; k < 4; k++)
                if (!z || x >= 30 || y >= 30) b->want[y][x][k] = a->want[y][x][k] + (const color){0.3f, 0.1f, 0.1f, 0}[k];
    leave();
    run();
    compare(a, "the first image");
    compare(b, "the second image");
}

// Each step has one color more than the one before, up to eight, and then one less. The tiles
// of many colors are smaller than the blocks of compressed images. Only parts are cleared, so
// that the rest has to stay.
static void growing_steps(int apart) { // with a pass for each step
    enum { MANY = 8, STEPS = 2 * MANY };
    static const color tints[] = {{0, 1, 1, 0}, {1, 0, 0, 1}, {0.2f, 0.6f, 0.4f, 1}, {0, 0, 0, 0}, {0.8f, 0.2f, 0.6f, 1}};
    struct image *t[MANY];
    VkAttachmentDescription d[MANY];
    VkAttachmentReference r[MANY];
    VkImageView views[MANY];
    VkSubpassDescription s[STEPS];
    VkSubpassDependency waits[STEPS];
    struct pass pass[STEPS];
    NEED(vkCmdNextSubpass)
    for (int i = 0; i < MANY; i++) {
        t[i] = target(&formats[i % 3 == 1 ? RGBA16F : i % 2 ? BGRA8 : RGBA8]), views[i] = t[i]->v;
        r[i] = (VkAttachmentReference){(uint32_t)i, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        d[i] = (VkAttachmentDescription){.format = t[i]->f->f, .samples = VK_SAMPLE_COUNT_1_BIT, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE,
            .initialLayout = r[i].layout, .finalLayout = r[i].layout};
    }
    for (int k = 0; k < STEPS; k++) {
        enum { AT = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, WRITES = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT };
        s[k] = (VkSubpassDescription){.colorAttachmentCount = (uint32_t)(k < MANY ? k + 1 : STEPS - k), .pColorAttachments = r};
        waits[k] = (VkSubpassDependency){(uint32_t)k, (uint32_t)k + 1, AT, AT, WRITES, WRITES | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT, VK_DEPENDENCY_BY_REGION_BIT};
    }
    for (int k = 0; k < (apart ? STEPS : 1); k++) {
        uint32_t images = apart ? s[k].colorAttachmentCount : MANY;
        VkRenderPassCreateInfo i = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, .attachmentCount = images, .pAttachments = d, .subpassCount = apart ? 1 : STEPS, .pSubpasses = s + k,
            .dependencyCount = apart ? 0 : STEPS - 1, .pDependencies = waits};
        pass[k] = (struct pass){.w = W, .h = H};
        must(vkCreateRenderPass(dev, &i, 0, &pass[k].rp), "vkCreateRenderPass");
        VkFramebufferCreateInfo f = {.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, .renderPass = pass[k].rp, .attachmentCount = images, .pAttachments = views, .width = W, .height = H, .layers = 1};
        must(vkCreateFramebuffer(dev, &f, 0, &pass[k].fb), "vkCreateFramebuffer");
    }
    begin();
    for (int i = 0; i < MANY; i++) {
        struct pass first = make_pass(t[i], 0, 0, 0);
        enter_with(&first, tints[i % 5], 1, 0);
        leave();
    }
    for (int k = 0; k < STEPS; k++) {
        struct pass *now = &pass[apart ? k : 0];
        VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = now->rp, .framebuffer = now->fb, .renderArea = ALL};
        VkSubpassContents contents = split ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE;
        if (outer) {
            VkCommandBuffer c = go_out();
            vkCmdExecuteCommands(cmd, 1, &c);
        }
        if (apart || !k) vkCmdBeginRenderPass(cmd, &b, contents);
        else vkCmdNextSubpass(cmd, contents), now->step++;
        if (split) go_in(part(), now, 1, 0);
        for (int i = 0; i < (int)s[k].colorAttachmentCount; i++) {
            if ((k + i) % 3 == 1) continue;
            int x = (k * 13 + i * 17) % 44, y = (k * 7 + i * 11) % 46;
            VkClearAttachment a = {.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT, .colorAttachment = (uint32_t)i};
            VkClearRect at = {{{x, y}, {20, 18}}, 0, 1};
            memcpy(a.clearValue.color.float32, tints[(k + 2 * i) % 5], sizeof(color));
            vkCmdClearAttachments(cmd, 1, &a, 1, &at);
            fill(t[i], x, y, x + 20, y + 18, tints[(k + 2 * i) % 5]);
        }
        if (apart || k == STEPS - 1) leave();
    }
    run();
    for (int i = 0; i < MANY; i++) {
        char what[20];
        snprintf(what, sizeof what, "image %d", i);
        compare(t[i], what);
    }
}

// Passes for shadows: a large image with depths and nothing else. Each pass draws into a quarter
// of it and keeps the others.
static void shadow_parts(int arg) { // the formats, and then with a fragment shader
    enum { SIDE = 192, PASSES = 12, RECTS = 3 };
    const struct format *f = &depth_formats[arg % DEPTHS];
    if (!(can(f) & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT)) skip("%s is not a depth format here", f->name);
    struct image *z = image_in(0, f, SIDE, SIDE, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, 1);
    struct pass first = make_pass(0, 0, z, 0), next = make_pass(0, 0, z, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    VkPipeline draw[4];
    vertex_input(&p);
    if (arg < DEPTHS) p.fs = 0;
    p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    const VkRect2D quarters[4] = {{{0, 0}, {96, 96}}, {{96, 0}, {96, 96}}, {{0, 96}, {96, 96}}, {{96, 96}, {96, 96}}};
    for (int i = 0; i < 4; i++) p.clip = quarters[i], draw[i] = build(&p, &first);
    struct buffer vb = buffer(PASSES * RECTS * 6 * sizeof(struct vertex), VERTICES, 0), out = buffer(SIDE * SIDE * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    static float want[SIDE][SIDE];
    begin();
    for (int n = 0; n < PASSES; n++) {
        const VkRect2D q = quarters[n * 3 % 4];
        int left = q.offset.x, top = q.offset.y;
        struct pass *now = n ? &next : &first;
        VkClearValue v = {.depthStencil = {0.9f, 0}};
        VkRenderPassBeginInfo b = {.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, .renderPass = now->rp, .framebuffer = now->fb, .renderArea = n ? q : (VkRect2D){{0, 0}, {SIDE, SIDE}},
            .clearValueCount = 1, .pClearValues = &v};
        z->at = now->z_at;
        vkCmdBeginRenderPass(cmd, &b, split ? VK_SUBPASS_CONTENTS_SECONDARY_COMMAND_BUFFERS : VK_SUBPASS_CONTENTS_INLINE);
        if (split) go_in(part(), now, 1, 0);
        if (!n)
            for (int i = 0; i < SIDE * SIDE; i++) want[i / SIDE][i % SIDE] = 0.9f;
        if (n % 4 == 3) { // clears have no pipeline
            VkClearAttachment a = {.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT, .clearValue.depthStencil = {0.7f, 0}};
            VkClearRect r = {{{left + 9, top + 7}, {70, 50}}, 0, 1};
            vkCmdClearAttachments(cmd, 1, &a, 1, &r);
            for (int y = top + 7; y < top + 57; y++)
                for (int x = left + 9; x < left + 79; x++) want[y][x] = 0.7f;
        }
        use(draw[n * 3 % 4]);
        bind(0, &vb, 0);
        for (int i = 0; i < RECTS; i++) {
            int at = n * RECTS + i, x0 = at * 7 % 40, y0 = at * 11 % 44;
            float depth = 0.8f - (float)(at % 24) / 40;
            quad_at((struct vertex *)vb.map + 6 * at, x0, y0, x0 + 24, y0 + 20, depth, GRAY);
            vkCmdDraw(cmd, 6, 1, (uint32_t)(6 * at), 0);
            for (int y = y0 * 3; y < (y0 + 20) * 3; y++)
                for (int x = x0 * 3; x < (x0 + 24) * 3; x++)
                    if (x >= left && x < left + 96 && y >= top && y < top + 96 && depth < want[y][x]) want[y][x] = depth;
        }
        leave();
    }
    move(z, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    VkBufferImageCopy c = {.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1}, .imageExtent = {SIDE, SIDE, 1}};
    vkCmdCopyImageToBuffer(cmd, z->i, z->at, out.b, 1, &c);
    sync_all();
    run();
    int wrong = 0, fx = 0, fy = 0;
    float seen = 0;
    for (int y = 0; y < SIDE; y++)
        for (int x = 0; x < SIDE; x++) {
            uint32_t word = 0;
            float got;
            memcpy(&word, (char *)out.map + (y * SIDE + x) * f->bytes, (size_t)f->bytes);
            if (f->f == VK_FORMAT_D32_SFLOAT) memcpy(&got, &word, 4);
            else got = f->bytes == 2 ? (float)word / 65535 : (float)(word & 0xffffff) / 16777215;
            if (fabsf(got - want[y][x]) > 1e-4f && !wrong++) fx = x, fy = y, seen = got;
        }
    if (wrong) fail("%d depths are wrong, the first at %d,%d is %g instead of %g", wrong, fx, fy, seen, want[fy][fx]);
}

// Pipelines without a fragment shader, without pixels, and with a stencil test but no stencil.
enum { BARE_DEPTH, BARE_COLOR, BARE_DISCARD, BARE_STENCIL, BARES };
static const char *const bares[] = {"no-fragment-shader", "no-fragment-shader-color", "discard", "stencil-without"};
static void bare_pipelines(int how) {
    struct image *t = target(&formats[RGBA8]), *z = depth_image(&depth_formats[how == BARE_STENCIL ? 0 : 1], 0);
    struct pass depths = make_pass(0, 0, z, 0), draws = make_pass(t, 0, z, how == BARE_DEPTH), pictures = make_pass(t, 0, 0, 0);
    struct pipe first = PIPE(RECT_VS, COLOR_FS), second = first;
    vertex_input(&first), vertex_input(&second);
    first.ds.depthTestEnable = first.ds.depthWriteEnable = second.ds.depthTestEnable = 1, first.ds.depthCompareOp = VK_COMPARE_OP_LESS, second.ds.depthCompareOp = VK_COMPARE_OP_EQUAL;
    if (how < BARE_DISCARD) first.fs = 0, first.blend.colorWriteMask = 0;
    first.nothing = how == BARE_DISCARD;
    if (how == BARE_STENCIL) {
        second.ds.stencilTestEnable = 1, second.ds.depthCompareOp = VK_COMPARE_OP_LESS;
        second.ds.front = second.ds.back = (VkStencilOpState){.compareOp = VK_COMPARE_OP_NEVER, .compareMask = 255};
    }
    if (how == BARE_DISCARD) second.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline a = build(&first, how == BARE_DEPTH ? &depths : &draws), b = build(&second, &draws);
    static const color red = {1, 0, 0, 1}, blue = {0, 0, 1, 1};
    begin();
    if (how == BARE_DEPTH) {
        enter(&pictures);
        leave();
        enter(&depths);
    } else enter(&draws);
    if (how != BARE_STENCIL) use(a), rect(0, 0, 40, 40, red, 0.5f);
    if (how == BARE_DEPTH) leave(), enter(&draws);
    use(b);
    rect(20, 20, 64, 64, blue, 0.5f);
    fill(t, 20, 20, how < BARE_DISCARD ? 40 : 64, how < BARE_DISCARD ? 40 : 64, blue);
    leave();
    run();
    compare(t, "the picture");
}

// Coordinates that count texels, and those that are mirrored once.
enum { PLACED_NEAREST, PLACED_LINEAR, PLACED_BORDER, PLACED_MIRROR, PLACED_WAYS };
static const char *const placed_ways[] = {"in-texels", "in-texels-linear", "in-texels-border", "mirror-once"};
static void placed(int how) {
    enum { SIDE = 16 };
    if (how == PLACED_MIRROR) {
        static const char *const names[] = {VK_KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_EXTENSION_NAME};
        PFN_vkEnumerateDeviceExtensionProperties list = (PFN_vkEnumerateDeviceExtensionProperties)((PFN_vkGetInstanceProcAddr)dlsym(lib, "vkGetInstanceProcAddr"))(instance, "vkEnumerateDeviceExtensionProperties");
        static VkExtensionProperties all[400];
        uint32_t n = 400, found = 0;
        list(gpu, 0, &n, all);
        for (uint32_t i = 0; i < n; i++) found |= !strcmp(all[i].extensionName, names[0]);
        if (!found) skip("no " VK_KHR_SAMPLER_MIRROR_CLAMP_TO_EDGE_EXTENSION_NAME);
        extensions = names, extension_count = 1;
        open_device(VK_API_VERSION_1_0, 0);
    }
    struct image *t = target(&formats[RGBA8]), *from = image_in(0, &formats[RGBA8], SIDE, SIDE, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 1);
    static uint8_t texels[SIDE][SIDE][4];
    for (int y = 0; y < SIDE; y++)
        for (int x = 0; x < SIDE; x++) memcpy(texels[y][x], (uint8_t[]){(uint8_t)(x * 17), (uint8_t)(y * 17), (uint8_t)((x ^ y) * 16), 255}, 4);
    struct buffer b = buffer(sizeof texels, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, texels), vb = buffer(sizeof corners, VERTICES, corners);
    VkFilter filter = how == PLACED_LINEAR ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    VkSamplerAddressMode mode = how == PLACED_MIRROR ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE : how == PLACED_BORDER ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .minFilter = filter, .magFilter = filter, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .addressModeU = mode, .addressModeV = mode,
        .addressModeW = mode, .borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE, .unnormalizedCoordinates = how != PLACED_MIRROR};
    VkSampler s;
    must(vkCreateSampler(dev, &si, 0, &s), "vkCreateSampler");
    VkDescriptorSetLayout l = set_layout(1, TEXTURES, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 1, TEXTURES);
    lay_view(set, 0, TEXTURES, from->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, s);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(PUSH_VS, PLACES_FS);
    part_place(&p, l);
    p.layout = layout_with(l, 1);
    VkPipeline pipeline = build(&p, &pass);
    // From 8 texels before the first one to 24 behind it, or the same in widths of the image from -2 to 2.
    const float scale = how == PLACED_MIRROR ? 4 : 32, first = how == PLACED_MIRROR ? -2 : how == PLACED_LINEAR ? -7.75f : -8;
    begin();
    move(from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyBufferToImage(cmd, b.b, from->i, from->at, 1, &(VkBufferImageCopy){.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {SIDE, SIDE, 1}});
    move(from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 1, &set, 0, 0);
    push(p.layout, 0, 0, W, H, (color){scale, scale, first, first}, 0.5f);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float at[2] = {(x + 0.5f) / W * scale + first, (y + 0.5f) / H * scale + first}, sum[4] = {0};
            int outside = 0;
            if (how == PLACED_MIRROR)
                for (int i = 0; i < 2; i++) at[i] = fabsf(at[i]) * SIDE;
            for (int k = 0; k < (filter == VK_FILTER_LINEAR ? 4 : 1); k++) {
                int texel[2];
                float weight = 1;
                for (int i = 0; i < 2; i++) {
                    float a = filter == VK_FILTER_LINEAR ? at[i] - 0.5f : at[i], low = floorf(a);
                    int high = k >> i & 1;
                    if (filter == VK_FILTER_LINEAR) weight *= high ? a - low : 1 - (a - low);
                    texel[i] = (int)low + high;
                    outside |= texel[i] < 0 || texel[i] >= SIDE;
                    texel[i] = texel[i] < 0 ? 0 : texel[i] >= SIDE ? SIDE - 1 : texel[i];
                }
                for (int i = 0; i < 4; i++) sum[i] += weight * texels[texel[1]][texel[0]][i] / 255.f;
            }
            memcpy(t->want[y][x], how == PLACED_BORDER && outside ? (color){1, 1, 1, 1} : sum, sizeof(color));
        }
    compare(t, "the texels");
}

// A picture that gets sixteen times smaller in one direction only. Each level has a color of
// its own: with an anisotropic filter it is that of the first one.
static void anisotropic(int most) {
    if (!has.samplerAnisotropy) skip("no anisotropic filters");
    enum { LEVELS = 5 };
    struct parts *p = parts_of(&formats[RGBA8], 1, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct image *t = target(&formats[RGBA8]);
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .minFilter = VK_FILTER_LINEAR, .magFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST, .maxLod = PART_LEVELS,
        .anisotropyEnable = most > 1, .maxAnisotropy = (float)most};
    VkSampler s;
    must(vkCreateSampler(dev, &si, 0, &s), "vkCreateSampler");
    VkDescriptorSetLayout l = set_layout(1, TEXTURES, IN_FRAGMENTS);
    VkDescriptorSet set = descriptors(l, 1, TEXTURES);
    lay_view(set, 0, TEXTURES, part_view(p->i, t->f, VK_IMAGE_VIEW_TYPE_2D, 0, PART_LEVELS, 0, 1), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, s);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe q = PIPE(PUSH_VS, LOOKUP_FS);
    part_place(&q, l);
    q.layout = layout_with(l, 1);
    VkPipeline pipeline = build(&q, &pass);
    struct buffer vb = buffer(sizeof corners, VERTICES, corners);
    begin();
    for (int k = 0; k < PART_LEVELS; k++) {
        struct pass level = make_pass(p->one[k][0], 0, 0, 0);
        color c = {k & 1, k >> 1 & 1, k >> 2 & 1, 1};
        enter_with(&level, c, 1, 0);
        leave();
    }
    turn(p, 0, PART_LEVELS, 0, 1, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, q.layout, 0, 1, &set, 0, 0);
    for (int y = 0; y < H; y += H / 16) { // the whole picture in four rows
        push(q.layout, 0, y, W, y + H / 16, GRAY, 0.5f);
        vkCmdDraw(cmd, 6, 1, 0, 0);
    }
    leave();
    run();
    int level = most > 1 ? 0 : LEVELS - 1;
    fill(t, 0, 0, W, H, (color){level & 1, level >> 1 & 1, level >> 2 & 1, 1});
    compare(t, "the level");
}

// Blocks, structures, matrices and parts of locations between the stages.
static void stages(int small) {
    static const float tall[2][3] = {{0.1f, 0.2f, 0.3f}, {0.05f, 0.15f, 0.25f}}, number = 20, rest[3] = {0.6f, 0.7f, 0.8f};
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(STAGES_VS, STAGES_FS);
    if (small) p.vs = STAGES_VSS, p.vs_size = sizeof STAGES_VSS, p.fs = STAGES_FSS, p.fs_size = sizeof STAGES_FSS;
    float v[6][12];
    for (int i = 0; i < 6; i++) memcpy(v[i], corners[i], 8), memcpy(v[i] + 2, tall, 24), v[i][8] = number, memcpy(v[i] + 9, rest, 12);
    struct buffer vb = buffer(sizeof v, VERTICES, v);
    p.b[p.bindings++] = (VkVertexInputBindingDescription){0, sizeof *v, VK_VERTEX_INPUT_RATE_VERTEX};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){0, 0, VK_FORMAT_R32G32_SFLOAT, 0};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){1, 0, VK_FORMAT_R32G32B32_SFLOAT, 8};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){2, 0, VK_FORMAT_R32G32B32_SFLOAT, 20};
    p.a[p.attrs++] = (VkVertexInputAttributeDescription){3, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 32};
    VkPipeline pipeline = build(&p, &pass);
    begin();
    enter(&pass);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdDraw(cmd, 6, 1, 0, 0);
    leave();
    run();
    for (int i = 0; i < W * H; i++) {
        const float x = ((float)(i % W) + 0.5f) / W, y = ((float)(i / W) + 0.5f) / H;
        const int n = i % W / CELL + i / W / CELL * 4;
        float all[2];
        for (int k = 0; k < 2; k++) all[k] = tall[k][0] * 0.5f + tall[k][1] * 0.25f + tall[k][2] * 0.125f;
        const color cells[16] = {
            {tall[0][0] + 2 * tall[1][0], tall[0][1] + 2 * tall[1][1], tall[0][2] + 2 * tall[1][2], 1},
            {number * 3 / 255, number * 3 / 255, number * 3 / 255, 1},
            {tall[0][0], tall[1][0], 1, 1}, {tall[0][1], tall[1][1], 1, 1}, {tall[0][2], tall[1][2], 1, 1},
            {rest[0], rest[1], rest[2], 1}, {tall[0][2], tall[1][2], 0.25f, 0.5f}, {x, y, 1, 1}, {rest[0], rest[2], 0, 1},
            {x, rest[1], 0.75f, 1}, {0, y, 1, 1}, {0.25f, y, 1, 1}, {0.5f, y, 1, 1}, {0.85f, y, 1, 1}, {all[0], all[1], 0, 1},
            {tall[0][0] * 0.5f, tall[1][0] * 0.5f, 0, 1}};
        memcpy(t->want[i / W][i % W], cells[n], sizeof(color));
    }
    compare(t, "the cells");
}

static void add_passes(void) {
    for (int i = 0; i < OWN_WAYS; i++) add(own_color, i, "pass-self%s", own_ways[i]);
    for (int i = 0; i < 2 * DEPTHS; i++) add(depth_inputs, i, "pass-depth-input-%s%s", depth_formats[i % DEPTHS].name, i < DEPTHS ? "" : "-tested");
    add(looked_through, 0, "pass-depth-sampled");
    add(looked_through, 1, "pass-depth-sampled-cleared");
    add(empty_slot, 0, "pass-slot-first");
    add(empty_slot, 1, "pass-slot-second");
    add(unused_images, 0, "pass-unused");
    for (int i = 0; i < 2 * LARGE_KINDS; i++) add(large_images, i, "pass-large-%s%s", large_kinds[i % LARGE_KINDS], i < LARGE_KINDS ? "" : "-drawn");
    add(pass_layers, 0, "pass-layers");
    add(pass_layers, 1, "pass-layers-depth");
    add(no_images, 0, "pass-none");
    add(no_images, 1, "pass-none-samples4");
    add(sampled_steps, 0, "pass-steps-samples4");
    add(sampled_steps, 1, "pass-steps-samples4-apart");
    add(area_of_steps, 0, "pass-steps-area");
    add(area_of_steps, 1, "pass-steps-area-depth");
    add(growing_steps, 0, "pass-steps-growing");
    for (int i = 0; i < 2 * DEPTHS; i++) add(shadow_parts, i, "pass-shadow-%s%s", depth_formats[i % DEPTHS].name, i < DEPTHS ? "" : "-shader");
    add(growing_steps, 1, "pass-growing");
    for (int i = 0; i < BARES; i++) add(bare_pipelines, i, "pipeline-%s", bares[i]);
    for (int i = 0; i < PLACED_WAYS; i++) add(placed, i, "sampler-%s", placed_ways[i]);
    add(anisotropic, 1, "sampler-anisotropic-off");
    add(anisotropic, 16, "sampler-anisotropic");
    add(stages, 0, "stages-blocks");
    add(stages, 1, "stages-blocks-small");
}
