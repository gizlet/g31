// Passes of many rectangles, with states that commands change between them in any way: viewports,
// depth ranges, scissors, stencils of both sides, depth offsets, blend constants, sets, their
// offsets and push constants. They come from random numbers, and a model on the CPU has the same
// pictures. A part of vkcheck.c.
#define STATE_CALLS(X) X(vkCmdSetBlendConstants) X(vkCmdSetStencilReference) X(vkCmdSetStencilCompareMask) X(vkCmdSetStencilWriteMask)
STATE_CALLS(DECLARE)
enum { STATE_PIPES = 12, STATE_DRAWS = 420, STATE_PASSES = 3, STATE_TINTS = 16, STATE_CHECKS = 4 };
// In the last one some scissors lie beside the viewport. Such a draw has no pixels, but where the two
// touch, Mesa 26.3.2 draws a row of them.
static const char *const state_ways[] = {"", "-parts", "-mrt", "-beside"};
enum { STATE_WAYS = sizeof state_ways / sizeof *state_ways };
enum { AT_VIEW = 1, AT_CLIP = 2, AT_BIAS = 4, AT_CONSTANT = 8, AT_REFERENCE = 16, AT_COMPARED = 32, AT_WRITTEN = 64, AT_ALL = 127 };
// All numbers that commands can change.
struct state_numbers { int view[4], clip[4]; float range[2], bias, constant[4]; uint32_t reference[2], compared[2], written[2]; };
struct state_pipe {
    VkPipeline p;
    int dynamic, blend, tests, writes, compare, stencils, biased;
    VkColorComponentFlags mask;
    VkStencilOpState side[2];
    struct state_numbers own;
};
static struct { float z; uint8_t s; } state_depths[H][W];

static void state_rect(int r[4]) { // where it starts, and its size
    int a[4];
    some_rect(a);
    r[0] = a[0], r[1] = a[1], r[2] = a[2] - a[0], r[3] = a[3] - a[1];
}
static void state_roll(struct state_numbers *n, int which) {
    if (which & AT_VIEW) {
        state_rect(n->view);
        // No offset gets a depth out of it.
        int from = roll(5), to = roll(4);
        n->range[0] = from / 4.f, n->range[1] = (to + (to >= from)) / 4.f;
    }
    if (which & AT_CLIP) state_rect(n->clip);
    // Half steps between all other depths.
    if (which & AT_BIAS) n->bias = (float)(2 * roll(4) + 1) / 8192;
    if (which & AT_CONSTANT)
        for (int i = 0; i < 4; i++) n->constant[i] = roll(6) / 5.f;
    for (int i = 0; i < 2; i++) {
        if (which & AT_REFERENCE) n->reference[i] = (uint32_t)roll(4) * 85;
        if (which & AT_COMPARED) n->compared[i] = (uint32_t[]){255, 255, 15, 0x81}[roll(4)];
        if (which & AT_WRITTEN) n->written[i] = (uint32_t[]){255, 255, 0x3c, 0}[roll(4)];
    }
}
static VkPipeline state_build(struct state_pipe *s, struct pass *pass, VkPipelineLayout l) {
    struct pipe p = PIPE(STATES_VS, STATES_FS);
    vertex_input(&p);
    VkPipelineShaderStageCreateInfo st[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = module(p.vs, p.vs_size), .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = module(p.fs, p.fs_size), .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, .vertexBindingDescriptionCount = (uint32_t)p.bindings, .pVertexBindingDescriptions = p.b,
        .vertexAttributeDescriptionCount = (uint32_t)p.attrs, .pVertexAttributeDescriptions = p.a};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, .topology = p.topology};
    const struct state_numbers *n = &s->own;
    VkViewport view = {(float)n->view[0], (float)n->view[1], (float)n->view[2], (float)n->view[3], n->range[0], n->range[1]};
    VkRect2D clip = {{n->clip[0], n->clip[1]}, {(uint32_t)n->clip[2], (uint32_t)n->clip[3]}};
    VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, .viewportCount = 1, .pViewports = &view, .scissorCount = 1, .pScissors = &clip};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO, .lineWidth = 1, .depthBiasEnable = (VkBool32)s->biased, .depthBiasConstantFactor = n->bias * (1 << 24)};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, .rasterizationSamples = 1};
    for (int i = 0; i < 2; i++) s->side[i].reference = n->reference[i], s->side[i].compareMask = n->compared[i], s->side[i].writeMask = n->written[i];
    VkPipelineDepthStencilStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO, .depthTestEnable = (VkBool32)s->tests, .depthWriteEnable = (VkBool32)s->writes,
        .depthCompareOp = (VkCompareOp)s->compare, .stencilTestEnable = (VkBool32)s->stencils, .front = s->side[0], .back = s->side[1]};
    VkPipelineColorBlendAttachmentState b = {.colorWriteMask = s->mask, .blendEnable = s->blend != 0, .srcColorBlendFactor = s->blend == 1 ? VK_BLEND_FACTOR_CONSTANT_COLOR : VK_BLEND_FACTOR_ONE,
        .dstColorBlendFactor = s->blend == 1 ? VK_BLEND_FACTOR_ZERO : VK_BLEND_FACTOR_ONE, .colorBlendOp = (VkBlendOp[]){VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_MAX, VK_BLEND_OP_MIN}[s->blend]};
    b.srcAlphaBlendFactor = s->blend == 1 ? VK_BLEND_FACTOR_CONSTANT_ALPHA : b.srcColorBlendFactor, b.dstAlphaBlendFactor = b.dstColorBlendFactor, b.alphaBlendOp = b.colorBlendOp;
    VkPipelineColorBlendAttachmentState blends[2] = {b, b};
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, .attachmentCount = (uint32_t)pass->colors, .pAttachments = blends};
    memcpy(cb.blendConstants, n->constant, sizeof cb.blendConstants);
    static const VkDynamicState all[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_DEPTH_BIAS, VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK};
    VkDynamicState used[7];
    VkPipelineDynamicStateCreateInfo dy = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, .pDynamicStates = used};
    for (int i = 0; i < 7; i++)
        if (s->dynamic >> i & 1) used[dy.dynamicStateCount++] = all[i];
    VkGraphicsPipelineCreateInfo c = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .stageCount = 2, .pStages = st, .pVertexInputState = &vi, .pInputAssemblyState = &ia, .pViewportState = &vp,
        .pRasterizationState = &rs, .pMultisampleState = &ms, .pColorBlendState = &cb, .pDepthStencilState = &ds, .pDynamicState = s->dynamic ? &dy : 0, .layout = l, .renderPass = pass->rp};
    VkPipeline made;
    must(vkCreateGraphicsPipelines(dev, 0, 1, &c, 0, &made), "vkCreateGraphicsPipelines");
    return made;
}
static void state_set(const struct state_numbers *n, int which) {
    VkViewport view = {(float)n->view[0], (float)n->view[1], (float)n->view[2], (float)n->view[3], n->range[0], n->range[1]};
    VkRect2D clip = {{n->clip[0], n->clip[1]}, {(uint32_t)n->clip[2], (uint32_t)n->clip[3]}};
    if (which & AT_VIEW) vkCmdSetViewport(cmd, 0, 1, &view);
    if (which & AT_CLIP) vkCmdSetScissor(cmd, 0, 1, &clip);
    if (which & AT_BIAS) vkCmdSetDepthBias(cmd, n->bias * (1 << 24), 0, 0);
    if (which & AT_CONSTANT) vkCmdSetBlendConstants(cmd, n->constant);
    for (int i = 0; i < 2; i++) {
        VkStencilFaceFlags side = i ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
        if (which & AT_REFERENCE) vkCmdSetStencilReference(cmd, side, n->reference[i]);
        if (which & AT_COMPARED) vkCmdSetStencilCompareMask(cmd, side, n->compared[i]);
        if (which & AT_WRITTEN) vkCmdSetStencilWriteMask(cmd, side, n->written[i]);
    }
}
static int state_passes(int op, double a, double b) { // VkCompareOp
    return (op & 1 && a < b) || (op & 2 && a == b) || (op & 4 && a > b);
}
static uint32_t state_step(VkStencilOp op, uint32_t old, uint32_t reference) {
    switch (op) {
    case VK_STENCIL_OP_ZERO: return 0;
    case VK_STENCIL_OP_REPLACE: return reference;
    case VK_STENCIL_OP_INCREMENT_AND_CLAMP: return old < 255 ? old + 1 : 255;
    case VK_STENCIL_OP_DECREMENT_AND_CLAMP: return old ? old - 1 : 0;
    case VK_STENCIL_OP_INVERT: return ~old & 255;
    case VK_STENCIL_OP_INCREMENT_AND_WRAP: return (old + 1) & 255;
    case VK_STENCIL_OP_DECREMENT_AND_WRAP: return (old - 1) & 255;
    default: return old;
    }
}
static int state_reaches(const struct state_numbers *n) {
    for (int i = 0; i < 2; i++)
        if (n->view[i] >= n->clip[i] + n->clip[i + 2] || n->clip[i] >= n->view[i] + n->view[i + 2]) return 0;
    return 1;
}
static void state_model(struct pass *pass, const struct state_pipe *s, const struct state_numbers *n, int back, float deep, const color c) {
    const VkStencilOpState *side = &s->side[back];
    float z = n->range[0] + (n->range[1] - n->range[0]) * deep + (s->biased ? n->bias : 0);
    z = fminf(z, 1);
    int x0 = n->view[0] > n->clip[0] ? n->view[0] : n->clip[0], y0 = n->view[1] > n->clip[1] ? n->view[1] : n->clip[1];
    int x1 = n->view[0] + n->view[2], y1 = n->view[1] + n->view[3], x2 = n->clip[0] + n->clip[2], y2 = n->clip[1] + n->clip[3];
    for (int y = y0; y < (y1 < y2 ? y1 : y2); y++)
        for (int x = x0; x < (x1 < x2 ? x1 : x2); x++) {
            uint32_t old = state_depths[y][x].s, reference = n->reference[back], m = n->compared[back];
            int fits = !s->stencils || state_passes(side->compareOp, reference & m, old & m), near = !s->tests || state_passes(s->compare, z, state_depths[y][x].z);
            if (s->stencils) {
                uint32_t new = state_step(!fits ? side->failOp : !near ? side->depthFailOp : side->passOp, old, reference), w = n->written[back];
                state_depths[y][x].s = (uint8_t)((old & ~w) | (new & w));
            }
            if (!fits || !near) continue;
            if (s->tests && s->writes) state_depths[y][x].z = z;
            for (int t = 0; t < pass->colors; t++)
                for (int i = 0; i < 4; i++) {
                    float *to = &pass->c[t]->want[y][x][i], v = fminf(c[i], 1);
                    if (!(s->mask >> i & 1)) continue;
                    *to = s->blend == 1 ? v * n->constant[i] : s->blend == 2 ? fmaxf(v, *to) : s->blend == 3 ? fminf(v, *to) : v;
                }
        }
}
static void stated(int arg) {
    int way = arg % STATE_WAYS, parts = way == 1, mrt = way == 2, beside = way == 3;
    STATE_CALLS(NEED)
    rolled = (uint32_t)arg * 9973 + 71;
    struct image *a = target(&formats[RGBA8]), *b = mrt ? target(&formats[RGBA8]) : 0, *z = depth_image(&depth_formats[1], 0);
    struct pass clear = make_pass(a, b, z, 0), keep = make_pass(a, b, z, 1);
    // The second set has the same block in another buffer, with its colors the other way round.
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
    VkDescriptorSetLayout l = set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT);
    VkPipelineLayout pl = layout_with(l, 1);
    VkDescriptorSet sets[2];
    static color tints[2][STATE_TINTS];
    enum { STEP = 256 };
    for (int i = 0; i < 2; i++) {
        struct buffer u = buffer(STATE_TINTS * STEP, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0);
        for (int j = 0; j < STATE_TINTS; j++) {
            for (int k = 0; k < 4; k++) tints[i][j][k] = (1 + roll(5)) / 5.f;
            memcpy((char *)u.map + j * STEP, tints[i][j], sizeof(color));
        }
        sets[i] = descriptors(l, 1, type);
        VkDescriptorBufferInfo bi = {u.b, 0, sizeof(color)};
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = sets[i], .descriptorCount = 1, .descriptorType = type, .pBufferInfo = &bi};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
    }
    static struct state_pipe pipes[STATE_PIPES];
    for (int i = 0; i < STATE_PIPES; i++) {
        struct state_pipe *s = &pipes[i];
        *s = (struct state_pipe){.dynamic = roll(3) ? AT_ALL : roll(AT_ALL + 1), .blend = roll(4), .tests = roll(4) != 0, .writes = roll(3) != 0, .compare = roll(3) ? roll(8) : VK_COMPARE_OP_ALWAYS, .stencils = roll(2),
            .biased = !roll(3), .mask = (VkColorComponentFlags[]){15, 15, 7, 9}[roll(4)]};
        for (int j = 0; j < 2; j++)
            s->side[j] = (VkStencilOpState){.failOp = (VkStencilOp)roll(8), .passOp = (VkStencilOp)roll(8), .depthFailOp = (VkStencilOp)roll(8), .compareOp = roll(3) ? (VkCompareOp)roll(8) : VK_COMPARE_OP_ALWAYS};
        state_roll(&s->own, AT_ALL);
        s->p = state_build(s, &clear, pl);
    }
    // Every depth has vertices of its own, for both directions.
    enum { DEPTHS_HERE = 8 };
    struct buffer vb = buffer(DEPTHS_HERE * 2 * 6 * sizeof(struct vertex), VERTICES, 0);
    static color shades[DEPTHS_HERE * 2];
    for (int i = 0; i < DEPTHS_HERE * 2; i++) {
        struct vertex *v = (struct vertex *)vb.map + i * 6;
        for (int k = 0; k < 4; k++) shades[i][k] = roll(4) / 5.f;
        quad_at(v, 0, 0, W, H, i / 2 * 2 / 16.f, shades[i]);
        for (int k = 0; i & 1 && k < 6; k += 3) {
            struct vertex swapped = v[k];
            v[k] = v[k + 1], v[k + 1] = swapped;
        }
    }
    for (int round = 0; round < STATE_PASSES; round++) {
        struct pass *pass = round ? &keep : &clear;
        begin();
        int was = split;
        split |= parts;
        enter_with(pass, GRAY, 1, 0x55);
        for (int i = 0; !round && i < W * H; i++) state_depths[i / W][i % W].z = 1, state_depths[i / W][i % W].s = 0x55;
        struct state_numbers now = {0};
        int known = 0, at = -1, set = -1, tint = 0, more = 0;
        color shift = {0};
        float deep = 0;
        for (int i = 0; i < STATE_DRAWS; i++) {
            if (parts && i && !roll(90)) { // the rest is in another command buffer, which knows nothing
                VkCommandBuffer c = go_out();
                vkCmdExecuteCommands(cmd, 1, &c);
                go_in(part(), pass, roll(2), 0);
                known = more = 0, at = set = -1;
            }
            if (at < 0 || !roll(3)) {
                at = roll(STATE_PIPES);
                use(pipes[at].p);
                known &= pipes[at].dynamic;
            }
            const struct state_pipe *s = &pipes[at];
            int change = s->dynamic & ~known;
            for (int j = 0; j < 7; j++)
                if (!roll(6)) change |= s->dynamic & 1 << j;
            state_roll(&now, change);
            state_set(&now, change);
            known |= change;
            if (set < 0) bind(0, &vb, 0);
            if (set < 0 || !roll(4)) {
                set = roll(2), tint = roll(STATE_TINTS);
                uint32_t offset = (uint32_t)tint * STEP;
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pl, 0, 1, &sets[set], 1, &offset);
            }
            if (!more || !roll(4)) {
                for (int k = 0; k < 4; k++) shift[k] = roll(3) / 5.f;
                deep = (float)(1 + roll(7)) / 64;
                float data[5] = {shift[0], shift[1], shift[2], shift[3], deep};
                vkCmdPushConstants(cmd, pl, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof data, data);
                more = 1;
            }
            struct state_numbers in = s->own;
            if (s->dynamic & AT_VIEW) memcpy(in.view, now.view, sizeof in.view), memcpy(in.range, now.range, sizeof in.range);
            if (s->dynamic & AT_CLIP) memcpy(in.clip, now.clip, sizeof in.clip);
            if (s->dynamic & AT_BIAS) in.bias = now.bias;
            if (s->dynamic & AT_CONSTANT) memcpy(in.constant, now.constant, sizeof in.constant);
            if (s->dynamic & AT_REFERENCE) memcpy(in.reference, now.reference, sizeof in.reference);
            if (s->dynamic & AT_COMPARED) memcpy(in.compared, now.compared, sizeof in.compared);
            if (s->dynamic & AT_WRITTEN) memcpy(in.written, now.written, sizeof in.written);
            if (!beside && !state_reaches(&in)) continue;
            int q = roll(DEPTHS_HERE * 2);
            vkCmdDraw(cmd, 6, 1, 6 * (uint32_t)q, 0);
            color c;
            for (int k = 0; k < 4; k++) c[k] = (shades[q][k] + shift[k]) * tints[set][tint][k];
            state_model(pass, s, &in, !(q & 1), q / 2 * 2 / 16.f + deep, c);
        }
        leave();
        split = was;
        run();
        for (int t = 0; t < pass->colors; t++) compare(pass->c[t], t ? "the second image" : "the image");
    }
}

static void add_states(void) {
    for (int i = 0; i < STATE_WAYS * STATE_CHECKS; i++) add(stated, i, "states-%d%s", i / STATE_WAYS, state_ways[i % STATE_WAYS]);
}
