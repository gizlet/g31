// Passes that keep their images and draw one small rectangle, whose place comes to the
// shader in different ways. Nothing of it may be missing, and nothing else may change. A
// part of vkcheck.c.
enum { KEPT_PUSHED, KEPT_BLOCK, KEPT_VERTICES, KEPT_HOST, KEPT_COPIED, KEPT_UPDATED, KEPT_STORED, KEPT_MODES };
static const char *const kept_ways[] = {"pushed", "block", "vertices", "host", "copied", "updated", "stored"}, *const kept_depths[] = {"", "-d16", "-d24s8"};
struct kept_place { float rect[4]; color c; };
static void kept_small(int arg) {
    enum { ROUNDS = 24, APART = 256, BOTH = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT };
    static const color colors[2] = {{1, 0.2f, 0, 1}, {0, 0.6f, 1, 1}}, before = {0.4f, 0.8f, 0.2f, 1};
    int way = arg % KEPT_MODES, deep = arg / KEPT_MODES;
    struct image *t = target(&formats[RGBA8]), *z = deep ? depth_image(&depth_formats[deep - 1], 0) : 0;
    struct pass start = make_pass(t, 0, z, 0), again = make_pass(t, 0, z, 1);
    struct pipe plain = PIPE(RECT_VS, COLOR_FS), pushed = PIPE(PLACED_VS, COLOR_FS);
    struct pipe *all[2] = {&plain, &pushed};
    for (int i = 0; i < 2; i++)
        if (z) all[i]->ds.depthTestEnable = all[i]->ds.depthWriteEnable = 1, all[i]->ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL;
    vertex_input(&plain);
    VkPipeline first = build(&plain, &start), drawn = first, stored = 0;
    struct kept_place places[ROUNDS];
    struct vertex v[ROUNDS][6];
    int at[ROUNDS][4];
    struct buffer uniforms = buffer(ROUNDS * APART, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, 0);
    for (int n = 0; n < ROUNDS; n++) {
        int *a = at[n];
        a[0] = n * 13 % 50, a[1] = n * 7 % 51, a[2] = a[0] + 3 + n % 11, a[3] = a[1] + 3 + n % 10;
        for (int i = 0; i < 4; i++) places[n].rect[i] = (float)a[i] * 2 / (i & 1 ? H : W) - 1;
        memcpy(places[n].c, colors[n % 2], sizeof(color));
        memcpy((char *)uniforms.map + n * APART, &places[n], sizeof *places);
        quad_at(v[n], a[0], a[1], a[2], a[3], 0.3f, colors[n % 2]);
    }
    VkBufferUsageFlags uses = VERTICES | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    struct buffer known = buffer(sizeof v, uses, v), vb = buffer(sizeof *v, uses, 0);
    VkDescriptorSet set = 0;
    VkPipelineLayout l = 0;
    if (way == KEPT_PUSHED) drawn = 0;
    if (way == KEPT_BLOCK || way == KEPT_STORED) {
        VkDescriptorType type = way == KEPT_BLOCK ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        VkDescriptorSetLayout sl = set_layout(1, type, way == KEPT_BLOCK ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_COMPUTE_BIT);
        set = descriptors(sl, 1, type);
        VkDescriptorBufferInfo b = {way == KEPT_BLOCK ? uniforms.b : vb.b, 0, way == KEPT_BLOCK ? sizeof *places : VK_WHOLE_SIZE};
        VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set, .descriptorCount = 1, .descriptorType = type, .pBufferInfo = &b};
        vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
        VkPushConstantRange r = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *places};
        VkPipelineLayoutCreateInfo i = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sl, .pushConstantRangeCount = way == KEPT_STORED, .pPushConstantRanges = &r};
        must(vkCreatePipelineLayout(dev, &i, 0, &l), "vkCreatePipelineLayout");
        if (way == KEPT_BLOCK) pushed.vs = PLACED_BLOCK_VS, pushed.vs_size = sizeof PLACED_BLOCK_VS, pushed.layout = l, drawn = 0;
        else stored = special_kernel(PLACING_CS, sizeof PLACING_CS, l, 0);
    }
    if (!drawn) {
        if (way == KEPT_PUSHED) {
            VkPushConstantRange r = {BOTH, 0, sizeof *places};
            VkPipelineLayoutCreateInfo i = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1, .pPushConstantRanges = &r};
            must(vkCreatePipelineLayout(dev, &i, 0, &pushed.layout), "vkCreatePipelineLayout");
        }
        pushed.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
        drawn = build(&pushed, &again);
    }
    begin();
    enter(&start);
    use(first);
    rect(5, 9, 60, 47, before, 0.9f);
    fill(t, 5, 9, 60, 47, before);
    leave();
    for (int n = 0; n < ROUNDS; n++) {
        if (way == KEPT_HOST) {
            run();
            memcpy(vb.map, v[n], sizeof v[n]);
            begin();
        }
        if (way == KEPT_COPIED) vkCmdCopyBuffer(cmd, known.b, vb.b, 1, &(VkBufferCopy){n * sizeof v[n], 0, sizeof v[n]});
        if (way == KEPT_UPDATED) vkCmdUpdateBuffer(cmd, vb.b, 0, sizeof v[n], v[n]);
        if (way == KEPT_STORED) {
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, stored);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, l, 0, 1, &set, 0, 0);
            vkCmdPushConstants(cmd, l, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof *places, &places[n]);
            vkCmdDispatch(cmd, 1, 1, 1);
        }
        if (way >= KEPT_COPIED) sync_all();
        enter(&again);
        use(drawn);
        if (way == KEPT_PUSHED) vkCmdPushConstants(cmd, pushed.layout, BOTH, 0, sizeof *places, &places[n]);
        if (way == KEPT_BLOCK) vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, l, 0, 1, &set, 1, &(uint32_t){(uint32_t)n * APART});
        if (way >= KEPT_VERTICES) bind(0, way == KEPT_VERTICES ? &known : &vb, 0);
        vkCmdDraw(cmd, way < KEPT_VERTICES ? 4 : 6, 1, way == KEPT_VERTICES ? 6 * (uint32_t)n : 0, 0);
        leave();
        fill(t, at[n][0], at[n][1], at[n][2], at[n][3], colors[n % 2]);
    }
    run();
    compare(t, "after passes with small rectangles");
}

static void add_kept(void) {
    for (int i = 0; i < 3 * KEPT_MODES; i++) add(kept_small, i, "keptplace-%s%s", kept_ways[i % KEPT_MODES], kept_depths[i / KEPT_MODES]);
}
