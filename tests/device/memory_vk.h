// Shaders with more values than there are registers. A part of vkcheck.c.
static void memory_pixel(int x, int y, uint8_t c[4]) {
    int n = x + 64 * y, sum = (shuffled(n) ^ carried(n)) + shuffled(7);
    c[0] = (uint8_t)sum, c[1] = (uint8_t)(sum >> 8), c[2] = (uint8_t)(sum >> 16), c[3] = 255;
}
static void memory_drawn(int small) {
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe d = PIPE(MEMORY_VS, MEMORY_FS);
    if (small) d.vs = MEMORY_VSS, d.vs_size = sizeof MEMORY_VSS, d.fs = MEMORY_FSS, d.fs_size = sizeof MEMORY_FSS;
    VkPipeline p = build(&d, &pass);
    begin();
    enter(&pass);
    use(p);
    vkCmdDraw(cmd, 3, 1, 0, 0);
    leave();
    run();
    same_pixels(t, memory_pixel);
}
static void memory_computed(int small) {
    enum { COUNT = 1024 };
    VkDescriptorSetLayout l = set_layout(1, STORAGE_TYPE, VK_SHADER_STAGE_COMPUTE_BIT);
    VkDescriptorSet set = descriptors(l, 1, STORAGE_TYPE);
    struct buffer b = buffer(COUNT * 4, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    describe(set, 0, STORAGE_TYPE, &b);
    VkPipelineLayout pl = layout(l);
    VkPipeline p = small ? special_kernel(MEMORY_CSS, sizeof MEMORY_CSS, pl, 0) : special_kernel(MEMORY_CS, sizeof MEMORY_CS, pl, 0);
    begin();
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pl, 0, 1, &set, 0, 0);
    vkCmdDispatch(cmd, COUNT / 8, 1, 1);
    sync_all();
    run();
    const int *got = b.map;
    for (int i = 0; i < COUNT; i++)
        if (got[i] != (shuffled(i) ^ carried(i))) fail("thread %d found %d, not %d", i, got[i], shuffled(i) ^ carried(i));
}

static void add_memory(void) {
    for (int i = 0; i < 2; i++) add(memory_drawn, i, "memory-drawn%s", i ? "-small" : "");
    for (int i = 0; i < 2; i++) add(memory_computed, i, "memory-computed%s", i ? "-small" : "");
}
