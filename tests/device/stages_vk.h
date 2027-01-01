// Vertex and fragment shaders that read buffers from memory, a part of vkcheck.c. Commands in
// front of the passes write these buffers, and others change them again right behind.
#define STORES VK_DESCRIPTOR_TYPE_STORAGE_BUFFER
#define UNIFORMS VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER
enum { STAGES_PLAIN, STAGES_WRITTEN, STAGES_SMALL, STAGES_SMALL_WRITTEN, STAGES_WAYS };
static const char *const stages_ways[] = {"", "-written", "-small", "-small-written"};
static void stage_buffers(int how) {
    enum { UNIFORM_COUNT = 10, COLORS = 3, TABLE = 37, QUADS = 16 };
    const int small = how >= STAGES_SMALL, written = how & 1;
    if (about.limits.maxPerStageDescriptorUniformBuffers < UNIFORM_COUNT || about.limits.maxPerStageDescriptorStorageBuffers < 3) skip("too few buffers for a stage");
    const VkBufferUsageFlags stores = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    float places[QUADS * 6][4];
    for (int i = 0; i < QUADS * 6; i++) {
        const float x = (float)(i / 6 % 4) + corners[i % 6][0], y = (float)(i / 24) + corners[i % 6][1];
        memcpy(places[i], (float[4]){x / 2 - 1, y / 2 - 1, 0.5f, 1}, sizeof *places);
    }
    static uint32_t colors[2][1 + COLORS];
    static color table[2][TABLE];
    for (int r = 0; r < 2; r++) {
        for (int i = 0; i <= COLORS; i++) colors[r][i] = i ? (uint32_t)((i * 97 + r * 41) % 256 | (i * 61 + r * 113) % 256 << 8 | (i * 29 + r * 77) % 256 << 16) | 0xff000000u : (uint32_t)(5 + r);
        for (int i = 0; i < TABLE; i++) for (int c = 0; c < 4; c++) table[r][i][c] = (float)((i * (7 + 4 * c) + 13 * r) % 32) / 31;
    }
    struct buffer where = buffer(sizeof places, stores, places), tints = buffer(sizeof colors[0], stores, colors[0]), rows_ = buffer(sizeof table[0], stores, table[0]), parts[UNIFORM_COUNT];
    VkDescriptorSetLayoutBinding b[2][UNIFORM_COUNT];
    for (uint32_t i = 0; i < 3; i++) b[0][i] = (VkDescriptorSetLayoutBinding){i, STORES, 1, i < 2 ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT, 0};
    for (uint32_t i = 0; i < UNIFORM_COUNT; i++) b[1][i] = (VkDescriptorSetLayoutBinding){i, UNIFORMS, 1, VK_SHADER_STAGE_FRAGMENT_BIT, 0};
    VkDescriptorSetLayout l[2];
    for (int i = 0; i < 2; i++) {
        VkDescriptorSetLayoutCreateInfo c = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, .bindingCount = i ? UNIFORM_COUNT : 3, .pBindings = b[i]};
        must(vkCreateDescriptorSetLayout(dev, &c, 0, &l[i]), "vkCreateDescriptorSetLayout");
    }
    VkDescriptorSet sets[2] = {descriptors(l[0], 3, STORES), descriptors(l[1], UNIFORM_COUNT, UNIFORMS)};
    describe(sets[0], 0, STORES, &where), describe(sets[0], 1, STORES, &tints), describe(sets[0], 2, STORES, &rows_);
    color part[UNIFORM_COUNT][2];
    for (int i = 0; i < UNIFORM_COUNT; i++) {
        for (int j = 0; j < 8; j++) part[i][j / 4][j % 4] = (float)((i * 3 + j * 5) % 16) / 15;
        parts[i] = buffer(sizeof part[i], VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, part[i]);
        describe(sets[1], i, UNIFORMS, &parts[i]);
    }
    VkPipelineLayoutCreateInfo lc = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 2, .pSetLayouts = l};
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(BUFFERS_VS, BUFFERS_FS), q = PIPE(BUFFERS_VSS, BUFFERS_FSS);
    if (small) p = q;
    must(vkCreatePipelineLayout(dev, &lc, 0, &p.layout), "vkCreatePipelineLayout");
    VkPipeline pipeline = build(&p, &pass);
    for (int round = 0; round < 3; round++) {
        const int now = written && round;
        begin();
        if (now) {
            vkCmdUpdateBuffer(cmd, tints.b, 0, sizeof colors[1], colors[1]);
            vkCmdUpdateBuffer(cmd, rows_.b, 0, sizeof table[1], table[1]);
            vkCmdFillBuffer(cmd, parts[9].b, 0, VK_WHOLE_SIZE, 0x3f000000); // 0.5
            sync_all();
        }
        enter(&pass);
        use(pipeline);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p.layout, 0, 2, sets, 0, 0);
        vkCmdDraw(cmd, 6 * 11, 1, 0, 0);
        vkCmdDraw(cmd, 6 * 5, 1, 6 * 11, 0);
        leave();
        if (written) { // none of this may reach the pass
            vkCmdFillBuffer(cmd, tints.b, 4, VK_WHOLE_SIZE, 0xff00ff00);
            vkCmdFillBuffer(cmd, rows_.b, 0, VK_WHOLE_SIZE, 0);
            vkCmdFillBuffer(cmd, parts[9].b, 0, VK_WHOLE_SIZE, 0);
            sync_all();
        }
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                const int ax = x / 8, ay = y / 8, h = ax & 1, quad = y / 16 * 4 + x / 16;
                const int halves[UNIFORM_COUNT] = {h, 1 - h, 0, 1, h, 0, 1, h, 1 - h, ay & 1};
                const uint32_t tint_ = colors[now][1 + (colors[now][0] + (uint32_t)quad) % COLORS];
                for (int c = 0; c < 4; c++) {
                    float sum = 0;
                    for (int i = 0; i < UNIFORM_COUNT; i++) sum += i == 9 && now ? 0.5f : part[i][halves[i]][c];
                    t->want[y][x][c] = fminf((float)(tint_ >> 8 * c & 255) / 255 * 0.5f + table[now][(ay * 8 + ax) % TABLE][c] * 0.25f + sum / 64, 1);
                }
            }
        char when[20];
        snprintf(when, sizeof when, "round %d", round);
        compare(t, when);
    }
}

static void add_stages(void) {
    for (int i = 0; i < STAGES_WAYS; i++) add(stage_buffers, i, "stage-buffers%s", stages_ways[i]);
}
