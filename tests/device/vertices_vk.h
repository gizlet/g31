// Draws with as many vertex buffers and attributes as Vulkan asks for, and offsets of depths
// to the last bit. A part of vkcheck.c.

// Sixteen attributes in one buffer or in one each, some of them for instances.
enum { VERTICES_TOGETHER, VERTICES_APART, VERTICES_MIXED, VERTICES_WAYS };
enum { VERTICES_INSTANCES, VERTICES_SINGLE, VERTICES_INDEXED, VERTICES_DRAWS };
static const char *const input_ways[] = {"", "-apart", "-mixed"}, *const input_draws[] = {"", "-single", "-indexed"};
static void sixteen(int arg) {
    enum { ROWS = 40, PART = 16 };
    static const struct { VkFormat f; int parts; } types[16] = {
        {VK_FORMAT_R32G32_SFLOAT, 2}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4},
        {VK_FORMAT_R32G32B32_SFLOAT, 3}, {VK_FORMAT_R32G32B32_SFLOAT, 3}, {VK_FORMAT_R32G32B32_SFLOAT, 3}, {VK_FORMAT_R32G32B32A32_SINT, 4}, {VK_FORMAT_R32G32_UINT, 2}, {VK_FORMAT_R32_SFLOAT, 1},
        {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}, {VK_FORMAT_R32G32B32A32_SFLOAT, 4}};
    int way = arg % VERTICES_WAYS, draws = arg / VERTICES_WAYS, apart = way != VERTICES_TOGETHER;
    uint32_t instanced = way == VERTICES_MIXED ? 0x9a52 : 0;
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(INPUTS_VS, COLOR_FS);
    VkSpecializationInfo spec = {1, &(VkSpecializationMapEntry){0, 0, 4}, 4, &instanced};
    p.vspec = &spec;
    static uint32_t data[ROWS][16][PART / 4];
    for (int n = 0; n < ROWS; n++)
        for (int i = 0; i < 16; i++)
            for (int k = 0; k < 4; k++) {
                float value = (float)(3 * n + 7 * i + k);
                if (i == 7 || i == 8) data[n][i][k] = (uint32_t)value;
                else memcpy(&data[n][i][k], &value, 4);
            }
    struct buffer all = buffer(sizeof data, VERTICES, data);
    for (int i = 0; i < 16; i++) {
        uint32_t at = (uint32_t)i * PART;
        if (apart || !i) p.b[p.bindings++] = (VkVertexInputBindingDescription){(uint32_t)i, sizeof data[0], instanced >> i & 1 ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX};
        p.a[p.attrs++] = (VkVertexInputAttributeDescription){(uint32_t)i, apart ? (uint32_t)i : 0, types[i].f, apart ? 0 : at};
    }
    VkPipeline pipeline = build(&p, &pass);
    uint16_t index[30];
    for (int i = 0; i < 30; i++) index[i] = (uint16_t)(i % 6 + 12);
    struct buffer ib = buffer(sizeof index, INDICES, index);
    for (int round = 0; round < 2; round++) {
        begin();
        enter(&pass);
        use(pipeline);
        for (int i = 0; i < p.bindings; i++) bind(i, &all, (VkDeviceSize)(i * PART));
        vkCmdBindIndexBuffer(cmd, ib.b, 0, VK_INDEX_TYPE_UINT16);
        if (draws == VERTICES_INSTANCES) vkCmdDraw(cmd, 6, 16, 6, 0);
        for (uint32_t n = 0; n < 16; n++) {
            if (draws == VERTICES_SINGLE) vkCmdDraw(cmd, 6, 1, n % 5 * 6, n);
            if (draws == VERTICES_INDEXED) vkCmdDrawIndexed(cmd, 6, 1, n % 4 * 6, (int)(n % 3) * 6 - 6, n);
        }
        leave();
        run();
        for (int n = 0; n < 16; n++) cell(t, n, (color){0.2f, 0.6f, (float)n / 15, 1});
        compare(t, "what the vertices read");
    }
}

// The offset is a number of steps. Those of floats depend on the exponent.
static void exact_bias(int arg) {
    const struct format *f = &depth_formats[arg / 2];
    int dynamic = arg & 1;
    static const float depths[2] = {0.3f, 0.5f};
    int bits = f->f == VK_FORMAT_D16_UNORM ? 16 : 24;
    float bias = ldexpf(1, bits - 2);
    struct image *t = target(&formats[RGBA8]), *z = depth_image(f, VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    struct pass pass = make_pass(t, 0, z, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    vertex_input(&p);
    p.dynamic = dynamic;
    if (!dynamic) p.bias = bias;
    VkPipeline pipeline = build(&p, &pass);
    struct vertex v[12];
    for (int i = 0; i < 2; i++) quad_at(v + 6 * i, 32 * i, 0, 32 * i + 32, H, depths[i], GRAY);
    struct buffer vb = buffer(sizeof v, VERTICES, v);
    begin();
    enter(&pass);
    use(pipeline);
    if (dynamic) vkCmdSetLineWidth(cmd, 1), vkCmdSetDepthBounds(cmd, 0, 1), vkCmdSetDepthBias(cmd, bias, 0, 0);
    bind(0, &vb, 0);
    vkCmdDraw(cmd, 12, 1, 0, 0);
    leave();
    run();
    struct buffer got = fetch(z);
    for (int i = 0; i < 2; i++) {
        const uint8_t *at = (uint8_t *)got.map + (W * 20 + 32 * i + 9) * f->bytes;
        uint32_t word = 0;
        float value;
        memcpy(&word, at, (size_t)f->bytes);
        memcpy(&value, &word, 4);
        if (f->f != VK_FORMAT_D32_SFLOAT) value = (float)((double)(word & (bits == 16 ? 0xffff : 0xffffff)) / (ldexp(1, bits) - 1));
        // 0.3 is less than a half, so its steps are smaller.
        float want = depths[i] + (f->f == VK_FORMAT_D32_SFLOAT && !i ? 0.125f : 0.25f);
        if (fabsf(value - want) > 2e-5f) fail("the depth %.3f is %.6f with the offset, not %.6f", depths[i], value, want);
    }
}

static void add_vertices(void) {
    for (int i = 0; i < VERTICES_WAYS * VERTICES_DRAWS; i++) add(sixteen, i, "inputs-sixteen%s%s", input_ways[i % VERTICES_WAYS], input_draws[i / VERTICES_WAYS]);
    for (int i = 0; i < 6; i++) add(exact_bias, i, "depthbias-exact-%s%s", depth_formats[i / 2].name, i & 1 ? "-dynamic" : "");
}
