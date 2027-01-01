// Points and lines that are larger than a pixel, and offsets of depths with a limit. A part
// of vkcheck.c.

// Each pixel of a point shows where it is in there.
enum { LARGE_PLAIN, LARGE_INDEXED, LARGE_AMONG, LARGE_DEEP, LARGE_CLIPPED, LARGE_WAYS };
static const char *const large_ways[] = {"", "-index16", "-among", "-d16", "-scissor"};
static void large_points(int way) {
    static const struct { float at[2], size; int pixels[4]; } points[] = {
        {{10, 10}, 6, {7, 7, 13, 13}}, {{30.5f, 12.5f}, 9, {26, 8, 35, 17}}, {{50.25f, 20.75f}, 11, {45, 15, 56, 26}},
        {{20, 44}, 32, {4, 28, 36, 60}}, {{50.5f, 50.5f}, 1, {50, 50, 51, 51}}, {{58.5f, 40.5f}, 2.5f, {57, 39, 60, 42}}};
    enum { COUNT = sizeof points / sizeof *points };
    static const color before = {0, 0, 1, 1}, after = {1, 1, 0, 1};
    if (!has.largePoints) skip("no large points");
    struct image *t = target(&formats[RGBA8]), *z = way == LARGE_DEEP ? depth_image(&depth_formats[0], 0) : 0;
    struct pass pass = make_pass(t, 0, z, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    if (z) p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline plain = build(&p, &pass);
    p.topology = VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    p.vs = POINTS_VS, p.vs_size = sizeof POINTS_VS, p.fs = POINTS_FS, p.fs_size = sizeof POINTS_FS;
    VkRect2D part = {{6, 12}, {46, 34}};
    if (way == LARGE_CLIPPED) p.clip = part;
    VkPipeline pipeline = build(&p, &pass);
    struct vertex v[COUNT];
    uint16_t index[COUNT];
    for (int i = 0; i < COUNT; i++) {
        struct vertex *to = &v[way == LARGE_INDEXED ? COUNT - 1 - i : i];
        *to = (struct vertex){{points[i].at[0] * 2 / W - 1, points[i].at[1] * 2 / H - 1, points[i].size}, {0, 0, (float)i / 5, 0}};
        index[i] = (uint16_t)(COUNT - 1 - i);
    }
    struct buffer vb = buffer(sizeof v, VERTICES, v), ib = buffer(sizeof index, INDICES, index);
    begin();
    enter(&pass);
    use(plain);
    if (z || way == LARGE_AMONG) rect(0, 0, 9, H, before, 0.25f);
    use(pipeline);
    bind(0, &vb, 0);
    vkCmdBindIndexBuffer(cmd, ib.b, 0, VK_INDEX_TYPE_UINT16);
    if (way == LARGE_INDEXED) vkCmdDrawIndexed(cmd, COUNT, 1, 0, 0, 0);
    else vkCmdDraw(cmd, COUNT, 1, 0, 0);
    use(plain);
    if (way == LARGE_AMONG) rect(30, 0, 33, H, after, 0.25f);
    leave();
    run();
    if (way == LARGE_AMONG) fill(t, 0, 0, 9, H, before);
    for (int i = 0; i < COUNT; i++) {
        const int *at = points[i].pixels;
        for (int y = at[1]; y < at[3]; y++)
            for (int x = at[0]; x < at[2]; x++) {
                float place[2] = {(x + 0.5f - points[i].at[0]) / points[i].size + 0.5f, (y + 0.5f - points[i].at[1]) / points[i].size + 0.5f};
                int inside = x >= part.offset.x && y >= part.offset.y && x < part.offset.x + (int)part.extent.width && y < part.offset.y + (int)part.extent.height;
                if (way != LARGE_CLIPPED || inside) fill(t, x, y, x + 1, y + 1, (color){place[0], place[1], (float)i / 5, 1});
            }
    }
    if (z) fill(t, 0, 0, 9, H, before);
    if (way == LARGE_AMONG) fill(t, 30, 0, 33, H, after);
    compare(t, "picture");
}

// A wide line is a rectangle around the thin one.
enum { WIDE_LIST, WIDE_STRIP, WIDE_LIST_DYNAMIC, WIDE_STRIP_DYNAMIC, WIDE_TWICE, WIDE_LINES };
static const char *const wide_lines_ways[] = {"list", "strip", "list-dynamic", "strip-dynamic", "twice"};
static void wide_lines(int way) {
    static const color c = {0.2f, 0.8f, 0.4f, 1};
    int strip = way == WIDE_STRIP || way == WIDE_STRIP_DYNAMIC, dynamic = way >= WIDE_LIST_DYNAMIC;
    if (!has.wideLines) skip("no wide lines");
    struct image *t = target(&formats[RGBA8]);
    struct pass pass = make_pass(t, 0, 0, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    p.topology = strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    p.dynamic = dynamic, p.width = dynamic ? 0 : 6;
    VkPipeline pipeline = build(&p, &pass);
    static const float at[2][4][2] = {{{8, 20}, {40, 20}, {50, 10}, {50, 50}}, {{8, 20}, {24, 20}, {40, 20}, {56, 20}}};
    struct vertex v[4];
    for (int i = 0; i < 4; i++) {
        v[i] = (struct vertex){{at[strip][i][0] * 2 / W - 1, at[strip][i][1] * 2 / H - 1, 0.5f}, {0}};
        memcpy(v[i].c, c, sizeof c);
    }
    struct buffer vb = buffer(sizeof v, VERTICES, v);
    begin();
    enter(&pass);
    use(pipeline);
    if (dynamic) vkCmdSetLineWidth(cmd, 6), vkCmdSetDepthBounds(cmd, 0, 1), vkCmdSetDepthBias(cmd, 0, 0, 0);
    bind(0, &vb, 0);
    if (way == WIDE_TWICE) {
        vkCmdDraw(cmd, 2, 1, 0, 0);
        vkCmdSetLineWidth(cmd, 2);
        vkCmdDraw(cmd, 2, 1, 2, 0);
    } else vkCmdDraw(cmd, 4, 1, 0, 0);
    leave();
    run();
    fill(t, 8, 17, strip ? 56 : 40, 23, c);
    if (way == WIDE_TWICE) fill(t, 49, 10, 51, 50, c);
    else if (!strip) fill(t, 47, 10, 53, 50, c);
    compare(t, "picture");
}

// An offset far beyond all depths goes as far as its limit. What is a little in front of
// that is drawn after it, and what is a little behind is not.
static void limited_bias(int arg) {
    int down = arg & 1, dynamic = arg >> 1 & 1;
    static const color pushed = {0, 0, 1, 1}, later = {1, 1, 0, 1};
    if (!has.depthBiasClamp) skip("no limits for offsets of depths");
    struct image *t = target(&formats[RGBA8]), *z = depth_image(&depth_formats[arg / 4], 0);
    struct pass pass = make_pass(t, 0, z, 0);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS;
    VkPipeline plain = build(&p, &pass);
    float bias = down ? -1e7f : 1e7f, most = down ? -0.125f : 0.125f;
    p.ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    p.dynamic = dynamic;
    if (!dynamic) p.bias = bias, p.limit = most;
    VkPipeline pipeline = build(&p, &pass);
    begin();
    enter(&pass);
    use(pipeline);
    if (dynamic) vkCmdSetLineWidth(cmd, 1), vkCmdSetDepthBounds(cmd, 0, 1), vkCmdSetDepthBias(cmd, bias, most, 0);
    rect(0, 0, W, H, pushed, 0.5f);
    use(plain);
    rect(0, 0, W / 2, H, later, 0.5f + most - 0.01f);
    rect(W / 2, 0, W, H, later, 0.5f + most + 0.01f);
    leave();
    run();
    fill(t, 0, 0, W / 2, H, later);
    fill(t, W / 2, 0, W, H, pushed);
    compare(t, "picture");
}

static void add_sizes(void) {
    for (int i = 0; i < LARGE_WAYS; i++) add(large_points, i, "points-large%s", large_ways[i]);
    for (int i = 0; i < WIDE_LINES; i++) add(wide_lines, i, "lines-wide-%s", wide_lines_ways[i]);
    for (int i = 0; i < 4 * DEPTHS; i++) add(limited_bias, i, "depthbias-limit-%s%s-%s", i & 1 ? "down" : "up", i & 2 ? "-dynamic" : "", depth_formats[i / 4].name);
}
