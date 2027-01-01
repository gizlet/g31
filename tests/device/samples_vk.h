// Shaders that choose the samples that they write, and see which ones are covered. A part of
// vkcheck.c.
enum { MASKS_ONE, MASKS_FOUR, MASKS_FIXED, MASKS_WAYS };
static const char *const mask_ways[] = {"one", "four", "fixed"};
static void sample_masks(int how) {
    static const color orange = {1, 0.6f, 0.2f, 1};
    int four = how != MASKS_ONE, fixed = how == MASKS_FIXED ? 6 : 15;
    struct image *t = target(&formats[RGBA8]), *m = four ? image(&formats[RGBA8], VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 4) : t;
    struct plan p = {.of = {{.t = m, RGBA_OF(0.2f, 0.2f, 0.2f, 1)}, {.t = four ? t : 0}}, .steps = 1, .step = {{.color = {1}, .colors = 1, .resolve = four ? 2 : 0}}};
    realize(&p);
    struct pass s = step_of(&p, 0);
    struct pipe q = PIPE(RECT_VS, MASK_FS);
    vertex_input(&q);
    if (how == MASKS_FIXED) q.mask = (VkSampleMask)fixed;
    VkPipeline pipeline = build(&q, &s);
    for (int round = 0; round < 2; round++) {
        begin();
        set_off(&p, ALL);
        use(pipeline);
        rect(0, 0, W, H, orange, 0.5f);
        leave();
        t->at = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int kept = (y / CELL * 4 + x / CELL) & fixed, mine = (four ? __builtin_popcount((unsigned)kept) : kept & 1), all = four ? 4 : 1;
                // The two triangles share the pixels between them. What a shader sees as covered
                // has the mask of the pipeline already, and of the samples 1 and 2 each triangle
                // has one.
                float part = (float)mine / (float)all, lit = (float)__builtin_popcount((unsigned)(four ? fixed : 1)) / 4;
                if (four && x + y == W - 1) lit /= 2;
                for (int k = 0; k < 3; k++) t->want[y][x][k] = part * lit * orange[k] + (1 - part) * 0.2f;
                t->want[y][x][3] = 1;
            }
        compare(t, "the samples");
    }
}

static void add_samples(void) {
    for (int i = 0; i < MASKS_WAYS; i++) add(sample_masks, i, "samplemask-%s", mask_ways[i]);
}
