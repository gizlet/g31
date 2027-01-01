// Clears of images, passes that load them and copies of depths, in any order. A
// pass can start with the clears in front of it. A model on the CPU follows.
enum { START_COLORS = 2, START_DEPTHS = 2, START_KINDS = 8, START_SEEDS = 2, START_ROUNDS = 5, START_STEPS = 14, START_RECTS = 1024, START_LEVELS = 8, START_MARKS = 4 };
static const char *const start_kinds[] = {"", "-linear", "-srgb", "-srgb-linear", "-apart", "-apart-linear", "-apart-srgb", "-apart-srgb-linear"};

static struct started { struct image *i; uint8_t z[H][W], s[H][W]; } starts_z[START_DEPTHS];
static struct image *starts_c[START_COLORS];
static struct buffer start_rects;
static PFN_vkCmdClearDepthStencilImage vkCmdClearDepthStencilImage;
static int start_used;

static void start_rect(const int b[4], const color c, float z) {
    if (start_used == START_RECTS) skip("too many squares");
    quad_at((struct vertex *)start_rects.map + start_used * 6, b[0], b[1], b[2], b[3], z, c);
    bind(0, &start_rects, 0);
    vkCmdDraw(cmd, 6, 1, 6 * start_used++, 0);
}
static void some_box(int b[4]) {
    for (int k = 0; k < 2; k++) {
        int most = k ? H : W;
        b[k] = roll(3) ? roll(most) : 0;
        b[k + 2] = roll(3) ? b[k] + 1 + roll(most - b[k]) : most;
    }
}
static void some_color(color c) {
    for (int i = 0; i < 4; i++) c[i] = roll(16) * 17 / 255.f;
}
static float depth_of(int level) { return (2 * level + 1) / (2.f * START_LEVELS); }

static void clear_color_outside(struct image *t, const color c) {
    VkClearColorValue v;
    memcpy(v.float32, c, sizeof(color));
    move(t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdClearColorImage(cmd, t->i, t->at, &v, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
    move(t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
    fill(t, 0, 0, W, H, c);
}
// The bits of `parts` are the depth and the stencil, as in the aspects of Vulkan.
static void clear_depth_outside(struct started *d, int parts, int level, int mark) {
    struct image *z = d->i;
    move(z, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdClearDepthStencilImage(cmd, z->i, z->at, &(VkClearDepthStencilValue){depth_of(level), mark}, 1, &(VkImageSubresourceRange){parts * 2, 0, 1, 0, 1});
    move(z, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    if (parts & 1) memset(d->z, level, sizeof d->z);
    if (parts & 2) memset(d->s, mark, sizeof d->s);
}
static void copy_depth(struct started *from, struct started *to) {
    VkImageCopy c[3];
    struct started before = *from;
    int n = 1 + roll(3), x = 0;
    for (int i = 0; i < n; i++) { // next to each other, or the aspects one by one
        int parts = 1 + roll(3), w = 1 + roll(W / 3), h = 1 + roll(H), y = roll(H - h + 1), at[2] = {roll(W - w + 1), roll(H - h + 1)};
        if (!roll(4)) w = W - x, h = H, y = at[0] = at[1] = 0;
        c[i] = (VkImageCopy){{parts * 2, 0, 0, 1}, {at[0], at[1], 0}, {parts * 2, 0, 0, 1}, {x, y, 0}, {w, h, 1}};
        for (int k = 0; k < h * w; k++) {
            int u = k % w, v = k / w;
            if (parts & 1) to->z[y + v][x + u] = before.z[at[1] + v][at[0] + u];
            if (parts & 2) to->s[y + v][x + u] = before.s[at[1] + v][at[0] + u];
        }
        x += w;
        if (x + W / 3 > W) n = i + 1;
    }
    move(from->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    move(to->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    vkCmdCopyImage(cmd, from->i->i, from->i->at, to->i->i, to->i->at, n, c);
    move(from->i, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
    move(to->i, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
}

static void started(int arg) {
    int linear = arg & 1, srgb = arg & 2, apart = arg & 4;
    NEED(vkCmdClearDepthStencilImage)
    rolled = (uint32_t)arg * 7919 + 211;
    start_rects = buffer(START_RECTS * 6 * sizeof(struct vertex), VERTICES, 0), start_used = 0;
    for (int i = 0; i < START_COLORS; i++) starts_c[i] = target(&formats[i && srgb ? SRGB : RGBA8]);
    for (int i = 0; i < START_DEPTHS; i++) starts_z[i].i = depth_image(&depth_formats[1], VK_IMAGE_USAGE_TRANSFER_DST_BIT | (linear || !i ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0));
    struct image *see[START_DEPTHS];
    struct pass passes[3][START_DEPTHS + 1], reads[START_DEPTHS];
    VkPipeline pipes[3][START_DEPTHS + 1][2], levels, marks[START_MARKS];
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipelineDepthStencilStateCreateInfo none = p.ds;
    for (int c = 0; c < 3; c++)
        for (int z = 0; z <= START_DEPTHS; z++) {
            struct image *first = starts_c[c == 1], *second = c == 2 ? starts_c[1] : 0;
            passes[c][z] = make_pass(first, second, z < START_DEPTHS ? starts_z[z].i : 0, 1);
            for (int mark = 0; mark < 2; mark++) {
                p.ds = none;
                if (z < START_DEPTHS) {
                    p.ds.depthTestEnable = p.ds.depthWriteEnable = p.ds.stencilTestEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
                    p.ds.front = p.ds.back = (VkStencilOpState){VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS, 255, 255, 1 + mark};
                }
                if (second) p.fs = COLOR2_FS, p.fs_size = sizeof COLOR2_FS;
                else p.fs = COLOR_FS, p.fs_size = sizeof COLOR_FS;
                pipes[c][z][mark] = build(&p, &passes[c][z]);
            }
        }
    p.fs = COLOR_FS, p.fs_size = sizeof COLOR_FS;
    for (int i = 0; i < START_DEPTHS; i++) see[i] = target(&formats[RGBA8]), reads[i] = make_pass(see[i], 0, starts_z[i].i, 1);
    p.ds = none, p.ds.depthTestEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS, p.blend.colorWriteMask = 1;
    levels = build(&p, &reads[0]);
    for (int i = 0; i < START_MARKS; i++) {
        p.ds = none, p.ds.stencilTestEnable = 1, p.blend.colorWriteMask = 2;
        p.ds.front = p.ds.back = (VkStencilOpState){0, 0, 0, VK_COMPARE_OP_EQUAL, 255, 0, i};
        marks[i] = build(&p, &reads[0]);
    }
    static const int all[4] = {0, 0, W, H};
    for (int round = 0; round < START_ROUNDS; round++) {
        begin();
        for (int i = 0; i < START_COLORS && !round; i++) clear_color_outside(starts_c[i], GRAY);
        for (int i = 0; i < START_DEPTHS && !round; i++) clear_depth_outside(&starts_z[i], 3, START_LEVELS - 1, 0);
        for (int step = 0; step < START_STEPS; step++) {
            int kind = roll(7), n = roll(2);
            if (kind < 2) {
                color c;
                some_color(c);
                clear_color_outside(starts_c[n], c);
            } else if (kind == 2) {
                clear_depth_outside(&starts_z[n], 1 + roll(3), roll(START_LEVELS), roll(START_MARKS));
            } else if (kind == 3) {
                int from = linear && n;
                copy_depth(&starts_z[from], &starts_z[!from]);
            } else {
                int which = roll(3), z = roll(START_DEPTHS + 1);
                enter(&passes[which][z]);
                for (int i = roll(3); i > 0; i--) {
                    int b[4], mark = roll(2), level = roll(START_LEVELS);
                    color c;
                    some_box(b), some_color(c);
                    use(pipes[which][z][mark]);
                    start_rect(b, c, depth_of(level));
                    color swapped = {c[1], c[0], c[2], c[3]}; // as the shader with two colors does
                    if (which != 1) fill(starts_c[0], b[0], b[1], b[2], b[3], c);
                    if (which != 0) fill(starts_c[1], b[0], b[1], b[2], b[3], which == 2 ? swapped : c);
                    for (int y = b[1]; y < b[3] && z < START_DEPTHS; y++)
                        memset(starts_z[z].z[y] + b[0], level, b[2] - b[0]), memset(starts_z[z].s[y] + b[0], 1 + mark, b[2] - b[0]);
                }
                leave();
            }
            if (apart && !roll(4)) run(), begin();
        }
        for (int i = 0; i < START_DEPTHS; i++) {
            static const color black = {0, 0, 0, 1};
            clear_color_outside(see[i], black);
            enter(&reads[i]);
            use(levels);
            for (int k = 1; k < START_LEVELS; k++) start_rect(all, (color){k * 32 / 255.f, 0, 0, 1}, k / (float)START_LEVELS);
            for (int k = 1; k < START_MARKS; k++) use(marks[k]), start_rect(all, (color){0, k * 80 / 255.f, 0, 1}, 0);
            leave();
            for (int k = 0; k < W * H; k++) {
                float *want = see[i]->want[k / W][k % W];
                want[0] = starts_z[i].z[k / W][k % W] * 32 / 255.f, want[1] = starts_z[i].s[k / W][k % W] * 80 / 255.f;
            }
        }
        run();
        for (int i = 0; i < START_COLORS; i++) compare(starts_c[i], i ? "the second color" : "the first color");
        for (int i = 0; i < START_DEPTHS; i++) compare(see[i], i ? "depth and stencil of the second image" : "depth and stencil of the first image");
    }
}
static void add_starts(void) {
    for (int i = 0; i < START_KINDS * START_SEEDS; i++) add(started, i, "starts-%d%s", i / START_KINDS, start_kinds[i % START_KINDS]);
}
