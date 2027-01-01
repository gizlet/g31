// Passes and blits that write images of every color format, a part of vkcheck.c.

// What a clear has to say for texel n: numbers as the format has them.
static VkClearColorValue kind_value(int k, int n) {
    uint8_t texel[16] = {0};
    VkClearColorValue v;
    kind_texel(k, texel, n, v.float32);
    if (k >= ROWS || (rows[k].kind != UINTS && rows[k].kind != SINTS)) return v;
    const struct row *r = &rows[k];
    uint32_t words[4] = {0, 0, 0, 1};
    for (int i = 0; i < r->parts; i++) {
        words[i] = 0;
        memcpy(&words[i], texel + (r->bits ? i * r->bits / 8 : 0), r->bits ? (size_t)r->bits / 8 : 4);
        if (!r->bits) words[i] = words[i] >> 10 * i & (i == 3 ? 3 : 1023);
        else if (r->kind == SINTS) words[i] = (uint32_t)((int32_t)(words[i] << (32 - r->bits)) >> (32 - r->bits));
    }
    memcpy(v.uint32, words, sizeof words);
    return v;
}
static struct buffer place_at(int x0, int y0, int x1, int y1) {
    float v[6][2];
    for (int i = 0; i < 6; i++) v[i][0] = (float)(corners[i][0] > 0 ? x1 : x0) / W, v[i][1] = (float)(corners[i][1] > 0 ? y1 : y0) / H;
    return buffer(sizeof v, VERTICES, v);
}
static struct shown shown_as(const struct image *t) {
    return (struct shown){.i = t->i, .v = t->v, .all = VK_IMAGE_ASPECT_COLOR_BIT, .aspect = VK_IMAGE_ASPECT_COLOR_BIT, .layers = 1, .levels = 1};
}
// A pipeline that shows an image of this kind.
static struct gallery kind_gallery(struct image *to, int k, const struct image *t) {
    struct pipe floats = PIPE(PLACE_VS, TEXELS_FS), ints = PIPE(PLACE_VS, TEXELS_INT_FS), uints = PIPE(PLACE_VS, TEXELS_UINT_FS);
    int numbers = k < ROWS ? rows[k].kind : UNORM;
    struct shown s = shown_as(t);
    return gallery(to, numbers == UINTS ? uints : numbers == SINTS ? ints : floats, 1, &s);
}

// A pass that clears, draws a rectangle with texels of another image and clears a part. A
// second one keeps all that, and its draw writes red and blue only, the larger numbers if the
// format blends. Then a blit to a third image, one half turned around and the other enlarged.
static void kind_target(int k) {
    if (!(kind_features(k) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) skip("%s is no target", kind_name(k));
    int numbers = k < ROWS ? rows[k].kind : UNORM, whole = numbers == UINTS || numbers == SINTS;
    int blends = !whole && kind_features(k) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT;
    static struct format f;
    f = (struct format){kind_name(k), kind_format(k), 4, 1, 0, kind_bytes(k)};
    VkImageUsageFlags moved = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    struct image *t = image(&f, moved | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, 1), *back = image(&f, moved, 1), *seen = target(&formats[RGBA8]);
    struct shown from = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct buffer b = buffer((VkDeviceSize)(W * H * kind_bytes(k)), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    struct buffer one = place_at(16, 8, 48, 40), two = place_at(4, 24, 36, 60);
    struct pipe floats = PIPE(PLACE_VS, TEXELS_FS), ints = PIPE(PLACE_VS, THROUGH_INT_FS), uints = PIPE(PLACE_VS, THROUGH_UINT_FS);
    struct pipe draw = numbers == UINTS ? uints : numbers == SINTS ? ints : floats, more = draw;
    struct gallery g = gallery(t, draw, 1, &from), see = kind_gallery(seen, k, t), see_back = kind_gallery(seen, k, back);
    struct pass again = make_pass(t, 0, 0, 1);
    more.blend.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_B_BIT;
    if (blends)
        more.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_MAX, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_MAX, more.blend.colorWriteMask};
    part_place(&more, set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT));
    VkPipeline second = build(&more, &again);
    VkClearColorValue first = kind_value(k, 77), part = kind_value(k, 1234);
    begin();
    turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    load_image(&from, k, &b, 300);
    turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    enter_with(&g.pass, first.float32, 1, 0);
    whole_target(g.p, g.l, g.set, &one);
    VkClearAttachment a = {VK_IMAGE_ASPECT_COLOR_BIT, 0, {.color = part}};
    VkClearRect r = {{{40, 30}, {20, 20}}, 0, 1};
    vkCmdClearAttachments(cmd, 1, &a, 1, &r);
    leave();
    enter(&again);
    whole_target(second, more.layout, g.set, &two);
    leave();
    move(t, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    visit(&see);
    run();
    static color want[H][W];
    uint8_t texel[16];
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            color c;
            float *to = want[y][x];
            kind_texel(k, texel, 77, to);
            kind_texel(k, texel, 300 + y * W + x, c);
            if (x >= 16 && x < 48 && y >= 8 && y < 40) memcpy(to, c, sizeof c);
            if (x >= 40 && x < 60 && y >= 30 && y < 50) kind_texel(k, texel, 1234, to);
            if (x >= 4 && x < 36 && y >= 24 && y < 60)
                for (int i = 0; i < 3; i += 2) to[i] = blends ? fmaxf(to[i], c[i]) : c[i];
        }
    memcpy(seen->want, want, sizeof want);
    compare(seen, "after two passes");
    if (!(kind_features(k) & VK_FORMAT_FEATURE_BLIT_DST_BIT)) return fail("no target for blits");
    begin();
    move(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
    move(back, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkImageSubresourceLayers all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    VkImageBlit regions[2] = {{all, {{0, 0, 0}, {W / 2, H, 1}}, all, {{W / 2, 0, 0}, {0, H, 1}}}, {all, {{10, 10, 0}, {26, 42, 1}}, all, {{W / 2, 0, 0}, {W, H, 1}}}};
    vkCmdBlitImage(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, back->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 2, regions, VK_FILTER_NEAREST);
    sync_all();
    move(back, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    visit(&see_back);
    run();
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) memcpy(seen->want[y][x], x < W / 2 ? want[y][W / 2 - 1 - x] : want[10 + y / 2][10 + (x - W / 2) / 2], sizeof(color));
    compare(seen, "after a blit");
}

static void mixed_targets(int how) {
    (void)how;
    enum { HALVES = 33, NUMBERS = 34 }; // rgba16f and r32ui
    static struct format fa, fb;
    fa = (struct format){kind_name(HALVES), kind_format(HALVES), 4, 1, 0, 8}, fb = (struct format){kind_name(NUMBERS), kind_format(NUMBERS), 4, 1, 0, 4};
    if (!(kind_features(HALVES) & kind_features(NUMBERS) & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) skip("no such targets");
    VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    struct image *a = image(&fa, usage, 1), *b = image(&fb, usage, 1), *seen = target(&formats[RGBA8]);
    struct shown from = show_image(ROW_RGBA8, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    struct buffer texels = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), vb = buffer(sizeof corners, VERTICES, corners);
    struct gallery g = gallery(seen, (struct pipe)PIPE(PLACE_VS, TEXELS_FS), 1, &from), see[2] = {kind_gallery(seen, HALVES, a), kind_gallery(seen, NUMBERS, b)};
    struct pass pass = make_pass(a, b, 0, 0);
    struct pipe p = PIPE(PLACE_VS, PAIR_FS);
    part_place(&p, set_layout(1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_SHADER_STAGE_FRAGMENT_BIT));
    VkPipeline pipeline = build(&p, &pass);
    for (int round = 0; round < 2; round++) {
        begin();
        if (!round) {
            turn_image(&from, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
            load_image(&from, ROW_RGBA8, &texels, 40);
            turn_image(&from, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
            enter(&pass);
            whole_target(pipeline, p.layout, g.set, &vb);
            leave();
            move(a, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), move(b, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        }
        visit(&see[round]);
        run();
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                float *c = seen->want[y][x];
                uint8_t texel[16];
                kind_texel(ROW_RGBA8, texel, 40 + y * W + x, c);
                for (int i = 0; i < 4; i++) c[i] = fmaxf(c[i] * 2 - 1, 0);
                if (round) memcpy(c, (color){x * 4 / 255.f, 0, 0, 1 / 255.f}, sizeof(color));
            }
        compare(seen, round ? "the whole numbers" : "the floats");
    }
}

static void add_targets(void) {
    for (int k = 0; k < TEXEL_DEPTHS; k++) add(kind_target, k, "target-%s", kind_name(k));
    add(mixed_targets, 0, "target-mixed");
}
