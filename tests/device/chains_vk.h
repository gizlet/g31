// Small passes of one submission, many of which read what others have drawn: with their pixels,
// with their vertices, and in blits and copies between them. They come from random numbers, and
// a model on the CPU has the same pictures. A part of vkcheck.c.
enum { LINKS = 4, LINK_STEPS = 60, LINK_ROUNDS = 3, LINK_QUADS = 1024, LINK_CHECKS = 4 };
static const char *const link_ways[] = {"", "-formats", "-deep"};
enum { LINK_WAYS = sizeof link_ways / sizeof *link_ways };
static struct link { struct image *t; struct pass clear, keep; VkDescriptorSet seen[2]; } links[LINKS];

static void some_rect(int r[4]) {
    r[0] = roll(W), r[1] = roll(H), r[2] = r[0] + 1 + roll(W - r[0]), r[3] = r[1] + 1 + roll(H - r[1]);
    if (!roll(4)) r[0] = r[1] = 0, r[2] = W, r[3] = H;
}
static void chained(int arg) {
    int way = arg % LINK_WAYS, deep = way == 2, quads = 0;
    static color old[H][W];
    rolled = (uint32_t)arg * 7919 + 211;
    VkDescriptorType type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    VkDescriptorSetLayout l[2] = {set_layout(1, type, VK_SHADER_STAGE_FRAGMENT_BIT), set_layout(1, type, VK_SHADER_STAGE_VERTEX_BIT)};
    VkSampler nearest = part_sampler(VK_FILTER_NEAREST);
    for (int i = 0; i < LINKS; i++) {
        struct link *k = &links[i];
        const struct format *f = &formats[way != 1 ? RGBA8 : (int[]){RGBA8, BGRA8, RGBA16F, RGBA8}[i]];
        VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        k->t = image(f, way == 1 && i == 3 ? usage | VK_IMAGE_USAGE_STORAGE_BIT : usage, 1); // the last one has rows
        struct image *z = deep ? depth_image(&depth_formats[1], 0) : 0;
        k->clear = make_pass(k->t, 0, z, 0), k->keep = make_pass(k->t, 0, z, 1);
        for (int v = 0; v < 2; v++) {
            k->seen[v] = descriptors(l[v], 1, type);
            VkDescriptorImageInfo ii = {nearest, k->t->v, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
            VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = k->seen[v], .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
            vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
        }
    }
    VkPipeline flat[LINKS], shown[LINKS], cells[LINKS];
    struct pipe p = PIPE(RECT_VS, COLOR_FS), q = PIPE(PLACE_VS, TEXTURE_FS), r = PIPE(TEXTURE_VS, COLOR_FS);
    vertex_input(&p), part_place(&q, l[0]), r.layout = layout(l[1]);
    if (deep) p.ds.depthTestEnable = p.ds.depthWriteEnable = 1, p.ds.depthCompareOp = VK_COMPARE_OP_LESS_OR_EQUAL, q.ds = r.ds = p.ds;
    for (int i = 0; i < LINKS; i++) flat[i] = build(&p, &links[i].keep), shown[i] = build(&q, &links[i].keep), cells[i] = build(&r, &links[i].keep);
    // The vertices of the quads, and room for one picture of each image.
    struct buffer vb = buffer(LINK_QUADS * 6 * sizeof(struct vertex), VERTICES, 0), places = buffer(LINK_QUADS * sizeof corners, VERTICES, 0);
    struct buffer tray = buffer(W * H * 8, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    begin();
    for (int i = 0; i < LINKS; i++) enter(&links[i].clear), leave();
    for (int round = 0; round < LINK_ROUNDS; round++) {
        for (int step = 0; step < LINK_STEPS; step++) {
            int a = roll(LINKS), b = (a + 1 + roll(LINKS - 1)) % LINKS, what = roll(16), at[4];
            struct image *to = links[a].t, *from = links[b].t;
            color c = {roll(16) / 15.f, roll(16) / 15.f, roll(16) / 15.f, 1};
            struct pass *pass = roll(5) ? &links[a].keep : &links[a].clear;
            some_rect(at);
            if (what < 5) { // squares of one color, sometimes with vertices that the GPU brings
                move(to, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                int n = roll(3) ? 1 : 1 + roll(5), moved = !roll(4);
                struct vertex v[6];
                if (moved) {
                    quad_at(v, at[0], at[1], at[2], at[3], 0.5f, c);
                    vkCmdUpdateBuffer(cmd, vb.b, (VkDeviceSize)quads * sizeof v, sizeof v, v);
                    sync_all();
                }
                enter(pass);
                use(flat[a]);
                bind(0, &vb, 0);
                for (int i = 0; i < n; i++, quads++) {
                    if (i || !moved) {
                        some_rect(at), c[i % 3] = roll(16) / 15.f;
                        quad_at((struct vertex *)vb.map + quads * 6, at[0], at[1], at[2], at[3], 0.5f, c);
                    }
                    vkCmdDraw(cmd, 6, 1, 6 * (uint32_t)quads, 0);
                    fill(to, at[0], at[1], at[2], at[3], c);
                }
                leave();
            } else if (what < 11) { // a part of another image at the same place
                move(from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), move(to, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                float(*v)[2] = (float(*)[2])places.map + quads * 6;
                for (int i = 0; i < 6; i++) v[i][0] = (float)at[corners[i][0] ? 2 : 0] / W, v[i][1] = (float)at[corners[i][1] ? 3 : 1] / H;
                enter(pass);
                use(shown[a]);
                bind(0, &places, 0);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, q.layout, 0, 1, &links[b].seen[0], 0, 0);
                vkCmdDraw(cmd, 6, 1, 6 * (uint32_t)quads++, 0);
                leave();
                for (int y = at[1]; y < at[3]; y++) memcpy(to->want[y][at[0]], from->want[y][at[0]], (size_t)(at[2] - at[0]) * sizeof(color));
            } else if (what < 13) { // cells with colors that the vertex shader finds in another image
                int first = roll(16), n = 1 + roll(16 - first);
                move(from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL), move(to, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
                enter(pass);
                use(cells[a]);
                vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, r.layout, 0, 1, &links[b].seen[1], 0, 0);
                vkCmdDraw(cmd, 6 * (uint32_t)n, 1, 6 * (uint32_t)first, 0);
                leave();
                for (int i = first; i < first + n; i++) cell(to, i, from->want[i / 4 * CELL + CELL / 2][i % 4 * CELL + CELL / 2]);
            } else if (what == 13) { // a blit to another place
                int x = roll(W - at[2] + at[0] + 1), y = roll(H - at[3] + at[1] + 1);
                move(from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), move(to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkImageSubresourceLayers one = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                VkImageBlit part = {one, {{at[0], at[1], 0}, {at[2], at[3], 1}}, one, {{x, y, 0}, {x + at[2] - at[0], y + at[3] - at[1], 1}}};
                vkCmdBlitImage(cmd, from->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, to->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &part, VK_FILTER_NEAREST);
                sync_all();
                for (int i = at[1]; i < at[3]; i++) memcpy(to->want[y + i - at[1]][x], from->want[i][at[0]], (size_t)(at[2] - at[0]) * sizeof(color));
            } else if (what == 14) { // a clear of the whole image
                move(to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkClearColorValue value = {.float32 = {c[0], c[1], c[2], 1}};
                vkCmdClearColorImage(cmd, to->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
                sync_all();
                fill(to, 0, 0, W, H, c);
            } else if (to->f->f == from->f->f) { // a copy through a buffer, upwards by some rows
                int up = roll(H);
                move(from, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL), move(to, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
                VkBufferImageCopy whole = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}}, rest = whole;
                rest.bufferOffset = (VkDeviceSize)(up * W * to->f->bytes), rest.imageExtent.height = (uint32_t)(H - up);
                vkCmdCopyImageToBuffer(cmd, from->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, tray.b, 1, &whole);
                sync_all();
                vkCmdCopyBufferToImage(cmd, tray.b, to->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &rest);
                sync_all();
                memcpy(old, from->want, sizeof old);
                memcpy(to->want, old[up], (size_t)(H - up) * sizeof *old);
            }
        }
        run();
        for (int i = 0; i < LINKS; i++) compare(links[i].t, "after many passes");
        begin();
    }
    run();
}

static void add_chains(void) {
    for (int i = 0; i < LINK_WAYS * LINK_CHECKS; i++) add(chained, i, "chain-%d%s", i / LINK_WAYS, link_ways[i % LINK_WAYS]);
}
