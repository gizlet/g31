// Images and texel buffers that compute shaders load and store, a part of vkcheck.c.
enum { STORED = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT };
enum { AN_IMAGE = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, A_BUFFER = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, A_ROW = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, A_PICTURE = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER };

// A compute shader with two sets.
struct desk { VkDescriptorSet s, other; VkPipelineLayout l; VkPipeline p; };
static struct desk desk(const uint32_t *code, size_t size, uint32_t count, const int *types, uint32_t pushed) {
    enum { STAGE = VK_SHADER_STAGE_COMPUTE_BIT };
    struct desk d;
    VkDescriptorSetLayoutBinding b[8];
    VkDescriptorPoolSize sizes[8];
    for (uint32_t i = 0; i < count; i++) b[i] = (VkDescriptorSetLayoutBinding){i, types[i], 1, STAGE, 0}, sizes[i] = (VkDescriptorPoolSize){types[i], 2};
    VkDescriptorSetLayout sets = set_of(count, b);
    VkPushConstantRange r = {STAGE, 0, pushed};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1, .pSetLayouts = &sets, .pushConstantRangeCount = !!pushed, .pPushConstantRanges = &r};
    must(vkCreatePipelineLayout(dev, &li, 0, &d.l), "vkCreatePipelineLayout");
    d.p = special_kernel(code, size, d.l, 0);
    VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 2, .poolSizeCount = count, .pPoolSizes = sizes};
    VkDescriptorPool dp;
    must(vkCreateDescriptorPool(dev, &pi, 0, &dp), "vkCreateDescriptorPool");
    VkDescriptorSetLayout both[2] = {sets, sets};
    VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, .descriptorPool = dp, .descriptorSetCount = 2, .pSetLayouts = both};
    VkDescriptorSet s[2];
    must(vkAllocateDescriptorSets(dev, &ai, s), "vkAllocateDescriptorSets");
    d.s = s[0], d.other = s[1];
    return d;
}
static void lay(VkDescriptorSet s, uint32_t slot, int type, VkImageView v, VkSampler sampler) {
    VkDescriptorImageInfo ii = {sampler, v, type == A_PICTURE ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = slot, .descriptorCount = 1, .descriptorType = type, .pImageInfo = &ii};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
}
static void lay_row(VkDescriptorSet s, uint32_t slot, struct buffer *b, VkFormat f, VkDeviceSize offset, VkDeviceSize range) {
    ROW_CALLS(NEED)
    VkBufferViewCreateInfo i = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = b->b, .format = f, .offset = offset, .range = range};
    VkBufferView v = 0;
    must(vkCreateBufferView(dev, &i, 0, &v), "vkCreateBufferView");
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = s, .dstBinding = slot, .descriptorCount = 1, .descriptorType = A_ROW, .pTexelBufferView = &v};
    vkUpdateDescriptorSets(dev, 1, &w, 0, 0);
}
static void work(const struct desk *d, VkDescriptorSet s, uint32_t x, uint32_t y, uint32_t z) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->p);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->l, 0, 1, &s, 0, 0);
    vkCmdDispatch(cmd, x, y, z);
    sync_all();
}

// All formats that every driver has, with the number that SPIR-V gives them.
static const struct stored { int row; uint32_t number; } stored_rows[] = {
    {8, 4}, {9, 5}, {10, 32}, {11, 23}, {31, 31}, {32, 22}, {33, 2}, {34, 33}, {35, 24}, {36, 3}, {37, 35}, {38, 25}, {39, 6}, {40, 30}, {41, 21}, {42, 1},
};
enum { STORED_ROWS = sizeof stored_rows / sizeof *stored_rows };
// What a shader finds in a texel, as words.
static void stored_numbers(const struct row *r, const uint8_t *p, uint32_t to[4]) {
    int whole = r->kind == UINTS || r->kind == SINTS, bytes = r->bits / 8;
    float f[4] = {0, 0, 0, 1};
    uint32_t u[4] = {0, 0, 0, 1};
    for (int i = 0; i < r->parts; i++) {
        uint32_t bits = 0;
        memcpy(&bits, p + i * bytes, bytes);
        int32_t with_sign = (int32_t)(bits << (32 - r->bits)) >> (32 - r->bits);
        u[i] = r->kind == SINTS ? (uint32_t)with_sign : bits;
        if (r->kind == UNORM) f[i] = bits / 255.f;
        else if (r->kind == SNORM) f[i] = with_sign < -127 ? -1 : with_sign / 127.f;
        else if (bytes == 2) f[i] = half((uint16_t)bits);
        else memcpy(&f[i], &bits, 4);
    }
    memcpy(to, whole ? (void *)u : (void *)f, 16);
}
static void stored_format(int n) {
    const struct row *r = &rows[stored_rows[n].row];
    int k = stored_rows[n].row, bytes = row_bytes(r);
    if (!(kind_features(k) & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) fail("no storage images of this format");
    const uint32_t *from = r->kind == UINTS ? STORED_UINT_CS : r->kind == SINTS ? STORED_INT_CS : STORED_CS;
    size_t size = r->kind == UINTS ? sizeof STORED_UINT_CS : r->kind == SINTS ? sizeof STORED_INT_CS : sizeof STORED_CS;
    uint32_t *words = calloc(1, size);
    memcpy(words, from, size);
    for (size_t at = 5; at < size / 4; at += words[at] >> 16)
        if ((words[at] & 0xffff) == 25) words[at + 8] = stored_rows[n].number; // OpTypeImage
    struct desk d = desk(words, size, 3, (const int[]){AN_IMAGE, AN_IMAGE, A_BUFFER}, 0);
    struct shown a = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, STORED | VK_IMAGE_USAGE_SAMPLED_BIT);
    struct shown b = show_image(k, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){W, H, 1}, 1, 1, STORED | VK_IMAGE_USAGE_SAMPLED_BIT);
    struct buffer in = buffer((VkDeviceSize)(W * H * bytes), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), out = buffer((VkDeviceSize)(W * H * bytes), VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    struct buffer found = buffer(W * H * 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0);
    for (uint32_t i = 0; i < W * H * (uint32_t)bytes; i++) ((uint8_t *)in.map)[i] = (uint8_t)mixed(i);
    if (r->kind == FLOATS) // no infinities and nothing that is no number
        for (int i = 0; i < W * H; i++) { color c; put_texel(r, (uint8_t *)in.map + i * bytes, i, c); }
    lay(d.s, 0, AN_IMAGE, a.v, 0), lay(d.s, 1, AN_IMAGE, b.v, 0), describe(d.s, 2, A_BUFFER, &found);
    begin();
    turn_image(&a, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy whole = {.imageSubresource = {a.aspect, 0, 0, 1}, .imageExtent = {W, H, 1}};
    vkCmdCopyBufferToImage(cmd, in.b, a.i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    turn_image(&a, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL);
    turn_image(&b, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    work(&d, d.s, W / 8, H / 8, 1);
    vkCmdCopyImageToBuffer(cmd, b.i, VK_IMAGE_LAYOUT_GENERAL, out.b, 1, &whole);
    sync_all();
    run();
    for (int i = 0; i < W * H; i++) {
        uint32_t want[4];
        stored_numbers(r, (uint8_t *)in.map + i * bytes, want);
        const uint32_t *got = (uint32_t *)found.map + 4 * i;
        for (int j = 0; j < 4; j++) {
            float w, g;
            memcpy(&w, &want[j], 4), memcpy(&g, &got[j], 4);
            int same = r->kind == UNORM || r->kind == SNORM ? fabsf(w - g) < 1e-6f : want[j] == got[j];
            if (!same) return fail("number %d of texel %d is 0x%x instead of 0x%x", j, i, got[j], want[j]);
        }
        const uint8_t *to = (uint8_t *)out.map + (i % W * W + i / W) * bytes, *of = (uint8_t *)in.map + i * bytes;
        uint32_t again[4];
        stored_numbers(r, to, again); // -128 and -127 stand for the same number
        if (memcmp(to, of, (size_t)bytes) && (r->kind != SNORM || memcmp(again, want, 16))) return fail("texel %d has other bytes: 0x%x instead of 0x%x", i, to[0], of[0]);
    }
}

// Images of every shape with a level and layers that the shader does not see.
enum { PLACES = 5, UNTOUCHED = 0xabcd };
static const struct { VkImageType type; VkImageViewType view; VkExtent3D size; uint32_t layers, first, count; } places[PLACES] = {
    {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D, {2048, 1, 1}, 2, 1, 1}, {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D_ARRAY, {128, 1, 1}, 18, 1, 16},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, {32, 32, 1}, 6, 1, 4}, {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, {32, 32, 1}, 7, 1, 6},
    {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, {32, 32, 8}, 1, 0, 1},
};
static void stored_places(int small) {
    const int types[7] = {AN_IMAGE, AN_IMAGE, AN_IMAGE, AN_IMAGE, AN_IMAGE, A_ROW, A_BUFFER};
    struct desk d = small ? desk(PLACES_CSS, sizeof PLACES_CSS, 7, types, 4) : desk(PLACES_CS, sizeof PLACES_CS, 7, types, 4);
    enum { R32UI = 34, LEVELS = 3, FIRST = 1000000 };
    VkImage images[PLACES];
    struct buffer row = buffer(256 + 4096 + 256, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, 0), out = buffer(4 * 30, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0), copies = buffer(1 << 19, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    memset(out.map, 0, out.size);
    for (size_t i = 0; i < row.size / 4; i++) ((uint32_t *)row.map)[i] = UNTOUCHED;
    for (int i = 0; i < PLACES; i++) {
        VkImageCreateInfo c = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = i == 3 ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0, .imageType = places[i].type, .format = VK_FORMAT_R32_UINT,
            .extent = places[i].size, .mipLevels = LEVELS, .arrayLayers = places[i].layers, .samples = 1, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = STORED};
        must(vkCreateImage(dev, &c, 0, &images[i]), "vkCreateImage");
        VkMemoryRequirements q;
        vkGetImageMemoryRequirements(dev, images[i], &q);
        VkDeviceSize at;
        VkDeviceMemory m = back(&q, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, &at);
        must(vkBindImageMemory(dev, images[i], m, at), "vkBindImageMemory");
        VkImageViewCreateInfo v = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = images[i], .viewType = places[i].view, .format = VK_FORMAT_R32_UINT,
            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 1, 1, places[i].first, places[i].count}};
        VkImageView view;
        must(vkCreateImageView(dev, &v, 0, &view), "vkCreateImageView");
        lay(d.s, (uint32_t)i, AN_IMAGE, view, 0);
    }
    lay_row(d.s, 5, &row, VK_FORMAT_R32_UINT, 256, 4096);
    describe(d.s, 6, A_BUFFER, &out);
    begin();
    uint32_t first = FIRST;
    vkCmdPushConstants(cmd, d.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, 4, &first);
    for (int i = 0; i < PLACES; i++) {
        struct shown t = {.i = images[i], .all = VK_IMAGE_ASPECT_COLOR_BIT, .layers = (int)places[i].layers, .levels = LEVELS};
        turn_image(&t, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
        VkClearColorValue c = {.uint32 = {UNTOUCHED}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, LEVELS, 0, places[i].layers};
        vkCmdClearColorImage(cmd, images[i], VK_IMAGE_LAYOUT_GENERAL, &c, 1, &all);
    }
    sync_all();
    work(&d, d.s, 4, 4, 2);
    VkDeviceSize starts[PLACES][LEVELS], at = 0;
    for (int i = 0; i < PLACES; i++) for (uint32_t level = 0; level < LEVELS; level++) {
        VkExtent3D e = {places[i].size.width >> level, places[i].size.height >> level, places[i].size.depth >> level};
        e.height += !e.height, e.depth += !e.depth;
        VkBufferImageCopy c = {.bufferOffset = starts[i][level] = at, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, places[i].layers}, .imageExtent = e};
        vkCmdCopyImageToBuffer(cmd, images[i], VK_IMAGE_LAYOUT_GENERAL, copies.b, 1, &c);
        at += 4ull * e.width * e.height * e.depth * places[i].layers;
    }
    sync_all();
    run();
    static const char *const names[] = {"a line", "lines", "layers", "a cube", "a volume", "a buffer"};
    for (int i = 0; i < PLACES; i++) for (uint32_t level = 0; level < LEVELS; level++) {
        uint32_t w = places[i].size.width >> level, h = places[i].size.height >> level, slices = places[i].size.depth >> level;
        h += !h, slices += !slices;
        const uint32_t *got = (uint32_t *)((char *)copies.map + starts[i][level]);
        for (uint32_t layer = 0; layer < places[i].layers * slices; layer++) for (uint32_t y = 0; y < h; y++) for (uint32_t x = 0; x < w; x++, got++) {
            uint32_t z = layer - places[i].first, want = UNTOUCHED, px = x, py = y, pz = z;
            if (i == 0) px = x % 16, py = x / 16 % 16, pz = z ? 99 : x / 256;
            else if (i == 1) px = x % 16, py = z, pz = z < 16 ? x / 16 : 99;
            if (level == 1 && pz < 4) want = FIRST + px + 64 * py + 4096 * pz + (uint32_t)i;
            if (*got != want) return fail("%s: level %u, layer %u, texel %u,%u is %u instead of %u", names[i], level, layer, x, y, *got, want);
        }
    }
    for (uint32_t i = 0; i < row.size / 4; i++) {
        uint32_t x = i - 64, want = x < 1024 ? FIRST + x % 16 + 64 * (x / 16 % 16) + 4096 * (x / 256) + 5 : UNTOUCHED, got = ((uint32_t *)row.map)[i];
        if (got != want) return fail("a buffer: texel %d is %u instead of %u", (int)x, got, want);
    }
    static const uint32_t sizes[3][6] = {{1024, 64, 16, 16, 16, 1024}, {1, 16, 16, 16, 16, 1}, {1, 1, 4, 6, 4, 1}};
    const uint32_t *found = out.map;
    for (int i = 0; i < 18; i++) if (found[i] != sizes[i / 6][i % 6]) return fail("%s: size %d is %u instead of %u", names[i % 6], i / 6, found[i], sizes[i / 6][i % 6]);
    uint32_t sum = 0;
    for (uint32_t y = 0; y < 3; y++) for (uint32_t x = 0; x < 4; x++) sum += FIRST + x + 64 * y + 4096;
    for (uint32_t i = 0; i < 6; i++) if (found[24 + i] != sum + 12 * i) return fail("%s: the sum of what is read again is %u instead of %u", names[i], found[24 + i], sum + 12 * i);
}

static void stored_counts(int small) {
    const int types[3] = {AN_IMAGE, A_ROW, A_BUFFER};
    struct desk d = small ? desk(COUNTS_CSS, sizeof COUNTS_CSS, 3, types, 0) : desk(COUNTS_CS, sizeof COUNTS_CS, 3, types, 0);
    struct shown t = show_image(34, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, (VkExtent3D){8, 2, 1}, 1, 1, STORED | VK_IMAGE_USAGE_SAMPLED_BIT);
    int32_t start[9] = {5000, -5000, 7, -1, 0, -9, -9, -9, -9};
    struct buffer limits = buffer(sizeof start, VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT, start), out = buffer(16384, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, 0), texels = buffer(64, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    lay(d.s, 0, AN_IMAGE, t.v, 0), lay_row(d.s, 1, &limits, VK_FORMAT_R32_SINT, 0, VK_WHOLE_SIZE), describe(d.s, 2, A_BUFFER, &out);
    begin();
    turn_image(&t, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL);
    VkClearColorValue c = {.uint32 = {0xf0}};
    VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cmd, t.i, VK_IMAGE_LAYOUT_GENERAL, &c, 1, &all);
    sync_all();
    work(&d, d.s, 8, 8, 1);
    VkBufferImageCopy whole = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {8, 2, 1}};
    vkCmdCopyImageToBuffer(cmd, t.i, VK_IMAGE_LAYOUT_GENERAL, texels.b, 1, &whole);
    sync_all();
    run();
    const uint32_t *got = texels.map, want[4] = {0xf0 + 4096, UINT32_MAX, 0, 0xf0};
    for (int i = 0; i < 16; i++) {
        uint32_t w = i < 4 ? want[i] : i < 8 ? 0xf0 : 4088 + (uint32_t)i - 8;
        if (got[i] != w) return fail("texel %d is 0x%x instead of 0x%x", i, got[i], w);
    }
    static uint8_t seen[4096];
    for (int i = 0; i < 4096; i++) {
        uint32_t n = ((uint32_t *)out.map)[i] - 0xf0;
        if (n >= 4096 || seen[n]++) return fail("two threads have found %u", n);
    }
    const int32_t *l = limits.map;
    int32_t sum = 7;
    for (int i = 0; i < 4096; i++) sum += i * 7 % 4096 - 2000;
    if (l[0] != -2000 || l[1] != 2095 || l[2] != sum) return fail("the smallest, the largest and the sum are %d, %d and %d, not -2000, 2095 and %d", l[0], l[1], l[2], sum);
    if (l[3] < 0 || l[3] >= 4096 || l[4] != 1) return fail("%d threads have put a number there, the last one %d", l[4], l[3]);
    for (int i = 0; i < 4; i++) if (l[5 + i] < 0 || l[5 + i] >= 4096 || (l[5 + i] & 3) != i) return fail("number %d is %d", i, l[5 + i]);
}

// A picture goes to and fro between two images: a lookup in one, a store to the other. Passes
// draw into them in between, if they can.
enum { PASSED, PASSED_DRAWN, PASSED_ALONE, PASSED_WAYS };
static const char *const passed_ways[] = {"", "-drawn", "-alone"};
static void passed_on(struct image *from, struct image *to, const int by[2]) {
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        const float *c = from->want[(y + by[1]) % H][(x + by[0]) % W];
        memcpy(to->want[y][x], (color){c[1], c[2], c[0], c[3]}, sizeof(color));
    }
}
static void stored_passed(int way) {
    enum { ROUNDS = 12 };
    struct desk d = desk(PASSED_CS, sizeof PASSED_CS, 2, (const int[]){A_PICTURE, AN_IMAGE}, 8);
    VkDescriptorSet sets[2] = {d.s, d.other};
    VkImageUsageFlags usage = STORED | VK_IMAGE_USAGE_SAMPLED_BIT | (way == PASSED_DRAWN ? VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT : 0);
    struct image *t[2] = {image(&formats[RGBA8], usage, 1), image(&formats[RGBA8], usage, 1)};
    struct pass pass[2];
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline cells[2];
    VkSampler s = part_sampler(VK_FILTER_NEAREST);
    for (int i = 0; i < 2; i++) {
        lay(sets[i], 0, A_PICTURE, t[i]->v, s), lay(sets[i], 1, AN_IMAGE, t[!i]->v, 0);
        if (way == PASSED_DRAWN) pass[i] = make_pass(t[i], 0, 0, 1), cells[i] = build(&p, &pass[i]);
    }
    struct buffer in = buffer(W * H * 4, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    for (int i = 0; i < W * H; i++) for (int k = 0; k < 4; k++) {
        uint8_t v = (uint8_t)mixed((uint32_t)(4 * i + k));
        ((uint8_t *)in.map)[4 * i + k] = v, t[0]->want[i / W][i % W][k] = v / 255.f;
    }
    begin();
    move(t[0], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
    VkBufferImageCopy whole = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {W, H, 1}};
    vkCmdCopyBufferToImage(cmd, in.b, t[0]->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &whole);
    for (int round = 0; round < ROUNDS; round++) {
        struct image *from = t[round % 2], *to = t[!(round % 2)];
        if (way == PASSED_DRAWN) {
            color c = {(float)round / ROUNDS, 0.5f, 1 - (float)round / ROUNDS, 1};
            int at = round * 5 % 16;
            move(from, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            enter(&pass[round % 2]);
            use(cells[round % 2]);
            rect(at % 4 * CELL, at / 4 * CELL, at % 4 * CELL + CELL, at / 4 * CELL + CELL, c, .5f);
            cell(from, at, c);
            leave();
        }
        move(from, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        move(to, VK_IMAGE_LAYOUT_GENERAL);
        int by[2] = {round + 1, 3 * round};
        vkCmdPushConstants(cmd, d.l, VK_SHADER_STAGE_COMPUTE_BIT, 0, 8, by);
        work(&d, sets[round % 2], W / 8, H / 8, 1);
        passed_on(from, to, by);
        if (way == PASSED_ALONE) run(), begin();
    }
    run();
    compare(t[0], "the first image"), compare(t[1], "the second image");
}

static void add_storage(void) {
    for (int n = 0; n < STORED_ROWS; n++) add(stored_format, n, "storage-%s", rows[stored_rows[n].row].name);
    add(stored_places, 0, "storage-places");
    add(stored_places, 1, "storage-places-small");
    add(stored_counts, 0, "storage-atomics");
    add(stored_counts, 1, "storage-atomics-small");
    for (int i = 0; i < PASSED_WAYS; i++) add(stored_passed, i, "storage-passed%s", passed_ways[i]);
}
