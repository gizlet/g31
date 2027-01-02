// Submissions with few commands that mostly end with a small copy, and that the program often
// does not wait for: the copies can be made behind, before or between the commands of the next
// one. They come from random numbers, and a model on the CPU has the same bytes. A part of
// vkcheck.c.
enum { TAIL_IMAGES = 4, TAIL_PANS = 3, TAIL_BYTES = 1 << 14, TAIL_JOBS = 4, TAIL_ROUNDS = 320, TAIL_CHECKS = 6 };
static struct tail { struct image *t; uint8_t *want; struct pass pass; VkPipeline flat, slow; } tails[TAIL_IMAGES];
static VkPipelineLayout tail_layout;
// The numbers of the last submissions that have written each byte, and used it.
static struct pan { struct buffer b; int cached, wrote[TAIL_BYTES], used[TAIL_BYTES]; uint8_t want[TAIL_BYTES]; } pans[TAIL_PANS];
static struct { VkCommandBuffer c; VkFence f; int number; } tail_jobs[TAIL_JOBS];
static int tail_number, tail_done;

static uint32_t tail_word(void) { return (uint32_t)roll(1 << 16) << 16 | (uint32_t)roll(1 << 16); }
static void pan_changes(struct pan *p, size_t at, size_t bytes, const void *data) {
    memcpy(p->want + at, data, bytes);
    for (size_t i = at; i < at + bytes; i++) p->wrote[i] = p->used[i] = tail_number;
}
static void pan_serves(struct pan *p, size_t at, size_t bytes) {
    for (size_t i = at; i < at + bytes; i++) p->used[i] = tail_number;
}

// The submission with this number is done, and all before it: the program sees what they have left.
static void tail_seen(int number) {
    if (number > tail_done) tail_done = number;
    for (int i = 0; i < TAIL_PANS; i++) {
        struct pan *p = &pans[i];
        VkMappedMemoryRange r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = p->b.m, .size = VK_WHOLE_SIZE};
        if (p->cached) must(vkInvalidateMappedMemoryRanges(dev, 1, &r), "vkInvalidateMappedMemoryRanges");
        static uint8_t got[TAIL_BYTES];
        memcpy(got, p->b.map, sizeof got);
        for (int k = 0; k < TAIL_BYTES; k++)
            if (p->wrote[k] <= tail_done && got[k] != p->want[k])
                fail("after submission %d byte %d of buffer %d is %d and not %d as submission %d has left it", tail_done, k, i, got[k], p->want[k], p->wrote[k]);
    }
}
// The program changes bytes that nobody uses any more.
static void pan_from_cpu(struct pan *p) {
    size_t bytes = 4 * (size_t)(1 + roll(64)), at = 4 * (size_t)roll((int)(TAIL_BYTES - bytes) / 4 + 1);
    for (size_t i = at; i < at + bytes; i++)
        if (p->used[i] > tail_done) return;
    for (size_t i = at; i < at + bytes; i++) ((uint8_t *)p->b.map)[i] = p->want[i] = (uint8_t)roll(256);
    size_t grain = about.limits.nonCoherentAtomSize, from = at / grain * grain, to = (at + bytes + grain - 1) / grain * grain;
    VkMappedMemoryRange r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = p->b.m, .offset = from, .size = to >= TAIL_BYTES ? VK_WHOLE_SIZE : to - from};
    if (p->cached) must(vkFlushMappedMemoryRanges(dev, 1, &r), "vkFlushMappedMemoryRanges");
}

static void tail_picture(struct tail *t, struct pan *p, int small) {
    int w = 1 + roll(small ? 8 : t->t->w), h = 1 + roll(small ? 8 : t->t->h), x = roll(t->t->w - w + 1), y = roll(t->t->h - h + 1);
    int row = w + (roll(2) ? 0 : roll(9));
    while (((h - 1) * row + w) * 4 > TAIL_BYTES) h = (h + 1) / 2;
    size_t used = (size_t)((h - 1) * row + w) * 4, at = 4 * (size_t)roll((int)(TAIL_BYTES - used) / 4 + 1);
    VkBufferImageCopy c = {.bufferOffset = at, .bufferRowLength = (uint32_t)row, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageOffset = {x, y, 0}, .imageExtent = {(uint32_t)w, (uint32_t)h, 1}};
    int down = roll(3);
    if (down) {
        move(t->t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
        vkCmdCopyImageToBuffer(cmd, t->t->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, p->b.b, 1, &c);
    } else {
        move(t->t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdCopyBufferToImage(cmd, p->b.b, t->t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    }
    for (int i = 0; i < h; i++) {
        uint8_t *texels = t->want + ((y + i) * t->t->w + x) * 4;
        size_t there = at + (size_t)(i * row) * 4;
        if (down) pan_changes(p, there, (size_t)w * 4, texels);
        else memcpy(texels, p->want + there, (size_t)w * 4), pan_serves(p, there, (size_t)w * 4);
    }
}
static void tail_bytes(int small) {
    struct pan *from = &pans[roll(TAIL_PANS)], *to = &pans[roll(TAIL_PANS)];
    int unit = roll(6) ? 4 : 1, most = (small ? 256 : TAIL_BYTES / 2) / unit;
    size_t bytes = (size_t)((1 + roll(most)) * unit), a = (size_t)(roll((TAIL_BYTES / 2 - (int)bytes) / unit + 1) * unit), b = (size_t)(roll((TAIL_BYTES / 2 - (int)bytes) / unit + 1) * unit);
    if (roll(2)) a += TAIL_BYTES / 2;
    else b += TAIL_BYTES / 2;
    vkCmdCopyBuffer(cmd, from->b.b, to->b.b, 1, &(VkBufferCopy){a, b, bytes});
    static uint8_t between[TAIL_BYTES];
    memcpy(between, from->want + a, bytes);
    pan_serves(from, a, bytes), pan_changes(to, b, bytes, between);
}
static void tail_command(int last) {
    struct tail *t = &tails[roll(TAIL_IMAGES)];
    struct pan *p = &pans[roll(TAIL_PANS)];
    int what = last ? 6 + roll(3) : roll(9), w = t->t->w, h = t->t->h;
    if (what < 3) { // a square, sometimes so that the GPU has to do for a while
        uint32_t word = tail_word();
        int at[4] = {roll(w), roll(h)};
        at[2] = at[0] + 1 + roll(w - at[0]), at[3] = at[1] + 1 + roll(h - at[1]);
        struct { float rect[4]; color c; } push = {{at[0] * 2.f / w - 1, at[1] * 2.f / h - 1, at[2] * 2.f / w - 1, at[3] * 2.f / h - 1}, {0}};
        for (int i = 0; i < 4; i++) push.c[i < 3 && t->t->f->f == VK_FORMAT_B8G8R8A8_UNORM ? 2 - i : i] = (word >> 8 * i & 255) / 255.f;
        move(t->t, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        enter(&t->pass);
        if (!roll(3)) {
            use(t->slow);
            vkCmdPushConstants(cmd, tail_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
            vkCmdDraw(cmd, 4, 1 + (uint32_t)roll(100), 0, 0);
        }
        use(t->flat);
        vkCmdPushConstants(cmd, tail_layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof push, &push);
        vkCmdDraw(cmd, 4, 1, 0, 0);
        leave();
        for (int y = at[1]; y < at[3]; y++)
            for (int x = at[0]; x < at[2]; x++) memcpy(t->want + (y * w + x) * 4, &word, 4);
    } else if (what == 3) {
        uint32_t word = tail_word();
        int bgra = t->t->f->f == VK_FORMAT_B8G8R8A8_UNORM;
        VkClearColorValue value;
        for (int i = 0; i < 4; i++) value.float32[i < 3 && bgra ? 2 - i : i] = (word >> 8 * i & 255) / 255.f;
        move(t->t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        vkCmdClearColorImage(cmd, t->t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &value, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
        for (int i = 0; i < w * h; i++) memcpy(t->want + i * 4, &word, 4);
    } else if (what == 4) {
        size_t bytes = 4 * (size_t)(1 + roll(200)), at = 4 * (size_t)roll((int)(TAIL_BYTES - bytes) / 4 + 1);
        static uint32_t data[200];
        uint32_t same = tail_word();
        int fill = roll(2);
        for (size_t i = 0; i < bytes / 4; i++) data[i] = fill ? same : tail_word();
        if (fill) vkCmdFillBuffer(cmd, p->b.b, at, bytes, same);
        else vkCmdUpdateBuffer(cmd, p->b.b, at, bytes, data);
        pan_changes(p, at, bytes, data);
    } else if (what < 8) tail_picture(t, p, what != 5);
    else tail_bytes(roll(6));
    sync_all();
}

static void tailed(int arg) {
    rolled = (uint32_t)arg * 7919 + 97;
    VkBufferUsageFlags both = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    tail_number = tail_done = 0;
    tail_layout = layout_with(0, 1);
    vkFlushMappedMemoryRanges = (PFN_vkFlushMappedMemoryRanges)vkGetDeviceProcAddr(dev, "vkFlushMappedMemoryRanges");
    vkInvalidateMappedMemoryRanges = (PFN_vkInvalidateMappedMemoryRanges)vkGetDeviceProcAddr(dev, "vkInvalidateMappedMemoryRanges");
    int caches = 0;
    for (uint32_t i = 0; i < memory.memoryTypeCount; i++) caches |= memory.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
    for (int i = 0; i < TAIL_PANS; i++) {
        struct pan *p = &pans[i];
        memset(p, 0, sizeof *p);
        p->cached = i == 2 && caches;
        p->b = p->cached ? cached_buffer(TAIL_BYTES, both) : buffer(TAIL_BYTES, both, 0);
        for (int k = 0; k < TAIL_BYTES; k++) ((uint8_t *)p->b.map)[k] = p->want[k] = (uint8_t)roll(256);
        VkMappedMemoryRange r = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = p->b.m, .size = VK_WHOLE_SIZE};
        if (p->cached) must(vkFlushMappedMemoryRanges(dev, 1, &r), "vkFlushMappedMemoryRanges");
    }
    VkCommandBuffer own = cmd;
    for (int i = 0; i < TAIL_JOBS; i++) tail_jobs[i].c = command_buffer(), tail_jobs[i].f = new_fence(), tail_jobs[i].number = 0;
    begin();
    for (int i = 0; i < TAIL_IMAGES; i++) { // small ones, one in rows and large ones
        struct tail *t = &tails[i];
        VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        int large = i > 1;
        t->t = image_in(0, &formats[i % 2 ? BGRA8 : RGBA8], large ? W : 16, large ? H : 24, i == 2 ? usage | VK_IMAGE_USAGE_STORAGE_BIT : usage, 1);
        t->want = realloc(t->want, (size_t)(t->t->w * t->t->h * 4));
        t->pass = make_pass(t->t, 0, 0, 1);
        struct pipe p = PIPE(PLACED_VS, COLOR_FS);
        p.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP, p.layout = tail_layout;
        t->flat = build(&p, &t->pass);
        p.blend = (VkPipelineColorBlendAttachmentState){1, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, VK_BLEND_FACTOR_ZERO, VK_BLEND_FACTOR_ONE, VK_BLEND_OP_ADD, 15};
        t->slow = build(&p, &t->pass);
        move(t->t, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL);
        VkClearColorValue zero = {.float32 = {0}};
        vkCmdClearColorImage(cmd, t->t->i, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero, 1, &(VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1});
        memset(t->want, 0, (size_t)(t->t->w * t->t->h * 4));
    }
    struct buffer whole = buffer(W * H * 4 * TAIL_IMAGES, VK_BUFFER_USAGE_TRANSFER_DST_BIT, 0);
    run();
    for (int round = 1; round <= TAIL_ROUNDS; round++) {
        int k = round % TAIL_JOBS;
        if (tail_jobs[k].number > tail_done) await(tail_jobs[k].f), tail_seen(tail_jobs[k].number);
        if (tail_jobs[k].number) must(vkResetFences(dev, 1, &tail_jobs[k].f), "vkResetFences");
        for (int i = roll(3); i--;) pan_from_cpu(&pans[roll(TAIL_PANS)]);
        tail_jobs[k].number = tail_number = round;
        cmd = tail_jobs[k].c;
        begin();
        sync_all();
        for (int i = roll(4); i--;) tail_command(0);
        if (roll(5)) tail_command(1);
        end();
        VkSubmitInfo s = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd};
        must(vkQueueSubmit(queue, 1, &s, tail_jobs[k].f), "vkQueueSubmit");
        int way = roll(10), back = tail_jobs[(k + TAIL_JOBS - 1) % TAIL_JOBS].number > tail_done ? (k + TAIL_JOBS - 1) % TAIL_JOBS : k;
        if (way == 0) must(vkQueueWaitIdle(queue), "vkQueueWaitIdle"), tail_seen(round);
        else if (way == 1) must(vkDeviceWaitIdle(dev), "vkDeviceWaitIdle"), tail_seen(round);
        else if (way == 2) await(tail_jobs[back].f), tail_seen(tail_jobs[back].number);
        else if (way == 3) {
            while (vkGetFenceStatus(dev, tail_jobs[k].f) == VK_NOT_READY) continue;
            tail_seen(round);
        } else if (way < 6) await(tail_jobs[k].f), tail_seen(round);
        if (round % 32) continue;
        must(vkQueueWaitIdle(queue), "vkQueueWaitIdle"), tail_seen(round);
        cmd = own;
        begin();
        for (int i = 0; i < TAIL_IMAGES; i++) {
            struct image *t = tails[i].t;
            move(t, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL);
            VkBufferImageCopy c = {.bufferOffset = (VkDeviceSize)(W * H * 4 * i), .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .imageExtent = {(uint32_t)t->w, (uint32_t)t->h, 1}};
            vkCmdCopyImageToBuffer(cmd, t->i, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, whole.b, 1, &c);
        }
        sync_all();
        run();
        for (int i = 0; i < TAIL_IMAGES; i++) {
            const struct image *t = tails[i].t;
            const uint8_t *got = (const uint8_t *)whole.map + W * H * 4 * i;
            for (int n = 0; n < t->w * t->h * 4; n++)
                if (got[n] != tails[i].want[n]) fail("after submission %d image %d has %d and not %d at %d, %d", round, i, got[n], tails[i].want[n], n / 4 % t->w, n / 4 / t->w);
        }
    }
    cmd = own;
}

static void add_tails(void) {
    for (int i = 0; i < TAIL_CHECKS; i++) add(tailed, i, "tails-%d", i);
}
