// Copies, updates and fills between passes that read the buffers. They come from
// random numbers, and a model on the CPU has the same bytes.
enum { M_ROOMS = 3, M_QUADS = 12, M_JUNK = 4096, M_BYTES = 1 << 17, M_ROUNDS = 60, M_WAYS = 3, M_CHECKS = 4 };
static const char *const transfer_ways[] = {"", "-waits", "-words"};

static struct room { struct buffer b; uint8_t *want; struct { int x, y; color c; } quad[M_QUADS]; } rooms[M_ROOMS];
static size_t quad_place(int slot) { return slot * 6 * sizeof(struct vertex); }
// Another square for a place of its buffer.
static void new_quad(struct room *r, int slot, struct vertex v[6]) {
    int x = r->quad[slot].x = roll(W / 8) * 8, y = r->quad[slot].y = roll(H / 8) * 8;
    for (int i = 0; i < 4; i++) r->quad[slot].c[i] = i < 3 ? roll(16) * 17 / 255.f : 1;
    quad_at(v, x, y, x + 8, y + 8, 0, r->quad[slot].c);
}
static size_t size_of_part(int way) { // most are small, and some have single bytes
    size_t n = roll(3) ? 4 * (1 + roll(64)) : roll(3) ? 1 + roll(40) : 4 * (1 + roll(4096));
    return way == 2 || roll(3) ? (n + 3) / 4 * 4 : n;
}
static size_t place_for(size_t bytes, int way) {
    size_t at = M_JUNK + roll(M_BYTES - M_JUNK - (int)bytes + 1);
    return way == 2 || roll(3) ? at / 4 * 4 : roll(2) ? at / 16 * 16 : at;
}
static void transfer_regions(int way) {
    enum { MOST = 24 };
    struct room *from = &rooms[roll(M_ROOMS)], *to = &rooms[roll(M_ROOMS)];
    VkBufferCopy c[MOST];
    int n = 0;
    if (roll(2)) { // the rows of a picture
        size_t bytes = size_of_part(way) % 300 / 4 * 4 + 4, more = roll(2) ? 4 * roll(20) : 0, step = bytes + (roll(2) ? 4 * roll(200) : 0);
        n = 2 + roll(MOST - 1);
        size_t a = place_for(n * (bytes + more), way), b = place_for(n * step, way);
        for (int i = 0; i < n; i++) c[i] = (VkBufferCopy){a + i * (bytes + more), b + i * step, bytes};
    } else {
        n = 1 + roll(4);
        for (int i = 0; i < n; i++) {
            size_t bytes = size_of_part(way);
            c[i] = (VkBufferCopy){place_for(bytes, way), place_for(bytes, way), bytes};
        }
    }
    // Nobody may write to what another region writes to or reads.
    for (int i = 0; i < n; i++)
        for (int k = 0; k < n; k++) {
            int twice = i != k && c[i].dstOffset < c[k].dstOffset + c[k].size && c[k].dstOffset < c[i].dstOffset + c[i].size;
            int read = from == to && c[i].dstOffset < c[k].srcOffset + c[k].size && c[k].srcOffset < c[i].dstOffset + c[i].size;
            if (twice || read) return;
        }
    vkCmdCopyBuffer(cmd, from->b.b, to->b.b, n, c);
    for (int i = 0; i < n; i++) memcpy(to->want + c[i].dstOffset, from->want + c[i].srcOffset, c[i].size);
}
static void transfer_something(int way) {
    static uint32_t words[65536 / 4];
    struct room *r = &rooms[roll(M_ROOMS)];
    int what = roll(6), slot = roll(M_QUADS), count = 1 + roll(M_QUADS - slot);
    size_t bytes = 4 * (size_t)(1 + roll(roll(4) ? 100 : 4000)), at;
    if (!roll(16)) bytes = sizeof words;
    at = place_for(bytes, 2);
    if (what == 0) {
        for (size_t i = 0; i < bytes / 4; i++) words[i] = (uint32_t)roll(1 << 20) * 4099;
        vkCmdUpdateBuffer(cmd, r->b.b, at, bytes, words);
        memcpy(r->want + at, words, bytes);
    } else if (what == 1) {
        uint32_t word = (uint32_t)roll(1 << 20) * 4099;
        int rest = !roll(20);
        if (rest) bytes = M_BYTES - at;
        vkCmdFillBuffer(cmd, r->b.b, at, rest ? VK_WHOLE_SIZE : bytes, word);
        for (size_t i = at; i < at + bytes; i += 4) memcpy(r->want + i, &word, 4);
    } else if (what < 4) {
        transfer_regions(way);
    } else if (what == 4) { // squares that come with the command
        struct vertex v[M_QUADS * 6];
        for (int i = 0; i < count; i++) new_quad(r, slot + i, v + 6 * i);
        vkCmdUpdateBuffer(cmd, r->b.b, quad_place(slot), quad_place(count), v);
        memcpy(r->want + quad_place(slot), v, quad_place(count));
    } else { // and those of another buffer
        struct room *from = &rooms[(r - rooms + 1 + roll(M_ROOMS - 1)) % M_ROOMS];
        int other = roll(M_QUADS - count + 1);
        VkBufferCopy c = {quad_place(other), quad_place(slot), quad_place(count)};
        vkCmdCopyBuffer(cmd, from->b.b, r->b.b, 1, &c);
        memcpy(r->want + c.dstOffset, from->want + c.srcOffset, c.size);
        memcpy(&r->quad[slot], &from->quad[other], count * sizeof *r->quad);
    }
    sync_all();
}
static void same_bytes(const char *what) {
    for (int n = 0; n < M_ROOMS; n++) {
        const uint8_t *got = rooms[n].b.map, *want = rooms[n].want;
        for (size_t i = 0; i < M_BYTES; i++)
            if (got[i] != want[i]) {
                fail("%s: byte %zu of buffer %d is %d instead of %d", what, i, n, got[i], want[i]);
                return;
            }
    }
}
static void transferred(int arg) {
    int way = arg % M_WAYS;
    rolled = (uint32_t)arg * 7919 + 101;
    struct image *t = target(&formats[RGBA8]);
    struct pass first = make_pass(t, 0, 0, 0), next = make_pass(t, 0, 0, 1);
    struct pipe p = PIPE(RECT_VS, COLOR_FS);
    vertex_input(&p);
    VkPipeline squares = build(&p, &first);
    for (int n = 0; n < M_ROOMS; n++) {
        struct room *r = &rooms[n];
        r->b = buffer(M_BYTES, VERTICES | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
        r->want = malloc(M_BYTES);
        for (size_t i = 0; i < M_BYTES; i += 4) *(uint32_t *)(r->want + i) = (uint32_t)roll(1 << 20) * 4099;
        for (int i = 0; i < M_QUADS; i++) new_quad(r, i, (struct vertex *)(r->want + quad_place(i)));
        memcpy(r->b.map, r->want, M_BYTES);
    }
    begin();
    for (int n = 0; n < M_ROUNDS; n++) {
        for (int i = roll(4); i >= 0; i--) transfer_something(way);
        enter(n ? &next : &first);
        use(squares);
        for (int i = roll(5); i >= 0; i--) {
            struct room *r = &rooms[roll(M_ROOMS)];
            int slot = roll(M_QUADS), x = r->quad[slot].x, y = r->quad[slot].y;
            bind(0, &r->b, quad_place(slot));
            vkCmdDraw(cmd, 6, 1, 0, 0);
            fill(t, x, y, x + 8, y + 8, r->quad[slot].c);
        }
        leave();
        if (way == 1 || n % 20 == 19) {
            run();
            same_bytes("between two submissions");
            begin();
        }
    }
    run();
    compare(t, "the squares");
}

// More than one dispatch can do, and ends that are no whole vectors.
static void transferred_large(int arg) {
    enum { PART = 65536, WORDS = (5 << 20) / 4 };
    struct buffer a = buffer(4 * WORDS, VERTICES | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0), b = buffer(4 * WORDS, VERTICES | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, 0);
    uint32_t *want = calloc(WORDS, 4), *data = malloc(PART);
    for (size_t i = 0; i < PART / 4; i++) data[i] = (uint32_t)i * 2654435761u;
    begin();
    vkCmdFillBuffer(cmd, a.b, 0, VK_WHOLE_SIZE, 0x01020304);
    sync_all();
    for (size_t i = 0; i < 20; i++) vkCmdUpdateBuffer(cmd, a.b, i * (PART + 4 * arg), PART, data);
    sync_all();
    VkBufferCopy c[] = {{4 * arg, 0, 4 * (WORDS - arg)}};
    vkCmdCopyBuffer(cmd, a.b, b.b, 1, c);
    if (arg) vkCmdFillBuffer(cmd, b.b, 4 * (WORDS - arg), 4 * arg, 7);
    sync_all();
    run();
    uint32_t *from = malloc(4 * WORDS);
    for (size_t i = 0; i < WORDS; i++) from[i] = 0x01020304;
    for (size_t i = 0; i < 20; i++) memcpy(from + i * (PART / 4 + arg), data, PART);
    memcpy(want, from + arg, 4 * (WORDS - arg));
    for (size_t i = WORDS - arg; i < WORDS; i++) want[i] = 7;
    const uint32_t *got = b.map;
    for (size_t i = 0; i < WORDS; i++)
        if (got[i] != want[i]) {
            fail("word %zu is %#x instead of %#x", i, got[i], want[i]);
            return;
        }
}

static void add_transfers(void) {
    for (int i = 0; i < M_WAYS * M_CHECKS; i++) add(transferred, i, "transfer-%d%s", i / M_WAYS, transfer_ways[i % M_WAYS]);
    for (int i = 0; i < 4; i++) add(transferred_large, i, "transfer-large-%d", i);
}
