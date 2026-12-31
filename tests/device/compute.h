// Checks of compute shaders for both APIs. They compare the words that dispatches
// leave in buffers. kernels.py makes the modules that vkcheck needs.
//
// Vulkan has one set of names for all kinds of resources: storage blocks have the
// bindings from 0 to 6, the texture 7, uniform blocks 8 and 9.

// What compute_gl.h and compute_vk.h bring for them. Sizes and offsets are bytes.
static unsigned kernel(const char *text); // a shader to go on with, from its GLSL
static void use_kernel(unsigned kernel); // go on with an earlier one
static void set_word(unsigned kernel, uint32_t value); // the word of WORD
static unsigned storage(unsigned binding, size_t words, const void *data); // a new buffer, with guards if there is no data
static void uniform_buffer(unsigned binding, size_t bytes, const void *data);
static void bind_part(unsigned binding, unsigned buffer, size_t at, size_t bytes); // for a storage block
static void bind_none(unsigned binding);
static size_t offset_step(void); // offsets of these parts are multiples of it
enum kind { FLAT, LAYERED, VOLUME, CUBE }; // five levels, four layers or six sides
static void kernel_image(enum kind kind, int how, unsigned char (*texel)[16][16][4]); // the texture of TEXTURE
static void dispatch(int x, int y, int z);
static void dispatch_from(unsigned buffer, size_t at); // the numbers of workgroups are there
static void change(unsigned buffer, size_t at, size_t bytes, const void *data); // in order with the dispatches
static void copy_part(unsigned from, size_t at, unsigned to, size_t to_at, size_t bytes); // the same
static const uint32_t *look_into(unsigned buffer, size_t first, size_t words); // wait, and see what is there now
static void look_away(void);
static const char *careless(void); // why accesses outside of buffers are not safe, or null

// Words that nobody writes to.
enum { GUARD = 0x6b8f3a51 };
// A number that can change between dispatches.
#define WORD "#ifdef VULKAN\nlayout(push_constant) uniform Word { uint k; };\n#else\nuniform uint k;\n#endif\n"
#define TEXTURE "layout(binding = 7) uniform highp "

__attribute__((format(printf, 1, 2))) static unsigned kernel_of(const char *format, ...) {
    static char text[8000];
    va_list a;
    va_start(a, format);
    vsnprintf(text, sizeof text, format, a);
    va_end(a);
    return kernel(text);
}

static void expect_from(unsigned buffer, size_t first, size_t words, const void *data, const char *what) {
    const uint32_t *want = data, *got = look_into(buffer, first, words);
    size_t wrong = 0, at = 0;
    for (size_t i = 0; got && i < words; i++) if (got[i] != want[i] && !wrong++) at = i;
    if (wrong) fail("%s: %zu of %zu words wrong, number %zu is %#x instead of %#x", what, wrong, words, first + at, got[at], want[at]);
    if (got) look_away();
}
static void expect(unsigned buffer, size_t words, const void *want, const char *what) { expect_from(buffer, 0, words, want, what); }
static uint32_t mixed(uint32_t n) { // some number for each n
    n = (n ^ n >> 15) * 0x2c1b3c6du;
    n = (n ^ n >> 12) * 0x297a2d39u;
    return n ^ n >> 15;
}
#define MIXED "uint mixed(uint n) { n = (n ^ n >> 15) * 0x2c1b3c6du; n = (n ^ n >> 12) * 0x297a2d39u; return n ^ n >> 15; }\n"

// The numbers that a thread has.
static const int kernel_sizes[][3] = {{1, 1, 1}, {64, 1, 1}, {8, 8, 1}, {4, 4, 4}, {3, 5, 7}, {128, 1, 1}, {1, 128, 1}, {2, 1, 64}};
static const int kernel_groups[][3] = {{1, 1, 1}, {3, 2, 5}, {7, 1, 1}, {1, 1, 9}};
enum { KERNEL_IDS = 4 * sizeof kernel_sizes / sizeof *kernel_sizes };
static void kernel_ids(int which) {
    const int *l = kernel_sizes[which / 4], *g = kernel_groups[which % 4];
    kernel_of("#version 310 es\nlayout(local_size_x = %d, local_size_y = %d, local_size_z = %d) in;\n"
              "struct Ids { uvec3 global; uint index; uvec3 local; uvec3 group; uvec3 groups; uvec3 size; };\n"
              "layout(std430, binding = 0) writeonly buffer Out { Ids ids[]; };\n"
              "void main() {\n  uvec3 all = gl_NumWorkGroups * gl_WorkGroupSize;\n"
              "  uint at = gl_GlobalInvocationID.x + all.x * (gl_GlobalInvocationID.y + all.y * gl_GlobalInvocationID.z);\n"
              "  ids[at] = Ids(gl_GlobalInvocationID, gl_LocalInvocationIndex, gl_LocalInvocationID, gl_WorkGroupID, gl_NumWorkGroups, gl_WorkGroupSize);\n}\n",
              l[0], l[1], l[2]);
    int nx = l[0] * g[0], ny = l[1] * g[1], nz = l[2] * g[2], threads = nx * ny * nz;
    size_t words = (size_t)threads * 20 + 8;
    uint32_t *want = malloc(4 * words);
    for (size_t i = 0; i < words; i++) want[i] = GUARD;
    for (int z = 0; z < nz; z++) for (int y = 0; y < ny; y++) for (int x = 0; x < nx; x++) {
        uint32_t *w = want + 20 * (x + nx * (y + ny * z));
        int at[] = {x, y, z};
        for (int i = 0; i < 3; i++) {
            w[i] = (uint32_t)at[i], w[4 + i] = (uint32_t)(at[i] % l[i]), w[8 + i] = (uint32_t)(at[i] / l[i]);
            w[12 + i] = (uint32_t)g[i], w[16 + i] = (uint32_t)l[i];
        }
        w[3] = w[4] + (uint32_t)l[0] * (w[5] + (uint32_t)l[1] * w[6]);
    }
    unsigned b = storage(0, words, 0);
    dispatch(g[0], g[1], g[2]);
    expect(b, words, want, "the numbers of the threads");
    free(want);
}

// Values of one to four words in other places, from ranges that start anywhere.
static const struct { const char *type; int words, step; } kernel_values[] = {
    {"float", 1, 1}, {"vec2", 2, 2}, {"vec3", 3, 4}, {"vec4", 4, 4}, {"int", 1, 1}, {"uvec2", 2, 2}, {"ivec3", 3, 4}, {"uvec4", 4, 4},
    {"mat2", 4, 4}, {"mat4x2", 8, 8}, {"mat2x3", 6, 8}, {"mat4", 16, 16},
};
enum { KERNEL_VALUES = sizeof kernel_values / sizeof *kernel_values };
static void kernel_copy(int which) {
    enum { COUNT = 200 };
    const char *type = kernel_values[which].type;
    int words = kernel_values[which].words, step = kernel_values[which].step, integers = type[0] == 'i' || type[0] == 'u', column = words;
    if (type[0] == 'm') column = type[4] == 'x' ? type[5] - '0' : type[3] - '0';
    kernel_of("#version 310 es\nlayout(local_size_x = 25) in;\n"
              "layout(std430, binding = 0) readonly buffer In { %s from[]; };\n"
              "layout(std430, binding = 1) writeonly buffer Out { %s to[]; };\n"
              "void main() { uint i = gl_GlobalInvocationID.x; to[i] = from[i * 7u %% 200u]; }\n", type, type);
    size_t length = (size_t)(COUNT * step), align = offset_step();
    for (size_t shift = 0; shift < 5; shift++) {
        size_t skip_in = shift * align / 4, skip_out = shift * 3 % 5 * align / 4;
        uint32_t *in = malloc(4 * (length + skip_in + 4)), *want = malloc(4 * (length + skip_out + 4));
        for (size_t i = 0; i < length + skip_in + 4; i++) in[i] = integers ? mixed((uint32_t)i) : bits_of((float)i + .5f);
        for (size_t i = 0; i < length + skip_out + 4; i++) want[i] = GUARD;
        for (int i = 0; i < COUNT; i++) for (int k = 0; k < words; k++) {
            int at = column == 3 ? k / 3 * 4 + k % 3 : k; // a column of three has room for four
            want[skip_out + (size_t)(i * step + at)] = in[skip_in + (size_t)(i * 7 % COUNT * step + at)];
        }
        unsigned a = storage(0, length + skip_in + 4, in), b = storage(1, length + skip_out + 4, 0);
        bind_part(0, a, 4 * skip_in, 4 * length);
        bind_part(1, b, 4 * skip_out, 4 * length);
        dispatch(COUNT / 25, 1, 1);
        char what[60];
        snprintf(what, sizeof what, "from byte %zu to byte %zu", 4 * skip_in, 4 * skip_out);
        expect(b, length + skip_out + 4, want, what);
        free(in), free(want);
    }
}

// Structures, arrays and matrices in both layouts.
static const struct kernel_places { // in words
    int one, m, c, c_step, d, rows, two, size, after, tail, tail_step;
} kernel_layouts[] = {
    {4, 4, 16, 4, 28, 36, 44, 32, 108, 112, 4},
    {4, 4, 16, 2, 22, 28, 36, 24, 84, 86, 1},
};
static void kernel_layout(int std430) {
    const struct kernel_places *l = &kernel_layouts[std430];
    enum { TAIL = 9, MOST = 112 + 4 * TAIL };
#define PARTS " { int before; Inner one; layout(row_major) mat4x2 rows; Inner two[2]; uvec2 after; float tail[]; }"
    unsigned p = kernel_of("#version 310 es\nlayout(local_size_x = 1) in;\nstruct Inner { vec3 a; float b; mat3 m; ivec2 c[3]; bool d; };\n"
              "layout(%s, binding = 0) readonly buffer From" PARTS " from;\nlayout(%s, binding = 1) buffer To" PARTS " to;\n"
              WORD "#define at int(k)\n"
              "void main() {\n"
              "  to.before = from.before + from.tail.length() * 1000 + to.tail.length();\n"
              "  to.one = from.two[at];\n" // all of a structure from an element that is known at run time
              "  to.rows = from.rows;\n"
              "  to.rows[at + 1][at] = from.rows[at][at + 0];\n"
              "  to.two[0].a.zx = from.one.a.xy;\n"
              "  to.two[0].b = -from.one.b;\n"
              "  to.two[at].m[2] = from.two[0].m[at] * 2.0;\n"
              "  to.two[at].m[0][at] += 0.5;\n"
              "  to.two[1].c[at + 1] = from.one.c[at].yx;\n"
              "  to.two[1].d = !from.one.d;\n"
              "  to.after[at] = from.after.x ^ 0xffu;\n"
              "  for (int i = 0; i < from.tail.length(); i += 2) to.tail[i] = from.tail[i] + float(i);\n}\n",
              std430 ? "std430" : "std140", std430 ? "std430" : "std140");
    uint32_t in[MOST], want[MOST];
    size_t words = (size_t)(l->tail + TAIL * l->tail_step);
    for (int i = 0; i < MOST; i++) in[i] = bits_of((float)i), want[i] = bits_of((float)(500 + i));
    in[0] = 7;
    for (int k = 0; k < 3; k++) { // the integers of the structures
        int s = k ? l->two + (k - 1) * l->size : l->one;
        for (int i = 0; i < 3; i++) for (int j = 0; j < 2; j++) in[s + l->c + i * l->c_step + j] = (uint32_t)(-100 * k - 10 * i - j);
        in[s + l->d] = k == 2 ? 1 : k ? 0 : 5; // anything but zero is true, but a copy can have it as it is
    }
    in[l->after] = 0x12345;
    uint32_t before[MOST];
    memcpy(before, want, sizeof before);
    want[0] = 7 + TAIL * 1000 + TAIL;
    const uint32_t *from = in + l->two + l->size;
    uint32_t *to = want + l->one;
    for (int i = 0; i < 4; i++) to[i] = from[i]; // a and b
    for (int i = 0; i < 9; i++) to[l->m + i / 3 * 4 + i % 3] = from[l->m + i / 3 * 4 + i % 3];
    for (int i = 0; i < 6; i++) to[l->c + i / 2 * l->c_step + i % 2] = from[l->c + i / 2 * l->c_step + i % 2];
    to[l->d] = 1;
    for (int i = 0; i < 8; i++) want[l->rows + i] = in[l->rows + i];
    want[l->rows + 4 + 2] = in[l->rows + 4 + 1];
    want[l->two + 2] = in[l->one], want[l->two] = in[l->one + 1];
    want[l->two + 3] = in[l->one + 3] ^ 0x80000000u;
    to = want + l->two + l->size;
    for (int i = 0; i < 3; i++) to[l->m + 8 + i] = bits_of((float)(l->two + l->m + 4 + i) * 2);
    to[l->m + 1] = bits_of((float)(500 + l->two + l->size + l->m + 1) + .5f);
    to[l->c + 2 * l->c_step] = in[l->one + l->c + l->c_step + 1], to[l->c + 2 * l->c_step + 1] = in[l->one + l->c + l->c_step];
    to[l->d] = 0;
    want[l->after + 1] = 0x12345 ^ 0xff;
    for (int i = 0; i < TAIL; i += 2) want[l->tail + i * l->tail_step] = bits_of((float)(l->tail + i * l->tail_step + i));
    storage(0, words, in);
    unsigned b = storage(1, words, before);
    set_word(p, 1);
    dispatch(1, 1, 1);
    expect(b, words, want, "the block");
}

// Memory of a workgroup.
static void kernel_neighbors(int size) {
    kernel_of("#version 310 es\nlayout(local_size_x = %d) in;\nshared vec3 v[%d];\nshared uint total;\nstruct S { mat2 m; int n[3]; };\nshared S s;\n"
              "layout(std430, binding = 0) writeonly buffer Out { vec4 o[]; };\n"
              "void main() {\n  uint me = gl_LocalInvocationIndex, group = gl_WorkGroupID.x;\n"
              "  if (me == 0u) { total = 0u; s.m = mat2(1, 2, 3, 4) * float(group); s.n = int[3](5, 6, int(group)); }\n"
              "  v[me] = vec3(me, group, me * group);\n"
              "  memoryBarrierShared();\n  barrier();\n"
              "  atomicAdd(total, me + 1u);\n"
              "  memoryBarrierShared();\n  barrier();\n"
              "  uint other = (me + 1u) %% gl_WorkGroupSize.x;\n"
              "  o[group * gl_WorkGroupSize.x + me] = vec4(v[other], total) + vec4(s.m[me & 1u], s.n[me %% 3u], 0);\n}\n", size, size);
    enum { GROUPS = 37 };
    static float want[GROUPS * 128][4];
    for (int g = 0; g < GROUPS; g++) for (int i = 0; i < size; i++) {
        int other = (i + 1) % size, n[] = {5, 6, g};
        float *w = want[g * size + i];
        w[0] = (float)(other + (i % 2 ? 3 : 1) * g), w[1] = (float)(g + (i % 2 ? 4 : 2) * g);
        w[2] = (float)(other * g + n[i % 3]), w[3] = (float)(size * (size + 1) / 2);
    }
    unsigned b = storage(0, (size_t)(GROUPS * size * 4), 0);
    dispatch(GROUPS, 1, 1);
    expect(b, (size_t)(GROUPS * size * 4), want, "what the threads of a workgroup exchange");
}
static void kernel_sort(int arg) { // a barrier in each of 28 steps
    (void)arg;
    kernel("#version 310 es\nlayout(local_size_x = 128) in;\nshared uint v[128];\n"
           "layout(std430, binding = 0) buffer Data { uint data[]; };\n"
           "void main() {\n  uint me = gl_LocalInvocationIndex, start = gl_WorkGroupID.x * 128u;\n  v[me] = data[start + me];\n"
           "  for (uint k = 2u; k <= 128u; k *= 2u) for (uint j = k / 2u; j > 0u; j /= 2u) {\n"
           "    memoryBarrierShared();\n    barrier();\n"
           "    uint other = me ^ j;\n    bool up = (me & k) == 0u;\n"
           "    if (other > me) {\n      uint a = v[me], b = v[other];\n      if ((a > b) == up) { v[me] = b; v[other] = a; }\n    }\n  }\n"
           "  memoryBarrierShared();\n  barrier();\n  data[start + me] = v[me];\n}\n");
    enum { GROUPS = 24, ALL = GROUPS * 128 };
    static uint32_t data[ALL];
    for (int i = 0; i < ALL; i++) data[i] = mixed((uint32_t)i);
    unsigned b = storage(0, ALL, data);
    dispatch(GROUPS, 1, 1);
    for (int g = 0; g < GROUPS; g++) for (int i = 1; i < 128; i++) { // by insertion
        uint32_t *v = data + g * 128, x = v[i];
        int k = i;
        for (; k && v[k - 1] > x; k--) v[k] = v[k - 1];
        v[k] = x;
    }
    expect(b, ALL, data, "the numbers of each workgroup in order");
}
static void kernel_full_memory(int threads) { // all 32 KB
    kernel_of("#version 310 es\nlayout(local_size_x = %d) in;\nshared uint v[8192];\n" MIXED
              "layout(std430, binding = 0) writeonly buffer Out { uint o[]; };\n"
              "void main() {\n  uint n = gl_WorkGroupSize.x, me = gl_LocalInvocationID.x, group = gl_WorkGroupID.x, sum = 0u;\n"
              "  for (uint i = me; i < 8192u; i += n) v[i] = mixed(i + group * 8192u);\n"
              "  memoryBarrierShared();\n  barrier();\n"
              "  for (uint i = me; i < 8192u; i += n) sum += v[8191u - i] ^ i;\n"
              "  o[group * n + me] = sum;\n}\n", threads);
    enum { GROUPS = 50 };
    static uint32_t want[GROUPS * 128];
    for (uint32_t g = 0; g < GROUPS; g++) for (uint32_t i = 0; i < 8192; i++)
        want[g * (uint32_t)threads + i % (uint32_t)threads] += mixed(8191 - i + g * 8192) ^ i;
    unsigned b = storage(0, (size_t)(GROUPS * threads), 0);
    dispatch(GROUPS, 1, 1);
    expect(b, (size_t)(GROUPS * threads), want, "32 KB for each workgroup");
}

// Atomic functions on a word that all threads change.
static uint32_t by_add(uint32_t a, uint32_t b) { return a + b; }
static uint32_t by_min(uint32_t a, uint32_t b) { return a < b ? a : b; }
static uint32_t by_max(uint32_t a, uint32_t b) { return a > b ? a : b; }
static uint32_t by_least(uint32_t a, uint32_t b) { return (int32_t)a < (int32_t)b ? a : b; }
static uint32_t by_most(uint32_t a, uint32_t b) { return (int32_t)a > (int32_t)b ? a : b; }
static uint32_t by_and(uint32_t a, uint32_t b) { return a & b; }
static uint32_t by_or(uint32_t a, uint32_t b) { return a | b; }
static uint32_t by_xor(uint32_t a, uint32_t b) { return a ^ b; }
static uint32_t by_exchange(uint32_t a, uint32_t b) { return (void)a, b; }
static const struct {
    const char *name, *type, *code;
    uint32_t (*of)(uint32_t, uint32_t);
    int ordered; // no two threads find the same word
} kernel_atomics[] = {
    {"add", "uint", "atomicAdd(V, x)", by_add, 1},
    {"add-signed", "int", "uint(atomicAdd(V, int(x)))", by_add, 1},
    {"min", "uint", "atomicMin(V, x)", by_min, 0},
    {"max", "uint", "atomicMax(V, x)", by_max, 0},
    {"min-signed", "int", "uint(atomicMin(V, int(x)))", by_least, 0},
    {"max-signed", "int", "uint(atomicMax(V, int(x)))", by_most, 0},
    {"and", "uint", "atomicAnd(V, x)", by_and, 0},
    {"or", "uint", "atomicOr(V, x)", by_or, 0},
    {"xor", "uint", "atomicXor(V, x)", by_xor, 1},
    {"exchange", "uint", "atomicExchange(V, x)", by_exchange, 1},
    {"compare", "uint", "0u; for (uint seen = V;; seen = old) { old = atomicCompSwap(V, seen, seen + x); if (old == seen) break; }", by_add, 1},
    {"compare-signed", "int", "0u; for (int seen = V;; seen = int(old)) { old = uint(atomicCompSwap(V, seen, seen ^ int(x))); if (int(old) == seen) break; }", by_xor, 1},
};
enum { KERNEL_ATOMICS = sizeof kernel_atomics / sizeof *kernel_atomics };
static void kernel_atomic(int which) { // in a buffer, or in the memory of a workgroup
    int shared = which >= KERNEL_ATOMICS;
    which %= KERNEL_ATOMICS;
    enum { GROUPS = 24, SIZE = 64, ALL = GROUPS * SIZE, PLACES = 3 };
    int one = kernel_atomics[which].ordered;
    const char *type = kernel_atomics[which].type;
    kernel_of("#version 310 es\nlayout(local_size_x = 64) in;\n" MIXED
              "layout(std430, binding = 0) buffer Out { uint found[%d]; %s ends[%d]; };\n"
              "layout(std430, binding = 1) buffer Words { uint pad; %s word[]; };\n"
              "%s\n#define V %s\n"
              "void main() {\n  uint n = gl_GlobalInvocationID.x, k = %s, x = mixed(n + 1u), old;\n"
              "  %s old = %s;\n  found[n] = old;\n  %s\n}\n",
              ALL, type, GROUPS, type, shared ? type[0] == 'i' ? "shared int s[3];" : "shared uint s[3];" : "", shared ? "s[k]" : "word[k]",
              shared ? "gl_LocalInvocationID.x % 3u" : "n % 3u",
              shared ? "if (gl_LocalInvocationID.x < 3u) s[gl_LocalInvocationID.x] = word[gl_LocalInvocationID.x]; memoryBarrierShared(); barrier();" : "",
              kernel_atomics[which].code,
              shared ? "memoryBarrierShared(); barrier(); if (gl_LocalInvocationID.x == 0u) ends[gl_WorkGroupID.x] = s[0];" : "");
    uint32_t start[1 + PLACES] = {GUARD, 0x40000000, 0x3ffffff1, 0xc0000007};
    unsigned b = storage(0, ALL + GROUPS, 0), words = storage(1, 1 + PLACES, start);
    dispatch(GROUPS, 1, 1);
    static uint32_t found[ALL + GROUPS], ends[1 + PLACES];
    const uint32_t *got = look_into(b, 0, ALL + GROUPS);
    if (got) memcpy(found, got, sizeof found), look_away();
    got = look_into(words, 0, 1 + PLACES);
    if (got) memcpy(ends, got, sizeof ends), look_away();
    if (ends[0] != GUARD) fail("the word in front has changed to %#x", ends[0]);
    // All threads that have changed the same word have done so one after the other.
    for (int g = 0; g < (shared ? GROUPS : 1); g++) for (int k = 0; k < PLACES; k++) {
        int from = shared ? g * SIZE : 0, to = shared ? from + SIZE : ALL, steps = 0;
        uint32_t (*of)(uint32_t, uint32_t) = kernel_atomics[which].of, now = start[1 + k], last = 0, other = 0;
#define MINE(n) (((n) - from) % 3 == k)
        if (one) {
            for (int n = from; n < to; n++) steps += MINE(n);
            for (int step = 0; step < steps; step++) {
                int n = from;
                while (n < to && !(MINE(n) && found[n] == now)) n++;
                if (n == to) { fail("nobody has found %#x in word %d after %d of %d steps", now, k, step, steps); return; }
                now = of(now, mixed((uint32_t)n + 1));
            }
        } else {
            for (int n = from; n < to; n++) if (MINE(n)) now = of(now, mixed((uint32_t)n + 1));
            // What a thread has found lies between the start and the end.
            for (int n = from; n < to; n++) if (MINE(n) && (of(found[n], now) != now || of(start[1 + k], found[n]) != found[n])) other++, last = found[n];
            if (other) { fail("%d threads have found impossible words such as %#x", other, last); return; }
        }
        uint32_t end = shared ? k ? now : found[ALL + g] : ends[1 + k];
        if (end != now) { fail("word %d is %#x at the end instead of %#x", k, end, now); return; }
    }
}

// Textures. A compute shader has no neighbors, so that `texture` takes level 0.
enum { KT_FETCH, KT_LINEAR, KT_LEVELS, KT_LAYERS, KT_VOLUME, KT_CUBE, KT_SIZES, KT_GATHER, KERNEL_TEXTURES };
static const char *const kernel_textures[] = {"fetch", "linear", "levels", "layers", "volume", "cube", "sizes", "gather"};
static void kernel_texture(int which) {
    static const struct { const char *sampler, *code; } forms[] = {
        [KT_FETCH] = {"sampler2D", "c = texelFetch(t, ivec2(p), 0);"},
        [KT_LINEAR] = {"sampler2D", "c = texture(t, (vec2(p) + 1.0) / 16.0);"}, // between four texels
        [KT_LEVELS] = {"sampler2D", "c = textureLod(t, (vec2(p) + 0.5) / 16.0, float(p.x & 3u));"},
        [KT_LAYERS] = {"sampler2DArray", "c = texture(t, vec3((vec2(p) + 0.5) / 16.0, p.y & 3u));"},
        [KT_VOLUME] = {"sampler3D", "c = textureLod(t, vec3((vec2(p) + 0.5) / 16.0, (float(p.y & 3u) + 0.5) / 4.0), 0.0);"},
        [KT_CUBE] = {"samplerCube", "vec2 s = (vec2(p) + 0.5) / 8.0 - 1.0; c = texture(t, vec3(1.0, -s.y, -s.x));"},
        [KT_SIZES] = {"sampler2D", "ivec2 a = textureSize(t, 0), b = textureSize(t, int(p.x & 3u)); c = vec4(a, b) / 255.0;"},
        [KT_GATHER] = {"sampler2D", "c = textureGather(t, (vec2(p) + 1.0) / 16.0, 1);"},
    };
    static unsigned char texel[4][16][16][4];
    for (size_t i = 0; i < sizeof texel; i++) ((unsigned char *)texel)[i] = (unsigned char)mixed((uint32_t)i);
    enum kind kind = which == KT_LAYERS ? LAYERED : which == KT_VOLUME ? VOLUME : which == KT_CUBE ? CUBE : FLAT;
    kernel_image(kind, which == KT_LINEAR || which == KT_GATHER ? 1 : which == KT_LEVELS ? 2 : 0, texel);
    kernel_of("#version 310 es\nprecision highp float;\nlayout(local_size_x = 4, local_size_y = 4) in;\n" TEXTURE "%s t;\n"
              "layout(std430, binding = 0) writeonly buffer Out { vec4 o[]; };\n"
              "void main() { uvec2 p = gl_GlobalInvocationID.xy; vec4 c; %s o[p.x + 16u * p.y] = c * 255.0; }\n", forms[which].sampler, forms[which].code);
    unsigned b = storage(0, 16 * 16 * 4, 0);
    dispatch(4, 4, 1);
    const float *got = (const float *)look_into(b, 0, 16 * 16 * 4);
    for (int y = 0; got && y < 16; y++) for (int x = 0; x < 16; x++) for (int k = 0; k < 4; k++) {
        int x1 = x < 15 ? x + 1 : 15, y1 = y < 15 ? y + 1 : 15, level = x & 3;
#define T(i, y, x, k) (float)texel[i][y][x][k]
        float want = T(0, y, x, k);
        switch (which) {
        case KT_LINEAR: want = (T(0, y, x, k) + T(0, y, x1, k) + T(0, y1, x, k) + T(0, y1, x1, k)) / 4; break;
        case KT_LEVELS: want = (float)((unsigned char(*)[4])texel[level])[(y >> level) * (16 >> level) + (x >> level)][k]; break;
        case KT_LAYERS: case KT_VOLUME: want = T(y & 3, y, x, k); break;
        case KT_SIZES: want = k < 2 ? 16 : (float)(16 >> level); break;
        case KT_GATHER: want = k == 0 ? T(0, y1, x, 1) : k == 1 ? T(0, y1, x1, 1) : k == 2 ? T(0, y, x1, 1) : T(0, y, x, 1); break;
        }
#undef T
        float found = got[4 * (y * 16 + x) + k];
        if (fabsf(found - want) > (which == KT_LINEAR ? 1.f : .01f)) fail("component %d of %d,%d is %g instead of %g", k, x, y, found, want);
    }
    if (got) look_away();
}

// Blocks of uniforms.
static void kernel_blocks(int arg) {
    (void)arg;
    unsigned p = kernel("#version 310 es\nlayout(local_size_x = 8) in;\n" WORD
                      "layout(std140, binding = 8) uniform Block { vec4 v[100]; ivec2 n[8]; mat3 r; bool b; layout(row_major) mat2x3 t; } block;\n"
                      "layout(std140, binding = 9) uniform Other { uvec4 last; };\n"
                      "layout(std430, binding = 0) writeonly buffer Out { vec4 o[]; };\n"
                      "void main() {\n  uint n = gl_GlobalInvocationID.x;\n  vec4 a = block.v[(n * 3u + k) % 100u];\n"
                      "  a.xy += vec2(block.n[n & 7u]);\n  a.z += block.b ? 0.5 : 0.25;\n"
                      "  a.xyz += block.r[n % 3u] + block.t[n & 1u];\n  o[n] = a + vec4(last);\n}\n");
    enum { COUNT = 400 };
    struct { float v[100][4]; int32_t n[8][4]; float r[3][4]; int32_t b[4]; float t[3][4]; } block;
    static const uint32_t last[4] = {1000, 2000, 3000, 4000};
    memset(&block, 0, sizeof block);
    for (int k = 0; k < 400; k++) block.v[k / 4][k % 4] = (float)(k * 2);
    for (int k = 0; k < 16; k++) block.n[k / 2][k % 2] = -k;
    for (int k = 0; k < 9; k++) block.r[k / 3][k % 3] = (float)(k * k);
    for (int k = 0; k < 6; k++) block.t[k / 2][k % 2] = (float)(k * 32);
    block.b[0] = 1;
    uniform_buffer(8, sizeof block, &block), uniform_buffer(9, sizeof last, last);
    static float want[COUNT][4];
    for (int round = 0; round < 3; round++) { // the last one with another block
        block.v[50][1] = -7, block.b[0] = 0;
        if (round == 2) uniform_buffer(8, sizeof block, &block);
        for (int n = 0; n < COUNT; n++) for (int k = 0; k < 4; k++) {
            int at = (n * 3 + round) % 100;
            want[n][k] = (round == 2 || at != 50 || k != 1 ? block.v[at][k] : 402) + (float)last[k];
            if (k < 2) want[n][k] += (float)block.n[n & 7][k];
            if (k == 2) want[n][k] += round == 2 ? .25f : .5f;
            if (k < 3) want[n][k] += block.r[n % 3][k] + block.t[k][n & 1];
        }
        set_word(p, (uint32_t)round);
        unsigned b = storage(0, COUNT * 4, 0);
        dispatch(COUNT / 8, 1, 1);
        expect(b, COUNT * 4, want, round ? round == 1 ? "with another word" : "with another block" : "with all uniforms");
    }
}

// The numbers of workgroups come from a buffer.
enum { KI_PLAIN, KI_NONE, KI_WRITTEN, KI_MANY, KERNEL_INDIRECTS };
static const char *const kernel_indirects[] = {"plain", "none", "written", "many"};
static void kernel_indirect(int way) {
    uint32_t list[24][3];
    for (int i = 0; i < 24; i++) list[i][0] = (uint32_t)(i % 4 + 1), list[i][1] = (uint32_t)(i % 3 + 1), list[i][2] = way == KI_NONE && i % 2 ? 0 : (uint32_t)(i % 2 + 1);
    unsigned counts = storage(1, 72, way == KI_WRITTEN ? 0 : list);
    if (way == KI_WRITTEN) {
        kernel("#version 310 es\nlayout(local_size_x = 24) in;\nlayout(std430, binding = 1) writeonly buffer Out { uint n[]; };\n"
               "void main() { uint i = gl_LocalInvocationID.x; n[3u * i] = i % 4u + 1u; n[3u * i + 1u] = i % 3u + 1u; n[3u * i + 2u] = i % 2u + 1u; }\n");
        dispatch(1, 1, 1);
    }
    unsigned p = kernel("#version 310 es\nlayout(local_size_x = 2) in;\n" WORD "#define first k\nlayout(std430, binding = 0) buffer Out { uvec4 o[]; };\n"
                      "void main() { atomicAdd(o[first].x, 1u); atomicAdd(o[first].y, gl_NumWorkGroups.x * 100u + gl_NumWorkGroups.y * 10u + gl_NumWorkGroups.z);\n"
                      "  atomicMax(o[first].z, gl_WorkGroupID.x + gl_WorkGroupID.y * 10u + gl_WorkGroupID.z * 100u); }\n");
    uint32_t want[24][4];
    memset(want, 0, sizeof want);
    unsigned b = storage(0, 96, want);
    int uses = way == KI_MANY ? 24 : 8;
    for (int i = 0; i < uses; i++) {
        uint32_t *g = list[i], threads = 2 * g[0] * g[1] * g[2];
        set_word(p, (uint32_t)i);
        dispatch_from(counts, 12 * (size_t)i);
        want[i][0] = threads, want[i][1] = threads * (g[0] * 100 + g[1] * 10 + g[2]);
        want[i][2] = threads ? g[0] - 1 + (g[1] - 1) * 10 + (g[2] - 1) * 100 : 0;
    }
    expect(b, 96, want, "the dispatches of the list");
}

// Ranges, lengths, buffers that are too short, and none at all.
enum { KR_LENGTH, KR_SHORT, KR_NONE, KR_LAST, KR_ALIAS, KERNEL_RANGES };
static const char *const kernel_ranges[] = {"length", "short", "none", "last", "alias"};
static void kernel_range(int way) {
    size_t align = offset_step(), a = align / 4;
    uint32_t in[2048], want[8];
    for (uint32_t i = 0; i < 2048; i++) in[i] = i;
    for (int i = 0; i < 8; i++) want[i] = GUARD;
    if (way == KR_LENGTH) {
        kernel("#version 310 es\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) writeonly buffer Out { int n[]; };\n"
               "layout(std430, binding = 1) readonly buffer A { vec4 before; vec3 tail[]; } a;\n"
               "layout(std430, binding = 2) readonly buffer B { uint tail[]; } b;\nlayout(std430, binding = 3) readonly buffer D { uint tail[]; } d;\n"
               "layout(std140, binding = 4) readonly buffer C { float tail[]; } c;\n"
               "void main() { n[0] = a.tail.length(); n[1] = b.tail.length(); n[2] = d.tail.length(); n[3] = c.tail.length(); n[4] = n.length(); }\n");
        unsigned b = storage(0, 8, 0), from = storage(1, 2048, in);
        bind_part(2, from, 0, 4 * 2048);
        bind_part(3, from, align, 400);
        bind_part(4, from, 2 * align, 4 * 25);
        dispatch(1, 1, 1);
        want[0] = 2044 / 4, want[1] = 2048, want[2] = 100, want[3] = 25 / 4, want[4] = 8;
        expect(b, 8, want, "the lengths");
        return;
    }
    if (way == KR_ALIAS) { // several blocks with parts of the same buffer
        kernel("#version 310 es\nlayout(local_size_x = 64) in;\nlayout(std430, binding = 0) buffer Out { uint o[]; };\n"
               "layout(std430, binding = 1) readonly buffer A { uint a[]; };\nlayout(std430, binding = 2) readonly buffer B { uint b[]; };\n"
               "void main() { uint i = gl_LocalInvocationID.x; o[i] = a[i] * 3u + b[63u - i]; }\n");
        static const size_t at[] = {256, 0, 128};
        unsigned b = storage(0, 2048, in);
        for (unsigned i = 0; i < 3; i++) bind_part(i, b, 4 * at[i], 256);
        dispatch(1, 1, 1);
        for (uint32_t i = 0; i < 64; i++) in[256 + i] = i * 3 + 128 + 63 - i;
        expect(b, 2048, in, "parts of one buffer");
        return;
    }
    if (way == KR_LAST) { // a block at the end of a buffer that fills its pages
        kernel("#version 310 es\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) writeonly buffer Out { uint o[]; };\n"
               "layout(std430, binding = 1) readonly buffer A { uint a; };\nlayout(std430, binding = 2) buffer B { uint b[]; };\n"
               "void main() { o[0] = a; b[0] ^= a; o[1] = uint(b.length()); }\n");
        unsigned b = storage(0, 8, 0), from = storage(1, 2048, in), to = storage(2, 2048, in);
        bind_part(1, from, 4 * (2048 - a), 4);
        bind_part(2, to, 4 * (2048 - a), 4 * a);
        dispatch(1, 1, 1);
        want[0] = (uint32_t)(2048 - a), want[1] = (uint32_t)a;
        expect(b, 8, want, "the last word");
        in[2048 - a] = 0;
        expect(to, 2048, in, "the buffer whose last word has changed");
        return;
    }
    // Only what is there counts, but nothing may crash or hang. Not all drivers
    // have to be that careful.
    if (careless()) skip("%s", careless());
    kernel("#version 310 es\nlayout(local_size_x = 8) in;\nlayout(std430, binding = 0) writeonly buffer Out { uint o[]; };\n"
           "layout(std430, binding = 1) readonly buffer A { uvec4 a[]; };\nlayout(std430, binding = 2) buffer B { uint b[]; };\n"
           "void main() { uint i = gl_LocalInvocationID.x; uvec4 v = a[i]; o[i] = v.x; b[i * 1000u] = v.w; }\n");
    unsigned b = storage(0, 8, 0), from = storage(1, 2048, in), to = storage(2, 2048, 0);
    if (way == KR_NONE) {
        bind_none(1), bind_none(2);
        dispatch(1, 1, 1);
        if (look_into(b, 0, 1)) look_away();
        return;
    }
    bind_part(1, from, align, 64);
    dispatch(1, 1, 1);
    for (uint32_t i = 0; i < 4; i++) want[i] = (uint32_t)a + 4 * i;
    expect(b, 4, want, "the elements that are there");
    uint32_t w = (uint32_t)a + 3;
    expect(to, 1, &w, "the first element of a short buffer");
}

// Many threads and workgroups.
static const int kernel_grids[][4] = {{1, 65535, 1, 1}, {1, 1, 65535, 1}, {1, 1, 1, 65535}, {128, 4000, 1, 1}, {1, 700, 700, 1}, {4, 60, 50, 70}, {7, 1, 300, 90}};
enum { KERNEL_GRIDS = sizeof kernel_grids / sizeof *kernel_grids };
static void kernel_grid(int which) {
    const int *g = kernel_grids[which];
    kernel_of("#version 310 es\nlayout(local_size_x = %d) in;\nlayout(std430, binding = 0) buffer Out { uint threads, sum[3], most[3], pad, marks[]; };\n"
              "void main() {\n  uvec3 at = gl_GlobalInvocationID;\n  atomicAdd(threads, 1u);\n"
              "  for (int i = 0; i < 3; i++) { atomicAdd(sum[i], at[i]); atomicMax(most[i], at[i]); }\n"
              "  uint n = at.x + gl_NumWorkGroups.x * gl_WorkGroupSize.x * (at.y + gl_NumWorkGroups.y * at.z);\n"
              "  atomicXor(marks[n >> 5 & 1023u], 1u << (n & 31u));\n}\n", g[0]);
    static uint32_t want[8 + 1024], zeros[8 + 1024];
    uint32_t n[3] = {(uint32_t)(g[0] * g[1]), (uint32_t)g[2], (uint32_t)g[3]}, all = n[0] * n[1] * n[2];
    want[0] = all;
    for (int i = 0; i < 3; i++) want[1 + i] = all / n[i] * (uint32_t)((uint64_t)n[i] * (n[i] - 1) / 2), want[4 + i] = n[i] - 1;
    for (uint32_t i = 0; i < all; i++) want[8 + (i >> 5 & 1023)] ^= 1u << (i & 31);
    unsigned b = storage(0, 8 + 1024, zeros);
    dispatch(g[1], g[2], g[3]);
    expect(b, 8 + 1024, want, "a large grid");
}

// Other commands for a buffer that a shader has changed, or is going to read.
enum { STEP_WORDS = 3000 };
#define STEP_KERNEL "#version 310 es\nlayout(local_size_x = 60) in;\n" WORD "layout(std430, binding = 0) buffer Data { uint v[]; };\n" \
                    "void main() { uint i = gl_GlobalInvocationID.x; v[i] = v[i] * 3u + k; }\n"
#define STEP(k) (set_word(p, k), dispatch(STEP_WORDS / 60, 1, 1))
#define MODEL(k) for (uint32_t at = 0; at < STEP_WORDS; at++) want[at] = want[at] * 3 + (k)
enum { KB_PART, KB_COPY, KB_CHAIN, KB_TURNS, KB_BOTH, KB_INPUT, KB_COUNTER, KERNEL_BUFFERS };
static const char *const kernel_buffers[] = {"part", "copy", "chain", "turns", "both", "input", "counter"};
static void kernel_buffer(int way) {
    enum { N = STEP_WORDS };
    static uint32_t want[N], other[N];
    for (uint32_t i = 0; i < N; i++) want[i] = i, other[i] = i * 5;
    unsigned p = kernel(STEP_KERNEL), b = storage(0, N, want);
    STEP(1);
    MODEL(1);
    if (way == KB_PART) {
        for (uint32_t n = 0; n < 5; n++) {
            uint32_t from = 100 + 500 * n, count = 1 + 40 * n;
            change(b, 4 * from, 4 * count, other + n);
            memcpy(want + from, other + n, 4 * count);
            STEP(n);
            MODEL(n);
        }
    } else if (way == KB_COPY) {
        unsigned c = storage(1, N, other);
        copy_part(b, 400, c, 800, 1200);
        memcpy(other + 200, want + 100, 1200);
        copy_part(c, 0, b, 4000, 2000);
        memcpy(want + 1000, other, 2000);
        STEP(7);
        MODEL(7);
        expect(c, N, other, "the copy");
    } else if (way == KB_CHAIN) {
        for (uint32_t n = 0; n < 200; n++) { STEP(n); MODEL(n); }
    } else if (way == KB_TURNS) { // from one buffer to the other and back
        unsigned c[2] = {b, storage(1, N, other)};
        kernel("#version 310 es\nlayout(local_size_x = 60) in;\nlayout(std430, binding = 0) readonly buffer A { uint a[]; };\n"
               "layout(std430, binding = 1) writeonly buffer B { uint b[]; };\n"
               "void main() { uint i = gl_GlobalInvocationID.x; b[i] = a[(i + 1u) % 3000u] + i; }\n");
        for (uint32_t n = 0; n < 40; n++) {
            bind_part(0, c[n & 1], 0, 4 * N), bind_part(1, c[~n & 1], 0, 4 * N);
            dispatch(N / 60, 1, 1);
            for (uint32_t i = 0; i < N; i++) other[i] = want[(i + 1) % N] + i;
            memcpy(want, other, sizeof want);
        }
    } else if (way == KB_BOTH) { // the program reads a part after each step
        for (uint32_t n = 0; n < 10; n++) {
            STEP(n);
            MODEL(n);
            expect_from(b, 50 * n, 3 + n, want + 50 * n, "a part");
        }
    } else { // another small buffer changes each time
        kernel("#version 310 es\nlayout(local_size_x = 60) in;\nlayout(std430, binding = 0) buffer Data { uint v[]; };\n"
               "layout(std430, binding = 1) readonly buffer In { uint a[60]; };\nlayout(std430, binding = 2) buffer Count { uint count; };\n"
               "void main() { uint i = gl_GlobalInvocationID.x; v[i] = v[i] * 3u + a[i % 60u] + atomicAdd(count, 0u); atomicAdd(count, 0u); }\n");
        unsigned in = storage(1, 60, other), count = storage(2, 1, 0);
        for (uint32_t n = 0; n < 60; n++) {
            uint32_t words[3] = {mixed(n), mixed(n + 100), mixed(n + 200)}, at = n * 7 % 57;
            if (way == KB_INPUT) change(in, 4 * at, 12, words), memcpy(other + at, words, 12);
            change(count, 0, 4, &n);
            dispatch(N / 60, 1, 1);
            for (uint32_t i = 0; i < N; i++) want[i] = want[i] * 3 + other[i % 60] + n;
        }
    }
    expect(b, N, want, "the buffer at the end");
}

// For pictures from what a shader has written: squares in one of four colors.
#define DRAWN_KERNEL \
    "#version 310 es\nlayout(local_size_x = 4, local_size_y = 4) in;\n" WORD "#define step k\n" \
    "struct Vertex { vec2 at; uint number; float pad; };\n" \
    "layout(std430, binding = 0) writeonly buffer Vertices { Vertex vertex[]; };\n" \
    "layout(std430, binding = 1) writeonly buffer Indices { uint corner[]; };\n" \
    "layout(std430, binding = 2) buffer List { uint count, instances, first, base, zero; };\n" \
    "layout(std430, binding = 3) writeonly buffer Tint { vec4 tint[4]; };\n" \
    "layout(std430, binding = 4) readonly buffer Colors { vec4 colors[4]; };\n" \
    "void main() {\n  uvec2 g = gl_GlobalInvocationID.xy;\n  uint n = g.x + g.y * 8u;\n" \
    "  for (uint i = 0u; i < 4u; i++) vertex[4u * n + i] = Vertex((vec2(g) + vec2(i & 1u, i >> 1)) / 4.0 - 1.0, (n + step + g.y) % 4u, 0.0);\n" \
    "  uint order[6] = uint[6](0u, 1u, 2u, 2u, 1u, 3u);\n" \
    "  for (uint i = 0u; i < 6u; i++) corner[6u * n + i] = 4u * n + order[i];\n" \
    "  atomicAdd(count, 6u);\n" \
    "  if (n < 4u) tint[n] = colors[n];\n}\n"
enum { KD_VERTICES, KD_ELEMENTS, KD_INDIRECT, KD_BLOCK, KD_ALL, KERNEL_DRAWS };
static const char *const kernel_draws[] = {"vertices", "elements", "indirect", "block", "all"};
static struct { // what the shader writes
    struct { float at[2]; uint32_t number; float pad; } vertex[256];
    uint32_t corner[384];
    float tint[4][4];
} written;
// The number of a color for each square after so many steps.
static void drawn_squares(int step, int number[64]) {
    for (int n = 0; n < 64; n++) {
        number[n] = (n + step + n / 8) % 4;
        for (int k = 0; k < 4; k++) {
            written.vertex[4 * n + k].at[0] = (float)(n % 8 + k % 2) / 4 - 1, written.vertex[4 * n + k].at[1] = (float)(n / 8 + k / 2) / 4 - 1;
            written.vertex[4 * n + k].number = (uint32_t)number[n];
        }
        static const uint32_t order[] = {0, 1, 2, 2, 1, 3};
        for (int k = 0; k < 6; k++) written.corner[6 * n + k] = 4 * (uint32_t)n + order[k];
    }
}
// Put what the shader writes into buffers, or have it do so. The buffers that
// the picture comes from go to b.
static void drawn_buffers(unsigned kernel, int way, int step, unsigned b[4]) {
    static const float zeros[16];
    static const uint32_t empty[5] = {0, 1, 0, 0, 0}, list[5] = {384, 1, 0, 0, 0};
    int all = way == KD_ALL;
    b[0] = storage(0, sizeof written.vertex / 4, all || way == KD_VERTICES ? 0 : (void *)written.vertex);
    b[1] = storage(1, 384, all || way == KD_ELEMENTS ? 0 : written.corner);
    b[2] = storage(2, 5, all || way == KD_INDIRECT ? empty : list);
    b[3] = storage(3, 16, all || way == KD_BLOCK ? (void *)zeros : (void *)written.tint);
    for (int i = 0; i < 4; i++) // what the program has put there stays
        if (!all && i != way) storage((unsigned)i, i == 0 ? sizeof written.vertex / 4 : i == 1 ? 384 : 16, 0);
    storage(4, 16, written.tint);
    use_kernel(kernel);
    set_word(kernel, (uint32_t)step);
    dispatch(2, 2, 1);
}

// Moves a square between draws.
#define MOVE_KERNEL \
    "#version 310 es\nlayout(local_size_x = 4) in;\n" WORD "layout(std430, binding = 0) buffer B { vec4 at[]; };\n" \
    "void main() { at[gl_LocalInvocationID.x].xy += vec2(k & 3u, k >> 2) - 1.0; }\n"
static const float moved_square[4][4] = {{-1, -1}, {0, -1}, {-1, 0}, {0, 0}}; // a quarter
static const int moves[][2] = {{1, 0}, {0, 1}, {-1, 0}, {0, -1}};
static uint32_t move_word(int n) { return (uint32_t)(moves[n % 4][0] + 1) | (uint32_t)(moves[n % 4][1] + 1) << 2; }

// Values that do not fit into the registers, also across a barrier.
static void kernel_spill(int size) {
    enum { VALUES = 90 };
    static char text[12000];
    int n = snprintf(text, sizeof text, "#version 310 es\nlayout(local_size_x = %d) in;\nshared uint s[%d];\n" MIXED
                     "layout(std430, binding = 0) writeonly buffer Out { uint o[]; };\n"
                     "void main() {\n  uint me = gl_GlobalInvocationID.x, l = gl_LocalInvocationID.x;\n", size, size);
    for (int i = 0; i < VALUES; i++) n += snprintf(text + n, sizeof text - (size_t)n, "  uint v%d = mixed(me + %du);\n", i, 1000 * i);
    n += snprintf(text + n, sizeof text - (size_t)n, "  s[l] = v0;\n  memoryBarrierShared();\n  barrier();\n  uint r = s[(l + 1u) %% %du];\n", size);
    for (int i = 0; i < VALUES; i++) n += snprintf(text + n, sizeof text - (size_t)n, "  r = r * 3u + v%d;\n", i * 7 % VALUES);
    snprintf(text + n, sizeof text - (size_t)n, "  o[me] = r;\n}\n");
    kernel(text);
    enum { GROUPS = 30 };
    static uint32_t want[GROUPS * 128];
    for (uint32_t me = 0; me < GROUPS * (uint32_t)size; me++) {
        uint32_t l = me % (uint32_t)size, r = mixed(me - l + (l + 1) % (uint32_t)size);
        for (uint32_t i = 0; i < VALUES; i++) r = r * 3 + mixed(me + 1000 * (i * 7 % VALUES));
        want[me] = r;
    }
    unsigned b = storage(0, (size_t)(GROUPS * size), 0);
    dispatch(GROUPS, 1, 1);
    expect(b, (size_t)(GROUPS * size), want, "many values at once");
}

// Loops and branches around accesses.
static uint32_t flow_model(uint32_t me, uint32_t *v) {
    uint32_t n = 0, r = 0;
    for (uint32_t i = 0; i < 12; i++) {
        if (i == me % 5) continue;
        v[i] += me;
        if (v[i] > 40 + me) break;
        for (uint32_t j = i; j < 12; j += 3) {
            if (v[j] % 7 == 3) { v[j]++; continue; }
            if (v[j] % 11 == 5) break;
            r += v[j] * (j + 1);
            v[(j + i) % 12] ^= j;
        }
        n++;
    }
    if (me % 3 == 1) return r * 100 + n;
    do { v[n % 12] = r; r = r / 2 + v[(n + 5) % 12]; } while (++n < 9);
    return r;
}
static void kernel_flow(int arg) {
    (void)arg;
    kernel("#version 310 es\nlayout(local_size_x = 16) in;\nstruct Own { uint v[12]; uint r; };\n"
           "layout(std430, binding = 0) buffer Data { Own all[]; };\n"
           "uint flow(uint me) {\n  uint n = 0u, r = 0u;\n"
           "  for (uint i = 0u; i < 12u; i++) {\n    if (i == me % 5u) continue;\n    all[me].v[i] += me;\n    if (all[me].v[i] > 40u + me) break;\n"
           "    for (uint j = i; j < 12u; j += 3u) {\n      if (all[me].v[j] % 7u == 3u) { all[me].v[j]++; continue; }\n"
           "      if (all[me].v[j] % 11u == 5u) break;\n      r += all[me].v[j] * (j + 1u);\n      all[me].v[(j + i) % 12u] ^= j;\n    }\n    n++;\n  }\n"
           "  if (me % 3u == 1u) return r * 100u + n;\n"
           "  do { all[me].v[n % 12u] = r; r = r / 2u + all[me].v[(n + 5u) % 12u]; } while (++n < 9u);\n  return r;\n}\n"
           "void main() { uint me = gl_GlobalInvocationID.x; if (me == 77u) return; all[me].r = flow(me); }\n");
    enum { ALL = 320 };
    static uint32_t v[ALL][13];
    for (uint32_t i = 0; i < ALL; i++) for (uint32_t k = 0; k < 13; k++) v[i][k] = mixed(i * 13 + k) % 50;
    unsigned b = storage(0, ALL * 13, v);
    dispatch(ALL / 16, 1, 1);
    for (uint32_t i = 0; i < ALL; i++) if (i != 77) v[i][12] = flow_model(i, v[i]);
    expect(b, ALL * 13, v, "loops with accesses");
}

static void add_kernels(void) {
    for (int i = 0; i < KERNEL_IDS; i++) {
        const int *l = kernel_sizes[i / 4], *g = kernel_groups[i % 4];
        add(kernel_ids, i, "compute-ids-%dx%dx%d-%dx%dx%d", l[0], l[1], l[2], g[0], g[1], g[2]);
    }
    for (int i = 0; i < KERNEL_VALUES; i++) add(kernel_copy, i, "compute-copy-%s", kernel_values[i].type);
    add(kernel_layout, 0, "compute-layout-std140");
    add(kernel_layout, 1, "compute-layout-std430");
    static const int sizes[] = {1, 5, 32, 64, 128};
    for (int i = 0; i < 5; i++) {
        add(kernel_neighbors, sizes[i], "compute-shared-%d", sizes[i]);
        add(kernel_full_memory, sizes[i], "compute-shared-full-%d", sizes[i]);
        add(kernel_spill, sizes[i], "compute-spill-%d", sizes[i]);
    }
    add(kernel_sort, 0, "compute-shared-sort");
    for (int i = 0; i < 2 * KERNEL_ATOMICS; i++) add(kernel_atomic, i, "compute-atomic-%s%s", kernel_atomics[i % KERNEL_ATOMICS].name, i < KERNEL_ATOMICS ? "" : "-shared");
    for (int i = 0; i < KERNEL_TEXTURES; i++) add(kernel_texture, i, "compute-texture-%s", kernel_textures[i]);
    add(kernel_blocks, 0, "compute-blocks");
    for (int i = 0; i < KERNEL_INDIRECTS; i++) add(kernel_indirect, i, "compute-indirect-%s", kernel_indirects[i]);
    for (int i = 0; i < KERNEL_RANGES; i++) add(kernel_range, i, "compute-range-%s", kernel_ranges[i]);
    for (int i = 0; i < KERNEL_GRIDS; i++) add(kernel_grid, i, "compute-grid-%dx%dx%dx%d", kernel_grids[i][0], kernel_grids[i][1], kernel_grids[i][2], kernel_grids[i][3]);
    for (int i = 0; i < KERNEL_BUFFERS; i++) add(kernel_buffer, i, "compute-buffer-%s", kernel_buffers[i]);
    add(kernel_flow, 0, "compute-flow");
}
