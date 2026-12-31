// Atomic counters in OpenGL ES 3.1, a part of glcheck.c.
static GLuint counter_buffer(GLuint binding, size_t at, size_t words, const uint32_t *data) {
    GLuint b;
    glGenBuffers(1, &b);
    glBindBuffer(GL_ATOMIC_COUNTER_BUFFER, b);
    glBufferData(GL_ATOMIC_COUNTER_BUFFER, (GLsizeiptr)(4 * words), data, GL_DYNAMIC_COPY);
    if (at) glBindBufferRange(GL_ATOMIC_COUNTER_BUFFER, binding, b, (GLintptr)(4 * at), (GLsizeiptr)(4 * (words - at)));
    else glBindBufferBase(GL_ATOMIC_COUNTER_BUFFER, binding, b);
    no_error("a buffer with counters");
    return b;
}

// Every thread takes numbers from two counters, and then from those of an array.
static void counters_count(int at) {
    enum { THREADS = 64 * 20, LIST = 5 };
    GLuint p = kernel("#version 310 es\nlayout(local_size_x = 64) in;\n"
                      "layout(binding = 2, offset = 4) uniform atomic_uint up;\nlayout(binding = 2) uniform atomic_uint down;\n"
                      "layout(binding = 7) uniform atomic_uint list[5];\nuniform uint k;\n"
                      "layout(std430, binding = 0) buffer Out { uint seen[]; };\n"
                      "void main() {\n  uint i = gl_GlobalInvocationID.x;\n"
                      "  atomicAdd(seen[atomicCounterIncrement(up)], 1u);\n"
                      "  atomicAdd(seen[1280u + atomicCounterDecrement(down)], 1u);\n"
                      "  if (i % 3u == 0u) atomicCounterIncrement(list[i % k]);\n"
                      "  seen[2560u + i] = atomicCounter(list[4]);\n}\n");
    uint32_t start[40], want[THREADS * 3], list[LIST] = {5, 0, 7, 0, 900};
    memset(want, 0, sizeof want);
    for (size_t i = 0; i < 40; i++) start[i] = GUARD;
    start[at] = 77, start[at + 1] = 0, start[at + 2] = THREADS;
    GLuint out = storage(0, THREADS * 3, want), b = counter_buffer(2, (size_t)at, 40, start), l = counter_buffer(7, 0, LIST, list);
    set_word(p, 4);
    dispatch(20, 1, 1);
    for (int i = 0; i < THREADS * 2; i++) want[i] = 1;
    for (int i = 0; i < THREADS; i++) want[2 * THREADS + i] = 900;
    for (int i = 0; i < THREADS; i += 3) list[i % 4]++;
    expect(out, THREADS * 3, want, "numbers that the threads have seen");
    start[at + 1] = THREADS, start[at + 2] = 0;
    expect(b, 40, start, "two counters");
    expect(l, LIST, list, "an array of counters");
    // The application sets them again, and they say how much work there is.
    static const uint32_t again[3] = {0, 3, 1};
    change(b, 4 * (size_t)at + 4, 4, again);
    dispatch(20, 1, 1);
    for (int i = 0; i < THREADS; i += 3) list[i % 4]++;
    for (int i = 0; i < THREADS; i++) want[i] = 3; // the numbers below zero lead here, too
    expect(out, THREADS * 3, want, "numbers that the threads have seen in both dispatches");
    start[at + 1] = THREADS, start[at + 2] = (uint32_t)-THREADS;
    expect(b, 40, start, "counters that were set again");
    expect(l, LIST, list, "an array of counters after two dispatches");
}

static void counters_named(int arg) {
    (void)arg;
    static const struct { const char *name; GLenum what; GLint least; } limits[] = {
#define LIMIT(what, least) {#what, GL_##what, least}
        LIMIT(MAX_COMPUTE_ATOMIC_COUNTER_BUFFERS, 1), LIMIT(MAX_COMPUTE_ATOMIC_COUNTERS, 8), LIMIT(MAX_COMBINED_ATOMIC_COUNTER_BUFFERS, 1),
        LIMIT(MAX_COMBINED_ATOMIC_COUNTERS, 8), LIMIT(MAX_ATOMIC_COUNTER_BUFFER_BINDINGS, 1), LIMIT(MAX_ATOMIC_COUNTER_BUFFER_SIZE, 32),
#undef LIMIT
    };
    GLint v[5], n = 0;
    for (size_t i = 0; i < sizeof limits / sizeof *limits; i++) {
        glGetIntegerv(limits[i].what, v);
        no_error(limits[i].name);
        if (v[0] < limits[i].least) fail("%s is %d, at least %d is needed", limits[i].name, v[0], limits[i].least);
    }
    GLuint p = kernel("#version 310 es\nlayout(local_size_x = 1) in;\n"
                      "layout(binding = 0, offset = 8) uniform atomic_uint one, list[2];\nlayout(std430, binding = 0) buffer Out { uint seen; };\n"
                      "void main() { seen = atomicCounter(one) + atomicCounterIncrement(list[1]); }\n");
    glGetProgramiv(p, GL_ACTIVE_ATOMIC_COUNTER_BUFFERS, &n);
    if (n != 1) fail("%d buffers with counters instead of 1", n);
    static const GLenum of_buffer[] = {GL_BUFFER_BINDING, GL_BUFFER_DATA_SIZE, GL_NUM_ACTIVE_VARIABLES};
    glGetProgramResourceiv(p, GL_ATOMIC_COUNTER_BUFFER, 0, 3, of_buffer, 3, 0, v);
    if (v[0] != 0 || v[1] != 20 || v[2] != 2) fail("binding %d, %d bytes and %d counters instead of 0, 20 and 2", v[0], v[1], v[2]);
    static const GLenum of_counter[] = {GL_TYPE, GL_ARRAY_SIZE, GL_OFFSET, GL_ATOMIC_COUNTER_BUFFER_INDEX, GL_LOCATION};
    static const struct { const char *name; GLint want[5]; } counters[] = {
        {"one", {GL_UNSIGNED_INT_ATOMIC_COUNTER, 1, 8, 0, -1}}, {"list[0]", {GL_UNSIGNED_INT_ATOMIC_COUNTER, 2, 12, 0, -1}}};
    for (int i = 0; i < 2; i++) {
        GLuint k = glGetProgramResourceIndex(p, GL_UNIFORM, counters[i].name);
        if (k == GL_INVALID_INDEX) { fail("no uniform %s", counters[i].name); continue; }
        glGetProgramResourceiv(p, GL_UNIFORM, k, 5, of_counter, 5, 0, v);
        for (int j = 0; j < 5; j++) if (v[j] != counters[i].want[j]) fail("number %d of %s is %d instead of %d", j, counters[i].name, v[j], counters[i].want[j]);
    }
}

static void add_counters(void) {
    add(counters_count, 0, "compute-counters");
    add(counters_count, 6, "compute-counters-range");
    add(counters_named, 0, "compute-counters-names");
}
