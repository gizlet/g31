// Compute shaders in OpenGL ES 3.1, a part of glcheck.c.
#include "compute.h"

static GLuint kernel(const char *text) {
    char log[300] = "";
    GLint ok = 0;
    GLuint s = glCreateShader(GL_COMPUTE_SHADER), p = glCreateProgram();
    glShaderSource(s, 1, &text, 0);
    glCompileShader(s);
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) glGetShaderInfoLog(s, sizeof log, 0, log), fail("shader rejected: %s", log);
    glAttachShader(p, s);
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) glGetProgramInfoLog(p, sizeof log, 0, log), fail("program does not link: %s", log);
    glUseProgram(p);
    return p;
}
static GLuint storage(GLuint binding, size_t words, const void *data) {
    GLuint b;
    uint32_t *guards = 0;
    if (!data) {
        data = guards = malloc(4 * words);
        for (size_t i = 0; i < words; i++) guards[i] = GUARD;
    }
    glGenBuffers(1, &b);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(4 * words), data, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, b);
    free(guards);
    return b;
}
static void dispatch(int x, int y, int z) {
    glDispatchCompute((GLuint)x, (GLuint)y, (GLuint)z);
    no_error("glDispatchCompute");
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
}
static const uint32_t *look_into(GLuint buffer, size_t first, size_t words) {
    glBindBuffer(GL_COPY_READ_BUFFER, buffer);
    const uint32_t *got = glMapBufferRange(GL_COPY_READ_BUFFER, (GLintptr)(4 * first), (GLsizeiptr)(4 * words), GL_MAP_READ_BIT);
    if (!got) fail("no mapping, GL error 0x%x", glGetError());
    return got;
}
static void look_away(void) { glUnmapBuffer(GL_COPY_READ_BUFFER); }
static void use_kernel(GLuint p) { glUseProgram(p); }
static void set_word(GLuint p, uint32_t value) {
    GLint at = glGetUniformLocation(p, "k");
    if (at < 0) fail("no uniform k");
    glUseProgram(p);
    glUniform1ui(at, value);
}
static void uniform_buffer(GLuint binding, size_t bytes, const void *data) {
    GLuint b;
    glGenBuffers(1, &b);
    glBindBufferBase(GL_UNIFORM_BUFFER, binding, b);
    glBufferData(GL_UNIFORM_BUFFER, (GLsizeiptr)bytes, data, GL_STATIC_DRAW);
}
static void bind_part(GLuint binding, GLuint buffer, size_t at, size_t bytes) { glBindBufferRange(GL_SHADER_STORAGE_BUFFER, binding, buffer, (GLintptr)at, (GLsizeiptr)bytes); }
static void bind_none(GLuint binding) { glBindBufferBase(GL_SHADER_STORAGE_BUFFER, binding, 0); }
static size_t offset_step(void) {
    GLint align = 0;
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &align);
    return (size_t)align;
}
static void dispatch_from(GLuint buffer, size_t at) {
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, buffer);
    glDispatchComputeIndirect((GLintptr)at);
    no_error("glDispatchComputeIndirect");
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
}
static void change(GLuint buffer, size_t at, size_t bytes, const void *data) {
    glBindBuffer(GL_COPY_WRITE_BUFFER, buffer);
    glBufferSubData(GL_COPY_WRITE_BUFFER, (GLintptr)at, (GLsizeiptr)bytes, data);
}
static void copy_part(GLuint from, size_t at, GLuint to, size_t to_at, size_t bytes) {
    glBindBuffer(GL_COPY_READ_BUFFER, from), glBindBuffer(GL_COPY_WRITE_BUFFER, to);
    glCopyBufferSubData(GL_COPY_READ_BUFFER, GL_COPY_WRITE_BUFFER, (GLintptr)at, (GLintptr)to_at, (GLsizeiptr)bytes);
}
static const char *careless(void) { // not all drivers have to be that careful
    return strncmp((const char *)glGetString(GL_VENDOR), "Mesa", 4) ? 0 : "accesses outside of a buffer";
}
static void kernel_image(enum kind kind, int how, unsigned char (*texel)[16][16][4]) {
    static const GLenum targets[] = {GL_TEXTURE_2D, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_3D, GL_TEXTURE_CUBE_MAP};
    GLenum target = targets[kind];
    GLuint t;
    glActiveTexture(GL_TEXTURE7);
    glGenTextures(1, &t);
    glBindTexture(target, t);
    if (kind == LAYERED || kind == VOLUME) glTexImage3D(target, 0, GL_RGBA8, 16, 16, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    for (int i = 0; kind == CUBE && i < 6; i++) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)i, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel[i % 4]);
    for (int i = 0; kind == FLAT && i < 5; i++) glTexImage2D(target, i, GL_RGBA8, 16 >> i, 16 >> i, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel[i % 4]);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, how == 2 ? GL_NEAREST_MIPMAP_NEAREST : how ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, how == 1 ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
}

// Uniforms of all kinds, and blocks of them.
static void kernel_uniforms(int arg) {
    (void)arg;
    GLuint p = kernel("#version 310 es\nlayout(local_size_x = 8) in;\n"
                      "uniform float f; uniform vec4 many[60]; uniform int i; uniform uint u; uniform bool b; uniform mat4 m; uniform vec2 pair[3];\n"
                      "layout(std140) uniform Block { vec4 v[100]; ivec2 n[8]; mat3 r; } block;\n"
                      "layout(std140) uniform Other { uvec4 last; };\n"
                      "layout(std430, binding = 0) writeonly buffer Out { vec4 o[]; };\n"
                      "void main() {\n  uint n = gl_GlobalInvocationID.x;\n"
                      "  vec4 a = many[n % 60u] + f;\n  a += block.v[(n * 3u) % 100u];\n"
                      "  a.xy += vec2(block.n[n & 7u]) + pair[n % 3u];\n  a.z += float(i) + float(u) + (b ? 0.5 : 0.25);\n"
                      "  a = m * a;\n  a.xyz += block.r[n % 3u];\n  o[n] = a + vec4(last);\n}\n");
    enum { COUNT = 400 };
    float many[60][4], pair[3][2], m[16] = {1, 0, 0, 0, 0, 2, 0, 0, 0, 0, 1, 0, 3, 0, 0, 1};
    struct { float v[100][4]; int32_t n[8][4]; float r[3][4]; } block;
    static const uint32_t last[4] = {1000, 2000, 3000, 4000};
    memset(&block, 0, sizeof block);
    for (int k = 0; k < 240; k++) many[k / 4][k % 4] = (float)k;
    for (int k = 0; k < 6; k++) pair[k / 2][k % 2] = (float)(k * 8);
    for (int k = 0; k < 400; k++) block.v[k / 4][k % 4] = (float)(k * 2);
    for (int k = 0; k < 16; k++) block.n[k / 2][k % 2] = -k;
    for (int k = 0; k < 9; k++) block.r[k / 3][k % 3] = (float)(k * k);
    glUniform1f(uniform_of(p, "f"), 1.5f);
    glUniform4fv(uniform_of(p, "many"), 60, many[0]);
    glUniform1i(uniform_of(p, "i"), -9);
    glUniform1ui(uniform_of(p, "u"), 77);
    glUniform1i(uniform_of(p, "b"), 1);
    glUniformMatrix4fv(uniform_of(p, "m"), 1, 0, m);
    for (int k = 0; k < 3; k++) {
        char name[16];
        snprintf(name, sizeof name, "pair[%d]", k);
        glUniform2f(uniform_of(p, name), pair[k][0], pair[k][1]);
    }
    GLuint blocks[2];
    glGenBuffers(2, blocks);
    glBindBufferBase(GL_UNIFORM_BUFFER, 3, blocks[0]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof block, &block, GL_STATIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, 5, blocks[1]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof last, last, GL_STATIC_DRAW);
    glUniformBlockBinding(p, glGetUniformBlockIndex(p, "Block"), 3);
    glUniformBlockBinding(p, glGetUniformBlockIndex(p, "Other"), 5);
    static float want[COUNT][4];
    for (int round = 0; round < 2; round++) { // the second one with another uniform
        for (int n = 0; n < COUNT; n++) {
            float a[4], *w = want[n];
            for (int k = 0; k < 4; k++) a[k] = many[n % 60][k] + 1.5f + (float)round + block.v[n * 3 % 100][k];
            for (int k = 0; k < 2; k++) a[k] += (float)block.n[n & 7][k] + pair[n % 3][k];
            a[2] += -9 + 77 + .5f;
            w[0] = a[0] + 3 * a[3], w[1] = 2 * a[1], w[2] = a[2], w[3] = a[3];
            for (int k = 0; k < 4; k++) w[k] += (k < 3 ? block.r[n % 3][k] : 0) + (float)last[k];
        }
        glUniform1f(uniform_of(p, "f"), 1.5f + (float)round);
        GLuint b = storage(0, COUNT * 4, 0);
        dispatch(COUNT / 8, 1, 1);
        expect(b, COUNT * 4, want, round ? "with another uniform" : "with all uniforms");
    }
}

// A picture from what a shader has written: squares in one of four colors.
static void kernel_drawn(int way) {
    static struct target t;
    static const char vs[] = "#version 310 es\nlayout(location = 0) in vec2 at; layout(location = 1) in uint number;\n"
                             "layout(std140, binding = 4) uniform Tint { vec4 tint[4]; };\nflat out vec4 c;\n"
                             "void main() { gl_Position = vec4(at, 0.0, 1.0); c = tint[number]; }\n";
    static const char fs[] = "#version 310 es\nprecision highp float;\nflat in vec4 c;\nout vec4 o;\nvoid main() { o = c; }\n";
    GLuint p = kernel(DRAWN_KERNEL), show = program(vs, fs), vao, b[4];
    for (int i = 0; i < 4; i++) memcpy(written.tint[i], palette[i], 16);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glGenVertexArrays(1, &vao);
    for (int step = 0; step < 3; step++) {
        int number[64];
        drawn_squares(step, number);
        for (int n = 0; n < 64; n++) put(&t, n % 8 * 8, n / 8 * 8, n % 8 * 8 + 8, n / 8 * 8 + 8, palette[number[n]]);
        drawn_buffers(p, way, step, b);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glUseProgram(show);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, b[0]);
        glVertexAttribPointer(0, 2, GL_FLOAT, 0, 16, 0), glVertexAttribIPointer(1, 1, GL_UNSIGNED_INT, 16, (void *)8);
        glEnableVertexAttribArray(0), glEnableVertexAttribArray(1);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
        glBindBuffer(GL_DRAW_INDIRECT_BUFFER, b[2]);
        glBindBufferBase(GL_UNIFORM_BUFFER, 4, b[3]);
        glDrawElementsIndirect(GL_TRIANGLES, GL_UNSIGNED_INT, 0);
        no_error("drawing from what a shader has written");
        if (step != 1) check(&t, step ? "after the third dispatch" : "after a dispatch");
    }
}

// Draws before and after a dispatch that changes their vertices.
static void kernel_between(int elements) {
    static struct target t;
    float at[4][4];
    static const GLushort list[] = {0, 1, 2, 2, 1, 3};
    GLuint move = kernel(MOVE_KERNEL);
    GLuint show = program("#version 300 es\nlayout(location = 0) in vec2 at;\nvoid main() { gl_Position = vec4(at, 0.0, 1.0); }\n", PLAIN_FS), vao, i;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    memcpy(at, moved_square, sizeof at);
    GLuint b = storage(0, 16, at);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 16, 0);
    glEnableVertexAttribArray(0);
    glGenBuffers(1, &i);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, i);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STATIC_DRAW);
    int x = 0, y = 0;
    for (int n = 0; n < 9; n++) { // all draws are in one pass
        const float *c = palette[n % 3];
        glUseProgram(show);
        glUniform4fv(uniform_of(show, "color"), 1, c);
        if (elements) glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
        else glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, x, y, x + 32, y + 32, c);
        set_word(move, move_word(n));
        dispatch(1, 1, 1);
        x += 32 * moves[n % 4][0], y += 32 * moves[n % 4][1];
    }
    check(&t, "draws between dispatches");
    float *last = at[0];
    for (int k = 0; k < 4; k++) last[4 * k] += (float)x / 32, last[4 * k + 1] += (float)y / 32;
    expect(b, 16, at, "the vertices at the end");
}

// Ways to change a buffer that only this API has.
enum { KM_MAP, KM_NEW, KM_GONE, KM_ODD, KM_DISCARD, KM_FLUSHED, KERNEL_MAPS };
static const char *const kernel_maps[] = {"map", "new", "gone", "odd", "discard", "flushed"};
static void kernel_mapped(int way) {
    enum { N = STEP_WORDS };
    static uint32_t want[N], other[N];
    for (uint32_t i = 0; i < N; i++) want[i] = i, other[i] = i * 5;
    GLuint p = kernel(STEP_KERNEL), b = storage(0, N, want);
    STEP(1);
    MODEL(1);
    if (way == KM_MAP) {
        glBindBuffer(GL_ARRAY_BUFFER, b);
        for (uint32_t n = 0; n < 4; n++) {
            uint32_t *at = glMapBufferRange(GL_ARRAY_BUFFER, 4 * 700 * n, 400, GL_MAP_READ_BIT | GL_MAP_WRITE_BIT);
            if (!at) { fail("no mapping, GL error 0x%x", glGetError()); return; }
            for (uint32_t i = 0; i < 100; i += 3) at[i] = want[700 * n + i] = at[i] ^ want[700 * n + i] ^ (i * 77 + n);
            glUnmapBuffer(GL_ARRAY_BUFFER);
            for (uint32_t i = 0; i < 100; i += 3) want[700 * n + i] = i * 77 + n;
            STEP(n);
            MODEL(n);
        }
    } else if (way == KM_NEW) {
        for (uint32_t n = 0; n < 6; n++) {
            glBindBuffer(GL_ARRAY_BUFFER, b);
            glBufferData(GL_ARRAY_BUFFER, sizeof other, other, GL_STREAM_DRAW);
            memcpy(want, other, sizeof want);
            for (uint32_t i = 0; i <= n; i++) { STEP(i); MODEL(i); }
        }
    } else if (way == KM_GONE) { // the last user of a buffer is a dispatch
        for (uint32_t n = 0; n < 20; n++) {
            GLuint c = storage(0, N, other);
            STEP(n);
            glDeleteBuffers(1, &c);
        }
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    } else if (way == KM_ODD) { // a part that is no whole words
        for (uint32_t n = 0; n < 6; n++) {
            glBindBuffer(GL_ARRAY_BUFFER, b);
            glBufferSubData(GL_ARRAY_BUFFER, 401 + 1000 * n, 6 + n, other);
            memcpy((char *)want + 401 + 1000 * n, other, 6 + n);
            STEP(n);
            MODEL(n);
        }
    } else if (way == KM_DISCARD || way == KM_FLUSHED) { // mapped only to be written
        GLbitfield how = GL_MAP_WRITE_BIT | (way == KM_DISCARD ? GL_MAP_INVALIDATE_RANGE_BIT : GL_MAP_FLUSH_EXPLICIT_BIT);
        glBindBuffer(GL_ARRAY_BUFFER, b);
        for (uint32_t n = 0; n < 8; n++) {
            uint32_t from = 300 * n + 8, count = 3 + 30 * n, *at = glMapBufferRange(GL_ARRAY_BUFFER, 4 * from, 4 * count, how);
            if (!at) { fail("no mapping, GL error 0x%x", glGetError()); return; }
            memcpy(at, other + n, 4 * count), memcpy(want + from, other + n, 4 * count);
            if (way == KM_FLUSHED) glFlushMappedBufferRange(GL_ARRAY_BUFFER, 0, 4 * count);
            glUnmapBuffer(GL_ARRAY_BUFFER);
            STEP(n);
            MODEL(n);
        }
    }
    no_error("the commands");
    expect(b, N, want, "the buffer at the end");
}

// Several textures in one shader, each with another color in each texel.
static void kernel_many_textures(int count) {
    char text[3000];
    int n = snprintf(text, sizeof text, "#version 310 es\nlayout(local_size_x = 4, local_size_y = 4) in;\nuniform highp sampler2D t[%d];\n"
                     "layout(std430, binding = 0) writeonly buffer Out { vec4 o[]; };\nvoid main() {\n  ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n", count);
    for (int i = 0; i < count; i++) n += snprintf(text + n, sizeof text - (size_t)n, "  o[(%d + p.y) * 8 + p.x] = texelFetch(t[%d], p, 0) * 255.0;\n", 8 * i, i);
    snprintf(text + n, sizeof text - (size_t)n, "}\n");
    GLuint p = kernel(text);
    static float want[16 * 64][4];
    static unsigned char texel[64][4];
    for (int i = 0; i < count; i++) {
        GLuint t;
        char name[16];
        for (int k = 0; k < 256; k++) want[64 * i + k / 4][k % 4] = texel[k / 4][k % 4] = (unsigned char)mixed((uint32_t)(256 * i + k));
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        snprintf(name, sizeof name, "t[%d]", i);
        glUniform1i(uniform_of(p, name), i);
    }
    size_t words = (size_t)count * 256;
    GLuint b = storage(0, words, 0);
    dispatch(2, 2, 1);
    const float *got = (const float *)look_into(b, 0, words);
    for (size_t i = 0; got && i < words; i++) if (fabsf(got[i] - want[i / 4][i % 4]) > .01f) fail("texture %zu: %g instead of %g", i / 256, got[i], want[i / 4][i % 4]);
    if (got) look_away();
}

// An array of blocks has the bindings from its own on.
static void kernel_block_array(int arg) {
    (void)arg;
    uint32_t in[2048], want[8];
    size_t align = offset_step();
    for (uint32_t i = 0; i < 2048; i++) in[i] = i;
    for (int i = 0; i < 8; i++) want[i] = GUARD;
    kernel("#version 310 es\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) writeonly buffer Out { int n[]; };\n"
           "layout(std430, binding = 2) readonly buffer B { uint tail[]; } b[2];\n"
           "void main() { n[0] = b[0].tail.length(); n[1] = b[1].tail.length(); n[2] = int(b[0].tail[7]); n[3] = int(b[1].tail[7]); }\n");
    GLuint b = storage(0, 8, 0), from = storage(2, 2048, in);
    bind_part(3, from, align, 400);
    dispatch(1, 1, 1);
    want[0] = 2048, want[1] = 100, want[2] = 7, want[3] = (uint32_t)align / 4 + 7;
    expect(b, 8, want, "the lengths and an element of each block");
}

// What a program says about its blocks.
static void kernel_names(int arg) {
    (void)arg;
    GLuint p = kernel("#version 310 es\nlayout(local_size_x = 2, local_size_y = 3) in;\nstruct Part { vec3 a; mat2 m[3]; };\nuniform float scale; uniform highp sampler2D t;\n"
                      "layout(std430, binding = 3) buffer First { uint count; layout(row_major) mat3x2 rows; Part parts[]; };\n"
                      "layout(std140, binding = 5) readonly buffer Second { float list[4]; Part one; } named[2];\n"
                      "void main() { count = uint(named[0].list[1] + named[1].one.a.x * scale + texelFetch(t, ivec2(0), 0).x); parts[1].m[2][1].y = rows[1].x; parts[0].a = vec3(1.0); }\n");
    static const struct { const char *name; GLint binding, bytes; } blocks[] = {{"First", 3, 48 + 64}, {"Second[0]", 5, 64 + 112}, {"Second[1]", 6, 64 + 112}};
    static const GLenum of_block[] = {GL_BUFFER_BINDING, GL_BUFFER_DATA_SIZE};
    GLint n = 0, v[8];
    glGetProgramInterfaceiv(p, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES, &n);
    if (n != 3) fail("%d blocks instead of 3", n);
    for (int i = 0; i < 3; i++) {
        GLuint k = glGetProgramResourceIndex(p, GL_SHADER_STORAGE_BLOCK, blocks[i].name);
        if (k == GL_INVALID_INDEX) { fail("no block %s", blocks[i].name); continue; }
        char name[40] = "";
        glGetProgramResourceName(p, GL_SHADER_STORAGE_BLOCK, k, sizeof name, 0, name);
        glGetProgramResourceiv(p, GL_SHADER_STORAGE_BLOCK, k, 2, of_block, 2, 0, v);
        if (strcmp(name, blocks[i].name)) fail("the name of %s is %s", blocks[i].name, name);
        if (v[0] != blocks[i].binding || v[1] != blocks[i].bytes) fail("%s: binding %d and %d bytes instead of %d and %d", name, v[0], v[1], blocks[i].binding, blocks[i].bytes);
    }
    static const struct { const char *name; GLint type, size, offset, step, column, rows, top, top_step; } parts[] = {
        {"count", GL_UNSIGNED_INT, 1, 0, 0, 0, 0, 1, 0},
        {"rows", GL_FLOAT_MAT3x2, 1, 16, 0, 16, 1, 1, 0},
        {"parts[0].a", GL_FLOAT_VEC3, 1, 48, 0, 0, 0, 0, 64},
        {"parts[0].m[0]", GL_FLOAT_MAT2, 3, 64, 16, 8, 0, 0, 64},
        {"Second.list[0]", GL_FLOAT, 4, 0, 16, 0, 0, 1, 0},
        {"Second.one.a", GL_FLOAT_VEC3, 1, 64, 0, 0, 0, 1, 0},
        {"Second.one.m[0]", GL_FLOAT_MAT2, 3, 80, 32, 16, 0, 1, 0},
    };
    static const GLenum of_part[] = {GL_TYPE, GL_ARRAY_SIZE, GL_OFFSET, GL_ARRAY_STRIDE, GL_MATRIX_STRIDE, GL_IS_ROW_MAJOR, GL_TOP_LEVEL_ARRAY_SIZE, GL_TOP_LEVEL_ARRAY_STRIDE};
    static const char *const labels[] = {"type", "array size", "offset", "array stride", "matrix stride", "row major", "top level array size", "top level array stride"};
    for (size_t i = 0; i < sizeof parts / sizeof *parts; i++) {
        GLuint k = glGetProgramResourceIndex(p, GL_BUFFER_VARIABLE, parts[i].name);
        if (k == GL_INVALID_INDEX) { fail("no buffer variable %s", parts[i].name); continue; }
        glGetProgramResourceiv(p, GL_BUFFER_VARIABLE, k, 8, of_part, 8, 0, v);
        for (int j = 0; j < 8; j++) if (v[j] != (&parts[i].type)[j]) fail("%s of %s is %d instead of %d", labels[j], parts[i].name, v[j], (&parts[i].type)[j]);
    }
    glGetProgramiv(p, GL_COMPUTE_WORK_GROUP_SIZE, v);
    if (v[0] != 2 || v[1] != 3 || v[2] != 1) fail("the size of a workgroup is %d, %d, %d", v[0], v[1], v[2]);
    glGetProgramiv(p, GL_ACTIVE_UNIFORMS, &n);
    if (n != 2) fail("%d uniforms instead of 2", n);
}

// Limits at least as OpenGL ES 3.1 asks for them, and the errors of dispatches.
static void kernel_limits(int arg) {
    (void)arg;
    static const struct { const char *name; GLenum what; GLint least; } limits[] = {
#define LIMIT(what, least) {#what, GL_##what, least}
        LIMIT(MAX_COMPUTE_WORK_GROUP_INVOCATIONS, 128), LIMIT(MAX_COMPUTE_UNIFORM_BLOCKS, 12), LIMIT(MAX_COMPUTE_TEXTURE_IMAGE_UNITS, 16),
        LIMIT(MAX_COMPUTE_SHARED_MEMORY_SIZE, 16384), LIMIT(MAX_COMPUTE_UNIFORM_COMPONENTS, 1024), LIMIT(MAX_COMPUTE_SHADER_STORAGE_BLOCKS, 4),
        LIMIT(MAX_COMBINED_SHADER_STORAGE_BLOCKS, 4), LIMIT(MAX_SHADER_STORAGE_BUFFER_BINDINGS, 4), LIMIT(MAX_SHADER_STORAGE_BLOCK_SIZE, 1 << 27),
        LIMIT(MAX_COMBINED_COMPUTE_UNIFORM_COMPONENTS, 12 * 4096 + 1024),
#undef LIMIT
    };
    GLint v;
    for (size_t i = 0; i < sizeof limits / sizeof *limits; i++) {
        glGetIntegerv(limits[i].what, &v);
        no_error(limits[i].name);
        if (v < limits[i].least) fail("%s is %d, at least %d is needed", limits[i].name, v, limits[i].least);
    }
    static const GLint sizes[3] = {128, 128, 64};
    GLint counts[3];
    for (GLuint i = 0; i < 3; i++) {
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, i, &v);
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, i, &counts[i]);
        if (v < sizes[i] || counts[i] < 65535) fail("workgroups on axis %u: up to %d with %d threads", i, counts[i], v);
    }
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &v);
    if (v < 1 || v > 256) fail("offsets have to be multiples of %d", v);
#define TRY(error, call) (call, calls[n].want = error, calls[n].got = glGetError(), calls[n++].what = #call)
    struct { GLenum want, got; const char *what; } calls[30];
    int n = 0;
    glUseProgram(0);
    TRY(GL_INVALID_OPERATION, glDispatchCompute(1, 1, 1));
    GLuint draws = program(RECT_VS, PLAIN_FS);
    glUseProgram(draws);
    TRY(GL_INVALID_OPERATION, glDispatchCompute(1, 1, 1));
    GLuint p = kernel("#version 310 es\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer B { uint n; };\nvoid main() { atomicAdd(n, 1u); }\n");
    static const uint32_t zero[8];
    GLuint b = storage(0, 8, zero);
    TRY(GL_NO_ERROR, glDispatchCompute(2, 1, 1));
    TRY(GL_NO_ERROR, glDispatchCompute(0, 1, 1));
    TRY(GL_INVALID_VALUE, glDispatchCompute((GLuint)counts[0] + 1, 1, 1));
    TRY(GL_INVALID_VALUE, glDispatchCompute(1, 1, (GLuint)counts[2] + 1));
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, 0);
    TRY(GL_INVALID_OPERATION, glDispatchComputeIndirect(0));
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, b);
    TRY(GL_INVALID_VALUE, glDispatchComputeIndirect(-4));
    TRY(GL_INVALID_VALUE, glDispatchComputeIndirect(2));
    TRY(GL_INVALID_OPERATION, glDispatchComputeIndirect(24));
    glUseProgram(draws);
    TRY(GL_INVALID_OPERATION, glGetProgramiv(draws, GL_COMPUTE_WORK_GROUP_SIZE, counts));
    glUseProgram(p);
    for (int i = 0; i < n; i++) if (calls[i].got != calls[i].want) fail("%s gives GL error 0x%x instead of 0x%x", calls[i].what, calls[i].got, calls[i].want);
#undef TRY
    uint32_t want = 2;
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    expect(b, 1, &want, "only the threads of the calls without an error");
}

// The program changes a part of a buffer about when the dispatch ends that wrote to it.
static void kernel_ends(int arg) {
    (void)arg;
    enum { N = 3000, ROUNDS = 3000 };
    static uint32_t want[N];
    memset(want, 0, sizeof want);
    kernel("#version 310 es\nlayout(local_size_x = 60) in;\nlayout(std430, binding = 0) buffer Data { uint v[]; };\n"
           "void main() { uint i = gl_GlobalInvocationID.x; v[i] = v[i] * 3u + i; }\n");
    unsigned b = storage(0, N, want);
    for (uint32_t round = 0; round < ROUNDS; round++) {
        dispatch(N / 60, 1, 1);
        glFlush();
        struct timespec from, to;
        clock_gettime(CLOCK_MONOTONIC, &from);
        do clock_gettime(CLOCK_MONOTONIC, &to);
        while ((to.tv_sec - from.tv_sec) * 1000000 + (to.tv_nsec - from.tv_nsec) / 1000 < (long)(round % 300));
        for (uint32_t i = 0; i < N; i++) want[i] = want[i] * 3 + i;
        const uint32_t words[3] = {round, round * 31, ~round}, at = round * 7 % (N - 3);
        change(b, 4 * at, 12, words);
        no_error("glBufferSubData");
        memcpy(want + at, words, 12);
    }
    expect(b, N, want, "the buffer at the end");
}

static void add_compute(void) {
    add_kernels();
    add(kernel_uniforms, 0, "compute-uniforms");
    for (int i = 0; i < KERNEL_DRAWS; i++) add(kernel_drawn, i, "compute-drawn-%s", kernel_draws[i]);
    add(kernel_between, 0, "compute-between");
    add(kernel_between, 1, "compute-between-elements");
    for (int i = 0; i < KERNEL_MAPS; i++) add(kernel_mapped, i, "compute-buffer-%s", kernel_maps[i]);
    add(kernel_ends, 0, "compute-buffer-ends");
    static const int textures[] = {2, 3, 9, 16};
    for (int i = 0; i < 4; i++) add(kernel_many_textures, textures[i], "compute-textures-%d", textures[i]);
    add(kernel_block_array, 0, "compute-range-array");
    add(kernel_names, 0, "compute-names");
    add(kernel_limits, 0, "compute-limits");
}
