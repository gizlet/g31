/* EGL + GLES 3.1/3.2 application test. Reference results describe only Mesa's
 * software renderer. The G31 route requires a caller-selected render node.
 * Both routes take indexed-es, indexed-fma-es and indexed-local-es sources
 * in that order. Link with -lEGL -lGLESv2 -lgbm. Use --reference on CI.
 * --es31-reference selects the ES 3.1 subset, which omits the ES 3.2 fma.
 * --board PATH requires G31_DIAGNOSTIC=1 and the runtime's single
 * 50_g31.json in __EGL_VENDOR_LIBRARY_FILENAMES. */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#include <gbm.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define MESA_JSON "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
#define TEST(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d failed %s (GL 0x%x)\n", __LINE__, #condition, glGetError()); \
    return false; } } while (0)

#define CHECK_GL() do { GLenum error = glGetError(); if (error != GL_NO_ERROR) { \
    fprintf(stderr, "line %d unexpected GL error 0x%x\n", __LINE__, error); return false; } } while (0)

_Static_assert(sizeof(GLuint) == 4 && sizeof(GLfloat) == 4, "32-bit GLSL words required");

enum workload { GAIN, FLOAT_FMA, LOCAL, WORKLOADS };
struct test_case {
    const char *block, *member;
    GLuint binding, width;
    GLenum type;
    GLint uniforms;
    bool mesa_zero_flag;
};
static const struct test_case cases[WORKLOADS] = {
    {"Output", "Output.value[0]", 2, 32, GL_UNSIGNED_INT, 2, false},
    {"Results", "pixels[0]", 1, 64, GL_FLOAT, 3, true},
    {"Tiles", "cells[0]", 0, 7, GL_UNSIGNED_INT, 0, true},
};

static bool compile_stage(GLuint program, GLuint shader, const char *path)
{
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        GLchar log[1024] = {0};
        glGetShaderInfoLog(shader, sizeof(log), NULL, log);
        fprintf(stderr, "%s compile failure: %s\n", path, log);
        return false;
    }
    glAttachShader(program, shader);
    glLinkProgram(program);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        GLchar log[1024] = {0};
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        fprintf(stderr, "%s link failure: %s\n", path, log);
        return false;
    }
    glUseProgram(program);
    CHECK_GL();
    return true;
}

static bool compile_source(GLuint program, GLuint shader, const char *path)
{
    char source[128 * 1024];
    struct stat st;
    TEST(stat(path, &st) == 0 && S_ISREG(st.st_mode));
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return false;
    }
    size_t n = fread(source, 1, sizeof(source), file);
    bool complete = fgetc(file) == EOF && !ferror(file);
    TEST(fclose(file) == 0);
    TEST(complete && n && !memchr(source, 0, n));
    const GLchar *text = source;
    GLint length = (GLint)n;
    glShaderSource(shader, 1, &text, &length);
    return compile_stage(program, shader, path);
}

static bool resource(GLuint program, GLenum iface, const char *name, GLuint *index)
{
    *index = glGetProgramResourceIndex(program, iface, name);
    TEST(*index != GL_INVALID_INDEX);
    char text[128] = {0};
    GLsizei length = 0;
    glGetProgramResourceName(program, iface, *index, sizeof(text), &length, text);
    TEST(length == (GLsizei)strlen(name) && !strcmp(text, name));
    CHECK_GL();
    return true;
}

static bool reflect(GLuint program, const struct test_case *test, bool reference)
{
    GLint grid[3] = {0}, blocks = 0, fields = 0, uniforms = -1;
    glGetProgramiv(program, GL_COMPUTE_WORK_GROUP_SIZE, grid);
    glGetProgramInterfaceiv(program, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES, &blocks);
    glGetProgramInterfaceiv(program, GL_BUFFER_VARIABLE, GL_ACTIVE_RESOURCES, &fields);
    glGetProgramInterfaceiv(program, GL_UNIFORM, GL_ACTIVE_RESOURCES, &uniforms);
    CHECK_GL();
    TEST(grid[0] == (GLint)test->width && grid[1] == 1 && grid[2] == 1);
    TEST(blocks == 1 && fields == 1 && uniforms == test->uniforms);
    GLuint block, field;
    TEST(resource(program, GL_SHADER_STORAGE_BLOCK, test->block, &block));
    TEST(resource(program, GL_BUFFER_VARIABLE, test->member, &field));
    const GLenum block_props[] = {
        GL_BUFFER_BINDING, GL_BUFFER_DATA_SIZE, GL_NUM_ACTIVE_VARIABLES,
        GL_ACTIVE_VARIABLES, GL_REFERENCED_BY_COMPUTE_SHADER
    };
    const GLenum field_props[] = {
        GL_TYPE, GL_ARRAY_SIZE, GL_OFFSET, GL_ARRAY_STRIDE, GL_BLOCK_INDEX,
        GL_TOP_LEVEL_ARRAY_SIZE, GL_TOP_LEVEL_ARRAY_STRIDE, GL_REFERENCED_BY_COMPUTE_SHADER
    };
    GLint b[5] = {0}, f[8] = {0};
    GLsizei len = 0;
    glGetProgramResourceiv(program, GL_SHADER_STORAGE_BLOCK, block, 5, block_props, 5, &len, b);
    TEST(len == 5);
    glGetProgramResourceiv(program, GL_BUFFER_VARIABLE, field, 8, field_props, 8, &len, f);
    TEST(len == 8);
    CHECK_GL();
    printf("%s binding=%d dataSize=%d active=%d variable=%d compute=%d\n"
           "  %s type=0x%x size=%d offset=%d stride=%d block=%d topSize=%d topStride=%d compute=%d\n",
           test->block, b[0], b[1], b[2], b[3], b[4], test->member, (unsigned)f[0],
           f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    TEST(b[0] == (GLint)test->binding && b[2] == 1 && b[3] == (GLint)field);
    /* Mesa llvmpipe pads the minimum block to 16 bytes and can report
     * both stage flags as zero for an anonymous block or a discarded atomic return.
     * The board path requires the 4-byte std430 element and both flags. */
    TEST(b[1] == 4 || (reference && b[1] == 16));
    TEST(b[4] == 1 || (reference && test->mesa_zero_flag && b[4] == 0));
    TEST(f[0] == (GLint)test->type && f[1] == 0 && f[2] == 0 && f[3] == 4);
    TEST(f[4] == (GLint)block && f[5] == 1 && f[6] == 0 && f[7] == b[4]);
    return true;
}

static bool uniform(GLuint p, const char *name, GLint expected, GLenum type, GLint *location)
{
    GLuint index;
    TEST(resource(p, GL_UNIFORM, name, &index));
    *location = glGetUniformLocation(p, name);
    TEST(*location >= 0 && (expected < 0 || *location == expected));
    TEST(glGetProgramResourceLocation(p, GL_UNIFORM, name) == *location);
    const GLenum props[] = {GL_TYPE, GL_ARRAY_SIZE, GL_BLOCK_INDEX, GL_LOCATION,
                            GL_REFERENCED_BY_COMPUTE_SHADER};
    GLint value[5] = {0};
    GLsizei n = 0;
    glGetProgramResourceiv(p, GL_UNIFORM, index, 5, props, 5, &n, value);
    TEST(n == 5 && value[0] == (GLint)type && value[1] == 1 && value[2] == -1);
    TEST(value[3] == *location && value[4] == 1);
    CHECK_GL();
    printf("  %s location=%d type=0x%x\n", name, *location, type);
    return true;
}

static bool arguments(GLuint p, enum workload work, bool indirect, uint32_t *factor, uint32_t *bias)
{
    GLint x, y, z;
    if (work == GAIN) {
        TEST(uniform(p, "factor", 1, GL_UNSIGNED_INT, &x));
        TEST(uniform(p, "bias", 4, GL_UNSIGNED_INT, &y));
        TEST(glGetUniformLocation(p, "missing") == -1);
        TEST(glGetProgramResourceIndex(p, GL_UNIFORM, "missing") == GL_INVALID_INDEX);
        *factor = indirect ? 17u : 0xfffffffbu;
        *bias = indirect ? 0xfffffff1u : 13u;
        glUniform1ui(x, *factor);
        glUniform1uiv(y, 1, bias);
        GLuint u = 0;
        glGetUniformuiv(p, x, &u);
        TEST(u == *factor);
        glGetUniformuiv(p, y, &u);
        TEST(u == *bias);
    } else if (work == FLOAT_FMA) {
        TEST(uniform(p, "x", 2, GL_FLOAT, &x));
        TEST(uniform(p, "y", 3, GL_FLOAT, &y));
        TEST(uniform(p, "bias", -1, GL_FLOAT, &z));
        TEST(z != x && z != y);
        glUniform1f(x, indirect ? -0.5f : 1.5f);
        glUniform1f(y, indirect ? 3.0f : -2.0f);
        glUniform1f(z, indirect ? 2.0f : 0.25f);
        GLfloat f = 0;
        glGetUniformfv(p, z, &f);
        TEST(f == (indirect ? 2.0f : 0.25f));
        /* Exact binary values keep the reference independent of contraction. */
        GLfloat answer = indirect ? 0.5f : -2.75f;
        memcpy(bias, &answer, sizeof(answer));
        *factor = 0;
    } else {
        *factor = 7;
        *bias = UINT32_MAX - 1;
    }
    CHECK_GL();
    return true;
}

static bool dispatch(GLuint p, enum workload work, GLuint out, GLuint args, bool indirect)
{
    const struct test_case *test = &cases[work];
    const GLuint groups = indirect ? 5 : 3;
    const size_t count = groups * test->width;
    uint32_t factor = 0, bias = 0;
    TEST(arguments(p, work, indirect, &factor, &bias));
    GLint align = 0;
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &align);
    TEST(align > 0 && align <= 65536 && !(align & (align - 1)));
    const size_t prefix = align > 64 ? (size_t)align / 4 : 16;
    const size_t words = prefix + count + 17;
    const uint32_t guard = indirect ? 0x6b3a2715u : 0xb72c85adu;
    uint32_t *initial = malloc(words * sizeof(*initial));
    TEST(initial);
    for (size_t i = 0; i < words; ++i)
        initial[i] = guard;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, (GLsizeiptr)(words * 4), initial, GL_DYNAMIC_DRAW);
    free(initial);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, test->binding, out, (GLintptr)(prefix * 4),
                      (GLsizeiptr)(count * 4));
    GLint id = 0;
    GLint64 start = 0, size = 0;
    glGetIntegeri_v(GL_SHADER_STORAGE_BUFFER_BINDING, test->binding, &id);
    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_START, test->binding, &start);
    glGetInteger64i_v(GL_SHADER_STORAGE_BUFFER_SIZE, test->binding, &size);
    CHECK_GL();
    TEST((GLuint)id == out && start == (GLint64)(prefix * 4) && size == (GLint64)(count * 4));

    if (indirect) {
        const GLuint commands[4] = {0, groups, 1, 1};
        glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, args);
        glBufferData(GL_DISPATCH_INDIRECT_BUFFER, sizeof(commands), commands, GL_STATIC_DRAW);
        glGetIntegerv(GL_DISPATCH_INDIRECT_BUFFER_BINDING, &id);
        CHECK_GL();
        TEST((GLuint)id == args);
        glDispatchComputeIndirect(4);
    } else {
        glDispatchCompute(groups, 1, 1);
    }
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    glFinish();
    CHECK_GL();
    const unsigned char *data = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                                 (GLsizeiptr)(words * 4), GL_MAP_READ_BIT);
    TEST(data);
    bool match = true;
    for (size_t i = 0; i < words; ++i) {
        uint32_t expected = guard;
        if (i >= prefix && i < prefix + count)
            expected = (uint32_t)(i - prefix) * factor + bias;
        uint32_t actual;
        memcpy(&actual, data + i * 4, sizeof(actual));
        if (actual != expected) {
            fprintf(stderr, "%s %s word %zu got 0x%08x expected 0x%08x\n",
                    test->block, indirect ? "indirect" : "direct", i, actual, expected);
            match = false;
            break;
        }
    }
    TEST(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE);
    CHECK_GL();
    TEST(match);
    printf("  %s groups=%u local=%u words=%zu guards=%zu+17 matched\n",
           indirect ? "indirect" : "direct", groups, test->width, count, prefix);
    return true;
}

/* Dispatch the producer and consumer without a host read in between.
 * At offset 12 all three dimensions come from the GPU. At offset 124
 * the GPU supplies X and the application supplies the two trailing ones.
 * Preserve every word left by an earlier, longer dispatch on this BO. */
static bool generated_commands(GLuint out, GLuint args)
{
    enum { LANES = 32, WORDS = 5 * LANES, EXTRA = 17 };
    const GLuint groups[] = {1, 5, 0, 2};
    const GLuint guard = 0x65b92e17u;
    GLuint initial[LANES + 3] = {0};
    GLuint expected[WORDS + EXTRA];
    initial[LANES] = initial[LANES + 1] = 1;
    initial[LANES + 2] = guard;
    for (size_t i = 0; i < WORDS + EXTRA; ++i)
        expected[i] = guard;
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, args);
    glBufferData(GL_DISPATCH_INDIRECT_BUFFER, sizeof(initial), initial, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(expected), expected, GL_DYNAMIC_DRAW);
    for (size_t step = 0; step < sizeof(groups) / sizeof(groups[0]); ++step) {
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, args, 0, LANES * 4);
        glUniform1ui(1, 0);
        glUniform1ui(4, groups[step]);
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, out, 0, WORDS * 4);
        const GLuint factor = 37u + (GLuint)step;
        const GLuint bias = 0xfffffffeu - (GLuint)step;
        glUniform1ui(1, factor);
        glUniform1ui(4, bias);
        glDispatchComputeIndirect(step == 0 ? 12 : 124);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        glFinish();
        CHECK_GL();
        for (GLuint i = 0; i < groups[step] * LANES; ++i)
            expected[i] = i * factor + bias;
        const void *mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                              sizeof(expected), GL_MAP_READ_BIT);
        TEST(mapped);
        const bool ok = !memcmp(mapped, expected, sizeof(expected));
        TEST(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE);
        if (!ok)
            fprintf(stderr, "generated command mismatch at step %zu (groups=%u)\n",
                    step, groups[step]);
        TEST(ok);
    }
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, args);
    const GLuint *data = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizeof(initial), GL_MAP_READ_BIT);
    TEST(data);
    bool ok = true;
    for (size_t i = 0; i < LANES + 3; ++i)
        ok &= data[i] == (i < LANES ? 2u : initial[i]);
    TEST(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE);
    TEST(ok);
    CHECK_GL();
    puts("  generated indirect groups=1/5/0/2, mixed arguments and preserved suffix verified");
    return true;
}

/* Same-lane writes are disjoint except for the shared counter. No test
 * assumes an ordering of invocations within or across workgroups. */
static const char cs_atomic[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(std430,binding=2) buffer Output { uint value[]; } dst;\n"
    "layout(location=4) uniform highp uint step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x+1u]=atomicAdd(dst.value[0],step);}\n";
static const char cs_atomic_cas[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(std430,binding=2) buffer Output { uint value[]; } dst;\n"
    "layout(location=4) uniform highp uint step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x+1u]=atomicCompSwap(dst.value[0],123u,step);}\n";
static const char cs_atomic_discard[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(std430,binding=2) buffer Output { uint value[]; } dst;\n"
    "void main(){atomicAdd(dst.value[0],13u);}\n";

enum operation { ADD, UMAX, UMIN, AND, OR, XOR, EXCHANGE, CAS, DISCARD, PROGRAMS };
static const char *const names[PROGRAMS] = {
    "atomicAdd", "atomicMax", "atomicMin", "atomicAnd", "atomicOr", "atomicXor",
    "atomicExchange", "atomicCompSwap", "discard"
};

static bool atomic_program(GLuint p, enum operation op, bool es31, bool reference)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    TEST(p && shader);
    char variant[sizeof(cs_atomic) + 32];
    const char *body = op == DISCARD ? cs_atomic_discard : op == CAS ? cs_atomic_cas : cs_atomic;
    if (op > ADD && op < CAS) {
        const char *at = strstr(cs_atomic, "atomicAdd");
        TEST(at);
        int n = snprintf(variant, sizeof(variant), "%.*s%s%s", (int)(at - cs_atomic),
                         cs_atomic, names[op], at + strlen("atomicAdd"));
        TEST(n > 0 && (size_t)n < sizeof(variant));
        body = variant;
    }
    const GLchar *parts[] = {es31 ? "#version 310 es\n" : "#version 320 es\n", body};
    glShaderSource(shader, 2, parts, NULL);
    bool ok = compile_stage(p, shader, names[op]);
    glDeleteShader(shader);
    TEST(ok);
    const struct test_case test = {
        "Output", "Output.value[0]", 2, 7, GL_UNSIGNED_INT, op != DISCARD, op == DISCARD
    };
    TEST(reflect(p, &test, reference));
    if (op == DISCARD) {
        TEST(glGetUniformLocation(p, "step") == -1);
    } else {
        GLint location;
        TEST(uniform(p, "step", 4, GL_UNSIGNED_INT, &location));
    }
    CHECK_GL();
    return true;
}

enum { PREFIX = 16, SUFFIX = 17, LANES = 7, TICKETS = 9 * LANES,
       OUT_WORDS = PREFIX + 1 + TICKETS + SUFFIX, PRODUCED = 32,
       CMD_WORDS = PREFIX + PRODUCED + 2 + SUFFIX };

static GLuint advance(enum operation op, GLuint v, GLuint x)
{
    switch (op) {
    case ADD: return v + x;
    case UMAX: return v > x ? v : x;
    case UMIN: return v < x ? v : x;
    case AND: return v & x;
    case OR: return v | x;
    case XOR: return v ^ x;
    case EXCHANGE: return x;
    case CAS: return v == 123 ? x : v;
    case DISCARD: return v + 13;
    default: abort();
    }
}

static int ascending(const void *aa, const void *bb)
{
    const GLuint a = *(const GLuint *)aa, b = *(const GLuint *)bb;
    return (a > b) - (a < b);
}

/* Compare the old values as a multiset, including duplicate results of
 * idempotent operations. Keep the observed order for future suffix checks. */
static bool check_tickets(GLuint expected[OUT_WORDS], GLuint old[TICKETS],
                          GLuint n, enum operation op)
{
    GLuint data[OUT_WORDS], observed[TICKETS];
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    const void *mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizeof(data), GL_MAP_READ_BIT);
    TEST(mapped);
    memcpy(data, mapped, sizeof(data));
    TEST(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE);
    CHECK_GL();
    memcpy(observed, &data[PREFIX + 1], 4 * n);
    qsort(observed, n, sizeof(GLuint), ascending);
    qsort(old, n, sizeof(GLuint), ascending);
    for (GLuint i = 0; i < n; ++i) {
        if (observed[i] != old[i]) {
            fprintf(stderr, "%s sorted old[%u] got %08x expected %08x\n",
                    names[op], i, observed[i], old[i]);
            return false;
        }
    }
    memcpy(&expected[PREFIX + 1], &data[PREFIX + 1], 4 * n);
    for (GLuint i = 0; i < OUT_WORDS; ++i) {
        if (data[i] != expected[i]) {
            fprintf(stderr, "%s output[%u] got %08x expected %08x\n", names[op], i, data[i], expected[i]);
            return false;
        }
    }
    return true;
}

static bool atomics(GLuint producer, GLuint out, GLuint args, bool es31, bool reference)
{
    GLuint programs[PROGRAMS] = {0}, expected[OUT_WORDS], cmd[CMD_WORDS];
    GLint align = 0;
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &align);
    TEST(align > 0 && (4 * PREFIX) % align == 0);
    for (int i = 0; i < PROGRAMS; ++i) {
        programs[i] = glCreateProgram();
        TEST(atomic_program(programs[i], (enum operation)i, es31, reference));
    }
    for (GLuint i = 0; i < OUT_WORDS; ++i)
        expected[i] = 0xc05a0000u ^ i;
    expected[PREFIX] = UINT32_MAX - 28u;
    for (GLuint i = 0; i < CMD_WORDS; ++i)
        cmd[i] = 0x59b30000u ^ i;
    /* A stale CPU value would launch one group instead of zero. */
    for (GLuint i = PREFIX; i < PREFIX + PRODUCED + 2; ++i)
        cmd[i] = 1;
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, args);
    glBufferData(GL_DISPATCH_INDIRECT_BUFFER, sizeof(cmd), cmd, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(expected), expected, GL_DYNAMIC_DRAW);
    CHECK_GL();

    const struct {
        enum operation op;
        GLuint groups, value;
        bool indirect;
    } steps[] = {
        {ADD, 9, 3, false}, {ADD, 0, 17, true},
        {DISCARD, 3, 13, false}, {ADD, 5, 5, true}, {ADD, 2, 7, true}, {ADD, 1, 1, true},
        {UMAX, 3, 0x80000011u, false}, {UMIN, 3, 123, false},
        {AND, 3, 0x70, false}, {OR, 3, 0x80000003u, false},
        {XOR, 3, 0xaaaa5555u, false}, {EXCHANGE, 3, 123, false},
        {CAS, 3, 245, false}, {CAS, 3, 246, false}
    };
    GLuint returns = 0, dropped = 0, indirect = 0;
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); ++i) {
        const enum operation op = steps[i].op;
        const GLuint x = steps[i].value, groups = steps[i].groups;
        if (steps[i].indirect) {
            /* For X=1 consume an interior triple of GPU words. Otherwise
             * the last GPU word supplies X, the next two CPU words Y/Z. */
            glUseProgram(producer);
            glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, args, PREFIX * 4, PRODUCED * 4);
            glUniform1ui(1, 0);
            glUniform1ui(4, groups);
            glDispatchCompute(1, 1, 1);
            glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
            CHECK_GL();
            ++indirect;
        }
        glUseProgram(programs[op]);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, out, PREFIX * 4, (1 + TICKETS) * 4);
        if (op != DISCARD) {
            GLuint got = 0;
            glUniform1ui(4, x);
            glGetUniformuiv(programs[op], 4, &got);
            TEST(got == x);
        }
        if (steps[i].indirect)
            glDispatchComputeIndirect(4 * (PREFIX + (groups == 1 ? 3 : PRODUCED - 1)));
        else
            glDispatchCompute(groups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
        CHECK_GL();
        GLuint old[TICKETS];
        const GLuint n = groups * LANES;
        TEST(n <= TICKETS);
        for (GLuint j = 0; j < n; ++j) {
            old[j] = expected[PREFIX];
            expected[PREFIX] = advance(op, old[j], x);
        }
        if (op == DISCARD) {
            /* The next atomic must see this update without any host read. */
            dropped += n;
            continue;
        }
        TEST(check_tickets(expected, old, n, op));
        returns += n;
        if (steps[i].indirect) {
            for (GLuint j = PREFIX; j < PREFIX + PRODUCED; ++j)
                cmd[j] = groups;
            const void *data = glMapBufferRange(GL_DISPATCH_INDIRECT_BUFFER, 0,
                                                sizeof(cmd), GL_MAP_READ_BIT);
            TEST(data);
            bool ok = !memcmp(data, cmd, sizeof(cmd));
            TEST(glUnmapBuffer(GL_DISPATCH_INDIRECT_BUFFER) == GL_TRUE && ok);
        }
        CHECK_GL();
    }
    TEST(returns == 287 && dropped == 21 && indirect == 4 && expected[PREFIX] == 245);
    glUseProgram(0);
    for (int i = 0; i < PROGRAMS; ++i)
        glDeleteProgram(programs[i]);
    CHECK_GL();
    printf("atomics glsl=%u local=7 binding=2 offset=64 ops=8 returned=%u discarded=%u "
           "indirect=0/5/2/1 wraps=1 cas=245 guards=16+17 args=matched\n",
           es31 ? 310u : 320u, returns, dropped);
    return true;
}

static bool exercise(enum workload work, const char *path, bool es31, bool reference)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    GLuint program = glCreateProgram();
    GLuint buffers[2] = {0};
    glGenBuffers(2, buffers);
    bool passed = shader && program && buffers[0] && buffers[1] &&
        compile_source(program, shader, path) && reflect(program, &cases[work], reference) &&
        dispatch(program, work, buffers[0], buffers[1], false) &&
        dispatch(program, work, buffers[0], buffers[1], true) &&
        (work != GAIN || (generated_commands(buffers[0], buffers[1]) &&
                          atomics(program, buffers[0], buffers[1], es31, reference)));
    glUseProgram(0);
    glDeleteBuffers(2, buffers);
    glDeleteProgram(program);
    glDeleteShader(shader);
    CHECK_GL();
    return passed;
}

static bool reference_env(void)
{
    /* Select the software stack before making any EGL or GL call. */
    return !setenv("__EGL_VENDOR_LIBRARY_FILENAMES", MESA_JSON, 1) &&
           !setenv("LIBGL_ALWAYS_SOFTWARE", "1", 1) &&
           !setenv("GALLIUM_DRIVER", "llvmpipe", 1) &&
           !setenv("MESA_LOADER_DRIVER_OVERRIDE", "swrast", 1) &&
           !setenv("EGL_PLATFORM", "surfaceless", 1) &&
           !unsetenv("G31_DIAGNOSTIC") && !unsetenv("DRI_PRIME") &&
           !unsetenv("LIBGL_DRIVERS_PATH");
}

static int render_node(const char *path)
{
    const char *enable = getenv("G31_DIAGNOSTIC");
    if (!enable || strcmp(enable, "1"))
        return -1;
    for (unsigned i = 128; i < 192; ++i) {
        char node[32];
        snprintf(node, sizeof(node), "/dev/dri/renderD%u", i);
        if (strcmp(node, path))
            continue;
        int fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NOCTTY);
        struct stat st;
        if (fd < 0)
            return -1;
        if (fstat(fd, &st) == 0 && S_ISCHR(st.st_mode) &&
            major(st.st_rdev) == 226 && minor(st.st_rdev) == i)
            return fd;
        close(fd);
        break;
    }
    return -1;
}

int main(int argc, char **argv)
{
    bool es31 = argc == 5 && !strcmp(argv[1], "--es31-reference");
    bool reference = es31 || (argc == 5 && !strcmp(argv[1], "--reference"));
    bool board = argc == 6 && !strcmp(argv[1], "--board");
    if (!reference && !board) {
        fprintf(stderr, "Usage: %s (--reference | --es31-reference | --board /dev/dri/renderDNNN) "
                "indexed-es.comp indexed-fma-es.comp indexed-local-es.comp\n", argv[0]);
        return 2;
    }
    int fd = -1, result = 2;
    struct gbm_device *gbm = NULL;
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    if (reference) {
        if (!reference_env() || setenv("MESA_GLES_VERSION_OVERRIDE", es31 ? "3.1" : "3.2", 1))
            return 2;
        display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
    } else {
        const char *json = getenv("__EGL_VENDOR_LIBRARY_FILENAMES");
        if (!json || strchr(json, ':') || !strrchr(json, '/') ||
            strcmp(strrchr(json, '/') + 1, "50_g31.json")) {
            fputs("Select only the packaged 50_g31.json for board diagnostics\n", stderr);
            return 2;
        }
        fd = render_node(argv[2]);
        if (fd < 0) {
            fputs("Board mode requires G31_DIAGNOSTIC=1 and an explicit render node\n", stderr);
            return 2;
        }
        gbm = gbm_create_device(fd);
        const char *backend = gbm ? gbm_device_get_backend_name(gbm) : NULL;
        if (!backend || strcmp(backend, "g31"))
            goto done;
        display = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    }
    if (display == EGL_NO_DISPLAY || !eglInitialize(display, NULL, NULL))
        goto done;
    const char *vendor = eglQueryString(display, EGL_VENDOR);
    if (!vendor || strcmp(vendor, reference ? "Mesa Project" : "G31")) {
        fprintf(stderr, "Unexpected EGL vendor %s\n", vendor ? vendor : "(null)");
        goto done;
    }
    const EGLint config_attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    EGLConfig config = NULL;
    EGLint n = 0;
    if (!eglBindAPI(EGL_OPENGL_ES_API) ||
        !eglChooseConfig(display, config_attrs, &config, 1, &n) || n != 1)
        goto done;
    const EGLint size[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
    const EGLint version[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, es31 ? 1 : 2, EGL_NONE};
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, version);
    if (ctx == EGL_NO_CONTEXT || surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(display, surface, surface, ctx))
        goto done;
    if (reference) {
        GLint major = 0, minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        if (glGetError() != GL_NO_ERROR || major != 3 || minor != (es31 ? 1 : 2))
            goto done;
    }
    const char *renderer = (const char *)glGetString(GL_RENDERER);
    const char *gl_vendor = (const char *)glGetString(GL_VENDOR);
    if (!renderer || !gl_vendor ||
        (reference && (strncmp(renderer, "llvmpipe (", 10) ||
                       (strcmp(gl_vendor, "Mesa/X.org") && strcmp(gl_vendor, "Mesa")))) ||
        (board && (strcmp(renderer, "Mali-G31 (Gizlet G31)") || strcmp(gl_vendor, "Gizlet")))) {
        fprintf(stderr, "Unexpected GL vendor %s / renderer %s\n", gl_vendor ? gl_vendor : "(null)",
                renderer ? renderer : "(null)");
        goto done;
    }
    printf("%s EGL=%s GL=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           vendor, gl_vendor, renderer);
    result = 0;
    for (int i = 0; i < WORKLOADS; ++i) {
        if (es31 && i == FLOAT_FMA)
            continue;
        if (!exercise((enum workload)i, argv[argc - WORKLOADS + i], es31, reference)) {
            result = 1;
            break;
        }
    }

done:
    if (result == 2)
        fprintf(stderr, "Required EGL/GL provider unavailable (EGL 0x%04x)\n", eglGetError());
    if (display != EGL_NO_DISPLAY) {
        bool cleaned = true;
        if (ctx != EGL_NO_CONTEXT) {
            if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT))
                cleaned = false;
            if (!eglDestroyContext(display, ctx))
                cleaned = false;
        }
        if (surface != EGL_NO_SURFACE && !eglDestroySurface(display, surface))
            cleaned = false;
        if (!eglTerminate(display))
            cleaned = false;
        if (!cleaned && !result) {
            fputs("EGL cleanup failed\n", stderr);
            result = 1;
        }
    }
    if (gbm)
        gbm_device_destroy(gbm);
    if (fd >= 0)
        close(fd);
    if (!result)
        puts(reference ? "llvmpipe compute reference passed" : "G31 diagnostic compute readback passed");
    return result;
}
