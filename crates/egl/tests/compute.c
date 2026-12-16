/* EGL + GLES 3.1/3.2 application test. Reference results describe only Mesa's
 * software renderer. The G31 route requires a caller-selected render node.
 * Both routes take indexed-es, indexed-fma-es and indexed-local-es sources
 * in that order. Link with -lEGL -lGLESv2 -lgbm. Use --reference on CI.
 * --es31-reference selects the ES 3.1 subset, without fma or image atomics.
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
static bool check_stream(GLuint *expected, GLuint old[TICKETS], GLuint n,
                         GLuint first, const char *label)
{
    GLuint data[OUT_WORDS], observed[TICKETS];
    const GLuint words = first + TICKETS + SUFFIX;
    TEST(words <= OUT_WORDS && n <= TICKETS);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    const void *mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 4 * words, GL_MAP_READ_BIT);
    TEST(mapped);
    memcpy(data, mapped, 4 * words);
    TEST(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE);
    CHECK_GL();
    memcpy(observed, &data[first], 4 * n);
    qsort(observed, n, sizeof(GLuint), ascending);
    qsort(old, n, sizeof(GLuint), ascending);
    for (GLuint i = 0; i < n; ++i) {
        if (observed[i] != old[i]) {
            fprintf(stderr, "%s sorted old[%u] got %08x expected %08x\n",
                    label, i, observed[i], old[i]);
            return false;
        }
    }
    memcpy(&expected[first], &data[first], 4 * n);
    for (GLuint i = 0; i < words; ++i) {
        if (data[i] != expected[i]) {
            fprintf(stderr, "%s output[%u] got %08x expected %08x\n", label, i, data[i], expected[i]);
            return false;
        }
    }
    return true;
}

static const struct {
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

static void init_args(GLuint args, GLuint cmd[CMD_WORDS])
{
    for (GLuint i = 0; i < CMD_WORDS; ++i)
        cmd[i] = 0x59b30000u ^ i;
    /* A stale CPU value would launch one group instead of zero. */
    for (GLuint i = PREFIX; i < PREFIX + PRODUCED + 2; ++i)
        cmd[i] = 1;
    glBindBuffer(GL_DISPATCH_INDIRECT_BUFFER, args);
    glBufferData(GL_DISPATCH_INDIRECT_BUFFER, 4 * CMD_WORDS, cmd, GL_DYNAMIC_DRAW);
}

static bool produce_args(GLuint producer, GLuint args, GLuint groups)
{
    /* For X=1 consume an interior triple of GPU words. Otherwise
     * the last GPU word supplies X, the next two CPU words Y/Z. */
    glUseProgram(producer);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, args, PREFIX * 4, PRODUCED * 4);
    glUniform1ui(1, 0);
    glUniform1ui(4, groups);
    glDispatchCompute(1, 1, 1);
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    CHECK_GL();
    return true;
}

static GLintptr command_offset(GLuint groups)
{
    return 4 * (PREFIX + (groups == 1 ? 3 : PRODUCED - 1));
}

static bool check_args(GLuint cmd[CMD_WORDS], GLuint groups)
{
    for (GLuint j = PREFIX; j < PREFIX + PRODUCED; ++j)
        cmd[j] = groups;
    const void *data = glMapBufferRange(GL_DISPATCH_INDIRECT_BUFFER, 0,
                                        4 * CMD_WORDS, GL_MAP_READ_BIT);
    TEST(data);
    bool ok = !memcmp(data, cmd, 4 * CMD_WORDS);
    TEST(glUnmapBuffer(GL_DISPATCH_INDIRECT_BUFFER) == GL_TRUE && ok);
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
    init_args(args, cmd);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(expected), expected, GL_DYNAMIC_DRAW);
    CHECK_GL();

    GLuint returns = 0, dropped = 0, indirect = 0;
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); ++i) {
        const enum operation op = steps[i].op;
        const GLuint x = steps[i].value, groups = steps[i].groups;
        if (steps[i].indirect) {
            TEST(produce_args(producer, args, groups));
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
            glDispatchComputeIndirect(command_offset(groups));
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
        TEST(check_stream(expected, old, n, PREFIX + 1, names[op]));
        returns += n;
        if (steps[i].indirect) {
            TEST(check_args(cmd, groups));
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

/* ES 3.2 core only. Keep the same wire format for both immutable storage
 * formats and use a separate SSBO for the original value of each operation. */
static const char cs_word[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(r32ui,binding=3) uniform highp uimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { uint value[]; } dst;\n"
    "layout(location=4) uniform highp uint step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicAdd(img,ivec2(2,1),step);}\n";
static const char cs_word_cas[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(r32ui,binding=3) uniform highp uimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { uint value[]; } dst;\n"
    "layout(location=4) uniform highp uint step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicCompSwap(img,ivec2(2,1),123u,step);}\n";
static const char cs_word_discard[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(r32ui,binding=3) uniform highp uimage2D img;\n"
    "void main(){imageAtomicAdd(img,ivec2(2,1),13u);}\n";
static const char cs_word_query[] =
    "precision highp int;\n"
    "layout(local_size_x=1) in;\n"
    "layout(r32ui,binding=3) uniform highp uimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { uint value[]; } dst;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicAdd(img,ivec2(2,1),0u);}\n";
static const char cs_word_load[] =
    "precision highp int;\n"
    "layout(local_size_x=1) in;\n"
    "layout(r32ui,binding=3) readonly uniform highp uimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { uint value[]; } dst;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageLoad(img,ivec2(2,1)).r;}\n";

enum { QUERY = PROGRAMS, LOAD, WORD_PROGRAMS, WIDTH = 13, HEIGHT = 7,
       LEVELS = 3, MIP = 1, IMAGE = 3, X = 2, Y = 1, STREAM_WORDS = OUT_WORDS - 1 };
struct word_state {
    bool rgba, signed_image;
    GLuint tex, fbo, out, args, producer;
    GLuint programs[WORD_PROGRAMS], expected[STREAM_WORDS], cmd[CMD_WORDS];
    GLuint levels[LEVELS][WIDTH * HEIGHT];
    unsigned pixels, guards, returned, discarded, queries, invalid;
};

static bool image_uniform(GLuint p, GLint type)
{
    GLint unit = -1;
    GLint location = glGetUniformLocation(p, "img");
    TEST(location >= 0 && glGetProgramResourceLocation(p, GL_UNIFORM, "img") == location);
    GLuint index = 0;
    TEST(resource(p, GL_UNIFORM, "img", &index));
    const GLenum props[] = {GL_TYPE, GL_ARRAY_SIZE, GL_LOCATION, GL_REFERENCED_BY_COMPUTE_SHADER};
    GLint info[4] = {0};
    GLsizei n = 0;
    glGetProgramResourceiv(p, GL_UNIFORM, index, 4, props, 4, &n, info);
    TEST(n == 4 && info[0] == type && info[1] == 1);
    TEST(info[2] == location && info[3] == 1);
    glGetUniformiv(p, location, &unit);
    CHECK_GL();
    TEST(unit == IMAGE);
    glUniform1i(location, 0);
    TEST(glGetError() == GL_INVALID_OPERATION);
    glGetUniformiv(p, location, &unit);
    TEST(unit == IMAGE);
    CHECK_GL();
    return true;
}

static bool word_program(GLuint p, unsigned op)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    TEST(p && shader);
    char variant[sizeof(cs_word) + 32];
    const char *body = op == LOAD ? cs_word_load : op == QUERY ? cs_word_query :
                       op == DISCARD ? cs_word_discard : op == CAS ? cs_word_cas : cs_word;
    if (op > ADD && op < CAS) {
        const char *at = strstr(cs_word, "imageAtomicAdd");
        TEST(at);
        int n = snprintf(variant, sizeof(variant), "%.*simageAtomic%s%s", (int)(at - cs_word),
                         cs_word, names[op] + strlen("atomic"), at + strlen("imageAtomicAdd"));
        TEST(n > 0 && (size_t)n < sizeof(variant));
        body = variant;
    }
    const GLchar *parts[] = {"#version 320 es\n", body};
    glShaderSource(shader, 2, parts, NULL);
    bool ok = compile_stage(p, shader, "image atomic");
    glDeleteShader(shader);
    TEST(ok);

    GLint grid[3] = {0}, uniforms = -1, blocks = -1;
    glGetProgramiv(p, GL_COMPUTE_WORK_GROUP_SIZE, grid);
    glGetProgramInterfaceiv(p, GL_UNIFORM, GL_ACTIVE_RESOURCES, &uniforms);
    glGetProgramInterfaceiv(p, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES, &blocks);
    TEST(grid[0] == (op < QUERY ? LANES : 1) && grid[1] == 1 && grid[2] == 1);
    TEST(uniforms == (op < DISCARD ? 2 : 1) && blocks == (op != DISCARD));
    TEST(glGetUniformLocation(p, "step") == (op < DISCARD ? 4 : -1));
    return image_uniform(p, GL_UNSIGNED_INT_IMAGE_2D);
}

static bool word_levels(struct word_state *s)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->fbo);
    for (int m = 0; m < LEVELS; ++m) {
        const int w = WIDTH >> m, h = HEIGHT >> m;
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->tex, m);
        TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
        GLuint data[WIDTH * HEIGHT][4] = {0};
        if (s->rgba) {
            GLubyte bytes[WIDTH * HEIGHT][4] = {0};
            glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, bytes);
            for (int i = 0; i < w * h; ++i) {
                for (int j = 0; j < 4; ++j)
                    data[i][0] |= (GLuint)bytes[i][j] << (8 * j);
                data[i][3] = 1;
            }
        } else {
            glReadPixels(0, 0, w, h, GL_RGBA_INTEGER,
                         s->signed_image ? GL_INT : GL_UNSIGNED_INT, data);
        }
        CHECK_GL();
        for (int i = 0; i < w * h; ++i) {
            if (data[i][0] != s->levels[m][i] || data[i][1] || data[i][2] || data[i][3] != 1) {
                fprintf(stderr, "word storage=%s mip=%d pixel=%d got %08x/%x/%x/%x expected %08x/0/0/1\n",
                        s->rgba ? "RGBA8" : s->signed_image ? "R32I" : "R32UI", m, i,
                        data[i][0], data[i][1], data[i][2],
                        data[i][3], s->levels[m][i]);
                return false;
            }
            ++s->pixels;
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    CHECK_GL();
    return true;
}

static bool word_storage(struct word_state *s, GLuint initial)
{
    glGenTextures(1, &s->tex);
    glGenFramebuffers(1, &s->fbo);
    TEST(s->tex && s->fbo);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    GLenum format = s->rgba ? GL_RGBA8 : s->signed_image ? GL_R32I : GL_R32UI;
    glTexStorage2D(GL_TEXTURE_2D, LEVELS, format, WIDTH, HEIGHT);
    GLint compatibility = 0;
    glGetTexParameteriv(GL_TEXTURE_2D, GL_IMAGE_FORMAT_COMPATIBILITY_TYPE, &compatibility);
    TEST(compatibility == GL_IMAGE_FORMAT_COMPATIBILITY_BY_SIZE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    for (int m = 0; m < LEVELS; ++m) {
        const int w = WIDTH >> m, h = HEIGHT >> m;
        for (int i = 0; i < w * h; ++i)
            s->levels[m][i] = 0xa5a50000u ^ (GLuint)(m << 12) ^ (GLuint)i;
        if (m == MIP)
            s->levels[m][Y * w + X] = initial;
        if (s->rgba) {
            GLubyte bytes[WIDTH * HEIGHT][4];
            for (int i = 0; i < w * h; ++i)
                for (int j = 0; j < 4; ++j)
                    bytes[i][j] = (GLubyte)(s->levels[m][i] >> (8 * j));
            glTexSubImage2D(GL_TEXTURE_2D, m, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, bytes);
        } else {
            glTexSubImage2D(GL_TEXTURE_2D, m, 0, 0, w, h, GL_RED_INTEGER,
                            s->signed_image ? GL_INT : GL_UNSIGNED_INT, s->levels[m]);
        }
    }
    init_args(s->args, s->cmd);
    for (unsigned i = 0; i < STREAM_WORDS; ++i)
        s->expected[i] = 0xc05a0000u ^ i;
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->out);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(s->expected), s->expected, GL_DYNAMIC_DRAW);
    CHECK_GL();
    return word_levels(s);
}

static bool word_prepare(struct word_state *s)
{
    for (unsigned i = 0; i < WORD_PROGRAMS; ++i) {
        s->programs[i] = glCreateProgram();
        TEST(word_program(s->programs[i], i));
    }
    return word_storage(s, UINT32_MAX - 28u);
}

static bool word_step(struct word_state *s, unsigned op, GLuint groups, GLuint operand,
                      bool indirect, int level)
{
    const bool valid = level == MIP;
    const GLuint texture = level < 0 ? 0 : s->tex;
    const GLint mip = level < 0 ? 0 : level;
    const GLuint n = groups * (op < QUERY ? LANES : 1);
    TEST(n <= TICKETS);
    if (indirect)
        TEST(produce_args(s->producer, s->args, groups));
    glUseProgram(s->programs[op]);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, s->out, PREFIX * 4, TICKETS * 4);
    if (!valid || op >= QUERY) {
        /* Poison the stream before each query. Adjacent successful reads
         * can return the same word, and all invalid reads return zero. */
        for (GLuint i = 0; i < n; ++i)
            s->expected[PREFIX + i] = 0xdead0000u + i;
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, PREFIX * 4, n * 4, s->expected + PREFIX);
    }
    glBindImageTexture(IMAGE, texture, mip, GL_FALSE, 0,
                       op == LOAD ? GL_READ_ONLY : GL_READ_WRITE, GL_R32UI);
    GLint name = -1, bound = -1, format = 0;
    glGetIntegeri_v(GL_IMAGE_BINDING_NAME, IMAGE, &name);
    glGetIntegeri_v(GL_IMAGE_BINDING_LEVEL, IMAGE, &bound);
    glGetIntegeri_v(GL_IMAGE_BINDING_FORMAT, IMAGE, &format);
    TEST((GLuint)name == texture && bound == mip && format == GL_R32UI);
    if (op < DISCARD)
        glUniform1ui(4, operand);
    if (indirect)
        glDispatchComputeIndirect(command_offset(groups));
    else
        glDispatchCompute(groups, 1, 1);
    /* Rebinding must not redirect writes that are still in flight. */
    glBindImageTexture(IMAGE, s->tex, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT |
                    GL_FRAMEBUFFER_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
    CHECK_GL();
    GLuint *value = &s->levels[MIP][Y * (WIDTH >> MIP) + X], old[TICKETS];
    for (GLuint i = 0; i < n; ++i) {
        old[i] = valid ? *value : 0;
        if (valid && op < QUERY)
            *value = advance((enum operation)op, *value, operand);
    }
    if (op == DISCARD) {
        s->discarded += n;
        return true;
    }
    TEST(check_stream(s->expected, old, n, PREFIX, op < QUERY ? names[op] : "image query"));
    if (indirect)
        TEST(check_args(s->cmd, groups));
    s->guards += STREAM_WORDS - n;
    if (!valid)
        ++s->invalid;
    else if (op >= QUERY)
        s->queries += n;
    else
        s->returned += n;
    return word_levels(s);
}

static bool word_images(GLuint producer, GLuint out, GLuint args, bool rgba)
{
    struct word_state s = {.rgba = rgba, .out = out, .args = args, .producer = producer};
    TEST(word_prepare(&s));
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); ++i) {
        TEST(word_step(&s, steps[i].op, steps[i].groups, steps[i].value, steps[i].indirect, MIP));
        if (steps[i].op == DISCARD)
            TEST(word_step(&s, QUERY, 1, 0, false, MIP));
    }
    TEST(word_step(&s, QUERY, 1, 0, false, MIP));
    TEST(word_step(&s, LOAD, 1, 0, false, MIP));
    /* Absent binding, absent level and an existing 3x1 level with Y outside. */
    const int invalid[] = {-1, LEVELS, LEVELS - 1};
    for (unsigned i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
        TEST(word_step(&s, LOAD, 1, 0, false, invalid[i]));
        TEST(word_step(&s, ADD, 1, 3, false, invalid[i]));
    }
    TEST(s.returned == 287 && s.discarded == 21 && s.queries == 3 && s.invalid == 6);
    TEST(s.pixels == 2576 && s.guards == 1798 && s.levels[MIP][Y * (WIDTH >> MIP) + X] == 245);
    glUseProgram(0);
    glBindImageTexture(IMAGE, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32UI);
    for (unsigned i = 0; i < WORD_PROGRAMS; ++i)
        glDeleteProgram(s.programs[i]);
    glDeleteFramebuffers(1, &s.fbo);
    glDeleteTextures(1, &s.tex);
    CHECK_GL();
    printf("image-atomics glsl=320 storage=%s view=R32UI unit=3 mip=1 xy=2,1 ops=8 "
           "returned=%u discarded=%u queries=%u invalid=%u indirect=0/5/2/1 args=matched "
           "guards=%u pixels=%u final=245\n",
           rgba ? "RGBA8" : "R32UI", s.returned, s.discarded, s.queries, s.invalid, s.guards, s.pixels);
    return true;
}

/* Signed int counters use the same one-dimensional command geometry.
 * Keep the old value stream disjoint from the shared counter. */
static const char cs_signed[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(std430,binding=2) buffer Output { int value[]; } dst;\n"
    "layout(location=4) uniform highp int step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x+1u]=atomicAdd(dst.value[0],step);}\n";
static const char cs_signed_cas[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(std430,binding=2) buffer Output { int value[]; } dst;\n"
    "layout(location=4) uniform highp int step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x+1u]=atomicCompSwap(dst.value[0],-7,step);}\n";
static const char cs_signed_discard[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(std430,binding=2) buffer Output { int value[]; } dst;\n"
    "void main(){atomicAdd(dst.value[0],-2);}\n";
static const char cs_signed_query[] =
    "precision highp int;\n"
    "layout(local_size_x=1) in;\n"
    "layout(std430,binding=2) buffer Output { int value[]; } dst;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x+1u]=atomicAdd(dst.value[0],0);}\n";

static const char cs_iword[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(r32i,binding=3) uniform highp iimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { int value[]; } dst;\n"
    "layout(location=4) uniform highp int step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicAdd(img,ivec2(2,1),step);}\n";
static const char cs_iword_cas[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(r32i,binding=3) uniform highp iimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { int value[]; } dst;\n"
    "layout(location=4) uniform highp int step;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageAtomicCompSwap(img,ivec2(2,1),-7,step);}\n";
static const char cs_iword_discard[] =
    "precision highp int;\n"
    "layout(local_size_x=7) in;\n"
    "layout(r32i,binding=3) uniform highp iimage2D img;\n"
    "void main(){imageAtomicAdd(img,ivec2(2,1),-2);}\n";
static const char cs_iword_load[] =
    "precision highp int;\n"
    "layout(local_size_x=1) in;\n"
    "layout(r32i,binding=3) readonly uniform highp iimage2D img;\n"
    "layout(std430,binding=2) buffer Stream { int value[]; } dst;\n"
    "void main(){dst.value[gl_GlobalInvocationID.x]=imageLoad(img,ivec2(2,1)).r;}\n";

_Static_assert(sizeof(GLint) == 4, "signed atomic word width");

/* Preserve every bit including INT_MIN. Compute the signed interpretation
 * in a wider type before narrowing an in-range value. */
static int32_t signed_word(uint32_t bits)
{
    return bits <= INT32_MAX ? (int32_t)bits : (int32_t)((int64_t)bits - INT64_C(4294967296));
}

static GLuint signed_result(unsigned op, GLuint bits, int32_t arg)
{
    const int32_t v = signed_word(bits);
    switch (op) {
    case ADD:
    case DISCARD: {
        int64_t sum = (int64_t)v + arg;
        if (sum < INT32_MIN || sum > INT32_MAX)
            abort();
        return (GLuint)sum;
    }
    case UMAX: return (GLuint)(v > arg ? v : arg);
    case UMIN: return (GLuint)(v < arg ? v : arg);
    case AND: return bits & (GLuint)arg;
    case OR: return bits | (GLuint)arg;
    case XOR: return bits ^ (GLuint)arg;
    case EXCHANGE: return (GLuint)arg;
    case CAS: return v == -7 ? (GLuint)arg : bits;
    case QUERY: return bits;
    default: abort();
    }
}

static bool signed_program(GLuint p, unsigned op, bool es31, bool image, bool reference)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    TEST(p && shader && !(image && es31));
    const char *body = image ? cs_iword : cs_signed;
    char variant[sizeof(cs_iword) + 32];
    if (op == QUERY) {
        body = image ? cs_iword_load : cs_signed_query;
    } else if (op == DISCARD) {
        body = image ? cs_iword_discard : cs_signed_discard;
    } else if (op == CAS) {
        body = image ? cs_iword_cas : cs_signed_cas;
    } else if (op != ADD) {
        const char *at = strstr(body, "Add(");
        TEST(at);
        int n = snprintf(variant, sizeof(variant), "%.*s%s%s", (int)(at - body), body,
                         names[op] + strlen("atomic"), at + 3);
        TEST(n > 0 && (size_t)n < sizeof(variant));
        body = variant;
    }
    const GLchar *parts[] = {es31 ? "#version 310 es\n" : "#version 320 es\n", body};
    glShaderSource(shader, 2, parts, NULL);
    bool ok = compile_stage(p, shader, "signed atomic");
    glDeleteShader(shader);
    TEST(ok);

    GLint grid[3] = {0}, uniforms = 0, blocks = 0;
    glGetProgramiv(p, GL_COMPUTE_WORK_GROUP_SIZE, grid);
    glGetProgramInterfaceiv(p, GL_UNIFORM, GL_ACTIVE_RESOURCES, &uniforms);
    glGetProgramInterfaceiv(p, GL_SHADER_STORAGE_BLOCK, GL_ACTIVE_RESOURCES, &blocks);
    TEST(grid[0] == (op == QUERY ? 1 : LANES) && grid[1] == 1 && grid[2] == 1);
    TEST(uniforms == image + (op < DISCARD) && blocks == (!image || op != DISCARD));
    TEST(glGetUniformLocation(p, "step") == (op < DISCARD ? 4 : -1));
    if (image)
        TEST(image_uniform(p, GL_INT_IMAGE_2D));
    if (op < DISCARD) {
        GLuint index;
        TEST(resource(p, GL_UNIFORM, "step", &index));
        const GLenum props[] = {GL_TYPE, GL_LOCATION, GL_REFERENCED_BY_COMPUTE_SHADER};
        GLint info[3] = {0};
        glGetProgramResourceiv(p, GL_UNIFORM, index, 3, props, 3, NULL, info);
        TEST(info[0] == GL_INT && info[1] == 4 && info[2] == 1);
    }
    if (blocks) {
        GLuint index;
        TEST(resource(p, GL_BUFFER_VARIABLE, image ? "Stream.value[0]" : "Output.value[0]", &index));
        const GLenum props[] = {GL_TYPE, GL_ARRAY_STRIDE, GL_OFFSET, GL_REFERENCED_BY_COMPUTE_SHADER};
        GLint info[4] = {0};
        glGetProgramResourceiv(p, GL_BUFFER_VARIABLE, index, 4, props, 4, NULL, info);
        TEST(info[0] == GL_INT && info[1] == 4 && info[2] == 0);
        TEST(info[3] == 1 || (reference && op == DISCARD && info[3] == 0));
    }
    CHECK_GL();
    return true;
}

/* Each addition stays inside int32_t, even for the last invocation.
 * The final non-float-exact value must survive both forms of readback. */
static const struct {
    unsigned op;
    GLuint groups;
    int32_t value;
    bool indirect;
} signed_steps[] = {
    {UMAX, 3, INT32_MAX, false}, {UMIN, 3, INT32_MIN, false}, {ADD, 3, 3, false},
    {DISCARD, 2, -2, false}, {ADD, 1, -1, false}, {AND, 3, INT32_MIN + 15, false},
    {OR, 3, 0x40000000, false}, {XOR, 3, INT32_MAX, false}, {EXCHANGE, 3, -7, false},
    {CAS, 3, INT32_MAX, false}, {CAS, 3, INT32_MIN, false},
    {ADD, 0, -3, true}, {ADD, 5, -3, true},
    {UMAX, 1, -123, false}, {UMIN, 1, -16777217, false}, {QUERY, 1, 0, false}
};

static bool signed_atomics(GLuint producer, GLuint out, GLuint args, bool es31,
                           bool reference, GLenum storage)
{
    const bool image = storage != 0;
    struct word_state s = {.rgba = storage == GL_RGBA8, .signed_image = image, .out = out, .args = args};
    GLuint programs[QUERY + 1], buffer[OUT_WORDS], value = (GLuint)INT32_MIN;
    GLuint *expected = image ? s.expected : buffer;
    const GLuint first = image ? PREFIX : PREFIX + 1;
    for (unsigned op = 0; op <= QUERY; ++op) {
        programs[op] = glCreateProgram();
        TEST(signed_program(programs[op], op, es31, image, reference));
    }
    if (image) {
        TEST(word_storage(&s, value));
    } else {
        init_args(args, s.cmd);
        for (GLuint i = 0; i < OUT_WORDS; ++i)
            buffer[i] = 0xc05a0000u ^ i;
        buffer[PREFIX] = value;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, out);
        glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(buffer), buffer, GL_DYNAMIC_DRAW);
    }
    CHECK_GL();
    for (size_t i = 0; i < sizeof(signed_steps) / sizeof(signed_steps[0]); ++i) {
        const unsigned op = signed_steps[i].op;
        const GLuint groups = signed_steps[i].groups;
        const int32_t arg = signed_steps[i].value;
        const bool indirect = signed_steps[i].indirect;
        if (indirect)
            TEST(produce_args(producer, args, groups));
        glUseProgram(programs[op]);
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, out, PREFIX * 4, (TICKETS + !image) * 4);
        if (image)
            glBindImageTexture(IMAGE, s.tex, MIP, GL_FALSE, 0,
                               op == QUERY ? GL_READ_ONLY : GL_READ_WRITE, GL_R32I);
        if (op < DISCARD) {
            GLint got = 0;
            glUniform1i(4, arg);
            glGetUniformiv(programs[op], 4, &got);
            TEST(got == arg);
        }
        if (op == QUERY) {
            expected[first] = 0x13579bdfu;
            glBufferSubData(GL_SHADER_STORAGE_BUFFER, first * 4, 4, expected + first);
        }
        if (indirect)
            glDispatchComputeIndirect(command_offset(groups));
        else
            glDispatchCompute(groups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_SHADER_IMAGE_ACCESS_BARRIER_BIT |
                        GL_FRAMEBUFFER_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        CHECK_GL();
        GLuint old[TICKETS];
        const GLuint n = groups * (op == QUERY ? 1 : LANES);
        TEST(n <= TICKETS);
        for (GLuint j = 0; j < n; ++j) {
            old[j] = value;
            value = signed_result(op, value, arg);
        }
        if (op == DISCARD) {
            s.discarded += n;
            continue;
        }
        if (!image)
            expected[PREFIX] = value;
        /* Sorting both streams by raw words tests multiset equality.
         * Only the reference Min and Max compare signed numbers. */
        TEST(check_stream(expected, old, n, first, op == QUERY ? "signed read" : names[op]));
        if (indirect)
            TEST(check_args(s.cmd, groups));
        if (image) {
            s.levels[MIP][Y * (WIDTH >> MIP) + X] = value;
            TEST(word_levels(&s));
        }
        s.guards += STREAM_WORDS - n;
        if (op == QUERY)
            s.queries += n;
        else
            s.returned += n;
    }
    TEST(s.returned == 245 && s.discarded == 14 && s.queries == 1 && s.guards == 1194);
    TEST(signed_word(value) == -16777217 && s.pixels == (image ? 1792u : 0u));
    glUseProgram(0);
    for (unsigned i = 0; i <= QUERY; ++i)
        glDeleteProgram(programs[i]);
    if (image) {
        glBindImageTexture(IMAGE, 0, 0, GL_FALSE, 0, GL_READ_ONLY, GL_R32I);
        glDeleteFramebuffers(1, &s.fbo);
        glDeleteTextures(1, &s.tex);
    }
    CHECK_GL();
    printf("signed-atomics glsl=%u storage=%s counter=%s local=7 offset=64 ops=8 "
           "returned=%u discarded=%u queries=%u indirect=0/5 args=matched guards=%u "
           "pixels=%u final=-16777217\n", es31 ? 310u : 320u,
           image ? (s.rgba ? "RGBA8" : "R32I") : "SSBO", image ? "R32I" : "int",
           s.returned, s.discarded, s.queries, s.guards, s.pixels);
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
    if (passed && work == GAIN && !es31)
        passed = word_images(program, buffers[0], buffers[1], false) &&
                 word_images(program, buffers[0], buffers[1], true);
    if (passed && work == GAIN)
        passed = signed_atomics(program, buffers[0], buffers[1], es31, reference, 0);
    if (passed && work == GAIN && !es31)
        passed = signed_atomics(program, buffers[0], buffers[1], false, reference, GL_R32I) &&
                 signed_atomics(program, buffers[0], buffers[1], false, reference, GL_RGBA8);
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
