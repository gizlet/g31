/* EGL + GLES 3.2 application test. Reference results describe only Mesa's
 * software renderer. The G31 route requires a caller-selected render node.
 * Both routes take indexed-es, indexed-fma-es and indexed-local-es sources
 * in that order. Link with -lEGL -lGLESv2 -lgbm. Use --reference on CI.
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
};
static const struct test_case cases[WORKLOADS] = {
    {"Output", "Output.value[0]", 2, 32, GL_UNSIGNED_INT, 2},
    {"Results", "pixels[0]", 1, 64, GL_FLOAT, 3},
    {"Tiles", "cells[0]", 0, 7, GL_UNSIGNED_INT, 0},
};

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
     * both stage flags as zero for an active member without an instance.
     * The board path requires the 4-byte std430 element and both flags. */
    TEST(b[1] == 4 || (reference && b[1] == 16));
    TEST(b[4] == 1 || (reference && test != &cases[GAIN] && b[4] == 0));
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

static bool exercise(enum workload work, const char *path, bool reference)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    GLuint program = glCreateProgram();
    GLuint buffers[2] = {0};
    glGenBuffers(2, buffers);
    bool passed = shader && program && buffers[0] && buffers[1] &&
        compile_source(program, shader, path) && reflect(program, &cases[work], reference) &&
        dispatch(program, work, buffers[0], buffers[1], false) &&
        dispatch(program, work, buffers[0], buffers[1], true) &&
        (work != GAIN || generated_commands(buffers[0], buffers[1]));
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
    bool reference = argc == 5 && !strcmp(argv[1], "--reference");
    bool board = argc == 6 && !strcmp(argv[1], "--board");
    if (!reference && !board) {
        fprintf(stderr, "Usage: %s (--reference | --board /dev/dri/renderDNNN) "
                "indexed-es.comp indexed-fma-es.comp indexed-local-es.comp\n", argv[0]);
        return 2;
    }
    int fd = -1, result = 2;
    struct gbm_device *gbm = NULL;
    EGLDisplay display = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    if (reference) {
        if (!reference_env())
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
    const EGLint version[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, version);
    if (ctx == EGL_NO_CONTEXT || surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(display, surface, surface, ctx))
        goto done;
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
        if (!exercise((enum workload)i, argv[argc - WORKLOADS + i], reference)) {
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
