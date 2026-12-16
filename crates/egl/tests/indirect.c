/* GLES 3.2 compute-generated draws on a color-only pbuffer. Run
 * --reference on Mesa llvmpipe or explicitly select --board NODE with
 * G31_DIAGNOSTIC=1 and the runtime's single 50_g31.json manifest.
 * Link with -lEGL -lGLESv2 -lgbm. No hardware or conformance claim. */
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

#define CHECK(x) do { if (!(x)) { \
    fprintf(stderr, "line %d failed %s, GL 0x%x\n", __LINE__, #x, glGetError()); \
    return false; } } while (0)
#define GL_OK() do { const GLenum err = glGetError(); if (err != GL_NO_ERROR) { \
    fprintf(stderr, "line %d unexpected GL error 0x%x\n", __LINE__, err); return false; } } while (0)
#define OFFSET(n) ((const void *)(uintptr_t)(n))

enum { SIDE = 16, WORDS = 160, ARRAY_AT = 64, INDEX_AT = 128 };
enum { ACTIVE, ZERO_COUNT, ZERO_INSTANCE };
enum { POSITIONS, INDICES, COMMANDS, BUFFER_COUNT };
enum { RED, GREEN, WHITE, BLUE };
static const GLubyte palette[][4] = {
    {255,0,0,255}, {0,255,0,255}, {255,255,255,255}, {0,0,255,255}
};
static const GLuint guard = 0x65b92e17u;
struct vertex { GLuint guard; GLfloat x, y; };
_Static_assert(sizeof(struct vertex) == 12 && sizeof(GLuint) == 4, "32-bit components");

/* Use the indexed-es.comp dialect. Only the invocation index, unsigned
 * uniforms, multiplication and addition/subtraction feed the one store.
 * At the last invocation top-i forces the reserved field to zero. */
static const char header[] =
    "#version 310 es\n"
    "precision highp int;\n";
static const char lanes4[] = "layout(local_size_x=4) in;\n";
static const char lanes5[] = "layout(local_size_x=5) in;\n";
static const char producer[] =
    "layout(location=0) uniform uint c;\n"
    "layout(location=1) uniform uint m;\n"
    "layout(location=2) uniform uint n;\n"
    "layout(location=3) uniform uint d;\n"
    "layout(location=4) uniform uint top;\n"
    "layout(std430,binding=2) writeonly buffer Output { uint value[]; } dst;\n"
    "void main(){\n"
    " uint i=gl_GlobalInvocationID.x;\n"
    " uint q=c+i*(m+(i-1u)*(n-(i-2u)*d));\n"
    " dst.value[i]=(top-i)*q;\n"
    "}\n";
static const char vertex[] =
    "#version 320 es\n"
    "layout(location=0) in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n";
static const char fragment[] =
    "#version 320 es\n"
    "precision highp float;\n"
    "layout(location=0) out vec4 result;\n";
static const char red[] = "void main(){result=vec4(1.0,0.0,0.0,1.0);}\n";
static const char green[] = "void main(){result=vec4(0.0,1.0,0.0,1.0);}\n";
static const char white[] = "void main(){result=vec4(1.0,1.0,1.0,1.0);}\n";

struct scene {
    bool reference;
    GLuint compute[2], draw[3], vao, bo[BUFFER_COUNT], query[2];
    struct vertex vertices[24];
    GLubyte indices[32];
    size_t index_bytes;
    GLenum type;
    unsigned steps, active, zero_count, zero_instance, primitives, colored;
};

static bool attach(GLuint p, GLenum stage, const char *const *source, GLsizei n)
{
    GLuint shader = glCreateShader(stage);
    CHECK(shader);
    glShaderSource(shader, n, source, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char why[1024] = {0};
        glGetShaderInfoLog(shader, sizeof(why), NULL, why);
        fprintf(stderr, "shader error %s\n", why);
    }
    glAttachShader(p, shader);
    glDeleteShader(shader);
    CHECK(ok);
    return true;
}

static bool link_program(GLuint p)
{
    GLint ok = 0;
    glLinkProgram(p);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char why[1024] = {0};
        glGetProgramInfoLog(p, sizeof(why), NULL, why);
        fprintf(stderr, "program error %s\n", why);
    }
    CHECK(ok);
    GL_OK();
    return true;
}

static void triangle(struct scene *s, int slot, int x, int y)
{
    /* 8 x 6 right triangle, half a 48-pixel rectangle. No pixel
     * center lies on the hypotenuse, including the translated copies. */
    for (int i = 0; i < 3; ++i) {
        struct vertex *v = &s->vertices[slot + i];
        v->x = (x + (i == 1 ? 8 : 0)) / 8.f - 1.f;
        v->y = (y + (i == 2 ? 6 : 0)) / 8.f - 1.f;
    }
}

static bool prepare(struct scene *s)
{
    for (unsigned i = 0; i < 2; ++i) {
        const char *text[] = {header, i ? lanes5 : lanes4, producer};
        s->compute[i] = glCreateProgram();
        CHECK(attach(s->compute[i], GL_COMPUTE_SHADER, text, 3));
        CHECK(link_program(s->compute[i]));
    }
    const char *vs = vertex, *body[] = {red, green, white};
    for (unsigned i = 0; i < 3; ++i) {
        const char *fs[] = {fragment, body[i]};
        s->draw[i] = glCreateProgram();
        CHECK(attach(s->draw[i], GL_VERTEX_SHADER, &vs, 1));
        CHECK(attach(s->draw[i], GL_FRAGMENT_SHADER, fs, 2));
        CHECK(link_program(s->draw[i]));
    }
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(BUFFER_COUNT, s->bo);
    if (s->reference) {
        glGenQueries(2, s->query);
        CHECK(s->query[0] && s->query[1]);
    }
    CHECK(s->vao);
    for (unsigned i = 0; i < 24; ++i)
        s->vertices[i] = (struct vertex){guard ^ i, -2.f, -2.f};
    triangle(s, 1, 0, 0);
    triangle(s, 5, 0, 8);
    triangle(s, 9, 8, 0);
    triangle(s, 15, 8, 8);
    triangle(s, 18, 8, 0);
    glBindBuffer(GL_ARRAY_BUFFER, s->bo[POSITIONS]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(s->vertices), s->vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(struct vertex), OFFSET(4));
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->bo[INDICES]);
    GLint alignment = 0;
    glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &alignment);
    CHECK(alignment > 0 && !(4 * ARRAY_AT % alignment) && !(4 * INDEX_AT % alignment));
    GLuint poison[WORDS];
    for (int i = 0; i < WORDS; ++i) poison[i] = guard;
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, s->bo[COMMANDS]);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof(poison), poison, GL_DYNAMIC_DRAW);
    GLint name = 0;
    glGetIntegerv(GL_DRAW_INDIRECT_BUFFER_BINDING, &name);
    CHECK((GLuint)name == s->bo[COMMANDS]);
    /* No FBO, sampling, primitive restart or draw-state overrides are
     * needed by the native RG32F triangle path. Keep every lane writable. */
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glGetIntegerv(GL_DRAW_FRAMEBUFFER_BINDING, &name);
    CHECK(name == 0);
    glBindTexture(GL_TEXTURE_2D, 0);
    const GLenum disabled[] = {GL_PRIMITIVE_RESTART_FIXED_INDEX, GL_RASTERIZER_DISCARD,
                               GL_SCISSOR_TEST, GL_BLEND, GL_CULL_FACE, GL_DEPTH_TEST,
                               GL_STENCIL_TEST};
    for (size_t i = 0; i < sizeof(disabled) / sizeof(disabled[0]); ++i) {
        glDisable(disabled[i]);
        CHECK(!glIsEnabled(disabled[i]));
    }
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    GLboolean mask[4] = {0};
    glGetBooleanv(GL_COLOR_WRITEMASK, mask);
    CHECK(mask[0] && mask[1] && mask[2] && mask[3]);
    glViewport(0, 0, SIDE, SIDE);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    GL_OK();
    return true;
}

static bool upload_indices(struct scene *s, unsigned width)
{
    static const GLuint values[] = {11, 12, 14, 15, 16, 17, 18, 19};
    s->type = width == 1 ? GL_UNSIGNED_BYTE : width == 2 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
    for (unsigned i = 0; i < 8; ++i) {
        const GLubyte b = (GLubyte)values[i];
        const GLushort w = (GLushort)values[i];
        const void *v = width == 1 ? (const void *)&b :
                        width == 2 ? (const void *)&w : (const void *)&values[i];
        memcpy(s->indices + i * width, v, width);
    }
    s->index_bytes = 8 * width;
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, (GLsizeiptr)s->index_bytes, s->indices, GL_STATIC_DRAW);
    GL_OK();
    return true;
}

static void emit(const struct scene *s, int indexed, int state, int phase)
{
    const unsigned words = indexed ? 5 : 4;
    const GLintptr at = 4 * (indexed ? INDEX_AT : ARRAY_AT);
    glUseProgram(s->compute[indexed]);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 2, s->bo[COMMANDS], at, words * 4);
    glUniform1ui(0, state == ZERO_COUNT ? 0u : 1u);
    glUniform1ui(1, state == ZERO_COUNT ? 1u : state == ZERO_INSTANCE ? UINT32_MAX : 0u);
    glUniform1ui(2, state == ZERO_INSTANCE ? 1u :
                   state == ACTIVE && !indexed && phase ? 2u : 0u);
    glUniform1ui(3, state == ACTIVE && indexed && !phase ? 1u : 0u);
    glUniform1ui(4, words - 1);
    glDispatchCompute(1, 1, 1);
}

static bool contents(GLenum target, const void *expected, size_t size)
{
    const void *p = glMapBufferRange(target, 0, (GLsizeiptr)size, GL_MAP_READ_BIT);
    CHECK(p);
    bool same = !memcmp(p, expected, size);
    if (!same) {
        for (size_t i = 0; i < size; ++i) {
            GLubyte x = ((const GLubyte *)p)[i], y = ((const GLubyte *)expected)[i];
            if (x != y) {
                fprintf(stderr, "target 0x%x byte %zu got %02x expected %02x\n", target, i, x, y);
                break;
            }
        }
    }
    CHECK(glUnmapBuffer(target) == GL_TRUE);
    CHECK(same);
    return true;
}

static bool commands(const struct scene *s, int state, int phase)
{
    /* The post-draw oracle is independent of the compute polynomial. */
    const GLuint arrays[][4] = {{3,2,phase ? 5u : 1u,0}, {0,2,2,0}, {3,0,1,0}};
    const GLuint elements[][5] = {{4,3,2,phase ? 1u : (GLuint)-5,0}, {0,3,4,3,0}, {4,0,2,4,0}};
    GLuint want[WORDS];
    for (int i = 0; i < WORDS; ++i) want[i] = guard;
    memcpy(&want[ARRAY_AT], arrays[state], sizeof(arrays[state]));
    memcpy(&want[INDEX_AT], elements[state], sizeof(elements[state]));
    CHECK(contents(GL_DRAW_INDIRECT_BUFFER, want, sizeof(want)));
    CHECK(contents(GL_ELEMENT_ARRAY_BUFFER, s->indices, s->index_bytes));
    CHECK(contents(GL_ARRAY_BUFFER, s->vertices, sizeof(s->vertices)));
    GL_OK();
    return true;
}

static bool pixels(struct scene *s, int phase)
{
    GLubyte rgba[SIDE][SIDE][4];
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, rgba);
    GL_OK();
    unsigned colored = 0;
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            int row = y - 8 * phase;
            int col = x % 8;
            bool live = phase >= 0 && row >= 0 && row < 6 &&
                        6 * (2 * col + 1) + 8 * (2 * row + 1) < 96;
            int want = live ? (x < 8 ? RED : GREEN) : BLUE;
            if (memcmp(rgba[y][x], palette[want], 4)) {
                fprintf(stderr, "step %u phase %d pixel (%d,%d) actual %u/%u/%u/%u expected color %d\n",
                        s->steps, phase, x, y, rgba[y][x][0], rgba[y][x][1],
                        rgba[y][x][2], rgba[y][x][3], want);
                return false;
            }
            colored += live;
        }
    }
    CHECK(colored == (phase < 0 ? 0u : 48u));
    s->colored += colored;
    return true;
}

static bool step(struct scene *s, int state, int phase)
{
    emit(s, 0, state, phase);
    emit(s, 1, state, phase);
    /* A failed producer can leave the deliberately invalid guard in place. */
    glMemoryBarrier(GL_COMMAND_BARRIER_BIT);
    GL_OK();
    /* Neither a host read nor a completion wait occurs before both draws. */
    glUseProgram(s->draw[state == ACTIVE ? RED : WHITE]);
    if (s->reference) glBeginQuery(GL_PRIMITIVES_GENERATED, s->query[0]);
    GL_OK();
    glDrawArraysIndirect(GL_TRIANGLES, OFFSET(4 * ARRAY_AT));
    if (s->reference) glEndQuery(GL_PRIMITIVES_GENERATED);
    GL_OK();
    glUseProgram(s->draw[state == ACTIVE ? GREEN : WHITE]);
    if (s->reference) glBeginQuery(GL_PRIMITIVES_GENERATED, s->query[1]);
    GL_OK();
    glDrawElementsIndirect(GL_TRIANGLES, s->type, OFFSET(4 * INDEX_AT));
    if (s->reference) glEndQuery(GL_PRIMITIVES_GENERATED);
    GL_OK();
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);
    glFinish();
    GL_OK();
    /* Generated counts are an independent software oracle. The G31
     * helper keeps invocation counts on the GPU. */
    for (unsigned i = 0; s->reference && i < 2; ++i) {
        GLuint count = UINT32_MAX;
        glGetQueryObjectuiv(s->query[i], GL_QUERY_RESULT, &count);
        CHECK(count == (state == ACTIVE ? 2 + i : 0));
        s->primitives += count;
    }
    CHECK(commands(s, state, phase));
    CHECK(pixels(s, phase));
    s->steps++;
    s->active += state == ACTIVE;
    s->zero_count += state == ZERO_COUNT;
    s->zero_instance += state == ZERO_INSTANCE;
    return true;
}

static bool exercise(bool reference)
{
    struct scene scene = {.reference = reference};
    struct scene *s = &scene;
    CHECK(prepare(s));
    for (unsigned width = 1; width <= 4; width *= 2) {
        CHECK(upload_indices(s, width));
        glClear(GL_COLOR_BUFFER_BIT);
        CHECK(step(s, ZERO_COUNT, -1));
        for (int frame = 0; frame < 3; ++frame) {
            int phase = frame == 1;
            glClear(GL_COLOR_BUFFER_BIT);
            CHECK(step(s, ACTIVE, phase));
            CHECK(step(s, ZERO_COUNT, phase));
            CHECK(step(s, ZERO_INSTANCE, phase));
        }
        printf("index_width=%u first_index=2 byte_offset=%u phases=A/B/A active_pairs=3 empty_pairs=7\n",
               width, 2 * width);
    }
    CHECK(s->steps == 30 && s->active == 9 && s->zero_count == 12 && s->zero_instance == 9);
    CHECK(s->colored == 1296);
    if (reference) {
        CHECK(s->primitives == 45);
        puts("CPU reference GLES indirect generated_primitives=45");
    }
    glUseProgram(0);
    if (reference) glDeleteQueries(2, s->query);
    glDeleteVertexArrays(1, &s->vao);
    glDeleteBuffers(BUFFER_COUNT, s->bo);
    for (int i = 0; i < 3; ++i) glDeleteProgram(s->draw[i]);
    for (int i = 0; i < 2; ++i) glDeleteProgram(s->compute[i]);
    GL_OK();
    printf("GLES indirect verified dispatches=%u arrays=%u indexed=%u base=-5/+1 "
           "pixels=%u colored=%u command_words=%u guarded_words=%u\n",
           2 * s->steps, s->steps, s->steps, s->steps * SIDE * SIDE,
           s->colored, 9 * s->steps, (WORDS - 9) * s->steps);
    return true;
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

static int run(EGLDisplay display, bool reference)
{
    int result = 2;
    EGLSurface surface = EGL_NO_SURFACE;
    EGLContext ctx = EGL_NO_CONTEXT;
    const EGLint attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    const EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    const EGLint gles[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    EGLConfig config = NULL;
    EGLint count = 0, client = 0, version = 0;
    if (!eglBindAPI(EGL_OPENGL_ES_API) || eglQueryAPI() != EGL_OPENGL_ES_API ||
        !eglChooseConfig(display, attrs, &config, 1, &count) || count != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, gles);
    if (ctx == EGL_NO_CONTEXT || surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(display, surface, surface, ctx) ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_TYPE, &client) ||
        client != EGL_OPENGL_ES_API ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_VERSION, &version) || version < 3)
        goto done;
    const char *renderer = (const char *)glGetString(GL_RENDERER);
    const char *vendor = (const char *)glGetString(GL_VENDOR);
    if (!renderer || !vendor ||
        (reference && (strncmp(renderer, "llvmpipe (", 10) ||
                       (strcmp(vendor, "Mesa/X.org") && strcmp(vendor, "Mesa")))) ||
        (!reference && (strcmp(renderer, "Mali-G31 (Gizlet G31)") || strcmp(vendor, "Gizlet")))) {
        fprintf(stderr, "Unexpected GL vendor %s / renderer %s\n", vendor ? vendor : "(null)",
                renderer ? renderer : "(null)");
        goto done;
    }
    if (reference) {
        GLint major = 0, minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        if (glGetError() || major < 3 || (major == 3 && minor < 2))
            goto done;
    }
    printf("%s GLES vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           vendor, renderer);
    result = exercise(reference) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed GLES indirect test (EGL 0x%04x)\n", eglGetError());
    if (ctx != EGL_NO_CONTEXT) {
        if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT))
            result = 1;
        if (!eglDestroyContext(display, ctx))
            result = 1;
    }
    if (surface != EGL_NO_SURFACE && !eglDestroySurface(display, surface))
        result = 1;
    return result;
}

int main(int argc, char **argv)
{
    bool reference = argc == 2 && !strcmp(argv[1], "--reference");
    bool board = argc == 3 && !strcmp(argv[1], "--board");
    if (!reference && !board) {
        fprintf(stderr, "Usage: %s (--reference | --board /dev/dri/renderDNNN)\n", argv[0]);
        return 2;
    }
    int fd = -1, result = 2;
    struct gbm_device *gbm = NULL;
    EGLDisplay display = EGL_NO_DISPLAY;
    if (reference) {
        if (!reference_env())
            return 2;
        display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
    } else {
        const char *json = getenv("__EGL_VENDOR_LIBRARY_FILENAMES");
        if (!json || json[0] != '/' || strchr(json, ':') ||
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
    result = run(display, reference);
done:
    if (result == 2)
        fprintf(stderr, "Required EGL/GL provider unavailable (EGL 0x%04x)\n", eglGetError());
    if (display != EGL_NO_DISPLAY && !eglTerminate(display) && !result)
        result = 1;
    if (gbm)
        gbm_device_destroy(gbm);
    if (fd >= 0)
        close(fd);
    return result;
}
