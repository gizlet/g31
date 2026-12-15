/* PIPE-17. Eight independent color outputs on desktop 3.3 core and ES 3.2
 * via EGL/GLVND. Use --reference only with software Mesa.
 * --board NODE requires G31_DIAGNOSTIC=1 and
 * the runtime's single 50_g31.json in __EGL_VENDOR_LIBRARY_FILENAMES.
 * Link with -lEGL -lOpenGL -lGLESv2 -lgbm. No conformance claim. */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>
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

static bool integer(GLenum pname, GLint expected)
{
    GLint value = -1;
    glGetIntegerv(pname, &value);
    CHECK_GL();
    if (value != expected) {
        fprintf(stderr, "State 0x%x expected %d got %d\n", pname, expected, value);
        return false;
    }
    return true;
}

enum { SIDE = 16, PIXELS = SIDE * SIDE, SLOTS = 8 };
typedef struct { GLubyte v[4]; } Color;
_Static_assert(sizeof(Color) == 4, "RGBA8 readback");
struct frame {
    GLuint name, colors[SLOTS], zs;
};
struct scene {
    bool es;
    int samples;
    GLuint program, vao, vbo;
    struct frame source, scratch;
    Color expect[SLOTS][PIXELS];
};

static const char vertex[] =
    "layout(location=0) in vec2 position;\n"
    "void main(){ gl_Position=vec4(position,0.0,1.0); }\n";
static const char fragment[] =
    "layout(location=0) out vec4 red;\n"
    "layout(location=1) out vec4 green;\n"
    "layout(location=2) out vec4 blue;\n"
    "layout(location=3) out vec4 ice;\n"
    "layout(location=4) out vec4 violet;\n"
    "layout(location=5) out vec4 lime;\n"
    "layout(location=6) out vec4 gold;\n"
    "layout(location=7) out vec4 rose;\n"
    "void main(){\n"
    "  red=vec4(1.0,0.0,0.25,0.5);\n"
    "  green=vec4(0.25,0.5,0.0,0.25);\n"
    "  blue=vec4(0.0,0.0,1.0,0.75);\n"
    "  ice=vec4(0.25,0.5,1.0,0.5);\n"
    "  violet=vec4(0.75,0.0,1.0,0.25);\n"
    "  lime=vec4(0.0,0.75,0.25,0.75);\n"
    "  gold=vec4(1.0,0.75,0.0,0.25);\n"
    "  rose=vec4(1.0,0.25,0.5,0.5);\n"
    "}\n";
/* Rounded UNORM8 input values, in shader location order. */
static const Color source[SLOTS] = {
    {{255,0,64,128}}, {{64,128,0,64}}, {{0,0,255,191}}, {{64,128,255,128}},
    {{191,0,255,64}}, {{0,191,64,191}}, {{255,191,0,64}}, {{255,64,128,128}}
};
static const GLubyte masks[SLOTS] = {15, 9, 12, 7, 0, 6, 13, 15};
static const GLenum all[SLOTS] = {
    GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3,
    GL_COLOR_ATTACHMENT4, GL_COLOR_ATTACHMENT5, GL_COLOR_ATTACHMENT6, GL_COLOR_ATTACHMENT7,
};

static bool geometry(struct scene *s)
{
    s->program = glCreateProgram();
    TEST(s->program);
    for (int i = 0; i < 2; ++i) {
        const char *parts[] = {
            s->es ? "#version 320 es\nprecision highp float;\n" : "#version 330 core\n",
            i ? fragment : vertex
        };
        GLuint shader = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        TEST(shader);
        glShaderSource(shader, 2, parts, NULL);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char message[1024] = {0};
            glGetShaderInfoLog(shader, sizeof(message), NULL, message);
            fprintf(stderr, "Failed to compile stage %d, %s\n", i, message);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(s->program, shader);
        glDeleteShader(shader);
    }
    glLinkProgram(s->program);
    GLint linked = 0;
    glGetProgramiv(s->program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char message[1024] = {0};
        glGetProgramInfoLog(s->program, sizeof(message), NULL, message);
        fprintf(stderr, "Failed to link MRT program, %s\n", message);
        return false;
    }
    glUseProgram(s->program);
    const GLfloat positions[][2] = {
        {-1,-1}, {1,-1}, {-1,1}, {-1,1}, {1,-1}, {1,1}
    };
    glGenVertexArrays(1, &s->vao);
    glGenBuffers(1, &s->vbo);
    TEST(s->vao && s->vbo);
    glBindVertexArray(s->vao);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(positions), positions, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(positions[0]), NULL);
    glEnableVertexAttribArray(0);
    glViewport(0, 0, SIDE, SIDE);
    CHECK_GL();
    return true;
}

static bool framebuffer(struct frame *f, int samples, bool depth)
{
    glGenFramebuffers(1, &f->name);
    TEST(f->name);
    glBindFramebuffer(GL_FRAMEBUFFER, f->name);
    glGenRenderbuffers(SLOTS, f->colors);
    if (depth)
        glGenRenderbuffers(1, &f->zs);
    for (int i = 0; i < SLOTS + depth; ++i) {
        GLuint name = i == SLOTS ? f->zs : f->colors[i];
        GLenum attachment = i == SLOTS ? GL_DEPTH_STENCIL_ATTACHMENT : all[i];
        GLenum format = i == SLOTS ? GL_DEPTH24_STENCIL8 : GL_RGBA8;
        TEST(name);
        glBindRenderbuffer(GL_RENDERBUFFER, name);
        if (samples)
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, SIDE, SIDE);
        else
            glRenderbufferStorage(GL_RENDERBUFFER, format, SIDE, SIDE);
        GLint actual = -1;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &actual);
        TEST(actual == samples);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER, name);
    }
    glDrawBuffers(SLOTS, all);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    TEST(integer(GL_SAMPLES, samples));
    CHECK_GL();
    return true;
}

static void destroy(struct frame *f)
{
    glDeleteFramebuffers(1, &f->name);
    glDeleteRenderbuffers(SLOTS, f->colors);
    glDeleteRenderbuffers(1, &f->zs);
}

static Color base(int i)
{
    return (Color){{9 + 3*i, 31 + 2*i, 53 + 5*i, 83 + 4*i}};
}

static void clear_slots(void)
{
    glDrawBuffers(SLOTS, all);
    for (int i = 0; i < SLOTS; ++i) {
        Color c = base(i);
        GLfloat value[4];
        for (int j = 0; j < 4; ++j)
            value[j] = c.v[j] / 255.f;
        glClearBufferfv(GL_COLOR, i, value);
    }
}

static void blit(void)
{
    glBlitFramebuffer(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
}

static bool check(const struct scene *s, const char *label, bool broadcast)
{
    GLuint fb = broadcast ? s->scratch.name : s->source.name;
    for (int i = 0; i < SLOTS; ++i) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, fb);
        glReadBuffer(all[i]);
        TEST(integer(GL_READ_BUFFER, all[i]));
        if (s->samples && !broadcast) {
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->scratch.name);
            glDrawBuffers(1, all);
            blit();
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s->scratch.name);
            glReadBuffer(GL_COLOR_ATTACHMENT0);
        }
        Color pixels[PIXELS];
        memset(pixels, 0x9b, sizeof(pixels));
        glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
        CHECK_GL();
        for (int p = 0; p < PIXELS; ++p) {
            int x = p % SIDE, y = p / SIDE;
            Color want = s->expect[i][p];
            if (broadcast) {
                bool selected = i == 0 || i == 2 || i == 7;
                bool inside = x >= 2 && x < 13 && y >= 3 && y < 12;
                want = selected && inside ? s->expect[6][p] : base(i);
            }
            for (int j = 0; j < 4; ++j) {
                if (abs((int)pixels[p].v[j] - (int)want.v[j]) > 2) {
                    fprintf(stderr, "%s %dx RT%d pixel (%d,%d) channel %d expected %u got %u\n",
                            label, s->samples ? s->samples : 1, i, x, y, j,
                            want.v[j], pixels[p].v[j]);
                    return false;
                }
            }
        }
    }
    glBindFramebuffer(GL_FRAMEBUFFER, s->source.name);
    CHECK_GL();
    return true;
}

/* Odd outputs add to the cleared target. ES replaces two of those
 * equations independently while all eight locations are enabled. */
static Color blended(bool es, int i)
{
    Color c = base(i);
    const Color src = source[i];
    int a = src.v[3];
    for (int j = 0; j < 4; ++j) {
        if (!(masks[i] & (1u << j)))
            continue;
        int v = src.v[j], d = c.v[j];
        if (es && i == 3)
            v = d + (a * v + 127) / 255;
        else if (es && i == 7)
            v = ((j == 3 ? 255 : a) * v + (255 - a) * d + 127) / 255;
        else if (i % 2)
            v += d;
        c.v[j] = v > 255 ? 255 : v;
    }
    return c;
}

static bool first_pass(struct scene *s)
{
    clear_slots();
    glClearBufferfi(GL_DEPTH_STENCIL, 0, 1.f, 0);
    glBlendFunc(GL_ONE, GL_ONE);
    if (s->es) {
        glBlendFunci(3, GL_SRC_ALPHA, GL_ONE);
        glBlendEquationi(3, GL_FUNC_ADD);
        glBlendFuncSeparatei(7, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
        glBlendEquationSeparatei(7, GL_FUNC_ADD, GL_FUNC_ADD);
    }
    for (int i = 0; i < SLOTS; ++i) {
        if (i % 2)
            glEnablei(GL_BLEND, i);
        else
            glDisablei(GL_BLEND, i);
        TEST(glIsEnabledi(GL_BLEND, i) == i % 2);
        GLboolean m[4], got[4] = {2, 2, 2, 2};
        GLint value[4] = {-1, -1, -1, -1};
        for (int j = 0; j < 4; ++j)
            m[j] = (masks[i] >> j) & 1;
        glColorMaski(i, m[0], m[1], m[2], m[3]);
        glGetBooleani_v(GL_COLOR_WRITEMASK, i, got);
        glGetIntegeri_v(GL_COLOR_WRITEMASK, i, value);
        for (int j = 0; j < 4; ++j)
            TEST(got[j] == m[j] && value[j] == m[j]);
        for (int p = 0; p < PIXELS; ++p)
            s->expect[i][p] = p / SIDE < SIDE - 2 ? blended(s->es, i) : base(i);
    }
    glEnable(GL_SCISSOR_TEST);
    glScissor(0, 0, SIDE, SIDE - 2);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 0, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_INCR);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    CHECK_GL();
    return check(s, "indexed writes", false);
}

/* The first pass must have incremented stencil exactly once per covered
 * sample, even when seven targets were written by one invocation. This
 * draw uses that value after a full readback to overwrite a sentinel. */
static bool second_pass(struct scene *s)
{
    static const int desktop[SLOTS] = {7,-1,0,1,-1,3,-1,6};
    static const int es[SLOTS] = {0,-1,2,3,-1,5,-1,7};
    const int *route = s->es ? es : desktop;
    GLenum selection[SLOTS];
    glEnable(GL_SCISSOR_TEST);
    glScissor(5, 0, 4, SIDE);
    glClearColor(1.f, 0.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    for (int i = 0; i < SLOTS; ++i) {
        selection[i] = route[i] < 0 ? GL_NONE : all[route[i]];
        for (int p = 0; p < PIXELS; ++p)
            if (p % SIDE >= 5 && p % SIDE < 9)
                s->expect[i][p] = (Color){{255,0,255,255}};
    }
    glDrawBuffers(SLOTS, selection);
    const GLfloat ignored[] = {0.f, 1.f, 0.f, 1.f};
    glClearBufferfv(GL_COLOR, 4, ignored);
    bool alpha_one = s->samples && !s->es;
    if (alpha_one)
        glEnable(GL_SAMPLE_ALPHA_TO_ONE);
    /* Match the scissored clear with a narrow viewport. All four sample
     * positions at either boundary are strictly inside or outside. */
    glDisable(GL_SCISSOR_TEST);
    glViewport(5, 0, 4, SIDE);
    glStencilFunc(GL_EQUAL, 1, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glDisable(GL_STENCIL_TEST);
    glViewport(0, 0, SIDE, SIDE);
    if (alpha_one)
        glDisable(GL_SAMPLE_ALPHA_TO_ONE);
    for (int i = 0; i < SLOTS; ++i) {
        TEST(integer(GL_DRAW_BUFFER0 + i, selection[i]));
        if (route[i] < 0)
            continue;
        Color c = source[i];
        if (alpha_one)
            c.v[3] = 255;
        for (int y = 0; y < SIDE - 2; ++y)
            for (int x = 5; x < 9; ++x)
                s->expect[route[i]][y * SIDE + x] = c;
    }
    CHECK_GL();
    return check(s, "stencil and routes", false);
}

/* Exercise all eight stores together. Keep an asymmetric untouched band
 * so the later broadcast also checks orientation and scissoring. */
static bool all_outputs(struct scene *s)
{
    clear_slots();
    glViewport(0, 0, SIDE, 7);
    if (s->samples) {
        glEnable(GL_SAMPLE_MASK);
        glSampleMaski(0, 5);
    }
    glDrawArrays(GL_TRIANGLES, 0, 6);
    if (s->samples) {
        glSampleMaski(0, ~0u);
        glDisable(GL_SAMPLE_MASK);
    }
    glViewport(0, 0, SIDE, SIDE);
    for (int i = 0; i < SLOTS; ++i) {
        Color c = source[i];
        if (s->samples) {
            Color old = base(i);
            for (int j = 0; j < 4; ++j)
                c.v[j] = (c.v[j] + old.v[j] + 1) / 2;
        }
        for (int p = 0; p < PIXELS; ++p)
            s->expect[i][p] = p / SIDE < 7 ? c : base(i);
    }
    CHECK_GL();
    return check(s, s->samples ? "two of four samples" : "all outputs", false);
}

static bool broadcast(struct scene *s)
{
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->scratch.name);
    clear_slots();
    glReadBuffer(GL_COLOR_ATTACHMENT6);
    const GLenum destinations[SLOTS] = {
        GL_COLOR_ATTACHMENT0, GL_NONE, GL_COLOR_ATTACHMENT2, GL_NONE,
        GL_NONE, GL_NONE, GL_NONE, GL_COLOR_ATTACHMENT7
    };
    glDrawBuffers(SLOTS, destinations);
    glEnable(GL_SCISSOR_TEST);
    glScissor(2, 3, 11, 9);
    /* Blits honor draw routing and scissor, ignoring masks and blend. */
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glEnable(GL_BLEND);
    blit();
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_SCISSOR_TEST);
    CHECK_GL();
    return check(s, "blit broadcast", true);
}

static bool exercise(bool es)
{
    GLint limit = 0;
    glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &limit);
    TEST(limit >= SLOTS);
    limit = 0;
    glGetIntegerv(GL_MAX_DRAW_BUFFERS, &limit);
    TEST(limit >= SLOTS);
    for (int samples = 0; samples <= 4; samples += 4) {
        struct scene s = {.es = es, .samples = samples};
        bool ok = geometry(&s) && framebuffer(&s.scratch, 0, false) &&
                  framebuffer(&s.source, samples, true) && first_pass(&s) &&
                  second_pass(&s) && all_outputs(&s) && broadcast(&s);
        glFinish();
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        destroy(&s.source);
        destroy(&s.scratch);
        glDeleteVertexArrays(1, &s.vao);
        glDeleteBuffers(1, &s.vbo);
        if (s.program)
            glDeleteProgram(s.program);
        CHECK_GL();
        if (!ok)
            return false;
    }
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

static int run(EGLDisplay display, bool reference, bool es)
{
    int result = 2;
    EGLenum api = es ? EGL_OPENGL_ES_API : EGL_OPENGL_API;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    const EGLint attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, es ? EGL_OPENGL_ES3_BIT : EGL_OPENGL_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    const EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    const EGLint core[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
    };
    const EGLint gles[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    EGLConfig config = NULL;
    EGLint n = 0, client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api ||
        !eglChooseConfig(display, attrs, &config, 1, &n) || n != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, es ? gles : core);
    if (ctx == EGL_NO_CONTEXT || surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(display, surface, surface, ctx) ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_TYPE, &client) || client != (EGLint)api ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_VERSION, &major) || major < 3)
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
        GLint gl_major = 0, gl_minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &gl_major);
        glGetIntegerv(GL_MINOR_VERSION, &gl_minor);
        if (glGetError() || gl_major < 3 || (gl_major == 3 && gl_minor < (es ? 2 : 3)) ||
            (!es && !integer(GL_CONTEXT_PROFILE_MASK, GL_CONTEXT_CORE_PROFILE_BIT)))
            goto done;
    }
    printf("%s %s vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           es ? "GLES" : "GL core", vendor, renderer);
    result = exercise(es) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s MRT test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
    result = run(display, reference, false);
    if (!result)
        result = run(display, reference, true);
done:
    if (result == 2)
        fprintf(stderr, "Required EGL/GL provider unavailable (EGL 0x%04x)\n", eglGetError());
    if (display != EGL_NO_DISPLAY && !eglTerminate(display) && !result)
        result = 1;
    if (gbm)
        gbm_device_destroy(gbm);
    if (fd >= 0)
        close(fd);
    if (!result)
        puts(reference ? "llvmpipe MRT reference passed" : "G31 diagnostic MRT readback passed");
    return result;
}
