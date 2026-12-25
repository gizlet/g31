/* PASS-03. Desktop 3.3 core and ES 3.2 via EGL/GLVND. Use --reference
 * only with software Mesa. --board NODE requires G31_DIAGNOSTIC=1 and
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

enum { SIDE = 16, PIXELS = SIDE * SIDE };
enum { MS, A, B, OUT, FRAME_COUNT };
enum { COLOR, ZS, OUTPUT, BUFFER_COUNT };
typedef struct { GLubyte v[4]; } Color;
_Static_assert(sizeof(Color) == 4, "RGBA8 texels");

struct scene {
    GLuint solid, sampled, vao, vbo;
    GLuint fb[FRAME_COUNT], rb[BUFFER_COUNT], texture[2];
    GLint tint;
};
static const Color background = {{16, 32, 64, 224}}, local = {{56, 72, 88, 208}};
static const Color diagonal = {{240, 16, 48, 128}}, masked = {{16, 144, 208, 96}};
static const Color outside = {{20, 200, 120, 128}}, stripe = {{232, 152, 8, 192}};
static const Color guard = {{101, 17, 27, 173}}, canvas = {{48, 96, 32, 255}};
static const Color poison = {{255, 0, 255, 0}};

static bool link_program(GLuint program, bool es, bool texture)
{
    const char *solid[] = {
        "layout(location=0) in vec2 position;\n"
        "void main() { gl_Position = vec4(position, 0.0, 1.0); }\n",
        "uniform vec4 tint;\n"
        "layout(location=0) out vec4 color;\n"
        "void main() { color = tint; }\n"
    };
    const char *sampled[] = {
        "layout(location=0) in vec2 position;\n"
        "layout(location=1) in vec2 coords;\n"
        "out vec2 uv;\n"
        "void main() { uv = coords; gl_Position = vec4(position, 0.0, 1.0); }\n",
        "in vec2 uv;\n"
        "uniform highp sampler2D source;\n"
        "layout(location=0) out vec4 color;\n"
        "void main() { color = texture(source, uv); }\n"
    };
    TEST(program);
    for (int i = 0; i < 2; ++i) {
        const char *parts[] = {
            es ? "#version 300 es\nprecision highp float;\n" : "#version 330 core\n",
            texture ? sampled[i] : solid[i]
        };
        GLuint shader = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        TEST(shader);
        glShaderSource(shader, 2, parts, NULL);
        glCompileShader(shader);
        GLint compiled = GL_FALSE;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &compiled);
        if (!compiled) {
            char log[1024] = {0};
            glGetShaderInfoLog(shader, sizeof(log), NULL, log);
            fprintf(stderr, "Shader stage %d failed %s\n", i, log);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(program, shader);
        glDeleteShader(shader);
    }
    glLinkProgram(program);
    GLint linked = GL_FALSE;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        fprintf(stderr, "Link failed %s\n", log);
        return false;
    }
    CHECK_GL();
    return true;
}

static bool geometry(struct scene *s, bool es)
{
    s->solid = glCreateProgram();
    s->sampled = glCreateProgram();
    TEST(link_program(s->solid, es, false) && link_program(s->sampled, es, true));
    s->tint = glGetUniformLocation(s->solid, "tint");
    GLint source = glGetUniformLocation(s->sampled, "source");
    TEST(s->tint >= 0 && source >= 0);
    glUseProgram(s->sampled);
    glUniform1i(source, 0);
    glUseProgram(s->solid);
    /* The first triangle alone crosses the centers at x+y == SIDE-1. */
    const GLfloat vertices[][4] = {
        {-1,-1,0,0}, {1,-1,1,0}, {-1,1,0,1},
        {-1,1,0,1}, {1,-1,1,0}, {1,1,1,1}
    };
    glGenVertexArrays(1, &s->vao);
    glGenBuffers(1, &s->vbo);
    TEST(s->vao && s->vbo);
    glBindVertexArray(s->vao);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(vertices[0]), NULL);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, sizeof(vertices[0]), (void *)(uintptr_t)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glViewport(0, 0, SIDE, SIDE);
    CHECK_GL();
    return true;
}

static bool targets(struct scene *s)
{
    glGenFramebuffers(FRAME_COUNT, s->fb);
    glGenRenderbuffers(BUFFER_COUNT, s->rb);
    glGenTextures(2, s->texture);
    for (int i = 0; i < FRAME_COUNT; ++i)
        TEST(s->fb[i]);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[MS]);
    for (int i = COLOR; i <= ZS; ++i) {
        TEST(s->rb[i]);
        glBindRenderbuffer(GL_RENDERBUFFER, s->rb[i]);
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4,
            i == COLOR ? GL_RGBA8 : GL_DEPTH24_STENCIL8, SIDE, SIDE);
        GLint samples = 0;
        glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &samples);
        TEST(samples == 4);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,
            i == COLOR ? GL_COLOR_ATTACHMENT0 : GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s->rb[i]);
    }
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    TEST(integer(GL_SAMPLE_BUFFERS, 1) && integer(GL_SAMPLES, 4));

    Color initial[PIXELS];
    for (int i = 0; i < PIXELS; ++i)
        initial[i] = guard;
    for (int i = A; i <= B; ++i) {
        GLuint name = s->texture[i - A];
        TEST(name);
        glBindFramebuffer(GL_FRAMEBUFFER, s->fb[i]);
        glBindTexture(GL_TEXTURE_2D, name);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIDE, SIDE, 0, GL_RGBA, GL_UNSIGNED_BYTE, initial);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, name, 0);
        TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
        TEST(integer(GL_SAMPLE_BUFFERS, 0) && integer(GL_SAMPLES, 0));
    }
    glBindTexture(GL_TEXTURE_2D, 0);
    TEST(s->rb[OUTPUT]);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[OUT]);
    glBindRenderbuffer(GL_RENDERBUFFER, s->rb[OUTPUT]);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s->rb[OUTPUT]);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    CHECK_GL();
    return true;
}

static void clear_color(Color c)
{
    glClearColor(c.v[0]/255.f, c.v[1]/255.f, c.v[2]/255.f, c.v[3]/255.f);
}

static void clear_all(Color c, bool es, GLfloat depth, GLint stencil)
{
    clear_color(c);
    if (es)
        glClearDepthf(depth);
    else
        glClearDepth(depth);
    glClearStencil(stencil);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

static void paint(const struct scene *s, Color c, GLsizei count)
{
    glUniform4f(s->tint, c.v[0]/255.f, c.v[1]/255.f, c.v[2]/255.f, c.v[3]/255.f);
    glDrawArrays(GL_TRIANGLES, 0, count);
}

/* Repeated writes to samples 0 and 2 must never touch 1 or 3, including
 * across the first resolve and switch to the single-sample framebuffer. */
static void patch(const struct scene *s, bool first)
{
    glViewport(3, 3, 2, 2);
    glEnable(GL_SAMPLE_MASK);
    glSampleMaski(0, 0x5);
    if (first)
        paint(s, poison, 6);
    paint(s, first ? masked : stripe, 6);
    glSampleMaski(0, ~0u);
    glDisable(GL_SAMPLE_MASK);
    glViewport(0, 0, SIDE, SIDE);
}

static bool first_pass(const struct scene *s, bool es)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[MS]);
    clear_all(background, es, 1.f, 0);
    glEnable(GL_SCISSOR_TEST);
    glScissor(2, 2, 10, 11);
    clear_all(local, es, 0.25f, 3);
    glDisable(GL_SCISSOR_TEST);
    paint(s, diagonal, 3);
    patch(s, true);
    CHECK_GL();
    return true;
}

static bool second_pass(const struct scene *s)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[MS]);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_EQUAL, 0, 0xff);
    paint(s, outside, 6);
    /* The local stencil matches, but the stored 0.25 rejects z=0.5. */
    glStencilFunc(GL_EQUAL, 3, 0xff);
    paint(s, poison, 6);
    glDisable(GL_DEPTH_TEST);
    /* A stencil-only stripe independently proves the stored value. */
    glViewport(0, 6, SIDE, 2);
    paint(s, stripe, 6);
    glViewport(0, 0, SIDE, SIDE);
    glDisable(GL_STENCIL_TEST);
    patch(s, false);
    CHECK_GL();
    return true;
}

static bool resolve(const struct scene *s, int target, Color out[PIXELS])
{
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->fb[MS]);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->fb[target]);
    if (target == B) {
        glEnable(GL_SCISSOR_TEST);
        glScissor(1, 1, SIDE - 2, SIDE - 2);
    }
    glBlitFramebuffer(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glDisable(GL_SCISSOR_TEST);
    CHECK_GL();
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[target]);
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL();
    return true;
}

static bool close_color(Color a, Color b, int tolerance)
{
    for (int i = 0; i < 4; ++i)
        if (abs((int)a.v[i] - (int)b.v[i]) > tolerance)
            return false;
    return true;
}

static bool check_pixel(const char *pass, int x, int y, Color got, Color want, int tolerance)
{
    if (close_color(got, want, tolerance))
        return true;
    fprintf(stderr, "%s at (%d,%d) expected (%d,%d,%d,%d) got (%d,%d,%d,%d)\n",
            pass, x, y, want.v[0], want.v[1], want.v[2], want.v[3],
            got.v[0], got.v[1], got.v[2], got.v[3]);
    return false;
}

static Color average(Color a, Color b, int n)
{
    Color result;
    for (int i = 0; i < 4; ++i)
        result.v[i] = (n * a.v[i] + (4 - n) * b.v[i] + 2) / 4;
    return result;
}

/* A full clear with no intermediate clear allows the packed draw path.
 * Change coverage again before resolving so a late lookup of GL state fails. */
static bool coverage_passes(const struct scene *s, bool es)
{
    const Color red = {{255, 0, 0, 255}}, green = {{0, 255, 0, 255}};
    const Color blue = {{0, 0, 255, 255}}, transparent = {{255, 0, 0, 0}};
    Color out[PIXELS];
    for (unsigned k = 0; k < 22; ++k) {
        glBindFramebuffer(GL_FRAMEBUFFER, s->fb[MS]);
        clear_all(blue, es, 1.f, 0);
        Color expected;
        if (k < 16) {
            glEnable(GL_SAMPLE_MASK);
            glSampleMaski(0, k);
            paint(s, red, 6);
            glSampleMaski(0, 15u ^ k);
            paint(s, green, 6);
            glSampleMaski(0, ~0u);
            glDisable(GL_SAMPLE_MASK);
            int covered = 0;
            for (unsigned bits = k; bits; bits >>= 1)
                covered += bits & 1u;
            expected = average(red, green, covered);
        } else if (k < 20) {
            bool full = k >= 18, invert = (k & 1u) != 0;
            glEnable(GL_SAMPLE_COVERAGE);
            glSampleCoverage(full ? 1.f : 0.f, invert ? GL_TRUE : GL_FALSE);
            paint(s, red, 6);
            glSampleCoverage(1.f, GL_FALSE);
            glDisable(GL_SAMPLE_COVERAGE);
            expected = full != invert ? red : blue;
        } else {
            glEnable(GL_SAMPLE_ALPHA_TO_COVERAGE);
            paint(s, k == 20 ? transparent : red, 6);
            glDisable(GL_SAMPLE_ALPHA_TO_COVERAGE);
            expected = k == 20 ? blue : red;
        }
        TEST(resolve(s, A, out));
        for (int i = 0; i < PIXELS; ++i) {
            if (!check_pixel("packed coverage", i % SIDE, i / SIDE, out[i], expected, 1)) {
                fprintf(stderr, "Coverage case %u failed\n", k);
                return false;
            }
        }
    }
    return true;
}

static bool verify(const Color a[PIXELS], const Color b[PIXELS])
{
    int partial = 0;
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            int i = y * SIDE + x;
            bool inner = x >= 2 && x < 12 && y >= 2 && y < 13;
            bool block = x >= 3 && x < 5 && y >= 3 && y < 5;
            bool border = x == 0 || x == SIDE - 1 || y == 0 || y == SIDE - 1;
            Color base = inner ? local : background;
            Color first = x + y < SIDE - 1 ? diagonal : base;
            if (x + y == SIDE - 1) {
                /* Sample positions need not match Mesa. Each diagonal pixel
                 * must still be a resolve of four binary coverage decisions. */
                int n;
                for (n = 0; n <= 4; ++n)
                    if (close_color(a[i], average(diagonal, base, n), 1))
                        break;
                if (n > 4) {
                    fprintf(stderr, "Non-quarter coverage at (%d,%d)\n", x, y);
                    return false;
                }
                partial += n > 0 && n < 4;
                first = average(diagonal, base, n);
            }
            if (block)
                first = average(diagonal, masked, 2);
            if (!check_pixel("first resolve", x, y, a[i], first, 1))
                return false;
            Color second = first;
            if (border)
                second = guard;
            else if (!inner)
                second = outside;
            else if (y == 6 || y == 7)
                second = stripe;
            else if (block)
                second = average(diagonal, stripe, 2);
            if (!check_pixel("scissored resolve", x, y, b[i], second, border ? 0 : 1))
                return false;
        }
    }
    TEST(partial > 0);
    return true;
}

/* Straight-alpha source over an opaque destination. */
static Color over(Color src, Color dst)
{
    Color result = {{0, 0, 0, 255}};
    int a = src.v[3];
    for (int i = 0; i < 3; ++i)
        result.v[i] = (a * src.v[i] + (255 - a) * dst.v[i] + 127) / 255;
    return result;
}

static bool composite(const struct scene *s, const Color a[PIXELS], const Color b[PIXELS], bool reverse)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[OUT]);
    clear_color(canvas);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(s->sampled);
    glEnable(GL_BLEND);
    glBlendFuncSeparate(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA);
    for (int layer = 0; layer < 2; ++layer) {
        glBindTexture(GL_TEXTURE_2D, s->texture[reverse ? 1 - layer : layer]);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_BLEND);
    glBindTexture(GL_TEXTURE_2D, 0);
    Color pixels[PIXELS] = {0};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    for (int i = 0; i < PIXELS; ++i) {
        Color result = reverse ? over(a[i], over(b[i], canvas)) : over(b[i], over(a[i], canvas));
        if (!check_pixel(reverse ? "A over B" : "B over A", i % SIDE, i / SIDE, pixels[i], result, 2))
            return false;
    }
    return true;
}

static bool passes(const struct scene *s, bool es)
{
    Color a[PIXELS] = {0}, b[PIXELS] = {0}, unchanged[PIXELS] = {0};
    TEST(coverage_passes(s, es));
    TEST(first_pass(s, es) && resolve(s, A, a));
    TEST(second_pass(s) && resolve(s, B, b));
    TEST(verify(a, b));
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[A]);
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, unchanged);
    CHECK_GL();
    TEST(memcmp(a, unchanged, sizeof(a)) == 0);
    TEST(composite(s, a, b, false) && composite(s, a, b, true));
    glFinish();
    CHECK_GL();
    return true;
}

static bool exercise(bool es)
{
    struct scene s = {0};
    bool ok = geometry(&s, es) && targets(&s) && passes(&s, es);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(FRAME_COUNT, s.fb);
    glDeleteRenderbuffers(BUFFER_COUNT, s.rb);
    glDeleteTextures(2, s.texture);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteBuffers(1, &s.vbo);
    if (s.solid)
        glDeleteProgram(s.solid);
    if (s.sampled)
        glDeleteProgram(s.sampled);
    CHECK_GL();
    return ok;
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
        fprintf(stderr, "Failed %s MSAA test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts(reference ? "llvmpipe MSAA reference passed" : "G31 diagnostic MSAA readback passed");
    return result;
}
