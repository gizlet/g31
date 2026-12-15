/* PIPE-17. GLES 3.2 advanced equations on RGBA8, single and four samples.
 * Link with -lEGL -lGLESv2 -lgbm -lm. --reference requires software Mesa.
 * --board NODE requires G31_DIAGNOSTIC=1 and a single 50_g31.json in
 * __EGL_VENDOR_LIBRARY_FILENAMES. No conformance claim. */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#include <math.h>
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

enum { SIDE = 16, MODES = 15 };
typedef struct { GLubyte v[4]; } Color;
_Static_assert(sizeof(Color) == 4, "tightly packed RGBA8");

static const char vertex[] =
    "layout(location=0) in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n";
static const char fragment[] =
    "layout(blend_support_all_equations) out;\n"
    "layout(location=0) out vec4 color;\n"
    "uniform vec4 src;\n"
    "void main(){color=src;}\n";
static const char multiply[] =
    "layout(blend_support_multiply) out;\n"
    "layout(location=0) out vec4 color;\n"
    "uniform vec4 src;\n"
    "void main(){color=src;}\n";

static const GLenum modes[MODES] = {
    GL_MULTIPLY, GL_SCREEN, GL_OVERLAY, GL_DARKEN, GL_LIGHTEN, GL_COLORDODGE,
    GL_COLORBURN, GL_HARDLIGHT, GL_SOFTLIGHT, GL_DIFFERENCE, GL_EXCLUSION,
    GL_HSL_HUE, GL_HSL_SATURATION, GL_HSL_COLOR, GL_HSL_LUMINOSITY
};

/* Two rows per premultiplied color pair. The odd row also receives a
 * second, overlapping blend after a barrier, with no intervening read. */
static const struct { Color src, dst; } pairs[] = {
    {{{96,32,64,128}}, {{24,120,48,192}}},
    {{{0,0,0,0}}, {{24,72,118,128}}},
    {{{35,79,110,128}}, {{0,0,0,0}}},
    {{{255,0,255,255}}, {{0,255,255,255}}},
    {{{0,255,0,255}}, {{0,60,220,255}}},
    {{{64,64,64,192}}, {{29,207,60,224}}},
    {{{200,20,110,208}}, {{127,127,127,255}}},
    {{{160,16,64,192}}, {{12,73,146,160}}}
};
_Static_assert(sizeof(pairs) / sizeof(pairs[0]) == SIDE / 2, "complete row pairs");
static const Color overlay = {{46,82,15,96}};

/* Independent double-precision reference, GLES 3.2 section 15.1.5.3.
 * Evaluate the overlap in straight RGB and weight the three coverage
 * regions separately. Only round when storing a sample in RGBA8. */
static double separable(GLenum mode, double s, double d)
{
    switch (mode) {
    case GL_MULTIPLY: return s * d;
    case GL_SCREEN: return s + d - s * d;
    case GL_OVERLAY: return d <= 0.5 ? 2*s*d : 1 - 2*(1-s)*(1-d);
    case GL_DARKEN: return fmin(s, d);
    case GL_LIGHTEN: return fmax(s, d);
    case GL_COLORDODGE: return d <= 0 ? 0 : s >= 1 ? 1 : fmin(1, d / (1-s));
    case GL_COLORBURN: return d >= 1 ? 1 : s <= 0 ? 0 : fmax(0, 1 - (1-d)/s);
    case GL_HARDLIGHT: return s <= 0.5 ? 2*s*d : 1 - 2*(1-s)*(1-d);
    case GL_SOFTLIGHT:
        if (s <= 0.5)
            return d - (1 - 2*s)*d*(1-d);
        return d + (2*s - 1)*(d <= 0.25 ? d*((16*d - 12)*d + 3) : sqrt(d) - d);
    case GL_DIFFERENCE: return fabs(s - d);
    case GL_EXCLUSION: return s + d - 2*s*d;
    default: abort();
    }
}

static double lum(const double v[3])
{
    return 0.30*v[0] + 0.59*v[1] + 0.11*v[2];
}

static double chroma(const double v[3])
{
    return fmax(v[0], fmax(v[1], v[2])) - fmin(v[0], fmin(v[1], v[2]));
}

static void hsl(GLenum mode, const double s[3], const double d[3], double out[3])
{
    /* Work around the desired luminance. Limit the gain so the most
     * extreme component stays in gamut without clipping individual lanes. */
    const double *base = mode == GL_HSL_HUE || mode == GL_HSL_COLOR ? s : d;
    double light = lum(mode == GL_HSL_LUMINOSITY ? s : d);
    double gain = 1;
    if (mode == GL_HSL_HUE || mode == GL_HSL_SATURATION) {
        double span = chroma(base);
        gain = span > 0 ? chroma(mode == GL_HSL_HUE ? d : s) / span : 0;
    }
    for (int i = 0; i < 3; ++i) {
        out[i] = base[i] - lum(base);
        if (out[i] > 0)
            gain = fmin(gain, (1 - light) / out[i]);
        if (out[i] < 0)
            gain = fmin(gain, -light / out[i]);
    }
    for (int i = 0; i < 3; ++i)
        out[i] = light + gain * out[i];
}

static GLubyte unorm(double x)
{
    return (GLubyte)lround(fmin(1, fmax(0, x)) * 255);
}

static Color blend(GLenum mode, Color src, Color dst)
{
    double s[3], d[3], f[3];
    for (int i = 0; i < 3; ++i) {
        s[i] = src.v[3] ? (double)src.v[i]/src.v[3] : 0;
        d[i] = dst.v[3] ? (double)dst.v[i]/dst.v[3] : 0;
    }
    if (mode >= GL_HSL_HUE)
        hsl(mode, s, d, f);
    else
        for (int i = 0; i < 3; ++i)
            f[i] = separable(mode, s[i], d[i]);
    double a = src.v[3]/255.0, b = dst.v[3]/255.0;
    Color out;
    out.v[3] = unorm(a + b - a*b);
    for (int i = 0; i < 3; ++i)
        out.v[i] = unorm(a*b*f[i] + a*(1-b)*s[i] + (1-a)*b*d[i]);
    return out;
}

static Color expected(int x, int y, bool msaa)
{
    Color dst = pairs[y/2].dst;
    if (x == MODES)
        return dst;
    Color covered = blend(modes[x], pairs[y/2].src, dst);
    if (y % 2) {
        covered = blend(GL_MULTIPLY, overlay, covered);
        dst = blend(GL_MULTIPLY, overlay, dst);
    }
    if (msaa)
        for (int i = 0; i < 4; ++i)
            covered.v[i] = (covered.v[i] + dst.v[i] + 1) / 2;
    return covered;
}

struct program { GLuint id; GLint src; };
struct scene {
    struct program all, single;
    GLuint vao, vbo, fb, color[2], scratch, resolved;
    int samples;
};

static bool program(struct program *p, const char *fs)
{
    p->id = glCreateProgram();
    TEST(p->id);
    for (int stage = 0; stage < 2; ++stage) {
        GLuint shader = glCreateShader(stage ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        TEST(shader);
        const char *parts[] = {"#version 320 es\nprecision highp float;\n", stage ? fs : vertex};
        glShaderSource(shader, 2, parts, NULL);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024] = {0};
            glGetShaderInfoLog(shader, sizeof(log), NULL, log);
            fprintf(stderr, "Shader %d rejected %s\n", stage, log);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(p->id, shader);
        glDeleteShader(shader);
    }
    glLinkProgram(p->id);
    GLint linked = 0;
    glGetProgramiv(p->id, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(p->id, sizeof(log), NULL, log);
        fprintf(stderr, "Program rejected %s\n", log);
        return false;
    }
    p->src = glGetUniformLocation(p->id, "src");
    TEST(p->src >= 0 && glGetFragDataLocation(p->id, "color") == 0);
    CHECK_GL();
    return true;
}

static bool geometry(struct scene *s)
{
    TEST(program(&s->all, fragment) && program(&s->single, multiply));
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
    CHECK_GL();
    return true;
}

static bool setup(struct scene *s)
{
    if (s->samples) {
        glGenFramebuffers(1, &s->scratch);
        glGenRenderbuffers(1, &s->resolved);
        TEST(s->scratch && s->resolved);
        glBindFramebuffer(GL_FRAMEBUFFER, s->scratch);
        glBindRenderbuffer(GL_RENDERBUFFER, s->resolved);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s->resolved);
        TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    }
    glGenFramebuffers(1, &s->fb);
    glGenRenderbuffers(2, s->color);
    TEST(s->fb && s->color[0] && s->color[1]);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb);
    for (int i = 0; i < 2; ++i) {
        glBindRenderbuffer(GL_RENDERBUFFER, s->color[i]);
        if (s->samples)
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, GL_RGBA8, SIDE, SIDE);
        else
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_RENDERBUFFER, s->color[i]);
    }
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    TEST(integer(GL_SAMPLES, s->samples));
    return true;
}

static void draw(const struct program *p, Color color, int x, int y, int w, int h)
{
    glViewport(x, y, w, h);
    glUniform4f(p->src, color.v[0]/255.f, color.v[1]/255.f, color.v[2]/255.f, color.v[3]/255.f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
}

static bool rejected(const struct scene *s)
{
    const GLenum slots[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    glEnable(GL_BLEND);
    glBlendEquation(GL_MULTIPLY);
    CHECK_GL();
    glBlendEquationSeparate(GL_SCREEN, GL_FUNC_ADD);
    TEST(glGetError() == GL_INVALID_ENUM);
    TEST(integer(GL_BLEND_EQUATION_RGB, GL_MULTIPLY));
    TEST(integer(GL_BLEND_EQUATION_ALPHA, GL_MULTIPLY));
    glUseProgram(s->single.id);
    glBlendEquation(GL_SCREEN);
    glViewport(0, 0, SIDE, SIDE);
    CHECK_GL();
    glDrawArrays(GL_TRIANGLES, 0, 6);
    TEST(glGetError() == GL_INVALID_OPERATION);
    glUseProgram(s->all.id);
    glDrawBuffers(2, slots);
    CHECK_GL();
    glDrawArrays(GL_TRIANGLES, 0, 6);
    TEST(glGetError() == GL_INVALID_OPERATION);
    glDrawBuffers(1, slots);
    glBlendEquation(GL_FUNC_ADD);
    glDisable(GL_BLEND);
    CHECK_GL();
    return true;
}

static bool passes(const struct scene *s)
{
    glUseProgram(s->all.id);
    for (int y = 0; y < SIDE; y += 2)
        draw(&s->all, pairs[y/2].dst, 0, y, SIDE, 2);
    glBlendBarrier();
    CHECK_GL();
    glEnable(GL_BLEND);
    /* Advanced equations ignore the ordinary RGB and alpha factors. */
    glBlendFunc(GL_ZERO, GL_ZERO);
    if (s->samples) {
        glEnable(GL_SAMPLE_MASK);
        glSampleMaski(0, 0x5);
    }
    for (int x = 0; x < MODES; ++x) {
        glBlendEquationi(0, modes[x]);
        TEST(integer(GL_BLEND_EQUATION_RGB, modes[x]));
        TEST(integer(GL_BLEND_EQUATION_ALPHA, modes[x]));
        for (int y = 0; y < SIDE; y += 2)
            draw(&s->all, pairs[y/2].src, x, y, 1, 2);
    }
    CHECK_GL();
    glBlendBarrier();
    if (s->samples) {
        glSampleMaski(0, ~0u);
        glDisable(GL_SAMPLE_MASK);
    }
    glUseProgram(s->single.id);
    glBlendEquation(GL_MULTIPLY);
    for (int y = 1; y < SIDE; y += 2)
        draw(&s->single, overlay, 0, y, MODES, 1);
    glBlendBarrier();
    glDisable(GL_BLEND);
    glBlendEquation(GL_FUNC_ADD);
    CHECK_GL();
    return true;
}

static bool verify(const struct scene *s)
{
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    if (s->samples) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->scratch);
        glBlitFramebuffer(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, s->scratch);
    }
    Color pixels[SIDE][SIDE];
    memset(pixels, 0xa5, sizeof(pixels));
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            Color want = expected(x, y, s->samples != 0);
            int tolerance = x == MODES ? 0 : 2;
            for (int i = 0; i < 4; ++i) {
                int got = pixels[y][x].v[i];
                if (abs(got - want.v[i]) > tolerance) {
                    fprintf(stderr, "%dx mode 0x%x at (%d,%d) lane %d expected %d got %d\n",
                            s->samples ? s->samples : 1, x == MODES ? 0 : modes[x],
                            x, y, i, want.v[i], got);
                    return false;
                }
            }
        }
    }
    return true;
}

/* The default pbuffer has RGB channels only. Alpha reads as one even
 * when the clear or fragment shader supplies zero in its alpha lane. */
static bool check_xrgb(int phase)
{
    Color pixels[SIDE][SIDE];
    memset(pixels, 0xa5, sizeof(pixels));
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            Color want = {{0,0,0,255}};
            if (phase && x >= SIDE / 2) {
                want = (Color){{64,128,192,255}};
                if (phase == 2 && y >= SIDE / 2)
                    want.v[0] = 32;
                if (phase == 2 && y < SIDE / 2)
                    want.v[1] = 222;
            }
            for (int i = 0; i < 4; ++i) {
                int got = pixels[y][x].v[i];
                if (got != want.v[i]) {
                    fprintf(stderr, "XRGB pass %d at (%d,%d) lane %d expected %d got %d\n",
                            phase, x, y, i, want.v[i], got);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool xrgb(const struct scene *s)
{
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glUseProgram(s->single.id);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT);
    TEST(check_xrgb(0));
    /* Repeat without an intervening read to test a live tile target. */
    glClear(GL_COLOR_BUFFER_BIT);
    glBlendBarrier();
    glEnable(GL_BLEND);
    glBlendEquation(GL_MULTIPLY);
    draw(&s->single, (Color){{255,0,0,255}}, 0, 0, SIDE/2, SIDE);
    glBlendEquation(GL_FUNC_ADD);
    glBlendFuncSeparate(GL_DST_ALPHA, GL_ZERO, GL_ZERO, GL_ZERO);
    draw(&s->single, (Color){{64,128,192,200}}, SIDE/2, 0, SIDE/2, SIDE);
    TEST(check_xrgb(1));

    /* After readback, a restored image must still have implicit alpha one.
     * Preserve G/B under advanced blending and R/B under ordinary blending. */
    glBlendBarrier();
    glColorMask(GL_TRUE, GL_FALSE, GL_FALSE, GL_FALSE);
    glBlendEquation(GL_MULTIPLY);
    draw(&s->single, (Color){{128,0,0,255}}, SIDE/2, SIDE/2, SIDE/2, SIDE/2);
    glColorMask(GL_FALSE, GL_TRUE, GL_FALSE, GL_FALSE);
    glBlendEquation(GL_FUNC_ADD);
    draw(&s->single, (Color){{4,222,10,224}}, SIDE/2, 0, SIDE/2, SIDE/2);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glBlendBarrier();
    glDisable(GL_BLEND);
    TEST(check_xrgb(2));
    puts("GLES XRGB pbuffer blend and implicit alpha checked");
    return true;
}

static bool exercise(bool opaque)
{
    for (int samples = 0; samples <= (opaque ? 0 : 4); samples += 4) {
        struct scene s = {.samples = samples};
        bool ok = geometry(&s) && (opaque ? xrgb(&s) :
            setup(&s) && rejected(&s) && passes(&s) && verify(&s));
        glFinish();
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &s.fb);
        glDeleteFramebuffers(1, &s.scratch);
        glDeleteRenderbuffers(2, s.color);
        glDeleteRenderbuffers(1, &s.resolved);
        glDeleteVertexArrays(1, &s.vao);
        glDeleteBuffers(1, &s.vbo);
        if (s.all.id)
            glDeleteProgram(s.all.id);
        if (s.single.id)
            glDeleteProgram(s.single.id);
        CHECK_GL();
        if (!ok)
            return false;
        if (!opaque)
            printf("GLES %dx advanced blend pixels checked for 15 equations\n", samples ? samples : 1);
        fflush(stdout);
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

static EGLConfig choose(EGLDisplay display, EGLint alpha)
{
    const EGLint attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, alpha, EGL_NONE
    };
    /* eglChooseConfig treats color sizes as minima. Check every channel
     * and the actual sample count before selecting a pbuffer. */
    EGLint count = 0, n = 0;
    if (!eglChooseConfig(display, attrs, NULL, 0, &count) || count <= 0)
        return NULL;
    EGLConfig *configs = calloc((size_t)count, sizeof(*configs));
    if (!configs)
        return NULL;
    EGLConfig chosen = NULL;
    if (eglChooseConfig(display, attrs, configs, count, &n)) {
        for (int i = 0; i < n; ++i) {
            EGLint r, g, b, a, samples;
            if (eglGetConfigAttrib(display, configs[i], EGL_RED_SIZE, &r) &&
                eglGetConfigAttrib(display, configs[i], EGL_GREEN_SIZE, &g) &&
                eglGetConfigAttrib(display, configs[i], EGL_BLUE_SIZE, &b) &&
                eglGetConfigAttrib(display, configs[i], EGL_ALPHA_SIZE, &a) &&
                eglGetConfigAttrib(display, configs[i], EGL_SAMPLES, &samples) &&
                r == 8 && g == 8 && b == 8 && a == alpha && samples == 0) {
                chosen = configs[i];
                break;
            }
        }
    }
    free(configs);
    return chosen;
}

static int run(EGLDisplay display, bool reference, bool opaque)
{
    int result = 2;
    EGLenum api = EGL_OPENGL_ES_API;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    const EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    const EGLint gles[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    EGLint client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api)
        goto done;
    EGLConfig config = choose(display, opaque ? 0 : 8);
    if (!config) {
        fprintf(stderr, "Missing EGL RGB8 configuration with %d alpha bits\n", opaque ? 0 : 8);
        goto done;
    }
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, gles);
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
        if (glGetError() || gl_major < 3 || (gl_major == 3 && gl_minor < 2))
            goto done;
    }
    printf("%s GLES vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           vendor, renderer);
    result = exercise(opaque) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed GLES advanced test (EGL 0x%04x)\n", eglGetError());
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
        puts(reference ? "llvmpipe advanced reference passed" : "G31 diagnostic advanced readback passed");
    return result;
}
