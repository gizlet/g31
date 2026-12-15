/* PIPE-17. Logic, arithmetic and dual-source blending on desktop 3.3 core and ES 3.2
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
struct scene {
    bool es;
    int samples;
    GLuint program, explicit_pair, bound_pair;
    GLuint vao, vbo, frame, colors[SLOTS], scratch, resolve;
};

static const char vertex[] =
    "layout(location=0) in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n";
static const char fragment[] =
    "layout(location=0) out vec4 c0;\n"
    "layout(location=1) out vec4 c1;\n"
    "layout(location=2) out vec4 c2;\n"
    "layout(location=3) out vec4 c3;\n"
    "layout(location=4) out vec4 c4;\n"
    "layout(location=5) out vec4 c5;\n"
    "layout(location=6) out vec4 c6;\n"
    "layout(location=7) out vec4 c7;\n"
    "void main(){\n"
    " c0=vec4(0.625,0.25,0.875,0.375);\n"
    " c1=vec4(0.25,0.125,0.75,0.875);\n"
    " c2=vec4(0.75,0.375,0.125,0.625);\n"
    " c3=vec4(0.875,0.625,0.25,0.75);\n"
    " c4=vec4(0.125,0.875,0.375,0.25);\n"
    " c5=vec4(0.375,0.75,0.625,0.125);\n"
    " c6=vec4(0.75,0.125,0.625,0.25);\n"
    " c7=vec4(0.25,0.875,0.75,0.625);\n"
    "}\n";
static const char dual[] =
    "layout(location=0,index=0) out vec4 primary;\n"
    "layout(location=0,index=1) out vec4 secondary;\n"
    "void main(){primary=vec4(0.625,0.25,0.875,0.375);secondary=vec4(0.125,0.75,0.25,0.875);}\n";
static const char bound[] =
    "out vec4 primary;\n"
    "out vec4 secondary;\n"
    "void main(){primary=vec4(0.625,0.25,0.875,0.375);secondary=vec4(0.125,0.75,0.25,0.875);}\n";

/* Logical UNORM8 inputs, independently of the shader compiler. */
static const Color source[SLOTS] = {
    {{159,64,223,96}}, {{64,32,191,223}}, {{191,96,32,159}}, {{223,159,64,191}},
    {{32,223,96,64}}, {{96,191,159,32}}, {{191,32,159,64}}, {{64,223,191,159}}
};
static const Color factor_color = {{32,191,64,223}};
static const Color constant = {{32,159,96,223}};
static const GLubyte masks[SLOTS] = {1, 2, 4, 8, 3, 12, 11, 15};
static const GLenum all[SLOTS] = {
    GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1, GL_COLOR_ATTACHMENT2, GL_COLOR_ATTACHMENT3,
    GL_COLOR_ATTACHMENT4, GL_COLOR_ATTACHMENT5, GL_COLOR_ATTACHMENT6, GL_COLOR_ATTACHMENT7
};

static bool program(GLuint p, const char *fs, bool es)
{
    TEST(p);
    for (int i = 0; i < 2; ++i) {
        const char *parts[] = {
            es ? "#version 320 es\nprecision highp float;\n" : "#version 330 core\n",
            i ? fs : vertex
        };
        GLuint shader = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        TEST(shader);
        glShaderSource(shader, 2, parts, NULL);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024] = {0};
            glGetShaderInfoLog(shader, sizeof(log), NULL, log);
            fprintf(stderr, "Shader stage %d failed %s\n", i, log);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(p, shader);
        glDeleteShader(shader);
    }
    if (fs == bound) {
        glBindFragDataLocation(p, 0, "primary");
        glBindFragDataLocationIndexed(p, 0, 1, "secondary");
    }
    glLinkProgram(p);
    GLint linked = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fprintf(stderr, "Blend program failed to link %s\n", log);
        return false;
    }
    if (fs != fragment) {
        TEST(glGetFragDataLocation(p, "primary") == 0 && glGetFragDataIndex(p, "primary") == 0);
        TEST(glGetFragDataLocation(p, "secondary") == 0 && glGetFragDataIndex(p, "secondary") == 1);
    }
    CHECK_GL();
    return true;
}

static bool setup(struct scene *s)
{
    s->program = glCreateProgram();
    TEST(program(s->program, fragment, s->es));
    if (!s->es) {
        s->explicit_pair = glCreateProgram();
        s->bound_pair = glCreateProgram();
        TEST(program(s->explicit_pair, dual, false) && program(s->bound_pair, bound, false));
    }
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
    if (s->samples) {
        glGenFramebuffers(1, &s->scratch);
        glGenRenderbuffers(1, &s->resolve);
        TEST(s->scratch && s->resolve);
        glBindFramebuffer(GL_FRAMEBUFFER, s->scratch);
        glBindRenderbuffer(GL_RENDERBUFFER, s->resolve);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, all[0], GL_RENDERBUFFER, s->resolve);
        TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    }
    glGenFramebuffers(1, &s->frame);
    TEST(s->frame);
    glBindFramebuffer(GL_FRAMEBUFFER, s->frame);
    glGenRenderbuffers(SLOTS, s->colors);
    for (int i = 0; i < SLOTS; ++i) {
        TEST(s->colors[i]);
        glBindRenderbuffer(GL_RENDERBUFFER, s->colors[i]);
        if (s->samples)
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, s->samples, GL_RGBA8, SIDE, SIDE);
        else
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, all[i], GL_RENDERBUFFER, s->colors[i]);
    }
    glDrawBuffers(SLOTS, all);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    TEST(integer(GL_SAMPLES, s->samples));
    CHECK_GL();
    return true;
}

static Color base(int slot)
{
    return (Color){{37 + 13*slot, 205 - 17*slot, 57 + 8*slot, 171 - 12*slot}};
}

static void reset(const struct scene *s)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->frame);
    glUseProgram(s->program);
    glDrawBuffers(SLOTS, all);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glViewport(0, 0, SIDE, SIDE);
    for (int i = 0; i < SLOTS; ++i) {
        Color c = base(i);
        GLfloat value[4];
        for (int j = 0; j < 4; ++j)
            value[j] = c.v[j] / 255.f;
        glClearBufferfv(GL_COLOR, i, value);
    }
}

static GLubyte logic(GLenum op, unsigned src, unsigned dst)
{
    switch (op) {
    case GL_CLEAR: return 0;
    case GL_AND: return src & dst;
    case GL_AND_REVERSE: return src & ~dst;
    case GL_COPY: return src;
    case GL_AND_INVERTED: return ~src & dst;
    case GL_NOOP: return dst;
    case GL_XOR: return src ^ dst;
    case GL_OR: return src | dst;
    case GL_NOR: return ~(src | dst);
    case GL_EQUIV: return ~(src ^ dst);
    case GL_INVERT: return ~dst;
    case GL_OR_REVERSE: return src | ~dst;
    case GL_COPY_INVERTED: return ~src;
    case GL_OR_INVERTED: return ~src | dst;
    case GL_NAND: return ~(src & dst);
    case GL_SET: return 255;
    default: abort();
    }
}

struct rule { GLenum rgb, alpha, src, dst, sa, da; };
static const struct rule ordinary[SLOTS] = {
    {GL_FUNC_ADD,GL_FUNC_ADD,GL_SRC_ALPHA,GL_ONE_MINUS_SRC_ALPHA,GL_ONE,GL_ONE_MINUS_SRC_ALPHA},
    {GL_FUNC_ADD,GL_FUNC_ADD,GL_CONSTANT_COLOR,GL_ONE_MINUS_CONSTANT_COLOR,GL_ONE,GL_ZERO},
    {GL_FUNC_SUBTRACT,GL_FUNC_REVERSE_SUBTRACT,GL_SRC_ALPHA,GL_DST_COLOR,GL_ONE,GL_ONE},
    {GL_FUNC_REVERSE_SUBTRACT,GL_FUNC_SUBTRACT,GL_DST_COLOR,GL_ONE,GL_ONE,GL_ONE},
    {GL_MIN,GL_MAX,GL_ZERO,GL_ZERO,GL_ZERO,GL_ZERO},
    {GL_MAX,GL_MIN,GL_ZERO,GL_ZERO,GL_ZERO,GL_ZERO},
    {GL_FUNC_ADD,GL_FUNC_ADD,GL_SRC_ALPHA_SATURATE,GL_ONE,GL_ONE,GL_ZERO},
    {GL_FUNC_ADD,GL_FUNC_REVERSE_SUBTRACT,GL_ONE_MINUS_DST_COLOR,GL_SRC_COLOR,
     GL_CONSTANT_ALPHA,GL_ONE_MINUS_CONSTANT_ALPHA},
};
static const struct rule paired[2] = {
    {GL_FUNC_ADD,GL_FUNC_ADD,GL_SRC1_COLOR,GL_ONE_MINUS_SRC1_COLOR,GL_SRC1_ALPHA,GL_ONE_MINUS_SRC1_ALPHA},
    {GL_FUNC_ADD,GL_FUNC_SUBTRACT,GL_ONE_MINUS_SRC1_COLOR,GL_SRC1_ALPHA,GL_ONE_MINUS_SRC1_ALPHA,GL_SRC1_ALPHA},
};

static int factor(GLenum mode, Color src, Color dst, int k)
{
    switch (mode) {
    case GL_ZERO: return 0;
    case GL_ONE: return 255;
    case GL_SRC_COLOR: return src.v[k];
    case GL_SRC_ALPHA: return src.v[3];
    case GL_ONE_MINUS_SRC_ALPHA: return 255 - src.v[3];
    case GL_SRC_ALPHA_SATURATE: return src.v[3] < 255 - dst.v[3] ? src.v[3] : 255 - dst.v[3];
    case GL_DST_COLOR: return dst.v[k];
    case GL_ONE_MINUS_DST_COLOR: return 255 - dst.v[k];
    case GL_CONSTANT_COLOR: return constant.v[k];
    case GL_ONE_MINUS_CONSTANT_COLOR: return 255 - constant.v[k];
    case GL_CONSTANT_ALPHA: return constant.v[3];
    case GL_ONE_MINUS_CONSTANT_ALPHA: return 255 - constant.v[3];
    case GL_SRC1_COLOR: return factor_color.v[k];
    case GL_ONE_MINUS_SRC1_COLOR: return 255 - factor_color.v[k];
    case GL_SRC1_ALPHA: return factor_color.v[3];
    case GL_ONE_MINUS_SRC1_ALPHA: return 255 - factor_color.v[3];
    default: abort();
    }
}

static Color arithmetic(struct rule rule, int slot)
{
    Color src = source[slot], dst = base(slot), result;
    for (int k = 0; k < 4; ++k) {
        int s = src.v[k], d = dst.v[k];
        int a = s * factor(k == 3 ? rule.sa : rule.src, src, dst, k);
        int b = d * factor(k == 3 ? rule.da : rule.dst, src, dst, k);
        int value;
        switch (k == 3 ? rule.alpha : rule.rgb) {
        case GL_MIN: value = s < d ? s : d; break;
        case GL_MAX: value = s > d ? s : d; break;
        case GL_FUNC_ADD: value = (a + b + 127) / 255; break;
        case GL_FUNC_SUBTRACT: value = (a - b + 127) / 255; break;
        case GL_FUNC_REVERSE_SUBTRACT: value = (b - a + 127) / 255; break;
        default: abort();
        }
        result.v[k] = value < 0 ? 0 : value > 255 ? 255 : value;
    }
    return result;
}

enum operation { LOGIC, ORDINARY, INDEXED, DUAL };

static bool verify(const struct scene *s, enum operation op, const char *label)
{
    for (int i = 0; i < SLOTS; ++i) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s->frame);
        glReadBuffer(all[i]);
        if (s->samples) {
            glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->scratch);
            glDrawBuffers(1, all);
            glBlitFramebuffer(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            glBindFramebuffer(GL_READ_FRAMEBUFFER, s->scratch);
            glReadBuffer(GL_COLOR_ATTACHMENT0);
        }
        Color pixels[PIXELS];
        memset(pixels, 0xa5, sizeof(pixels));
        glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
        CHECK_GL();
        for (int p = 0; p < PIXELS; ++p) {
            int x = p % SIDE, y = p / SIDE;
            Color old = base(i), want = old;
            if (op == LOGIC) {
                for (int k = 0; k < 4; ++k)
                    if (masks[i] & (1u << k))
                        want.v[k] = logic(GL_CLEAR + y, source[i].v[k], old.v[k]);
            } else if (op == ORDINARY) {
                want = arithmetic(ordinary[y / 2], i);
            } else if (op == INDEXED) {
                want = arithmetic(ordinary[i], i);
                if (s->samples)
                    for (int k = 0; k < 4; ++k)
                        want.v[k] = (want.v[k] + old.v[k] + 1) / 2;
            } else if (i == 0) {
                want = arithmetic(paired[x >= SIDE / 2], i);
            }
            /* Exact integer logic and untouched slots. A normalized
             * arithmetic path may round its two factors independently. */
            int tolerance = op == LOGIC || (op == DUAL && i != 0) ? 0 : 2;
            for (int k = 0; k < 4; ++k) {
                if (abs((int)pixels[p].v[k] - want.v[k]) > tolerance) {
                    fprintf(stderr, "%s %dx RT%d pixel (%d,%d) lane %d expected %d got %d\n",
                            label, s->samples ? s->samples : 1, i, x, y, k,
                            want.v[k], pixels[p].v[k]);
                    return false;
                }
            }
        }
    }
    CHECK_GL();
    return true;
}

static bool logic_ops(const struct scene *s)
{
    reset(s);
    glEnable(GL_COLOR_LOGIC_OP);
    /* A logic operation overrides blending for these UNORM attachments. */
    glEnable(GL_BLEND);
    glBlendFunc(GL_ZERO, GL_ZERO);
    for (int i = 0; i < SLOTS; ++i) {
        unsigned m = masks[i];
        glColorMaski(i, m & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1);
    }
    for (int y = 0; y < SIDE; ++y) {
        glLogicOp(GL_CLEAR + y);
        TEST(integer(GL_LOGIC_OP_MODE, GL_CLEAR + y));
        glViewport(0, y, SIDE, 1);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_COLOR_LOGIC_OP);
    glDisable(GL_BLEND);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    CHECK_GL();
    return verify(s, LOGIC, "logic");
}

static void configure(struct rule rule)
{
    glBlendEquationSeparate(rule.rgb, rule.alpha);
    glBlendFuncSeparate(rule.src, rule.dst, rule.sa, rule.da);
}

static bool arithmetic_ops(const struct scene *s)
{
    reset(s);
    glEnable(GL_BLEND);
    glBlendColor(0.125f, 0.625f, 0.375f, 0.875f);
    GLfloat got[4] = {0};
    glGetFloatv(GL_BLEND_COLOR, got);
    TEST(got[0] == 0.125f && got[1] == 0.625f && got[2] == 0.375f && got[3] == 0.875f);
    for (int row = 0; row < SLOTS; ++row) {
        struct rule rule = ordinary[row];
        configure(rule);
        TEST(integer(GL_BLEND_EQUATION_RGB, rule.rgb));
        TEST(integer(GL_BLEND_EQUATION_ALPHA, rule.alpha));
        glViewport(0, 2 * row, SIDE, 2);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_BLEND);
    CHECK_GL();
    return verify(s, ORDINARY, "blend equations");
}

static bool indexed_ops(const struct scene *s)
{
    reset(s);
    glEnable(GL_BLEND);
    for (int i = 0; i < SLOTS; ++i) {
        struct rule r = ordinary[i];
        glBlendEquationSeparatei(i, r.rgb, r.alpha);
        glBlendFuncSeparatei(i, r.src, r.dst, r.sa, r.da);
        GLint src = -1, eq = -1;
        glGetIntegeri_v(GL_BLEND_SRC_RGB, i, &src);
        glGetIntegeri_v(GL_BLEND_EQUATION_ALPHA, i, &eq);
        TEST(src == (GLint)r.src && eq == (GLint)r.alpha && glIsEnabledi(GL_BLEND, i));
    }
    if (s->samples) {
        glEnable(GL_SAMPLE_MASK);
        glSampleMaski(0, 0x5);
    }
    glDrawArrays(GL_TRIANGLES, 0, 6);
    if (s->samples) {
        glSampleMaski(0, ~0u);
        glDisable(GL_SAMPLE_MASK);
    }
    glDisable(GL_BLEND);
    CHECK_GL();
    return verify(s, INDEXED, "indexed blend");
}

static bool dual_sources(const struct scene *s)
{
    reset(s);
    glDrawBuffers(1, all);
    glEnablei(GL_BLEND, 0);
    for (int side = 0; side < 2; ++side) {
        glUseProgram(side ? s->bound_pair : s->explicit_pair);
        configure(paired[side]);
        TEST(integer(GL_BLEND_SRC_RGB, paired[side].src));
        TEST(integer(GL_BLEND_DST_ALPHA, paired[side].da));
        glViewport(side * (SIDE / 2), 0, SIDE / 2, SIDE);
        glDrawArrays(GL_TRIANGLES, 0, 6);
    }
    glDisable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ZERO);
    CHECK_GL();
    return verify(s, DUAL, "dual sources");
}

static bool exercise(bool es, bool reference)
{
    GLint limit = 0;
    glGetIntegerv(GL_MAX_DRAW_BUFFERS, &limit);
    TEST(limit >= SLOTS);
    glGetIntegerv(GL_MAX_COLOR_ATTACHMENTS, &limit);
    TEST(limit >= SLOTS);
    if (!es) {
        glGetIntegerv(GL_MAX_DUAL_SOURCE_DRAW_BUFFERS, &limit);
        CHECK_GL();
        TEST(reference ? limit >= 1 : limit == 1);
        printf("GL_MAX_DUAL_SOURCE_DRAW_BUFFERS=%d\n", limit);
    }
    for (int samples = 0; samples <= 4; samples += 4) {
        struct scene s = {.es = es, .samples = samples};
        bool ok = setup(&s) && (es || logic_ops(&s)) && arithmetic_ops(&s) &&
                  (es ? indexed_ops(&s) : dual_sources(&s));
        glFinish();
        glUseProgram(0);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &s.frame);
        glDeleteFramebuffers(1, &s.scratch);
        glDeleteRenderbuffers(SLOTS, s.colors);
        glDeleteRenderbuffers(1, &s.resolve);
        glDeleteVertexArrays(1, &s.vao);
        glDeleteBuffers(1, &s.vbo);
        if (s.program)
            glDeleteProgram(s.program);
        if (s.explicit_pair)
            glDeleteProgram(s.explicit_pair);
        if (s.bound_pair)
            glDeleteProgram(s.bound_pair);
        CHECK_GL();
        if (!ok)
            return false;
        printf("%s %dx blend pixels checked\n", es ? "GLES" : "GL core", samples ? samples : 1);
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
    result = exercise(es, reference) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s blend test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts(reference ? "llvmpipe blend reference passed" : "G31 diagnostic blend readback passed");
    return result;
}
