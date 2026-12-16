/* Public GL 3.3 core and GLES 3.2 texture copy probe.
 * --reference selects surfaceless Mesa llvmpipe. --board NODE requires
 * an explicit G31_DIAGNOSTIC=1 and a single 50_g31.json EGL manifest.
 * Link with -lEGL -lOpenGL -lGLESv2 -lgbm. */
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

enum { SIDE = 16, UNIT = 2 };
struct scene {
    GLuint program, vao, vbo, framebuffer, color;
    unsigned copies, patches, rejected, pixels, checks;
    GLuint read, source, pbo[2];
};
struct rgba { GLubyte r, g, b, a; };
_Static_assert(sizeof(struct rgba) == 4, "RGBA8 texels");
static bool attach(GLuint program, GLenum stage, bool es)
{
    const char *vertex =
        "layout(location=0) in vec2 position;\n"
        "layout(location=1) in vec2 coords;\n"
        "out vec2 uv;\n"
        "void main() { uv = coords; gl_Position = vec4(position, 0.0, 1.0); }\n";
    const char *fragment =
        "in vec2 uv;\n"
        "uniform highp sampler2D source;\n"
        "layout(location=0) out vec4 color;\n"
        "void main() { color = texture(source, uv); }\n";
    const char *parts[] = {
        es ? "#version 300 es\nprecision highp float;\n" : "#version 330 core\n",
        stage == GL_VERTEX_SHADER ? vertex : fragment
    };
    GLuint shader = glCreateShader(stage);
    TEST(shader);
    glShaderSource(shader, 2, parts, NULL);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(shader, sizeof(log), NULL, log);
        fprintf(stderr, "Compile stage 0x%x failed %s\n", stage, log);
    } else {
        glAttachShader(program, shader);
    }
    glDeleteShader(shader);
    CHECK_GL();
    return ok == GL_TRUE;
}

static bool prepare(struct scene *s, bool es)
{
    s->program = glCreateProgram();
    TEST(s->program && attach(s->program, GL_VERTEX_SHADER, es));
    TEST(attach(s->program, GL_FRAGMENT_SHADER, es));
    glLinkProgram(s->program);
    GLint linked = GL_FALSE;
    glGetProgramiv(s->program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(s->program, sizeof(log), NULL, log);
        fprintf(stderr, "Link failed %s\n", log);
        return false;
    }
    TEST(glGetAttribLocation(s->program, "position") == 0);
    TEST(glGetAttribLocation(s->program, "coords") == 1);
    GLint source = glGetUniformLocation(s->program, "source");
    TEST(source >= 0);
    glUseProgram(s->program);
    glUniform1i(source, UNIT);
    glGenFramebuffers(1, &s->framebuffer);
    glGenRenderbuffers(1, &s->color);
    TEST(s->framebuffer && s->color);
    glBindRenderbuffer(GL_RENDERBUFFER, s->color);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
    glBindFramebuffer(GL_FRAMEBUFFER, s->framebuffer);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s->color);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, SIDE, SIDE);
    glGenVertexArrays(1, &s->vao);
    glGenBuffers(1, &s->vbo);
    TEST(s->vao && s->vbo);
    glBindVertexArray(s->vao);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    const GLsizei stride = 4 * sizeof(GLfloat);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, stride, NULL);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, stride, (void *)(uintptr_t)(2 * sizeof(GLfloat)));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    CHECK_GL();
    return true;
}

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

static bool draw(GLfloat u, GLfloat v, GLfloat span)
{
    const GLfloat vertices[][4] = {
        {-1, -1, u, v}, {1, -1, u + span, v}, {-1, 1, u, v + span},
        {-1, 1, u, v + span}, {1, -1, u + span, v}, {1, 1, u + span, v + span},
    };
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_DYNAMIC_DRAW);
    glClearColor(1, 0, 1, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_GL();
    return true;
}
/* Texture coordinates and readback coordinates both count from the
 * bottom row. Sample every destination texel, including untouched mips.
 * G31 does not need an RGB or sRGB framebuffer attachment for this. */
typedef struct rgba Pixel;
static const Pixel guard = {13, 209, 37, 91};
static const Pixel encoded = {128, 96, 160, 109};

static GLuint texture(void)
{
    GLuint name = 0;
    glGenTextures(1, &name);
    glBindTexture(GL_TEXTURE_2D, name);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return name;
}

static void fill(Pixel *p, int side, Pixel c)
{
    for (int i = 0; i < side * side; ++i)
        p[i] = c;
}

static void clear(Pixel c)
{
    glClearColor(c.r / 255.f, c.g / 255.f, c.b / 255.f, c.a / 255.f);
    glClear(GL_COLOR_BUFFER_BIT);
}

static bool verify(struct scene *s, const char *label, GLint level, GLenum format,
                   int side, const Pixel *expected)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->framebuffer);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, level);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, level);
    GLint w, h, f;
    glGetTexLevelParameteriv(GL_TEXTURE_2D, level, GL_TEXTURE_WIDTH, &w);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, level, GL_TEXTURE_HEIGHT, &h);
    glGetTexLevelParameteriv(GL_TEXTURE_2D, level, GL_TEXTURE_INTERNAL_FORMAT, &f);
    CHECK_GL();
    TEST(w == side && h == side && (GLenum)f == format);
    TEST(draw(0, 0, 1));
    Pixel pixels[SIDE * SIDE] = {{0}};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    const int tolerance = format == GL_SRGB8_ALPHA8 || format == GL_SRGB8;
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            const Pixel a = pixels[y * SIDE + x];
            const Pixel b = expected[y * side / SIDE * side + x * side / SIDE];
            if (abs(a.r - b.r) > tolerance || abs(a.g - b.g) > tolerance ||
                abs(a.b - b.b) > tolerance || a.a != b.a) {
                fprintf(stderr, "%s level %d format 0x%x pixel (%d,%d) got %u/%u/%u/%u "
                        "expected %u/%u/%u/%u\n", label, level, format, x, y,
                        a.r, a.g, a.b, a.a, b.r, b.g, b.b, b.a);
                return false;
            }
            ++s->pixels;
        }
    }
    ++s->checks;
    return true;
}

static bool reject(struct scene *s, GLenum expected)
{
    const GLenum got = glGetError();
    if (got != expected) {
        fprintf(stderr, "expected error 0x%x got 0x%x\n", expected, got);
        return false;
    }
    CHECK_GL();
    ++s->rejected;
    return true;
}

/* Neither pack nor unpack storage may participate. The configured skips
 * alone exceed each buffer. Check both state and bytes after every copy. */
static bool transfers(struct scene *s, bool on)
{
    const GLenum target[] = {GL_PIXEL_PACK_BUFFER, GL_PIXEL_UNPACK_BUFFER};
    const GLenum binding[] = {GL_PIXEL_PACK_BUFFER_BINDING, GL_PIXEL_UNPACK_BUFFER_BINDING};
    const GLenum align[] = {GL_PACK_ALIGNMENT, GL_UNPACK_ALIGNMENT};
    const GLenum length[] = {GL_PACK_ROW_LENGTH, GL_UNPACK_ROW_LENGTH};
    const GLenum rows[] = {GL_PACK_SKIP_ROWS, GL_UNPACK_SKIP_ROWS};
    const GLenum pixels[] = {GL_PACK_SKIP_PIXELS, GL_UNPACK_SKIP_PIXELS};
    for (int i = 0; i < 2; ++i) {
        GLubyte sentinel[13];
        memset(sentinel, 0x63 + i, sizeof(sentinel));
        if (on) {
            glBindBuffer(target[i], s->pbo[i]);
            glBufferData(target[i], sizeof(sentinel), sentinel, GL_DYNAMIC_DRAW);
            glPixelStorei(align[i], 8);
            glPixelStorei(length[i], 31);
            glPixelStorei(rows[i], 5);
            glPixelStorei(pixels[i], 3);
        } else {
            TEST(integer(binding[i], (GLint)s->pbo[i]));
            TEST(integer(align[i], 8) && integer(length[i], 31));
            TEST(integer(rows[i], 5) && integer(pixels[i], 3));
            const void *p = glMapBufferRange(target[i], 0, sizeof(sentinel), GL_MAP_READ_BIT);
            TEST(p);
            const bool intact = !memcmp(p, sentinel, sizeof(sentinel));
            TEST(glUnmapBuffer(target[i]) && intact);
            glBindBuffer(target[i], 0);
            glPixelStorei(align[i], 4);
            glPixelStorei(length[i], 0);
            glPixelStorei(rows[i], 0);
            glPixelStorei(pixels[i], 0);
        }
    }
    CHECK_GL();
    return true;
}

static bool pbuffer(struct scene *s)
{
    const GLuint dst = texture();
    TEST(dst);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    const Pixel bg = {19, 33, 241, 177};
    clear(bg);
    glEnable(GL_SCISSOR_TEST);
    glScissor(1, 3, 5, 4);
    clear((Pixel){241, 0, 29, 77});
    glScissor(7, 1, 6, 5);
    clear((Pixel){5, 229, 47, 189});
    glScissor(4, 8, 7, 5);
    clear((Pixel){211, 47, 139, 255});
    glDisable(GL_SCISSOR_TEST);
    CHECK_GL();
    TEST(transfers(s, true));
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 8, 8, 0);
    CHECK_GL();
    ++s->copies;
    TEST(transfers(s, false));
    Pixel want[64];
    for (int y = 0; y < 8; ++y) {
        for (int x = 0; x < 8; ++x) {
            Pixel c = bg;
            if (x < 4 && y >= 2 && y < 6) c = (Pixel){241, 0, 29, 77};
            if (x >= 5 && y < 5) c = (Pixel){5, 229, 47, 189};
            if (x >= 2 && y == 7) c = (Pixel){211, 47, 139, 255};
            want[8 * y + x] = c;
        }
    }
    TEST(verify(s, "pbuffer crop", 0, GL_RGBA8, 8, want));
    /* Restore only the read binding. The draw buffer is still the
     * offscreen image used to inspect the previous copy. */
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    TEST(integer(GL_READ_FRAMEBUFFER_BINDING, 0));
    TEST(integer(GL_DRAW_FRAMEBUFFER_BINDING, (GLint)s->framebuffer));
    TEST(transfers(s, true));
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 4, 2, 2, 9, 4, 3);
    CHECK_GL();
    ++s->patches;
    TEST(transfers(s, false));
    for (int y = 2; y < 5; ++y)
        for (int x = 4; x < 8; ++x)
            want[8 * y + x] = x >= 6 ? (Pixel){211, 47, 139, 255} : bg;
    glCopyTexImage2D(GL_TEXTURE_3D, 0, GL_RGBA8, 0, 0, 2, 2, 0);
    TEST(reject(s, GL_INVALID_ENUM));
    glCopyTexImage2D(GL_TEXTURE_2D, -1, GL_RGBA8, 0, 0, 2, 2, 0);
    TEST(reject(s, GL_INVALID_VALUE));
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 2, -1, 0);
    TEST(reject(s, GL_INVALID_VALUE));
    glCopyTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 0, 0, 4, 4, 1);
    TEST(reject(s, GL_INVALID_VALUE));
    TEST(verify(s, "pbuffer patch after errors", 0, GL_RGBA8, 8, want));
    glDeleteTextures(1, &dst);
    return true;
}

static Pixel pattern(int x, int y)
{
    return (Pixel){7 + 23 * x, 19 + 27 * y, 3 + 5 * x + 7 * y, 73 + x + 8 * y};
}

static bool origin(struct scene *s)
{
    s->source = texture();
    glGenFramebuffers(1, &s->read);
    TEST(s->source && s->read);
    Pixel base[SIDE * SIDE], level[64];
    fill(base, SIDE, guard);
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            level[8 * y + x] = pattern(x, y);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIDE, SIDE, 0, GL_RGBA, GL_UNSIGNED_BYTE, base);
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, level);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 1);
    glBindFramebuffer(GL_FRAMEBUFFER, s->read);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->source, 1);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->framebuffer);
    clear(guard);
    CHECK_GL();
    return true;
}

static bool routes(const struct scene *s)
{
    return integer(GL_READ_FRAMEBUFFER_BINDING, (GLint)s->read) &&
           integer(GL_DRAW_FRAMEBUFFER_BINDING, (GLint)s->framebuffer) &&
           integer(GL_READ_BUFFER, GL_COLOR_ATTACHMENT0);
}

static bool mutable_levels(struct scene *s)
{
    const GLuint dst = texture();
    TEST(dst);
    Pixel base[SIDE * SIDE], level[64];
    fill(base, SIDE, guard);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIDE, SIDE, 0, GL_RGBA, GL_UNSIGNED_BYTE, base);
    TEST(routes(s));
    TEST(transfers(s, true));
    glCopyTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 0, 0, 8, 8, 0);
    CHECK_GL();
    ++s->copies;
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, 1, 3, 4, 0, 3, 4);
    CHECK_GL();
    ++s->patches;
    TEST(routes(s) && transfers(s, false));
    /* The independent draw framebuffer retains its earlier clear. */
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->framebuffer);
    Pixel old[SIDE * SIDE] = {{0}};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, old);
    CHECK_GL();
    TEST(!memcmp(base, old, sizeof(base)));
    s->pixels += SIDE * SIDE;
    ++s->checks;
    for (int y = 0; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            level[8 * y + x] = x >= 1 && x < 4 && y >= 3 && y < 7 ?
                pattern(x + 3, y - 3) : pattern(x, y);
    TEST(verify(s, "read mip to mutable mip", 1, GL_RGBA8, 8, level));
    TEST(verify(s, "preserved base", 0, GL_RGBA8, SIDE, base));
    glDeleteTextures(1, &dst);
    return true;
}

static bool immutable_levels(struct scene *s)
{
    const GLuint dst = texture();
    TEST(dst);
    /* Desktop requires core 4.2 or ARB_texture_storage for this case. */
    glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, SIDE, SIDE);
    Pixel base[SIDE * SIDE], one[64], two[16];
    fill(base, SIDE, guard);
    fill(one, 8, guard);
    fill(two, 4, guard);
    for (int level = 0; level < 3; ++level)
        glTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, SIDE >> level, SIDE >> level,
                        GL_RGBA, GL_UNSIGNED_BYTE, base);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->read);
    CHECK_GL();
    TEST(routes(s));
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, 2, 1, 1, 4, 5, 3);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 2, 2, 3, 0, 6, 2, 1);
    /* Empty updates at the right and top boundary must preserve data. */
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, 8, 2, 0, 0, 0, 4);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, 3, 8, 0, 0, 2, 0);
    CHECK_GL();
    s->patches += 4;
    glCopyTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 0, 0, 8, 8, 0);
    TEST(reject(s, GL_INVALID_OPERATION));
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, -1, 0, 0, 0, 1, 1);
    TEST(reject(s, GL_INVALID_VALUE));
    glCopyTexSubImage2D(GL_TEXTURE_2D, 2, 3, 0, 0, 0, 2, 1);
    TEST(reject(s, GL_INVALID_VALUE));
    glCopyTexSubImage2D(GL_TEXTURE_2D, 2, 0, 3, 0, 0, 1, 2);
    TEST(reject(s, GL_INVALID_VALUE));
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, -1, 2);
    TEST(reject(s, GL_INVALID_VALUE));
    glReadBuffer(GL_NONE);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 0, 0, 2, 2);
    TEST(reject(s, GL_INVALID_OPERATION));
    glReadBuffer(GL_COLOR_ATTACHMENT0);
    GLuint incomplete = 0;
    glGenFramebuffers(1, &incomplete);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, incomplete);
    TEST(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 0, 0, 2, 2);
    TEST(reject(s, GL_INVALID_FRAMEBUFFER_OPERATION));
    glBindFramebuffer(GL_READ_FRAMEBUFFER, s->read);
    glDeleteFramebuffers(1, &incomplete);
    TEST(routes(s));
    for (int y = 1; y < 4; ++y)
        for (int x = 2; x < 7; ++x)
            one[8 * y + x] = pattern(x - 1, y + 3);
    two[14] = pattern(0, 6);
    two[15] = pattern(1, 6);
    TEST(verify(s, "immutable update", 1, GL_RGBA8, 8, one));
    TEST(verify(s, "immutable corner", 2, GL_RGBA8, 4, two));
    TEST(verify(s, "immutable guard", 0, GL_RGBA8, SIDE, base));
    glDeleteTextures(1, &dst);
    return true;
}

static bool formats(struct scene *s, bool es)
{
    /* LINEAR RGBA8 stores the requested color bytes. A copy to sRGB
     * preserves encoded bytes. Sampling decodes RGB, leaving alpha linear. */
    static const struct {
        GLenum format, channels;
        Pixel full, patch;
    } cases[] = {
        {GL_R8, GL_RED, {255,0,0,255}, {128,0,0,255}},
        {GL_RG8, GL_RG, {255,0,0,255}, {128,96,0,255}},
        {GL_RGB8, GL_RGB, {255,0,128,255}, {128,96,160,255}},
        {GL_RGBA8, GL_RGBA, {255,0,128,71}, {128,96,160,109}},
        {GL_SRGB8, GL_RGB, {255,0,55,255}, {55,30,90,255}},
        {GL_SRGB8_ALPHA8, GL_RGBA, {255,0,55,71}, {55,30,90,109}}
    };
    glBindFramebuffer(GL_FRAMEBUFFER, s->read);
    clear((Pixel){255, 0, 128, 71});
    glEnable(GL_SCISSOR_TEST);
    glScissor(4, 5, 2, 2);
    clear(encoded);
    glDisable(GL_SCISSOR_TEST);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->framebuffer);
    CHECK_GL();
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        const GLuint dst = texture();
        const GLenum fmt = cases[i].format;
        const bool mismatch = es && (fmt == GL_SRGB8 || fmt == GL_SRGB8_ALPHA8);
        GLubyte zero[64] = {0};
        glTexImage2D(GL_TEXTURE_2D, 0, fmt, 4, 4, 0, cases[i].channels, GL_UNSIGNED_BYTE, zero);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s->read);
        CHECK_GL();
        Pixel want[16];
        glCopyTexImage2D(GL_TEXTURE_2D, 0, fmt, 0, 0, 4, 4, 0);
        if (mismatch) {
            /* ES rejects changing the encoding when defining the image. */
            TEST(reject(s, GL_INVALID_OPERATION));
            fill(want, 4, (Pixel){0,0,0, fmt == GL_SRGB8 ? 255 : 0});
        } else {
            CHECK_GL();
            ++s->copies;
            fill(want, 4, cases[i].full);
        }
        TEST(verify(s, "full format", 0, fmt, 4, want));
        glBindFramebuffer(GL_READ_FRAMEBUFFER, s->read);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 1, 1, 4, 5, 2, 2);
        CHECK_GL();
        ++s->patches;
        want[5] = want[6] = want[9] = want[10] = cases[i].patch;
        TEST(verify(s, "sub format", 0, fmt, 4, want));
        glDeleteTextures(1, &dst);
    }
    /* Rendering to the read texture's level one must leave zero intact. */
    Pixel base[SIDE * SIDE];
    fill(base, SIDE, guard);
    glBindTexture(GL_TEXTURE_2D, s->source);
    TEST(verify(s, "source base guard", 0, GL_RGBA8, SIDE, base));
    return true;
}

/* Copying from a non-base integer attachment must preserve all 32 bits.
 * A definition needs the same signedness. Subimages convert numerically. */
static bool integer_copies(void)
{
    static const struct {
        GLenum storage, format, type;
    } formats[] = {
        {GL_R32I, GL_RED_INTEGER, GL_INT},
        {GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT},
        {GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE}
    };
    const GLuint source[12] = {
        0, 1, 2, 3,
        4, 0xffffffffu, 0x80000000u, 0xfeffffffu,
        8, 0x01000001u, 0x7fffffffu, 0x7fc11223u
    };
    GLuint fbo = 0, initial[12];
    for (unsigned i = 0; i < 12; ++i)
        initial[i] = 0xc05a0000u ^ i;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    unsigned accepted[2] = {0}, rejected = 0, words = 0, clamped = 0;
    for (unsigned a = 0; a < 3; ++a) {
        GLuint src = texture();
        glTexStorage2D(GL_TEXTURE_2D, 2, formats[a].storage, 8, 6);
        glTexSubImage2D(GL_TEXTURE_2D, 1, 0, 0, 4, 3, formats[a].format, formats[a].type, source);
        for (unsigned b = 0; b < 3; ++b) {
            const bool rgba = formats[b].storage == GL_RGBA8;
            if (rgba && a == b)
                continue;
            GLuint dst = texture();
            for (unsigned sub = 0; sub <= 1; ++sub) {
                glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, src, 1);
                TEST(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
                glTexImage2D(GL_TEXTURE_2D, 0, formats[b].storage, 4, 3, 0, formats[b].format,
                             formats[b].type, initial);
                CHECK_GL();
                if (sub)
                    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 1, 0, 1, 1, 3, 2);
                else
                    glCopyTexImage2D(GL_TEXTURE_2D, 0, formats[b].storage, 1, 1, 3, 2, 0);
                const bool ok = a == b || (sub && !rgba && formats[a].storage != GL_RGBA8);
                TEST(glGetError() == (ok ? GL_NO_ERROR : GL_INVALID_OPERATION));
                if (ok)
                    ++accepted[sub];
                else
                    ++rejected;
                const int w = ok && !sub ? 3 : 4, h = ok && !sub ? 2 : 3;
                GLint width = 0, height = 0, internal = 0;
                glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_WIDTH, &width);
                glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_HEIGHT, &height);
                glGetTexLevelParameteriv(GL_TEXTURE_2D, 0, GL_TEXTURE_INTERNAL_FORMAT, &internal);
                TEST(width == w && height == h && (GLenum)internal == formats[b].storage);
                glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, dst, 0);
                TEST(glCheckFramebufferStatus(GL_READ_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
                GLuint data[48] = {0};
                glReadPixels(0, 0, w, h, rgba ? GL_RGBA : GL_RGBA_INTEGER, formats[b].type, data);
                CHECK_GL();
                for (int i = 0; i < w * h; ++i) {
                    GLuint expected = initial[i];
                    const int x = i % w - (int)sub, y = i / w;
                    if (ok && x >= 0 && y < 2) {
                        expected = source[(y + 1) * 4 + x + 1];
                        if (a != b && expected > INT32_MAX) {
                            expected = formats[b].storage == GL_R32I ? INT32_MAX : 0;
                            ++clamped;
                        }
                    }
                    if (!rgba)
                        TEST(!data[4 * i + 1] && !data[4 * i + 2] && data[4 * i + 3] == 1);
                    const GLuint got = data[rgba ? i : 4 * i];
                    if (got != expected) {
                        fprintf(stderr, "copy %#x to %#x sub=%u at %d,%d got %08x expected %08x\n",
                                formats[a].storage, formats[b].storage, sub, i % w, y, got, expected);
                        return false;
                    }
                    ++words;
                }
            }
            glDeleteTextures(1, &dst);
        }
        glDeleteTextures(1, &src);
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    CHECK_GL();
    TEST(accepted[0] == 2 && accepted[1] == 4 && clamped == 6 && rejected == 10 && words == 180);
    puts("copy integers GLES source-mip=1 full=2 sub=4 clamped=6 rejected=10 words=180");
    return true;
}

static bool exercise(bool es)
{
    struct scene s = {0};
    TEST(prepare(&s, es));
    glActiveTexture(GL_TEXTURE0 + UNIT);
    glGenBuffers(2, s.pbo);
    TEST(s.pbo[0] && s.pbo[1]);
    TEST(pbuffer(&s));
    TEST(origin(&s));
    TEST(mutable_levels(&s));
    TEST(immutable_levels(&s));
    TEST(formats(&s, es));
    glFinish();
    CHECK_GL();
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &s.read);
    glDeleteFramebuffers(1, &s.framebuffer);
    glDeleteRenderbuffers(1, &s.color);
    glDeleteTextures(1, &s.source);
    glDeleteBuffers(2, s.pbo);
    glDeleteBuffers(1, &s.vbo);
    glDeleteVertexArrays(1, &s.vao);
    glUseProgram(0);
    glDeleteProgram(s.program);
    CHECK_GL();
    TEST(s.copies == (es ? 6u : 8u) && s.patches == 12u);
    TEST(s.rejected == (es ? 13u : 11u) && s.checks == 21u && s.pixels == 5376u);
    printf("copy texture %s full=%u sub=%u rejected=%u checks=%u pixels=%u "
           "mips=3 pbo=2 srgb=55/30/90/109\n",
           es ? "GLES" : "GL", s.copies, s.patches, s.rejected, s.checks, s.pixels);
    return !es || integer_copies();
}

static bool reference_env(void)
{
    /* Select the software stack before making any EGL or GL call. */
    return !setenv("__EGL_VENDOR_LIBRARY_FILENAMES", MESA_JSON, 1) &&
           !setenv("LIBGL_ALWAYS_SOFTWARE", "1", 1) &&
           !setenv("GALLIUM_DRIVER", "llvmpipe", 1) &&
           !setenv("MESA_LOADER_DRIVER_OVERRIDE", "swrast", 1) &&
           !setenv("EGL_PLATFORM", "surfaceless", 1) &&
           !setenv("MESA_SHADER_CACHE_DISABLE", "true", 1) &&
           !unsetenv("DISPLAY") && !unsetenv("WAYLAND_DISPLAY") &&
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
    if (reference && !es && !integer(GL_CONTEXT_PROFILE_MASK, GL_CONTEXT_CORE_PROFILE_BIT))
        goto done;
    printf("%s %s vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           es ? "GLES" : "GL core", vendor, renderer);
    result = exercise(es) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s texture copy test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts("copy texture verified profiles=2");
    return result;
}
