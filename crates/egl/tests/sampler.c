/* Public EGL/GLVND application. Exercise identical sampler objects and pixel
 * transfers in separate desktop core and ES contexts. --reference is confined
 * to software Mesa. --board NODE requires G31_DIAGNOSTIC=1 and 50_g31.json.
 * Link with -lEGL -lOpenGL -lGLESv2 -lgbm. Neither route tests conformance. */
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
enum { POINT, SMOOTH, MIP, COUNT };
struct scene {
    GLuint program, vao, vbo, texture, framebuffer, color;
    GLuint samplers[COUNT], pbo[2], srgb;
};
struct rgba { GLubyte r, g, b, a; };
_Static_assert(sizeof(struct rgba) == 4, "RGBA8 texels");
static const struct rgba mip1 = {11, 99, 213, 255}, mip2 = {211, 29, 125, 255};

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

static bool parameter(GLuint sampler, GLenum pname, GLint expected)
{
    GLint value = -1;
    GLfloat f = -1;
    if (sampler) {
        glGetSamplerParameteriv(sampler, pname, &value);
        glGetSamplerParameterfv(sampler, pname, &f);
    } else {
        glGetTexParameteriv(GL_TEXTURE_2D, pname, &value);
        glGetTexParameterfv(GL_TEXTURE_2D, pname, &f);
    }
    CHECK_GL();
    if (value != expected || f != (GLfloat)expected) {
        fprintf(stderr, "Sampler %u pname 0x%x expected %d got %d / %g\n",
                sampler, pname, expected, value, f);
        return false;
    }
    return true;
}

static bool configure(GLuint sampler, GLint min, GLint mag, GLint wrap)
{
    if (sampler) {
        TEST(glIsSampler(sampler) == GL_TRUE);
        glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, min);
        glSamplerParameterf(sampler, GL_TEXTURE_MAG_FILTER, (GLfloat)mag);
        glSamplerParameteriv(sampler, GL_TEXTURE_WRAP_S, &wrap);
        const GLfloat t = (GLfloat)wrap;
        glSamplerParameterfv(sampler, GL_TEXTURE_WRAP_T, &t);
    } else {
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, min);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, mag);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, wrap);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, wrap);
    }
    CHECK_GL();
    return parameter(sampler, GL_TEXTURE_MIN_FILTER, min) &&
           parameter(sampler, GL_TEXTURE_MAG_FILTER, mag) &&
           parameter(sampler, GL_TEXTURE_WRAP_S, wrap) &&
           parameter(sampler, GL_TEXTURE_WRAP_T, wrap);
}

static struct rgba texel(int x, int y)
{
    return (struct rgba){16 + 64 * x, 32 + 64 * y, 48, 255};
}

static bool diagonal_mip(const struct scene *s);

static bool upload(struct scene *s)
{
    struct rgba base[4][4], half[4] = {mip1, mip1, mip1, mip1};
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 4; ++x)
            base[y][x] = texel(x, y);

    glActiveTexture(GL_TEXTURE0 + UNIT);
    glGenTextures(1, &s->texture);
    TEST(s->texture);
    glBindTexture(GL_TEXTURE_2D, s->texture);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, base);
    glTexImage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 2, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, half);
    glTexImage2D(GL_TEXTURE_2D, 2, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &mip2);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 2);
    TEST(configure(0, GL_NEAREST, GL_NEAREST, GL_CLAMP_TO_EDGE));
    TEST(parameter(0, GL_TEXTURE_BASE_LEVEL, 0) && parameter(0, GL_TEXTURE_MAX_LEVEL, 2));

    glGenSamplers(COUNT, s->samplers);
    GLuint a = s->samplers[POINT], b = s->samplers[SMOOTH], c = s->samplers[MIP];
    TEST(a && b && c && a != b && a != c && b != c);
    TEST(parameter(a, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_LINEAR));
    TEST(configure(a, GL_NEAREST, GL_NEAREST, GL_REPEAT));
    TEST(configure(b, GL_LINEAR, GL_LINEAR, GL_CLAMP_TO_EDGE));
    TEST(configure(c, GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST, GL_CLAMP_TO_EDGE));
    TEST(diagonal_mip(s));
    TEST(integer(GL_SAMPLER_BINDING, 0));
    glBindSampler(UNIT, a);
    TEST(integer(GL_SAMPLER_BINDING, (GLint)a));
    glActiveTexture(GL_TEXTURE0);
    TEST(integer(GL_SAMPLER_BINDING, 0));
    glActiveTexture(GL_TEXTURE0 + UNIT);
    TEST(integer(GL_SAMPLER_BINDING, (GLint)a));

    glPixelStorei(GL_PACK_ROW_LENGTH, 7);
    glPixelStorei(GL_PACK_SKIP_ROWS, 1);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 2);
    glPixelStorei(GL_PACK_ALIGNMENT, 8);
    TEST(integer(GL_PACK_ROW_LENGTH, 7) && integer(GL_PACK_SKIP_ROWS, 1));
    TEST(integer(GL_PACK_SKIP_PIXELS, 2) && integer(GL_PACK_ALIGNMENT, 8));
    return true;
}

static bool expect_error(GLenum expected)
{
    GLenum actual = glGetError();
    if (actual != expected) {
        fprintf(stderr, "Expected GL 0x%x got 0x%x\n", expected, actual);
        return false;
    }
    CHECK_GL();
    return true;
}

static bool errors(GLuint point)
{
    GLint units = 0;
    glGetIntegerv(GL_MAX_COMBINED_TEXTURE_IMAGE_UNITS, &units);
    TEST(units > UNIT);
    CHECK_GL();
    glBindSampler((GLuint)units, 0);
    TEST(expect_error(GL_INVALID_VALUE));
    glSamplerParameteri(point, GL_TEXTURE_MAG_FILTER, GL_NEAREST_MIPMAP_LINEAR);
    TEST(expect_error(GL_INVALID_ENUM));
    glSamplerParameteri(point, GL_TEXTURE_BASE_LEVEL, 1);
    TEST(expect_error(GL_INVALID_ENUM));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, -1);
    TEST(expect_error(GL_INVALID_VALUE));
    glPixelStorei(GL_PACK_ALIGNMENT, 3);
    TEST(expect_error(GL_INVALID_VALUE));
    TEST(integer(GL_PACK_ALIGNMENT, 8) && integer(GL_SAMPLER_BINDING, (GLint)point));
    TEST(parameter(point, GL_TEXTURE_MAG_FILTER, GL_NEAREST));
    TEST(parameter(0, GL_TEXTURE_BASE_LEVEL, 0));
    return true;
}

/* The interpolated span over SIDE pixels determines the implicit LOD. */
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

/* The 4x4 base and UV span 40 give max(160/96, 160/80) = 2 texels
 * per pixel, hence implicit LOD 1. Both triangles need helper lanes
 * along their shared diagonal. Leave sampler LOD limits untouched. */
static bool diagonal_mip(const struct scene *s)
{
    enum { W = 96, H = 80 };
    struct rgba pixels[H][W] = {0};
    glBindRenderbuffer(GL_RENDERBUFFER, s->color);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, W, H);
    glBindSampler(UNIT, s->samplers[MIP]);
    TEST(draw(0, 0, 40));
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    int quads = 0, bad = 0, edge = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            /* Signed diagonal distances at the two extreme pixel centers. */
            int d = (2 * (x & ~1) + 1) * H + (2 * (y & ~1) + 1) * W - 2 * W * H;
            bool split = d < 0 && d + 2 * (W + H) > 0;
            quads += split && !(x & 1) && !(y & 1);
            struct rgba p = pixels[y][x];
            if (memcmp(&p, &mip1, sizeof(p)) == 0)
                continue;
            if (!bad++)
                fprintf(stderr, "implicit mip 1 at (%d,%d) expected %u,%u,%u,%u got %u,%u,%u,%u\n",
                        x, y, mip1.r, mip1.g, mip1.b, mip1.a, p.r, p.g, p.b, p.a);
            edge += split;
        }
    }
    if (bad)
        fprintf(stderr, "shared diagonal mismatches %d/%d, elsewhere %d\n", edge, 4 * quads, bad - edge);
    TEST(quads == 48 && !bad);
    glBindSampler(UNIT, 0);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
    glViewport(0, 0, SIDE, SIDE);
    CHECK_GL();
    return true;
}

/* 7 RGBA8 texels occupy 28 bytes, rounded up to 32 with alignment 8.
 * Keep a guard before the supplied pointer and verify all skipped bytes,
 * inter-row padding and trailing storage along with the returned texels. */
static bool readback(const char *label, const struct rgba *constant)
{
    enum { PREFIX = 8, STRIDE = 32, FIRST = PREFIX + STRIDE + 2 * 4 };
    GLubyte actual[160], expected[160];
    memset(actual, 0xa5, sizeof(actual));
    memset(expected, 0xa5, sizeof(expected));
    glReadPixels(3, 3, 3, 3, GL_RGBA, GL_UNSIGNED_BYTE, actual + PREFIX);
    CHECK_GL();
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 3; ++col) {
            struct rgba want = constant ? *constant : texel((3 + col) / 4, (3 + row) / 4);
            memcpy(expected + FIRST + row * STRIDE + col * 4, &want, sizeof(want));
        }
    }
    for (size_t i = 0; i < sizeof(actual); ++i) {
        if (actual[i] != expected[i]) {
            fprintf(stderr, "%s byte %zu expected %u got %u\n",
                    label, i, (unsigned)expected[i], (unsigned)actual[i]);
            return false;
        }
    }
    return true;
}

static bool sample(const char *label, GLfloat u, GLfloat v, GLfloat span, struct rgba expected)
{
    return draw(u, v, span) && readback(label, &expected);
}

static bool filtering(struct scene *s)
{
    const GLfloat u = 3.0f / 16, v = 5.0f / 16;
    const struct rgba repeated = texel(0, 3), clamped = texel(3, 0);
    /* The linear sample is one quarter across and three quarters up the
     * first 2x2 texel block. These weights and results are exact. */
    const struct rgba smooth = {32, 80, 48, 255};
    TEST(sample("nearest", u, v, 0, texel(0, 1)));
    TEST(draw(1.125f, -0.125f, 0));
    glBindSampler(UNIT, s->samplers[SMOOTH]);
    TEST(integer(GL_SAMPLER_BINDING, (GLint)s->samplers[SMOOTH]));
    TEST(readback("repeat before rebind", &repeated));
    TEST(sample("linear", u, v, 0, smooth));
    TEST(sample("clamp", 1.125f, -0.125f, 0, clamped));
    TEST(parameter(0, GL_TEXTURE_MAG_FILTER, GL_NEAREST));
    TEST(parameter(0, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE));
    glBindSampler(UNIT, 0);
    TEST(integer(GL_SAMPLER_BINDING, 0));
    TEST(sample("unbind restores nearest", u, v, 0, texel(0, 1)));

    GLuint id = s->samplers[POINT];
    glBindSampler(UNIT, id);
    glBindSampler(0, id);
    TEST(draw(1.125f, -0.125f, 0));
    glDeleteSamplers(1, &id);
    s->samplers[POINT] = 0;
    TEST(!glIsSampler(id) && integer(GL_SAMPLER_BINDING, 0));
    glActiveTexture(GL_TEXTURE0);
    TEST(integer(GL_SAMPLER_BINDING, 0));
    glActiveTexture(GL_TEXTURE0 + UNIT);
    TEST(readback("repeat before delete", &repeated));
    TEST(sample("delete restores clamp", 1.125f, -0.125f, 0, clamped));
    TEST(draw(0, 0, 1) && readback("pixel rows", NULL));
    return true;
}

static bool mipmaps(GLuint sampler)
{
    glBindSampler(UNIT, sampler);
    TEST(integer(GL_SAMPLER_BINDING, (GLint)sampler));
    /* A 4x4 image, 16 output pixels and spans of 8 or 16 UV units
     * yield two or four source texels per pixel respectively. */
    TEST(sample("mip one", 0, 0, 8, mip1));
    TEST(sample("mip two", 0, 0, 16, mip2));
    glSamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, 0);
    TEST(parameter(sampler, GL_TEXTURE_MAX_LOD, 0));
    TEST(sample("max LOD zero", 0, 0, 16, texel(3, 3)));
    glSamplerParameterf(sampler, GL_TEXTURE_MAX_LOD, 1000);
    glSamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, 1);
    TEST(parameter(sampler, GL_TEXTURE_MIN_LOD, 1));
    TEST(sample("min LOD one", 0, 0, 0, mip1));
    glSamplerParameterf(sampler, GL_TEXTURE_MIN_LOD, -1000);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 1);
    TEST(parameter(0, GL_TEXTURE_MAX_LEVEL, 1));
    TEST(sample("texture level cap", 0, 0, 16, mip1));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 2);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 1);
    TEST(parameter(0, GL_TEXTURE_BASE_LEVEL, 1));
    TEST(sample("texture base one", 0, 0, 0, mip1));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 2);
    TEST(sample("texture base two", 0, 0, 0, mip2));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
    TEST(sample("restored base", 0, 0, 0, texel(0, 0)));

    const struct rgba generated = {17, 113, 201, 255};
    struct rgba solid[16];
    for (size_t i = 0; i < 16; ++i)
        solid[i] = generated;
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, solid);
    glGenerateMipmap(GL_TEXTURE_2D);
    TEST(sample("regenerated chain", 0, 0, 16, generated));
    glFinish();
    CHECK_GL();
    return true;
}

/* A PBO offset points at the start of the transfer, before the pixel-store
 * skips. The one-byte overruns below include exactly the final texel and
 * never charge a full trailing row of padding. */
static bool pbo_upload(GLuint buffer)
{
    enum {
        OFFSET = 12, STRIDE = 24, FIRST = OFFSET + 2 * STRIDE + 4,
        END = FIRST + 3 * STRIDE + 16, BYTES = END + 24,
        TOO_FAR = OFFSET + BYTES - END + 1
    };
    GLubyte source[BYTES];
    memset(source, 0xc7, sizeof(source));
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            struct rgba color = texel(x, y);
            memcpy(source + FIRST + y * STRIDE + x * 4, &color, sizeof(color));
        }
    }
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, buffer);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, BYTES, source, GL_STREAM_DRAW);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 8);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 5);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 2);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 1);
    TEST(integer(GL_PIXEL_UNPACK_BUFFER_BINDING, (GLint)buffer));
    TEST(integer(GL_UNPACK_ALIGNMENT, 8) && integer(GL_UNPACK_ROW_LENGTH, 5));
    TEST(integer(GL_UNPACK_SKIP_ROWS, 2) && integer(GL_UNPACK_SKIP_PIXELS, 1));
    const void *offset = (const void *)(uintptr_t)OFFSET;
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, offset);
    CHECK_GL();
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE,
                    (const void *)(uintptr_t)TOO_FAR);
    TEST(expect_error(GL_INVALID_OPERATION));
    const void *map = glMapBufferRange(GL_PIXEL_UNPACK_BUFFER, 0, BYTES, GL_MAP_READ_BIT);
    TEST(map);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 4, 4, GL_RGBA, GL_UNSIGNED_BYTE, offset);
    bool rejected = expect_error(GL_INVALID_OPERATION);
    bool intact = memcmp(map, source, BYTES) == 0;
    TEST(glUnmapBuffer(GL_PIXEL_UNPACK_BUFFER) == GL_TRUE);
    TEST(rejected && intact);

    /* Reusing the source storage must not change this texture generation. */
    memset(source, 0, sizeof(source));
    glBufferSubData(GL_PIXEL_UNPACK_BUFFER, 0, BYTES, source);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
    glPixelStorei(GL_UNPACK_ROW_LENGTH, 0);
    glPixelStorei(GL_UNPACK_SKIP_ROWS, 0);
    glPixelStorei(GL_UNPACK_SKIP_PIXELS, 0);
    TEST(integer(GL_PIXEL_UNPACK_BUFFER_BINDING, 0) && integer(GL_UNPACK_ALIGNMENT, 4));
    TEST(integer(GL_UNPACK_ROW_LENGTH, 0) && integer(GL_UNPACK_SKIP_ROWS, 0));
    TEST(integer(GL_UNPACK_SKIP_PIXELS, 0));
    return true;
}

static bool pbo_readback(GLuint buffer)
{
    enum {
        OFFSET = 12, STRIDE = 80, FIRST = OFFSET + STRIDE + 2 * 4,
        END = FIRST + (SIDE - 1) * STRIDE + SIDE * 4, BYTES = END + 28,
        TOO_FAR = OFFSET + BYTES - END + 1
    };
    GLubyte expected[BYTES];
    memset(expected, 0xa5, sizeof(expected));
    glBindBuffer(GL_PIXEL_PACK_BUFFER, buffer);
    glBufferData(GL_PIXEL_PACK_BUFFER, BYTES, expected, GL_STREAM_READ);
    glPixelStorei(GL_PACK_ROW_LENGTH, 19);
    TEST(integer(GL_PIXEL_PACK_BUFFER_BINDING, (GLint)buffer));
    TEST(integer(GL_PACK_ROW_LENGTH, 19) && integer(GL_PACK_ALIGNMENT, 8));
    TEST(integer(GL_PACK_SKIP_ROWS, 1) && integer(GL_PACK_SKIP_PIXELS, 2));
    void *offset = (void *)(uintptr_t)OFFSET;
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, (void *)(uintptr_t)TOO_FAR);
    TEST(expect_error(GL_INVALID_OPERATION));
    const GLubyte *map = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, BYTES, GL_MAP_READ_BIT);
    TEST(map);
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, offset);
    bool rejected = expect_error(GL_INVALID_OPERATION);
    bool intact = memcmp(map, expected, BYTES) == 0;
    TEST(glUnmapBuffer(GL_PIXEL_PACK_BUFFER) == GL_TRUE);
    TEST(rejected && intact);

    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, offset);
    CHECK_GL();
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            struct rgba color = texel(x / 4, y / 4);
            memcpy(expected + FIRST + y * STRIDE + x * 4, &color, sizeof(color));
        }
    }
    map = glMapBufferRange(GL_PIXEL_PACK_BUFFER, 0, BYTES, GL_MAP_READ_BIT);
    TEST(map);
    bool passed = true;
    for (size_t i = 0; i < BYTES; ++i) {
        if (map[i] != expected[i]) {
            fprintf(stderr, "Pack buffer byte %zu expected %u got %u\n",
                    i, (unsigned)expected[i], (unsigned)map[i]);
            passed = false;
            break;
        }
    }
    TEST(glUnmapBuffer(GL_PIXEL_PACK_BUFFER) == GL_TRUE);
    glBindBuffer(GL_PIXEL_PACK_BUFFER, 0);
    glPixelStorei(GL_PACK_ROW_LENGTH, 0);
    glPixelStorei(GL_PACK_SKIP_ROWS, 0);
    glPixelStorei(GL_PACK_SKIP_PIXELS, 0);
    glPixelStorei(GL_PACK_ALIGNMENT, 4);
    TEST(integer(GL_PIXEL_PACK_BUFFER_BINDING, 0) && integer(GL_PACK_ALIGNMENT, 4));
    TEST(integer(GL_PACK_ROW_LENGTH, 0) && integer(GL_PACK_SKIP_ROWS, 0));
    TEST(integer(GL_PACK_SKIP_PIXELS, 0));
    return passed;
}

static bool transfers(struct scene *s)
{
    glBindSampler(UNIT, 0);
    glGenBuffers(2, s->pbo);
    TEST(s->pbo[0] && s->pbo[1] && s->pbo[0] != s->pbo[1]);
    TEST(pbo_upload(s->pbo[0]));
    TEST(draw(0, 0, 1));
    TEST(pbo_readback(s->pbo[1]));
    return true;
}

static bool srgb(struct scene *s)
{
    /* Convert each RGB channel c above the sRGB toe with
     * 255 * ((c / 255 + 0.055) / 1.055)^2.4. Alpha stays linear. */
    const struct rgba encoded = {128, 96, 160, 109};
    const GLint linear[] = {55, 30, 90};
    glGenTextures(1, &s->srgb);
    TEST(s->srgb);
    glBindTexture(GL_TEXTURE_2D, s->srgb);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_SRGB8_ALPHA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, &encoded);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, 0);
    TEST(configure(0, GL_NEAREST, GL_NEAREST, GL_CLAMP_TO_EDGE));
    TEST(draw(0.5f, 0.5f, 0));
    GLubyte pixels[3 * 3][4] = {{0}};
    glReadPixels(3, 3, 3, 3, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    for (size_t i = 0; i < 9; ++i) {
        for (size_t c = 0; c < 3; ++c) {
            if (abs((int)pixels[i][c] - linear[c]) > 1) {
                fprintf(stderr, "sRGB pixel %zu channel %zu expected %d +/-1 got %u\n",
                        i, c, linear[c], (unsigned)pixels[i][c]);
                return false;
            }
        }
        TEST(pixels[i][3] == encoded.a);
    }
    return true;
}

static bool borders(struct scene *s)
{
    const GLfloat color[] = {0.25f, 0.5f, 0.75f, 0.125f};
    const GLint internal[] = {GL_R8, GL_RG8, GL_RGB8, GL_RGBA8};
    const GLenum format[] = {GL_RED, GL_RG, GL_RGB, GL_RGBA};
    const GLint expected[][4] = {{64,0,0,255}, {64,128,0,255},
                                  {64,128,191,255}, {64,128,191,32}};
    GLuint id = s->samplers[SMOOTH];
    glBindSampler(UNIT, id);
    TEST(configure(id, GL_NEAREST, GL_NEAREST, GL_CLAMP_TO_BORDER));
    glSamplerParameterfv(id, GL_TEXTURE_BORDER_COLOR, color);
    for (int i = 0; i < 4; ++i) {
        const GLubyte zero[4] = {0};
        GLubyte pixel[4] = {0};
        glTexImage2D(GL_TEXTURE_2D, 0, internal[i], 1, 1, 0, format[i], GL_UNSIGNED_BYTE, zero);
        TEST(draw(-1.0f, 0.5f, 0));
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
        CHECK_GL();
        for (int c = 0; c < 4; ++c) {
            if (abs((int)pixel[c]-expected[i][c]) > 1) {
                fprintf(stderr, "border 0x%x channel %d expected %d got %u\n",
                        internal[i], c, expected[i][c], (unsigned)pixel[c]);
                return false;
            }
        }
        GLfloat got[4];
        glGetSamplerParameterfv(id, GL_TEXTURE_BORDER_COLOR, got);
        TEST(!memcmp(got, color, sizeof(got)));
    }
    glBindSampler(UNIT, 0);
    return true;
}

/* One level still has two filters. These two samples see exactly the
 * same pixels and coordinates, with the LOD bounds selecting a filter. */
static bool filter_boundary(struct scene *s)
{
    const GLubyte black_white[8] = {0,0,0,255, 255,255,255,255};
    const GLuint id = s->samplers[SMOOTH];
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, black_white);
    glBindSampler(UNIT, id);
    TEST(configure(id, GL_NEAREST, GL_LINEAR, GL_CLAMP_TO_EDGE));
    for (int lod = -1; lod <= 1; lod += 2) {
        glSamplerParameterf(id, GL_TEXTURE_MIN_LOD, (GLfloat)lod);
        glSamplerParameterf(id, GL_TEXTURE_MAX_LOD, (GLfloat)lod);
        TEST(draw(0.375f, 0.5f, 0));
        GLubyte pixel[4] = {0};
        glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
        CHECK_GL();
        const int want = lod < 0 ? 64 : 0;
        for (int c = 0; c < 3; ++c) {
            if (abs((int)pixel[c] - want) > 1) {
                fprintf(stderr, "forced LOD %d channel %d expected %d got %u\n",
                        lod, c, want, (unsigned)pixel[c]);
                return false;
            }
        }
        TEST(pixel[3] == 255);
        TEST(parameter(id, GL_TEXTURE_MIN_FILTER, GL_NEAREST));
        TEST(parameter(id, GL_TEXTURE_MAG_FILTER, GL_LINEAR));
    }
    glBindSampler(UNIT, 0);
    return true;
}

static bool exercise(bool es)
{
    struct scene s = {0};
    bool ok = prepare(&s, es) && upload(&s) && errors(s.samplers[POINT]) &&
              filtering(&s) && mipmaps(s.samplers[MIP]) && transfers(&s) && srgb(&s) &&
              borders(&s) && filter_boundary(&s);
    glUseProgram(0);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &s.framebuffer);
    glDeleteRenderbuffers(1, &s.color);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteBuffers(1, &s.vbo);
    glDeleteBuffers(2, s.pbo);
    glDeleteSamplers(COUNT, s.samplers);
    glDeleteTextures(1, &s.texture);
    glDeleteTextures(1, &s.srgb);
    if (s.program)
        glDeleteProgram(s.program);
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
    if (reference && !es && !integer(GL_CONTEXT_PROFILE_MASK, GL_CONTEXT_CORE_PROFILE_BIT))
        goto done;
    printf("%s %s vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           es ? "GLES" : "GL core", vendor, renderer);
    result = exercise(es) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s sampler test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts(reference ? "llvmpipe sampler reference passed" : "G31 diagnostic sampler readback passed");
    return result;
}
