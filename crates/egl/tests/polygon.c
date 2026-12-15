/* PIPE-17. Polygon boundaries after clipping and raw transform feedback on GL 3.3 core
 * via EGL/GLVND. Use --reference only with software Mesa.
 * --board NODE requires G31_DIAGNOSTIC=1 and
 * the runtime's single 50_g31.json in __EGL_VENDOR_LIBRARY_FILENAMES.
 * Link with -lEGL -lOpenGL -lgbm. No conformance claim. */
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

enum { SIDE = 64, PREFIX = 12, BYTES = 256, GUARD = 0xa5 };
typedef GLfloat Corner[4];
typedef GLubyte Image[SIDE][SIDE][4];
struct scene {
    bool reference;
    GLuint program, vao, vbo, stream, counters[2];
    GLuint framebuffer, rgba, zs;
    GLint width, limit;
};

static const char vertex[] =
    "layout(location=0) in vec4 p;\n"
    "uniform float width;\n"
    "uniform float limit;\n"
    "flat out vec4 tint;\n"
    "out float gl_ClipDistance[1];\n"
    "void main(){\n"
    " gl_Position=vec4(p.xyz,1.0);\n"
    " gl_PointSize=width;\n"
    " gl_ClipDistance[0]=limit-p.y;\n"
    " tint=vec4(p.w,1.0-p.w,0.0,1.0);\n"
    "}\n";
static const char fragment[] =
    "flat in vec4 tint;\n"
    "layout(location=0) out vec4 color;\n"
    "void main(){color=tint;}\n";

static const char id_fragment[] =
    "layout(location=0) out vec4 color;\n"
    "void main(){\n"
    " float index=float(gl_PrimitiveID);\n"
    " color=vec4(index,1.0-index,0.0,1.0);\n"
    "}\n";

/* Pixel centers (8.5,8.5), (56.5,8.5), (32.5,56.5). Vertex W is
 * a color selector. The vertex shader supplies homogeneous W = 1. */
static const Corner triangle[] = {
    {-0.734375f,-0.734375f,0.f,0.f},
    { 0.765625f,-0.734375f,0.f,0.f},
    { 0.015625f, 0.765625f,0.f,1.f}
};

static bool program(struct scene *s, const char *fs)
{
    GLuint p = s->program = glCreateProgram();
    TEST(p);
    for (int i = 0; i < 2; ++i) {
        const char *text[] = {"#version 330 core\n", i ? fs : vertex};
        GLuint shader = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        TEST(shader);
        glShaderSource(shader, 2, text, NULL);
        glCompileShader(shader);
        GLint success = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &success);
        if (!success) {
            char log[1024] = {0};
            glGetShaderInfoLog(shader, sizeof(log), NULL, log);
            fprintf(stderr, "Stage %d failed: %s\n", i, log);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(p, shader);
        glDeleteShader(shader);
    }
    const char *names[] = {"gl_Position", "tint", "gl_PointSize"};
    glTransformFeedbackVaryings(p, 3, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    GLint success = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &success);
    if (!success) {
        char log[1024] = {0};
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fprintf(stderr, "Program failed: %s\n", log);
        return false;
    }
    glUseProgram(p);
    s->width = glGetUniformLocation(p, "width");
    s->limit = glGetUniformLocation(p, "limit");
    TEST(s->width >= 0 && s->limit >= 0);
    glUniform1f(s->width, 5.f);
    glUniform1f(s->limit, 2.f);
    CHECK_GL();
    return true;
}

static bool mode(GLenum value)
{
    glPolygonMode(GL_FRONT_AND_BACK, value);
    GLint pair[] = {-7, 0, 0, -9};
    glGetIntegerv(GL_POLYGON_MODE, pair+1);
    CHECK_GL();
    TEST(pair[0] == -7 && pair[3] == -9);
    TEST(pair[1] == (GLint)value && pair[2] == (GLint)value);
    return true;
}

static bool prepare(struct scene *s)
{
    TEST(program(s, fragment));
    glGenFramebuffers(1, &s->framebuffer);
    glBindFramebuffer(GL_FRAMEBUFFER, s->framebuffer);
    glGenRenderbuffers(1, &s->rgba);
    glBindRenderbuffer(GL_RENDERBUFFER, s->rgba);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, SIDE, SIDE);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, s->rgba);
    glGenRenderbuffers(1, &s->zs);
    glBindRenderbuffer(GL_RENDERBUFFER, s->zs);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, SIDE, SIDE);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, s->zs);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, NULL);
    glGenBuffers(1, &s->stream);
    glGenQueries(2, s->counters);
    glViewport(0, 0, SIDE, SIDE);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    glLineWidth(3.f);
    glPointSize(3.f);
    glEnable(GL_PROGRAM_POINT_SIZE);
    TEST(!glIsEnabled(GL_RASTERIZER_DISCARD));
    glPolygonMode(GL_FRONT, GL_LINE);
    TEST(glGetError() == GL_INVALID_ENUM);
    TEST(mode(GL_FILL));
    CHECK_GL();
    return true;
}

/* XFB and both queries see complete input triangles, even if polygon
 * mode produces more edges, the provoking corner is clipped or all pixels
 * are culled. The stream is deliberately bound at a nonzero offset. */
static bool draw(const struct scene *s, const Corner *v, int n, GLfloat width)
{
    GLubyte initial[BYTES], output[BYTES];
    memset(initial, GUARD, sizeof(initial));
    TEST(n == 3 || n == 6);
    glUniform1f(s->width, width);
    glBufferData(GL_ARRAY_BUFFER, n*sizeof(Corner), v, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, s->stream);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, BYTES, initial, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, s->stream, PREFIX, BYTES-PREFIX-16);
    glBeginQuery(GL_PRIMITIVES_GENERATED, s->counters[0]);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s->counters[1]);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLES, 0, n);
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    glFinish();
    CHECK_GL();
    for (int i = 0; i < 2; ++i) {
        GLuint count = ~0u;
        glGetQueryObjectuiv(s->counters[i], GL_QUERY_RESULT, &count);
        TEST(count == (GLuint)n/3);
    }
    const void *mapped = glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, BYTES, GL_MAP_READ_BIT);
    TEST(mapped);
    memcpy(output, mapped, BYTES);
    TEST(glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER));
    CHECK_GL();
    for (int i = 0; i < n; ++i) {
        const GLfloat *p = v[i];
        const GLfloat row[] = {p[0],p[1],p[2],1.f, p[3],1.f-p[3],0.f,1.f, width};
        memcpy(initial + PREFIX + i*sizeof(row), row, sizeof(row));
    }
    for (size_t i = 0; i < BYTES; ++i) {
        if (output[i] != initial[i]) {
            fprintf(stderr, "Feedback byte %zu expected %02x got %02x\n", i, initial[i], output[i]);
            return false;
        }
    }
    return true;
}

enum color { BLUE, RED, GREEN, MAGENTA };
static bool pixel(Image image, int x, int y, enum color value)
{
    const GLubyte colors[][4] = {
        {0,0,255,255}, {255,0,0,255}, {0,255,0,255}, {255,0,255,255}
    };
    if (!memcmp(image[y][x], colors[value], 4))
        return true;
    const GLubyte *p = image[y][x];
    fprintf(stderr, "Pixel (%d,%d) expected color %d got %d,%d,%d,%d\n",
            x, y, value, p[0], p[1], p[2], p[3]);
    return false;
}
static bool read_image(Image image)
{
    memset(image, GUARD, sizeof(Image));
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, image);
    CHECK_GL();
    return true;
}
static bool empty(Image image)
{
    for (int y = 0; y < SIDE; ++y)
        for (int x = 0; x < SIDE; ++x)
            TEST(pixel(image, x, y, BLUE));
    return true;
}

static void clip(const struct scene *s, bool active)
{
    /* Keep the unused output positive as well when exercising canonical
     * clipping in isolation. The user distance bisects both slanted edges. */
    glUniform1f(s->limit, active ? 0.015625f : 2.f);
    if (active)
        glEnable(GL_CLIP_DISTANCE0);
    else
        glDisable(GL_CLIP_DISTANCE0);
}

/* GL 3.3 sections 2.19 and 3.6.3 clip the polygon before rasterizing its
 * boundary. This llvmpipe build can omit the new canonical-plane line as
 * a unit. Require all original edges and all user cut edges in both modes,
 * and never accept a partial or discolored line. The board must show all
 * six canonical boundaries too. */
static bool boundary(const struct scene *s, Image image, const char *plane, int x, int y,
                     int dx, int dy, int n)
{
    bool omitted = s->reference && plane && image[y][x][2] == 255;
    for (int i = 0; i < n; ++i) {
        int u = x + i*dx, v = y + i*dy;
        enum color want = omitted ? BLUE : RED;
        TEST(pixel(image, u, v, want));
        if (dy) {
            TEST(pixel(image, u < SIDE/2 ? 0 : SIDE-1, v, want));
        } else if (v == 1 || v == SIDE-2) {
            TEST(pixel(image, u, v == 1 ? 0 : SIDE-1, want));
        } else {
            TEST(pixel(image, u, v-1, want));
            TEST(pixel(image, u, v+1, want));
        }
    }
    if (omitted)
        printf("llvmpipe reference omitted the %s clipping edge\n", plane);
    return true;
}

static bool clipping(const struct scene *s)
{
    Image image;
    TEST(mode(GL_LINE));
    for (int k = 0; k < 3; ++k) {
        Corner v[3];
        memcpy(v, triangle, sizeof(v));
        if (k == 2)
            clip(s, true);
        else
            v[2][2] = k ? 2.f : -2.f;
        /* Each case removes the red provoking corner. Clipping creates
         * a horizontal edge at y=32.5 between x=20.5 and x=44.5. */
        glClear(GL_COLOR_BUFFER_BIT);
        TEST(draw(s, (const Corner *)v, 3, 5.f));
        TEST(read_image(image));
        TEST(boundary(s, image, k == 2 ? NULL : k ? "far" : "near", 25, 32, 1, 0, 15));
        TEST(pixel(image, 16, 24, RED));
        TEST(pixel(image, 48, 24, RED));
        for (int x = 25; x <= 39; ++x) {
            TEST(pixel(image, x, 26, BLUE));
            TEST(pixel(image, x, 39, BLUE));
        }
        TEST(pixel(image, 32, 8, RED));
        TEST(pixel(image, 32, 56, BLUE));
        clip(s, false);
    }
    /* The two surviving vertical boundaries fall exactly on x=0 or x=64.
     * Wide lines put interior samples safely away from endpoint rules. */
    glLineWidth(5.f);
    for (int right = 0; right <= 1; ++right) {
        const Corner v[] = {
            {0.f,-0.734375f,0.f,0.f}, {0.f,0.765625f,0.f,0.f},
            {right ? 2.f : -2.f,0.015625f,0.f,1.f}
        };
        glClear(GL_COLOR_BUFFER_BIT);
        TEST(draw(s, v, 3, 5.f));
        TEST(read_image(image));
        TEST(boundary(s, image, right ? "right" : "left", right ? 62 : 1, 26, 0, 1, 13));
        TEST(pixel(image, 32, 32, RED));
        TEST(pixel(image, right ? 48 : 16, 14, RED));
        TEST(pixel(image, right ? 48 : 16, 50, RED));
        for (int y = 26; y <= 38; ++y) {
            TEST(pixel(image, right ? 55 : 8, y, BLUE));
        }
    }
    /* Rotate the same geometry to exercise top and bottom clipping.
     * Keep the unused user plane strictly positive for the top case. */
    glUniform1f(s->limit, 3.f);
    for (int top = 0; top <= 1; ++top) {
        const Corner v[] = {
            {-0.734375f,0.f,0.f,0.f}, {0.765625f,0.f,0.f,0.f},
            {0.015625f,top ? 2.f : -2.f,0.f,1.f}
        };
        glClear(GL_COLOR_BUFFER_BIT);
        TEST(draw(s, v, 3, 5.f));
        TEST(read_image(image));
        TEST(boundary(s, image, top ? "top" : "bottom", 26, top ? 62 : 1, 1, 0, 13));
        TEST(pixel(image, 32, 32, RED));
        TEST(pixel(image, 14, top ? 48 : 16, RED));
        TEST(pixel(image, 50, top ? 48 : 16, RED));
        for (int x = 26; x <= 38; ++x)
            TEST(pixel(image, x, top ? 55 : 8, BLUE));
    }
    glLineWidth(3.f);
    clip(s, true);
    glUniform1f(s->limit, -2.f);
    glClear(GL_COLOR_BUFFER_BIT);
    TEST(draw(s, triangle, 3, 5.f));
    TEST(read_image(image) && empty(image));
    clip(s, false);
    return true;
}

static bool points(const struct scene *s)
{
    Image image;
    TEST(mode(GL_POINT));
    clip(s, true);
    for (int fixed = 0; fixed <= 1; ++fixed) {
        if (fixed)
            glDisable(GL_PROGRAM_POINT_SIZE);
        glClear(GL_COLOR_BUFFER_BIT);
        TEST(draw(s, triangle, 3, 7.f));
        TEST(read_image(image));
        /* Original endpoints and both new intersections must be points.
         * Fixed size affects coverage only. The feedback stream still
         * contains the programmed value for every input vertex. */
        const int xy[][2] = {{8,8},{56,8},{20,32},{44,32}};
        for (int i = 0; i < 4; ++i) {
            int x = xy[i][0], y = xy[i][1];
            TEST(pixel(image, x, y, RED));
            TEST(pixel(image, x+2, y, fixed ? BLUE : RED));
            TEST(pixel(image, x+5, y, BLUE));
        }
        TEST(pixel(image, 32, 8, BLUE));
        TEST(pixel(image, 32, 32, BLUE));
        TEST(pixel(image, 32, 56, BLUE));
    }
    glEnable(GL_PROGRAM_POINT_SIZE);
    clip(s, false);
    return true;
}

static bool facing(const struct scene *s)
{
    Image image;
    TEST(mode(GL_LINE));
    glEnable(GL_CULL_FACE);
    for (int i = 0; i < 6; ++i) {
        bool ccw = i < 3;
        GLenum side = i % 3 == 0 ? GL_BACK : i % 3 == 1 ? GL_FRONT : GL_FRONT_AND_BACK;
        bool visible = side == (ccw ? GL_BACK : GL_FRONT);
        glFrontFace(ccw ? GL_CCW : GL_CW);
        glCullFace(side);
        glClear(GL_COLOR_BUFFER_BIT);
        TEST(draw(s, triangle, 3, 5.f));
        TEST(read_image(image));
        if (visible) {
            TEST(pixel(image, 32, 8, RED));
            TEST(pixel(image, 32, 20, BLUE));
        } else
            TEST(empty(image));
    }
    glFrontFace(GL_CCW);
    glCullFace(GL_BACK);
    glDisable(GL_CULL_FACE);
    const Corner reversed[] = {
        {-0.734375f,-0.734375f,0.f,0.f},
        { 0.015625f, 0.765625f,0.f,1.f},
        { 0.765625f,-0.734375f,0.f,0.f}
    };
    clip(s, true);
    glClear(GL_COLOR_BUFFER_BIT);
    TEST(draw(s, reversed, 3, 5.f));
    TEST(read_image(image));
    TEST(pixel(image, 32, 32, GREEN));
    /* The first corner is outside the user plane. Every generated
     * vertex still inherits that original red provoking color. */
    const Corner first[] = {
        { 0.015625f, 0.765625f,0.f,1.f},
        {-0.734375f,-0.734375f,0.f,0.f},
        { 0.765625f,-0.734375f,0.f,0.f}
    };
    glProvokingVertex(GL_FIRST_VERTEX_CONVENTION);
    glClear(GL_COLOR_BUFFER_BIT);
    TEST(draw(s, first, 3, 5.f));
    TEST(read_image(image));
    TEST(boundary(s, image, NULL, 25, 32, 1, 0, 15));
    TEST(pixel(image, 32, 8, RED));
    TEST(pixel(image, 32, 56, BLUE));
    glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
    clip(s, false);
    return true;
}

static bool shared_edge(const struct scene *s)
{
    const Corner square[] = {
        {-0.734375f,-0.734375f,0.f,1.f}, {0.765625f,-0.734375f,0.f,1.f},
        {0.765625f,0.765625f,0.f,1.f}, {-0.734375f,-0.734375f,0.f,1.f},
        {0.765625f,0.765625f,0.f,1.f}, {-0.734375f,0.765625f,0.f,1.f}
    };
    Image image;
    TEST(mode(GL_LINE));
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_TRUE, GL_FALSE, GL_FALSE);
    TEST(draw(s, square, 6, 5.f));
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    TEST(read_image(image));
    for (int i = 16; i <= 48; ++i) {
        TEST(pixel(image, i, i, MAGENTA));
        TEST(pixel(image, i, i-5, BLUE));
        TEST(pixel(image, i, i+5, BLUE));
    }
    return true;
}

static bool offset(const struct scene *s)
{
    Image image;
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    for (int point = 0; point <= 1; ++point) {
        GLenum token = point ? GL_POLYGON_OFFSET_POINT : GL_POLYGON_OFFSET_LINE;
        for (int towards = 0; towards <= 1; ++towards) {
            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            TEST(mode(GL_FILL));
            glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
            TEST(draw(s, triangle, 3, 5.f));
            TEST(mode(point ? GL_POINT : GL_LINE));
            glProvokingVertex(GL_FIRST_VERTEX_CONVENTION);
            glPolygonOffset(0.f, towards ? -2048.f : 2048.f);
            glEnable(token);
            TEST(draw(s, triangle, 3, 5.f));
            glDisable(token);
            TEST(read_image(image));
            TEST(pixel(image, point ? 10 : 32, 9, towards ? GREEN : RED));
            TEST(pixel(image, 32, 20, RED));
        }
    }
    glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
    glDisable(GL_DEPTH_TEST);
    TEST(mode(GL_FILL));
    return true;
}

/* Each triangle receives its ID before culling and clipping. Cutting at
 * y=32.5 produces two trapezoids. Sample all four edges or all four
 * corners, including the two newly generated vertices on each polygon. */
static bool primitive_ids(struct scene *s)
{
    Corner v[] = {
        {-0.859375f,-0.734375f,0.f,1.f}, {-0.109375f,-0.734375f,0.f,1.f},
        {-0.484375f, 0.765625f,0.f,1.f}, { 0.140625f,-0.734375f,0.f,0.f},
        { 0.890625f,-0.734375f,0.f,0.f}, { 0.515625f, 0.765625f,0.f,0.f}
    };
    const int edges[][2] = {{16,8},{25,20},{16,32},{7,20}};
    const int points[][2] = {{4,8},{28,8},{22,32},{10,32}};
    const GLenum modes[] = {GL_LINE, GL_POINT, GL_FILL};
    glUseProgram(0);
    glDeleteProgram(s->program);
    TEST(program(s, id_fragment));
    clip(s, true);
    glEnable(GL_CULL_FACE);
    glFrontFace(GL_CCW);
    glCullFace(GL_BACK);
    for (int cull_first = 0; cull_first <= 1; ++cull_first) {
        if (cull_first) {
            Corner tmp;
            memcpy(tmp, v[0], sizeof(tmp));
            memcpy(v[0], v[1], sizeof(tmp));
            memcpy(v[1], tmp, sizeof(tmp));
        }
        for (size_t i = 0; i < sizeof(modes)/sizeof(modes[0]); ++i) {
            Image image;
            TEST(mode(modes[i]));
            glClear(GL_COLOR_BUFFER_BIT);
            TEST(draw(s, (const Corner *)v, 6, 5.f));
            TEST(read_image(image));
            for (int id = 0; id < 2; ++id) {
                enum color want = id ? RED : cull_first ? BLUE : GREEN;
                int base = 32*id;
                if (modes[i] != GL_FILL) {
                    const int (*samples)[2] = modes[i] == GL_POINT ? points : edges;
                    for (int j = 0; j < 4; ++j)
                        TEST(pixel(image, base + samples[j][0], samples[j][1], want));
                }
                TEST(pixel(image, base+16, 20, modes[i] == GL_FILL ? want : BLUE));
                TEST(pixel(image, base+16, 48, BLUE));
            }
        }
    }
    glDisable(GL_CULL_FACE);
    clip(s, false);
    return true;
}

static bool exercise(bool reference)
{
    struct scene s = {.reference=reference};
    bool ok = prepare(&s) && clipping(&s) && points(&s) && facing(&s) &&
              shared_edge(&s) && offset(&s) && primitive_ids(&s);
    glFinish();
    glUseProgram(0);
    glDeleteQueries(2, s.counters);
    glDeleteBuffers(1, &s.stream);
    glDeleteBuffers(1, &s.vbo);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteFramebuffers(1, &s.framebuffer);
    glDeleteRenderbuffers(1, &s.rgba);
    glDeleteRenderbuffers(1, &s.zs);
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

static int run(EGLDisplay display, bool reference)
{
    int result = 2;
    EGLenum api = EGL_OPENGL_API;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    const EGLint attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    const EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    const EGLint core[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
    };
    EGLConfig config = NULL;
    EGLint n = 0, client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api ||
        !eglChooseConfig(display, attrs, &config, 1, &n) || n != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, core);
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
        if (glGetError() || gl_major < 3 || (gl_major == 3 && gl_minor < 3) ||
            !integer(GL_CONTEXT_PROFILE_MASK, GL_CONTEXT_CORE_PROFILE_BIT))
            goto done;
    }
    printf("%s GL core vendor=%s renderer=%s\n",
           reference ? "CPU reference" : "G31 diagnostic", vendor, renderer);
    result = exercise(reference) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed polygon test (EGL 0x%04x)\n", eglGetError());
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
    if (!result)
        puts(reference ? "llvmpipe polygon reference passed" : "G31 diagnostic polygon readback passed");
    return result;
}
