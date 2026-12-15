/* PIPE-17. Public points, lines and simultaneous transform feedback on desktop 3.3 core and ES 3.2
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

enum { SIDE = 32, LO = 6, HI = 24, PREFIX = 12, BYTES = 384, GUARD = 0xa5 };
_Static_assert(sizeof(GLfloat) == 4, "32-bit feedback components");

/* Four exact pixel centers at (6.5,6.5), (24.5,6.5), (24.5,24.5),
 * (6.5,24.5). Vertex Z carries independent shader sizes 5,7,3,9. */
static const GLfloat positions[][3] = {
    {-0.59375f,-0.59375f,2.f}, {0.53125f,-0.59375f,3.f},
    {0.53125f,0.53125f,1.f}, {-0.59375f,0.53125f,4.f}
};
static const char vertex[] =
    "layout(location=0) in vec3 p;\n"
    "uniform float scale;\n"
    "void main(){\n"
    " gl_Position=vec4(p.xy,0.0,1.0);\n"
    " gl_PointSize=p.z*scale+1.0;\n"
    "}\n";
static const char point_fragment[] =
    "layout(location=0) out vec4 color;\n"
    "void main(){color=vec4(gl_PointCoord,0.0,1.0);}\n";
static const char line_fragment[] =
    "uniform vec4 ink;\n"
    "layout(location=0) out vec4 color;\n"
    "void main(){color=ink;}\n";

static const char flat_vertex[] =
    "layout(location=0) in vec3 p;\n"
    "uniform float scale;\n"
    "flat out vec4 tint;\n"
    "void main(){\n"
    " gl_Position=vec4(p.xy,0.0,1.0);\n"
    " gl_PointSize=p.z*scale+1.0;\n"
    " tint=vec4(p.z*0.25,p.xy*0.5+0.5,1.0);\n"
    "}\n";
static const char flat_fragment[] =
    "flat in vec4 tint;\n"
    "layout(location=0) out vec4 color;\n"
    "void main(){color=tint;}\n";

struct scene {
    bool es, reference;
    GLuint point, line, flat, vao, vbo, ebo, stream, counters[2];
};
typedef GLubyte Image[SIDE][SIDE][4];

static bool link_program(GLuint program, bool es, const char *vs, const char *fragment)
{
    TEST(program);
    for (int i = 0; i < 2; ++i) {
        const char *text[] = {
            es ? "#version 320 es\nprecision highp float;\n" : "#version 330 core\n",
            i ? fragment : vs
        };
        GLuint shader = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        TEST(shader);
        glShaderSource(shader, 2, text, NULL);
        glCompileShader(shader);
        GLint ok = 0;
        glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[1024] = {0};
            glGetShaderInfoLog(shader, sizeof(log), NULL, log);
            fprintf(stderr, "Stage %d failed: %s\n", i, log);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(program, shader);
        glDeleteShader(shader);
    }
    const char *names[] = {"gl_Position", "gl_PointSize", "tint"};
    glTransformFeedbackVaryings(program, vs == flat_vertex ? 3 : 2, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(program);
    GLint linked = 0;
    glGetProgramiv(program, GL_LINK_STATUS, &linked);
    if (!linked) {
        char log[1024] = {0};
        glGetProgramInfoLog(program, sizeof(log), NULL, log);
        fprintf(stderr, "Program failed: %s\n", log);
        return false;
    }
    char name[32] = {0};
    GLenum type = 0;
    GLsizei n = 0;
    GLint count = 0;
    glGetTransformFeedbackVarying(program, 1, sizeof(name), &n, &count, &type, name);
    TEST(n == 12 && !strcmp(name, "gl_PointSize") && type == GL_FLOAT && count == 1);
    glUseProgram(program);
    GLint scale = glGetUniformLocation(program, "scale");
    TEST(scale >= 0);
    glUniform1f(scale, 2.f);
    CHECK_GL();
    return true;
}

static bool prepare(struct scene *s)
{
    s->point = glCreateProgram();
    s->line = glCreateProgram();
    s->flat = glCreateProgram();
    TEST(link_program(s->flat, s->es, flat_vertex, flat_fragment));
    TEST(link_program(s->point, s->es, vertex, point_fragment));
    TEST(link_program(s->line, s->es, vertex, line_fragment));
    GLint ink = glGetUniformLocation(s->line, "ink");
    TEST(ink >= 0);
    glUniform4f(ink, 1.f, 0.f, 0.f, 0.f);
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(positions), positions, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 0, NULL);
    glGenBuffers(1, &s->ebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->ebo);
    const GLubyte elements[] = {99, 0, 1, s->es ? 255 : 17, 3, 2, 98, 0, 1, 3, 2};
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(elements), elements, GL_STATIC_DRAW);
    glGenBuffers(1, &s->stream);
    glGenQueries(2, s->counters);
    glViewport(0, 0, SIDE, SIDE);
    TEST(!glIsEnabled(GL_RASTERIZER_DISCARD));
    GLfloat range[2] = {0.f, 0.f};
    glGetFloatv(s->es ? 0x846d /* GL_ALIASED_POINT_SIZE_RANGE */ : GL_POINT_SIZE_RANGE, range);
    TEST(range[0] <= 1.f && range[1] >= 9.f);
    glGetFloatv(GL_ALIASED_LINE_WIDTH_RANGE, range);
    TEST(range[0] <= 1.f && range[1] >= 3.f);
    CHECK_GL();
    return true;
}

static bool begin_capture(const struct scene *s, GLenum mode)
{
    GLubyte initial[BYTES];
    memset(initial, GUARD, sizeof(initial));
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, s->stream);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof(initial), initial, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, s->stream, PREFIX, BYTES - PREFIX - 16);
    glBeginQuery(GL_PRIMITIVES_GENERATED, s->counters[0]);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s->counters[1]);
    glBeginTransformFeedback(mode);
    CHECK_GL();
    return true;
}

static bool end_capture(const struct scene *s, GLuint primitives, const int *order, int vertices,
                        bool flat, const int *reference_order)
{
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    glFinish();
    CHECK_GL();
    for (int i = 0; i < 2; ++i) {
        GLuint n = ~0u;
        glGetQueryObjectuiv(s->counters[i], GL_QUERY_RESULT, &n);
        TEST(n == primitives);
    }
    GLubyte bytes[BYTES], expected[BYTES];
    const void *map = glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, BYTES, GL_MAP_READ_BIT);
    TEST(map);
    memcpy(bytes, map, sizeof(bytes));
    TEST(glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER) == GL_TRUE);
    CHECK_GL();
    size_t stride = (flat ? 9u : 5u)*sizeof(GLfloat);
    for (;;) {
        memset(expected, GUARD, BYTES);
        for (int i = 0; i < vertices; ++i) {
            const GLfloat *p = positions[order[i]];
            const GLfloat row[] = {p[0], p[1], 0.f, 1.f, 1.f + p[2]*2.f,
                                   p[2]*0.25f, p[0]*0.5f+0.5f, p[1]*0.5f+0.5f, 1.f};
            size_t offset = PREFIX + i*stride;
            TEST(offset + stride <= BYTES);
            memcpy(expected + offset, row, stride);
        }
        if (!memcmp(bytes, expected, BYTES))
            return true;
        if (!s->reference || !reference_order)
            break;
        /* llvmpipe FIRST can cyclically rotate individual triangles. Keep
         * the same winding and primitive order, and check all raw attributes
         * for that exact permutation. The board must preserve input order. */
        order = reference_order;
        reference_order = NULL;
        puts("llvmpipe FIRST rotated triangle feedback vertices");
    }
    for (int i = 0; i < BYTES; ++i) {
        if (bytes[i] != expected[i]) {
            fprintf(stderr, "Feedback byte %d expected %02x got %02x\n", i, expected[i], bytes[i]);
            return false;
        }
    }
    CHECK_GL();
    return true;
}

static bool read_image(Image image)
{
    memset(image, GUARD, sizeof(Image));
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, image);
    CHECK_GL();
    return true;
}

static bool pixel(Image image, int x, int y, int r, int g, int b, int a)
{
    const GLubyte *p = image[y][x];
    if (abs(p[0]-r) <= 1 && abs(p[1]-g) <= 1 && abs(p[2]-b) <= 1 && abs(p[3]-a) <= 1)
        return true;
    fprintf(stderr, "Pixel (%d,%d) expected %d,%d,%d,%d got %d,%d,%d,%d\n",
            x, y, r, g, b, a, p[0], p[1], p[2], p[3]);
    return false;
}

static bool points(const struct scene *s, bool lower_left, bool programmable, bool clipped)
{
    glUseProgram(s->point);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    if (!s->es) {
        glPointParameteri(GL_POINT_SPRITE_COORD_ORIGIN, lower_left ? GL_LOWER_LEFT : GL_UPPER_LEFT);
        TEST(integer(GL_POINT_SPRITE_COORD_ORIGIN, lower_left ? GL_LOWER_LEFT : GL_UPPER_LEFT));
        if (programmable)
            glEnable(GL_PROGRAM_POINT_SIZE);
        else {
            glDisable(GL_PROGRAM_POINT_SIZE);
            glPointSize(3.f);
            glPointSize(0.f);
            TEST(glGetError() == GL_INVALID_VALUE);
            TEST(integer(GL_POINT_SIZE, 3));
        }
        TEST(glIsEnabled(GL_PROGRAM_POINT_SIZE) == programmable);
    }
    CHECK_GL();
    GLenum token = s->es ? GL_PRIMITIVE_RESTART_FIXED_INDEX : GL_PRIMITIVE_RESTART;
    if (clipped) {
        if (!s->es)
            glPrimitiveRestartIndex(17);
        glEnable(token);
        glScissor(LO, 0, 10, 16);
        glEnable(GL_SCISSOR_TEST);
    }
    TEST(begin_capture(s, GL_POINTS));
    if (clipped)
        glDrawElements(GL_POINTS, 5, GL_UNSIGNED_BYTE, (const void *)(uintptr_t)1);
    else
        glDrawArrays(GL_POINTS, 0, 4);
    {
        /* Scissor and the desktop fixed-size override affect rasterization.
         * Feedback still receives each vertex's unmodified shader output. */
        const int order[] = {0, 1, 2, 3}, split[] = {0, 1, 3, 2};
        TEST(end_capture(s, 4, clipped ? split : order, 4, false, NULL));
    }
    if (clipped) {
        glDisable(GL_SCISSOR_TEST);
        glDisable(token);
    }
    Image image;
    TEST(read_image(image));
    /* ReadPixels rows run bottom to top. The default point coordinate
     * origin is upper left, independent of the attachment's storage order. */
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            int i = y < 16 ? (x < 16 ? 0 : 1) : (x < 16 ? 3 : 2);
            int dx = x - (x < 16 ? LO : HI);
            int dy = y - (y < 16 ? LO : HI);
            int size = programmable ? 1 + 2*(int)positions[i][2] : 3;
            bool outside = clipped && (x < LO || x >= LO + 10 || y >= 16);
            if (outside || abs(dx) > size/2 || abs(dy) > size/2)
                TEST(pixel(image, x, y, 0, 0, 255, 255));
            else {
                int r = (255 * (size + 2*dx) + size) / (2*size);
                int g = (255 * (size + (lower_left ? 2 : -2)*dy) + size) / (2*size);
                TEST(pixel(image, x, y, r, g, 0, 255));
            }
        }
    }
    return true;
}

static bool lines(const struct scene *s, GLenum mode, bool restart, int width)
{
    glUseProgram(s->line);
    glClearColor(0.f, 1.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glColorMask(GL_TRUE, GL_FALSE, GL_TRUE, GL_FALSE);
    glLineWidth((GLfloat)width);
    glLineWidth(0.f);
    TEST(glGetError() == GL_INVALID_VALUE);
    TEST(integer(GL_LINE_WIDTH, width));
    GLenum token = s->es ? GL_PRIMITIVE_RESTART_FIXED_INDEX : GL_PRIMITIVE_RESTART;
    if (restart) {
        if (!s->es)
            glPrimitiveRestartIndex(17);
        glEnable(token);
    }
    TEST(begin_capture(s, GL_LINES));
    if (restart)
        glDrawElements(mode, 5, GL_UNSIGNED_BYTE, (const void *)(uintptr_t)1);
    else
        glDrawArrays(mode, 0, 4);
    const int pairs[] = {0, 1, 2, 3};
    const int split[] = {0, 1, 3, 2};
    const int loop[] = {0, 1, 1, 2, 2, 3, 3, 0};
    int n = restart || mode == GL_LINES ? 2 : (mode == GL_LINE_LOOP ? 4 : 3);
    TEST(end_capture(s, (GLuint)n, restart ? split : mode == GL_LINES ? pairs : loop, 2*n, false, NULL));
    if (restart)
        glDisable(token);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    Image image;
    TEST(read_image(image));
    /* Avoid endpoint ownership differences. Check every interior row,
     * both borders and the absent connections at a restart marker. */
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            bool near_x = abs(x - LO) <= 2 || abs(x - HI) <= 2;
            bool near_y = abs(y - LO) <= 2 || abs(y - HI) <= 2;
            if (near_x && near_y)
                continue;
            bool drawn = x > LO && x < HI && (abs(y-LO) <= width/2 || abs(y-HI) <= width/2);
            if (y > LO && y < HI && !restart && mode != GL_LINES)
                drawn |= abs(x-HI) <= width/2 || (mode == GL_LINE_LOOP && abs(x-LO) <= width/2);
            TEST(pixel(image, x, y, drawn ? 255 : 0, 255, drawn ? 0 : 255, 255));
        }
    }
    return true;
}

static bool flat_pixel(Image image, int x, int y, int v)
{
    int r = (255 * (int)positions[v][2] + 2) / 4;
    int g = v == 0 || v == 3 ? 52 : 195;
    int b = v == 0 || v == 1 ? 52 : 195;
    return pixel(image, x, y, r, g, b, 255);
}

static bool flat_case(const struct scene *s, GLenum mode, bool first)
{
    glUseProgram(s->flat);
    glClearColor(0.f, 0.f, 0.f, 0.f);
    glClear(GL_COLOR_BUFFER_BIT);
    if (!s->es) {
        GLenum convention = first ? GL_FIRST_VERTEX_CONVENTION : GL_LAST_VERTEX_CONVENTION;
        glProvokingVertex(convention);
        TEST(integer(GL_PROVOKING_VERTEX, (GLint)convention));
    }
    const bool lines = mode == GL_LINE_LOOP || mode == GL_LINE_STRIP;
    if (lines)
        glLineWidth(3.f);
    TEST(begin_capture(s, lines ? GL_LINES : GL_TRIANGLES));
    if (mode == GL_TRIANGLE_STRIP)
        glDrawElements(mode, 4, GL_UNSIGNED_BYTE, (const void *)(uintptr_t)7);
    else
        glDrawArrays(mode, 0, 4);

    /* Flat shading affects only the fragment input. Captured values and
     * primitive order are checked separately against the vertex stream. */
    const int loop[] = {0,1,1,2,2,3,3,0};
    const int strip[] = {0,1,3,3,1,2};
    const int fan[] = {0,1,2,0,2,3};
    if (lines) {
        int n = mode == GL_LINE_LOOP ? 4 : 3;
        TEST(end_capture(s, (GLuint)n, loop, 2*n, true, NULL));
    } else {
        const int first_strip[] = {0,1,3,1,2,3};
        const int first_fan[] = {1,2,0,2,3,0};
        const int *rotated = mode == GL_TRIANGLE_STRIP ? first_strip : first_fan;
        TEST(end_capture(s, 2, mode == GL_TRIANGLE_STRIP ? strip : fan, 6,
                         true, first ? rotated : NULL));
    }
    Image image;
    TEST(read_image(image));
    TEST(pixel(image, 0, 0, 0, 0, 0, 0));
    if (lines) {
        const int x[] = {15, HI, 15, LO}, y[] = {LO, 15, HI, 15};
        for (int i = 0; i < 4; ++i) {
            if (i == 3 && mode != GL_LINE_LOOP)
                TEST(pixel(image, x[i], y[i], 0, 0, 0, 0));
            else
                TEST(flat_pixel(image, x[i], y[i], first ? i : (i+1)%4));
        }
    } else {
        /* Sample interior pixels on both sides of the shared diagonal. */
        for (int y = LO + 2; y < HI - 1; ++y) {
            for (int x = LO + 2; x < HI - 1; ++x) {
                bool strip_mode = mode == GL_TRIANGLE_STRIP;
                int edge = strip_mode ? x+y-LO-HI : y-x;
                if (abs(edge) < 2)
                    continue;
                int i = edge > 0;
                int v = strip_mode ? (first ? i : 3-i) : (first ? i+1 : i+2);
                TEST(flat_pixel(image, x, y, v));
            }
        }
    }
    return true;
}

static bool flat_shading(const struct scene *s)
{
    const GLenum modes[] = {GL_LINE_STRIP, GL_LINE_LOOP, GL_TRIANGLE_STRIP, GL_TRIANGLE_FAN};
    for (size_t i = 0; i < sizeof(modes)/sizeof(modes[0]); ++i) {
        TEST(flat_case(s, modes[i], false));
        if (!s->es)
            TEST(flat_case(s, modes[i], true));
    }
    if (!s->es)
        glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
    CHECK_GL();
    return true;
}

static const char depth_vertex[] =
    "layout(location=0) in vec3 p;\n"
    "uniform float scale;\n"
    "void main(){\n"
    " gl_Position=vec4(p,1.0);\n"
    " gl_PointSize=scale*2.0+1.0;\n"
    "}\n";

struct depth_scene {
    GLuint draw, resolve, color, zs, resolved;
    GLint ink;
    int samples;
};

static bool storage(GLuint *name, GLenum attachment, GLenum format, int samples)
{
    glGenRenderbuffers(1, name);
    TEST(*name);
    glBindRenderbuffer(GL_RENDERBUFFER, *name);
    if (samples)
        glRenderbufferStorageMultisample(GL_RENDERBUFFER, samples, format, SIDE, SIDE);
    else
        glRenderbufferStorage(GL_RENDERBUFFER, format, SIDE, SIDE);
    GLint actual = -1;
    glGetRenderbufferParameteriv(GL_RENDERBUFFER, GL_RENDERBUFFER_SAMPLES, &actual);
    TEST(actual == samples);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, attachment, GL_RENDERBUFFER, *name);
    CHECK_GL();
    return true;
}

static bool depth_targets(struct depth_scene *d)
{
    if (d->samples) {
        glGenFramebuffers(1, &d->resolve);
        TEST(d->resolve);
        glBindFramebuffer(GL_FRAMEBUFFER, d->resolve);
        TEST(storage(&d->resolved, GL_COLOR_ATTACHMENT0, GL_RGBA8, 0));
        TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    }
    glGenFramebuffers(1, &d->draw);
    TEST(d->draw);
    glBindFramebuffer(GL_FRAMEBUFFER, d->draw);
    TEST(storage(&d->color, GL_COLOR_ATTACHMENT0, GL_RGBA8, d->samples));
    TEST(storage(&d->zs, GL_DEPTH_STENCIL_ATTACHMENT, GL_DEPTH24_STENCIL8, d->samples));
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    TEST(integer(GL_SAMPLES, d->samples));
    TEST(integer(GL_SAMPLE_BUFFERS, d->samples != 0));
    return true;
}

static bool read_depth_color(const struct depth_scene *d, Image image)
{
    if (d->samples) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, d->resolve);
        glBlitFramebuffer(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, d->resolve);
    }
    TEST(read_image(image));
    glBindFramebuffer(GL_FRAMEBUFFER, d->draw);
    CHECK_GL();
    return true;
}

static bool bias(bool enabled, GLfloat factor, GLfloat units)
{
    glPolygonOffset(factor, units);
    if (enabled)
        glEnable(GL_POLYGON_OFFSET_FILL);
    else
        glDisable(GL_POLYGON_OFFSET_FILL);
    GLfloat slope = -99.f, constant = -99.f;
    glGetFloatv(GL_POLYGON_OFFSET_FACTOR, &slope);
    glGetFloatv(GL_POLYGON_OFFSET_UNITS, &constant);
    TEST(slope == factor && constant == units);
    TEST(glIsEnabled(GL_POLYGON_OFFSET_FILL) == enabled);
    CHECK_GL();
    return true;
}

static void reset_depth(GLfloat z)
{
    const GLfloat blue[] = {0.f, 0.f, 1.f, 1.f};
    glClearBufferfv(GL_COLOR, 0, blue);
    glClearBufferfi(GL_DEPTH_STENCIL, 0, z, 37);
}

static bool coplanar(const struct depth_scene *d)
{
    /* The first triangle has constant window z=1/2. The second has
     * dz/dx=1/64. Reuse the very same vertices for each red/green pair.
     * With LESS, either a positive bias on red or a negative bias on
     * green must let green pass. An equal-depth pass must stay red. */
    const struct {
        int first;
        GLfloat factor, units;
        bool offset_red, green_wins;
    } cases[] = {
        {0,  0.f,    0.f, false, false},
        {0,  0.f,  128.f, false, false},
        {0,  0.f, -128.f, false, true},
        {0,  0.f,  128.f, true,  true},
        {0, -2.f,    0.f, false, false},
        {3,  0.f,    0.f, false, false},
        {3,  2.f,    0.f, false, false},
        {3, -2.f,    0.f, false, true},
        {3,  2.f,    0.f, true,  true},
        {3,  0.f, -128.f, false, true}
    };
    for (size_t i = 0; i < sizeof(cases)/sizeof(cases[0]); ++i) {
        reset_depth(1.f);
        TEST(bias(cases[i].offset_red, cases[i].factor, cases[i].units));
        glUniform4f(d->ink, 1.f, 0.f, 0.f, 1.f);
        glDrawArrays(GL_TRIANGLES, cases[i].first, 3);
        TEST(bias(!cases[i].offset_red, cases[i].factor, cases[i].units));
        glUniform4f(d->ink, 0.f, 1.f, 0.f, 1.f);
        glDrawArrays(GL_TRIANGLES, cases[i].first, 3);
        TEST(bias(false, 0.f, 0.f));
        Image image;
        TEST(read_depth_color(d, image));
        for (int y = 0; y < SIDE; ++y) {
            for (int x = 0; x < SIDE; ++x) {
                /* The diagonal has sample-dependent coverage. */
                if (abs(x+y+1-SIDE) <= 1)
                    continue;
                bool inside = x+y+1 < SIDE;
                bool green = inside && cases[i].green_wins;
                if (!pixel(image, x, y, inside && !green ? 255 : 0, green ? 255 : 0,
                           inside ? 0 : 255, 255)) {
                    fprintf(stderr, "Polygon offset %d samples case %zu, factor %g units %g\n",
                            d->samples, i, (double)cases[i].factor, (double)cases[i].units);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool independent_points_and_lines(const struct depth_scene *d, bool es)
{
    if (!es) {
        glEnable(GL_PROGRAM_POINT_SIZE);
        glEnable(GL_POLYGON_OFFSET_POINT);
        glEnable(GL_POLYGON_OFFSET_LINE);
        TEST(glIsEnabled(GL_POLYGON_OFFSET_POINT) && glIsEnabled(GL_POLYGON_OFFSET_LINE));
    }
    glLineWidth(3.f);
    for (int i = 0; i < 2; ++i) {
        /* These independent primitives differ from clear depth by exactly
         * 2^-16. Applying the polygon bias would reverse both decisions. */
        bool visible = i == 0;
        reset_depth(0.5f);
        TEST(bias(true, visible ? 1.f : -1.f, visible ? 4096.f : -4096.f));
        glUniform4f(d->ink, 1.f, 0.f, 0.f, 1.f);
        glDrawArrays(GL_POINTS, 6+3*i, 1);
        glUniform4f(d->ink, 0.f, 1.f, 0.f, 1.f);
        glDrawArrays(GL_LINES, 7+3*i, 2);
        Image image;
        TEST(read_depth_color(d, image));
        TEST(pixel(image, LO, LO, visible ? 255 : 0, 0, visible ? 0 : 255, 255));
        TEST(pixel(image, LO+1, LO-1, visible ? 255 : 0, 0, visible ? 0 : 255, 255));
        for (int x = LO+2; x <= HI-2; ++x)
            TEST(pixel(image, x, HI, 0, visible ? 255 : 0, visible ? 0 : 255, 255));
        TEST(pixel(image, LO, LO+4, 0, 0, 255, 255));
        TEST(pixel(image, 15, HI-3, 0, 0, 255, 255));
    }
    if (!es) {
        glDisable(GL_POLYGON_OFFSET_POINT);
        glDisable(GL_POLYGON_OFFSET_LINE);
        glDisable(GL_PROGRAM_POINT_SIZE);
    }
    return bias(false, 0.f, 0.f);
}

static bool polygon_offset(const struct scene *s)
{
    const GLfloat step = 1.f / 32768.f;
    const GLfloat vertices[][3] = {
        {-1.f,-1.f,0.f}, {1.f,-1.f,0.f}, {-1.f,1.f,0.f},
        {-1.f,-1.f,-0.5f}, {1.f,-1.f,0.5f}, {-1.f,1.f,-0.5f},
        {-0.59375f,-0.59375f,-step}, {-0.59375f,0.53125f,-step}, {0.53125f,0.53125f,-step},
        {-0.59375f,-0.59375f, step}, {-0.59375f,0.53125f, step}, {0.53125f,0.53125f, step},
    };
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    GLuint program = glCreateProgram();
    bool ok = link_program(program, s->es, depth_vertex, line_fragment);
    GLint ink = ok ? glGetUniformLocation(program, "ink") : -1;
    ok = ok && ink >= 0;
    glDepthFunc(GL_LESS);
    glDepthMask(GL_TRUE);
    glEnable(GL_DEPTH_TEST);
    TEST(glIsEnabled(GL_DEPTH_TEST));
    for (int samples = 0; ok && samples <= 4; samples += 4) {
        struct depth_scene d = {.ink=ink, .samples=samples};
        ok = depth_targets(&d) && coplanar(&d) && independent_points_and_lines(&d, s->es);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &d.draw);
        glDeleteFramebuffers(1, &d.resolve);
        glDeleteRenderbuffers(1, &d.color);
        glDeleteRenderbuffers(1, &d.zs);
        glDeleteRenderbuffers(1, &d.resolved);
    }
    glDisable(GL_DEPTH_TEST);
    glUseProgram(0);
    glDeleteProgram(program);
    CHECK_GL();
    return ok;
}

static bool exercise(bool es, bool reference)
{
    struct scene s = {.es=es, .reference=reference};
    bool ok = prepare(&s) && points(&s, false, true, false) && points(&s, false, true, true) &&
              (es || (points(&s, true, true, false) && points(&s, false, false, false))) &&
              lines(&s, GL_LINES, false, 1) && lines(&s, GL_LINE_STRIP, false, 3) &&
              lines(&s, GL_LINE_LOOP, false, 3) && lines(&s, GL_LINE_STRIP, true, 3) &&
              flat_shading(&s) && polygon_offset(&s);
    glFinish();
    glUseProgram(0);
    glDeleteQueries(2, s.counters);
    glDeleteBuffers(1, &s.stream);
    glDeleteBuffers(1, &s.ebo);
    glDeleteBuffers(1, &s.vbo);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteProgram(s.line);
    glDeleteProgram(s.flat);
    glDeleteProgram(s.point);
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
    result = exercise(es, reference) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s primitive test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts(reference ? "llvmpipe primitives reference passed" : "G31 diagnostic primitives readback passed");
    return result;
}
