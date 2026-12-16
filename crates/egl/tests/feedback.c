/* PIPE-17. Vertex-only and simultaneous transform feedback on desktop 3.3 core and ES 3.2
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

enum { SIDE = 16, FIELDS = 4, WORDS = 10, BUFFER_BYTES = 1024, GUARD = 0xa5 };
_Static_assert(sizeof(GLfloat) == 4, "32-bit transform feedback components");
static const char *const names[FIELDS] = {"scalar", "gl_Position", "coord", "tri"};
static const int widths[FIELDS] = {1, 4, 2, 3};
static const int starts[FIELDS] = {0, 1, 5, 7};
static const GLenum types[FIELDS] = {GL_FLOAT, GL_FLOAT_VEC4, GL_FLOAT_VEC2, GL_FLOAT_VEC3};
static const GLfloat points[][2] = {
    {-1.f,-1.f}, {1.f,-1.f}, {-1.f,1.f}, {1.f,1.f},
    {0.f,0.f}, {0.75f,0.25f}, {-0.5f,0.75f}, {-0.75f,-0.5f}
};
static const GLfloat shifted[4] = {0.25f, -0.5f, 0.25f, 1.f};
static const GLfloat identity[4] = {0.f, 0.f, 0.f, 0.f};
static const char vertex[] =
    "layout(location=0) in vec2 position;\n"
    "uniform vec4 shift;\n"
    "out vec2 coord;\n"
    "out vec3 tri;\n"
    "out float scalar;\n"
    "void main(){\n"
    " coord=position.yx;\n"
    " tri=vec3(position,1.0)*shift.xyz;\n"
    " scalar=position.x+shift.w;\n"
    " gl_Position=vec4(position,0.0,1.0)+shift;\n"
    "}\n";
static const char fragment[] =
    "layout(location=0) out vec4 color;\n"
    "void main(){ color=vec4(1.0,0.0,0.0,1.0); }\n";

struct scene {
    bool es;
    GLuint interleaved, separate, raster, vao, vbo, ebo;
    GLuint streams[FIELDS], parked, queries[2], objects[2];
};

static bool link_program(GLuint p, bool es, GLenum layout, bool raster)
{
    TEST(p);
    /* These ES programs are not separable. They link a side-effect-free
     * fragment stage even when rasterizer discard prevents its execution. */
    for (int i = 0; i < (es || raster ? 2 : 1); ++i) {
        const char *parts[] = {
            es ? "#version 320 es\nprecision highp float;\n" : "#version 330 core\n",
            i ? fragment : vertex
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
            fprintf(stderr, "Feedback stage %d compilation failed %s\n", i, log);
            glDeleteShader(shader);
            return false;
        }
        glAttachShader(p, shader);
        glDeleteShader(shader);
    }
    glTransformFeedbackVaryings(p, FIELDS, names, layout);
    glLinkProgram(p);
    GLint value = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &value);
    if (!value) {
        char log[1024] = {0};
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fprintf(stderr, "Feedback link failed %s\n", log);
        return false;
    }
    glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_BUFFER_MODE, &value);
    TEST((GLenum)value == layout);
    glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_VARYINGS, &value);
    TEST(value == FIELDS);
    glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH, &value);
    TEST(value == (GLint)sizeof("gl_Position"));
    for (int i = 0; i < FIELDS; ++i) {
        char name[64] = {0};
        GLsizei length = -1, count = -1;
        GLenum type = 0;
        glGetTransformFeedbackVarying(p, i, sizeof(name), &length, &count, &type, name);
        TEST(count == 1 && type == types[i]);
        TEST(length == (GLsizei)strlen(names[i]) && !strcmp(name, names[i]));
    }
    CHECK_GL();
    return true;
}

static bool prepare(struct scene *s)
{
    s->interleaved = glCreateProgram();
    s->separate = glCreateProgram();
    s->raster = glCreateProgram();
    TEST(link_program(s->interleaved, s->es, GL_INTERLEAVED_ATTRIBS, false));
    TEST(link_program(s->separate, s->es, GL_SEPARATE_ATTRIBS, false));
    TEST(link_program(s->raster, s->es, GL_INTERLEAVED_ATTRIBS, true));
    glGenVertexArrays(1, &s->vao);
    glGenBuffers(1, &s->vbo);
    glGenBuffers(1, &s->ebo);
    glGenBuffers(FIELDS, s->streams);
    glGenBuffers(1, &s->parked);
    glGenQueries(2, s->queries);
    TEST(s->vao && s->vbo && s->ebo && s->parked && s->queries[0] && s->queries[1]);
    if (!s->es) {
        GLint generated = 0, written = 0;
        glGetQueryiv(GL_PRIMITIVES_GENERATED, GL_QUERY_COUNTER_BITS, &generated);
        glGetQueryiv(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, GL_QUERY_COUNTER_BITS, &written);
        TEST(generated >= 32 && written >= 32);
    }
    glBindVertexArray(s->vao);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(points), points, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(points[0]), NULL);
    glEnableVertexAttribArray(0);
    /* The first and final elements guard the actual byte-index range.
     * Desktop uses a programmable restart at 3, ES uses fixed 0xff. */
    const GLubyte indices[] = {7, 4, 5, 6, s->es ? 255 : 3, 7, 0, 5};
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
    glViewport(0, 0, SIDE, SIDE);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_RASTERIZER_DISCARD);
    TEST(glIsEnabled(GL_RASTERIZER_DISCARD));
    CHECK_GL();
    return true;
}

static bool use(GLuint program, const GLfloat shift[4])
{
    glUseProgram(program);
    GLint location = glGetUniformLocation(program, "shift");
    TEST(location >= 0);
    glUniform4f(location, shift[0], shift[1], shift[2], shift[3]);
    CHECK_GL();
    return true;
}

static unsigned prefix(int slot)
{
    return 12 + 8 * slot;
}

static bool bind_range(GLuint buffer, int slot, int width, int vertices)
{
    GLubyte bytes[BUFFER_BYTES];
    memset(bytes, GUARD, sizeof(bytes));
    GLintptr offset = prefix(slot);
    GLsizeiptr size = vertices * width * sizeof(GLfloat);
    TEST(buffer && offset + size < BUFFER_BYTES);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buffer);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, sizeof(bytes), bytes, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, slot, buffer, offset, size);
    GLint name = 0;
    GLint64 actual = -1, capacity = -1;
    glGetIntegeri_v(GL_TRANSFORM_FEEDBACK_BUFFER_BINDING, slot, &name);
    glGetInteger64i_v(GL_TRANSFORM_FEEDBACK_BUFFER_START, slot, &actual);
    glGetInteger64i_v(GL_TRANSFORM_FEEDBACK_BUFFER_SIZE, slot, &capacity);
    CHECK_GL();
    TEST((GLuint)name == buffer && actual == offset && capacity == size);
    return true;
}

/* The two query objects keep fixed targets across all cases. */
static void count_begin(const struct scene *s)
{
    glBeginQuery(GL_PRIMITIVES_GENERATED, s->queries[0]);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s->queries[1]);
}

static bool count_end(const struct scene *s, const char *label, GLuint generated, GLuint written)
{
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    CHECK_GL();
    GLuint count[2] = {~0u, ~0u};
    for (int i = 0; i < 2; ++i) {
        GLuint ready = 0;
        glGetQueryObjectuiv(s->queries[i], GL_QUERY_RESULT, &count[i]);
        glGetQueryObjectuiv(s->queries[i], GL_QUERY_RESULT_AVAILABLE, &ready);
        CHECK_GL();
        TEST(ready == GL_TRUE);
    }
    if (count[0] != generated || count[1] != written) {
        fprintf(stderr, "%s generated/written expected %u/%u got %u/%u\n",
                label, generated, written, count[0], count[1]);
        return false;
    }
    return true;
}

/* names[] deliberately differs from declaration order. The clip-space
 * result has non-unit w and must not be divided or scaled by the viewport. */
static void expected(int index, const GLfloat shift[4], GLfloat out[WORDS])
{
    GLfloat x = points[index][0], y = points[index][1];
    const GLfloat row[WORDS] = {
        x + shift[3], x + shift[0], y + shift[1], shift[2], 1.f + shift[3],
        y, x, x * shift[0], y * shift[1], shift[2]
    };
    memcpy(out, row, sizeof(row));
}

static bool check(const char *label, GLuint buffer, int slot, bool separate,
                  const int *order, int n, const GLfloat shift[4])
{
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, buffer);
    const void *map = glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, BUFFER_BYTES, GL_MAP_READ_BIT);
    TEST(map);
    GLubyte bytes[BUFFER_BYTES];
    memcpy(bytes, map, sizeof(bytes));
    TEST(glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER) == GL_TRUE);
    CHECK_GL();
    int width = separate ? widths[slot] : WORDS;
    int base = separate ? starts[slot] : 0;
    size_t start = prefix(slot), end = start + n * width * sizeof(GLfloat);
    TEST(end <= sizeof(bytes));
    for (size_t at = 0; at < sizeof(bytes); ++at) {
        if ((at < start || at >= end) && bytes[at] != GUARD) {
            fprintf(stderr, "%s slot %d overwrote guard byte %zu\n", label, slot, at);
            return false;
        }
    }
    for (int i = 0; i < n; ++i) {
        GLfloat row[WORDS];
        expected(order[i], shift, row);
        for (int lane = 0; lane < width; ++lane) {
            GLfloat got;
            memcpy(&got, bytes + start + (i * width + lane) * sizeof(got), sizeof(got));
            GLfloat want = row[base + lane];
            if (!(got >= want - 0.00001f && got <= want + 0.00001f)) {
                fprintf(stderr, "%s slot %d vertex %d input %d lane %d expected %g got %g\n",
                        label, slot, i, order[i], lane, (double)want, (double)got);
                return false;
            }
        }
    }
    return true;
}

static bool triangles(const struct scene *s)
{
    TEST(use(s->interleaved, shifted));
    TEST(bind_range(s->streams[0], 0, WORDS, 15));
    count_begin(s);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glDrawArrays(GL_TRIANGLE_FAN, 4, 4);
    glEndTransformFeedback();
    TEST(count_end(s, "strip and fan", 4, 4));
    const int expanded[] = {0,1,2,2,1,3, 4,5,6,4,6,7};
    return check("strip and fan", s->streams[0], 0, false, expanded, 12, shifted);
}

static bool lines(const struct scene *s)
{
    TEST(use(s->separate, shifted));
    for (int i = 0; i < FIELDS; ++i)
        TEST(bind_range(s->streams[i], i, widths[i], 8));
    GLenum restart = s->es ? GL_PRIMITIVE_RESTART_FIXED_INDEX : GL_PRIMITIVE_RESTART;
    if (!s->es)
        glPrimitiveRestartIndex(3);
    glEnable(restart);
    count_begin(s);
    glBeginTransformFeedback(GL_LINES);
    glDrawElements(GL_LINE_STRIP, 6, GL_UNSIGNED_BYTE, (const void *)(uintptr_t)1);
    glEndTransformFeedback();
    glDisable(restart);
    TEST(count_end(s, "indexed restart", 3, 3));
    const int order[] = {4,5,5,6,7,0};
    for (int i = 0; i < FIELDS; ++i)
        TEST(check("indexed restart", s->streams[i], i, true, order, 6, shifted));
    return true;
}

static bool ranges(const struct scene *s)
{
    TEST(use(s->interleaved, shifted));
    TEST(bind_range(s->streams[0], 0, WORDS, 8));
    const GLushort indices[] = {65535, 0, 1, 2, 3, 2, 4, 65535};
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
    CHECK_GL();
    count_begin(s);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawRangeElements(GL_TRIANGLES, 0, 2, 3, GL_UNSIGNED_SHORT, (const void *)(uintptr_t)2);
    /* The supplied interval covers 3,2,4 before subtracting one. */
    glDrawRangeElementsBaseVertex(GL_TRIANGLES, 2, 4, 3, GL_UNSIGNED_SHORT,
                                  (const void *)(uintptr_t)8, -1);
    glEndTransformFeedback();
    TEST(count_end(s, "range and base vertex", 2, 2));
    const int order[] = {0,1,2,2,1,3};
    return check("range and base vertex", s->streams[0], 0, false, order, 6, shifted);
}

/* Desktop 3.3. Each strip starts afresh. An empty middle draw consumes
 * its own ordinal, without shifting any later offset or signed base. */
static bool multi_draw(const struct scene *s)
{
    TEST(use(s->interleaved, shifted));
    TEST(bind_range(s->streams[0], 0, WORDS, 20));
    const GLint first[] = {0, 0, 3}, bases[] = {-4, 0, 1};
    const GLsizei counts[] = {3, 0, 3};
    const GLushort indices[] = {65535, 4, 5, 6, 6, 1, 0, 65535};
    const void *offsets[] = {(const void *)(uintptr_t)2, NULL, (const void *)(uintptr_t)8};
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, s->ebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(indices), indices, GL_STATIC_DRAW);
    CHECK_GL();
    count_begin(s);
    glBeginTransformFeedback(GL_TRIANGLES);
    glMultiDrawArrays(GL_TRIANGLE_STRIP, first, counts, 3);
    glMultiDrawElements(GL_TRIANGLES, counts, GL_UNSIGNED_SHORT, offsets, 3);
    glMultiDrawElementsBaseVertex(GL_TRIANGLES, counts, GL_UNSIGNED_SHORT, offsets, 3, bases);
    glEndTransformFeedback();
    TEST(count_end(s, "multi-draw", 6, 6));
    const int order[] = {0,1,2, 3,4,5, 4,5,6, 6,1,0, 0,1,2, 7,2,1};
    TEST(check("multi-draw", s->streams[0], 0, false, order, 18, shifted));
    puts("GL core multi-draw verified 6 primitives, 18 vertices and stream guards");
    return true;
}

static bool instances(const struct scene *s)
{
    TEST(use(s->interleaved, shifted));
    TEST(bind_range(s->streams[0], 0, WORDS, 8));
    count_begin(s);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArraysInstanced(GL_POINTS, 2, 3, 2);
    glEndTransformFeedback();
    TEST(count_end(s, "instanced points", 6, 6));
    const int order[] = {2,3,4,2,3,4};
    return check("instanced points", s->streams[0], 0, false, order, 6, shifted);
}

static bool overflow(const struct scene *s)
{
    /* Ignore two trailing vertices, then try another complete triangle.
     * Only two vertices fit in the remaining interleaved binding. */
    const int order[] = {0,1,2};
    TEST(use(s->interleaved, shifted));
    TEST(bind_range(s->streams[0], 0, WORDS, 5));
    count_begin(s);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLES, 0, 5);
    glDrawArrays(GL_TRIANGLES, 3, 3);
    glEndTransformFeedback();
    TEST(count_end(s, "limited interleaved range", 2, 1));
    TEST(check("limited interleaved range", s->streams[0], 0, false, order, 3, shifted));

    /* Slot 2 only has room for five vertices. No part of a second
     * triangle may be written to any of the four output streams. */
    TEST(use(s->separate, shifted));
    for (int i = 0; i < FIELDS; ++i)
        TEST(bind_range(s->streams[i], i, widths[i], i == 2 ? 5 : 8));
    count_begin(s);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    glEndTransformFeedback();
    TEST(count_end(s, "limited separate range", 2, 1));
    for (int i = 0; i < FIELDS; ++i)
        TEST(check("limited separate range", s->streams[i], i, true, order, 3, shifted));
    return true;
}

static bool pause_and_resume(const struct scene *s)
{
    TEST(use(s->interleaved, shifted));
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, s->objects[0]);
    TEST(glIsTransformFeedback(s->objects[0]));
    TEST(bind_range(s->streams[0], 0, WORDS, 6));
    count_begin(s);
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 0, 2);
    glPauseTransformFeedback();
    TEST(integer(GL_TRANSFORM_FEEDBACK_ACTIVE, 1));
    TEST(integer(GL_TRANSFORM_FEEDBACK_PAUSED, 1));
    glDrawArrays(GL_POINTS, 2, 1);
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, s->objects[1]);
    TEST(integer(GL_TRANSFORM_FEEDBACK_ACTIVE, 0));
    TEST(bind_range(s->parked, 0, WORDS, 3));
    glBeginTransformFeedback(GL_POINTS);
    glDrawArrays(GL_POINTS, 4, 2);
    glEndTransformFeedback();
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, s->objects[0]);
    TEST(integer(GL_TRANSFORM_FEEDBACK_PAUSED, 1));
    glResumeTransformFeedback();
    glDrawArrays(GL_POINTS, 6, 2);
    glEndTransformFeedback();
    TEST(count_end(s, "object switch", 7, 6));
    glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    const int resumed[] = {0,1,6,7}, parked[] = {4,5};
    TEST(check("resumed", s->streams[0], 0, false, resumed, 4, shifted));
    return check("parked", s->parked, 0, false, parked, 2, shifted);
}

static bool pixels(bool red)
{
    GLubyte data[SIDE * SIDE][4] = {{0}};
    const GLubyte expected[4] = {red ? 255 : 0, 0, red ? 0 : 255, 255};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, data);
    CHECK_GL();
    for (int i = 0; i < SIDE * SIDE; ++i)
        TEST(!memcmp(data[i], expected, 4));
    return true;
}

static bool simultaneous(const struct scene *s)
{
    TEST(pixels(false));
    glDisable(GL_RASTERIZER_DISCARD);
    TEST(use(s->raster, identity));
    TEST(bind_range(s->streams[0], 0, WORDS, 8));
    count_begin(s);
    glBeginTransformFeedback(GL_TRIANGLES);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glEndTransformFeedback();
    TEST(count_end(s, "capture and raster", 2, 2));
    const int order[] = {0,1,2,2,1,3};
    TEST(check("capture and raster", s->streams[0], 0, false, order, 6, identity));
    return pixels(true);
}

/* CLOCK-23. Test GL server clock and completion markers independently.
 * The two counters can use different clocks and advertise different widths.
 * A zero width proves only the mandated zero result. */
static bool timer_result(GLuint query, GLint bits, GLuint64 *ns)
{
    GLuint64 u[3] = {71, UINT64_MAX, 89};
    GLint64 s = -1;
    GLint i = -1;
    GLuint j = 0;
    glGetQueryObjectui64v(query, GL_QUERY_RESULT, u + 1);
    glGetQueryObjecti64v(query, GL_QUERY_RESULT, &s);
    glGetQueryObjectiv(query, GL_QUERY_RESULT, &i);
    glGetQueryObjectuiv(query, GL_QUERY_RESULT, &j);
    CHECK_GL();
    TEST(u[0] == 71 && u[2] == 89);
    TEST(bits == 64 || (u[1] >> bits) == 0);
    TEST(s == (u[1] > INT64_MAX ? INT64_MAX : (GLint64)u[1]));
    TEST(i == (u[1] > INT32_MAX ? INT32_MAX : (GLint)u[1]));
    TEST(j == (u[1] > UINT32_MAX ? UINT32_MAX : (GLuint)u[1]));
    glGetQueryObjectuiv(query, GL_QUERY_RESULT_AVAILABLE, &j);
    CHECK_GL();
    TEST(j == GL_TRUE);
    *ns = u[1];
    return true;
}

static bool clock_queries(const struct scene *s)
{
    GLint elapsed = -1, timestamp = -1, current = -1;
    glGetQueryiv(GL_TIME_ELAPSED, GL_QUERY_COUNTER_BITS, &elapsed);
    glGetQueryiv(GL_TIMESTAMP, GL_QUERY_COUNTER_BITS, &timestamp);
    CHECK_GL();
    TEST(!elapsed || (elapsed >= 30 && elapsed <= 64));
    TEST(!timestamp || (timestamp >= 30 && timestamp <= 64));
    GLuint ids[3] = {0};
    glGenQueries(3, ids);
    TEST(ids[0] && ids[1] && ids[2]);
    TEST(!glIsQuery(ids[0]));
    TEST(use(s->raster, identity));
    for (int frame = 0; frame < 3; frame++) {
        glClearColor(0.f, 0.f, 1.f, 1.f);
        glClear(GL_COLOR_BUFFER_BIT);
        glQueryCounter(ids[0], GL_TIMESTAMP);
        glBeginQuery(GL_TIME_ELAPSED, ids[1]);
        glGetQueryiv(GL_TIME_ELAPSED, GL_CURRENT_QUERY, &current);
        CHECK_GL();
        TEST((GLuint)current == ids[1]);
        GLint64 server = INT64_MIN;
        glGetInteger64v(GL_TIMESTAMP, &server);
        CHECK_GL();
        TEST(server != INT64_MIN);
        /* Include a no-op between the two busy frames. */
        for (int n = 0; n < (frame == 1 ? 0 : 16); ++n)
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glEndQuery(GL_TIME_ELAPSED);
        glQueryCounter(ids[2], GL_TIMESTAMP);
        glFlush();
        CHECK_GL();
        glGetQueryiv(GL_TIME_ELAPSED, GL_CURRENT_QUERY, &current);
        TEST(!current);
        GLuint available = 2;
        glGetQueryObjectuiv(ids[2], GL_QUERY_RESULT_AVAILABLE, &available);
        CHECK_GL();
        TEST(available <= GL_TRUE);
        GLuint64 first = 0, duration = 0, last = 0;
        TEST(timer_result(ids[2], timestamp, &last));
        glGetQueryObjectuiv(ids[0], GL_QUERY_RESULT_AVAILABLE, &available);
        CHECK_GL();
        TEST(available == GL_TRUE);
        TEST(timer_result(ids[0], timestamp, &first));
        TEST(timer_result(ids[1], elapsed, &duration));
        TEST(pixels(frame != 1));
        if (timestamp == 64) TEST(last >= first);
        printf("GL clock frame=%d elapsed_bits=%d timestamp_bits=%d first=%llu last=%llu elapsed=%llu server=%lld\n",
               frame, elapsed, timestamp, (unsigned long long)first,
               (unsigned long long)last, (unsigned long long)duration, (long long)server);
    }
    for (int i = 0; i < 3; i++) TEST(glIsQuery(ids[i]));
    /* Reissue a query and discard its name before observing completion. */
    glQueryCounter(ids[0], GL_TIMESTAMP);
    glDeleteQueries(3, ids);
    for (int i = 0; i < 3; i++) TEST(!glIsQuery(ids[i]));
    CHECK_GL();
    puts("GL core timer result widths, reuse, ordering and framebuffer readback verified");
    return true;
}

static bool exercise(bool es)
{
    struct scene s = {.es = es};
    if (es)
        glGenTransformFeedbacks(2, s.objects);
    bool ok = prepare(&s) && triangles(&s) && lines(&s) && ranges(&s) &&
              (es || multi_draw(&s)) && instances(&s) && overflow(&s) &&
              (!es || pause_and_resume(&s)) && simultaneous(&s) &&
              (es || clock_queries(&s));
    glFinish();
    glUseProgram(0);
    if (es)
        glDeleteTransformFeedbacks(2, s.objects);
    glDeleteQueries(2, s.queries);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteBuffers(FIELDS, s.streams);
    glDeleteBuffers(1, &s.parked);
    glDeleteBuffers(1, &s.ebo);
    glDeleteBuffers(1, &s.vbo);
    glDeleteProgram(s.interleaved);
    glDeleteProgram(s.separate);
    glDeleteProgram(s.raster);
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
        fprintf(stderr, "Failed %s feedback test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts(reference ? "llvmpipe feedback reference passed" : "G31 diagnostic feedback readback passed");
    return result;
}
