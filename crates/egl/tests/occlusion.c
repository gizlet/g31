/* Headless GL 3.3 and ES 3.2 sample queries. The shared harness isolates
 * llvmpipe or requires an explicitly selected G31 render node. */
#define PROBE_NAME "occlusion"
#define PROBE_SCENES 1
#include "gl-probe.h"
#include <time.h>

enum { SINGLE, FOUR, TARGETS, PIXELS = SIDE * SIDE };
_Static_assert(SIDE == 16, "fixed pixel oracle");
struct scene {
    unsigned profile;
    GLuint program, vao, vbo, fb[TARGETS], rb[2 * TARGETS], query[4];
    GLint cutoff, ink;
    GLenum target;
    unsigned verified, positive, negative, pixels;
};

static bool setup(struct scene *s)
{
    const char *version = s->profile == ES ? "#version 320 es\nprecision highp float;\n" :
                          s->profile == COMPAT ? "#version 140\n" : "#version 330 core\n";
    const char *vs[] = {version,
        "in vec2 position;out vec4 tint;"
        "void main(){gl_Position=vec4(position,0.0,1.0);"
        "tint=vec4(1.0,0.0,0.0,position.x*0.5+0.5);}"};
    const char *fs[] = {version,
        "in vec4 tint;uniform float cutoff;uniform vec4 ink;out vec4 color;"
        "void main(){if(tint.a<cutoff)discard;color=ink;}"};
    s->program = glCreateProgram();
    TEST(s->program && shader_source(s->program, GL_VERTEX_SHADER, s->profile, 2, vs));
    TEST(shader_source(s->program, GL_FRAGMENT_SHADER, s->profile, 2, fs));
    glBindAttribLocation(s->program, 0, "position");
    TEST(link_program(s->program, s->profile));
    s->cutoff = glGetUniformLocation(s->program, "cutoff");
    s->ink = glGetUniformLocation(s->program, "ink");
    TEST(s->cutoff >= 0 && s->ink >= 0 && s->cutoff != s->ink);
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    const GLfloat quad[] = {-1,-1, 1,-1, -1,1, 1,1};
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, NULL);
    glEnableVertexAttribArray(0);
    glViewport(0, 0, SIDE, SIDE);
    glDisable(GL_DITHER);
    glGenFramebuffers(TARGETS, s->fb);
    glGenRenderbuffers(2 * TARGETS, s->rb);
    for (unsigned i = 0; i < TARGETS; ++i) {
        glBindFramebuffer(GL_FRAMEBUFFER, s->fb[i]);
        for (unsigned z = 0; z <= 1; ++z) {
            GLenum format = z ? GL_DEPTH24_STENCIL8 : GL_RGBA8;
            GLuint r = s->rb[2 * i + z];
            glBindRenderbuffer(GL_RENDERBUFFER, r);
            if (i == FOUR) glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, format, SIDE, SIDE);
            else glRenderbufferStorage(GL_RENDERBUFFER, format, SIDE, SIDE);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, z ? GL_DEPTH_STENCIL_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                                      GL_RENDERBUFFER, r);
        }
        TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
        TEST(integer(GL_SAMPLES, i == FOUR ? 4 : 0));
    }
    glGenQueries(4, s->query);
    CHECK_GL();
    return true;
}

static void reset(struct scene *s, unsigned i)
{
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb[i]);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    if (s->profile != COMPAT) glDisable(GL_SAMPLE_MASK);
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDepthMask(GL_TRUE);
    glStencilMask(255);
    glClearStencil(0);
    glClearColor(0, 1, 0, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

static void draw(const struct scene *s, GLfloat cutoff, bool blue)
{
    glUniform1f(s->cutoff, cutoff);
    glUniform4f(s->ink, !blue, 0, blue, 1);
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

static bool ready(GLuint id, bool poll)
{
    struct timespec start, now;
    TEST(clock_gettime(CLOCK_MONOTONIC, &start) == 0);
    for (;;) {
        GLuint guard[3] = {17, 3, 19};
        glGetQueryObjectuiv(id, GL_QUERY_RESULT_AVAILABLE, guard + 1);
        CHECK_GL();
        TEST(guard[0] == 17 && guard[2] == 19 && guard[1] <= 1);
        if (guard[1]) return true;
        TEST(poll && clock_gettime(CLOCK_MONOTONIC, &now) == 0);
        TEST(now.tv_sec - start.tv_sec < 6);
        const struct timespec delay = {0, 1000000};
        nanosleep(&delay, NULL);
    }
}

static bool result(struct scene *s, GLuint id, GLuint samples)
{
    GLuint expected = s->target == GL_SAMPLES_PASSED ? samples : (samples != 0);
    TEST(ready(id, true));
    for (int i = 0; i < 2; ++i) {
        GLuint guard[3] = {0x11223344, ~expected, 0xaabbccdd};
        glGetQueryObjectuiv(id, GL_QUERY_RESULT, guard + 1);
        CHECK_GL();
        if (guard[1] != expected)
            fprintf(stderr, "target=0x%x id=%u expected=%u got=%u\n", s->target, id, expected, guard[1]);
        TEST(guard[0] == 0x11223344 && guard[1] == expected && guard[2] == 0xaabbccdd);
    }
    if (s->profile == CORE) {
        GLuint64 value = UINT64_MAX;
        glGetQueryObjectui64v(id, GL_QUERY_RESULT, &value);
        CHECK_GL();
        TEST(value == expected);
    }
    ++s->verified;
    if (expected) ++s->positive;
    else ++s->negative;
    return true;
}

/* Independent color oracle for the depth/stencil test and for an
 * alternating four-sample mask. Read back RGBA8 only, also on ES. */
static bool picture(struct scene *s, unsigned layer, bool mask)
{
    GLubyte pixels[SIDE][SIDE][4];
    if (layer == FOUR) {
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, s->fb[SINGLE]);
        glBlitFramebuffer(0, 0, SIDE, SIDE, 0, 0, SIDE, SIDE, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        glBindFramebuffer(GL_FRAMEBUFFER, s->fb[SINGLE]);
    }
    memset(pixels, 0x55, sizeof pixels);
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, pixels);
    CHECK_GL();
    for (int y = 0; y < SIDE; ++y) for (int x = 0; x < SIDE; ++x) {
        const GLubyte *p = pixels[y][x];
        bool blue = !mask && x >= 9 && x < 12 && y >= 2 && y < 7;
        bool half = mask && x >= 2 && x < 5 && y >= 3 && y < 8;
        bool green = mask || x < 8;
        bool ok = half ? (p[0] >= 127 && p[0] <= 128 && p[1] >= 127 && p[1] <= 128)
                       : (p[0] == (!blue && !green ? 255 : 0) && p[1] == (green ? 255 : 0));
        if (!ok || p[2] != (blue ? 255 : 0) || p[3] != 255) {
            fprintf(stderr, "layer=%u mask=%d pixel(%d,%d)=%u,%u,%u,%u\n",
                    layer, mask, x, y, p[0], p[1], p[2], p[3]);
            return false;
        }
        ++s->pixels;
    }
    return true;
}

static bool depth(struct scene *s, unsigned layer)
{
    const unsigned n = layer == FOUR ? 4 : 1;
    GLuint first = s->query[0], second = s->query[1];
    reset(s, layer);
    glEnable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 5, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    glDepthFunc(GL_LESS);
    glBeginQuery(s->target, first);
    /* A clear in the query and the preloads after each flush must not count. */
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    draw(s, 0.5f, false); /* right half stores depth 0.5, stencil 5 */
    glFlush();
    CHECK_GL();
    glDepthMask(GL_FALSE);
    glStencilMask(0);
    glStencilFunc(GL_EQUAL, 5, 255);
    glDepthFunc(GL_EQUAL);
    /* Integer viewport edges keep every sample location unambiguous. */
    glViewport(9, 2, 3, 5);
    draw(s, 0.f, true); /* exactly 15 pixels on the right */
    glFlush();
    CHECK_GL();
    glViewport(0, 0, SIDE, SIDE);
    glColorMask(GL_FALSE, GL_FALSE, GL_FALSE, GL_FALSE);
    glDepthFunc(GL_LESS);
    glStencilFunc(GL_EQUAL, 0, 255);
    draw(s, 0.f, false); /* left half still has the original Z/S values */
    glEndQuery(s->target);
    glBeginQuery(s->target, second);
    glStencilFunc(GL_EQUAL, 5, 255);
    draw(s, 0.f, false); /* fails stencil on left and depth on right */
    glEndQuery(s->target);
    CHECK_GL();
    /* No Finish or readback may make the queries ready on our behalf. */
    TEST(result(s, second, 0));
    TEST(ready(first, false));
    TEST(result(s, first, n * (PIXELS + 15)));
    glColorMask(GL_TRUE, GL_TRUE, GL_TRUE, GL_TRUE);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    TEST(picture(s, layer, false));
    return true;
}

static bool masked(struct scene *s)
{
    reset(s, FOUR);
    glViewport(2, 3, 3, 5);
    glEnable(GL_SAMPLE_MASK);
    glSampleMaski(0, 5);
    glBeginQuery(s->target, s->query[0]);
    draw(s, 0.f, false);
    glEndQuery(s->target);
    glSampleMaski(0, 0);
    glBeginQuery(s->target, s->query[1]);
    draw(s, 0.f, true);
    glEndQuery(s->target);
    glViewport(0, 0, SIDE, SIDE);
    glDisable(GL_SAMPLE_MASK);
    CHECK_GL();
    TEST(result(s, s->query[1], 0));
    TEST(result(s, s->query[0], 30));
    return picture(s, FOUR, true);
}

static bool epochs(struct scene *s)
{
    reset(s, SINGLE);
    draw(s, 0.f, true);
    GLuint q = s->query[0];
    glBeginQuery(s->target, q);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES, 0, 0);
    glDrawArrays(GL_TRIANGLES, 0, 2);
    glEndQuery(s->target);
    draw(s, 0.f, true);
    CHECK_GL();
    TEST(result(s, q, 0));
    /* A subsequent full clear covers the entire pending draw. Discarding
     * the draw as dead color work would lose its query side effect. */
    glBeginQuery(s->target, q);
    glEnable(GL_SCISSOR_TEST);
    glScissor(1, 12, 3, 2);
    draw(s, 0.f, false);
    glDisable(GL_SCISSOR_TEST);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEndQuery(s->target);
    CHECK_GL();
    TEST(result(s, q, 6));
    GLubyte green[PIXELS][4];
    memset(green, 0x55, sizeof green);
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, green);
    CHECK_GL();
    for (unsigned i = 0; i < PIXELS; ++i) {
        TEST(!green[i][0] && green[i][1] == 255 && !green[i][2] && green[i][3] == 255);
        ++s->pixels;
    }
    /* One query follows three independent draw surfaces. */
    glBeginQuery(s->target, q);
    draw(s, 0.f, false);
    glFlush();
    reset(s, FOUR);
    glViewport(8, 2, 3, 9);
    draw(s, 0.f, true);
    glViewport(0, 0, SIDE, SIDE);
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    draw(s, 0.f, true);
    reset(s, SINGLE);
    glEnable(GL_SCISSOR_TEST);
    glScissor(15, 0, 1, 1);
    draw(s, 0.f, false);
    glDisable(GL_SCISSOR_TEST);
    glEndQuery(s->target);
    CHECK_GL();
    glBeginQuery(s->target, s->query[1]);
    glEndQuery(s->target);
    TEST(result(s, s->query[1], 0));
    TEST(ready(q, false));
    TEST(result(s, q, PIXELS + 4 * 3 * 9 + PIXELS + 1));
    /* Do not observe either generation before replacing or deleting it. */
    glBeginQuery(s->target, q);
    draw(s, 0.f, false);
    glEndQuery(s->target);
    glBeginQuery(s->target, q);
    draw(s, 1.f, true);
    glEndQuery(s->target);
    GLuint old = s->query[2];
    glBeginQuery(s->target, old);
    draw(s, 0.f, false);
    glEndQuery(s->target);
    glDeleteQueries(1, &old);
    TEST(!glIsQuery(old));
    glGenQueries(1, &s->query[2]);
    TEST(!glIsQuery(s->query[2]));
    glBeginQuery(s->target, s->query[2]);
    glEnable(GL_SCISSOR_TEST);
    glScissor(7, 11, 2, 1);
    draw(s, 0.5f, false);
    glDisable(GL_SCISSOR_TEST);
    glEndQuery(s->target);
    CHECK_GL();
    TEST(result(s, s->query[2], 1));
    TEST(result(s, q, 0));
    return true;
}

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    (void)reference;
    TEST(!scene);
    struct scene s = {.profile=profile, .target=profile == ES ? GL_ANY_SAMPLES_PASSED : GL_SAMPLES_PASSED};
    TEST(setup(&s));
    TEST(depth(&s, SINGLE));
    TEST(depth(&s, FOUR));
    if (profile != COMPAT) TEST(masked(&s));
    TEST(epochs(&s));
    if (profile != COMPAT) {
        s.target = profile == ES ? GL_ANY_SAMPLES_PASSED_CONSERVATIVE : GL_ANY_SAMPLES_PASSED;
        glBeginQuery(s.target, s.query[3]);
        draw(&s, 0.f, false);
        glEndQuery(s.target);
        TEST(result(&s, s.query[3], PIXELS));
        if (profile == CORE) {
            glBeginQuery(s.target, s.query[3]);
            draw(&s, 1.f, false);
            glEndQuery(s.target);
            TEST(result(&s, s.query[3], 0));
        }
    }
    glUseProgram(0);
    glDeleteQueries(4, s.query);
    glDeleteFramebuffers(TARGETS, s.fb);
    glDeleteRenderbuffers(2 * TARGETS, s.rb);
    glDeleteBuffers(1, &s.vbo);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteProgram(s.program);
    CHECK_GL();
    TEST(s.verified == (profile == COMPAT ? 10u : profile == ES ? 13u : 14u));
    TEST(s.verified == s.positive + s.negative);
    TEST(s.pixels == PIXELS * (profile == COMPAT ? 3u : 4u));
    printf("occlusion %s queries=%u positive=%u negative=%u pixels=%u "
           "depth=%s mask=%s cross=%s sparse=1 clear=0 covered=%s reissue=0 availability=ordered\n",
           label[profile], s.verified, s.positive, s.negative, s.pixels,
           profile == ES ? "true/true" : "271/1084",
           profile == COMPAT ? "skipped" : profile == ES ? "true/false" : "30/0",
           profile == ES ? "true" : "621", profile == ES ? "true" : "6");
    return true;
}
