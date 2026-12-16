/* Headless software test for GL 3.3 core and GLES 3.2. */
#define PROBE_NAME "fragment discard"
#define PROBE_SCENES 1
#define PROBE_REFERENCE_ONLY
#include "gl-probe.h"

enum { BANDS = 8, UNIT = 2, START = 5, PASS = 9 };
struct rgba { GLubyte r, g, b, a; };
_Static_assert(sizeof(struct rgba) == 4 && SIDE == 2 * BANDS, "two copies of test bands");
static const struct rgba pixels[BANDS] = {
    {83, 11, 13,   0}, {83, 21, 14, 127}, {83, 31, 15, 128}, {83, 41, 16, 129},
    {83, 51, 17, 255}, {83, 61, 18, 127}, {83, 71, 19, 128}, {83, 81, 20, 129}
};
static const struct rgba clear = {0, 255, 0, 255};
static const char vertex[] =
    "layout(location=0) in vec2 position;layout(location=1) in vec2 coords;"
    "out vec2 uv;void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}";
#define COLOR "in vec2 uv;uniform highp sampler2D source;layout(location=0) out vec4 color;"
static const char plain[] = COLOR "void main(){color=texture(source,uv);}";
#define FILTER(body) COLOR "uniform float cutoff;void main(){vec4 texel=texture(source,uv);" \
                     body "color=texel;}"
static const char clipped[] = FILTER("if(texel.a<cutoff) discard;");
/* Live columns at the nearest float below 128/255, exactly at the
 * rounded threshold and one ULP above. Bits 2 and 6 carry byte 128. */
static const struct {
    const char *name, *source;
    unsigned live[3];
} relations[] = {
    {"le", FILTER("if(texel.a<=cutoff){discard;}"), {0xdc, 0x98, 0x98}},
    {"gt", FILTER("if(texel.a>cutoff)discard;"), {0x23, 0x67, 0x67}},
    {"ge", FILTER("if(texel.a>=cutoff)discard;"), {0x23, 0x23, 0x67}},
    {"eq", FILTER("if(texel.a==cutoff)discard;"), {0xff, 0xbb, 0xff}},
    {"ne", FILTER("if(texel.a!=cutoff)discard;"), {0x00, 0x44, 0x00}},
    {"or", FILTER("if(texel.a<cutoff||texel.a>cutoff){discard;}"), {0x00, 0x44, 0x00}},
    {"two", FILTER("if(cutoff>texel.a){discard;}if(texel.a>cutoff)discard;"), {0x00, 0x44, 0x00}}
};

struct scene {
    GLuint copy, discard, fb, rb[2], vao, vbo, tex, query[BANDS + 1];
    GLint cutoff;
    bool es;
    unsigned count, queries, tested, accepted;
};

static bool program(GLuint p, unsigned profile, const char *fs)
{
    const char *version = profile == ES
        ? "#version 320 es\nprecision highp float;\n" : "#version 330 core\n";
    const char *vs_parts[] = {version, vertex}, *fs_parts[] = {version, fs};
    TEST(p && shader_source(p, GL_VERTEX_SHADER, profile, 2, vs_parts));
    TEST(shader_source(p, GL_FRAGMENT_SHADER, profile, 2, fs_parts));
    TEST(link_program(p, profile));
    GLint source = glGetUniformLocation(p, "source");
    TEST(source >= 0);
    glUniform1i(source, UNIT);
    CHECK_GL();
    return true;
}

static bool filter(struct scene *s, unsigned profile, const char *fs)
{
    if (s->discard) glDeleteProgram(s->discard);
    s->discard = glCreateProgram();
    TEST(program(s->discard, profile, fs));
    s->cutoff = glGetUniformLocation(s->discard, "cutoff");
    TEST(s->cutoff >= 0 && s->cutoff != glGetUniformLocation(s->discard, "source"));
    return true;
}

static bool prepare(struct scene *s, unsigned profile)
{
    s->es = profile == ES;
    s->copy = glCreateProgram();
    TEST(program(s->copy, profile, plain));
    TEST(glGetUniformLocation(s->copy, "cutoff") == -1);
    TEST(filter(s, profile, clipped));
    glGenFramebuffers(1, &s->fb);
    glBindFramebuffer(GL_FRAMEBUFFER, s->fb);
    glGenRenderbuffers(2, s->rb);
    for (int i = 0; i < 2; ++i) {
        glBindRenderbuffer(GL_RENDERBUFFER, s->rb[i]);
        glRenderbufferStorage(GL_RENDERBUFFER, i ? GL_DEPTH24_STENCIL8 : GL_RGBA8, SIDE, SIDE);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, i ? GL_DEPTH_STENCIL_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                                  GL_RENDERBUFFER, s->rb[i]);
    }
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, SIDE, SIDE);
    glDisable(GL_DITHER);
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    const GLfloat quad[] = {-1,-1,0,0, 1,-1,1,0, -1,1,0,1, 1,1,1,1};
    glBufferData(GL_ARRAY_BUFFER, sizeof quad, quad, GL_STATIC_DRAW);
    for (GLuint i = 0; i < 2; ++i) {
        glVertexAttribPointer(i, 2, GL_FLOAT, GL_FALSE, 4 * sizeof(GLfloat),
                              (void *)(uintptr_t)(2 * i * sizeof(GLfloat)));
        glEnableVertexAttribArray(i);
    }
    glGenTextures(1, &s->tex);
    glActiveTexture(GL_TEXTURE0 + UNIT);
    glBindTexture(GL_TEXTURE_2D, s->tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    struct rgba row[SIDE];
    memcpy(row, pixels, sizeof pixels);
    memcpy(row + BANDS, pixels, sizeof pixels);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, SIDE, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, row);
    glGenQueries(BANDS + 1, s->query);
    CHECK_GL();
    return true;
}

static bool check(struct scene *s, const char *name, const char *plane, unsigned mask)
{
    struct rgba out[SIDE][SIDE];
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, out);
    CHECK_GL();
    for (unsigned y = 0; y < SIDE; ++y)
        for (unsigned x = 0; x < SIDE; ++x) {
            unsigned i = x % BANDS;
            const struct rgba *p = mask & (1u << i) ? pixels + i : &clear;
            const struct rgba *q = &out[y][x];
            if (memcmp(q, p, sizeof *p)) {
                fprintf(stderr, "%s %s x=%u y=%u alpha=%u expected=%u,%u,%u,%u got=%u,%u,%u,%u\n",
                    name, plane, x, y, pixels[i].a, p->r,p->g,p->b,p->a,q->r,q->g,q->b,q->a);
                return false;
            }
            ++s->tested;
        }
    return true;
}

enum flags { DEPTH = 1, STENCIL = 2, BOTH = 3, DEPTH_FAIL = 4, STENCIL_FAIL = 8, PLAIN = 16 };
struct sample { const char *name; GLfloat cutoff; unsigned min_alpha, flags; };

static bool compare(struct scene *s, struct sample a, unsigned live, unsigned *observed)
{
    bool depth = a.flags & DEPTH, stencil = a.flags & STENCIL;
    bool df = a.flags & DEPTH_FAIL, sf = a.flags & STENCIL_FAIL;
    const int changed = sf ? START + 1 : df ? START - 1 : PASS;
    unsigned visible = df || sf ? 0 : live;
    glClearColor(0, 1, 0, 1);
    glClearStencil(START);
    glDepthMask(GL_TRUE);
    glStencilMask(0xff);
    /* GL's default depth clear is 1.0. Every vertex draws at depth 0.5. */
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    if (depth) glEnable(GL_DEPTH_TEST); else glDisable(GL_DEPTH_TEST);
    if (stencil) glEnable(GL_STENCIL_TEST); else glDisable(GL_STENCIL_TEST);
    glDepthFunc(df ? GL_NEVER : GL_LESS);
    glStencilFunc(sf ? GL_NEVER : GL_ALWAYS, PASS, 0xff);
    glStencilOp(GL_INCR, GL_DECR, GL_REPLACE);
    if (a.flags & PLAIN) glUseProgram(s->copy);
    else {
        glUseProgram(s->discard);
        glUniform1f(s->cutoff, a.cutoff);
    }
    CHECK_GL();
    glEnable(GL_SCISSOR_TEST);
    /* Each left-hand column has a separate query. One right-hand draw
     * samples all eight bands together, including diverging 2x2 quads. */
    for (unsigned i = 0; i <= BANDS; ++i) {
        glScissor((GLint)i, 0, i == BANDS ? BANDS : 1, SIDE);
        glBeginQuery(GL_ANY_SAMPLES_PASSED, s->query[i]);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glEndQuery(GL_ANY_SAMPLES_PASSED);
    }
    glDisable(GL_SCISSOR_TEST);
    CHECK_GL();
    TEST(check(s, a.name, "color", visible));
    unsigned mask = 0;
    for (unsigned i = 0; i <= BANDS; ++i) {
        GLuint passed = 2;
        glGetQueryObjectuiv(s->query[i], GL_QUERY_RESULT, &passed);
        TEST(passed == 0 || passed == 1);
        if (i == BANDS) TEST(passed == !!visible);
        else mask |= passed << i;
        s->accepted += passed;
        ++s->queries;
    }
    CHECK_GL();
    if (mask != visible) fprintf(stderr, "%s query expected=%02x got=%02x\n", a.name, visible, mask);
    TEST(mask == visible);

    /* Use the independent no-discard shader to classify stored depth
     * and stencil in ES as well as desktop GL. Never read non-color
     * planes via a desktop-only format. These passes cannot write DS. */
    glUseProgram(s->copy);
    glDepthMask(GL_FALSE);
    glStencilMask(0);
    glDisable(GL_STENCIL_TEST);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_EQUAL);
    for (unsigned i = 0; i < 2; ++i) {
        glClear(GL_COLOR_BUFFER_BIT);
        /* Compare exactly against both the drawn value and the clear
         * value. A less-than probe alone would miss partial writes. */
        if (s->es) glDepthRangef(i, 1);
        else glDepthRange(i, 1);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        unsigned written = depth ? visible : 0;
        TEST(check(s, a.name, i ? "depth-initial" : "depth-written", i ? ~written : written));
    }
    if (s->es) glDepthRangef(0, 1);
    else glDepthRange(0, 1);
    glDisable(GL_DEPTH_TEST);
    glEnable(GL_STENCIL_TEST);
    glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
    for (unsigned i = 0; i < 2; ++i) {
        glClear(GL_COLOR_BUFFER_BIT);
        glStencilFunc(GL_EQUAL, i ? START : changed, 0xff);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        unsigned written = stencil ? live : 0;
        TEST(check(s, a.name, i ? "stencil-initial" : "stencil-written", i ? ~written : written));
    }
    ++s->count;
    *observed = mask;
    return true;
}

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    struct scene s = {0};
    TEST(reference && !scene && prepare(&s, profile));
    const GLfloat middle = 128.0f / 255.0f;
    /* Highp sampling near 128/255. Compare float32 thresholds one ULP
     * apart with the nearest surviving byte defined independently. */
    const struct sample samples[] = {
        {"plain", 0, 0, BOTH | PLAIN},
        {"zero-equal", 0, 0, BOTH},
        {"byte-127", 127.0f / 255.0f, 127, BOTH},
        {"between-127-128", 0.5f, 128, BOTH},
        {"ulp-below", middle - 0x1p-24f, 128, BOTH},
        {"byte-128-equal", middle, 128, BOTH},
        {"ulp-above", middle + 0x1p-24f, 129, BOTH},
        {"between-128-129", 128.5f / 255.0f, 129, BOTH},
        {"byte-129", 129.0f / 255.0f, 129, BOTH},
        {"one-equal", 1, 255, BOTH},
        {"all-discarded", 1.25f, 256, BOTH},
        {"no-tests", middle, 128, 0},
        {"depth-only", middle, 128, DEPTH},
        {"stencil-only", middle, 128, STENCIL},
        {"depth-fail", middle, 128, BOTH | DEPTH_FAIL},
        {"stencil-fail", middle, 128, BOTH | STENCIL_FAIL},
        {"both-fail", middle, 128, BOTH | STENCIL_FAIL | DEPTH_FAIL},
        {"plain-again", 0, 0, BOTH | PLAIN}
    };
    enum {
        BASE = sizeof samples / sizeof samples[0],
        EXTRA = sizeof relations / sizeof relations[0],
        COUNT = BASE + 3 * EXTRA
    };
    unsigned masks[COUNT];
    for (unsigned i = 0; i < BASE; ++i) {
        unsigned live = 0;
        for (unsigned x = 0; x < BANDS; ++x)
            if (pixels[x].a >= samples[i].min_alpha) live |= 1u << x;
        TEST(compare(&s, samples[i], live, &masks[s.count]));
    }
    for (unsigned i = 0; i < EXTRA; ++i) {
        TEST(filter(&s, profile, relations[i].source));
        for (int step = -1; step <= 1; ++step) {
            struct sample a = {relations[i].name, middle + step * 0x1p-24f, 0, BOTH};
            TEST(compare(&s, a, relations[i].live[step + 1], &masks[s.count]));
        }
    }
    TEST(s.count == COUNT);
    glUseProgram(0);
    glDeleteQueries(BANDS + 1, s.query);
    glDeleteTextures(1, &s.tex);
    glDeleteBuffers(1, &s.vbo);
    glDeleteVertexArrays(1, &s.vao);
    glDeleteFramebuffers(1, &s.fb);
    glDeleteRenderbuffers(2, s.rb);
    glDeleteProgram(s.copy);
    glDeleteProgram(s.discard);
    CHECK_GL();
    printf("discard %s highp RGBA8+D24S8 scenes=%u queries=%u true=%u false=%u "
           "pixels=%u masks=", label[profile], s.count, s.queries, s.accepted,
           s.queries - s.accepted, s.tested);
    for (unsigned i = 0; i < COUNT; ++i) printf("%02x", masks[i]);
    putchar('\n');
    return true;
}
