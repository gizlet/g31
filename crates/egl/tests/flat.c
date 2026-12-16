/* Integer attribute -> flat varying -> texture buffer. */
#define PROBE_NAME "flat selectors"
#define PROBE_SCENES 2
#define EXTRA_PROCEDURES(X)                                      \
    X(glActiveTexture, PFNGLACTIVETEXTUREPROC)                   \
    X(glBindTexture, PFNGLBINDTEXTUREPROC)                       \
    X(glDeleteTextures, PFNGLDELETETEXTURESPROC)                 \
    X(glDrawElementsInstanced, PFNGLDRAWELEMENTSINSTANCEDPROC)   \
    X(glEnable, PFNGLENABLEPROC)                                 \
    X(glDisable, PFNGLDISABLEPROC)                               \
    X(glIsEnabled, PFNGLISENABLEDPROC)                           \
    X(glPrimitiveRestartIndex, PFNGLPRIMITIVERESTARTINDEXPROC)   \
    X(glProvokingVertex, PFNGLPROVOKINGVERTEXPROC)               \
    X(glGenTextures, PFNGLGENTEXTURESPROC)                       \
    X(glGetTexLevelParameteriv, PFNGLGETTEXLEVELPARAMETERIVPROC) \
    X(glGetVertexAttribiv, PFNGLGETVERTEXATTRIBIVPROC)           \
    X(glGetVertexAttribPointerv, PFNGLGETVERTEXATTRIBPOINTERVPROC) \
    X(glVertexAttribIPointer, PFNGLVERTEXATTRIBIPOINTERPROC)     \
    X(glTexBuffer, PFNGLTEXBUFFERPROC)                           \
    X(glUniform1i, PFNGLUNIFORM1IPROC)
#include "gl-probe.h"
#include <stddef.h>

enum { UNIT = 2, POINT = 3, HALF = SIDE / 2 };
#define TBO GL_TEXTURE_BUFFER
static const char *const version[] = {
    "#version 330 core\n",
    "#version 320 es\nprecision highp float;\nprecision highp int;\n",
    "#version 140\n"
};
static const char *const vertex[] = {
    "layout(location=0) in vec2 position;\n"
    "layout(location=1) in int first;\n",
    "in vec2 position;\n"
    "in int first;\n"
};
static const char vs[] =
    "flat out int coord;\n"
    "void main(){gl_Position=vec4(position.x+float(gl_InstanceID),position.y,0.0,1.0);";
static const char *const route[] = {
    "coord=first;}\n",
    "coord=first+2*gl_InstanceID;}\n"
};
static const char *const fragment[] = {
    "void main(){result=texelFetch(src,coord);}\n",
    "layout(std140) uniform Limits {vec4 tint[2];};\n"
    "void main(){int n=textureSize(src);"
    "result=texelFetch(src,coord)*tint[1]+vec4(0.0,0.0,0.0,float(n)*0.125);}\n"
};

static bool program(GLuint p, unsigned profile, unsigned scene)
{
    const bool plain = profile == COMPAT;
    const char *sampler = profile == ES ? "uniform highp samplerBuffer src;\n" :
                                         "uniform samplerBuffer src;\n";
    const char *v[] = {version[profile], vertex[plain], vs, route[scene]};
    const char *f[] = {version[profile], sampler, "flat in int coord;\n",
                      plain ? "out vec4 result;\n" : "layout(location=0) out vec4 result;\n",
                      fragment[scene]};
    TEST(p && shader_source(p, GL_VERTEX_SHADER, profile, 4, v));
    TEST(shader_source(p, GL_FRAGMENT_SHADER, profile, 5, f));
    if (plain)
        glBindAttribLocation(p, 1, "first");
    TEST(link_program(p, profile));
    TEST(glGetAttribLocation(p, "first") == 1);
    GLint source = glGetUniformLocation(p, "src");
    TEST(source >= 0);
    glUniform1i(source, UNIT);
    CHECK_GL();
    return true;
}

/* GL 3.1 buffer textures, uniform blocks and integer attributes in one program. */
static bool limits(GLuint p, GLuint ubo)
{
    GLint bindings = 0, texels = 0;
    glGetIntegerv(GL_MAX_UNIFORM_BUFFER_BINDINGS, &bindings);
    glGetIntegerv(GL_MAX_TEXTURE_BUFFER_SIZE, &texels);
    CHECK_GL();
    TEST(bindings >= 36 && texels >= 65536);
    GLuint block = glGetUniformBlockIndex(p, "Limits");
    TEST(block != GL_INVALID_INDEX);
    glUniformBlockBinding(p, block, POINT);
    CHECK_GL();
    glUniformBlockBinding(p, block, (GLuint)bindings);
    TEST(glGetError() == GL_INVALID_VALUE);
    TEST(block_value(p, block, GL_UNIFORM_BLOCK_BINDING, POINT));
    TEST(block_value(p, block, GL_UNIFORM_BLOCK_DATA_SIZE, 32));
    TEST(block_value(p, block, GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER, 1));
    const GLchar *field = "tint[0]";
    GLuint index = GL_INVALID_INDEX;
    glGetUniformIndices(p, 1, &field, &index);
    TEST(index != GL_INVALID_INDEX);
    GLint offset = -1, size = -1, stride = -1;
    glGetActiveUniformsiv(p, 1, &index, GL_UNIFORM_OFFSET, &offset);
    glGetActiveUniformsiv(p, 1, &index, GL_UNIFORM_SIZE, &size);
    glGetActiveUniformsiv(p, 1, &index, GL_UNIFORM_ARRAY_STRIDE, &stride);
    TEST(offset == 0 && size == 2 && stride == 16);

    /* Only tint[1] at byte 272 passes red and blue. Alpha comes from the TBO length. */
    const GLfloat data[18][4] = {[17] = {1, 0, 1, 0}};
    glBindBuffer(GL_UNIFORM_BUFFER, ubo);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(data), data, GL_STATIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, POINT, ubo, 256, 32);
    CHECK_GL();
    return true;
}

struct point { GLfloat pos[2]; GLint guard; GLint first; };
_Static_assert(sizeof(struct point) == 16 && offsetof(struct point, first) == 12, "vertex layout");
static const struct point points[256] = {
    {{-1, -1}, 3, 0}, {{0, -1}, 3, 0}, {{-1, 1}, 0, 1},
    {{0, 1}, 1, 3}, {{-1, 1}, 0, 2}, [255] = {{-1, 1}, 0, 2}
};
/* Each cut leaves an unfinished triangle. Index 255 is also an in-range
 * duplicate of 4 so skipping the cut degenerates triangle two. */
static const GLubyte order[] = {0, 1, 2, 1, 255, 4, 1, 3};
static const GLubyte palette[][4] = {
    {19, 29, 47, 251}, {227, 71, 13, 199}, {31, 53, 79, 131},
    {17, 143, 239, 167}, {93, 181, 27, 103}, {191, 33, 101, 229}
};

static bool attr(GLuint index, GLenum key, GLint expected)
{
    GLint got = -1;
    glGetVertexAttribiv(index, key, &got);
    CHECK_GL();
    if (got != expected)
        fprintf(stderr, "attribute %u key 0x%x expected %d got %d\n", index, key, expected, got);
    return got == expected;
}

static bool draw(GLint y, GLsizei height, GLsizei instances, GLint texels)
{
    GLint width = 0;
    glGetTexLevelParameteriv(TBO, 0, GL_TEXTURE_WIDTH, &width);
    CHECK_GL();
    TEST(width == texels);
    glViewport(0, y, SIDE, height);
    glDrawElementsInstanced(GL_TRIANGLES, sizeof(order), GL_UNSIGNED_BYTE, NULL, instances);
    CHECK_GL();
#ifdef G31_UBO_RECORD
    TEST(dispatch->pending());
#endif
    return true;
}

#ifndef G31_UBO_RECORD
static bool pixels(unsigned profile, unsigned delta)
{
    GLubyte data[SIDE][SIDE][4];
    memset(data, 0x97, sizeof(data));
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, data);
    CHECK_GL();
    const GLubyte clear[4] = {0};
    unsigned lower = 0, upper = 0, blank = 0;
    for (int y = 0; y < SIDE; ++y) {
        const bool first = profile == CORE && y >= 6 && y < 12;
        const int height = y < 12 ? 6 : 4;
        const int local = y % 6;
        for (int x = 0; x < SIDE; ++x) {
            const bool clipped = x >= HALF && y >= 12;
            /* No sample lies on this diagonal for either viewport height. */
            const int sign = (2 * (x % HALF) + 1) * height +
                             (2 * local + 1) * HALF - 2 * HALF * height;
            TEST(sign != 0);
            const unsigned index = !first + 2 * (sign > 0) + delta * (x / HALF);
            GLubyte want[4];
            memcpy(want, clipped ? clear : palette[index], sizeof(want));
            if (delta && !clipped) {
                want[1] = 0;
                want[3] = y < 6 ? 191 : y < 12 ? 255 : 223;
            }
            const GLubyte *actual = data[y][x];
            if (memcmp(actual, want, 4)) {
                fprintf(stderr, "pixel %d,%d got %u/%u/%u/%u expected %u/%u/%u/%u\n",
                        x, y, actual[0], actual[1], actual[2], actual[3],
                        want[0], want[1], want[2], want[3]);
                return false;
            }
            if (clipped)
                ++blank;
            else if (sign < 0)
                ++lower;
            else
                ++upper;
        }
    }
    TEST(lower == 112 && upper == 112 && blank == 32);
    return true;
}
#endif

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    (void)reference;
    GLuint p = glCreateProgram();
    TEST(program(p, profile, scene));
    GLuint vao = 0, bo[4] = {0}, tex = 0;
    const GLsizei count = scene ? 4 : 3;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(count, bo);
    glGenTextures(1, &tex);
    TEST(vao && bo[0] && bo[1] && bo[2] && tex);
    if (scene)
        TEST(bo[3] && limits(p, bo[3]));
    glBindBuffer(GL_ARRAY_BUFFER, bo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(points), points, GL_DYNAMIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(points[0]), NULL);
    glEnableVertexAttribArray(0);
    glVertexAttribIPointer(1, 1, GL_INT, sizeof(points[0]), (const void *)(uintptr_t)12);
    glEnableVertexAttribArray(1);
    CHECK_GL();
    /* A rejected format must leave the valid interleaved binding intact. */
    glVertexAttribIPointer(1, 1, GL_FLOAT, 0, NULL);
    TEST(glGetError() == GL_INVALID_ENUM);
    glVertexAttribIPointer(1, 5, GL_INT, 0, NULL);
    TEST(glGetError() == GL_INVALID_VALUE);
    void *offset = NULL;
    glGetVertexAttribPointerv(1, GL_VERTEX_ATTRIB_ARRAY_POINTER, &offset);
    TEST((uintptr_t)offset == 12);
    TEST(attr(0, GL_VERTEX_ATTRIB_ARRAY_INTEGER, 0));
    TEST(attr(1, GL_VERTEX_ATTRIB_ARRAY_INTEGER, 1));
    TEST(attr(1, GL_VERTEX_ATTRIB_ARRAY_ENABLED, GL_TRUE));
    TEST(attr(1, GL_VERTEX_ATTRIB_ARRAY_SIZE, 1));
    TEST(attr(1, GL_VERTEX_ATTRIB_ARRAY_TYPE, GL_INT));
    TEST(attr(1, GL_VERTEX_ATTRIB_ARRAY_STRIDE, 16));
    TEST(attr(1, GL_VERTEX_ATTRIB_ARRAY_BUFFER_BINDING, (GLint)bo[0]));
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bo[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(order), order, GL_DYNAMIC_DRAW);
    GLenum restart = profile == ES ? GL_PRIMITIVE_RESTART_FIXED_INDEX : GL_PRIMITIVE_RESTART;
    if (profile != ES)
        glPrimitiveRestartIndex(255);
    glEnable(restart);
    TEST(glIsEnabled(restart));
    glActiveTexture(GL_TEXTURE0 + UNIT);
    glBindTexture(TBO, tex);
    glBindBuffer(TBO, bo[2]);
    /* Redefine the attached store, keeping three trailing bytes on every resize. */
    GLubyte bytes[35] = {0};
    memcpy(bytes, palette, sizeof(palette));
    glBufferData(TBO, scene ? 27 : sizeof(palette), bytes, GL_DYNAMIC_DRAW);
    glTexBuffer(TBO, GL_RGBA8, bo[2]);
    TEST(integer(GL_TEXTURE_BINDING_BUFFER, (GLint)tex));
    glDrawElementsInstanced(GL_TRIANGLES, sizeof(order), GL_FLOAT, NULL, 1);
    TEST(glGetError() == GL_INVALID_ENUM);
    glDrawElementsInstanced(GL_TRIANGLES, sizeof(order), GL_UNSIGNED_BYTE, NULL, -1);
    TEST(glGetError() == GL_INVALID_VALUE);
    glDrawElementsInstanced(GL_TRIANGLES, sizeof(order), GL_UNSIGNED_BYTE, NULL, 0);
    CHECK_GL();
    if (profile == CORE) {
        glProvokingVertex(0);
        TEST(glGetError() == GL_INVALID_ENUM);
        TEST(integer(GL_PROVOKING_VERTEX, GL_LAST_VERTEX_CONVENTION));
    }
#ifdef G31_UBO_RECORD
    TEST(!dispatch->pending());
#else
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
#endif
    TEST(draw(0, 6, 2, 6));
    if (profile == CORE) {
        glProvokingVertex(GL_FIRST_VERTEX_CONVENTION);
        TEST(integer(GL_PROVOKING_VERTEX, GL_FIRST_VERTEX_CONVENTION));
    }
    if (scene)
        glBufferData(TBO, 35, bytes, GL_DYNAMIC_DRAW);
    TEST(draw(6, 6, 2, scene ? 8 : 6));
    if (profile == CORE) {
        glProvokingVertex(GL_LAST_VERTEX_CONVENTION);
        TEST(integer(GL_PROVOKING_VERTEX, GL_LAST_VERTEX_CONVENTION));
    }
    if (scene)
        glBufferData(TBO, 31, bytes, GL_DYNAMIC_DRAW);
    TEST(draw(12, 4, 1, scene ? 7 : 6));
    glDisable(restart);
    /* Neither edit may affect the already recorded vertices. */
    const GLubyte same = 4;
    const GLint other = 0;
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 4, 1, &same);
    glBufferSubData(GL_ARRAY_BUFFER, 2 * sizeof(points[0]) + 12, sizeof(other), &other);
    CHECK_GL();
#ifndef G31_UBO_RECORD
    TEST(pixels(profile, 2 * scene));
#endif
    glDeleteVertexArrays(1, &vao);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(count, bo);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
    printf(PREFIX "flat %s delta=%u draws=3 instances=2+2+1 restart=255 convention=%s "
           "stride=16 offset=12 rejected=%d%s " RESULT "\n", label[profile], 2 * scene,
           profile == CORE ? "last/first/last" : "last/last/last", 4 + (profile == CORE) + (int)scene,
           scene ? " texels=6/8/7 bytes=27/35/31 block=32 arrayStride=16" : "");
    return true;
}
