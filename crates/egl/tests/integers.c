/* Each row tests one integer TBO format. Read small values on the left
 * and high bits on the right, including the default 0, 0, 1 expansion. */
#define PROBE_NAME "integer texels"
#define PROBE_SCENES 2
#define EXTRA_PROCEDURES(X)                                      \
    X(glActiveTexture, PFNGLACTIVETEXTUREPROC)                   \
    X(glBindTexture, PFNGLBINDTEXTUREPROC)                       \
    X(glDeleteTextures, PFNGLDELETETEXTURESPROC)                 \
    X(glDrawArrays, PFNGLDRAWARRAYSPROC)                         \
    X(glGenTextures, PFNGLGENTEXTURESPROC)                       \
    X(glGetTexLevelParameteriv, PFNGLGETTEXLEVELPARAMETERIVPROC) \
    X(glTexBuffer, PFNGLTEXBUFFERPROC)                           \
    X(glUniform1i, PFNGLUNIFORM1IPROC)                           \
    X(glUniform4f, PFNGLUNIFORM4FPROC)                           \
    X(glVertexAttribIPointer, PFNGLVERTEXATTRIBIPOINTERPROC)
#include "gl-probe.h"

enum { UNIT = 2, POINT = 3, HALF = SIDE / 2, TBO = GL_TEXTURE_BUFFER };
enum { LITERAL, BLOCK, FLAT };
static const struct format {
    GLenum type[2];
    unsigned lanes, bytes;
} formats[] = {
    {{GL_R8I, GL_R8UI}, 1, 1}, {{GL_RG8I, GL_RG8UI}, 2, 1}, {{GL_RGBA8I, GL_RGBA8UI}, 4, 1},
    {{GL_R16I, GL_R16UI}, 1, 2}, {{GL_RG16I, GL_RG16UI}, 2, 2}, {{GL_RGBA16I, GL_RGBA16UI}, 4, 2},
    {{GL_R32I, GL_R32UI}, 1, 4}, {{GL_RG32I, GL_RG32UI}, 2, 4}, {{GL_RGBA32I, GL_RGBA32UI}, 4, 4},
    {{GL_RGB32I, GL_RGB32UI}, 3, 4}
};
static const char *const version[] = {
    "#version 330 core\n",
    "#version 320 es\nprecision highp float;\nprecision highp int;\n",
    "#version 140\n"
};
static const char *const fragment[] = {
    "void main(){result=vec4(texelFetch(src,1))*scale+bias;}\n",
    "layout(std140) uniform Pick {int pick;};\n"
    "void main(){result=vec4(texelFetch(src,pick))*scale+bias;}\n",
    "flat in int coord;\n"
    "void main(){result=vec4(texelFetch(src,coord))*scale+bias;}\n"
};

static bool program(GLuint p, unsigned profile, unsigned scene, unsigned route)
{
    const bool plain = profile == COMPAT;
    const bool flat = route == FLAT;
    const char *vs[] = {
        version[profile], plain ? "" : "layout(location=0) ", "in vec2 position;\n",
        flat && !plain ? "layout(location=1) " : "",
        flat ? "in int first;flat out int coord;\n" : "",
        "void main(){gl_Position=vec4(position,0.0,1.0);", flat ? "coord=first;}\n" : "}\n"
    };
    const char *fs[] = {
        version[profile], profile == ES ? "uniform highp " : "uniform ",
        scene ? "usamplerBuffer src;\n" : "isamplerBuffer src;\n",
        "uniform vec4 scale;uniform vec4 bias;\n", plain ? "" : "layout(location=0) ",
        "out vec4 result;\n", fragment[route]
    };
    TEST(p && shader_source(p, GL_VERTEX_SHADER, profile, 7, vs));
    TEST(shader_source(p, GL_FRAGMENT_SHADER, profile, 7, fs));
    if (plain && flat)
        glBindAttribLocation(p, 1, "first");
    TEST(link_program(p, profile));
    if (flat)
        TEST(glGetAttribLocation(p, "first") == 1);
    if (route == BLOCK) {
        GLuint block = glGetUniformBlockIndex(p, "Pick");
        TEST(block != GL_INVALID_INDEX);
        glUniformBlockBinding(p, block, POINT);
        TEST(block_value(p, block, GL_UNIFORM_BLOCK_BINDING, POINT));
        TEST(block_value(p, block, GL_UNIFORM_BLOCK_DATA_SIZE, 16));
    }
    const GLchar *name = "src";
    GLuint index = GL_INVALID_INDEX;
    glGetUniformIndices(p, 1, &name, &index);
    TEST(index != GL_INVALID_INDEX);
    GLint type = 0;
    glGetActiveUniformsiv(p, 1, &index, GL_UNIFORM_TYPE, &type);
    TEST(type == (scene ? GL_UNSIGNED_INT_SAMPLER_BUFFER : GL_INT_SAMPLER_BUFFER));
    GLint sampler = glGetUniformLocation(p, name), bias = glGetUniformLocation(p, "bias");
    TEST(sampler >= 0 && bias >= 0);
    glUniform1i(sampler, UNIT);
    GLfloat shift = scene ? 0 : 128.0f / 255;
    glUniform4f(bias, shift, shift, shift, shift);
    CHECK_GL();
    return true;
}

/* Keep every unselected texel different from both expected halves. The
 * high pattern is INT_MIN, INT_MAX, all ones and 0x3d in the top byte. */
static bool stripe(GLuint p, GLuint data, unsigned scene, unsigned row, unsigned half)
{
    const struct format f = formats[row];
    const unsigned stride = f.lanes * f.bytes;
    const unsigned pick = f.bytes == 1 ? 1 : f.bytes == 2 ? 1 + half : 2;
    if (f.bytes == 2) {
        GLint word = (GLint)pick;
        glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof(word), &word);
    }
    const uint32_t small[] = {scene ? 161u : (uint32_t)-95, 47, scene ? 219u : (uint32_t)-37, 63};
    const uint32_t high[] = {0x80000000u, 0x7fffffffu, 0xffffffffu, 0x3d000000u};
    const unsigned shift = 8 * (4 - f.bytes);
    GLubyte raw[3 * 16];
    memset(raw, 0x55, sizeof(raw));
    for (unsigned i = 0; i < f.lanes; ++i) {
        const uint32_t word = half ? high[i] >> shift : small[i];
        for (unsigned k = 0; k < f.bytes; ++k)
            raw[pick * stride + i * f.bytes + k] = (GLubyte)(word >> (8 * k));
    }
    glBufferData(TBO, 3 * stride, raw, GL_DYNAMIC_DRAW);
    glTexBuffer(TBO, f.type[scene], data);
    GLint width = 0, type = 0;
    glGetTexLevelParameteriv(TBO, 0, GL_TEXTURE_WIDTH, &width);
    glGetTexLevelParameteriv(TBO, 0, GL_TEXTURE_INTERNAL_FORMAT, &type);
    TEST(width == 3 && type == (GLint)f.type[scene]);
    /* Keep the high byte of each real channel. Amplify missing alpha
     * separately so a zero or a stale byte cannot pass as the default one. */
    const GLfloat scale = (1.0f / 255) / (half ? 1u << (24 - shift) : 1u);
    const GLfloat missing = 73.0f / 255;
    GLint location = glGetUniformLocation(p, "scale");
    TEST(location >= 0);
    glUniform4f(location, scale, f.lanes > 1 ? scale : missing, f.lanes > 2 ? scale : missing,
                f.lanes > 3 ? scale : missing);
    glViewport((GLint)half * HALF, (GLint)row, HALF, 1);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_GL();
#ifdef G31_UBO_RECORD
    TEST(dispatch->pending());
#endif
    return true;
}

#ifndef G31_UBO_RECORD
static bool pixels(unsigned scene, unsigned rows)
{
    /* Independent RGBA8 targets for small, high 8-bit, high 16/32-bit. */
    static const GLubyte expected[2][3][4] = {
        {{33, 175, 91, 191}, {0, 255, 127, 189}, {0, 255, 128, 189}},
        {{161, 47, 219, 63}, {128, 127, 255, 61}, {128, 128, 255, 61}}
    };
    static const GLubyte absent[2][4] = {{128, 128, 128, 201}, {0, 0, 0, 73}};
    GLubyte got[SIDE][SIDE][4];
    memset(got, 0xa5, sizeof(got));
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, got);
    CHECK_GL();
    for (unsigned y = 0; y < SIDE; ++y) {
        for (unsigned x = 0; x < SIDE; ++x) {
            GLubyte want[4] = {0};
            if (y < rows) {
                memcpy(want, absent[scene], 4);
                const unsigned sample = x < HALF ? 0 : formats[y].bytes == 1 ? 1 : 2;
                memcpy(want, expected[scene][sample], formats[y].lanes);
            }
            if (memcmp(got[y][x], want, 4)) {
                const GLubyte *v = got[y][x];
                fprintf(stderr, "pixel %u,%u got %u/%u/%u/%u expected %u/%u/%u/%u\n",
                        x, y, v[0], v[1], v[2], v[3], want[0], want[1], want[2], want[3]);
                return false;
            }
        }
    }
    return true;
}
#endif

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    (void)reference;
    const unsigned rows = profile == ES ? 10 : 9;
    GLuint vao = 0, bo[3] = {0}, tex = 0;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, bo);
    glGenTextures(1, &tex);
    TEST(vao && bo[0] && bo[1] && bo[2] && tex);
    static const GLfloat pos[6][2] = {{-1, -1}, {1, -1}, {-1, 1}, {-1, 1}, {1, -1}, {1, 1}};
    static const GLint first[6] = {2, 2, 2, 2, 2, 2};
    glBindBuffer(GL_ARRAY_BUFFER, bo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(pos) + sizeof(first), NULL, GL_STATIC_DRAW);
    glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof(pos), pos);
    glBufferSubData(GL_ARRAY_BUFFER, sizeof(pos), sizeof(first), first);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, NULL);
    glEnableVertexAttribArray(0);
    glVertexAttribIPointer(1, 1, GL_INT, 4, (const void *)(uintptr_t)sizeof(pos));
    glEnableVertexAttribArray(1);
    glBindBuffer(GL_UNIFORM_BUFFER, bo[1]);
    glBufferData(GL_UNIFORM_BUFFER, 272, NULL, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, POINT, bo[1], 256, 16);
    glActiveTexture(GL_TEXTURE0 + UNIT);
    glBindTexture(TBO, tex);
    glBindBuffer(TBO, bo[2]);
    TEST(integer(GL_TEXTURE_BINDING_BUFFER, (GLint)tex));
#ifdef G31_UBO_RECORD
    TEST(!dispatch->pending());
#else
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
#endif
    for (unsigned route = LITERAL; route <= FLAT; ++route) {
        GLuint p = glCreateProgram();
        TEST(program(p, profile, scene, route));
        for (unsigned row = route * 3; row < (route == FLAT ? rows : route * 3 + 3); ++row)
            for (unsigned half = 0; half < 2; ++half)
                TEST(stripe(p, bo[2], scene, row, half));
        glUseProgram(0);
        glDeleteProgram(p);
    }
    glBufferData(TBO, 0, NULL, GL_DYNAMIC_DRAW);
    CHECK_GL();
#ifndef G31_UBO_RECORD
    TEST(pixels(scene, rows));
#endif
    glDeleteTextures(1, &tex);
    glDeleteBuffers(3, bo);
    glDeleteVertexArrays(1, &vao);
    CHECK_GL();
    printf(PREFIX "integers %s type=%s formats=%u draws=%u coordinates=literal/ubo/flat "
           "bits=8/16/32 alpha=default " RESULT "\n", label[profile],
           scene ? "uint" : "int", rows, rows * 2);
    return true;
}
