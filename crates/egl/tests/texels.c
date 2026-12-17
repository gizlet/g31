/* Texture buffers on GL core, GLES and GL 3.1 compatibility. Render
 * against Mesa or an explicitly selected board, or compile with
 * G31_UBO_RECORD to check state and draw recording in the core alone. */
#define PROBE_NAME "texture selectors"
#define PROBE_SCENES 1
#define EXTRA_PROCEDURES(X)                                      \
    X(glActiveTexture, PFNGLACTIVETEXTUREPROC)                   \
    X(glBindTexture, PFNGLBINDTEXTUREPROC)                       \
    X(glDeleteTextures, PFNGLDELETETEXTURESPROC)                 \
    X(glDrawElementsInstanced, PFNGLDRAWELEMENTSINSTANCEDPROC)   \
    X(glGenTextures, PFNGLGENTEXTURESPROC)                       \
    X(glGetTexLevelParameteriv, PFNGLGETTEXLEVELPARAMETERIVPROC) \
    X(glTexBuffer, PFNGLTEXBUFFERPROC)                           \
    X(glTexBufferRange, PFNGLTEXBUFFERRANGEPROC)                 \
    X(glUniform1i, PFNGLUNIFORM1IPROC)
#include "gl-probe.h"

enum { UNIT = 2, POINT = 3 };
#define TBO GL_TEXTURE_BUFFER
static const char *const version[] = {
    "#version 330 core\n",
    "#version 320 es\nprecision highp float;\nprecision highp int;\n",
    "#version 140\n"
};
static const char *const vertex[] = {
    "layout(location=0) in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n",
    "in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n"
};
static const char *const fragment[] = {
    "layout(std140) uniform Select { int pick; } selection;\n"
    "layout(location=0) out vec4 result;\n"
    "void main(){result=texelFetch(src,selection.pick);}\n",
    "layout(std140) uniform Select { int pick; };\n"
    "out vec4 result;\n"
    "void main(){result=texelFetch(src,pick);}\n"
};

static bool attach(GLuint p, GLenum stage, unsigned profile)
{
    const bool fs = stage == GL_FRAGMENT_SHADER;
    const bool plain = profile == COMPAT;
    const char *sampler =
        profile == ES ? "uniform highp samplerBuffer src;\n" : "uniform samplerBuffer src;\n";
    const char *parts[] = {version[profile], fs ? sampler : "",
                           fs ? fragment[plain] : vertex[plain]};
    return shader_source(p, stage, profile, 3, parts);
}

static bool program(GLuint p, unsigned profile)
{
    TEST(p && attach(p, GL_VERTEX_SHADER, profile));
    TEST(attach(p, GL_FRAGMENT_SHADER, profile) && link_program(p, profile));
    GLuint id = glGetUniformBlockIndex(p, "Select");
    TEST(id != GL_INVALID_INDEX);
    glUniformBlockBinding(p, id, POINT);
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_BINDING, POINT));
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_DATA_SIZE, 16));
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS, 1));
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER, 1));
    const GLchar *names[] = {profile == COMPAT ? "pick" : "Select.pick", "src"};
    GLuint ids[2] = {GL_INVALID_INDEX, GL_INVALID_INDEX};
    glGetUniformIndices(p, 2, names, ids);
    TEST(ids[0] != GL_INVALID_INDEX && ids[1] != GL_INVALID_INDEX && ids[0] != ids[1]);
    GLint values[2] = {0};
    glGetActiveUniformsiv(p, 2, ids, GL_UNIFORM_TYPE, values);
    TEST(values[0] == GL_INT && values[1] == GL_SAMPLER_BUFFER);
    glGetActiveUniformsiv(p, 2, ids, GL_UNIFORM_OFFSET, values);
    TEST(values[0] == 0 && values[1] == -1);
    TEST(glGetUniformLocation(p, names[0]) == -1);
    GLint src = glGetUniformLocation(p, "src");
    TEST(src >= 0);
    glUniform1i(src, UNIT);
    CHECK_GL();
    return true;
}

static bool level(GLenum key, GLint expected)
{
    GLint actual = -77;
    glGetTexLevelParameteriv(TBO, 0, key, &actual);
    CHECK_GL();
    if (actual != expected) {
        fprintf(stderr, "level key 0x%x got %d expected %d\n", key, actual, expected);
        return false;
    }
    return true;
}

static bool stripe(unsigned row, GLuint name, GLenum format, int count, GLint pick)
{
    TEST(level(GL_TEXTURE_BUFFER_DATA_STORE_BINDING, (GLint)name));
    TEST(level(GL_TEXTURE_WIDTH, count));
    TEST(level(GL_TEXTURE_INTERNAL_FORMAT, (GLint)format));
    TEST(0 <= pick && pick < count);
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof(pick), &pick);
    glViewport(0, (GLint)row, SIDE, 1);
    glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 2);
    CHECK_GL();
#ifdef G31_UBO_RECORD
    TEST(dispatch->pending());
#endif
    return true;
}

/* No texelFetch or block in this program. Encode the number of complete
 * RGBA8 texels directly in the red byte. Blue and alpha distinguish an
 * actual draw from the untouched clear rows. */
static bool extent_only(unsigned profile, GLuint a, GLuint b)
{
    GLuint p = glCreateProgram();
    TEST(p && attach(p, GL_VERTEX_SHADER, profile));
    const char *parts[] = {
        version[profile],
        profile == ES ? "uniform highp samplerBuffer src;\n" : "uniform samplerBuffer src;\n",
        "out vec4 result;\n"
        "void main(){int n=textureSize(src);"
        "result=vec4(float(n)*0.00392156862745,0.0,1.0,1.0);}\n"
    };
    TEST(shader_source(p, GL_FRAGMENT_SHADER, profile, 3, parts));
    TEST(link_program(p, profile));
    GLint src = glGetUniformLocation(p, "src");
    TEST(src >= 0);
    glUniform1i(src, UNIT);

    /* A -> B -> resized B (no reattach) -> original A. Change A once
     * more before readback. No recorded row should see the final 13. */
    const GLuint stores[] = {a, b, b, a};
    const GLsizeiptr sizes[] = {15, 39, 23, 0};
    const GLint widths[] = {3, 9, 5, 3};
    GLubyte poison[55];
    memset(poison, 0x7d, sizeof(poison));
    for (unsigned i = 0; i < 4; ++i) {
        glBindBuffer(TBO, stores[i]);
        if (sizes[i])
            glBufferData(TBO, sizes[i], poison, GL_DYNAMIC_DRAW);
        if (i != 2)
            glTexBuffer(TBO, GL_RGBA8, stores[i]);
        TEST(level(GL_TEXTURE_BUFFER_DATA_STORE_BINDING, (GLint)stores[i]));
        TEST(level(GL_TEXTURE_WIDTH, widths[i]));
        glViewport(0, 10 + (GLint)i, SIDE, 1);
        glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, NULL, 1);
        CHECK_GL();
#ifdef G31_UBO_RECORD
        TEST(dispatch->pending());
#endif
    }
    glBufferData(TBO, sizeof(poison), poison, GL_DYNAMIC_DRAW);
    TEST(level(GL_TEXTURE_WIDTH, 13));
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
    return true;
}

#ifndef G31_UBO_RECORD
static bool pixels(void)
{
    static const GLubyte expected[SIDE][4] = {
        {21, 43, 65, 87},   {91, 113, 135, 157},  {43, 0, 0, 255},  {0, 0, 255, 255},
        {0, 255, 255, 255}, {233, 201, 179, 161}, {21, 43, 65, 87}, {17, 69, 101, 255},
        {7, 13, 19, 31},    {137, 0, 0, 255},
        {3, 0, 255, 255},   {9, 0, 255, 255},     {5, 0, 255, 255},  {3, 0, 255, 255}};
    GLubyte data[SIDE][SIDE][4] = {0};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, data);
    CHECK_GL();
    for (int y = 0; y < SIDE; y++) {
        for (int x = 0; x < SIDE; x++) {
            const GLubyte *p = data[y][x];
            if (memcmp(p, expected[y], 4)) {
                fprintf(stderr, "stripe %d pixel %d,%d got %u/%u/%u/%u\n", y, x, y, p[0], p[1],
                        p[2], p[3]);
                return false;
            }
        }
    }
    return true;
}
#endif

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    (void)scene;
    GLuint p = glCreateProgram();
    TEST(program(p, profile));
    GLuint v = 0, bo[5] = {0}, tex = 0;
    glGenVertexArrays(1, &v);
    glBindVertexArray(v);
    glGenBuffers(5, bo);
    glGenTextures(1, &tex);
    TEST(v && bo[0] && bo[1] && bo[2] && bo[3] && bo[4] && tex);
    static const GLfloat points[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    static const GLushort order[] = {0, 1, 2, 2, 1, 3};
    glBindBuffer(GL_ARRAY_BUFFER, bo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(points), points, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 8, NULL);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, bo[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(order), order, GL_STATIC_DRAW);
    GLubyte selectors[320];
    memset(selectors, 0xa7, sizeof(selectors));
    glBindBuffer(GL_UNIFORM_BUFFER, bo[2]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(selectors), selectors, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, POINT, bo[2], 256, 16);
    TEST(integer(GL_UNIFORM_BUFFER_BINDING, (GLint)bo[2]));
    glActiveTexture(GL_TEXTURE0 + UNIT);
    glBindTexture(TBO, tex);
    TEST(integer(GL_TEXTURE_BINDING_BUFFER, (GLint)tex));
    const GLuint a = bo[3], b = bo[4];
    const GLubyte bytes[] = {9,  10, 11, 12, 21,  43,  65,  87,  40,
                             30, 20, 10, 91, 113, 135, 157, 0xa3};
    glBindBuffer(TBO, a);
    glBufferData(TBO, sizeof(bytes), bytes, GL_DYNAMIC_DRAW);
    glTexBuffer(TBO, GL_RGBA8, a);
    CHECK_GL();
#ifdef G31_UBO_RECORD
    TEST(!dispatch->pending());
#else
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
#endif
    TEST(stripe(0, a, GL_RGBA8, 4, 1));
    const GLfloat colors[][4] = {{1, 0, 0, 1}, {0, 1, 0, 1}, {0, 0, 1, 1}, {1, 0, 1, 1}};
    glBindBuffer(TBO, b);
    glBufferData(TBO, sizeof(colors), colors, GL_DYNAMIC_DRAW);
    TEST(integer(GL_TEXTURE_BUFFER_BINDING, (GLint)b));
    TEST(stripe(1, a, GL_RGBA8, 4, 3));
    glTexBuffer(TBO, GL_R8, a);
    TEST(stripe(2, a, GL_R8, 17, 5));
    glTexBuffer(TBO, GL_RGBA32F, b);
    TEST(stripe(3, b, GL_RGBA32F, 4, 2));
    const GLfloat replacement[][4] = {
        {1, 1, 1, 1}, {1, 0, 1, 1}, {1, 0, 0, 1}, {1, 1, 0, 1}, {0, 1, 1, 1}};
    glBufferData(TBO, sizeof(replacement), replacement, GL_DYNAMIC_DRAW);
    TEST(stripe(4, b, GL_RGBA32F, 5, 4));
    glTexBuffer(TBO, GL_R8, 0);
    TEST(level(GL_TEXTURE_BUFFER_DATA_STORE_BINDING, 0));
    glBindBuffer(TBO, a);
    const GLubyte patch[] = {233, 201, 179, 161};
    glBufferSubData(TBO, 0, 4, patch);
    glTexBuffer(TBO, GL_RGBA8, a);
    TEST(stripe(5, a, GL_RGBA8, 4, 0));
    /* Compatibility and ES permit an implicit new object with this name.
     * Core GL requires a generated name. The reference provider can pick
     * a different one and must still preserve the old attached data. */
    glDeleteBuffers(1, &a);
    TEST(integer(GL_TEXTURE_BUFFER_BINDING, 0));
    if (profile == CORE) {
        bo[3] = 0;
        glGenBuffers(1, &bo[3]);
        CHECK_GL();
    }
    const GLuint replacement_name = bo[3];
    const bool reused = replacement_name == a;
    TEST(replacement_name && (reused || (reference && profile == CORE)));
    const GLubyte reborn[24] = {0, 1, 2, 3, 17, 69, 101, 255};
    glBindBuffer(TBO, replacement_name);
    glBufferData(TBO, sizeof(reborn), reborn, GL_DYNAMIC_DRAW);
    TEST(stripe(6, a, GL_RGBA8, 4, 1));
    glTexBuffer(TBO, GL_RGBA8, replacement_name);
    TEST(stripe(7, replacement_name, GL_RGBA8, 6, 1));

    const bool ranged = profile == ES;
    GLint at = 0;
    if (ranged) {
        GLint alignment = 0;
        glGetIntegerv(GL_TEXTURE_BUFFER_OFFSET_ALIGNMENT, &alignment);
        TEST(alignment > 0 && alignment <= 256);
        at = ((64 + alignment - 1) / alignment) * alignment;
    }
    GLubyte next[640];
    memset(next, 0xbf, sizeof(next));
    memcpy(next + at + 8, (GLubyte[]){7, 13, 19, 31}, 4);
    next[2 * at + 4] = 137;
    glBufferData(TBO, sizeof(next), next, GL_DYNAMIC_DRAW);
    if (ranged) {
        glTexBufferRange(TBO, GL_RGBA8, replacement_name, at, 17);
        TEST(level(GL_TEXTURE_BUFFER_OFFSET, at) && level(GL_TEXTURE_BUFFER_SIZE, 17));
    } else {
        glTexBuffer(TBO, GL_RGBA8, replacement_name);
    }
    TEST(stripe(8, replacement_name, GL_RGBA8, ranged ? 4 : 160, 2));
    if (ranged) {
        glTexBufferRange(TBO, GL_R8, replacement_name, 2 * at, 5);
        TEST(level(GL_TEXTURE_BUFFER_OFFSET, 2 * at) && level(GL_TEXTURE_BUFFER_SIZE, 5));
    } else {
        glTexBuffer(TBO, GL_R8, replacement_name);
    }
    TEST(stripe(9, replacement_name, GL_R8, ranged ? 5 : 640, 4));
    TEST(extent_only(profile, replacement_name, b));
    /* No flush or intermediate readback. Last mutations must not replace
     * any source retained by a previously recorded draw. */
    GLint last = 0;
    glBufferSubData(GL_UNIFORM_BUFFER, 256, sizeof(last), &last);
    memcpy(selectors + 256, &last, sizeof(last));
    glTexBuffer(TBO, GL_R8, 0);
    glDeleteTextures(1, &tex);
    glDeleteBuffers(2, bo + 3);
    CHECK_GL();
#ifndef G31_UBO_RECORD
    TEST(pixels());
    if (!reference) {
        const char *request = getenv("G31_GL_TEXEL_EXTENT");
        const bool full = request && !strcmp(request, "full");
        printf("G31 diagnostic extent-only %s request=%s widths=3/9/5/3 final=13 pixels=64\n",
               label[profile], full ? "full" : "default");
    }
#endif
    const void *data = glMapBufferRange(GL_UNIFORM_BUFFER, 0, sizeof(selectors), GL_MAP_READ_BIT);
    TEST(data);
    bool intact = !memcmp(data, selectors, sizeof(selectors));
    TEST(glUnmapBuffer(GL_UNIFORM_BUFFER) && intact);
    glDeleteBuffers(3, bo);
    glDeleteVertexArrays(1, &v);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
    printf(PREFIX "selector %s formats=R8/RGBA8/RGBA32F draws=10 instances=20 ranges=%u "
                  "picks=1/3/5/2/4/0/1/1/2/4 orphan=4-5 reattach=4-6 name=%s ubo=320 extent=3/9/5/3 final=13 " RESULT "\n",
           label[profile], ranged ? 2u : 0u, reused ? "reused" : "fresh");
    return true;
}
