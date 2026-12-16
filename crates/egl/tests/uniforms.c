/* Real GL uniform block reflection and ordered draw snapshots.
 * --reference selects Mesa GL core and ES. --compat-reference uses a
 * separate 3.1 compatibility process with an unnamed block instance.
 * Both board modes require G31_DIAGNOSTIC=1 and a single 50_g31.json.
 * Link with -lEGL -lOpenGL -lGLESv2 -lgbm. With G31_UBO_RECORD, link
 * only the packaged core and use --record for a CPU-only ABI check. */
#define _POSIX_C_SOURCE 200809L
#ifdef G31_UBO_RECORD
#include <g31_core.h>
#else
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES 1
#include <gbm.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>
#endif
#include <GL/glcorearb.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef G31_UBO_RECORD
/* Resolve exactly the GL procedures used by the shared non-pixel path.
 * These contexts are never associated with a render file. */
static const struct g31_gl_api *dispatch;
#define PROCEDURES(X) \
    X(glAttachShader, PFNGLATTACHSHADERPROC) \
    X(glBindAttribLocation, PFNGLBINDATTRIBLOCATIONPROC) \
    X(glBindBuffer, PFNGLBINDBUFFERPROC) \
    X(glBindBufferBase, PFNGLBINDBUFFERBASEPROC) \
    X(glBindBufferRange, PFNGLBINDBUFFERRANGEPROC) \
    X(glBindVertexArray, PFNGLBINDVERTEXARRAYPROC) \
    X(glBufferData, PFNGLBUFFERDATAPROC) \
    X(glBufferSubData, PFNGLBUFFERSUBDATAPROC) \
    X(glCompileShader, PFNGLCOMPILESHADERPROC) \
    X(glCreateProgram, PFNGLCREATEPROGRAMPROC) \
    X(glCreateShader, PFNGLCREATESHADERPROC) \
    X(glDeleteBuffers, PFNGLDELETEBUFFERSPROC) \
    X(glDeleteProgram, PFNGLDELETEPROGRAMPROC) \
    X(glDeleteShader, PFNGLDELETESHADERPROC) \
    X(glDeleteVertexArrays, PFNGLDELETEVERTEXARRAYSPROC) \
    X(glDrawArrays, PFNGLDRAWARRAYSPROC) \
    X(glEnableVertexAttribArray, PFNGLENABLEVERTEXATTRIBARRAYPROC) \
    X(glGenBuffers, PFNGLGENBUFFERSPROC) \
    X(glGenVertexArrays, PFNGLGENVERTEXARRAYSPROC) \
    X(glGetActiveUniform, PFNGLGETACTIVEUNIFORMPROC) \
    X(glGetActiveUniformBlockName, PFNGLGETACTIVEUNIFORMBLOCKNAMEPROC) \
    X(glGetActiveUniformBlockiv, PFNGLGETACTIVEUNIFORMBLOCKIVPROC) \
    X(glGetActiveUniformsiv, PFNGLGETACTIVEUNIFORMSIVPROC) \
    X(glGetAttribLocation, PFNGLGETATTRIBLOCATIONPROC) \
    X(glGetError, PFNGLGETERRORPROC) \
    X(glGetIntegeri_v, PFNGLGETINTEGERI_VPROC) \
    X(glGetIntegerv, PFNGLGETINTEGERVPROC) \
    X(glGetProgramInfoLog, PFNGLGETPROGRAMINFOLOGPROC) \
    X(glGetProgramiv, PFNGLGETPROGRAMIVPROC) \
    X(glGetShaderInfoLog, PFNGLGETSHADERINFOLOGPROC) \
    X(glGetShaderiv, PFNGLGETSHADERIVPROC) \
    X(glGetUniformBlockIndex, PFNGLGETUNIFORMBLOCKINDEXPROC) \
    X(glGetUniformIndices, PFNGLGETUNIFORMINDICESPROC) \
    X(glGetUniformLocation, PFNGLGETUNIFORMLOCATIONPROC) \
    X(glLinkProgram, PFNGLLINKPROGRAMPROC) \
    X(glMapBufferRange, PFNGLMAPBUFFERRANGEPROC) \
    X(glShaderSource, PFNGLSHADERSOURCEPROC) \
    X(glUniform4f, PFNGLUNIFORM4FPROC) \
    X(glUniformBlockBinding, PFNGLUNIFORMBLOCKBINDINGPROC) \
    X(glUnmapBuffer, PFNGLUNMAPBUFFERPROC) \
    X(glUseProgram, PFNGLUSEPROGRAMPROC) \
    X(glVertexAttribPointer, PFNGLVERTEXATTRIBPOINTERPROC) \
    X(glViewport, PFNGLVIEWPORTPROC)
#define DECLARE(name, type) static type name;
PROCEDURES(DECLARE)
#undef DECLARE

static bool load_core(void)
{
    const uint64_t required = G31_SHADER_OBJECTS | G31_CONDITIONAL_BIND |
        G31_LINEAR_DRAWS | G31_RASTER | G31_FRAMEBUFFER | G31_LEGACY_STATE;
    const struct g31_api_v1 *api = (const void *)g31_get_api_v1(1, 0, sizeof(*api), required);
    if (!api || !api->gl || !(dispatch = api->gl()) || !dispatch->create ||
        !dispatch->bind || !dispatch->unbind || !dispatch->destroy || !dispatch->get_proc ||
        !dispatch->configure || !dispatch->pending || !dispatch->is_current)
        return false;
#define LOAD(name, type) do { \
    const void *p = dispatch->get_proc(#name); \
    if (!p) { fprintf(stderr, "missing G31 command %s\n", #name); return false; } \
    _Static_assert(sizeof(type) == sizeof(p), "GL function pointer width"); \
    memcpy(&name, &p, sizeof(p)); \
} while (0);
    PROCEDURES(LOAD)
#undef LOAD
    return true;
}
#define PREFIX "G31 record "
#define RESULT "pending=1 pixels=not-read"
#else
#define MESA_JSON "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
#define PREFIX ""
#define RESULT "pixels=256"
#endif

#define TEST(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d failed %s (GL 0x%x)\n", __LINE__, #condition, glGetError()); \
    return false; } } while (0)

#define CHECK_GL() do { GLenum error = glGetError(); if (error != GL_NO_ERROR) { \
    fprintf(stderr, "line %d unexpected GL error 0x%x\n", __LINE__, error); return false; } } while (0)

enum { CORE, ES, COMPAT };
enum { SIDE = 16, WORDS = 20, BYTES = 80, STEP = 256, POINT = 2, OTHER = 5 };
_Static_assert(sizeof(GLfloat) == 4 && WORDS * sizeof(GLfloat) == BYTES, "std140 words");
static const char *const label[] = {"GL core", "GLES", "GL compat"};
static const char *const version[] = {
    "#version 330 core\n",
    "#version 320 es\nprecision highp float;\n",
    "#version 140\n"
};
static const char block[] =
    "layout(std140) uniform Scene {\n"
    "    mat2 basis;\n"
    "    vec2 shift;\n"
    "    float scale;\n"
    "    vec4 tint[2];\n"
    "}";
static const char *const instance[] = {" scene;\n", ";\n"};
static const char *const vertex[] = {
    "layout(location=0) in vec2 position;\n"
    "void main(){gl_Position=vec4((scene.basis[0]*position.x+scene.basis[1]*position.y)*scene.scale+scene.shift,0.0,1.0);}\n",
    "in vec2 position;\n"
    "void main(){gl_Position=vec4((basis[0]*position.x+basis[1]*position.y)*scale+shift,0.0,1.0);}\n"
};
static const char *const fragment[] = {
    "uniform vec4 bias;\n"
    "layout(location=0) out vec4 result;\n"
    "void main(){result=scene.tint[1]+bias;}\n",
    "uniform vec4 bias;\n"
    "out vec4 result;\n"
    "void main(){result=tint[1]+bias;}\n"
};

static const char palette_block[] =
    "layout(std140) uniform Palette {\n"
    "    vec4 tint[2];\n"
    "    int pick;\n"
    "}";
static const char *const palette_instance[] = {" palette;\n", ";\n"};
static const char *const palette_vertex[] = {
    "layout(location=0) in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n",
    "in vec2 position;\n"
    "void main(){gl_Position=vec4(position,0.0,1.0);}\n"
};
static const char *const palette_fragment[] = {
    "layout(location=0) out vec4 result;\n"
    "void main(){result=palette.tint[palette.pick];}\n",
    "out vec4 result;\n"
    "void main(){result=tint[pick];}\n"
};

static bool attach(GLuint p, GLenum stage, unsigned profile, bool dynamic)
{
    const int plain = profile == COMPAT;
    const char *parts[] = {
        version[profile], block, instance[plain],
        stage == GL_VERTEX_SHADER ? vertex[plain] : fragment[plain]
    };
    GLuint shader = glCreateShader(stage);
    TEST(shader);
    if (dynamic) {
        const bool fs = stage == GL_FRAGMENT_SHADER;
        const char *selection[] = {
            version[profile], profile == ES ? "precision highp int;\n" : "",
            fs ? palette_block : "", fs ? palette_instance[plain] : "",
            fs ? palette_fragment[plain] : palette_vertex[plain]
        };
        glShaderSource(shader, 5, selection, NULL);
    } else {
        glShaderSource(shader, 4, parts, NULL);
    }
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char why[1024] = {0};
        glGetShaderInfoLog(shader, sizeof(why), NULL, why);
        fprintf(stderr, "%s stage 0x%x %s\n", label[profile], stage, why);
    }
    glAttachShader(p, shader);
    glDeleteShader(shader);
    TEST(ok);
    CHECK_GL();
    return true;
}

static bool link_scene(GLuint p, unsigned profile, bool dynamic)
{
    TEST(attach(p, GL_VERTEX_SHADER, profile, dynamic));
    TEST(attach(p, GL_FRAGMENT_SHADER, profile, dynamic));
    if (profile == COMPAT)
        glBindAttribLocation(p, 0, "position");
    glLinkProgram(p);
    GLint ok = GL_FALSE;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char why[1024] = {0};
        glGetProgramInfoLog(p, sizeof(why), NULL, why);
        fprintf(stderr, "%s link %s\n", label[profile], why);
    }
    TEST(ok && glGetAttribLocation(p, "position") == 0);
    glUseProgram(p);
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

static bool block_value(GLuint program, GLuint block_id, GLenum key, GLint expected)
{
    GLint got = -77;
    glGetActiveUniformBlockiv(program, block_id, key, &got);
    CHECK_GL();
    if (got != expected) {
        fprintf(stderr, "block property 0x%x expected %d got %d\n", key, expected, got);
        return false;
    }
    return true;
}

static bool reflect(GLuint p, unsigned profile, GLuint block_id, GLint *bias,
                    bool reference, bool *nonzero_alias)
{
    const bool plain = profile == COMPAT;
    GLint n = -1;
    glGetProgramiv(p, GL_ACTIVE_UNIFORMS, &n);
    TEST(n == 5);
    glGetProgramiv(p, GL_ACTIVE_UNIFORM_MAX_LENGTH, &n);
    TEST(n == (plain ? 8 : 14));
    glGetProgramiv(p, GL_ACTIVE_UNIFORM_BLOCKS, &n);
    TEST(n == 1);
    glGetProgramiv(p, GL_ACTIVE_UNIFORM_BLOCK_MAX_NAME_LENGTH, &n);
    TEST(n == 6);
    TEST(block_id == 0);
    TEST(glGetUniformBlockIndex(p, "scene") == GL_INVALID_INDEX);
    TEST(glGetUniformBlockIndex(p, "bias") == GL_INVALID_INDEX);
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_BINDING, 0));
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_NAME_LENGTH, 6));
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_DATA_SIZE, BYTES));
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS, 4));
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER, 1));
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER, 1));
    GLchar name[32];
    GLsizei length = -1;
    glGetActiveUniformBlockName(p, block_id, sizeof(name), &length, name);
    TEST(length == 5 && !strcmp(name, "Scene"));
    memset(name, '#', sizeof(name));
    glGetActiveUniformBlockName(p, block_id, 4, &length, name);
    TEST(length == 3 && !memcmp(name, "Sce\0#", 5));
    CHECK_GL();

    /* Enumeration order is implementation dependent. Resolve canonical
     * names first, then compare identities rather than hard-coded IDs. */
    const GLchar *qualified[] = {"Scene.basis", "Scene.shift", "Scene.scale", "Scene.tint[0]", "bias"};
    const GLchar *unnamed[] = {"basis", "shift", "scale", "tint[0]", "bias"};
    const GLchar **names = plain ? unnamed : qualified;
    const GLenum types[] = {GL_FLOAT_MAT2, GL_FLOAT_VEC2, GL_FLOAT, GL_FLOAT_VEC4, GL_FLOAT_VEC4};
    const GLint sizes[] = {1,1,1,2,1};
    GLuint ids[5];
    glGetUniformIndices(p, 5, names, ids);
    unsigned mask = 0;
    for (int i = 0; i < 5; ++i) {
        TEST(ids[i] < 5);
        mask |= 1u << ids[i];
        GLint size = -1;
        GLenum type = 0;
        glGetActiveUniform(p, ids[i], sizeof(name), &length, &size, &type, name);
        TEST(size == sizes[i] && type == types[i]);
        TEST(length == (int)strlen(names[i]) && !strcmp(name, names[i]));
        GLint loc = glGetUniformLocation(p, names[i]);
        if (i == 4) {
            TEST(loc >= 0);
            *bias = loc;
        } else {
            TEST(loc == -1);
        }
    }
    TEST(mask == 31);
    const GLchar *aliases[] = {
        plain ? "tint" : "Scene.tint", plain ? "tint[1]" : "Scene.tint[1]",
        plain ? "Scene.tint[0]" : "tint[0]", "scene.tint[0]", "Scene.bias", "missing"
    };
    GLuint queried[6];
    glGetUniformIndices(p, 6, aliases, queried);
    TEST(queried[0] == ids[3]);
    /* ES 3.2 sections 7.3.1 and 7.6 identify this array by tint or
     * tint[0]. Some software drivers also accept nonzero elements.
     * Record their behavior separately from the driver requirement. */
    *nonzero_alias = queried[1] == ids[3];
    TEST(queried[1] == GL_INVALID_INDEX || (reference && *nonzero_alias));
    for (int i = 2; i < 6; ++i)
        TEST(queried[i] == GL_INVALID_INDEX);
    CHECK_GL();

    GLint members[5] = {-1,-1,-1,-1,-1};
    glGetActiveUniformBlockiv(p, block_id, GL_UNIFORM_BLOCK_ACTIVE_UNIFORM_INDICES, members);
    mask = 0;
    for (int i = 0; i < 4; ++i) {
        TEST(members[i] >= 0 && members[i] < 5);
        mask |= 1u << members[i];
    }
    TEST(members[4] == -1 && mask == (31u ^ (1u << ids[4])));
    const struct {
        GLenum key;
        GLint values[5];
    } cases[] = {
        {GL_UNIFORM_TYPE, {GL_FLOAT_MAT2,GL_FLOAT_VEC2,GL_FLOAT,GL_FLOAT_VEC4,GL_FLOAT_VEC4}},
        {GL_UNIFORM_SIZE, {1,1,1,2,1}},
        {GL_UNIFORM_NAME_LENGTH, {plain ? 6 : 12, plain ? 6 : 12, plain ? 6 : 12, plain ? 8 : 14, 5}},
        {GL_UNIFORM_BLOCK_INDEX, {0,0,0,0,-1}},
        {GL_UNIFORM_OFFSET, {0,32,40,48,-1}},
        {GL_UNIFORM_ARRAY_STRIDE, {0,0,0,16,-1}},
        {GL_UNIFORM_MATRIX_STRIDE, {16,0,0,0,-1}},
        {GL_UNIFORM_IS_ROW_MAJOR, {0,0,0,0,0}}
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
        GLint got[6] = {-7,-7,-7,-7,-7,-7};
        glGetActiveUniformsiv(p, 5, ids, cases[i].key, got);
        CHECK_GL();
        for (int j = 0; j < 5; ++j) {
            if (got[j] != cases[i].values[j]) {
                fprintf(stderr, "%s field 0x%x expected %d got %d\n",
                        names[j], cases[i].key, cases[i].values[j], got[j]);
                return false;
            }
        }
        TEST(got[5] == -7);
    }
    return true;
}

static bool indexed(GLuint point, GLenum key, GLint expected)
{
    GLint value = -77;
    glGetIntegeri_v(key, point, &value);
    CHECK_GL();
    if (value != expected) {
        fprintf(stderr, "UBO point %u key 0x%x expected %d got %d\n", point, key, expected, value);
        return false;
    }
    return true;
}

static bool range(GLuint point, GLuint name, GLint at)
{
    glBindBufferRange(GL_UNIFORM_BUFFER, point, name, at, BYTES);
    CHECK_GL();
    TEST(integer(GL_UNIFORM_BUFFER_BINDING, (GLint)name));
    TEST(indexed(point, GL_UNIFORM_BUFFER_BINDING, (GLint)name));
    TEST(indexed(point, GL_UNIFORM_BUFFER_START, at));
    TEST(indexed(point, GL_UNIFORM_BUFFER_SIZE, BYTES));
    return true;
}
/* Each record maps a non-square quad to one 8x8 tile. Alternating a
 * quarter-turn and a diagonal matrix exposes transposed columns. Leave
 * all std140 padding and the unused first array element poisoned. */
static void record(GLfloat *dst, unsigned tile)
{
    static const GLfloat colors[4][4] = {
        {.5f, 0, 0, 1}, {0, .75f, 0, .5f}, {0, 0, .5f, 1}, {.25f, 1, 0, .75f}
    };
    const bool rotate = !(tile & 1);
    dst[0] = rotate ? 0 : .25f;
    dst[1] = rotate ? .25f : 0;
    dst[4] = rotate ? -.5f : 0;
    dst[5] = rotate ? 0 : .5f;
    dst[8] = (tile & 1) ? .5f : -.5f;
    dst[9] = (tile & 2) ? .5f : -.5f;
    dst[10] = 2.f;
    memcpy(dst + 16, colors[tile], sizeof(colors[tile]));
}
static bool draw(GLint bias, unsigned tile)
{
    static const GLfloat add[4][4] = {
        {.5f, 0, 0, 0}, {0, .25f, 0, .5f}, {0, 0, .5f, 0}, {.75f, 0, 0, .25f}
    };
    const GLfloat *v = add[tile];
    glUniform4f(bias, v[0], v[1], v[2], v[3]);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    CHECK_GL();
#ifdef G31_UBO_RECORD
    TEST(dispatch->pending());
#endif
    return true;
}

#ifndef G31_UBO_RECORD
static bool pixels(void)
{
    const GLubyte want[][4] = {
        {255,0,0,255}, {0,255,0,255}, {0,0,255,255}, {255,255,0,255}
    };
    GLubyte actual[SIDE][SIDE][4] = {0};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, actual);
    CHECK_GL();
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            unsigned tile = (x >= 8) + 2 * (y >= 8);
            const GLubyte *p = actual[y][x];
            if (memcmp(p, want[tile], 4)) {
                fprintf(stderr, "tile %u pixel %d,%d got %u/%u/%u/%u\n", tile, x, y, p[0], p[1], p[2], p[3]);
                return false;
            }
        }
    }
    return true;
}

#endif

static bool exercise(unsigned profile, bool reference)
{
    GLuint p = glCreateProgram();
    TEST(p && link_scene(p, profile, false));
    const GLuint block_id = glGetUniformBlockIndex(p, "Scene");
    GLint bias = -1;
    bool nonzero_alias = false;
    TEST(reflect(p, profile, block_id, &bias, reference, &nonzero_alias));
    GLint align = 0, capacity = 0, limit = 0;
    glGetIntegerv(GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT, &align);
    glGetIntegerv(GL_MAX_UNIFORM_BLOCK_SIZE, &capacity);
    glGetIntegerv(GL_MAX_UNIFORM_BUFFER_BINDINGS, &limit);
    CHECK_GL();
    TEST(align > 1 && STEP % align == 0 && capacity >= BYTES && limit > OTHER);

    GLuint vao = 0, names[3] = {0};
    glGenVertexArrays(1, &vao);
    glGenBuffers(3, names);
    TEST(vao && names[0] && names[1] && names[2]);
    glBindVertexArray(vao);
    static const GLfloat vertices[][2] = {
        {-1,-.5f}, {1,-.5f}, {-1,.5f}, {-1,.5f}, {1,-.5f}, {1,.5f}
    };
    glBindBuffer(GL_ARRAY_BUFFER, names[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(vertices), vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(vertices[0]), NULL);
    glEnableVertexAttribArray(0);
    glViewport(0, 0, SIDE, SIDE);
#ifndef G31_UBO_RECORD
    glClearColor(1, 0, 1, 0);
    glClear(GL_COLOR_BUFFER_BIT);
#endif

    GLfloat arena[3 * STEP / sizeof(GLfloat)];
    for (size_t i = 0; i < sizeof(arena) / sizeof(arena[0]); ++i) arena[i] = -37.f;
    record(arena + STEP / sizeof(GLfloat), 0);
    record(arena + 2 * STEP / sizeof(GLfloat), 1);
    glBindBuffer(GL_UNIFORM_BUFFER, names[1]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(arena), arena, GL_STATIC_DRAW);
    TEST(range(POINT, names[1], STEP));
    TEST(range(OTHER, names[1], 2 * STEP));
    glUniformBlockBinding(p, block_id, POINT);
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_BINDING, POINT));

    glUniformBlockBinding(p, GL_INVALID_INDEX, OTHER);
    TEST(glGetError() == GL_INVALID_VALUE);
    glUniformBlockBinding(p, block_id, (GLuint)limit);
    TEST(glGetError() == GL_INVALID_VALUE);
    glBindBufferRange(GL_UNIFORM_BUFFER, POINT, names[1], 1, BYTES);
    TEST(glGetError() == GL_INVALID_VALUE);
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_BINDING, POINT));
    TEST(indexed(POINT, GL_UNIFORM_BUFFER_START, STEP));

    /* Change program binding, then slot, then orphan the same store.
     * No finish or readback between any of the four draws. */
#ifdef G31_UBO_RECORD
    TEST(!dispatch->pending());
#endif
    TEST(draw(bias, 0));
    glUniformBlockBinding(p, block_id, OTHER);
    TEST(block_value(p, block_id, GL_UNIFORM_BLOCK_BINDING, OTHER));
    TEST(draw(bias, 1));
    GLfloat second[WORDS];
    for (int i = 0; i < WORDS; ++i) second[i] = -83.f;
    record(second, 2);
    glBindBuffer(GL_UNIFORM_BUFFER, names[2]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(second), second, GL_DYNAMIC_DRAW);
    glBindBufferBase(GL_UNIFORM_BUFFER, OTHER, names[2]);
    TEST(indexed(OTHER, GL_UNIFORM_BUFFER_BINDING, (GLint)names[2]));
    TEST(indexed(OTHER, GL_UNIFORM_BUFFER_START, 0));
    TEST(integer(GL_UNIFORM_BUFFER_BINDING, (GLint)names[2]));
    TEST(draw(bias, 2));
    record(second, 3);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(second), second, GL_DYNAMIC_DRAW);
    TEST(draw(bias, 3));
    glUniform4f(bias, 1, 0, 1, 0);
    glDeleteBuffers(1, &names[2]);
    TEST(indexed(OTHER, GL_UNIFORM_BUFFER_BINDING, 0));
#ifndef G31_UBO_RECORD
    TEST(pixels());
#endif

    glBindBuffer(GL_UNIFORM_BUFFER, names[1]);
    const void *saved = glMapBufferRange(GL_UNIFORM_BUFFER, 0, sizeof(arena), GL_MAP_READ_BIT);
    TEST(saved);
    bool intact = !memcmp(saved, arena, sizeof(arena));
    TEST(glUnmapBuffer(GL_UNIFORM_BUFFER) && intact);
    glDeleteBuffers(2, names);
    glDeleteVertexArrays(1, &vao);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
    printf(PREFIX "uniforms %s namespace=%s block=Scene bytes=80 offsets=0/32/40/48 "
           "matrix=16 array=16 active=5 aliases=2 nonzero=%s draws=4 rebinds=2 orphans=1 "
           "rejected=3 " RESULT " buffer_bytes=768\n",
           label[profile], profile == COMPAT ? "plain" : "qualified",
           nonzero_alias ? "mesa-alias" : "invalid");
    return true;
}

enum { PALETTE_BYTES = 48, PICK = 32 };
_Static_assert(sizeof(GLint) == 4, "32-bit std140 selector");

static bool palette_layout(GLuint p, unsigned profile)
{
    const bool plain = profile == COMPAT;
    const GLuint id = glGetUniformBlockIndex(p, "Palette");
    TEST(id == 0);
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_DATA_SIZE, PALETTE_BYTES));
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_ACTIVE_UNIFORMS, 2));
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_REFERENCED_BY_VERTEX_SHADER, GL_FALSE));
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_REFERENCED_BY_FRAGMENT_SHADER, GL_TRUE));
    const GLchar *names[] = {
        plain ? "tint[0]" : "Palette.tint[0]", plain ? "pick" : "Palette.pick",
        plain ? "tint" : "Palette.tint", "palette.pick"
    };
    GLuint ids[4] = {0};
    glGetUniformIndices(p, 4, names, ids);
    CHECK_GL();
    TEST(ids[0] < 2 && ids[1] < 2 && ids[0] != ids[1]);
    TEST(ids[2] == ids[0] && ids[3] == GL_INVALID_INDEX);
    const struct { GLenum key; GLint color, selector; } fields[] = {
        {GL_UNIFORM_TYPE, GL_FLOAT_VEC4, GL_INT},
        {GL_UNIFORM_SIZE, 2, 1},
        {GL_UNIFORM_BLOCK_INDEX, 0, 0},
        {GL_UNIFORM_OFFSET, 0, PICK},
        {GL_UNIFORM_ARRAY_STRIDE, 16, 0}
    };
    for (size_t i = 0; i < sizeof(fields) / sizeof(fields[0]); ++i) {
        GLint pair[2] = {-1,-1};
        glGetActiveUniformsiv(p, 2, ids, fields[i].key, pair);
        CHECK_GL();
        TEST(pair[0] == fields[i].color && pair[1] == fields[i].selector);
    }
    glUniformBlockBinding(p, id, OTHER);
    TEST(block_value(p, id, GL_UNIFORM_BLOCK_BINDING, OTHER));
    return true;
}

static bool dynamic_palette(unsigned profile)
{
    GLuint p = glCreateProgram();
    TEST(p && link_scene(p, profile, true) && palette_layout(p, profile));
    GLuint vao = 0, names[2] = {0};
    glGenVertexArrays(1, &vao);
    glGenBuffers(2, names);
    TEST(vao && names[0] && names[1]);
    glBindVertexArray(vao);
    GLfloat positions[24][2];
    for (int i = 0; i < 4; ++i) {
        const GLfloat x = -.5f * (2 - i);
        const GLfloat vertices[6][2] = {
            {x,-1}, {x+.5f,-1}, {x,1}, {x,1}, {x+.5f,-1}, {x+.5f,1}
        };
        memcpy(positions + 6 * i, vertices, sizeof(vertices));
    }
    glBindBuffer(GL_ARRAY_BUFFER, names[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(positions), positions, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(positions[0]), NULL);
    glEnableVertexAttribArray(0);
    glViewport(0, 0, SIDE, SIDE);

    const GLfloat colors[2][4] = {{1,0,1,1}, {0,1,1,1}};
    GLubyte arena[2 * STEP];
    memset(arena, 0xa7, sizeof(arena));
    memcpy(arena + STEP, colors, sizeof(colors));
    glBindBuffer(GL_UNIFORM_BUFFER, names[1]);
    glBufferData(GL_UNIFORM_BUFFER, sizeof(arena), arena, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_UNIFORM_BUFFER, OTHER, names[1], STEP, PALETTE_BYTES);
    TEST(indexed(OTHER, GL_UNIFORM_BUFFER_BINDING, (GLint)names[1]));
    TEST(indexed(OTHER, GL_UNIFORM_BUFFER_START, STEP));
    TEST(indexed(OTHER, GL_UNIFORM_BUFFER_SIZE, PALETTE_BYTES));
#ifdef G31_UBO_RECORD
    TEST(!dispatch->pending());
#else
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
#endif
    /* Keep the program, block, binding and palette unchanged. Capture
     * one selector per stripe, then overwrite it again before readback. */
    const GLint picks[] = {0,1,0,1,0};
    for (int i = 0; i < 5; ++i) {
        glBufferSubData(GL_UNIFORM_BUFFER, STEP + PICK, sizeof(GLint), &picks[i]);
        if (i < 4)
            glDrawArrays(GL_TRIANGLES, 6 * i, 6);
        CHECK_GL();
#ifdef G31_UBO_RECORD
        TEST(dispatch->pending());
#endif
    }
#ifndef G31_UBO_RECORD
    GLubyte actual[SIDE][SIDE][4] = {0};
    const GLubyte expected[2][4] = {{255,0,255,255}, {0,255,255,255}};
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, actual);
    CHECK_GL();
    for (int y = 0; y < SIDE; ++y) {
        for (int x = 0; x < SIDE; ++x) {
            if (memcmp(actual[y][x], expected[(x / 4) % 2], 4)) {
                fprintf(stderr, "incorrect palette stripe %d at pixel %d,%d\n", x / 4, x, y);
                return false;
            }
        }
    }
#endif
    memcpy(arena + STEP + PICK, &picks[4], sizeof(GLint));
    const void *saved = glMapBufferRange(GL_UNIFORM_BUFFER, 0, sizeof(arena), GL_MAP_READ_BIT);
    TEST(saved);
    bool intact = !memcmp(saved, arena, sizeof(arena));
    TEST(glUnmapBuffer(GL_UNIFORM_BUFFER) && intact);
    glDeleteBuffers(2, names);
    glDeleteVertexArrays(1, &vao);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
    printf(PREFIX "dynamic uniforms %s namespace=%s block=Palette bytes=48 offsets=0/32 "
           "array=16 selector=int picks=0/1/0/1 draws=4 " RESULT " buffer_bytes=512\n",
           label[profile], profile == COMPAT ? "plain" : "qualified");
    return true;
}

#ifdef G31_UBO_RECORD
static bool recorded(uint32_t client, unsigned profile, bool dynamic)
{
    void *ctx = dispatch->create(client, NULL);
    if (!ctx)
        return false;
    bool ok = dispatch->bind(ctx);
    if (ok) {
        dispatch->configure(SIDE, SIDE, false);
        ok = dispatch->is_current(ctx) &&
             (dynamic ? dynamic_palette(profile) : exercise(profile, false));
        if (!dispatch->unbind(ctx))
            ok = false;
    }
    dispatch->destroy(ctx);
    return ok;
}

int main(int argc, char **argv)
{
    if (argc != 2 || strcmp(argv[1], "--record") || !load_core())
        return 2;
    const uint32_t clients[] = {0x30a2, 0x30a0, G31_DESKTOP_COMPAT};
    for (unsigned i = 0; i < sizeof(clients) / sizeof(clients[0]); ++i) {
        if (!recorded(clients[i], i, false) || !recorded(clients[i], i, true)) {
            fprintf(stderr, "Failed G31 %s uniform block recording\n", label[i]);
            return 1;
        }
    }
    puts("G31 record uniform blocks verified profiles=3");
    return 0;
}
#else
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

static int run(EGLDisplay display, bool reference, unsigned profile)
{
    const bool es = profile == ES;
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
    const EGLint compat[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    EGLConfig config = NULL;
    EGLint n = 0, client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api ||
        !eglChooseConfig(display, attrs, &config, 1, &n) || n != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, es ? gles : profile == COMPAT ? compat : core);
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
    if (reference && (!integer(GL_MAJOR_VERSION, 3) ||
                      !integer(GL_MINOR_VERSION, profile == CORE ? 3 : es ? 2 : 1)))
        goto done;
    if (reference && profile == CORE && !integer(GL_CONTEXT_PROFILE_MASK, GL_CONTEXT_CORE_PROFILE_BIT))
        goto done;
    printf("%s %s vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           label[profile], vendor, renderer);
    result = exercise(profile, reference) && dynamic_palette(profile) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s uniform block test (EGL 0x%04x)\n", label[profile], eglGetError());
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
    bool compat = argc > 1 && (!strcmp(argv[1], "--compat-reference") || !strcmp(argv[1], "--compat-board"));
    bool reference = argc == 2 && !strcmp(argv[1], compat ? "--compat-reference" : "--reference");
    bool board = argc == 3 && !strcmp(argv[1], compat ? "--compat-board" : "--board");
    if (!reference && !board) {
        fprintf(stderr, "Usage: %s (--[compat-]reference | --[compat-]board /dev/dri/renderDNNN)\n", argv[0]);
        return 2;
    }
    int fd = -1, result = 2;
    struct gbm_device *gbm = NULL;
    EGLDisplay display = EGL_NO_DISPLAY;
    if (reference) {
        if (!reference_env() || setenv("MESA_GL_VERSION_OVERRIDE", compat ? "3.1COMPAT" : "3.3", 1) ||
            setenv("MESA_GLES_VERSION_OVERRIDE", "3.2", 1))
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
    result = run(display, reference, compat ? COMPAT : CORE);
    if (!result && !compat)
        result = run(display, reference, ES);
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
        puts(compat ? "uniform blocks verified profiles=1" : "uniform blocks verified profiles=2");
    return result;
}
#endif
