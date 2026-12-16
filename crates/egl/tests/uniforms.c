/* Real GL uniform block reflection and ordered draw snapshots.
 * --reference selects Mesa GL core and ES. --compat-reference uses a
 * separate 3.1 compatibility process with an unnamed block instance.
 * Both board modes require G31_DIAGNOSTIC=1 and a single 50_g31.json.
 * Link with -lEGL -lOpenGL -lGLESv2 -lgbm. With G31_UBO_RECORD, link
 * only the packaged core and use --record for a CPU-only ABI check. */
#define PROBE_NAME "uniform blocks"
#define PROBE_SCENES 2
#define EXTRA_PROCEDURES(X) \
    X(glBindBufferBase, PFNGLBINDBUFFERBASEPROC) \
    X(glDrawArrays, PFNGLDRAWARRAYSPROC) \
    X(glGetActiveUniform, PFNGLGETACTIVEUNIFORMPROC) \
    X(glGetActiveUniformBlockName, PFNGLGETACTIVEUNIFORMBLOCKNAMEPROC) \
    X(glGetIntegeri_v, PFNGLGETINTEGERI_VPROC) \
    X(glUniform4f, PFNGLUNIFORM4FPROC)
#include "gl-probe.h"

enum { WORDS = 20, BYTES = 80, STEP = 256, POINT = 2, OTHER = 5 };
_Static_assert(sizeof(GLfloat) == 4 && WORDS * sizeof(GLfloat) == BYTES, "std140 words");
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
    if (dynamic) {
        const bool fs = stage == GL_FRAGMENT_SHADER;
        const char *selection[] = {
            version[profile], profile == ES ? "precision highp int;\n" : "",
            fs ? palette_block : "", fs ? palette_instance[plain] : "",
            fs ? palette_fragment[plain] : palette_vertex[plain]
        };
        return shader_source(p, stage, profile, 5, selection);
    }
    return shader_source(p, stage, profile, 4, parts);
}

static bool link_scene(GLuint p, unsigned profile, bool dynamic)
{
    TEST(attach(p, GL_VERTEX_SHADER, profile, dynamic));
    TEST(attach(p, GL_FRAGMENT_SHADER, profile, dynamic));
    return link_program(p, profile);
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

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    return scene ? dynamic_palette(profile) : exercise(profile, reference);
}
