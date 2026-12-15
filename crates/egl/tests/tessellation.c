/* PIPE-17. Dynamic tessellation, patch boundaries, atomic counts and feedback on GLES 3.2
 * via EGL/GLVND. Use --reference only with software Mesa.
 * --board NODE requires G31_DIAGNOSTIC=1 and
 * the runtime's single 50_g31.json in __EGL_VENDOR_LIBRARY_FILENAMES.
 * Link with -lEGL -lGLESv2 -lgbm. No conformance claim. */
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

enum { SIDE = 64, PREFIX = 12, BYTES = 32768, LARGE = 320*1024, GUARD = 0xa5, COUNTER = 256, STORAGE = 512 };
_Static_assert(sizeof(GLfloat) == 4 && sizeof(GLuint) == 4, "32-bit shader words");
typedef GLfloat Corner[4];
typedef GLubyte Image[SIDE][SIDE][4];

static const char version[] =
    "#version 320 es\n"
    "precision highp float;\n";
static const char vertex[] =
    "layout(location=0) in vec4 p;\n"
    "void main(){gl_Position=p;}\n";
static const char fragment[] =
    "in vec4 tint;\n"
    "layout(location=0) out vec4 color;\n"
    "void main(){color=tint;}\n";
static const char geometry[] =
    "layout(triangles) in;\n"
    "layout(triangle_strip,max_vertices=3) out;\n"
    "out vec4 tint;\n"
    "void main(){\n"
    " for(int i=0;i<3;++i){\n"
    "  gl_Position=gl_in[i].gl_Position;\n"
    "  tint=vec4(float(gl_PrimitiveIDIn)*0.03125,0.5,0.0,1.0);\n"
    "  EmitVertex();\n"
    " }\n"
    " EndPrimitive();\n"
    "}\n";

/* Control-point W carries the patch level, not a homogeneous weight.
 * Only invocation zero writes patch values. Both vertical sides in the
 * quad case have the same 3.25 outer level, including the shared edge. */
static const char quad_control[] =
    "layout(vertices=4) out;\n"
    "layout(std430,binding=0) buffer Counters { uint calls; };\n"
    "void main(){\n"
    " atomicAdd(calls,1u);\n"
    " vec4 v=gl_in[gl_InvocationID].gl_Position;\n"
    " gl_out[gl_InvocationID].gl_Position=vec4(v.xyz,1.0);\n"
    " if(gl_InvocationID==0){\n"
    "  float n=clamp(v.w,0.0,4.0);\n"
    "  gl_TessLevelOuter[0]=3.25;\n"
    "  gl_TessLevelOuter[1]=n;\n"
    "  gl_TessLevelOuter[2]=3.25;\n"
    "  gl_TessLevelOuter[3]=n;\n"
    "  gl_TessLevelInner[0]=n;\n"
    "  gl_TessLevelInner[1]=n;\n"
    " }\n"
    "}\n";
static const char triangle_control[] =
    "layout(vertices=3) out;\n"
    "layout(std430,binding=0) buffer Counters { uint calls; };\n"
    "void main(){\n"
    " atomicAdd(calls,1u);\n"
    " vec4 v=gl_in[gl_InvocationID].gl_Position;\n"
    " gl_out[gl_InvocationID].gl_Position=vec4(v.xyz,1.0);\n"
    " if(gl_InvocationID==0){\n"
    "  float n=clamp(v.w,0.0,4.0);\n"
    "  gl_TessLevelOuter[0]=n;\n"
    "  gl_TessLevelOuter[1]=n;\n"
    "  gl_TessLevelOuter[2]=n;\n"
    "  gl_TessLevelInner[0]=n;\n"
    " }\n"
    "}\n";
static const char line_control[] =
    "layout(vertices=2) out;\n"
    "layout(std430,binding=0) buffer Counters { uint calls; };\n"
    "void main(){\n"
    " atomicAdd(calls,1u);\n"
    " vec4 v=gl_in[gl_InvocationID].gl_Position;\n"
    " gl_out[gl_InvocationID].gl_Position=vec4(v.xyz,1.0);\n"
    " if(gl_InvocationID==0){\n"
    "  float n=clamp(v.w,0.0,4.0);\n"
    "  gl_TessLevelOuter[0]=n;\n"
    "  gl_TessLevelOuter[1]=n;\n"
    " }\n"
    "}\n";

static const char quad_mode[] =
    "layout(quads,fractional_even_spacing,ccw) in;\n";
static const char point_mode[] =
    "layout(quads,fractional_odd_spacing,ccw,point_mode) in;\n";
static const char triangle_mode[] =
    "layout(triangles,equal_spacing,ccw) in;\n";
static const char cw_mode[] =
    "layout(triangles,equal_spacing,cw) in;\n";
static const char line_mode[] =
    "layout(isolines,equal_spacing) in;\n";
static const char varying[] =
    "out vec4 tint;\n";
static const char quad_eval[] =
    "void main(){\n"
    " vec4 a=mix(gl_in[0].gl_Position,gl_in[1].gl_Position,gl_TessCoord.x);\n"
    " vec4 b=mix(gl_in[3].gl_Position,gl_in[2].gl_Position,gl_TessCoord.x);\n"
    " gl_Position=mix(a,b,gl_TessCoord.y);\n";
static const char triangle_eval[] =
    "void main(){\n"
    " gl_Position=gl_in[0].gl_Position*gl_TessCoord.x+\n"
    "   gl_in[1].gl_Position*gl_TessCoord.y+gl_in[2].gl_Position*gl_TessCoord.z;\n";
static const char line_eval[] =
    "void main(){\n"
    " gl_Position=mix(gl_in[0].gl_Position,gl_in[1].gl_Position,gl_TessCoord.x)+\n"
    "   vec4(0.0,1.5*gl_TessCoord.y,0.0,0.0);\n";
static const char finish[] =
    "}\n";
static const char shade[] =
    " float id=float(gl_PrimitiveID);\n"
    " tint=vec4(1.0-id,id,0.0,1.0);\n"
    "}\n";

static const Corner quads[] = {
    {-0.75f,-0.75f,0.f,1.5f},{0.f,-0.75f,0.f,1.f},{0.f,0.75f,0.f,1.f},{-0.75f,0.75f,0.f,1.f},
    {0.f,-0.75f,0.f,3.5f},{0.75f,-0.75f,0.f,1.f},{0.75f,0.75f,0.f,1.f},{0.f,0.75f,0.f,1.f}
};
static const Corner triangles[] = {
    {-0.75f,-0.75f,0.f,1.5f},{0.f,-0.75f,0.f,1.f},{-0.75f,0.75f,0.f,1.f},
    {0.f,-0.75f,0.f,3.5f},{0.75f,-0.75f,0.f,1.f},{0.f,0.75f,0.f,1.f}
};
static const Corner lines[] = {
    {-0.75f,-0.734375f,0.f,1.5f},{0.f,-0.734375f,0.f,1.f},
    {0.f,-0.734375f,0.f,3.5f},{0.75f,-0.734375f,0.f,1.f}
};

struct test {
    const char *label, *control, *mode, *eval;
    const Corner *inputs;
    int patch, width, left, right;
    bool gs;
};
/* For a quad, B boundary and I interior vertices give B+2I-2 triangles,
 * or B+I points. Triangle equal levels 2/4 produce 6/24 triangles. */
static const struct test cases[] = {
    {"quads",quad_control,quad_mode,quad_eval,quads,4,3,12,32,false},
    {"points",quad_control,point_mode,quad_eval,quads,4,1,20,36,false},
    {"triangles",triangle_control,triangle_mode,triangle_eval,triangles,3,3,6,24,false},
    {"clockwise",triangle_control,cw_mode,triangle_eval,triangles,3,3,6,24,false},
    {"isolines",line_control,line_mode,line_eval,lines,2,2,4,16,false},
    {"geometry",triangle_control,triangle_mode,triangle_eval,triangles,3,3,6,24,true}
};

struct scene {
    GLuint input, vao, counter, stream, queries[2];
    bool reference;
    GLubyte *scratch;
};
static bool attach(GLuint program, GLenum stage, int count, const char *const *parts)
{
    GLuint shader = glCreateShader(stage);
    TEST(shader);
    glShaderSource(shader, count, parts, NULL);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(shader, sizeof(log), NULL, log);
        fprintf(stderr, "Stage %x failed: %s\n", stage, log);
        glDeleteShader(shader);
        return false;
    }
    glAttachShader(program, shader);
    glDeleteShader(shader);
    CHECK_GL();
    return true;
}

static bool link_program(GLuint p, const struct test *t)
{
    const char *vs[] = {version,vertex};
    const char *control[] = {version,t->control};
    const char *evaluation[] = {version,t->mode,t->gs ? "" : varying,t->eval,t->gs ? finish : shade};
    const char *gs[] = {version,geometry};
    const char *fs[] = {version,fragment};
    TEST(attach(p, GL_VERTEX_SHADER, 2, vs));
    TEST(attach(p, GL_TESS_CONTROL_SHADER, 2, control));
    TEST(attach(p, GL_TESS_EVALUATION_SHADER, 5, evaluation));
    if (t->gs)
        TEST(attach(p, GL_GEOMETRY_SHADER, 2, gs));
    TEST(attach(p, GL_FRAGMENT_SHADER, 2, fs));
    const char *names[] = {"gl_Position", "tint"};
    glTransformFeedbackVaryings(p, 2, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fprintf(stderr, "%s link failed: %s\n", t->label, log);
        return false;
    }
    const GLenum keys[] = {GL_TESS_CONTROL_OUTPUT_VERTICES, GL_TESS_GEN_MODE, GL_TESS_GEN_SPACING,
                           GL_TESS_GEN_VERTEX_ORDER, GL_TESS_GEN_POINT_MODE};
    const GLint expected[] = {
        t->patch, t->patch == 4 ? GL_QUADS : t->patch == 3 ? GL_TRIANGLES : GL_ISOLINES,
        t->mode == quad_mode ? GL_FRACTIONAL_EVEN : t->mode == point_mode ? GL_FRACTIONAL_ODD : GL_EQUAL,
        t->mode == cw_mode ? GL_CW : GL_CCW, t->width == 1
    };
    for (int i = 0; i < 5; ++i) {
        GLint v = -1;
        glGetProgramiv(p, keys[i], &v);
        if (v != expected[i]) {
            fprintf(stderr, "%s property 0x%x expected %d got %d\n", t->label, keys[i], expected[i], v);
            return false;
        }
    }
    glUseProgram(p);
    glPatchParameteri(GL_PATCH_VERTICES, t->patch);
    TEST(integer(GL_PATCH_VERTICES, t->patch));
    CHECK_GL();
    return true;
}

static float absolute(float x) { return x < 0.f ? -x : x; }
static bool close_value(float x, float y) { return absolute(x-y) < 0.0002f; }

/* The primitive generator may choose different diagonals or fractional
 * placements. Validate each patch by its full area, winding and edges,
 * without imposing a particular ordering on the generated triangles. */
struct observed {
    int count;
    GLfloat area, length, seam[8];
    int vertices;
};

static bool boundary(struct observed *p, GLfloat y)
{
    for (int i = 0; i < p->vertices; ++i)
        if (close_value(y,p->seam[i]))
            return true;
    TEST(p->vertices < 8);
    p->seam[p->vertices++] = y;
    return true;
}

static bool captured_instance(const struct test *t, const GLubyte *bytes,
                              int active, int count, bool clipped, bool patch_ids)
{
    struct observed sides[2] = {0};
    for (int i = 0; i < count; ++i) {
        GLfloat v[3][8] = {{0}};
        memcpy(v, bytes + i*t->width*32, t->width*32);
        /* A new instance restarts primitive and patch numbers. Within
         * a patch the primitive order is deliberately unconstrained. */
        int primitive = i;
        int side = t->gs ? primitive >= t->left : v[0][5] > 0.5f;
        TEST(active & (1<<side));
        struct observed *p = &sides[side];
        ++p->count;
        for (int j = 0; j < t->width; ++j) {
            GLfloat x = v[j][0], y = v[j][1];
            float bound = clipped ? 1.2502f : 0.7502f;
            TEST(x >= (side ? -0.0002f : -bound) && x <= (side ? bound : 0.0002f));
            TEST(y >= -bound && y <= bound);
            TEST(close_value(v[j][2],0.f) && close_value(v[j][3],1.f));
            TEST(close_value(v[j][4],t->gs ? (patch_ids ? side : primitive)*0.03125f : (GLfloat)(1-side)));
            TEST(close_value(v[j][5],t->gs ? 0.5f : (GLfloat)side));
            TEST(close_value(v[j][6],0.f) && close_value(v[j][7],1.f));
            if (t->patch == 4 && close_value(x,0.f))
                TEST(boundary(p,y));
        }
        if (t->width == 3) {
            float area = ((v[1][0]-v[0][0])*(v[2][1]-v[0][1])
                         -(v[2][0]-v[0][0])*(v[1][1]-v[0][1]))*0.5f;
            TEST(t->mode == cw_mode ? area < 0.f : area > 0.f);
            p->area += absolute(area);
        } else if (t->width == 2) {
            TEST(close_value(v[0][1],v[1][1]));
            p->length += absolute(v[1][0]-v[0][0]);
        }
    }
    for (int i = 0; i < 2; ++i) {
        if (!(active & (1<<i)))
            continue;
        TEST(sides[i].count == (i ? t->right : t->left));
        if (t->width == 3)
            TEST(close_value(sides[i].area, clipped ? 3.125f : t->patch == 4 ? 1.125f : 0.5625f));
        if (t->width == 2)
            TEST(close_value(sides[i].length, i ? 3.f : 1.5f));
    }
    if (active == 3 && t->patch == 4) {
        int n = t->width == 1 ? 6 : 5;
        TEST(sides[0].vertices == n && sides[1].vertices == n);
        for (int i = 0; i < n; ++i) {
            bool matched = false;
            for (int j = 0; j < n; ++j)
                matched |= close_value(sides[0].seam[i],sides[1].seam[j]);
            TEST(matched);
        }
    }
    return true;
}

static bool captured(const struct scene *s, const struct test *t, int instances, int active,
                     int count, int capacity, bool clipped, bool *patch_ids)
{
    const void *map = glMapBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, capacity, GL_MAP_READ_BIT);
    TEST(map);
    GLubyte *bytes = s->scratch;
    memcpy(bytes, map, capacity);
    TEST(glUnmapBuffer(GL_TRANSFORM_FEEDBACK_BUFFER) == GL_TRUE);
    CHECK_GL();
    int end = PREFIX + count*t->width*32;
    TEST(end < capacity);
    for (int i = 0; i < capacity; ++i)
        if ((i < PREFIX || i >= end) && bytes[i] != GUARD) {
            fprintf(stderr, "%s feedback guard modified at %d\n", t->label, i);
            return false;
        }
    /* ES 3.2 section 11.3.4.3 increments gl_PrimitiveIDIn for each
     * input primitive. The software reference here substitutes patch IDs.
     * Accept that exact alternative only for the reference, validating
     * every invocation below and the corresponding colors independently. */
    if (t->gs && s->reference && count > 1) {
        GLfloat second;
        memcpy(&second, bytes + PREFIX + t->width*32 + 16, sizeof(second));
        *patch_ids = close_value(second,0.f);
        if (*patch_ids)
            puts("llvmpipe reference used patch IDs at GS input");
    }
    int per_instance = count/instances;
    for (int i = 0; i < instances; ++i)
        TEST(captured_instance(t, bytes + PREFIX + i*per_instance*t->width*32,
                               active, per_instance, clipped, *patch_ids));
    return true;
}

static bool pixel(Image im, int x, int y, int side)
{
    const GLubyte *p = im[y][x];
    if (p[0] == (side == 0 ? 255 : 0) && p[1] == (side == 1 ? 255 : 0) &&
        p[2] == (side < 0 ? 255 : 0) && p[3] == 255)
        return true;
    fprintf(stderr, "Pixel (%d,%d) expected side %d got %u,%u,%u,%u\n",x,y,side,p[0],p[1],p[2],p[3]);
    return false;
}
static bool image(const struct test *t, int active, bool culled, bool clipped, bool patch_ids)
{
    Image im;
    glReadPixels(0,0,SIDE,SIDE,GL_RGBA,GL_UNSIGNED_BYTE,im);
    CHECK_GL();
    if (!active || culled) {
        for (int y = 0; y < SIDE; ++y)
            for (int x = 0; x < SIDE; ++x)
                TEST(pixel(im,x,y,-1));
    } else if (t->gs) {
        /* GS colors encode each generated primitive's own integer ID. */
        bool found[30] = {0};
        for (int y = 0; y < SIDE; ++y)
            for (int x = 0; x < SIDE; ++x)
                if (!im[y][x][2]) {
                    int i = (im[y][x][0]+4)/8;
                    TEST(i < 30 && abs((int)im[y][x][1]-128) <= 1);
                    TEST(patch_ids ? i == (x >= 32) : (i >= t->left) == (x >= 32));
                    found[i] = true;
                }
        for (int i = 0; i < (patch_ids ? 2 : 30); ++i)
            TEST(found[i]);
    } else if (t->width == 1) {
        int lit = 0;
        for (int y = 0; y < SIDE; ++y)
            for (int x = 0; x < SIDE; ++x)
                lit += im[y][x][2] == 0;
        TEST(lit >= 20);
        TEST(pixel(im,4,4,-1));
    } else if (t->width == 2) {
        TEST(pixel(im,15,8,0) && pixel(im,49,8,1));
        TEST(pixel(im,15,20,-1) && pixel(im,49,20,1));
    } else if (t->patch == 4) {
        /* Every pixel in the 48x48 rectangle, including both sides of
         * the common edge between columns 31 and 32, must be filled. */
        for (int y = 0; y < SIDE; ++y)
            for (int x = 0; x < SIDE; ++x) {
                int side = x < 32 ? 0 : 1;
                bool visible = (clipped || (x >= 8 && x < 56 && y >= 8 && y < 56)) &&
                               (active & (1<<side));
                TEST(pixel(im,x,y,visible ? side : -1));
            }
    } else {
        TEST(pixel(im,12,12,0) && pixel(im,36,12,1));
        TEST(pixel(im,28,36,-1) && pixel(im,52,36,-1));
    }
    return true;
}

static bool draw(const struct scene *s, const struct test *t, int instances, int active,
                 bool culled, bool clipped)
{
    Corner input[8];
    size_t bytes = 2*t->patch*sizeof(Corner);
    memcpy(input,t->inputs,bytes);
    if (clipped) {
        /* Exercise all four canonical boundaries. XFB must retain the
         * unclipped rectangle and rasterization must cover the full target. */
        for (int i = 0; i < 2*t->patch; ++i)
            for (int j = 0; j < 2; ++j)
                input[i][j] = input[i][j] > 0.f ? 1.25f : input[i][j] < 0.f ? -1.25f : 0.f;
    }
    if (!(active & 1)) input[0][3] = 0.f;
    if (!(active & 2)) input[t->patch][3] = 0.f;
    glBufferData(GL_ARRAY_BUFFER, bytes, input, GL_DYNAMIC_DRAW);
    int capacity = instances > 2 ? LARGE : BYTES;
    GLubyte *guard = s->scratch;
    memset(guard, GUARD, capacity);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER,s->stream);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER,capacity,guard,GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER,0,s->stream,PREFIX,capacity-PREFIX-16);
    GLuint initial = 19;
    memcpy(guard+COUNTER,&initial,4);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER,s->counter);
    glBufferData(GL_SHADER_STORAGE_BUFFER,STORAGE,guard,GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_SHADER_STORAGE_BUFFER,0,s->counter,COUNTER,16);
    if (t->width == 3) {
        bool clockwise = t->mode == cw_mode;
        glFrontFace(clockwise != culled ? GL_CW : GL_CCW);
        glEnable(GL_CULL_FACE);
        glCullFace(GL_BACK);
    }
    glClear(GL_COLOR_BUFFER_BIT);
    glBeginQuery(GL_PRIMITIVES_GENERATED, s->queries[0]);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s->queries[1]);
    glBeginTransformFeedback(t->width == 1 ? GL_POINTS : t->width == 2 ? GL_LINES : GL_TRIANGLES);
    if (instances == 1)
        glDrawArrays(GL_PATCHES,0,2*t->patch);
    else
        glDrawArraysInstanced(GL_PATCHES,0,2*t->patch,instances);
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    glDisable(GL_CULL_FACE);
    glFrontFace(GL_CCW);
    glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();
    CHECK_GL();
    int want = instances*(((active & 1) ? t->left : 0)+((active & 2) ? t->right : 0));
    for (int i = 0; i < 2; ++i) {
        GLuint n = ~0u;
        glGetQueryObjectuiv(s->queries[i],GL_QUERY_RESULT,&n);
        if (n != (GLuint)want) {
            fprintf(stderr, "%s query %d expected %d got %u\n",t->label,i,want,n);
            return false;
        }
    }
    const void *ptr = glMapBufferRange(GL_SHADER_STORAGE_BUFFER,0,STORAGE,GL_MAP_READ_BIT);
    TEST(ptr);
    GLubyte actual[STORAGE];
    memcpy(actual,ptr,STORAGE);
    TEST(glUnmapBuffer(GL_SHADER_STORAGE_BUFFER) == GL_TRUE);
    GLuint invocations = initial+2*t->patch*instances;
    memcpy(guard+COUNTER,&invocations,4);
    TEST(!memcmp(actual,guard,STORAGE));
    bool patch_ids = false;
    TEST(captured(s,t,instances,active,want,capacity,clipped,&patch_ids));
    TEST(image(t,active,culled,clipped,patch_ids));
    CHECK_GL();
    return true;
}

static bool exercise(bool reference)
{
    struct scene s = {.reference=reference};
    glGenVertexArrays(1,&s.vao);
    glBindVertexArray(s.vao);
    glGenBuffers(1,&s.input);
    glBindBuffer(GL_ARRAY_BUFFER,s.input);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0,4,GL_FLOAT,GL_FALSE,0,NULL);
    glGenBuffers(1,&s.stream);
    glGenBuffers(1,&s.counter);
    glGenQueries(2,s.queries);
    glViewport(0,0,SIDE,SIDE);
    glClearColor(0.f,0.f,1.f,1.f);
    s.scratch = malloc(LARGE);
    bool ok = s.scratch && integer(GL_PATCH_VERTICES,3);
    for (size_t i = 0; ok && i < sizeof(cases)/sizeof(cases[0]); ++i) {
        const struct test *t = &cases[i];
        GLuint p = glCreateProgram();
        ok = p && link_program(p,t) && draw(&s,t,1,3,false,false);
        if (ok && t->mode == quad_mode)
            ok = draw(&s,t,2,3,false,false) && draw(&s,t,1,2,false,false) && draw(&s,t,1,0,false,false);
        if (ok && t->mode == quad_mode) {
            /* 66 instances x two patches x 32 slots crosses 4096 raster
             * slots. Only 2904 complete triangles should reach feedback. */
            ok = draw(&s,t,1,3,false,true) && draw(&s,t,66,3,false,false);
        }
        if (ok && t->gs)
            ok = draw(&s,t,2,3,false,false);
        if (ok && t->mode == cw_mode)
            ok = draw(&s,t,1,3,true,false);
        if (!ok)
            fprintf(stderr, "Tessellation test failed for %s\n",t->label);
        glUseProgram(0);
        glDeleteProgram(p);
    }
    free(s.scratch);
    glDeleteQueries(2,s.queries);
    glDeleteBuffers(1,&s.input);
    glDeleteBuffers(1,&s.stream);
    glDeleteBuffers(1,&s.counter);
    glDeleteVertexArrays(1,&s.vao);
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
    EGLenum api = EGL_OPENGL_ES_API;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    const EGLint attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    const EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    const EGLint gles[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    EGLConfig config = NULL;
    EGLint n = 0, client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api ||
        !eglChooseConfig(display, attrs, &config, 1, &n) || n != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, gles);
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
        if (glGetError() || gl_major < 3 || (gl_major == 3 && gl_minor < 2))
            goto done;
    }
    printf("%s GLES vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           vendor, renderer);
    result = exercise(reference) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed GLES tessellation test (EGL 0x%04x)\n", eglGetError());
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
        puts(reference ? "llvmpipe tessellation reference passed" : "G31 diagnostic tessellation readback passed");
    return result;
}
