/* PIPE-17. Variable geometry emission, transform feedback and SSBO increments on desktop 3.3 core and ES 3.2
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

enum { SIDE = 64, PREFIX = 12, BYTES = 512, GUARD = 0xa5, COUNTER = 256 };
_Static_assert(sizeof(GLfloat) == 4 && sizeof(GLuint) == 4, "32-bit shader components");
typedef GLfloat Corner[4];
typedef GLubyte Image[SIDE][SIDE][4];

static const char vertex[] =
    "layout(location=0) in vec4 p;\n"
    "void main(){gl_Position=p;}\n";
static const char fragment[] =
    "in vec4 tint;\n"
    "layout(location=0) out vec4 color;\n"
    "void main(){color=tint;}\n";
static const char point_layout[] =
    "layout(points) in;\n"
    "layout(points,max_vertices=2) out;\n";
static const char line_layout[] =
    "layout(lines) in;\n"
    "layout(line_strip,max_vertices=4) out;\n";
static const char triangle_layout[] =
    "layout(triangles) in;\n"
    "layout(triangle_strip,max_vertices=6) out;\n";
static const char multiple[] =
    "layout(invocations=2) in;\n";
static const char counter_block[] =
    "layout(std430,binding=0) buffer Counters { uint calls; };\n";
static const char entry[] =
    "out vec4 tint;\n"
    "void main(){\n";
static const char count_call[] =
    " atomicAdd(calls,1u);\n";
static const char single_lane[] =
    " int lane=0;\n";
static const char multi_lane[] =
    " int lane=gl_InvocationID;\n";
static const char point_body[] =
    " if(gl_in[0].gl_Position.z<0.0 || gl_PrimitiveIDIn==1) return;\n"
    " for(int i=0;i<2;++i){\n"
    "  if(i==0 || gl_PrimitiveIDIn==0){\n"
    "   gl_Position=gl_in[0].gl_Position+vec4(-2.0+0.25*float(i),0.5*float(lane),0.0,0.0);\n"
    "   gl_PrimitiveID=gl_PrimitiveIDIn;\n"
    "   tint=vec4(0.25+0.25*float(gl_PrimitiveIDIn),0.25+0.5*float(lane),float(i),1.0);\n"
    "   EmitVertex();\n"
    "  }\n"
    " }\n"
    " EndPrimitive();\n"
    "}\n";
static const char line_body[] =
    " if(gl_in[0].gl_Position.z<0.0) return;\n"
    " EndPrimitive();\n"
    " gl_Position=vec4(0.0,0.0,0.0,1.0); tint=vec4(1.0); EmitVertex();\n"
    " EndPrimitive();\n"
    " vec4 ink=vec4(0.25+0.25*float(gl_PrimitiveIDIn),0.75,0.25,1.0);\n"
    " for(int i=0;i<2;++i){\n"
    "  gl_Position=gl_in[i].gl_Position+vec4(-2.0,0.0,0.0,0.0);\n"
    "  tint=ink; EmitVertex();\n"
    " }\n"
    " if(gl_PrimitiveIDIn==0){\n"
    "  gl_Position=gl_in[1].gl_Position+vec4(-2.0,0.5,0.0,0.0);\n"
    "  tint=ink; EmitVertex();\n"
    " }\n"
    " EndPrimitive();\n"
    "}\n";
static const char triangle_body[] =
    " if(gl_in[0].gl_Position.z<0.0) return;\n"
    " vec4 ink=vec4(0.25+0.25*float(gl_PrimitiveIDIn),0.75,0.25,1.0);\n"
    " vec4 move=vec4(-2.0,0.0,0.0,0.0);\n"
    " for(int i=0;i<3;++i){\n"
    "  gl_Position=gl_in[i].gl_Position+move; tint=ink; EmitVertex();\n"
    " }\n"
    " if(gl_PrimitiveIDIn==0){\n"
    "  gl_Position=gl_in[1].gl_Position+gl_in[2].gl_Position-gl_in[0].gl_Position+move;\n"
    "  tint=ink; EmitVertex();\n"
    " }\n"
    " EndPrimitive(); EndPrimitive();\n"
    " for(int i=0;i<2;++i){\n"
    "  gl_Position=gl_in[i].gl_Position; tint=vec4(1.0); EmitVertex();\n"
    " }\n"
    "}\n";

/* All input X coordinates lie outside the clipping volume. The GS
 * translates complete primitives back to exact half-pixel centers. */
static const Corner points[] = {
    {1.265625f,-0.734375f,0.f,1.f}, {1.765625f,-0.734375f,0.f,1.f},
    {2.265625f,-0.734375f,0.f,1.f}
};
static const Corner lines[] = {
    {1.265625f,-0.359375f,0.f,1.f}, {1.765625f,-0.359375f,0.f,1.f},
    {2.140625f,-0.359375f,0.f,1.f}, {2.640625f,-0.359375f,0.f,1.f}
};
static const Corner triangles[] = {
    {1.265625f,-0.734375f,0.f,1.f}, {1.765625f,-0.734375f,0.f,1.f},
    {1.265625f,-0.234375f,0.f,1.f}, {2.140625f,-0.734375f,0.f,1.f},
    {2.640625f,-0.734375f,0.f,1.f}, {2.140625f,-0.234375f,0.f,1.f}
};
struct test {
    const char *layout, *body;
    const Corner *input;
    GLenum topology, output;
    GLint width, primitives, limit;
};
static const struct test cases[] = {
    {point_layout,point_body,points,GL_POINTS,GL_POINTS,1,3,2},
    {line_layout,line_body,lines,GL_LINES,GL_LINE_STRIP,2,2,4},
    {triangle_layout,triangle_body,triangles,GL_TRIANGLES,GL_TRIANGLE_STRIP,3,2,6}
};
struct scene {
    bool es;
    GLuint vao, input, stream, queries[2], counter;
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

static bool link_program(GLuint p, const struct test *t, bool es, GLint invocations)
{
    const char *version = es ? "#version 320 es\nprecision highp float;\n"
                             : "#version 330 core\n";
    const char *vs[] = {version, vertex};
    const char *gs[] = {
        version, t->layout, invocations == 2 ? multiple : "", es ? counter_block : "",
        entry, es ? count_call : "", invocations == 2 ? multi_lane : single_lane, t->body
    };
    const char *fs[] = {version, fragment};
    TEST(attach(p, GL_VERTEX_SHADER, 2, vs));
    TEST(attach(p, GL_GEOMETRY_SHADER, 8, gs));
    TEST(attach(p, GL_FRAGMENT_SHADER, 2, fs));
    const char *names[] = {"gl_Position", "tint"};
    glTransformFeedbackVaryings(p, 2, names, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    GLint ok = 0;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024] = {0};
        glGetProgramInfoLog(p, sizeof(log), NULL, log);
        fprintf(stderr, "Geometry program link failed: %s\n", log);
        return false;
    }
    const GLenum keys[] = {GL_GEOMETRY_INPUT_TYPE, GL_GEOMETRY_OUTPUT_TYPE,
                           GL_GEOMETRY_VERTICES_OUT, GL_GEOMETRY_SHADER_INVOCATIONS};
    const GLint want[] = {(GLint)t->topology, (GLint)t->output, t->limit, invocations};
    for (int i = 0; i < (es ? 4 : 3); ++i) {
        GLint actual = -1;
        glGetProgramiv(p, keys[i], &actual);
        TEST(actual == want[i]);
    }
    glUseProgram(p);
    CHECK_GL();
    return true;
}

struct expected {
    GLubyte bytes[BYTES];
    int vertices;
};

static void append(struct expected *out, int x, int y, int id, GLfloat g, GLfloat b)
{
    const GLfloat v[] = {(x+0.5f)/32.f-1.f,(y+0.5f)/32.f-1.f,0.f,1.f,
                         0.25f+0.25f*id,g,b,1.f};
    memcpy(out->bytes + PREFIX + out->vertices*sizeof(v), v, sizeof(v));
    ++out->vertices;
}

/* Independent expected topology. An incomplete strip contributes no
 * capture records. Odd strip triangles reverse their first two indices. */
static void expect_stream(struct expected *out, int width, int invocations)
{
    if (width == 1) {
        for (int id = 0; id < 3; id += 2)
            for (int lane = 0; lane < invocations; ++lane)
                for (int i = 0; i < (id == 0 ? 2 : 1); ++i)
                    append(out, 8+16*id+8*i, 8+16*lane, id, 0.25f+0.5f*lane, (GLfloat)i);
    } else if (width == 2) {
        const int xy[][2] = {{8,20},{24,20},{24,20},{24,36},{36,20},{52,20}};
        for (int i = 0; i < 6; ++i)
            append(out, xy[i][0], xy[i][1], i >= 4, 0.75f, 0.25f);
    } else {
        const int xy[][2] = {{8,8},{24,8},{8,24},{8,24},{24,8},{24,24},{36,8},{52,8},{36,24}};
        for (int i = 0; i < 9; ++i)
            append(out, xy[i][0], xy[i][1], i >= 6, 0.75f, 0.25f);
    }
}

static bool pixel(Image image, int x, int y, int r, int g, int b)
{
    const GLubyte *p = image[y][x];
    if (abs(p[0]-r) <= 1 && abs(p[1]-g) <= 1 && abs(p[2]-b) <= 1 && p[3] == 255)
        return true;
    fprintf(stderr, "Pixel (%d,%d) expected %d,%d,%d got %d,%d,%d,%d\n",
            x,y,r,g,b,p[0],p[1],p[2],p[3]);
    return false;
}

static bool check_image(int width, int invocations, bool empty)
{
    Image image;
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, image);
    CHECK_GL();
    if (empty || width == 1) {
        for (int y = 0; y < SIDE; ++y) {
            for (int x = 0; x < SIDE; ++x) {
                bool row = y == 8 || (invocations == 2 && y == 24);
                if (!empty && row && (x == 8 || x == 16 || x == 40))
                    TEST(pixel(image, x, y, x == 40 ? 191 : 64, y == 8 ? 64 : 191, x == 16 ? 255 : 0));
                else
                    TEST(pixel(image, x, y, 0, 0, 255));
            }
        }
    } else if (width == 2) {
        TEST(pixel(image, 16, 20, 64, 191, 64));
        TEST(pixel(image, 24, 28, 64, 191, 64));
        TEST(pixel(image, 44, 20, 128, 191, 64));
        TEST(pixel(image, 44, 28, 0, 0, 255));
        TEST(pixel(image, 32, 32, 0, 0, 255));
    } else {
        TEST(pixel(image, 12, 12, 64, 191, 64));
        TEST(pixel(image, 20, 20, 64, 191, 64));
        TEST(pixel(image, 40, 12, 128, 191, 64));
        TEST(pixel(image, 48, 20, 0, 0, 255));
        TEST(pixel(image, 32, 32, 0, 0, 255));
    }
    return true;
}

static bool check_buffer(GLenum target, const GLubyte expected[BYTES])
{
    GLubyte result[BYTES];
    const void *map = glMapBufferRange(target, 0, BYTES, GL_MAP_READ_BIT);
    TEST(map);
    memcpy(result, map, BYTES);
    TEST(glUnmapBuffer(target) == GL_TRUE);
    CHECK_GL();
    for (int i = 0; i < BYTES; ++i) {
        if (result[i] != expected[i]) {
            fprintf(stderr, "Buffer %x byte %d expected %02x got %02x\n", target, i, expected[i], result[i]);
            return false;
        }
    }
    return true;
}

static bool draw(const struct scene *s, const struct test *t, int invocations, bool empty)
{
    int n = t->primitives*t->width;
    Corner inputs[6];
    TEST(n <= 6);
    memcpy(inputs, t->input, n*sizeof(Corner));
    if (empty)
        for (int i = 0; i < n; ++i)
            inputs[i][2] = -0.5f;
    glBufferData(GL_ARRAY_BUFFER, n*sizeof(Corner), inputs, GL_DYNAMIC_DRAW);
    struct expected out = {0};
    memset(out.bytes, GUARD, BYTES);
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, s->stream);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, BYTES, out.bytes, GL_DYNAMIC_DRAW);
    glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, s->stream, PREFIX, BYTES-PREFIX-16);
    GLubyte counter[BYTES];
    GLuint calls = 37;
    if (s->es) {
        memset(counter, GUARD, BYTES);
        memcpy(counter+COUNTER, &calls, sizeof(calls));
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, s->counter);
        glBufferData(GL_SHADER_STORAGE_BUFFER, BYTES, counter, GL_DYNAMIC_DRAW);
        /* The queried block size can include trailing alignment. Only
         * the first word is active, so the other twelve bytes stay guarded. */
        glBindBufferRange(GL_SHADER_STORAGE_BUFFER, 0, s->counter, COUNTER, 16);
    }
    glClear(GL_COLOR_BUFFER_BIT);
    glBeginQuery(GL_PRIMITIVES_GENERATED, s->queries[0]);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, s->queries[1]);
    glBeginTransformFeedback(t->topology);
    glDrawArrays(t->topology, 0, n);
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    glEndQuery(GL_PRIMITIVES_GENERATED);
    if (s->es)
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT | GL_SHADER_STORAGE_BARRIER_BIT);
    glFinish();
    CHECK_GL();
    if (!empty)
        expect_stream(&out, t->width, invocations);
    for (int i = 0; i < 2; ++i) {
        GLuint got = ~0u;
        glGetQueryObjectuiv(s->queries[i], GL_QUERY_RESULT, &got);
        if (got != (GLuint)(out.vertices/t->width)) {
            fprintf(stderr, "Output width %d query %d expected %d got %u\n",
                    t->width, i, out.vertices/t->width, got);
            return false;
        }
    }
    TEST(check_buffer(GL_TRANSFORM_FEEDBACK_BUFFER, out.bytes));
    if (s->es) {
        calls += t->primitives*invocations;
        memcpy(counter+COUNTER, &calls, sizeof(calls));
        TEST(check_buffer(GL_SHADER_STORAGE_BUFFER, counter));
    }
    return check_image(t->width, invocations, empty);
}

static bool exercise(bool es)
{
    struct scene s = {.es=es};
    glGenVertexArrays(1, &s.vao);
    glBindVertexArray(s.vao);
    glGenBuffers(1, &s.input);
    glBindBuffer(GL_ARRAY_BUFFER, s.input);
    glEnableVertexAttribArray(0);
    glVertexAttribPointer(0, 4, GL_FLOAT, GL_FALSE, 0, NULL);
    glGenBuffers(1, &s.stream);
    if (es) {
        GLint alignment = 0;
        glGetIntegerv(GL_SHADER_STORAGE_BUFFER_OFFSET_ALIGNMENT, &alignment);
        TEST(alignment > 0 && COUNTER % alignment == 0);
        glGenBuffers(1, &s.counter);
    }
    glGenQueries(2, s.queries);
    glViewport(0, 0, SIDE, SIDE);
    glClearColor(0.f, 0.f, 1.f, 1.f);
    bool ok = true;
    for (size_t i = 0; ok && i < sizeof(cases)/sizeof(cases[0]); ++i) {
        const struct test *t = &cases[i];
        int invocations = es && t->width == 1 ? 2 : 1;
        GLuint p = glCreateProgram();
        ok = p && link_program(p, t, es, invocations) &&
             draw(&s, t, invocations, false) && draw(&s, t, invocations, true);
        glUseProgram(0);
        glDeleteProgram(p);
    }
    glDeleteQueries(2, s.queries);
    glDeleteBuffers(1, &s.input);
    glDeleteBuffers(1, &s.stream);
    if (es)
        glDeleteBuffers(1, &s.counter);
    glDeleteVertexArrays(1, &s.vao);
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
        fprintf(stderr, "Failed %s geometry test (EGL 0x%04x)\n", es ? "GLES" : "GL core", eglGetError());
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
        puts(reference ? "llvmpipe geometry reference passed" : "G31 diagnostic geometry readback passed");
    return result;
}
