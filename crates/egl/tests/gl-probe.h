/* Shared EGL, llvmpipe and CPU-only GL test harness. Each application
 * supplies its program sources and any extra required entry points. */
#ifndef G31_GL_PROBE_H
#define G31_GL_PROBE_H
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
    X(glEnableVertexAttribArray, PFNGLENABLEVERTEXATTRIBARRAYPROC) \
    X(glGenBuffers, PFNGLGENBUFFERSPROC) \
    X(glGenVertexArrays, PFNGLGENVERTEXARRAYSPROC) \
    X(glGetActiveUniformBlockiv, PFNGLGETACTIVEUNIFORMBLOCKIVPROC) \
    X(glGetActiveUniformsiv, PFNGLGETACTIVEUNIFORMSIVPROC) \
    X(glGetAttribLocation, PFNGLGETATTRIBLOCATIONPROC) \
    X(glGetError, PFNGLGETERRORPROC) \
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
    X(glUniformBlockBinding, PFNGLUNIFORMBLOCKBINDINGPROC) \
    X(glUnmapBuffer, PFNGLUNMAPBUFFERPROC) \
    X(glUseProgram, PFNGLUSEPROGRAMPROC) \
    X(glVertexAttribPointer, PFNGLVERTEXATTRIBPOINTERPROC) \
    X(glViewport, PFNGLVIEWPORTPROC) \
    EXTRA_PROCEDURES(X)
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

enum { CORE, ES, COMPAT, ES31 };
enum { SIDE = 16 };
static const char *const label[] = {"GL core", "GLES", "GL compat", "GLES 3.1"};

/* The last profile needs a separate process for Mesa's version override. */
#ifdef PROBE_ES_ONLY
static const unsigned profiles[] = {ES, ES31};
#define ALT_MODE "es31-"
#else
static const unsigned profiles[] = {CORE, ES, COMPAT};
#define ALT_MODE "compat-"
#endif
enum { PROFILE_COUNT = sizeof(profiles) / sizeof(profiles[0]) };

static bool probe(unsigned profile, bool reference, unsigned scene);

static bool shader_source(GLuint p, GLenum stage, unsigned profile, GLsizei n, const char *const *parts)
{
    GLuint shader = glCreateShader(stage);
    TEST(shader);
    glShaderSource(shader, n, parts, NULL);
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

static bool link_stages(GLuint p, unsigned profile, bool graphics)
{
    if (graphics && profile == COMPAT)
        glBindAttribLocation(p, 0, "position");
    glLinkProgram(p);
    GLint ok = GL_FALSE;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) {
        char why[1024] = {0};
        glGetProgramInfoLog(p, sizeof(why), NULL, why);
        fprintf(stderr, "%s link %s\n", label[profile], why);
    }
    TEST(ok && (!graphics || glGetAttribLocation(p, "position") == 0));
    glUseProgram(p);
    CHECK_GL();
    return true;
}

static inline bool link_program(GLuint p, unsigned profile)
{
    return link_stages(p, profile, true);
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

static inline bool block_value(GLuint program, GLuint block_id, GLenum key, GLint expected)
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

#ifdef G31_UBO_RECORD
static bool recorded(uint32_t client, unsigned profile, unsigned scene)
{
    void *ctx = dispatch->create(client, NULL);
    if (!ctx)
        return false;
    bool ok = dispatch->bind(ctx);
    if (ok) {
        dispatch->configure(SIDE, SIDE, false);
        ok = dispatch->is_current(ctx) && probe(profile, false, scene);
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
    const uint32_t clients[] = {0x30a2, 0x30a0, G31_DESKTOP_COMPAT, 0x30a0};
    for (unsigned i = 0; i < PROFILE_COUNT; ++i) {
        unsigned profile = profiles[i];
        for (unsigned scene = 0; scene < PROBE_SCENES; ++scene) {
            if (!recorded(clients[profile], profile, scene)) {
                fprintf(stderr, "Failed G31 %s " PROBE_NAME " recording\n", label[profile]);
                return 1;
            }
        }
    }
#ifdef PROBE_ES_ONLY
    printf("G31 record " PROBE_NAME " verified shaders=%u\n", (unsigned)(PROFILE_COUNT * PROBE_SCENES));
#else
    puts("G31 record " PROBE_NAME " verified profiles=3");
#endif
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
    const bool es = profile == ES || profile == ES31;
    /* G31 selects legacy entry points for a default desktop request.
     * An explicit 3.1 request there selects the modern interface. */
    const bool legacy = !reference && profile == COMPAT;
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
    const EGLint gles[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION,
                           profile == ES31 ? 1 : 2, EGL_NONE};
    const EGLint compat[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    EGLConfig config = NULL;
    EGLint n = 0, client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api ||
        !eglChooseConfig(display, attrs, &config, 1, &n) || n != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    const EGLint *request = legacy ? NULL : es ? gles : profile == COMPAT ? compat : core;
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, request);
    if (ctx == EGL_NO_CONTEXT || surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(display, surface, surface, ctx) ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_TYPE, &client) || client != (EGLint)api ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_VERSION, &major) ||
        (legacy ? major != 1 : major < 3))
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
                      !integer(GL_MINOR_VERSION, profile == CORE ? 3 : profile == ES ? 2 : 1)))
        goto done;
    if (reference && profile == CORE && !integer(GL_CONTEXT_PROFILE_MASK, GL_CONTEXT_CORE_PROFILE_BIT))
        goto done;
    if (legacy) {
        enum { MODELVIEW_STACK_DEPTH = 0x0ba3 };
        void (*push)(void) = eglGetProcAddress("glPushMatrix");
        void (*pop)(void) = eglGetProcAddress("glPopMatrix");
        if (!push || !pop || !integer(MODELVIEW_STACK_DEPTH, 1))
            goto done;
        push();
        if (!integer(MODELVIEW_STACK_DEPTH, 2))
            goto done;
        pop();
        if (!integer(MODELVIEW_STACK_DEPTH, 1))
            goto done;
    }
    printf("%s %s vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           label[profile], vendor, renderer);
    result = 1;
    for (unsigned scene = 0; scene < PROBE_SCENES; ++scene)
        if (!probe(profile, reference, scene))
            goto done;
    result = 0;
done:
    if (result)
        fprintf(stderr, "Failed %s " PROBE_NAME " test (EGL 0x%04x)\n", label[profile], eglGetError());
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
    bool alternate = argc > 1 && (!strcmp(argv[1], "--" ALT_MODE "reference") ||
                                  !strcmp(argv[1], "--" ALT_MODE "board"));
    bool reference = argc == 2 && !strcmp(argv[1], alternate ? "--" ALT_MODE "reference" : "--reference");
    bool board = argc == 3 && !strcmp(argv[1], alternate ? "--" ALT_MODE "board" : "--board");
#ifdef PROBE_REFERENCE_ONLY
    if (!reference || alternate) {
        fprintf(stderr, "Usage: %s --reference\n", argv[0]);
        return 2;
    }
#endif
    if (!reference && !board) {
        fprintf(stderr, "Usage: %s (--[" ALT_MODE "]reference | --[" ALT_MODE "]board /dev/dri/renderDNNN)\n", argv[0]);
        return 2;
    }
    unsigned first = alternate ? PROFILE_COUNT - 1 : 0;
    unsigned count = alternate ? 1 : PROFILE_COUNT - 1;
    int fd = -1, result = 2;
    struct gbm_device *gbm = NULL;
    EGLDisplay display = EGL_NO_DISPLAY;
    if (reference) {
        if (!reference_env() || setenv("MESA_GL_VERSION_OVERRIDE", profiles[first] == COMPAT ? "3.1COMPAT" : "3.3", 1) ||
            setenv("MESA_GLES_VERSION_OVERRIDE", profiles[first] == ES31 ? "3.1" : "3.2", 1))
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
    result = 0;
    for (unsigned i = first; !result && i < first + count; ++i)
        result = run(display, reference, profiles[i]);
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
        printf(PROBE_NAME " verified profiles=%u\n", count);
    return result;
}
#endif

#endif
