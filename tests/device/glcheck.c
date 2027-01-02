// Correctness checks for an OpenGL ES 3 driver. All drawing goes to textures;
// nothing is shown on a screen. harness.h describes the options.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdint.h>
#include <sys/time.h>
// The functions are looked up in the driver, so that building needs no
// libraries of the board.
#define EGL_EGL_PROTOTYPES 0
#define GL_GLES_PROTOTYPES 0
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl32.h>
#include <GLES2/gl2ext.h>
#include "harness.h"

#define EGL_CALLS(X) \
    X(eglBindAPI, BINDAPI) X(eglChooseConfig, CHOOSECONFIG) X(eglCreateContext, CREATECONTEXT) \
    X(eglCreatePbufferSurface, CREATEPBUFFERSURFACE) X(eglDestroyContext, DESTROYCONTEXT) \
    X(eglGetCurrentContext, GETCURRENTCONTEXT) \
    X(eglGetCurrentDisplay, GETCURRENTDISPLAY) X(eglGetError, GETERROR) X(eglInitialize, INITIALIZE) \
    X(eglMakeCurrent, MAKECURRENT)
#define GL_CALLS(X) \
    X(glActiveTexture, ACTIVETEXTURE) X(glAttachShader, ATTACHSHADER) X(glBeginQuery, BEGINQUERY) X(glBindBuffer, BINDBUFFER) \
    X(glBindBufferBase, BINDBUFFERBASE) X(glBindBufferRange, BINDBUFFERRANGE) \
    X(glBindFramebuffer, BINDFRAMEBUFFER) X(glBindRenderbuffer, BINDRENDERBUFFER) X(glBindSampler, BINDSAMPLER) X(glBindTexture, BINDTEXTURE) \
    X(glBindVertexArray, BINDVERTEXARRAY) X(glBlendColor, BLENDCOLOR) \
    X(glBlendEquationSeparate, BLENDEQUATIONSEPARATE) X(glBlendFunc, BLENDFUNC) \
    X(glBlendFuncSeparate, BLENDFUNCSEPARATE) X(glBlitFramebuffer, BLITFRAMEBUFFER) X(glBufferData, BUFFERDATA) X(glBufferSubData, BUFFERSUBDATA) \
    X(glCheckFramebufferStatus, CHECKFRAMEBUFFERSTATUS) X(glClear, CLEAR) X(glClearColor, CLEARCOLOR) \
    X(glClearDepthf, CLEARDEPTHF) X(glClearStencil, CLEARSTENCIL) X(glColorMask, COLORMASK) \
    X(glCompileShader, COMPILESHADER) X(glCompressedTexImage2D, COMPRESSEDTEXIMAGE2D) \
    X(glCompressedTexSubImage2D, COMPRESSEDTEXSUBIMAGE2D) X(glCopyTexSubImage2D, COPYTEXSUBIMAGE2D) \
    X(glCreateProgram, CREATEPROGRAM) X(glCreateShader, CREATESHADER) X(glCullFace, CULLFACE) X(glDeleteBuffers, DELETEBUFFERS) \
    X(glDeleteFramebuffers, DELETEFRAMEBUFFERS) X(glDeleteRenderbuffers, DELETERENDERBUFFERS) X(glDeleteSync, DELETESYNC) X(glDeleteTextures, DELETETEXTURES) \
    X(glDepthFunc, DEPTHFUNC) X(glDepthMask, DEPTHMASK) X(glDisable, DISABLE) X(glDispatchCompute, DISPATCHCOMPUTE) X(glDrawArrays, DRAWARRAYS) X(glDrawArraysInstanced, DRAWARRAYSINSTANCED) \
    X(glDrawArraysIndirect, DRAWARRAYSINDIRECT) \
    X(glDrawBuffers, DRAWBUFFERS) X(glDrawElements, DRAWELEMENTS) X(glDrawElementsIndirect, DRAWELEMENTSINDIRECT) \
    X(glDrawElementsInstanced, DRAWELEMENTSINSTANCED) \
    X(glDisableVertexAttribArray, DISABLEVERTEXATTRIBARRAY) X(glEnable, ENABLE) X(glEnableVertexAttribArray, ENABLEVERTEXATTRIBARRAY) X(glEndQuery, ENDQUERY) \
    X(glFenceSync, FENCESYNC) X(glFinish, FINISH) X(glFlush, FLUSH) \
    X(glFramebufferRenderbuffer, FRAMEBUFFERRENDERBUFFER) X(glFramebufferTexture2D, FRAMEBUFFERTEXTURE2D) \
    X(glGenBuffers, GENBUFFERS) X(glGenFramebuffers, GENFRAMEBUFFERS) X(glGenQueries, GENQUERIES) X(glGenRenderbuffers, GENRENDERBUFFERS) \
    X(glGenSamplers, GENSAMPLERS) X(glGenTextures, GENTEXTURES) X(glGenVertexArrays, GENVERTEXARRAYS) X(glGenerateMipmap, GENERATEMIPMAP) \
    X(glGetAttribLocation, GETATTRIBLOCATION) X(glGetError, GETERROR) X(glGetProgramiv, GETPROGRAMIV) \
    X(glGetQueryObjectuiv, GETQUERYOBJECTUIV) X(glGetShaderInfoLog, GETSHADERINFOLOG) X(glGetShaderiv, GETSHADERIV) X(glGetString, GETSTRING) \
    X(glGetUniformLocation, GETUNIFORMLOCATION) X(glIsEnabled, ISENABLED) X(glLinkProgram, LINKPROGRAM) \
    X(glMapBufferRange, MAPBUFFERRANGE) X(glMemoryBarrier, MEMORYBARRIER) X(glPixelStorei, PIXELSTOREI) X(glReadPixels, READPIXELS) X(glRenderbufferStorage, RENDERBUFFERSTORAGE) \
    X(glSamplerParameteri, SAMPLERPARAMETERI) X(glScissor, SCISSOR) X(glShaderSource, SHADERSOURCE) X(glStencilFunc, STENCILFUNC) \
    X(glStencilFuncSeparate, STENCILFUNCSEPARATE) X(glStencilOp, STENCILOP) X(glTexImage2D, TEXIMAGE2D) \
    X(glTexParameteri, TEXPARAMETERI) X(glTexStorage2D, TEXSTORAGE2D) X(glTexSubImage2D, TEXSUBIMAGE2D) \
    X(glUniform1f, UNIFORM1F) X(glUniform1i, UNIFORM1I) X(glUniform1ui, UNIFORM1UI) X(glUniform2f, UNIFORM2F) X(glUniform4f, UNIFORM4F) \
    X(glFrontFace, FRONTFACE) \
    X(glGetUniformBlockIndex, GETUNIFORMBLOCKINDEX) \
    X(glUniformBlockBinding, UNIFORMBLOCKBINDING) \
    X(glUniform4fv, UNIFORM4FV) X(glUniformMatrix4fv, UNIFORMMATRIX4FV) X(glUnmapBuffer, UNMAPBUFFER) X(glUseProgram, USEPROGRAM) \
    X(glVertexAttrib4f, VERTEXATTRIB4F) X(glVertexAttrib4fv, VERTEXATTRIB4FV) X(glVertexAttribDivisor, VERTEXATTRIBDIVISOR) X(glVertexAttribPointer, VERTEXATTRIBPOINTER) \
    X(glViewport, VIEWPORT) X(glWaitSync, WAITSYNC) X(glClientWaitSync, CLIENTWAITSYNC) X(glGetSynciv, GETSYNCIV) X(glIsSync, ISSYNC) \
    X(glBindVertexBuffer, BINDVERTEXBUFFER) X(glVertexAttribBinding, VERTEXATTRIBBINDING) X(glVertexAttribFormat, VERTEXATTRIBFORMAT) \
    X(glVertexAttribIFormat, VERTEXATTRIBIFORMAT) X(glVertexBindingDivisor, VERTEXBINDINGDIVISOR) \
    X(glVertexAttribIPointer, VERTEXATTRIBIPOINTER) X(glVertexAttribI4ui, VERTEXATTRIBI4UI) X(glProgramUniform1i, PROGRAMUNIFORM1I) X(glProgramUniform4f, PROGRAMUNIFORM4F) X(glProgramUniformMatrix4fv, PROGRAMUNIFORMMATRIX4FV)
// A driver without one of these fails the checks that call it.
#define MORE_GL_CALLS(X) \
    X(glClearBufferfv, CLEARBUFFERFV) X(glClearBufferfi, CLEARBUFFERFI) X(glClearBufferiv, CLEARBUFFERIV) X(glClearBufferuiv, CLEARBUFFERUIV) \
    X(glBindImageTexture, BINDIMAGETEXTURE) X(glCopyTexImage2D, COPYTEXIMAGE2D) X(glGetActiveUniform, GETACTIVEUNIFORM) \
    X(glActiveShaderProgram, ACTIVESHADERPROGRAM) X(glBindProgramPipeline, BINDPROGRAMPIPELINE) \
    X(glCreateShaderProgramv, CREATESHADERPROGRAMV) X(glProgramParameteri, PROGRAMPARAMETERI) X(glDeleteProgram, DELETEPROGRAM) \
    X(glDeleteProgramPipelines, DELETEPROGRAMPIPELINES) X(glGenProgramPipelines, GENPROGRAMPIPELINES) \
    X(glGetIntegeri_v, GETINTEGERI_V) X(glGetBooleani_v, GETBOOLEANI_V) X(glGetUniformiv, GETUNIFORMIV) X(glUniform3i, UNIFORM3I) X(glReadBuffer, READBUFFER) \
    X(glGetProgramInfoLog, GETPROGRAMINFOLOG) X(glGetProgramPipelineiv, GETPROGRAMPIPELINEIV) \
    X(glIsProgram, ISPROGRAM) X(glIsProgramPipeline, ISPROGRAMPIPELINE) X(glProgramUniform1f, PROGRAMUNIFORM1F) \
    X(glUseProgramStages, USEPROGRAMSTAGES) X(glValidateProgramPipeline, VALIDATEPROGRAMPIPELINE) \
    X(glCompressedTexImage3D, COMPRESSEDTEXIMAGE3D) X(glCompressedTexSubImage3D, COMPRESSEDTEXSUBIMAGE3D) \
    X(glCopyTexSubImage3D, COPYTEXSUBIMAGE3D) X(glFramebufferTextureLayer, FRAMEBUFFERTEXTURELAYER) \
    X(glFramebufferParameteri, FRAMEBUFFERPARAMETERI) X(glGetFramebufferParameteriv, GETFRAMEBUFFERPARAMETERIV) \
    X(glGetFramebufferAttachmentParameteriv, GETFRAMEBUFFERATTACHMENTPARAMETERIV) X(glGetIntegerv, GETINTEGERV) \
    X(glGetAttachedShaders, GETATTACHEDSHADERS) X(glGetMultisamplefv, GETMULTISAMPLEFV) X(glGetTexLevelParameteriv, GETTEXLEVELPARAMETERIV) \
    X(glRenderbufferStorageMultisample, RENDERBUFFERSTORAGEMULTISAMPLE) X(glSampleMaski, SAMPLEMASKI) \
    X(glTexStorage2DMultisample, TEXSTORAGE2DMULTISAMPLE) \
    X(glBeginTransformFeedback, BEGINTRANSFORMFEEDBACK) X(glBindAttribLocation, BINDATTRIBLOCATION) X(glBindTransformFeedback, BINDTRANSFORMFEEDBACK) \
    X(glDeleteTransformFeedbacks, DELETETRANSFORMFEEDBACKS) X(glEndTransformFeedback, ENDTRANSFORMFEEDBACK) \
    X(glGenTransformFeedbacks, GENTRANSFORMFEEDBACKS) X(glGetTransformFeedbackVarying, GETTRANSFORMFEEDBACKVARYING) \
    X(glPauseTransformFeedback, PAUSETRANSFORMFEEDBACK) X(glResumeTransformFeedback, RESUMETRANSFORMFEEDBACK) \
    X(glTransformFeedbackVaryings, TRANSFORMFEEDBACKVARYINGS) \
    X(glTexImage3D, TEXIMAGE3D) X(glTexStorage3D, TEXSTORAGE3D) X(glTexSubImage3D, TEXSUBIMAGE3D) \
    X(glCopyBufferSubData, COPYBUFFERSUBDATA) X(glDispatchComputeIndirect, DISPATCHCOMPUTEINDIRECT) \
    X(glFlushMappedBufferRange, FLUSHMAPPEDBUFFERRANGE) X(glBlendEquation, BLENDEQUATION) \
    X(glGetTexParameteriv, GETTEXPARAMETERIV) X(glGetProgramInterfaceiv, GETPROGRAMINTERFACEIV) X(glGetProgramResourceIndex, GETPROGRAMRESOURCEINDEX) \
    X(glGetProgramResourceName, GETPROGRAMRESOURCENAME) X(glGetProgramResourceiv, GETPROGRAMRESOURCEIV)
#define DECLARE_EGL(name, NAME) static PFNEGL##NAME##PROC name;
#define DECLARE_GL(name, NAME) static PFNGL##NAME##PROC name;
EGL_CALLS(DECLARE_EGL)
GL_CALLS(DECLARE_GL)
MORE_GL_CALLS(DECLARE_GL)
static PFNEGLGETPROCADDRESSPROC eglGetProcAddress;

enum { W = 64, H = 64 }; // four by four tiles
typedef float color[4];

static void no_error(const char *after) {
    GLenum e = glGetError();
    if (e) fail("%s gives GL error 0x%x", after, e);
}

struct format {
    const char *name;
    GLenum internal, format, type;
    int parts;   // color components
    int tol;     // largest error of a stored color, in 255ths
    int srgb;
    int renders; // 1: always, 2: with an extension
};
static const struct format formats[] = {
    {"rgba8", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 1, 0, 1},
    {"rgb8", GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE, 3, 1, 0, 1},
    {"r8", GL_R8, GL_RED, GL_UNSIGNED_BYTE, 1, 1, 0, 1},
    {"rg8", GL_RG8, GL_RG, GL_UNSIGNED_BYTE, 2, 1, 0, 1},
    {"rgb565", GL_RGB565, GL_RGB, GL_UNSIGNED_BYTE, 3, 5, 0, 1},
    {"rgba4", GL_RGBA4, GL_RGBA, GL_UNSIGNED_BYTE, 4, 9, 0, 1},
    {"rgb5a1", GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_BYTE, 4, 5, 0, 1},
    {"srgb8a8", GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 2, 1, 1},
    {"rgb10a2", GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, 4, 1, 0, 1},
    {"r16f", GL_R16F, GL_RED, GL_FLOAT, 1, 1, 0, 2},
    {"rg16f", GL_RG16F, GL_RG, GL_FLOAT, 2, 1, 0, 2},
    {"rgba16f", GL_RGBA16F, GL_RGBA, GL_FLOAT, 4, 1, 0, 2},
    {"r32f", GL_R32F, GL_RED, GL_FLOAT, 1, 1, 0, 2},
    {"rgba32f", GL_RGBA32F, GL_RGBA, GL_FLOAT, 4, 1, 0, 2},
    {"r11g11b10f", GL_R11F_G11F_B10F, GL_RGB, GL_FLOAT, 3, 3, 0, 2},
    {"rgb16f", GL_RGB16F, GL_RGB, GL_FLOAT, 3, 1, 0, 2},
};
enum { FORMATS = sizeof formats / sizeof *formats, RGBA8 = 0, SRGB = 7, RG16F = 10, RGBA16F = 11 };

static const color A = {0.2f, 0.6f, 0.4f, 1}, B = {0.8f, 0.2f, 0.6f, 1};
static const color C = {0.4f, 0.8f, 0.2f, 1}, D = {0.6f, 0.4f, 0.8f, 1};
static const float *const palette[] = {A, B, C, D};

static float to_srgb(float c) {
    return c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, 1 / 2.4f) - 0.055f;
}
static float to_linear(float c) {
    return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}

// A texture to render to, and what it should hold.
struct target {
    const struct format *f;
    GLuint tex, fbo;
    GLenum image; // the image target of a cube map face, or 0
    color want[H][W];
};
static GLenum kind_of(const struct target *t) { return t->image ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D; }
static GLenum image_of(const struct target *t) { return t->image ? t->image : GL_TEXTURE_2D; }

static GLuint program(const char *vs, const char *fs) {
    GLuint p = glCreateProgram();
    const char *src[2] = {vs, fs};
    for (int i = 0; i < 2; i++) {
        GLuint s = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        GLint ok;
        glShaderSource(s, 1, &src[i], 0);
        glCompileShader(s);
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) {
            char log[200] = "";
            glGetShaderInfoLog(s, sizeof log, 0, log);
            fail("shader rejected: %s", log);
        }
        glAttachShader(p, s);
    }
    glLinkProgram(p);
    GLint ok;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) fail("program does not link, GL error 0x%x", glGetError());
    return p;
}

static const char RECT_VS[] =
    "#version 300 es\n"
    "layout(location = 0) in vec2 p;\n"
    "uniform vec4 rect;\n"
    "uniform float z;\n"
    "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n";

static const char PLAIN_FS[] = "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout vec4 o;\n"
                               "void main() { o = color; }\n";

static GLuint unit_square(void) {
    static GLuint vao;
    if (!vao) {
        static const float v[] = {0, 0, 1, 0, 0, 1, 1, 1};
        GLuint b;
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glGenBuffers(1, &b);
        glBindBuffer(GL_ARRAY_BUFFER, b);
        glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
        glEnableVertexAttribArray(0);
    }
    return vao;
}

// Draw a rectangle with `p`. It faces away from the viewer if x0 > x1.
static void draw_rect(GLuint p, int x0, int y0, int x1, int y1, float z) {
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "rect"), x0 * 2.f / W - 1, y0 * 2.f / H - 1,
                x1 * 2.f / W - 1, y1 * 2.f / H - 1);
    glUniform1f(glGetUniformLocation(p, "z"), z);
    glBindVertexArray(unit_square());
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

static GLuint texture(GLenum internal, GLenum format, GLenum type) {
    GLuint t;
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, W, H, 0, format, type, 0);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    return t;
}

static GLuint depth_buffer(void) {
    GLuint r;
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH24_STENCIL8, W, H);
    return r;
}

static GLuint framebuffer(GLuint tex, GLuint depth) {
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    if (depth)
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth);
    return f;
}

static int make(struct target *t, int format, GLuint depth) {
    t->f = &formats[format];
    t->tex = texture(t->f->internal, t->f->format, t->f->type);
    t->fbo = framebuffer(t->tex, depth);
    no_error("creating the target");
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) return 1;
    if (t->f->renders == 1) fail("%s cannot be rendered to", t->f->name);
    else skip("cannot be rendered to");
    return 0;
}

static void put(struct target *t, int x0, int y0, int x1, int y1, const color c) {
    for (int y = y0; y < y1; y++)
        for (int x = x0; x < x1; x++) memcpy(t->want[y][x], c, sizeof(color));
}

static void clear(struct target *t, const color c, float depth) {
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glViewport(0, 0, W, H);
    glClearColor(c[0], c[1], c[2], c[3]);
    if (depth >= 0) {
        glClearDepthf(depth);
        glClearStencil(0);
    }
    glClear(GL_COLOR_BUFFER_BIT | (depth >= 0 ? GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT : 0));
    put(t, 0, 0, W, H, c);
}

static void flat(const color c, int x0, int y0, int x1, int y1, float z) {
    static GLuint p;
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\n"
                             "out vec4 o;\nvoid main() { o = color; }\n");
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
    draw_rect(p, x0, y0, x1, y1, z);
}

static void rect(struct target *t, int x0, int y0, int x1, int y1, float z, const color c) {
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glViewport(0, 0, W, H);
    flat(c, x0, y0, x1, y1, z);
    put(t, x0, y0, x1, y1, c);
}

static void *texels(const struct format *f, int n, const color c) { // n of the same color
    int k = 0;
    void *data = malloc(n * 16);
    for (int i = 0; i < n; i++) {
        if (f->type == GL_UNSIGNED_INT_2_10_10_10_REV) {
            uint32_t v = 3u << 30;
            for (int j = 0; j < 3; j++) v |= (uint32_t)lroundf(c[j] * 1023) << (10 * j);
            ((uint32_t *)data)[k++] = v;
        } else {
            for (int j = 0; j < f->parts; j++) {
                float v = f->srgb && j < 3 ? to_srgb(c[j]) : c[j];
                if (f->type == GL_FLOAT) ((float *)data)[k++] = v;
                else ((unsigned char *)data)[k++] = lroundf(v * 255);
            }
        }
    }
    return data;
}
static void upload(struct target *t, int x0, int y0, int x1, int y1, const color c) {
    const struct format *f = t->f;
    void *data = texels(f, (x1 - x0) * (y1 - y0), c);
    glBindTexture(kind_of(t), t->tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexSubImage2D(image_of(t), 0, x0, y0, x1 - x0, y1 - y0, f->format, f->type, data);
    free(data);
    no_error("glTexSubImage2D");
    put(t, x0, y0, x1, y1, c);
}

static void compare(struct target *t, unsigned char (*got)[W][4], int encoded, int extra, const char *when) {
    int wrong = 0, fx = 0, fy = 0, fw[4] = {0};
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int w[4], bad = 0;
            for (int i = 0; i < 4; i++) {
                float v = t->want[y][x][i];
                if (encoded && t->f->srgb && i < 3) v = to_srgb(v);
                w[i] = i < t->f->parts ? (int)lroundf(v * 255) : i == 3 ? 255 : 0;
                bad |= abs(got[y][x][i] - w[i]) > t->f->tol + extra;
            }
            if (bad && !wrong++) fx = x, fy = y, memcpy(fw, w, sizeof fw);
        }
    if (wrong) {
        unsigned char *g = got[fy][fx];
        fail("%s, %d pixels wrong, first at %d,%d: %d %d %d %d instead of %d %d %d %d", when, wrong, fx, fy,
             g[0], g[1], g[2], g[3], fw[0], fw[1], fw[2], fw[3]);
    }
}

// Draw what `p` samples and compare it with what the texture should hold. This
// does not depend on how textures are read back.
static void look(struct target *t, GLuint p, int extra, const char *when) {
    static GLuint tex, fbo;
    static unsigned char got[H][W][4];
    if (!tex) {
        tex = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
        fbo = framebuffer(tex, 0);
    }
    GLboolean depth = glIsEnabled(GL_DEPTH_TEST), blend = glIsEnabled(GL_BLEND);
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_BLEND);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, W, H);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(kind_of(t), t->tex);
    draw_rect(p, 0, 0, W, H, 0);
    memset(got, 0x77, sizeof got);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (depth) glEnable(GL_DEPTH_TEST);
    if (blend) glEnable(GL_BLEND);
    no_error(when);
    compare(t, got, 0, extra, when);
}
static void check_blended(struct target *t, int extra, const char *when) {
    static GLuint p;
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                             "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
    look(t, p, extra, when);
}
static void check(struct target *t, const char *when) { check_blended(t, 0, when); }

// ---------------------------------------------------------------- formats

static void update(int i) { // upload into a part of a rendered texture
    static struct target t;
    if (!make(&t, i, 0)) return;
    clear(&t, A, -1);
    upload(&t, 5, 3, 45, 33, B);
    check(&t, "after an upload");
    rect(&t, 20, 20, 60, 50, 0, C);
    upload(&t, 50, 40, 64, 64, D);
    check(&t, "after a draw and a second upload");
}

static void uploaded(int i) { // the same without ever rendering to it
    static struct target t;
    t.f = &formats[i];
    t.tex = texture(t.f->internal, t.f->format, t.f->type);
    upload(&t, 0, 0, W, H, A);
    upload(&t, 5, 3, 45, 33, B);
    check(&t, "after two uploads");
}

static void keep(int i) { // each pass draws into a part and keeps the rest
    static struct target t;
    if (!make(&t, i, 0)) return;
    clear(&t, A, -1);
    glFlush();
    rect(&t, 10, 10, 30, 30, 0, B);
    glFlush();
    check(&t, "after the second pass");
    rect(&t, 40, 20, 50, 60, 0, C);
    rect(&t, 0, 50, 20, 64, 0, D);
    glFlush();
    check(&t, "after the third pass");
}

static void mesh(int i) { // one indexed mesh per pass, only uniforms change
    static struct target t;
    if (!make(&t, i, depth_buffer())) return;
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec4 pos;\nlayout(location = 1) in vec4 col;\n"
                       "uniform mat4 m;\nuniform vec4 tint;\nout vec4 v;\n"
                       "void main() { gl_Position = m * pos; v = col * tint; }\n",
                       "#version 300 es\nprecision highp float;\nin vec4 v;\nout vec4 o;\nvoid main() { o = v; }\n");
    static const float v[] = {-.5f, -.5f, 0, 1, 1, 1, 1, 1, .5f,  -.5f, 0, 1, 1, 1, 1, 1,
                              -.5f, .5f,  0, 1, 1, 1, 1, 1, .5f,  .5f,  0, 1, 1, 1, 1, 1};
    static const unsigned short e[] = {0, 1, 2, 2, 1, 3};
    GLuint vao, b[2];
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof e, e, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 4, GL_FLOAT, 0, 32, 0);
    glVertexAttribPointer(1, 4, GL_FLOAT, 0, 32, (void *)16);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnable(GL_DEPTH_TEST);
    for (int n = 0; n < 12; n++) {
        float dx = (n % 3 - 1) * .5f; // 16 pixels
        const float m[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, dx, 0, 0, 1};
        int x = 16 + 16 * (n % 3 - 1);
        clear(&t, palette[(n / 2) % 4], 1);
        glUseProgram(p);
        glUniformMatrix4fv(glGetUniformLocation(p, "m"), 1, 0, m);
        glUniform4fv(glGetUniformLocation(p, "tint"), 1, palette[(n + 2) % 4]);
        glBindVertexArray(vao);
        glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
        put(&t, x, 16, x + 32, 48, palette[(n + 2) % 4]);
        glFlush();
        if (n % 4 == 3) {
            char when[32];
            snprintf(when, sizeof when, "frame %d", n);
            check(&t, when);
        }
    }
}

static void readback(int i) { // glReadPixels straight from the texture
    static struct target t;
    static unsigned char got[H][W][4];
    if (formats[i].renders != 1) skip("no byte read-back for this format");
    if (!make(&t, i, 0)) return;
    clear(&t, A, -1);
    rect(&t, 10, 10, 50, 40, 0, B);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    no_error("glReadPixels");
    compare(&t, got, 1, 0, "read back");
}

static int make_buffer(struct target *t, int format) { // a renderbuffer in place of the texture
    GLuint r;
    t->f = &formats[format];
    glGenRenderbuffers(1, &r);
    glBindRenderbuffer(GL_RENDERBUFFER, r);
    glRenderbufferStorage(GL_RENDERBUFFER, t->f->internal, W, H);
    int refused = glGetError() != 0;
    glGenFramebuffers(1, &t->fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r);
    if (!refused && glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) return 1;
    if (t->f->renders == 1) fail("%s cannot be rendered to", t->f->name);
    else skip("cannot be rendered to");
    return 0;
}

static void renderbuffer(int i) { // the same from a renderbuffer
    static struct target t;
    static unsigned char got[H][W][4];
    if (formats[i].renders != 1) skip("no byte read-back for this format");
    if (!make_buffer(&t, i)) return;
    clear(&t, A, -1);
    rect(&t, 10, 10, 50, 40, 0, B);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    no_error("glReadPixels");
    compare(&t, got, 1, 0, "read back");
}

static void blue_first(int texture) { // a texture or a renderbuffer of GL_EXT_texture_format_BGRA8888
    static struct target t;
    static unsigned char got[H][W][4], turned[H][W][4];
    static const struct format f = {"bgra8", GL_BGRA8_EXT, GL_BGRA_EXT, GL_UNSIGNED_BYTE, 4, 1, 0, 1};
    if (!strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_texture_format_BGRA8888")) skip("no GL_EXT_texture_format_BGRA8888");
    GLuint name;
    t.f = &f;
    glGenFramebuffers(1, &t.fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    if (texture) {
        glGenTextures(1, &name);
        glBindTexture(GL_TEXTURE_2D, name);
        glTexStorage2D(GL_TEXTURE_2D, 1, f.internal, W, H);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, name, 0);
    } else {
        glGenRenderbuffers(1, &name);
        glBindRenderbuffer(GL_RENDERBUFFER, name);
        glRenderbufferStorage(GL_RENDERBUFFER, f.internal, W, H);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, name);
    }
    no_error("creating the image");
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("cannot be rendered to");
    clear(&t, A, -1);
    rect(&t, 10, 10, 50, 40, 0, B);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    no_error("glReadPixels");
    compare(&t, got, 1, 0, "read back");
    glReadPixels(0, 0, W, H, GL_BGRA_EXT, GL_UNSIGNED_BYTE, turned);
    no_error("glReadPixels as BGRA");
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            for (int i = 0; i < 4; i++) got[y][x][i] = turned[y][x][i < 3 ? 2 - i : 3];
    compare(&t, got, 1, 0, "read back with blue first");
}

static void copied(struct target *to, int x, int y, struct target *from, int sx, int sy, int w, int h) {
    for (int j = 0; j < h; j++) memcpy(to->want[y + j][x], from->want[sy + j][sx], w * sizeof(color));
}

static void copy(int i) { // glCopyTexSubImage2D into every fixed-point format
    static struct target from, to;
    if (formats[i].renders != 1) skip("not a fixed-point format");
    if (!make(&from, formats[i].srgb ? SRGB : RGBA8, 0) || !make(&to, i, 0)) return;
    clear(&from, A, -1);
    rect(&from, 10, 10, 30, 30, 0, B);
    clear(&to, D, -1);
    glBindFramebuffer(GL_FRAMEBUFFER, from.fbo);
    glBindTexture(GL_TEXTURE_2D, to.tex);
    glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 7, 9, 4, 2, 40, 45);
    no_error("glCopyTexSubImage2D");
    copied(&to, 7, 9, &from, 4, 2, 40, 45);
    check(&to, "after the copy");
}

static void copy_bits(int i) { // glCopyImageSubData keeps the stored bytes
    static const int pairs[][2] = {{RGBA8, SRGB}, {SRGB, RGBA8}, {RG16F, RGBA8}};
    static struct target from, to;
    PFNGLCOPYIMAGESUBDATAEXTPROC go = (PFNGLCOPYIMAGESUBDATAEXTPROC)eglGetProcAddress("glCopyImageSubDataEXT");
    if (!go || !strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_copy_image")) skip("no GL_EXT_copy_image");
    if (!make(&from, pairs[i][0], 0) || !make(&to, pairs[i][1], 0)) return;
    static const color half = {0.5f, 2, 0, 1};
    clear(&from, i == 2 ? half : A, -1);
    clear(&to, D, -1);
    go(from.tex, GL_TEXTURE_2D, 0, 4, 2, 0, to.tex, GL_TEXTURE_2D, 0, 7, 9, 0, 40, 45, 1);
    no_error("glCopyImageSubData");
    color c;
    if (i == 2) { // 0x3800 and 0x4000, low byte first
        c[0] = 0, c[1] = 0x38 / 255.f, c[2] = 0, c[3] = 0x40 / 255.f;
    } else {
        memcpy(c, A, sizeof c);
        for (int j = 0; j < 3; j++) c[j] = i ? to_srgb(c[j]) : to_linear(c[j]);
    }
    put(&to, 7, 9, 47, 54, c);
    check(&to, "after the copy");
}

static void switched(int i) { // the same draws into RGBA8 and another format
    static struct target t[2];
    if (!make(&t[0], RGBA8, 0) || !make(&t[1], i, 0)) return;
    for (int n = 0; n < 8; n++) {
        struct target *to = &t[n & 1];
        clear(to, palette[n / 2 % 4], -1);
        rect(to, 4, 4, 24, 40, 0, palette[(n / 2 + 1) % 4]);
        rect(to, 20, 20, 60, 60, 0, palette[(n / 2 + 2) % 4]);
        rect(to, 30, 0, 50, 30, 0, palette[(n / 2 + 3) % 4]);
    }
    check(&t[1], "in this format");
    check(&t[0], "in RGBA8");
}

struct blend {
    const char *name;
    GLenum eq, s, d, sa, da;
    int mask; // color channels that are written
};
static const struct blend blends[] = {
    {"alpha", GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, 15},
    {"keepalpha", GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ZERO, GL_ONE, 15},
    {"premult", GL_FUNC_ADD, GL_ONE, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ONE_MINUS_SRC_ALPHA, 15},
    {"add", GL_FUNC_ADD, GL_ONE, GL_ONE, GL_ONE, GL_ONE, 15},
    {"modulate", GL_FUNC_ADD, GL_DST_COLOR, GL_ZERO, GL_DST_ALPHA, GL_ZERO, 15},
    {"screen", GL_FUNC_ADD, GL_ONE, GL_ONE_MINUS_SRC_COLOR, GL_ONE, GL_ONE_MINUS_SRC_ALPHA, 15},
    {"dstalpha", GL_FUNC_ADD, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA, GL_ONE, GL_ZERO, 15},
    {"constant", GL_FUNC_ADD, GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_COLOR, GL_CONSTANT_ALPHA, GL_ONE, 15},
    {"subtract", GL_FUNC_SUBTRACT, GL_ONE, GL_ONE, GL_ONE, GL_ZERO, 15},
    {"revsubtract", GL_FUNC_REVERSE_SUBTRACT, GL_ONE, GL_ONE, GL_ZERO, GL_ONE, 15},
    {"max", GL_MAX, GL_ONE, GL_ONE, GL_ONE, GL_ONE, 15},
    {"min", GL_MIN, GL_ONE, GL_ONE, GL_ONE, GL_ONE, 15},
    {"masked", GL_FUNC_ADD, GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA, GL_ONE, GL_ZERO, 5},
    {"maskonly", 0, GL_ONE, GL_ZERO, GL_ONE, GL_ZERO, 5},
};
enum { BLENDS = sizeof blends / sizeof *blends };
static const color CONSTANT = {.4f, .4f, .4f, .4f};

static float factor(GLenum f, int i, const color s, const color d) {
    switch (f) {
    case GL_ZERO: return 0;
    case GL_SRC_COLOR: return s[i];
    case GL_ONE_MINUS_SRC_COLOR: return 1 - s[i];
    case GL_DST_COLOR: return d[i];
    case GL_SRC_ALPHA: return s[3];
    case GL_ONE_MINUS_SRC_ALPHA: return 1 - s[3];
    case GL_DST_ALPHA: return d[3];
    case GL_ONE_MINUS_DST_ALPHA: return 1 - d[3];
    case GL_CONSTANT_COLOR: return CONSTANT[i];
    case GL_ONE_MINUS_CONSTANT_COLOR: return 1 - CONSTANT[i];
    case GL_CONSTANT_ALPHA: return CONSTANT[3];
    default: return 1;
    }
}

static void blended(int arg) {
    static struct target t;
    const struct blend *m = &blends[arg % BLENDS];
    if (!make(&t, arg / BLENDS, 0)) return;
    const int has_alpha = t.f->parts == 4, coarse_alpha = t.f->internal == GL_RGB5_A1 || t.f->internal == GL_RGB10_A2;
    const color s = {.8f, .2f, .6f, .6f}, d = {.2f, .6f, .4f, has_alpha && !coarse_alpha ? .4f : 1};
    clear(&t, d, -1);
    if (m->eq) {
        glEnable(GL_BLEND);
        glBlendColor(CONSTANT[0], CONSTANT[1], CONSTANT[2], CONSTANT[3]);
        glBlendEquationSeparate(m->eq, m->eq == GL_MAX || m->eq == GL_MIN ? m->eq : GL_FUNC_ADD);
        glBlendFuncSeparate(m->s, m->d, m->sa, m->da);
    }
    glColorMask(m->mask & 1, m->mask >> 1 & 1, m->mask >> 2 & 1, m->mask >> 3 & 1);
    rect(&t, 10, 10, 40, 40, 0, s);
    glColorMask(1, 1, 1, 1);
    glDisable(GL_BLEND);
    color c;
    for (int i = 0; i < 4; i++) {
        float x = s[i] * factor(i < 3 ? m->s : m->sa, i, s, d), y = d[i] * factor(i < 3 ? m->d : m->da, i, s, d);
        GLenum eq = i < 3 || m->eq == GL_MAX || m->eq == GL_MIN ? m->eq : GL_FUNC_ADD;
        float v = eq == GL_FUNC_SUBTRACT           ? x - y
                  : eq == GL_FUNC_REVERSE_SUBTRACT ? y - x
                  : eq == GL_MAX                   ? fmaxf(s[i], d[i])
                  : eq == GL_MIN                   ? fminf(s[i], d[i])
                                                   : x + y;
        c[i] = m->mask >> i & 1 ? fminf(fmaxf(v, 0), 1) : d[i];
    }
    if (coarse_alpha) c[3] = roundf(c[3]); // not compared closely below
    put(&t, 10, 10, 40, 40, c);
    check_blended(&t, coarse_alpha ? 130 : t.f->tol + 2, "after blending");
}

static float mix_factor(GLenum f, int i, const float *s, const float *d, const float *k) {
    switch (f) {
    case GL_ZERO: return 0;
    case GL_SRC_COLOR: return s[i];
    case GL_ONE_MINUS_SRC_COLOR: return 1 - s[i];
    case GL_DST_COLOR: return d[i];
    case GL_ONE_MINUS_DST_COLOR: return 1 - d[i];
    case GL_SRC_ALPHA: return s[3];
    case GL_ONE_MINUS_SRC_ALPHA: return 1 - s[3];
    case GL_DST_ALPHA: return d[3];
    case GL_ONE_MINUS_DST_ALPHA: return 1 - d[3];
    case GL_CONSTANT_COLOR: return k[i];
    case GL_ONE_MINUS_CONSTANT_COLOR: return 1 - k[i];
    case GL_CONSTANT_ALPHA: return k[3];
    case GL_ONE_MINUS_CONSTANT_ALPHA: return 1 - k[3];
    case GL_SRC_ALPHA_SATURATE: return i == 3 ? 1 : fminf(s[3], 1 - d[3]);
    default: return 1;
    }
}

// Every target has a way to blend and a mask of its own, and a draw leaves some
// of them out. A model on the CPU does the same in random order.
static void own_blending(int arg) {
    enum { TARGETS = 4, RGB = 1, R = 2, RG = 3 };
    static const int kinds[][TARGETS] = {{RGBA8, RGBA8, RGBA8, RGBA8}, {RGBA8, RG, RGB, R}, {RG, RGBA8, R, RGB}, {RGB, R, RGBA8, RG}};
    static const GLenum equations[] = {GL_FUNC_ADD, GL_FUNC_ADD, GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT, GL_MIN, GL_MAX};
    static const GLenum factors[] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR, GL_SRC_ALPHA,
        GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA, GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_COLOR, GL_CONSTANT_ALPHA,
        GL_ONE_MINUS_CONSTANT_ALPHA, GL_SRC_ALPHA_SATURATE, GL_CONSTANT_COLOR, GL_CONSTANT_ALPHA};
    static color want[TARGETS][H][W];
    static unsigned char got[H][W][4];
    const char *suffix = arg & 1 ? "EXT" : "OES";
    char name[64];
    snprintf(name, sizeof name, "GL_%s_draw_buffers_indexed", suffix);
    if (!strstr((const char *)glGetString(GL_EXTENSIONS), name)) skip("no ways to blend for single targets");
#define FIND(result, function, ...) \
    snprintf(name, sizeof name, "gl" #function "i%s", suffix); \
    result (*function)(__VA_ARGS__) = (void *)eglGetProcAddress(name); \
    if (!function) fail("%s is missing", name)
    FIND(void, Enable, GLenum, GLuint);
    FIND(void, Disable, GLenum, GLuint);
    FIND(GLboolean, IsEnabled, GLenum, GLuint);
    FIND(void, ColorMask, GLuint, GLboolean, GLboolean, GLboolean, GLboolean);
    FIND(void, BlendFunc, GLuint, GLenum, GLenum);
    FIND(void, BlendFuncSeparate, GLuint, GLenum, GLenum, GLenum, GLenum);
    FIND(void, BlendEquation, GLuint, GLenum);
    FIND(void, BlendEquationSeparate, GLuint, GLenum, GLenum);
#undef FIND
    unsigned seed = 77 + 131 * arg;
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    GLuint fbo, p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color[4];\nlayout(location = 0) out vec4 a;\nlayout(location = 1) out vec4 b;\n"
        "layout(location = 2) out vec4 c;\nlayout(location = 3) out vec4 d;\nvoid main() { a = color[0]; b = color[1]; c = color[2]; d = color[3]; }\n");
    const int *kind = kinds[arg / 2 % 4];
    GLenum all[TARGETS];
    glGenFramebuffers(1, &fbo);
    for (int i = 0; i < TARGETS; i++) {
        const struct format *f = &formats[kind[i]];
        GLuint tex = texture(f->internal, f->format, f->type);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, all[i] = GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, tex, 0);
        for (int at = 0; at < H * W; at++)
            for (int k = 0; k < 4; k++) want[i][at / W][at % W][k] = k == 3 ? 1 : k < f->parts ? 64 / 255.f : 0;
    }
    glViewport(0, 0, W, H);
    glDrawBuffers(TARGETS, all);
    glClearColor(64 / 255.f, 64 / 255.f, 64 / 255.f, 1);
    glClear(GL_COLOR_BUFFER_BIT);
    no_error("four targets");
    int on[TARGETS] = {0}, masks[TARGETS] = {15, 15, 15, 15};
    GLenum eq[TARGETS][2], from[TARGETS][2], to[TARGETS][2];
    for (int i = 0; i < TARGETS; i++)
        for (int a = 0; a < 2; a++) eq[i][a] = GL_FUNC_ADD, from[i][a] = GL_ONE, to[i][a] = GL_ZERO;
    for (int step = 0; step < 48; step++) {
        color c[TARGETS], constant;
        GLenum drawn[TARGETS];
        int x0 = RANDOM(6) * 8, y0 = RANDOM(6) * 8, x1 = x0 + 8 + RANDOM((64 - x0) / 8) * 8, y1 = y0 + 8 + RANDOM((64 - y0) / 8) * 8;
        float grey = RANDOM(9) / 8.f;
        for (int k = 0; k < 4; k++) constant[k] = k < 3 && RANDOM(4) ? grey : RANDOM(9) / 8.f;
        for (int i = 0; i < TARGETS; i++) {
            for (int k = 0; k < 4; k++) c[i][k] = RANDOM(9) / 8.f;
            drawn[i] = RANDOM(5) ? all[i] : GL_NONE;
            if (RANDOM(3)) continue; // the rest keeps its ways
            on[i] = RANDOM(4) != 0, masks[i] = RANDOM(3) ? 15 : RANDOM(16);
            if (on[i]) Enable(GL_BLEND, i); else Disable(GL_BLEND, i);
            ColorMask(i, masks[i] & 1, masks[i] >> 1 & 1, masks[i] >> 2 & 1, masks[i] >> 3 & 1);
            int both = RANDOM(2);
            for (int a = 0; a < 2; a++) {
                eq[i][a] = both && a ? eq[i][0] : equations[RANDOM(7)];
                from[i][a] = both && a ? from[i][0] : factors[RANDOM(17)], to[i][a] = both && a ? to[i][0] : factors[RANDOM(17)];
                if (to[i][a] == GL_SRC_ALPHA_SATURATE) to[i][a] = GL_ONE;
            }
            if (both) BlendEquation(i, eq[i][0]), BlendFunc(i, from[i][0], to[i][0]);
            else BlendEquationSeparate(i, eq[i][0], eq[i][1]), BlendFuncSeparate(i, from[i][0], to[i][0], from[i][1], to[i][1]);
        }
        no_error("ways to blend");
        glBlendColor(constant[0], constant[1], constant[2], constant[3]);
        glDrawBuffers(TARGETS, drawn);
        glUseProgram(p);
        glUniform4fv(glGetUniformLocation(p, "color"), TARGETS, c[0]);
        draw_rect(p, x0, y0, x1, y1, 0);
        no_error("a draw");
        for (int i = 0; i < TARGETS; i++) {
            if (drawn[i] == GL_NONE) continue;
            for (int y = y0; y < y1; y++)
                for (int x = x0; x < x1; x++) {
                    color out;
                    float *d = want[i][y][x];
                    for (int k = 0; k < 4; k++) {
                        int a = k == 3;
                        float u = c[i][k], v = d[k], w = u;
                        if (on[i] && eq[i][a] == GL_MIN) w = fminf(u, v);
                        else if (on[i] && eq[i][a] == GL_MAX) w = fmaxf(u, v);
                        else if (on[i]) {
                            u *= mix_factor(from[i][a], k, c[i], d, constant), v *= mix_factor(to[i][a], k, c[i], d, constant);
                            w = eq[i][a] == GL_FUNC_ADD ? u + v : eq[i][a] == GL_FUNC_SUBTRACT ? u - v : v - u;
                        }
                        out[k] = masks[i] >> k & 1 ? roundf(fminf(fmaxf(w, 0), 1) * 255) / 255 : d[k];
                    }
                    memcpy(d, out, formats[kind[i]].parts * sizeof *d);
                }
        }
        if (step % 6 != 5) continue;
        for (int i = 0; i < TARGETS; i++) {
            glReadBuffer(all[i]);
            glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
            for (int at = 0; at < H * W * 4; at++) {
                int y = at / 4 / W, x = at / 4 % W, k = at % 4, w = lroundf(want[i][y][x][k] * 255);
                if (abs(got[y][x][k] - w) > 5)
                    return fail("part %d of pixel %d,%d in target %d (%s) is %d instead of %d after step %d", k, x, y, i, formats[kind[i]].name, got[y][x][k], w, step);
                want[i][y][x][k] = got[y][x][k] / 255.f; // errors do not add up
            }
        }
    }
    for (int i = 0; i < TARGETS; i++) {
        static const GLenum keys[] = {GL_BLEND_EQUATION_RGB, GL_BLEND_EQUATION_ALPHA, GL_BLEND_SRC_RGB, GL_BLEND_SRC_ALPHA, GL_BLEND_DST_RGB, GL_BLEND_DST_ALPHA};
        const GLenum set[] = {eq[i][0], eq[i][1], from[i][0], from[i][1], to[i][0], to[i][1]};
        for (int k = 0; k < 6; k++) {
            GLint v = -1;
            glGetIntegeri_v(keys[k], i, &v);
            if (v != (GLint)set[k]) return fail("key 0x%x of target %d is 0x%x instead of 0x%x", keys[k], i, v, set[k]);
        }
        GLint m[4] = {-1, -1, -1, -1};
        glGetIntegeri_v(GL_COLOR_WRITEMASK, i, m);
        for (int k = 0; k < 4; k++)
            if (m[k] != (masks[i] >> k & 1)) return fail("part %d of the mask of target %d is %d", k, i, m[k]);
        if (IsEnabled(GL_BLEND, i) != on[i]) return fail("target %d is%s blended", i, on[i] ? " not" : "");
    }
    no_error("the queries");
#undef RANDOM
}

struct upload {
    const char *name;
    GLenum internal, format, type;
    int parts, tol;
    const char *swizzle; // how the parts are sampled
};
static const struct upload uploads[] = {
    {"rgb-ubyte", GL_RGB, GL_RGB, GL_UNSIGNED_BYTE, 3, 1, "rgb1"},
    {"rgb-565", GL_RGB, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, 3, 5, "rgb1"},
    {"rgba-ubyte", GL_RGBA, GL_RGBA, GL_UNSIGNED_BYTE, 4, 1, "rgba"},
    {"bgra-ubyte", GL_BGRA_EXT, GL_BGRA_EXT, GL_UNSIGNED_BYTE, 4, 1, "rgba"},
    {"rgba-4444", GL_RGBA, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, 4, 9, "rgba"},
    {"rgba-5551", GL_RGBA, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, 4, 5, "rgba"},
    {"luminance", GL_LUMINANCE, GL_LUMINANCE, GL_UNSIGNED_BYTE, 1, 1, "rrr1"},
    {"alpha", GL_ALPHA, GL_ALPHA, GL_UNSIGNED_BYTE, 1, 1, "000r"},
    {"luminancealpha", GL_LUMINANCE_ALPHA, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, 2, 1, "rrrg"},
    {"rgb565-565", GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, 3, 5, "rgb1"},
    {"rgba4-4444", GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, 4, 9, "rgba"},
    {"rgb5a1-5551", GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, 4, 5, "rgba"},
    {"rgb5a1-1010102", GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, 4, 5, "rgba"},
    {"srgb8", GL_SRGB8, GL_RGB, GL_UNSIGNED_BYTE, 3, 2, "RGB1"},
    {"r8snorm", GL_R8_SNORM, GL_RED, GL_BYTE, 1, 2, "r001"},
    {"rg8snorm", GL_RG8_SNORM, GL_RG, GL_BYTE, 2, 2, "rg01"},
    {"rgb8snorm", GL_RGB8_SNORM, GL_RGB, GL_BYTE, 3, 2, "rgb1"},
    {"rgba8snorm", GL_RGBA8_SNORM, GL_RGBA, GL_BYTE, 4, 2, "rgba"},
    {"r16f-half", GL_R16F, GL_RED, GL_HALF_FLOAT, 1, 1, "r001"},
    {"rg16f-half", GL_RG16F, GL_RG, GL_HALF_FLOAT, 2, 1, "rg01"},
    {"rgb16f-half", GL_RGB16F, GL_RGB, GL_HALF_FLOAT, 3, 1, "rgb1"},
    {"rgb16f-float", GL_RGB16F, GL_RGB, GL_FLOAT, 3, 1, "rgb1"},
    {"rgba16f-half", GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, 4, 1, "rgba"},
    {"rg32f", GL_RG32F, GL_RG, GL_FLOAT, 2, 1, "rg01"},
    {"rgb32f", GL_RGB32F, GL_RGB, GL_FLOAT, 3, 1, "rgb1"},
    {"r11g11b10f-half", GL_R11F_G11F_B10F, GL_RGB, GL_HALF_FLOAT, 3, 3, "rgb1"},
    {"r11g11b10f-packed", GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, 3, 3, "rgb1"},
    {"rgb9e5-float", GL_RGB9_E5, GL_RGB, GL_FLOAT, 3, 1, "rgb1"},
    {"rgb9e5-half", GL_RGB9_E5, GL_RGB, GL_HALF_FLOAT, 3, 1, "rgb1"},
    {"rgb9e5-packed", GL_RGB9_E5, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, 3, 1, "rgb1"},
};
enum { UPLOADS = sizeof uploads / sizeof *uploads };

static uint16_t half(float v) { // for ordinary positive values
    uint32_t b;
    memcpy(&b, &v, 4);
    return v == 0 ? 0 : (b - (112u << 23) + 0x1000) >> 13;
}
static int encode(const struct upload *u, const color c, unsigned char *out) {
    uint32_t v = 0;
    switch (u->type) {
    case GL_UNSIGNED_SHORT_5_6_5:
        v = lroundf(c[0] * 31) << 11 | lroundf(c[1] * 63) << 5 | lroundf(c[2] * 31);
        return memcpy(out, &v, 2), 2;
    case GL_UNSIGNED_SHORT_4_4_4_4:
        v = lroundf(c[0] * 15) << 12 | lroundf(c[1] * 15) << 8 | lroundf(c[2] * 15) << 4 | lroundf(c[3] * 15);
        return memcpy(out, &v, 2), 2;
    case GL_UNSIGNED_SHORT_5_5_5_1:
        v = lroundf(c[0] * 31) << 11 | lroundf(c[1] * 31) << 6 | lroundf(c[2] * 31) << 1 | lroundf(c[3]);
        return memcpy(out, &v, 2), 2;
    case GL_UNSIGNED_INT_2_10_10_10_REV:
        v = lroundf(c[0] * 1023) | lroundf(c[1] * 1023) << 10 | lroundf(c[2] * 1023) << 20 | (uint32_t)lroundf(c[3] * 3) << 30;
        return memcpy(out, &v, 4), 4;
    case GL_UNSIGNED_INT_10F_11F_11F_REV:
        v = half(c[0]) >> 4 | half(c[1]) >> 4 << 11 | (uint32_t)(half(c[2]) >> 5) << 22;
        return memcpy(out, &v, 4), 4;
    case GL_UNSIGNED_INT_5_9_9_9_REV: {
        float top = fmaxf(c[0], fmaxf(c[1], c[2]));
        int e = (int)floorf(log2f(top)) + 1; // the largest value is below 2^e
        for (int i = 0; i < 3; i++) v |= (uint32_t)lroundf(ldexpf(c[i], 9 - e)) << (9 * i);
        v |= (uint32_t)(e + 15) << 27;
        return memcpy(out, &v, 4), 4;
    }
    }
    int n = 0;
    if (u->format == GL_BGRA_EXT) return encode(&(struct upload){.format = GL_RGBA, .type = u->type, .parts = 4}, (const color){c[2], c[1], c[0], c[3]}, out);
    for (int i = 0; i < u->parts; i++) {
        if (u->type == GL_FLOAT) memcpy(out + n, &c[i], 4), n += 4;
        else if (u->type == GL_HALF_FLOAT) v = half(c[i]), memcpy(out + n, &v, 2), n += 2;
        else out[n++] = lroundf(c[i] * (u->type == GL_BYTE ? 127 : 255));
    }
    return n;
}

static void sampled_as(const struct upload *u, const color c, color out) {
    for (int i = 0; i < 4; i++) {
        char s = u->swizzle[i];
        out[i] = s == '0' ? 0 : s == '1' ? 1 : s == 'r' ? c[0] : s == 'g' ? c[1] : s == 'b' ? c[2] : s == 'a' ? c[3]
                 : to_linear(c[s == 'R' ? 0 : s == 'G' ? 1 : 2]);
    }
}

static void types(int i) { // every client type of every format, whole and in part
    static struct target t;
    static unsigned char data[W * H * 16];
    const struct upload *u = &uploads[i];
    struct format f = {u->name, u->internal, u->format, u->type, 4, u->tol, 0, 0};
    color c;
    int n = 0;
    t.f = &f;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int k = 0; k < W * H; k++) n += encode(u, A, data + n);
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexImage2D(GL_TEXTURE_2D, 0, u->internal, W, H, 0, u->format, u->type, data);
    no_error("glTexImage2D");
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    sampled_as(u, A, c);
    put(&t, 0, 0, W, H, c);
    check(&t, "after glTexImage2D");
    n = 0;
    for (int k = 0; k < 30 * 20; k++) n += encode(u, B, data + n);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 5, 7, 30, 20, u->format, u->type, data);
    no_error("glTexSubImage2D");
    sampled_as(u, B, c);
    put(&t, 5, 7, 35, 27, c);
    check(&t, "after glTexSubImage2D");
}

static void opaque_blend(int i) { // a format without alpha always blends with one
    static struct target t;
    if (formats[i].parts == 4) skip("has alpha");
    if (!make(&t, i, 0)) return;
    const color faint = {A[0], A[1], A[2], .2f};
    clear(&t, D, -1);
    rect(&t, 0, 0, W, H, 0, faint);
    glEnable(GL_BLEND);
    glBlendFunc(GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA);
    rect(&t, 10, 10, 40, 40, 0, C);
    glDisable(GL_BLEND);
    check_blended(&t, 2, "after blending with the alpha of the target");
}

// Draws that hide each other: opaque ones with every alpha, ones that discard,
// and ones that write some channels only.
static void hidden(int arg) {
    static struct target t;
    static const color clear_blue = {.2f, .4f, .8f, 0}, clear_red = {.8f, .4f, .2f, 0}, clear_green = {.4f, .8f, .4f, 0};
    int keeps = arg % 2, depth = arg / 2 % 2;
    if (!make(&t, arg / 4, depth_buffer())) return;
    GLuint holes = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout vec4 o;\n"
                                    "void main() { if (int(gl_FragCoord.x) % 4 == 0) discard; o = color; }\n");
    clear(&t, D, 1);
    if (depth) glEnable(GL_DEPTH_TEST);
    if (keeps) { // a pass of its own before the one that is checked
        rect(&t, 0, 0, 24, H, 0.9f, C);
        glFlush();
    }
    rect(&t, 0, 0, W, 40, 0.8f, A);
    rect(&t, 4, 4, 60, 36, 0.7f, clear_blue);
    glUseProgram(holes);
    glUniform4fv(glGetUniformLocation(holes, "color"), 1, B);
    draw_rect(holes, 8, 8, 56, 60, 0.6f);
    for (int x = 8; x < 56; x++)
        if (x % 4) put(&t, x, 8, x + 1, 60, B);
    rect(&t, 16, 12, 32, 64, 0.5f, clear_red); // over the holes
    rect(&t, 40, 0, 44, 64, 0.65f, clear_green); // behind the draw with holes, if there is depth
    if (depth)
        for (int x = 40; x < 44; x++)
            if (x % 4) put(&t, x, 8, x + 1, 60, B);
    if (t.f->type != GL_FLOAT) { // color masks have their own checks
        glColorMask(1, 0, 1, 0);
        flat(A, 20, 0, 28, 30, 0.4f);
        glColorMask(1, 1, 1, 1);
        for (int y = 0; y < 30; y++)
            for (int x = 20; x < 28; x++) t.want[y][x][0] = A[0], t.want[y][x][2] = A[2];
    }
    rect(&t, 24, 20, 36, 26, 0.3f, C);
    glDisable(GL_DEPTH_TEST);
    check(&t, "after draws that hide each other");
}

// Passes with clears after their start or nothing but clears, left for another framebuffer.
enum { L_PART, L_MIDDLE, L_LAST, L_ONLY, L_ONLY_PART, L_DEPTH, L_DEPTH_PART, L_COLOR_AND_DEPTH, LEAVES };
static const char *const leaves[] = {"part", "middle", "last", "only", "onlypart", "depth", "depthpart", "both"};
static void part_clear(struct target *t, int x0, int y0, int x1, int y1, const color c, GLbitfield mask, float depth) {
    glEnable(GL_SCISSOR_TEST);
    glScissor(x0, y0, x1 - x0, y1 - y0);
    if (c) glClearColor(c[0], c[1], c[2], c[3]);
    glClearDepthf(depth);
    glClear(mask);
    glDisable(GL_SCISSOR_TEST);
    if (c) put(t, x0, y0, x1, y1, c);
}
static void leave(int arg) {
    static struct target t, other;
    int how = arg % LEAVES, two = arg / LEAVES;
    if (!make(&t, RGBA8, depth_buffer()) || !make(&other, RGBA8, 0)) return;
    static struct target second;
    if (two) { // the pass draws two images with the same picture
        second.f = t.f, second.tex = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT1, GL_TEXTURE_2D, second.tex, 0);
        glDrawBuffers(2, (const GLenum[]){GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1});
    }
    GLuint p = program(RECT_VS, two ? "#version 300 es\nprecision highp float;\nuniform vec4 color;\nlayout(location = 0) out vec4 o;\n"
                                      "layout(location = 1) out vec4 q;\nvoid main() { o = color; q = color; }\n"
                                    : PLAIN_FS);
    GLint at = glGetUniformLocation(p, "color");
#define SHAPE(x0, y0, x1, y1, z, c) glUseProgram(p), glUniform4fv(at, 1, c), draw_rect(p, x0, y0, x1, y1, z), put(&t, x0, y0, x1, y1, c)
    glEnable(GL_DEPTH_TEST);
    clear(&t, D, 1);
    for (int n = 0; n < 9; n++) {
        const float *a = palette[n % 4], *b = palette[(n + 1) % 4], *c = palette[(n + 2) % 4];
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        if (how != L_ONLY_PART) clear(&t, a, 1);
        if (how == L_PART) part_clear(&t, 8, 8, 40, 40, b, GL_COLOR_BUFFER_BIT, 1);
        if (how == L_ONLY_PART) part_clear(&t, 4 * n, 8, 4 * n + 20, 40, b, GL_COLOR_BUFFER_BIT, 1);
        if (how != L_ONLY && how != L_ONLY_PART) SHAPE(20, 20, 50, 60, -0.5f, c);
        if (how == L_MIDDLE || how == L_LAST) part_clear(&t, 30, 10, 60, 30, b, GL_COLOR_BUFFER_BIT, 1);
        if (how == L_DEPTH) glClear(GL_DEPTH_BUFFER_BIT);
        if (how == L_DEPTH_PART) part_clear(0, 0, 0, W, 40, 0, GL_DEPTH_BUFFER_BIT, 1);
        if (how == L_COLOR_AND_DEPTH) clear(&t, b, 1);
        if (how >= L_DEPTH || how == L_MIDDLE) {
            SHAPE(40, 24, 56, 64, 0.5f, a); // behind the first one, where its depth is left
            if (how == L_MIDDLE) put(&t, 40, 24, 50, 30, b), put(&t, 40, 30, 50, 60, c);
            if (how == L_DEPTH_PART) put(&t, 40, 40, 50, 60, c);
        }
        rect(&other, 0, 0, W, H, 0, b); // leaves the framebuffer
        if (n % 3 == 2) {
            glDisable(GL_DEPTH_TEST);
            memcpy(second.want, t.want, sizeof t.want);
            check(&t, "after leaving the framebuffer");
            if (two) check(&second, "the second image after leaving the framebuffer");
            check(&other, "the next framebuffer");
            glEnable(GL_DEPTH_TEST);
        }
    }
    glDisable(GL_DEPTH_TEST);
}

// A draw that may discard stores its depth, even where an opaque draw without
// a depth test covers it before the GPU has got to it.
static void hidden_depth(int stencil) {
    static struct target t;
    if (!make(&t, RGBA8, depth_buffer())) return;
    GLuint busy = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout vec4 o;\n"
                                   "void main() { float s = color.r; for (int i = 0; i < 64; i++) s = fract(s * 1.7 + 0.1);\n"
                                   "  if (int(gl_FragCoord.x) % 4 == 0 || s > 2.0) discard; o = color; }\n");
    for (int round = 0; round < 8 && !failures; round++) {
        const float *c = palette[round % 3];
        clear(&t, D, 1);
        glEnable(GL_DEPTH_TEST);
        if (stencil) {
            glEnable(GL_STENCIL_TEST);
            glStencilFunc(GL_ALWAYS, 1, 255);
            glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
        }
        glUseProgram(busy);
        glUniform4fv(glGetUniformLocation(busy, "color"), 1, D);
        // The last one is the closest. The others keep the GPU busy.
        for (int i = 0; i <= 12; i++) draw_rect(busy, 0, 0, W, H, i < 12 ? 0.95f : 0.2f);
        glDisable(GL_DEPTH_TEST);
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
        rect(&t, 0, 0, W, H, 0, c); // opaque, over everything
        glEnable(GL_DEPTH_TEST);
        if (stencil) glStencilFunc(GL_EQUAL, 0, 255), glDepthFunc(GL_ALWAYS);
        flat(palette[round % 3 + 1], 0, 0, W, H, 0.5f); // only seen through the holes
        for (int x = 0; x < W; x += 4) put(&t, x, 0, x + 1, H, palette[round % 3 + 1]);
        glDepthFunc(GL_LEQUAL);
        glDisable(GL_DEPTH_TEST);
        glDisable(GL_STENCIL_TEST);
        check(&t, stencil ? "behind the stencil of covered draws" : "behind the depth of covered draws");
    }
}

static void stored(int i) { // glTexStorage2D
    static struct target t;
    t.f = &formats[i];
    glGenTextures(1, &t.tex);
    glBindTexture(GL_TEXTURE_2D, t.tex);
    glTexStorage2D(GL_TEXTURE_2D, 1, t.f->internal, W, H);
    no_error("glTexStorage2D");
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    upload(&t, 0, 0, W, H, A);
    upload(&t, 9, 8, 50, 30, B);
    check(&t, "after two uploads");
}

static void two_targets(int i) { // the same format twice in one framebuffer
    static struct target t[2];
    if (!make(&t[0], i, 0) || !make(&t[1], i, 0)) return;
    const GLenum both[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nlayout(location = 0) out vec4 a;\n"
                                "layout(location = 1) out vec4 b;\n"
                                "void main() { a = vec4(0.8, 0.2, 0.6, 1.0); b = vec4(0.4, 0.8, 0.2, 1.0); }\n");
    glBindFramebuffer(GL_FRAMEBUFFER, t[0].fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, both[1], GL_TEXTURE_2D, t[1].tex, 0);
    glDrawBuffers(2, both);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
        return fail("two targets are not complete together");
    clear(&t[0], A, -1);
    put(&t[1], 0, 0, W, H, A);
    draw_rect(p, 10, 10, 50, 40, 0);
    put(&t[0], 10, 10, 50, 40, B);
    put(&t[1], 10, 10, 50, 40, C);
    check(&t[0], "in the first target");
    check(&t[1], "in the second target");
}

// --------------------------------------------------------------- cube maps

static struct target sides[6];

static GLuint cube(int format, int levels) { // levels: 0 defines the images one by one
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    const struct format *f = &formats[format];
    if (levels) glTexStorage2D(GL_TEXTURE_CUBE_MAP, levels, f->internal, W, H);
    for (int i = 0; i < 6; i++) {
        sides[i].f = f;
        sides[i].tex = tex;
        sides[i].image = GL_TEXTURE_CUBE_MAP_POSITIVE_X + i;
        if (!levels) glTexImage2D(sides[i].image, 0, f->internal, W, H, 0, f->format, f->type, 0);
    }
    no_error("creating the cube map");
    return tex;
}

static void check_sides(const char *when) {
    static GLuint p;
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp samplerCube t;\nuniform int side;\n"
                             "out vec4 o;\nvoid main() {\n  vec2 c = gl_FragCoord.xy / 32.0 - 1.0;\n  vec3 d;\n"
                             "  if (side == 0) d = vec3(1.0, -c.y, -c.x);\n  else if (side == 1) d = vec3(-1.0, -c.y, c.x);\n"
                             "  else if (side == 2) d = vec3(c.x, 1.0, c.y);\n  else if (side == 3) d = vec3(c.x, -1.0, -c.y);\n"
                             "  else if (side == 4) d = vec3(c.x, -c.y, 1.0);\n  else d = vec3(-c.x, -c.y, -1.0);\n"
                             "  o = texture(t, d);\n}\n");
    for (int i = 0; i < 6; i++) {
        char what[80];
        snprintf(what, sizeof what, "%s, side %d", when, i);
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "side"), i);
        look(&sides[i], p, 0, what);
    }
}

static void paint_sides(void) { // different on every side, and not symmetric
    for (int i = 0; i < 6; i++) {
        upload(&sides[i], 0, 0, W, H, palette[i % 4]);
        upload(&sides[i], 4 + 8 * i, 3, 12 + 8 * i, 20, palette[(i + 1) % 4]);
        upload(&sides[i], 2, 40, 10 + 4 * i, 60, palette[(i + 2) % 4]);
    }
}

static void cube_upload(int i) {
    static struct target flat;
    if (!make(&flat, RGBA8, 0)) return;
    upload(&flat, 0, 0, W, H, D);
    cube(i, 0);
    glBindTexture(GL_TEXTURE_2D, flat.tex); // must not change
    paint_sides();
    check_sides("after uploads");
    glBindTexture(GL_TEXTURE_2D, flat.tex);
    upload(&sides[3], 20, 20, 50, 50, B);
    check_sides("after another upload");
    check(&flat, "in the 2D texture");
}

static void cube_storage(int i) {
    cube(i, 7);
    paint_sides();
    check_sides("after uploads into storage");
    glBindTexture(GL_TEXTURE_CUBE_MAP, sides[0].tex);
    if (formats[i].renders == 1) glGenerateMipmap(GL_TEXTURE_CUBE_MAP);
    no_error("glGenerateMipmap");
    check_sides("after glGenerateMipmap");
}

static void cube_render(int i) {
    if (formats[i].renders != 1) skip("not always renderable");
    cube(i, 0);
    for (int k = 0; k < 6; k++) {
        glGenFramebuffers(1, &sides[k].fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, sides[k].fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, sides[k].image, sides[k].tex, 0);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE)
            return fail("side %d cannot be rendered to", k);
        clear(&sides[k], palette[k % 4], -1);
        rect(&sides[k], 4 + 8 * k, 3, 12 + 8 * k, 20, 0, palette[(k + 1) % 4]);
    }
    check_sides("after rendering");
    rect(&sides[2], 30, 30, 50, 60, 0, B);
    clear(&sides[5], C, -1);
    check_sides("after rendering again");
}

static void cube_copy(int i) {
    static struct target from;
    if (formats[i].renders != 1) skip("not a fixed-point format");
    if (!make(&from, formats[i].srgb ? SRGB : RGBA8, 0)) return;
    clear(&from, A, -1);
    rect(&from, 10, 10, 30, 30, 0, B);
    cube(i, 0);
    paint_sides();
    glBindFramebuffer(GL_FRAMEBUFFER, from.fbo);
    glBindTexture(GL_TEXTURE_CUBE_MAP, sides[4].tex);
    glCopyTexSubImage2D(sides[4].image, 0, 7, 9, 4, 2, 40, 45);
    no_error("glCopyTexSubImage2D");
    copied(&sides[4], 7, 9, &from, 4, 2, 40, 45);
    check_sides("after a copy");
}

static void cube_blocks(int part) { // ETC2 blocks of one color each
    static const struct format etc = {"etc2", GL_COMPRESSED_RGB8_ETC2, 0, 0, 3, 3, 0, 0};
    static unsigned char data[16 * 16 * 8];
    cube(RGBA8, 0);
    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    for (int k = 0; k < 6; k++) {
        sides[k].f = &etc;
        sides[k].tex = tex;
        for (int y = 0; y < 16; y++)
            for (int x = 0; x < 16; x++) {
                const float *c = palette[(k + (x > k) + 2 * (y > 7)) % 4];
                unsigned char *b = data + 8 * (16 * y + x);
                memset(b, 0, 8);
                for (int j = 0; j < 3; j++) b[j] = lroundf(c[j] * 15) * 17;
                put(&sides[k], 4 * x, 4 * y, 4 * x + 4, 4 * y + 4, c);
            }
        glCompressedTexImage2D(sides[k].image, 0, etc.internal, W, H, 0, sizeof data, data);
    }
    no_error("glCompressedTexImage2D");
    if (part) {
        for (int n = 0; n < 4 * 2; n++)
            for (int j = 0; j < 8; j++) data[8 * n + j] = j < 3 ? lroundf(D[j] * 15) * 17 : 0;
        glCompressedTexSubImage2D(sides[1].image, 0, 8, 4, 16, 8, etc.internal, 64, data);
        no_error("glCompressedTexSubImage2D");
        put(&sides[1], 8, 4, 24, 12, D);
    }
    check_sides("compressed");
}

static void cube_level(int level) { // each mip level of a cube map
    GLuint tex = cube(RGBA8, 7);
    static struct target t;
    glBindTexture(GL_TEXTURE_CUBE_MAP, tex);
    glTexParameteri(GL_TEXTURE_CUBE_MAP, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    for (int l = 0; l < 7; l++) {
        static unsigned char data[W * H * 4];
        for (int k = 0; k < W * H * 4; k++) data[k] = lroundf(palette[l % 4][k % 4] * 255);
        for (int k = 0; k < 6; k++)
            glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + k, l, 0, 0, W >> l, H >> l, GL_RGBA, GL_UNSIGNED_BYTE, data);
    }
    no_error("filling the levels");
    char fs[400];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform highp samplerCube t;\nout vec4 o;\n"
             "void main() { o = textureLod(t, vec3(1.0, gl_FragCoord.xy / 64.0 - 0.5), %d.0); }\n", level);
    t.f = &formats[RGBA8];
    t.tex = tex;
    t.image = GL_TEXTURE_CUBE_MAP_POSITIVE_X;
    put(&t, 0, 0, W, H, palette[level % 4]);
    look(&t, program(RECT_VS, fs), 0, "at this level");
}

// ------------------------------------------- textures with several images

// The sides of a cube, the layers of an array or the slices of a volume, with
// all of their levels. Every texel has a color of its own.
// A flat texture has one image, for lookups that need some texture.
enum { I_CUBE, I_ARRAY, I_VOLUME, I_KINDS, I_FLAT = I_KINDS };
static const char *const image_kinds[] = {"cube", "array", "volume", "flat"};
struct images {
    int kind, w, h, n, levels;
    GLuint tex;
};
static GLenum images_target(const struct images *t) {
    static const GLenum targets[] = {GL_TEXTURE_CUBE_MAP, GL_TEXTURE_2D_ARRAY, GL_TEXTURE_3D, GL_TEXTURE_2D};
    return targets[t->kind];
}
static int at_level(int n, int level) { return n >> level ? n >> level : 1; }
static int images_in(const struct images *t, int level) { return t->kind == I_VOLUME ? at_level(t->n, level) : t->n; }
static void texel_of(int image, int level, int x, int y, unsigned char c[4]) {
    uint32_t v = (image * 7919u + level * 104729u + y * 1299709u + x * 15485863u + 12345u) * 2654435761u;
    for (int i = 0; i < 4; i++) c[i] = v >> (8 * i);
}

static void images_new(struct images *t, int kind, int w, int h, int n, GLenum min, GLenum mag) {
    int size = w > h ? w : h;
    if (kind == I_VOLUME && n > size) size = n;
    *t = (struct images){.kind = kind, .w = w, .h = h, .n = n};
    while (size >> t->levels) t->levels++;
    GLenum target = images_target(t);
    glGenTextures(1, &t->tex);
    glBindTexture(target, t->tex);
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, min);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, mag);
    glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(target, GL_TEXTURE_WRAP_R, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
}
static void images_storage(const struct images *t, GLenum internal) {
    if (t->kind == I_CUBE || t->kind == I_FLAT) glTexStorage2D(images_target(t), t->levels, internal, t->w, t->h);
    else glTexStorage3D(images_target(t), t->levels, internal, t->w, t->h, t->n);
    no_error("allocating the images");
}
static unsigned char *image_texels(const struct images *t, int image, int level) {
    int w = at_level(t->w, level), h = at_level(t->h, level);
    unsigned char *data = malloc(4 * w * h);
    for (int i = 0; i < w * h; i++) texel_of(image, level, i % w, i / w, data + 4 * i);
    return data;
}
// Fill all images of a level at once, and define it if there is no storage.
static void images_level(const struct images *t, int level, int define) {
    int w = at_level(t->w, level), h = at_level(t->h, level), n = images_in(t, level);
    unsigned char *all = malloc(4 * w * h * n);
    for (int i = 0; i < n; i++) {
        unsigned char *data = image_texels(t, i, level);
        memcpy(all + 4 * w * h * i, data, 4 * w * h);
        free(data);
    }
    glBindTexture(images_target(t), t->tex);
    for (int i = 0; t->kind == I_CUBE && i < 6; i++) {
        GLenum side = GL_TEXTURE_CUBE_MAP_POSITIVE_X + i;
        const void *data = all + 4 * w * h * i;
        if (define) glTexImage2D(side, level, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, data);
        else glTexSubImage2D(side, level, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data);
    }
    if (t->kind == I_FLAT) glTexSubImage2D(GL_TEXTURE_2D, level, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, all);
    else if (t->kind != I_CUBE && define)
        glTexImage3D(images_target(t), level, GL_RGBA8, w, h, n, 0, GL_RGBA, GL_UNSIGNED_BYTE, all);
    else if (t->kind != I_CUBE)
        glTexSubImage3D(images_target(t), level, 0, 0, 0, w, h, n, GL_RGBA, GL_UNSIGNED_BYTE, all);
    free(all);
    no_error("filling a level");
}

// Lookups with a position and a level of their own, one for each pixel.
static float asked[H * W][4];
static unsigned char answers[H * W][4];
static int questions;
static const char *asked_for = "o = textureLod(t, p.xyz, p.w);"; // how the shader does them
static const char *sampler_of(int kind, int shadow) {
    static const char *const names[] = {"samplerCube", "sampler2DArray", "sampler3D", "sampler2D",
                                        "samplerCubeShadow", "sampler2DArrayShadow", 0, "sampler2DShadow"};
    return names[kind + 4 * shadow];
}
static int compares; // the sampler has depths
static unsigned char got_for[H * W][4]; // what the shader found
static void ask_all(const struct images *t, const char *when) {
    static GLuint programs[I_KINDS + 1], at;
    static struct target out;
    int kind = t->kind;
    if (!programs[kind]) {
        char fs[900], vs[900];
        // The functions of a later version need it in both shaders.
        int version = strstr(asked_for, "Gather") ? 310 : 300;
        snprintf(vs, sizeof vs, "#version %d es%s", version, strchr(RECT_VS, '\n'));
        snprintf(fs, sizeof fs, "#version %d es\nprecision highp float;\nuniform highp sampler2D at;\nuniform highp %s t;\n"
                 "out vec4 o;\nvoid main() { vec4 p = texelFetch(at, ivec2(gl_FragCoord.xy), 0); %s }\n",
                 version, sampler_of(t->kind, compares), asked_for);
        programs[kind] = program(vs, fs);
        glUseProgram(programs[kind]);
        glUniform1i(glGetUniformLocation(programs[kind], "at"), 1);
    }
    glActiveTexture(GL_TEXTURE1);
    if (!at) at = texture(GL_RGBA32F, GL_RGBA, GL_FLOAT);
    glBindTexture(GL_TEXTURE_2D, at);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_FLOAT, asked);
    glActiveTexture(GL_TEXTURE0);
    if (!out.tex && !make(&out, RGBA8, 0)) return;
    glBindTexture(images_target(t), t->tex);
    clear(&out, A, -1);
    draw_rect(programs[kind], 0, 0, W, H, 0);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got_for);
    no_error(when);
}
static void answer(const struct images *t, int tol, const char *when) {
    if (!questions) return;
    ask_all(t, when);
    int wrong = 0, first = 0;
    for (int i = 0; i < questions; i++) {
        int bad = 0;
        for (int k = 0; k < 4; k++) bad |= abs(got_for[i][k] - answers[i][k]) > tol;
        if (bad && !wrong++) first = i;
    }
    unsigned char *g = got_for[first], *w = answers[first];
    float *p = asked[first];
    if (wrong)
        fail("%s: %d of %d lookups wrong, first at %g %g %g %g: %d %d %d %d instead of %d %d %d %d", when, wrong, questions,
             p[0], p[1], p[2], p[3], g[0], g[1], g[2], g[3], w[0], w[1], w[2], w[3]);
    questions = 0;
}
// `x` and `y` count texels of the level, and `z` images: centers are at a half.
static void place(const struct images *t, float level, float w, float h, float n, float x, float y, float z, float p[4]) {
    float s = x / w, u = y / h, a = 2 * s - 1, b = 2 * u - 1;
    const float cube[6][3] = {{1, -b, -a}, {-1, -b, a}, {a, 1, b}, {a, -1, -b}, {a, -b, 1}, {-a, -b, -1}};
    p[0] = s;
    p[1] = u;
    p[2] = t->kind == I_VOLUME ? z / n : floorf(z);
    p[3] = level;
    if (t->kind == I_CUBE) memcpy(p, cube[(int)z], sizeof cube[0]);
}
static void ask(const struct images *t, int level, float x, float y, float z, const unsigned char want[4], int tol, const char *when) {
    place(t, level, at_level(t->w, level), at_level(t->h, level), images_in(t, level), x, y, z, asked[questions]);
    memcpy(answers[questions++], want, 4);
    if (questions == W * H) answer(t, tol, when);
}
// Every texel of the levels, or of one of the images.
static void ask_texels(const struct images *t, int from, int to, const char *when) {
    for (int l = from; l < to; l++)
        for (int i = 0; i < images_in(t, l); i++)
            for (int y = 0; y < at_level(t->h, l); y++)
                for (int x = 0; x < at_level(t->w, l); x++) {
                    unsigned char c[4];
                    texel_of(i, l, x, y, c);
                    ask(t, l, x + .5f, y + .5f, i + .5f, c, 0, when);
                }
    answer(t, 0, when);
}

enum { I_STORAGE, I_DEFINED, I_LINEAR, I_BETWEEN, I_IMPLICIT, I_MIPMAPS, I_WINDOW, I_PART, I_RENDERED, I_COPIED, I_CHAIN, I_SMALLER, I_WAYS };
static const char *const image_ways[] = {"storage", "defined", "linear", "between", "implicit", "mipmaps",
                                         "window", "part", "rendered", "copied", "chain", "smaller"};

static void mix_into(float sum[4], int image, int level, int x, int y, float weight) {
    unsigned char c[4];
    texel_of(image, level, x, y, c);
    for (int k = 0; k < 4; k++) sum[k] += c[k] * weight;
}
static void rounded(const float sum[4], unsigned char out[4]) {
    for (int k = 0; k < 4; k++) out[k] = lroundf(sum[k]);
}

// Corners between four texels, or eight of a volume.
static void ask_corners(const struct images *t) {
    for (int l = 0; l < t->levels; l++) {
        int w = at_level(t->w, l), h = at_level(t->h, l), n = images_in(t, l), deep = t->kind == I_VOLUME && n > 1;
        for (int i = 0; i < n - deep; i++)
            for (int y = 1; y < h; y++)
                for (int x = 1; x < w; x++) {
                    float sum[4] = {0};
                    unsigned char c[4];
                    for (int k = 0; k < 4 << deep; k++)
                        mix_into(sum, i + k / 4, l, x - 1 + k % 2, y - 1 + k / 2 % 2, deep ? .125f : .25f);
                    rounded(sum, c);
                    ask(t, l, x, y, deep ? i + 1 : i + .5f, c, 2, "between texels");
                }
    }
    answer(t, 2, "between texels");
}

// The nearest texels of two levels.
static void ask_between(const struct images *t) {
    for (int l = 0; l + 1 < t->levels; l++) {
        int size[2][3], n = images_in(t, l);
        for (int k = 0; k < 2; k++) {
            size[k][0] = at_level(t->w, l + k);
            size[k][1] = at_level(t->h, l + k);
            size[k][2] = images_in(t, l + k);
        }
        for (int i = 0; i < n; i++)
            for (int y = 0; y < size[0][1]; y++)
                for (int x = 0; x < size[0][0]; x++) {
                    float at[3] = {x + .5f, y + .5f, i + .5f}, sum[4] = {0};
                    int other[3], near = 0;
                    unsigned char c[4];
                    for (int k = 0; k < 3; k++) {
                        float v = at[k] * size[1][k] / size[0][k];
                        other[k] = v;
                        near |= fabsf(v - roundf(v)) < .05f;
                    }
                    if (near) continue; // to the edge of a texel
                    mix_into(sum, i, l, x, y, .5f);
                    mix_into(sum, other[2], l + 1, other[0], other[1], .5f);
                    rounded(sum, c);
                    place(t, l + .5f, size[0][0], size[0][1], n, at[0], at[1], at[2], asked[questions]);
                    memcpy(answers[questions++], c, 4);
                    if (questions == W * H) answer(t, 2, "between levels");
                }
    }
    answer(t, 2, "between levels");
}

// A square with as many pixels as a level has texels.
static void draw_level(const struct images *t, int image, int level, const char *when) {
    static GLuint programs[I_KINDS];
    static struct target out;
    static unsigned char got[H][W][4];
    int w = at_level(t->w, level), h = at_level(t->h, level), wrong = 0, fx = 0, fy = 0;
    if (!programs[t->kind]) {
        char fs[700];
        snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform highp %s t;\nin vec2 c;\nout vec4 o;\n"
                 "uniform int image;\nuniform float z;\nvoid main() {\n  vec2 e = 2.0 * c - 1.0;\n  vec3 d = vec3(c, z);\n%s"
                 "  o = texture(t, d);\n}\n", sampler_of(t->kind, 0), t->kind != I_CUBE ? "" :
                 "  if (image == 0) d = vec3(1.0, -e.y, -e.x);\n  else if (image == 1) d = vec3(-1.0, -e.y, e.x);\n"
                 "  else if (image == 2) d = vec3(e.x, 1.0, e.y);\n  else if (image == 3) d = vec3(e.x, -1.0, -e.y);\n"
                 "  else if (image == 4) d = vec3(e.x, -e.y, 1.0);\n  else d = vec3(-e.x, -e.y, -1.0);\n");
        programs[t->kind] = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nout vec2 c;\n"
                                    "void main() { c = p; gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n", fs);
    }
    if (!out.tex && !make(&out, RGBA8, 0)) return;
    GLuint p = programs[t->kind];
    clear(&out, A, -1);
    glBindTexture(images_target(t), t->tex);
    glUseProgram(p);
    if (t->kind == I_CUBE) glUniform1i(glGetUniformLocation(p, "image"), image);
    glUniform4f(glGetUniformLocation(p, "rect"), -1, -1, w * 2.f / W - 1, h * 2.f / H - 1);
    glUniform1f(glGetUniformLocation(p, "z"), t->kind == I_VOLUME ? (image + .5f) / images_in(t, level) : image);
    glBindVertexArray(unit_square());
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            unsigned char c[4];
            texel_of(image, level, x, y, c);
            if (memcmp(c, got[y][x], 4) && !wrong++) fx = x, fy = y;
        }
    unsigned char *g = got[fy][fx], c[4];
    texel_of(image, level, fx, fy, c);
    if (wrong)
        fail("%s, image %d level %d: %d pixels wrong, first at %d,%d: %d %d %d %d instead of %d %d %d %d", when, image, level,
             wrong, fx, fy, g[0], g[1], g[2], g[3], c[0], c[1], c[2], c[3]);
}

// Averages of the first level in the others.
static void ask_mipmaps(const struct images *t) {
    static float c[16][32][32][4];
    for (int i = 0; i < t->n; i++)
        for (int y = 0; y < t->h; y++)
            for (int x = 0; x < t->w; x++) {
                memset(c[i][y][x], 0, sizeof(color));
                mix_into(c[i][y][x], i, 0, x, y, 1);
            }
    for (int l = 1; l < t->levels; l++) {
        int n = images_in(t, l), w = at_level(t->w, l), h = at_level(t->h, l);
        int halves[3] = {at_level(t->w, l - 1) / w, at_level(t->h, l - 1) / h, images_in(t, l - 1) / n};
        for (int i = 0; i < n; i++)
            for (int y = 0; y < h; y++)
                for (int x = 0; x < w; x++) {
                    float sum[4] = {0};
                    int all = halves[0] * halves[1] * halves[2];
                    unsigned char want[4];
                    for (int k = 0; k < all; k++) {
                        int dx = k % halves[0], dy = k / halves[0] % halves[1], dz = k / halves[0] / halves[1];
                        for (int j = 0; j < 4; j++) sum[j] += c[i * halves[2] + dz][y * halves[1] + dy][x * halves[0] + dx][j] / all;
                    }
                    memcpy(c[i][y][x], sum, sizeof sum);
                    rounded(sum, want);
                    ask(t, l, x + .5f, y + .5f, i + .5f, want, 4, "in the mipmaps");
                }
    }
    answer(t, 4, "in the mipmaps");
}

// A pass that draws the texels of one level of one image.
static void draw_image(const struct images *t, int image, int level, GLuint fbo) {
    static GLuint p, from;
    int w = at_level(t->w, level), h = at_level(t->h, level);
    unsigned char *data = image_texels(t, image, level);
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                             "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
    if (!from) from = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    glBindTexture(GL_TEXTURE_2D, from);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data);
    free(data);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, w, h);
    draw_rect(p, 0, 0, W, H, 0);
}
static void attach_image(const struct images *t, int image, int level) {
    if (t->kind == I_CUBE)
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + image, t->tex, level);
    else glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t->tex, level, image);
    no_error("attaching an image");
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) fail("image %d level %d: framebuffer status 0x%x", image, level, status);
}

static void images(int arg) {
    int kind = arg / I_WAYS, way = arg % I_WAYS, even = way == I_IMPLICIT || way == I_MIPMAPS || way == I_CHAIN;
    static const int sizes[2][I_KINDS][3] = {{{32, 32, 6}, {37, 19, 5}, {13, 22, 9}}, {{32, 32, 6}, {32, 16, 5}, {16, 32, 8}}};
    static const GLenum filters[I_WAYS][2] = {[I_LINEAR] = {GL_LINEAR_MIPMAP_NEAREST, GL_LINEAR}, [I_BETWEEN] = {GL_NEAREST_MIPMAP_LINEAR}};
    const int *size = sizes[even][kind];
    GLenum min = filters[way][0] ? filters[way][0] : GL_NEAREST_MIPMAP_NEAREST, mag = filters[way][1] ? filters[way][1] : GL_NEAREST;
    struct images t;
    GLuint fbo;
    images_new(&t, kind, size[0], size[1], size[2], min, mag);
    GLenum target = images_target(&t);
    if (way != I_DEFINED && way != I_SMALLER) images_storage(&t, GL_RGBA8);
    // From the smallest level, so that the texture is complete only at the end.
    for (int l = t.levels; l-- > (way == I_MIPMAPS ? t.levels - 1 : 0);)
        if (way == I_DEFINED || (way != I_RENDERED && way != I_COPIED && way != I_CHAIN && way != I_SMALLER && way != I_MIPMAPS))
            images_level(&t, l, way == I_DEFINED);
    glGenFramebuffers(1, &fbo);
    switch (way) {
    case I_LINEAR: return ask_corners(&t);
    case I_BETWEEN: return ask_between(&t);
    case I_IMPLICIT:
        for (int l = 0; l < t.levels; l++)
            for (int i = 0; i < images_in(&t, l); i++) draw_level(&t, i, l, "with the level that fits");
        return;
    case I_MIPMAPS:
        images_level(&t, 0, 0);
        glGenerateMipmap(target);
        no_error("glGenerateMipmap");
        ask_texels(&t, 0, 1, "in the first level");
        return ask_mipmaps(&t);
    case I_WINDOW: // some of the levels
        glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 1);
        glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, 2);
        for (int l = 1; l < 5 && l < t.levels; l++) {
            int seen = l < 2 ? l : 2;
            for (int i = 0; i < images_in(&t, seen); i++) {
                unsigned char c[4];
                texel_of(i, seen, 1, 1, c);
                place(&t, l - 1, at_level(t.w, seen), at_level(t.h, seen), images_in(&t, seen), 1.5f, 1.5f, i + .5f, asked[questions]);
                memcpy(answers[questions++], c, 4);
            }
        }
        return answer(&t, 0, "in a window of levels");
    case I_PART: { // changes between two draws, of which the first one sees nothing
        static struct target out;
        static unsigned char got[H * W * 4];
        ask_texels(&t, 0, t.levels, "before the change");
        GLuint p = program(RECT_VS, kind == I_CUBE ?
                           "#version 300 es\nprecision highp float;\nuniform highp samplerCube t;\nout vec4 o;\n"
                           "void main() { o = textureLod(t, vec3(0.1, -1.0, 0.1), 1.0); }\n" : kind == I_ARRAY ?
                           "#version 300 es\nprecision highp float;\nuniform highp sampler2DArray t;\nout vec4 o;\n"
                           "void main() { o = textureLod(t, vec3(0.5, 0.5, 3.0), 1.0); }\n" :
                           "#version 300 es\nprecision highp float;\nuniform highp sampler3D t;\nout vec4 o;\n"
                           "void main() { o = textureLod(t, vec3(0.5, 0.5, 0.9), 1.0); }\n");
        int w = at_level(t.w, 1), h = at_level(t.h, 1), wrong = 0;
        unsigned char *data[3];
        if (!make(&out, RGBA8, 0)) return;
        for (int k = 0; k < 3; k++) {
            data[k] = malloc(4 * w * h);
            for (int i = 0; i < 4 * w * h; i++) data[k][i] = 60 * k + 40 + 10 * (i % 4);
            glBindTexture(target, t.tex);
            if (kind == I_CUBE) glTexSubImage2D(GL_TEXTURE_CUBE_MAP_NEGATIVE_Y, 1, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, data[k]);
            else glTexSubImage3D(target, 1, 0, 0, 3, w, h, 1, GL_RGBA, GL_UNSIGNED_BYTE, data[k]);
            draw_rect(p, k * 20, 0, k * 20 + 20, H, 0);
        }
        glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
        no_error("changes between draws");
        for (int i = 0; i < 60 * 4; i++) wrong += got[i] != data[i / 80][i % 4];
        if (wrong) fail("%d values of the draws are wrong, for instance %d instead of %d", wrong, got[0], data[0][0]);
        // The other images are as they were.
        for (int i = 0; i < images_in(&t, 1); i++) {
            unsigned char c[4];
            texel_of(i, 1, 2, 2, c);
            ask(&t, 1, 2.5f, 2.5f, i + .5f, i == 3 ? data[2] : c, 0, "after the change");
        }
        answer(&t, 0, "after the change");
        return ask_texels(&t, 0, 1, "in the first level after the change");
    }
    case I_RENDERED:
    case I_COPIED:
        for (int round = 0; round < 2; round++) {
            for (int l = 0; l < t.levels; l++)
                for (int i = round ? 1 : 0; i < images_in(&t, l); i += 1 + round) {
                    int w = at_level(t.w, l), h = at_level(t.h, l), part = w / 3;
                    if (way == I_RENDERED) {
                        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
                        attach_image(&t, i, l);
                        draw_image(&t, i, l, fbo);
                        continue;
                    }
                    static struct target from;
                    if (!from.tex && !make(&from, RGBA8, 0)) return;
                    draw_image(&t, i, l, from.fbo);
                    glBindTexture(target, t.tex);
                    // In two parts.
                    for (int k = 0; k < 2; k++) {
                        int x = k ? part : 0, n = k ? w - part : part;
                        if (kind == I_CUBE) glCopyTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, l, x, 0, x, 0, n, h);
                        else glCopyTexSubImage3D(target, l, x, 0, i, x, 0, n, h);
                    }
                    no_error("copying into an image");
                }
            ask_texels(&t, 0, t.levels, round ? "after passes once more" : "after passes");
        }
        return;
    case I_CHAIN: { // each level from the one before it, in the same texture
        GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nout vec2 c;\n"
                           "void main() { c = p; gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n",
                           kind == I_CUBE ?
                           "#version 300 es\nprecision highp float;\nuniform highp samplerCube t;\nuniform float z;\nin vec2 c;\nout vec4 o;\n"
                           "void main() { o = texture(t, vec3(2.0 * c.x - 1.0, 1.0, 2.0 * c.y - 1.0)) + 0.1; }\n" : kind == I_ARRAY ?
                           "#version 300 es\nprecision highp float;\nuniform highp sampler2DArray t;\nuniform float z;\nin vec2 c;\nout vec4 o;\n"
                           "void main() { o = texture(t, vec3(c, z)) + 0.1; }\n" :
                           "#version 300 es\nprecision highp float;\nuniform highp sampler3D t;\nuniform float z;\nin vec2 c;\nout vec4 o;\n"
                           "void main() { o = texture(t, vec3(c, z)) + 0.1; }\n");
        int image = kind == I_VOLUME ? 0 : 2;
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        for (int l = 0; l < t.levels; l++) {
            attach_image(&t, image, l);
            glViewport(0, 0, at_level(t.w, l), at_level(t.h, l));
            glClearColor(.1f, .2f, .3f, .4f);
            glClear(GL_COLOR_BUFFER_BIT);
            if (!l) continue;
            glBindTexture(target, t.tex);
            glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, l - 1);
            glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, l - 1);
            draw_rect(p, 0, 0, W, H, kind == I_VOLUME ? .5f / images_in(&t, l - 1) : image);
        }
        glBindTexture(target, t.tex);
        glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, 1000);
        no_error("a chain of levels");
        for (int l = 0; l < t.levels; l++) {
            unsigned char c[4];
            for (int k = 0; k < 4; k++) c[k] = lroundf((.1f * (k + 1) + .1f * l) * 255);
            ask(&t, l, .5f, .5f, image + .5f, c, l + 1, "in the chain");
        }
        return answer(&t, 6, "in the chain");
    }
    case I_SMALLER: // the program defines all levels again, with another size and fewer images
        for (int round = 0; round < 3; round++) {
            for (int l = 0; l < t.levels; l++) images_level(&t, l, 1);
            ask_texels(&t, 0, t.levels, round ? "with another size" : "with the first size");
            struct images next;
            images_new(&next, kind, round ? 16 : 8, round ? 16 : 8, kind == I_CUBE ? 6 : round ? 7 : 2, min, mag);
            glDeleteTextures(1, &next.tex);
            next.tex = t.tex;
            glBindTexture(target, t.tex);
            for (int l = next.levels; l < t.levels; l++) {
                if (kind == I_CUBE)
                    for (int i = 0; i < 6; i++) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, l, GL_RGBA8, 0, 0, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
                else glTexImage3D(target, l, GL_RGBA8, 0, 0, 0, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
            }
            t = next;
        }
        return;
    default: return ask_texels(&t, 0, t.levels, "as uploaded");
    }
}

static void image_format(int arg) { // one color for each image and level
    const struct format *f = &formats[arg / I_KINDS];
    struct images t;
    images_new(&t, arg % I_KINDS, 16, 16, arg % I_KINDS == I_CUBE ? 6 : 4, GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST);
    images_storage(&t, f->internal);
    for (int l = 0; l < t.levels; l++) {
        int n = at_level(16, l);
        for (int i = 0; i < images_in(&t, l); i++) {
            void *data = texels(f, n * n, palette[(i + l) % 4]);
            if (t.kind == I_CUBE) glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, l, 0, 0, n, n, f->format, f->type, data);
            else glTexSubImage3D(images_target(&t), l, 0, 0, i, n, n, 1, f->format, f->type, data);
            free(data);
        }
    }
    no_error("filling the levels");
    for (int l = 0; l < t.levels; l++)
        for (int i = 0; i < images_in(&t, l); i++)
            for (int k = 0; k < at_level(16, l); k++) {
                unsigned char c[4];
                for (int j = 0; j < 4; j++) c[j] = j < f->parts ? lroundf(palette[(i + l) % 4][j] * 255) : j == 3 ? 255 : 0;
                ask(&t, l, k + .5f, k + .5f, i + .5f, c, f->tol, "as uploaded");
            }
    answer(&t, f->tol, "as uploaded");
}

static void image_blocks(int arg) { // ETC2 blocks of one color each; 2: defined, 4: changed in part
    int kind = arg % 2, define = arg & 2, part = arg & 4;
    struct images t;
    images_new(&t, kind, 24, kind ? 20 : 24, kind ? 7 : 6, GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST);
    GLenum target = images_target(&t);
    if (!define) images_storage(&t, GL_COMPRESSED_RGBA8_ETC2_EAC);
    for (int l = 0; l < t.levels; l++) {
        int w = at_level(t.w, l), h = at_level(t.h, l), bw = (w + 3) / 4, bh = (h + 3) / 4, bytes = 16 * bw * bh;
        unsigned char *all = calloc(t.n, bytes);
        for (int i = 0; i < t.n * bw * bh; i++) {
            unsigned char *b = all + 16 * i, c[4];
            texel_of(i / (bw * bh), l, i % bw, i / bw % bh, c);
            b[0] = c[3]; // alpha
            for (int k = 0; k < 3; k++) b[8 + k] = c[k] >> 4 << 4 | c[k] >> 4;
        }
        for (int i = 0; i < 6 && !kind; i++) {
            GLenum side = GL_TEXTURE_CUBE_MAP_POSITIVE_X + i;
            if (define) glCompressedTexImage2D(side, l, GL_COMPRESSED_RGBA8_ETC2_EAC, w, h, 0, bytes, all + i * bytes);
            else glCompressedTexSubImage2D(side, l, 0, 0, w, h, GL_COMPRESSED_RGBA8_ETC2_EAC, bytes, all + i * bytes);
        }
        if (kind && define) glCompressedTexImage3D(target, l, GL_COMPRESSED_RGBA8_ETC2_EAC, w, h, t.n, 0, bytes * t.n, all);
        else if (kind) glCompressedTexSubImage3D(target, l, 0, 0, 0, w, h, t.n, GL_COMPRESSED_RGBA8_ETC2_EAC, bytes * t.n, all);
        free(all);
        no_error("compressed images");
    }
    unsigned char change[2 * 16] = {0};
    for (int i = 0; i < 32; i++) change[i] = i % 16 ? i % 16 >= 8 && i % 16 < 11 ? 0x33 : 0 : 200;
    for (int round = 0; round < (part ? 2 : 1); round++) {
        for (int l = 0; l < t.levels; l++)
            for (int i = 0; i < t.n; i++)
                for (int y = 0; y < at_level(t.h, l); y++)
                    for (int x = 0; x < at_level(t.w, l); x++) {
                        unsigned char c[4];
                        texel_of(i, l, x / 4, y / 4, c);
                        for (int k = 0; k < 3; k++) c[k] = c[k] >> 4 << 4 | c[k] >> 4;
                        if (round && l == 1 && x / 4 == 1 && y < 4 && (i == 3 || (i == 4 && kind))) memcpy(c, (unsigned char[]){0x33, 0x33, 0x33, 200}, 4);
                        // A block of one color still has steps of two around it.
                        ask(&t, l, x + .5f, y + .5f, i + .5f, c, 3, round ? "after a change" : "compressed");
                    }
        answer(&t, 3, round ? "after a change" : "compressed");
        glBindTexture(target, t.tex);
        if (kind) glCompressedTexSubImage3D(target, 1, 4, 0, 3, 4, 4, 2, GL_COMPRESSED_RGBA8_ETC2_EAC, 32, change);
        else glCompressedTexSubImage2D(GL_TEXTURE_CUBE_MAP_NEGATIVE_Y, 1, 4, 0, 4, 4, GL_COMPRESSED_RGBA8_ETC2_EAC, 16, change);
        for (int l = 1; l < 2 && !round; l++) no_error("changing a part");
        if (at_level(t.w, 1) != 12) fail("this check needs a level of 12 texels");
    }
}

// Never 0 or 255, so that a reference can be on both sides of it.
static int depth_of(int image, int level, int x, int y) {
    unsigned char c[4];
    texel_of(image, level, x, y, c);
    return 1 + c[0] % 254;
}
// The ways to look up besides those with a level: with steps from pixel to
// pixel, or the four texels that a filter would mix.
enum { F_PLAIN, F_STEPS, F_GATHER, F_MOVED, F_FORMS };
static const char *const lookup_forms[] = {"plain", "steps", "gather", "gather-offset"};
#define FLAT_STEPS "vec2 s = exp2(l) / vec2(textureSize(t, 0).xy); "
// A step along the position itself does not move the place on the cube.
#define CUBE_STEPS "vec3 a = abs(p.xyz), n = step(vec3(max(a.x, max(a.y, a.z))), a); float s = 2.0 * exp2(l) / float(textureSize(t, 0).x); " \
                   "vec3 x = n.yzx * s + 0.3 * p.xyz, y = n.zxy * s - 0.2 * p.xyz; "
#define GATHERS(function, where) "int k = int(p.w); vec4 r = " function "(t, " where "0), g = " function "(t, " where "1), " \
                                 "b = " function "(t, " where "2), a = " function "(t, " where "3); o = vec4(r[k], g[k], b[k], a[k]);"
#define DEPTH "float l = floor(p.w), r = p.w - l; "
static const char *const form_of[I_KINDS + 1][F_FORMS] = {
    [I_CUBE] = {0, "float l = p.w; " CUBE_STEPS "o = textureGrad(t, p.xyz, x, y);", GATHERS("textureGather", "p.xyz, ")},
    [I_ARRAY] = {0, "float l = p.w; " FLAT_STEPS "o = textureGrad(t, p.xyz, vec2(s.x, 0), vec2(0, s.y));", GATHERS("textureGather", "p.xyz, "),
                 GATHERS("textureGatherOffset", "p.xyz, ivec2(-3, 2), ")},
    // The level comes from the first two axes, or from the third.
    [I_VOLUME] = {0, "vec3 s = exp2(p.w) / vec3(textureSize(t, 0)); o = gl_FragCoord.x < 32.0 ? textureGrad(t, p.xyz, vec3(s.x, 0, 0), vec3(0, s.y, 0)) : "
                     "textureGrad(t, p.xyz, vec3(0, 0, s.z), vec3(0));"},
    [I_FLAT] = {0, "float l = p.w; " FLAT_STEPS "o = textureGrad(t, p.xy, vec2(s.x, 0), vec2(0, s.y));", GATHERS("textureGather", "p.xy, "),
                GATHERS("textureGatherOffset", "p.xy, ivec2(-3, 2), ")},
};
static const char *const shadow_form_of[I_KINDS + 1][F_FORMS] = {
    [I_CUBE] = {DEPTH "o = vec4(texture(t, vec4(p.xyz, r)));", DEPTH CUBE_STEPS "o = vec4(textureGrad(t, vec4(p.xyz, r), x, y));",
                DEPTH "o = vec4(textureGather(t, p.xyz, r)[int(l)]);"},
    [I_ARRAY] = {DEPTH "o = vec4(texture(t, vec4(p.xyz, r)));", DEPTH FLAT_STEPS "o = vec4(textureGrad(t, vec4(p.xyz, r), vec2(s.x, 0), vec2(0, s.y)));",
                 DEPTH "o = vec4(textureGather(t, p.xyz, r)[int(l)]);", DEPTH "o = vec4(textureGatherOffset(t, p.xyz, r, ivec2(-3, 2))[int(l)]);"},
    [I_FLAT] = {DEPTH "o = vec4(texture(t, vec3(p.xy, r)));", DEPTH FLAT_STEPS "o = vec4(textureGrad(t, vec3(p.xy, r), vec2(s.x, 0), vec2(0, s.y)));",
                DEPTH "o = vec4(textureGather(t, p.xy, r)[int(l)]);", DEPTH "o = vec4(textureGatherOffset(t, p.xy, r, ivec2(-3, 2))[int(l)]);"},
};
static int clamped(int v, int size) { return v < 0 ? 0 : v < size ? v : size - 1; }
// Texel `k` of those that a gather finds at the lower left corner of a texel.
static void gathered(const struct images *t, int level, int x, int y, int k, int moved, int at[2]) {
    static const int order[4][2] = {{0, 1}, {1, 1}, {1, 0}, {0, 0}};
    at[0] = clamped(x - 1 + order[k][0] + (moved ? -3 : 0), at_level(t->w, level));
    at[1] = clamped(y - 1 + order[k][1] + (moved ? 2 : 0), at_level(t->h, level));
}
static void image_lookup(int arg) {
    int kind = arg % (I_KINDS + 1), form = arg / (I_KINDS + 1);
    struct images t;
    static const int sizes[I_KINDS + 1][3] = {{32, 32, 6}, {37, 19, 5}, {13, 22, 9}, {29, 23, 1}};
    asked_for = form_of[kind][form];
    if (!asked_for) skip("there is no such function");
    images_new(&t, kind, sizes[kind][0], sizes[kind][1], sizes[kind][2], GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST);
    images_storage(&t, GL_RGBA8);
    for (int l = 0; l < t.levels; l++) images_level(&t, l, 0);
    if (form == F_STEPS) return ask_texels(&t, 0, t.levels, "with steps");
    for (int l = 0; l < t.levels; l++) {
        glBindTexture(images_target(&t), t.tex);
        glTexParameteri(images_target(&t), GL_TEXTURE_BASE_LEVEL, l);
        int w = at_level(t.w, l), h = at_level(t.h, l);
        for (int i = 0; i < t.n; i++)
            for (int n = 0; n < 4 * (w - 1) * (h - 1); n++) {
                int x = 1 + n / 4 % (w - 1), y = 1 + n / 4 / (w - 1), at[2];
                unsigned char c[4];
                gathered(&t, l, x, y, n % 4, form == F_MOVED, at);
                texel_of(i, l, at[0], at[1], c);
                place(&t, n % 4 + .5f, w, h, t.n, x, y, i + .5f, asked[questions]);
                memcpy(answers[questions++], c, 4);
                if (questions == W * H) answer(&t, 0, "gathered");
            }
        answer(&t, 0, "gathered");
    }
}

static void image_shadow(int arg) { // depths of 16 and 24 bits, and the levels one by one
    static const int kinds[] = {I_CUBE, I_ARRAY, I_FLAT};
    int kind = kinds[arg % 3], deep = arg / 3 % 2, form = arg / 6;
    struct images t;
    // Without steps the pixels beside each other say nothing about a level.
    images_new(&t, kind, 16, kind ? 8 : 16, kind == I_FLAT ? 1 : kind ? 5 : 6, form == F_STEPS ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST, GL_NEAREST);
    GLenum target = images_target(&t);
    images_storage(&t, deep ? GL_DEPTH_COMPONENT24 : GL_DEPTH_COMPONENT16);
    asked_for = shadow_form_of[kind][form];
    if (!asked_for) skip("there is no such function");
    compares = 1;
    for (int l = 0; l < t.levels; l++) {
        int w = at_level(t.w, l), h = at_level(t.h, l);
        for (int i = 0; i < t.n; i++) {
            static uint16_t z16[16 * 16];
            static uint32_t z24[16 * 16];
            for (int k = 0; k < w * h; k++) {
                z16[k] = depth_of(i, l, k % w, k / w) * 257;
                z24[k] = depth_of(i, l, k % w, k / w) * 16843009u;
            }
            const void *data = deep ? (void *)z24 : (void *)z16;
            GLenum type = deep ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
            if (kind == I_ARRAY) glTexSubImage3D(target, l, 0, 0, i, w, h, 1, GL_DEPTH_COMPONENT, type, data);
            else glTexSubImage2D(kind ? target : GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)i, l, 0, 0, w, h, GL_DEPTH_COMPONENT, type, data);
        }
    }
    no_error("filling the depths");
    glTexParameteri(target, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    for (int greater = 0; greater < 2; greater++) {
        glBindTexture(target, t.tex);
        glTexParameteri(target, GL_TEXTURE_COMPARE_FUNC, greater ? GL_GREATER : GL_LEQUAL);
        for (int l = 0; l < t.levels; l++) {
            int w = at_level(t.w, l), h = at_level(t.h, l), gathers = form >= F_GATHER, most = gathers ? (w - 1) * (h - 1) * 8 : w * h * 2;
            glBindTexture(target, t.tex);
            if (form != F_STEPS) glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, l);
            for (int i = 0; i < t.n; i++)
                for (int k = 0; k < most; k++) {
                    unsigned char want[4];
                    int n = k / 2 % 4, at[2] = {k / 2 % w, k / 2 / w}, x = at[0], y = at[1];
                    if (gathers) {
                        x = 1 + k / 8 % (w - 1), y = 1 + k / 8 / (w - 1);
                        gathered(&t, l, x, y, n, form == F_MOVED, at);
                    }
                    float ref = (depth_of(i, l, at[0], at[1]) + (k % 2 ? .4f : -.4f)) / 255; // passes with the lower one
                    float middle = gathers ? 0 : .5f, more = gathers ? n : form == F_STEPS ? l : 0;
                    memset(want, (k % 2 == 0) != greater ? 255 : 0, 4);
                    place(&t, more + ref, w, h, t.n, x + middle, y + middle, i + .5f, asked[questions]);
                    memcpy(answers[questions++], want, 4);
                    if (questions == W * H) answer(&t, 0, "compared");
                }
            answer(&t, 0, "compared");
        }
    }
}

// Filters that reach over the edges and corners of a cube.
static void cube_edges(int level) {
    struct images t;
    images_new(&t, I_CUBE, 8, 8, 6, GL_LINEAR_MIPMAP_NEAREST, GL_LINEAR);
    images_storage(&t, GL_RGBA8);
    for (int l = 0; l < t.levels; l++)
        for (int i = 0; i < 6; i++) { // one color for each side
            unsigned char data[64 * 4];
            for (int k = 0; k < 64; k++) memcpy(data + 4 * k, (unsigned char[]){i == 0 ? 240 : 0, i == 2 ? 240 : 0, i == 4 ? 240 : 0, 40 * i}, 4);
            glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, l, 0, 0, 8 >> l, 8 >> l, GL_RGBA, GL_UNSIGNED_BYTE, data);
        }
    no_error("filling the sides");
    static const struct { float d[3]; unsigned char c[4]; } edges[] = {
        {{1, 1, 0}, {120, 120, 0, 40}},  {{1, 0, 1}, {120, 0, 120, 80}},  {{0, 1, 1}, {0, 120, 120, 120}},
        {{1, -1, 0}, {120, 0, 0, 60}},   {{-1, 1, 0}, {0, 120, 0, 60}},   {{0, -1, 1}, {0, 0, 120, 140}},
        {{1, 0, -1}, {120, 0, 0, 100}},  {{-1, 0, 1}, {0, 0, 120, 100}},  {{0, 1, -1}, {0, 120, 0, 140}},
        {{1, 1, 1}, {80, 80, 80, 80}},   {{-1, -1, -1}, {0, 0, 0, 120}}, {{1, 0, 0}, {240, 0, 0, 0}},
    };
    for (unsigned i = 0; i < sizeof edges / sizeof *edges; i++) {
        memcpy(asked[questions], edges[i].d, sizeof edges[i].d);
        asked[questions][3] = level;
        memcpy(answers[questions++], edges[i].c, 4);
    }
    answer(&t, 3, "at an edge");
}

// Places beside the pictures: at the edges of a cube, where the rounding of a
// calculation decides, and those that are no numbers. A shader has to find some
// texel for each of them. There were some that the GPU never answered for.
static int by_bytes(const void *a, const void *b) { return memcmp(a, b, 4); }
static void image_anywhere(int arg) {
    static const float edges[] = {-18 / 17.f, -1, -16 / 17.f, 16 / 17.f, 1, 18 / 17.f, 0, .3f};
    static const float others[] = {NAN, INFINITY, -INFINITY, 1e38f, -1e38f, 1e-42f, -0.f, .3f};
    static unsigned char all[6 * 17 * 17][4];
    int kind = arg % (I_KINDS + 1), cube = kind == I_CUBE, texels = 0;
    const float *some = arg / (I_KINDS + 1) ? others : edges;
    struct images t;
    images_new(&t, kind, 17, cube ? 17 : 13, cube ? 6 : kind == I_FLAT ? 1 : 5, GL_NEAREST, GL_NEAREST);
    t.levels = 1;
    images_storage(&t, GL_RGBA8);
    images_level(&t, 0, 0);
    for (int i = 0; i < t.n; i++)
        for (int k = 0; k < t.w * t.h; k++) texel_of(i, 0, k % t.w, k / t.w, all[texels++]);
    qsort(all, texels, 4, by_bytes);
    asked_for = kind == I_FLAT ? "o = texture(t, p.xy);" : "o = texture(t, p.xyz);";
    srand(arg);
    for (int round = 0; round < 8; round++) {
        for (int i = 0; i < W * H; i++)
            for (int k = 0; k < 3; k++) asked[i][k] = some[rand() >> 5 & 7];
        ask_all(&t, "looking anywhere");
        for (int i = 0; i < W * H; i++) {
            unsigned char *c = got_for[i];
            float *p = asked[i];
            if (!bsearch(c, all, texels, 4, by_bytes)) fail("no texel for %g %g %g: %d %d %d %d", p[0], p[1], p[2], c[0], c[1], c[2], c[3]);
        }
    }
}

// Textures that cannot be used as they are: 1: with a comparison.
enum { N_NONE, N_LEVELS, N_LAYERS, N_CASES };
static const char *const missing_cases[] = {"none", "levels", "images"};
static void images_missing(int arg) {
    int kind = arg % I_KINDS, how = arg / I_KINDS % N_CASES, shadow = arg / I_KINDS / N_CASES;
    if (shadow && kind == I_VOLUME) skip("no such sampler");
    struct images t;
    images_new(&t, kind, 8, 8, kind == I_CUBE ? 6 : 4, GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST);
    GLenum target = images_target(&t), internal = shadow ? GL_DEPTH_COMPONENT16 : GL_RGBA8;
    GLenum format = shadow ? GL_DEPTH_COMPONENT : GL_RGBA, type = shadow ? GL_UNSIGNED_SHORT : GL_UNSIGNED_BYTE;
    static unsigned char data[8 * 8 * 6 * 4];
    memset(data, 100, sizeof data);
    if (how == N_NONE) glBindTexture(target, t.tex = 0);
    for (int l = 0; how != N_NONE && l < (how == N_LEVELS ? 2 : t.levels); l++) {
        int n = 8 >> l, images = kind == I_VOLUME ? at_level(4, l) : how == N_LAYERS && l ? 3 : t.n;
        for (int i = 0; i < 6 && kind == I_CUBE; i++) // one side of another size
            glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, l, internal, how == N_LAYERS && i == 5 ? n + 1 : n,
                         how == N_LAYERS && i == 5 ? n + 1 : n, 0, format, type, 0);
        if (kind != I_CUBE) glTexImage3D(target, l, internal, n, n, how == N_LAYERS && kind == I_VOLUME && l ? images + 1 : images, 0, format, type, data);
    }
    if (shadow) glTexParameteri(target, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
    no_error("defining the texture");
    // The value itself means nothing for a comparison, but the draw happens.
    if (shadow) asked_for = "o = vec4(texture(t, vec4(p.xyz, p.w))) * 0.001 + vec4(0, 0, 0, 1);", compares = 1;
    unsigned char black[4] = {0, 0, 0, 255};
    for (int i = 0; i < 6; i++) ask(&t, 0, 3.5f, 3.5f, i % t.n + .5f, black, 0, "without a complete texture");
    answer(&t, 0, "without a complete texture");
}

static void image_state(int arg) { // which arguments are errors
    (void)arg;
    struct images t;
    GLuint fbo;
    struct { GLenum want, got; const char *what; } calls[40];
    int n = 0;
    static unsigned char data[64 * 64 * 4];
#define TRY(error, call) (call, calls[n].want = error, calls[n].got = glGetError(), calls[n++].what = #call)
    images_new(&t, I_ARRAY, 8, 8, 4, GL_NEAREST, GL_NEAREST);
    TRY(GL_INVALID_VALUE, glTexStorage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 8, 8, 4));
    TRY(GL_INVALID_OPERATION, glTexStorage3D(GL_TEXTURE_2D_ARRAY, 5, GL_RGBA8, 8, 8, 4));
    TRY(GL_INVALID_ENUM, glTexStorage3D(GL_TEXTURE_2D, 1, GL_RGBA8, 8, 8, 4));
    TRY(0, glTexStorage3D(GL_TEXTURE_2D_ARRAY, 4, GL_RGBA8, 8, 8, 4));
    TRY(GL_INVALID_OPERATION, glTexStorage3D(GL_TEXTURE_2D_ARRAY, 4, GL_RGBA8, 8, 8, 4));
    TRY(GL_INVALID_OPERATION, glTexImage3D(GL_TEXTURE_2D_ARRAY, 0, GL_RGBA8, 8, 8, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0));
    TRY(GL_INVALID_VALUE, glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 3, 8, 8, 2, GL_RGBA, GL_UNSIGNED_BYTE, data));
    TRY(GL_INVALID_VALUE, glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, -1, 8, 8, 2, GL_RGBA, GL_UNSIGNED_BYTE, data));
    TRY(GL_INVALID_VALUE, glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 1, 0, 0, 0, 5, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, data));
    TRY(GL_INVALID_OPERATION, glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 4, 0, 0, 0, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, data));
    TRY(0, glTexSubImage3D(GL_TEXTURE_2D_ARRAY, 3, 0, 0, 3, 1, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, data));
    struct target from;
    if (!make(&from, RGBA8, 0)) return;
    clear(&from, A, -1);
    TRY(GL_INVALID_ENUM, glCopyTexSubImage3D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, 0, 1, 1));
    TRY(GL_INVALID_ENUM, glCopyTexSubImage2D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 0, 0, 1, 1));
    TRY(GL_INVALID_VALUE, glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, 4, 0, 0, 1, 1));
    TRY(GL_INVALID_VALUE, glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 0, 0, -1, 0, 0, 1, 1));
    TRY(GL_INVALID_VALUE, glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 8, 0, 0, 0, 0, 1, 1));
    TRY(GL_INVALID_OPERATION, glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 4, 0, 0, 0, 0, 0, 1, 1));
    TRY(0, glCopyTexSubImage3D(GL_TEXTURE_2D_ARRAY, 0, 7, 7, 3, 0, 0, 1, 1));
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    TRY(0, glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t.tex, 1, 2));
    GLint layer = -1, level = -1;
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LAYER, &layer);
    glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_TEXTURE_LEVEL, &level);
    if (layer != 2 || level != 1) fail("the attachment is layer %d of level %d instead of 2 of 1", layer, level);
    TRY(GL_INVALID_VALUE, glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, t.tex, 0, -1));
    TRY(GL_INVALID_OPERATION, glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, from.tex, 0, 0));
    TRY(0, glFramebufferTextureLayer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, 0, 0, 0));
    images_new(&t, I_VOLUME, 8, 8, 4, GL_NEAREST, GL_NEAREST);
    TRY(GL_INVALID_OPERATION, glTexStorage3D(GL_TEXTURE_3D, 5, GL_RGBA8, 8, 8, 4));
    TRY(GL_INVALID_OPERATION, glTexStorage3D(GL_TEXTURE_3D, 1, GL_DEPTH_COMPONENT16, 8, 8, 4));
    TRY(GL_INVALID_OPERATION, glTexImage3D(GL_TEXTURE_3D, 0, GL_DEPTH_COMPONENT16, 8, 8, 4, 0, GL_DEPTH_COMPONENT, GL_UNSIGNED_SHORT, 0));
    TRY(0, glTexStorage3D(GL_TEXTURE_3D, 4, GL_RGBA8, 8, 8, 4));
    TRY(GL_INVALID_VALUE, glTexSubImage3D(GL_TEXTURE_3D, 1, 0, 0, 1, 4, 4, 2, GL_RGBA, GL_UNSIGNED_BYTE, data));
    TRY(0, glTexSubImage3D(GL_TEXTURE_3D, 1, 0, 0, 1, 4, 4, 1, GL_RGBA, GL_UNSIGNED_BYTE, data));
    for (int i = 0; i < n; i++)
        if (calls[i].want != calls[i].got) fail("error 0x%x instead of 0x%x after %s", calls[i].got, calls[i].want, calls[i].what);
#undef TRY
}

static void level_state(int arg) { // bits of all components, and what kind of numbers they are
    (void)arg;
    static const struct { const char *name; GLenum internal; GLint bits[6]; GLint type; } all[] = {
        {"rgba8", GL_RGBA8, {8, 8, 8, 8}, GL_UNSIGNED_NORMALIZED},
        {"rgb8", GL_RGB8, {8, 8, 8}, GL_UNSIGNED_NORMALIZED},
        {"r8", GL_R8, {8}, GL_UNSIGNED_NORMALIZED},
        {"rg8", GL_RG8, {8, 8}, GL_UNSIGNED_NORMALIZED},
        {"rgb565", GL_RGB565, {5, 6, 5}, GL_UNSIGNED_NORMALIZED},
        {"rgba4", GL_RGBA4, {4, 4, 4, 4}, GL_UNSIGNED_NORMALIZED},
        {"rgb5a1", GL_RGB5_A1, {5, 5, 5, 1}, GL_UNSIGNED_NORMALIZED},
        {"srgb8a8", GL_SRGB8_ALPHA8, {8, 8, 8, 8}, GL_UNSIGNED_NORMALIZED},
        {"rgb10a2", GL_RGB10_A2, {10, 10, 10, 2}, GL_UNSIGNED_NORMALIZED},
        {"rgba8snorm", GL_RGBA8_SNORM, {8, 8, 8, 8}, GL_SIGNED_NORMALIZED},
        {"rg16f", GL_RG16F, {16, 16}, GL_FLOAT},
        {"rgba32f", GL_RGBA32F, {32, 32, 32, 32}, GL_FLOAT},
        {"r11g11b10f", GL_R11F_G11F_B10F, {11, 11, 10}, GL_FLOAT},
        {"r32i", GL_R32I, {32}, GL_INT},
        {"r32ui", GL_R32UI, {32}, GL_UNSIGNED_INT},
        {"depth16", GL_DEPTH_COMPONENT16, {0, 0, 0, 0, 16}, GL_UNSIGNED_NORMALIZED},
        {"depth24", GL_DEPTH_COMPONENT24, {0, 0, 0, 0, 24}, GL_UNSIGNED_NORMALIZED},
        {"depth32f", GL_DEPTH_COMPONENT32F, {0, 0, 0, 0, 32}, GL_FLOAT},
        {"depth24stencil8", GL_DEPTH24_STENCIL8, {0, 0, 0, 0, 24, 8}, GL_UNSIGNED_NORMALIZED},
        {"depth32fstencil8", GL_DEPTH32F_STENCIL8, {0, 0, 0, 0, 32, 8}, GL_FLOAT},
    };
    static const GLenum sizes[] = {GL_TEXTURE_RED_SIZE, GL_TEXTURE_GREEN_SIZE, GL_TEXTURE_BLUE_SIZE,
                                   GL_TEXTURE_ALPHA_SIZE, GL_TEXTURE_DEPTH_SIZE, GL_TEXTURE_STENCIL_SIZE};
    static const GLenum types[] = {GL_TEXTURE_RED_TYPE, GL_TEXTURE_GREEN_TYPE, GL_TEXTURE_BLUE_TYPE,
                                   GL_TEXTURE_ALPHA_TYPE, GL_TEXTURE_DEPTH_TYPE};
    for (unsigned i = 0; i < sizeof all / sizeof *all; i++) {
        GLuint tex;
        GLint got = -1;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexStorage2D(GL_TEXTURE_2D, 2, all[i].internal, 16, 8);
        glGetTexLevelParameteriv(GL_TEXTURE_2D, 1, GL_TEXTURE_INTERNAL_FORMAT, &got);
        if (got != (GLint)all[i].internal) fail("%s: the format is 0x%x", all[i].name, got);
        for (int k = 0; k < 6; k++) {
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 1, sizes[k], &got);
            if (got != all[i].bits[k]) fail("%s: component %d has %d bits instead of %d", all[i].name, k, got, all[i].bits[k]);
        }
        for (int k = 0; k < 5; k++) {
            glGetTexLevelParameteriv(GL_TEXTURE_2D, 1, types[k], &got);
            GLint want = all[i].bits[k] ? all[i].type : GL_NONE;
            if (got != want) fail("%s: component %d is of type 0x%x instead of 0x%x", all[i].name, k, got, want);
        }
        no_error(all[i].name);
        glDeleteTextures(1, &tex);
    }
}

// A texture with one level has two filters, too: one for larger and one for smaller
// pictures. Its columns are black and white.
static void one_level(int arg) {
    int small = arg & 1, linear = arg >> 1;
    static unsigned char texels[W * W][4];
    for (int i = 0; i < W * W; i++) memset(texels[i], i % W & 1 ? 255 : 0, 3), texels[i][3] = 255;
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    GLuint tex, p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\nout vec2 at;\n"
                            "void main() { at = p; gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n",
                            "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nin vec2 at;\nout vec4 o;\nvoid main() { o = texture(t, at); }\n");
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    int size = small ? W : 16;
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    for (int y = 0; y < size; y++) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, y, size, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    // The other filter would give the other picture.
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, small == linear ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, small == linear ? GL_NEAREST : GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    int side = 32; // half as large as the texture, or twice as large
    draw_rect(p, 0, 0, side, side, 0);
    no_error("a texture with one level");
    for (int x = 0; x < side; x++) {
        // Smaller: between two texels. Larger: a quarter beside the middle of one.
        int texel = small ? 2 * x : x / 2, next = x & 1 ? texel + 1 : texel - 1;
        float v = (float)(texel & 1);
        next = next < 0 ? 0 : next > 15 ? 15 : next;
        if (linear) v = small ? .5f : .75f * v + .25f * (float)(next & 1);
        else if (small) continue; // either of two texels, see below
        const color c = {v, v, v, 1};
        put(&t, x, 0, x + 1, side, c);
    }
    if (small && !linear) {
        static unsigned char got[4];
        for (int x = 0; x < side; x++) {
            glReadPixels(x, 9, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
            if (got[0] != 0 && got[0] != 255) fail("a mixture of two texels at %d: %d", x, got[0]);
        }
        return;
    }
    check_blended(&t, 1, "columns");
}

// ------------------------------------------------- several samples per pixel

static void float_rect(const color c, float x0, float y0, float x1, float y1, float z) {
    static GLuint p;
    if (!p) p = program(RECT_VS, PLAIN_FS);
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
    glUniform4f(glGetUniformLocation(p, "rect"), x0 * 2 / W - 1, y0 * 2 / H - 1, x1 * 2 / W - 1, y1 * 2 / H - 1);
    glUniform1f(glGetUniformLocation(p, "z"), z);
    glBindVertexArray(unit_square());
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
}

// A framebuffer with four samples, on a renderbuffer or on a texture.
static GLuint samples_target(int texture, GLenum internal, GLenum depth, GLuint names[2]) {
    static const GLenum points[] = {GL_COLOR_ATTACHMENT0, GL_DEPTH_STENCIL_ATTACHMENT, GL_DEPTH_ATTACHMENT};
    GLuint f;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    for (int i = 0; i < 2; i++) {
        GLenum format = i ? depth : internal, point = points[i + (i && depth == GL_DEPTH_COMPONENT24)];
        if (!format) continue;
        if (texture) {
            glGenTextures(1, &names[i]);
            glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, names[i]);
            glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, format, W, H, GL_TRUE);
            glFramebufferTexture2D(GL_FRAMEBUFFER, point, GL_TEXTURE_2D_MULTISAMPLE, names[i], 0);
        } else {
            glGenRenderbuffers(1, &names[i]);
            glBindRenderbuffer(GL_RENDERBUFFER, names[i]);
            glRenderbufferStorageMultisample(GL_RENDERBUFFER, 4, format, W, H);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, point, GL_RENDERBUFFER, names[i]);
        }
    }
    no_error("creating images with samples");
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) fail("status 0x%x of a framebuffer with samples", status);
    glViewport(0, 0, W, H);
    return f;
}

// One color for each sample of an edge in the middle of the pixels of column 10.
static void edge_scene(void) {
    glClearColor(A[0], A[1], A[2], A[3]);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    float_rect(B, 10.5f, 8, 40, 48, 0);
    float_rect(C, 30, 0, 64, 20, 0);
}
static void edge_result(struct target *t, int sample) { // -1 for the average
    float at[2] = {0, 0};
    color half;
    if (sample >= 0) glGetMultisamplefv(GL_SAMPLE_POSITION, sample, at);
    for (int k = 0; k < 4; k++) half[k] = sample < 0 ? (A[k] + B[k]) / 2 : at[0] > .5f ? B[k] : A[k];
    put(t, 0, 0, W, H, A);
    put(t, 10, 8, 11, 48, half);
    put(t, 11, 8, 40, 48, B);
    put(t, 30, 0, 64, 20, C);
}

static void resolved(int arg) { // the average of the samples in every format, with glBlitFramebuffer
    int format = arg / 2, texture = arg % 2;
    static struct target t;
    GLuint names[2];
    if (!make(&t, format, 0)) return;
    GLuint from = samples_target(texture, t.f->internal, 0, names);
    edge_scene();
    glBindFramebuffer(GL_READ_FRAMEBUFFER, from);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    no_error("glBlitFramebuffer");
    edge_result(&t, -1);
    if (t.f->srgb) return check_blended(&t, 40, "resolved"); // which average is not said
    check_blended(&t, t.f->tol > 1 ? 0 : 1, "resolved");
}

static GLuint fetch_samples(void) {
    static GLuint p;
    if (!p)
        p = program("#version 310 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n"
                    "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n",
                    "#version 310 es\nprecision highp float;\nuniform highp sampler2DMS t;\nuniform int s;\nout vec4 o;\n"
                    "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), s); }\n");
    return p;
}
static void fetched(int format) { // single samples of a texture
    static struct target t;
    GLuint names[2], p = fetch_samples();
    if (!make(&t, format, 0) || !make(&t, RGBA8, 0)) return;
    GLuint fbo = samples_target(1, formats[format].internal, 0, names);
    t.f = &formats[format];
    for (int round = 0; round < 2; round++) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        if (!round) edge_scene();
        else float_rect(D, 2, 50, 30, 60, 0); // the next pass keeps the rest
        for (int s = 0; s < 4; s++) {
            char what[60];
            snprintf(what, sizeof what, "sample %d of round %d", s, round);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            edge_result(&t, s);
            if (round) put(&t, 2, 50, 30, 60, D);
            glUseProgram(p);
            glUniform1i(glGetUniformLocation(p, "s"), s);
            glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, names[0]);
            // `look` compares what a shader sees, which is linear.
            look(&t, p, 0, what);
        }
    }
}

static void masked_samples(int texture) { // each sample has a color of its own
    static struct target t;
    GLuint names[2], p = fetch_samples();
    color sum = {0};
    if (!make(&t, RGBA8, 0)) return;
    GLuint fbo = samples_target(texture, GL_RGBA8, GL_DEPTH24_STENCIL8, names);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
    glEnable(GL_SAMPLE_MASK);
    for (int s = 0; s < 4; s++) {
        glSampleMaski(0, 1u << s);
        float_rect(palette[s], 0, 0, W, H, 0);
        for (int k = 0; k < 4; k++) sum[k] += palette[s][k] / 4;
    }
    glDisable(GL_SAMPLE_MASK);
    for (int s = 0; s < 4 && texture; s++) {
        put(&t, 0, 0, W, H, palette[s]);
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "s"), s);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, names[0]);
        look(&t, p, 0, "one sample");
    }
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    put(&t, 0, 0, W, H, sum);
    check_blended(&t, 1, "the average");
}

static void depth_samples(int how) { // depths of single samples; 1: nothing but a clear
    static const struct format red = {"depth", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 1, 1, 0, 1};
    static struct target t;
    GLuint names[2], p = fetch_samples();
    if (!make(&t, RGBA8, 0)) return;
    GLuint fbo = samples_target(1, how == 2 ? 0 : GL_RGBA8, GL_DEPTH_COMPONENT24, names);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_ALWAYS);
    glClearDepthf(.8f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
    if (how != 1) float_rect(B, 10.5f, 8, 40, 48, -.5f);
    glDisable(GL_DEPTH_TEST);
    t.f = &red;
    for (int s = 0; s < 4; s++) {
        float at[2] = {0, 0};
        const color far = {.8f}, near = {.25f};
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGetMultisamplefv(GL_SAMPLE_POSITION, s, at);
        put(&t, 0, 0, W, H, far);
        if (how != 1) {
            put(&t, 10, 8, 11, 48, at[0] > .5f ? near : far);
            put(&t, 11, 8, 40, 48, near);
        }
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "s"), s);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, names[1]);
        look(&t, p, 0, "depth of a sample");
    }
}

static void samples_state(int arg) {
    (void)arg;
    GLuint names[2], tex;
    GLint v = -1;
    struct { GLenum want, got; const char *what; } calls[40];
    int n = 0;
#define TRY(error, call) (call, calls[n].want = error, calls[n].got = glGetError(), calls[n++].what = #call)
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    TRY(GL_INVALID_ENUM, glTexStorage2DMultisample(GL_TEXTURE_2D, 4, GL_RGBA8, 8, 8, 1));
    TRY(GL_INVALID_ENUM, glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA, 8, 8, 1));
    TRY(GL_INVALID_VALUE, glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_RGBA8, 8, 8, 1));
    TRY(GL_INVALID_VALUE, glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 4, GL_RGBA8, 0, 8, 1));
    TRY(GL_INVALID_OPERATION, glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 64, GL_RGBA8, 8, 8, 1));
    TRY(0, glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 2, GL_RGBA8, 9, 8, 1));
    TRY(GL_INVALID_OPERATION, glTexStorage2DMultisample(GL_TEXTURE_2D_MULTISAMPLE, 2, GL_RGBA8, 9, 8, 1));
    TRY(GL_INVALID_ENUM, glTexParameteri(GL_TEXTURE_2D_MULTISAMPLE, GL_TEXTURE_MIN_FILTER, GL_NEAREST));
    TRY(GL_INVALID_OPERATION, glTexParameteri(GL_TEXTURE_2D_MULTISAMPLE, GL_TEXTURE_BASE_LEVEL, 1));
    TRY(0, glTexParameteri(GL_TEXTURE_2D_MULTISAMPLE, GL_TEXTURE_SWIZZLE_R, GL_BLUE));
    TRY(0, glGetIntegerv(GL_TEXTURE_BINDING_2D_MULTISAMPLE, &v));
    if (v != (GLint)tex) fail("the bound texture is %d instead of %d", v, tex);
    TRY(0, glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_WIDTH, &v));
    if (v != 9) fail("the width is %d instead of 9", v);
    TRY(0, glGetTexLevelParameteriv(GL_TEXTURE_2D_MULTISAMPLE, 0, GL_TEXTURE_SAMPLES, &v));
    if (v < 2) fail("%d samples instead of at least 2", v);
    samples_target(1, GL_RGBA8, 0, names);
    TRY(GL_INVALID_VALUE, glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D_MULTISAMPLE, tex, 1));
    TRY(GL_INVALID_OPERATION, glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0));
    TRY(0, glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_TYPE, &v));
    if (v != GL_TEXTURE) fail("the attachment is a 0x%x instead of a texture", v);
    TRY(0, glGetFramebufferAttachmentParameteriv(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_FRAMEBUFFER_ATTACHMENT_OBJECT_NAME, &v));
    if (v != (GLint)names[0]) fail("the attachment is %d instead of %d", v, names[0]);
    glDeleteTextures(1, &names[0]);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT) fail("status 0x%x after the texture is gone", status);
    // What the driver reads out of a texture without an image, and its size.
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    GLuint p = program("#version 310 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n"
                       "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n",
                       "#version 310 es\nprecision highp float;\nuniform highp sampler2DMS t;\nout vec4 o;\n"
                       "void main() { o = vec4(vec2(textureSize(t)) / 10.0, texelFetch(t, ivec2(0), 1).x * 0.0, 1.0); }\n");
    glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, tex);
    put(&t, 0, 0, W, H, (color){.9f, .8f, 0, 1});
    look(&t, p, 0, "the size");
    for (int i = 0; i < n; i++)
        if (calls[i].want != calls[i].got) fail("error 0x%x instead of 0x%x after %s", calls[i].got, calls[i].want, calls[i].what);
#undef TRY
}

static void no_images(int samples) { // a framebuffer without any image counts samples
    GLuint f, q[4];
    GLint v = -1;
    glGenFramebuffers(1, &f);
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT) fail("status 0x%x at first", status);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, 100);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_HEIGHT, 80);
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_SAMPLES, samples);
    no_error("glFramebufferParameteri");
    glGetFramebufferParameteriv(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, &v);
    if (v != 100) fail("a width of %d instead of 100", v);
    status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if (status != GL_FRAMEBUFFER_COMPLETE) fail("status 0x%x with a size", status);
    glViewport(0, 0, 100, 80);
    glGenQueries(4, q);
    glEnable(GL_SCISSOR_TEST);
    for (int i = 0; i < 4; i++) {
        // On the left, beyond the size of the framebuffer, at its last pixel, and nothing.
        static const int boxes[4][4] = {{0, 0, 10, 10}, {100, 0, 20, 80}, {99, 79, 1, 1}, {5, 5, 0, 5}};
        glScissor(boxes[i][0], boxes[i][1], boxes[i][2], boxes[i][3]);
        glBeginQuery(GL_ANY_SAMPLES_PASSED, q[i]);
        flat(B, 0, 0, W, H, 0);
        glEndQuery(GL_ANY_SAMPLES_PASSED);
    }
    glDisable(GL_SCISSOR_TEST);
    for (int i = 0; i < 4; i++) {
        GLuint seen = 7;
        glGetQueryObjectuiv(q[i], GL_QUERY_RESULT, &seen);
        if (!!seen != (i == 0 || i == 2)) fail("query %d says %u", i, seen);
    }
    no_error("queries without an image");
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER_DEFAULT_WIDTH, -1);
    if (glGetError() != GL_INVALID_VALUE) fail("a negative width is no error");
    glFramebufferParameteri(GL_FRAMEBUFFER, GL_FRAMEBUFFER, 1);
    if (glGetError() != GL_INVALID_ENUM) fail("an unknown parameter is no error");
    // An image has its own size.
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    glBindFramebuffer(GL_FRAMEBUFFER, f);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, 0);
    t.fbo = f;
    clear(&t, A, -1);
    rect(&t, 3, 4, 50, 60, 0, B);
    check(&t, "with an image after all");
}

// ------------------------------------------------------------------ pipelines

static GLuint stage_program(GLenum stage, const char *text) {
    char log[200] = "";
    GLint ok = 0;
    GLuint p = glCreateShaderProgramv(stage, 1, &text);
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    glGetProgramInfoLog(p, sizeof log, 0, log);
    if (!ok) fail("a stage does not link: %s", log);
    return p;
}
static GLuint pipeline_of(GLuint vertex, GLuint fragment) {
    GLuint p;
    glGenProgramPipelines(1, &p);
    glUseProgramStages(p, GL_VERTEX_SHADER_BIT, vertex);
    glUseProgramStages(p, GL_FRAGMENT_SHADER_BIT, fragment);
    return p;
}
static int uniform_of(GLuint p, const char *name) { return glGetUniformLocation(p, name); }

// Both stages have a uniform `tint`, a texture and a block with names that the
// other one uses for something else.
static const char STAGED_VS[] =
    "#version 310 es\n"
    "layout(location = 0) in vec2 p;\n"
    "uniform vec4 rect;\n"
    "uniform float tint;\n"
    "uniform highp sampler2D image;\n"
    "layout(std140, binding = 1) uniform Block { vec4 first; vec4 second; };\n"
    "layout(location = 2) out vec4 color;\n"
    "layout(location = 3) flat out ivec2 numbers;\n"
    "void main() {\n"
    "  gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0);\n"
    "  color = vec4(tint, texelFetch(image, ivec2(1, 0), 0).g, second.b, 1.0);\n"
    "  numbers = ivec2(gl_VertexID / 100, 51);\n"
    "}\n";
static const char STAGED_FS[] =
    "#version 310 es\n"
    "precision highp float;\nprecision highp int;\n"
    "layout(location = 2) in vec4 shade;\n"
    "layout(location = 3) flat in ivec2 other;\n"
    "uniform vec4 tint;\n"
    "uniform highp sampler2D image;\n"
    "layout(std140, binding = 2) uniform Block { vec4 first; } inside;\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() {\n"
    "  o = shade * tint + vec4(inside.first.r, texelFetch(image, ivec2(0, 0), 0).g, float(other.y + other.x) / 255.0, 0.0);\n"
    "}\n";

enum { P_FIRST, P_ACTIVE, P_NAMED, P_STAGES, P_BLEND, P_OVERRULED, P_REPEATED, P_WAYS };
static const char *const pipeline_ways[] = {"first", "active", "named", "stages", "blend", "overruled", "repeated"};
static void pipelines(int way) {
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    GLuint vertex = stage_program(GL_VERTEX_SHADER, STAGED_VS), fragment = stage_program(GL_FRAGMENT_SHADER, STAGED_FS);
    GLuint pipeline = pipeline_of(vertex, fragment), images[2], blocks[2];
    static const unsigned char texels[2][8] = {{0, 0, 0, 0, 9, 102, 9, 9}, {0, 51, 0, 0, 9, 9, 9, 9}};
    static const float values[2][8] = {{0, 0, 0, 0, 0, 0, .4f, 0}, {.2f, 0, 0, 0}};
    glGenTextures(2, images);
    glGenBuffers(2, blocks);
    for (int i = 0; i < 2; i++) {
        glActiveTexture(GL_TEXTURE3 + i);
        glBindTexture(GL_TEXTURE_2D, images[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glBindBuffer(GL_UNIFORM_BUFFER, blocks[i]);
        glBufferData(GL_UNIFORM_BUFFER, sizeof values[i], values[i], GL_STATIC_DRAW);
        glBindBufferBase(GL_UNIFORM_BUFFER, 1 + i, blocks[i]);
    }
    glActiveTexture(GL_TEXTURE0);
    clear(&t, A, -1);
    glBindVertexArray(unit_square());
    if (way == P_OVERRULED) flat(D, 32, 32, 64, 64, 0), put(&t, 32, 32, 64, 64, D);
    glUseProgram(0);
    glBindProgramPipeline(pipeline);
    glProgramUniform1i(vertex, uniform_of(vertex, "image"), 3);
    glProgramUniform1i(fragment, uniform_of(fragment, "image"), 4);
    // Without the lookups: 0.2 more red, 0.2 more green and 51 / 255 more blue.
    const float tint[4] = {.5f, .5f, .5f, 1};
    static const float full[4] = {-1, -1, 1, 1};
    if (way == P_ACTIVE) {
        glActiveShaderProgram(pipeline, vertex);
        glUniform4fv(uniform_of(vertex, "rect"), 1, full);
        glUniform1f(uniform_of(vertex, "tint"), .8f);
        glActiveShaderProgram(pipeline, fragment);
        glUniform4fv(uniform_of(fragment, "tint"), 1, tint);
    } else {
        glProgramUniform4f(vertex, uniform_of(vertex, "rect"), -1, -1, 1, 1);
        glProgramUniform1f(vertex, uniform_of(vertex, "tint"), .8f);
        glProgramUniform4f(fragment, uniform_of(fragment, "tint"), .5f, .5f, .5f, 1);
    }
    no_error("setting up the pipeline");
    const color all = {.8f * .5f + .2f, .4f * .5f + .2f, .4f * .5f + .2f, 1};
    if (way != P_REPEATED && way != P_OVERRULED) {
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, 0, 0, W, H, all);
    }
    switch (way) {
    case P_STAGES: { // another fragment stage, and back to the first one
        GLuint other = stage_program(GL_FRAGMENT_SHADER, "#version 310 es\nprecision highp float;\n"
                                     "layout(location = 2) in vec4 c;\nlayout(location = 3) flat in highp ivec2 numbers;\n"
                                     "uniform float tint;\nlayout(location = 0) out vec4 o;\n"
                                     "void main() { o = vec4(c.rg * tint, float(numbers.y - 51), 1.0); }\n");
        glProgramUniform1f(other, uniform_of(other, "tint"), .25f);
        glUseProgramStages(pipeline, GL_FRAGMENT_SHADER_BIT, other);
        glProgramUniform4f(vertex, uniform_of(vertex, "rect"), 0, 0, 1, 1);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, 32, 32, 64, 64, (color){.2f, .1f, 0, 1});
        glUseProgramStages(pipeline, GL_FRAGMENT_SHADER_BIT, fragment);
        glProgramUniform4f(vertex, uniform_of(vertex, "rect"), -1, -1, 0, 0);
        glProgramUniform1f(vertex, uniform_of(vertex, "tint"), .4f);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, 0, 0, 32, 32, (color){.4f, .4f, .4f, 1});
        break;
    }
    case P_BLEND: // the driver needs another version of the program for this
        glEnable(GL_BLEND);
        glBlendEquationSeparate(GL_MAX, GL_MIN);
        glProgramUniform4f(vertex, uniform_of(vertex, "rect"), 0, -1, 1, 1);
        glProgramUniform1f(vertex, uniform_of(vertex, "tint"), 0);
        glProgramUniform4f(fragment, uniform_of(fragment, "tint"), 1, 1, 1, .5f);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        glDisable(GL_BLEND);
        put(&t, 32, 0, 64, 64, (color){.6f, .6f, .6f, .5f});
        break;
    case P_OVERRULED: { // a program in use comes first
        GLuint p = program(RECT_VS, PLAIN_FS);
        glUseProgram(p);
        glUniform4fv(glGetUniformLocation(p, "color"), 1, B);
        glUniform4f(glGetUniformLocation(p, "rect"), -1, -1, 0, 0);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, 0, 0, 32, 32, B);
        glUseProgram(0);
        glProgramUniform4f(vertex, uniform_of(vertex, "rect"), 0, -1, 1, 0);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, 32, 0, 64, 32, all);
        break;
    }
    case P_REPEATED: // nothing but uniforms changes between these draws
        for (int i = 0; i < 64; i++) {
            float x = i % 8 / 4.f - 1, y = i / 8 / 4.f - 1;
            glProgramUniform4f(vertex, uniform_of(vertex, "rect"), x, y, x + .25f, y + .25f);
            if (i % 3 == 0) glProgramUniform1f(vertex, uniform_of(vertex, "tint"), i / 128.f);
            if (i % 5 == 0) glProgramUniform4f(fragment, uniform_of(fragment, "tint"), 1, i / 128.f, 0, 1);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            color c = {i / 3 * 3 / 128.f + .2f, .4f * (i / 5 * 5) / 128.f + .2f, .2f, 1};
            put(&t, i % 8 * 8, i / 8 * 8, i % 8 * 8 + 8, i / 8 * 8 + 8, c);
        }
        break;
    }
    no_error("drawing with a pipeline");
    glBindProgramPipeline(0);
    check(&t, "drawn with a pipeline");
}

static void pipeline_state(int arg) {
    (void)arg;
    GLuint p, all;
    GLint v = -1;
    struct { GLenum want, got; const char *what; } calls[40];
    int n = 0;
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
#define TRY(error, call) (call, calls[n].want = error, calls[n].got = glGetError(), calls[n++].what = #call)
    GLuint vertex = stage_program(GL_VERTEX_SHADER, STAGED_VS), fragment = stage_program(GL_FRAGMENT_SHADER, STAGED_FS);
    GLuint wrong = stage_program(GL_FRAGMENT_SHADER, "#version 310 es\nprecision highp float;\nlayout(location = 7) in vec4 c;\n"
                                 "layout(location = 0) out vec4 o;\nvoid main() { o = c; }\n");
    all = program(RECT_VS, PLAIN_FS);
    glGenProgramPipelines(1, &p);
    if (glIsProgramPipeline(p)) fail("a name is a pipeline before its first use");
    TRY(GL_INVALID_OPERATION, glBindProgramPipeline(p + 100));
    TRY(GL_INVALID_OPERATION, glUseProgramStages(p, GL_VERTEX_SHADER_BIT, all));
    TRY(GL_INVALID_VALUE, glUseProgramStages(p, 0x4000, vertex));
    TRY(GL_INVALID_VALUE, glUseProgramStages(p, GL_VERTEX_SHADER_BIT, 9999));
    TRY(0, glUseProgramStages(p, GL_ALL_SHADER_BITS, vertex));
    if (!glIsProgramPipeline(p)) fail("a used name is no pipeline");
    TRY(0, glGetProgramPipelineiv(p, GL_VERTEX_SHADER, &v));
    if (v != (GLint)vertex) fail("the vertex stage is %d", v);
    TRY(0, glGetProgramPipelineiv(p, GL_FRAGMENT_SHADER, &v));
    if (v) fail("the fragment stage is %d", v);
    TRY(GL_INVALID_ENUM, glGetProgramPipelineiv(p, GL_LINK_STATUS, &v));
    TRY(0, glUseProgramStages(p, GL_FRAGMENT_SHADER_BIT, fragment));
    TRY(0, glValidateProgramPipeline(p));
    TRY(0, glGetProgramPipelineiv(p, GL_VALIDATE_STATUS, &v));
    if (v != 1) fail("a good pipeline is not valid");
    glUseProgram(0);
    TRY(0, glBindProgramPipeline(p));
    TRY(0, glGetIntegerv(GL_PROGRAM_PIPELINE_BINDING, &v));
    if (v != (GLint)p) fail("the bound pipeline is %d", v);
    TRY(GL_INVALID_OPERATION, glUniform1f(0, 1));
    glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    glBindVertexArray(unit_square());
    // Half of the stages: no error, whatever comes of it.
    TRY(0, glUseProgramStages(p, GL_VERTEX_SHADER_BIT, 0));
    TRY(0, glDrawArrays(GL_TRIANGLE_STRIP, 0, 4));
    // Nobody writes what the fragment stage reads.
    TRY(0, glUseProgramStages(p, GL_VERTEX_SHADER_BIT, vertex));
    TRY(0, glUseProgramStages(p, GL_FRAGMENT_SHADER_BIT, wrong));
    TRY(0, glValidateProgramPipeline(p));
    TRY(0, glGetProgramPipelineiv(p, GL_VALIDATE_STATUS, &v));
    if (v) fail("stages that do not fit are valid");
    TRY(GL_INVALID_OPERATION, glDrawArrays(GL_TRIANGLE_STRIP, 0, 4));
    // The names of programs in a pipeline live on.
    glDeleteProgram(vertex);
    if (!glIsProgram(vertex)) fail("the pipeline lost its program");
    TRY(0, glDeleteProgramPipelines(1, &p));
    if (glIsProgram(vertex)) fail("the program is still there");
    TRY(0, glGetIntegerv(GL_PROGRAM_PIPELINE_BINDING, &v));
    if (v) fail("a pipeline that is gone is still bound");
    for (int i = 0; i < n; i++)
        if (calls[i].want != calls[i].got) fail("error 0x%x instead of 0x%x after %s", calls[i].got, calls[i].want, calls[i].what);
#undef TRY
}

static void pipeline_compute(int arg) { // the compute stage of the pipeline that also draws
    (void)arg;
    static struct target t;
    static const GLuint zeros[4];
    if (!make(&t, RGBA8, 0)) return;
    GLuint compute = stage_program(GL_COMPUTE_SHADER, "#version 310 es\nlayout(local_size_x = 1) in;\n"
                                   "layout(std430, binding = 0) buffer B { uint data[]; };\nuniform uint add;\n"
                                   "void main() { data[gl_GlobalInvocationID.x] = gl_GlobalInvocationID.x + add; }\n");
    GLuint vertex = stage_program(GL_VERTEX_SHADER, STAGED_VS), fragment = stage_program(GL_FRAGMENT_SHADER, STAGED_FS);
    GLuint p = pipeline_of(vertex, fragment), b;
    glUseProgramStages(p, GL_COMPUTE_SHADER_BIT, compute);
    glUseProgram(0);
    glBindProgramPipeline(p);
    glActiveShaderProgram(p, compute);
    glUniform1ui(uniform_of(compute, "add"), 40);
    glGenBuffers(1, &b);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof zeros, zeros, GL_DYNAMIC_COPY);
    glDispatchCompute(4, 1, 1);
    glMemoryBarrier(GL_ALL_BARRIER_BITS);
    no_error("a dispatch with a pipeline");
    GLuint *got = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizeof zeros, GL_MAP_READ_BIT);
    for (int i = 0; got && i < 4; i++)
        if (got[i] != 40u + i) fail("value %d is %u instead of %u", i, got[i], 40u + i);
    glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
}

static void uniform_locations(int how) { // that the shaders name; 1: in a pipeline
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    static const char vs[] = "#version 310 es\nlayout(location = 0) in vec2 p;\nlayout(location = 40) uniform vec4 rect;\n"
                             "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n";
    static const char fs[] = "#version 310 es\nprecision highp float;\nprecision highp int;\nstruct S { vec4 a; float b[2]; };\n"
                             "layout(location = 3) uniform S s;\nlayout(location = 0) uniform vec4 unused;\nuniform vec4 free;\n"
                             "layout(location = 10, binding = 5) uniform highp sampler2D images[2];\nuniform int one;\n"
                             "layout(location = 0) out vec4 o;\n"
                             "void main() { o = s.a * s.b[one] + free + texelFetch(images[1], ivec2(0), 0); }\n";
    GLuint p, f, image;
    if (how) {
        p = stage_program(GL_VERTEX_SHADER, vs);
        f = stage_program(GL_FRAGMENT_SHADER, fs);
        glUseProgram(0);
        glBindProgramPipeline(pipeline_of(p, f));
    } else {
        p = f = program(vs, fs);
        glUseProgram(p);
    }
    static const struct { const char *name; int want; } places[] = {
        {"s.a", 3}, {"s.b", 4}, {"s.b[1]", 5}, {"images[0]", 10}, {"images[1]", 11}, {"unused", -2}, {"nothing", -1},
    };
    for (unsigned i = 0; i < sizeof places / sizeof *places; i++) {
        int got = uniform_of(f, places[i].name);
        // The driver may forget what nothing uses.
        if (got != places[i].want && !(places[i].want == -2 && (got == -1 || !got)))
            fail("%s is at %d instead of %d", places[i].name, got, places[i].want);
    }
    static const unsigned char texel[4] = {0, 51, 0, 0};
    glGenTextures(1, &image);
    glActiveTexture(GL_TEXTURE6);
    glBindTexture(GL_TEXTURE_2D, image);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glActiveTexture(GL_TEXTURE0);
    glProgramUniform4f(p, 40, -1, -1, 1, 1);
    glProgramUniform4f(f, 0, 9, 9, 9, 9); // has no effect
    glProgramUniform4f(f, 3, .5f, .5f, 0, 1);
    glProgramUniform1f(f, 5, .8f);
    glProgramUniform1i(f, uniform_of(f, "one"), 1);
    glProgramUniform4f(f, uniform_of(f, "free"), 0, 0, .6f, .2f);
    no_error("setting uniforms at their places");
    clear(&t, A, -1);
    glBindVertexArray(unit_square());
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    put(&t, 0, 0, W, H, (color){.4f, .6f, .6f, 1});
    glBindProgramPipeline(0);
    check(&t, "with uniforms at their places");
}

// ---------------------------------------------------------- passes and draws

static void many_textures(int per_draw) { // more buffers than the small pass holds
    static struct target from[24], t;
    char fs[1200] = "#version 300 es\nprecision highp float;\nout vec4 o;\n";
    for (int i = 0; i < per_draw; i++) sprintf(fs + strlen(fs), "uniform highp sampler2D t%d;\n", i);
    strcat(fs, "void main() {\n  vec4 c = vec4(0.0);\n");
    for (int i = 0; i < per_draw; i++)
        sprintf(fs + strlen(fs), "  c += texelFetch(t%d, ivec2(gl_FragCoord.xy), 0);\n", i);
    strcat(fs, "  o = vec4(c.rgb, 1.0);\n}\n");
    GLuint p = program(RECT_VS, fs);
    for (int i = 0; i < 3 * per_draw; i++) {
        const color c = {(i + 1) / 255.f, (24 - i) / 255.f, 0, 1};
        if (!make(&from[i], RGBA8, 0)) return;
        clear(&from[i], c, -1);
    }
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    glUseProgram(p);
    for (int i = 0; i < per_draw; i++) {
        char name[16];
        sprintf(name, "t%d", i);
        glUniform1i(glGetUniformLocation(p, name), i);
    }
    for (int d = 0; d < 3; d++) {
        color sum = {0, 0, 0, 1};
        for (int i = 0; i < per_draw; i++) {
            glActiveTexture(GL_TEXTURE0 + i);
            glBindTexture(GL_TEXTURE_2D, from[d * per_draw + i].tex);
            for (int j = 0; j < 3; j++) sum[j] += from[d * per_draw + i].want[0][0][j];
        }
        draw_rect(p, 20 * d, 0, 20 * d + 20, H, 0);
        put(&t, 20 * d, 0, 20 * d + 20, H, sum);
    }
    check(&t, "after three draws");
}

static void stencil_faces(int back) { // a draw that one face's stencil test rejects
    static struct target t;
    if (!make(&t, RGBA8, depth_buffer())) return;
    for (int n = 0; n < 3; n++) {
        glDisable(GL_STENCIL_TEST);
        clear(&t, A, 1);
        rect(&t, 0, 0, W, H, 0, B);
        glEnable(GL_STENCIL_TEST);
        glStencilFuncSeparate(GL_FRONT, back ? GL_ALWAYS : GL_NEVER, 0, 255);
        glStencilFuncSeparate(GL_BACK, back ? GL_NEVER : GL_ALWAYS, 0, 255);
        // Nothing of it may be seen, and it may not hide what is below.
        flat(C, back ? W : 0, 0, back ? 0 : W, H, 0);
        glDisable(GL_STENCIL_TEST);
        glFlush();
    }
    check(&t, "below the rejected draw");
}

// ------------------------------------------------------------ tile checksums

// A frame that leaves most tiles empty. `draws` picks the driver's path.
static void frame(struct target *t, const color background, int draws) {
    glEnable(GL_DEPTH_TEST);
    clear(t, background, 1);
    for (int i = 0; i < draws; i++) rect(t, 2 * i, 2 * i, 2 * i + 4, 2 * i + 4, 0, palette[(i + 1) % 4]);
    glDisable(GL_DEPTH_TEST);
}

static void frames(int i) { // backgrounds and draws that move from tile to tile
    static struct target t;
    if (!make(&t, i, depth_buffer())) return;
    glEnable(GL_DEPTH_TEST);
    for (int n = 0; n < 12; n++) {
        char when[32];
        int x = 16 * (n % 4), y = 16 * (n / 3 % 4);
        clear(&t, palette[n / 3 % 4], 1);
        rect(&t, x, y, x + 16, y + 10, 0, palette[(n / 2 + 1) % 4]);
        glFlush();
        snprintf(when, sizeof when, "frame %d", n);
        if (n % 3 == 2) check(&t, when);
    }
}

static void clear_pair(int draws) { // two clear colors that once had one checksum
    static struct target t;
    static const color p = {0x2a / 255.f, 0xee / 255.f, 0x0b / 255.f, 1};
    static const color q = {0xaa / 255.f, 0xee / 255.f, 0x0b / 255.f, 1};
    if (!make(&t, RGBA8, depth_buffer())) return;
    for (int n = 0; n < 4; n++) {
        frame(&t, p, draws);
        glFlush();
    }
    frame(&t, q, draws);
    check(&t, "after the clear color changed");
}

static void shared_depth(int draws) { // two targets take turns with one depth buffer
    static struct target a, b;
    GLuint z = depth_buffer();
    if (!make(&a, RGBA8, z) || !make(&b, RGBA8, z)) return;
    for (int n = 0; n < 4; n++) {
        frame(&a, A, draws);
        glFlush();
    }
    glEnable(GL_DEPTH_TEST);
    clear(&b, B, 1);
    rect(&b, 0, 0, W, H, -.9f, C); // near everywhere
    glFlush();
    frame(&a, A, draws);
    glFlush();
    // The depth is 1 again except where the frame drew, so this shows.
    glEnable(GL_DEPTH_TEST);
    rect(&a, 32, 32, W, H, .5f, D);
    check(&a, "after a draw against the shared depth");
}

static void skipped_depth(int draws) {
    static struct target a, b;
    static const color p = {0x2a / 255.f, 0xee / 255.f, 0x0b / 255.f, 1};
    static const color q = {0xaa / 255.f, 0xee / 255.f, 0x0b / 255.f, 1};
    unsigned char kept[4], over[4];
    GLuint z = depth_buffer();
    if (!make(&a, RGBA8, z) || !make(&b, RGBA8, z)) return;
    for (int n = 0; n < 4; n++) {
        frame(&a, p, draws);
        glFlush();
    }
    glEnable(GL_DEPTH_TEST);
    clear(&b, B, 1);
    rect(&b, 0, 0, W, H, -.9f, C); // near everywhere
    glFlush();
    frame(&a, q, draws); // the unmodified driver takes q for p
    glFlush();
    glBindFramebuffer(GL_FRAMEBUFFER, a.fbo);
    glReadPixels(40, 40, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, kept);
    glEnable(GL_DEPTH_TEST);
    rect(&a, 32, 32, W, H, .5f, D);
    glReadPixels(40, 40, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, over);
    printf("NOTE an empty tile %s its color, and its depth was %s\n", kept[0] == 0x2a ? "kept" : "got",
           over[0] == 153 ? "written" : "not written");
}

enum { UPLOAD, COPY, PLAIN_CLEAR, PLAIN_DRAW, EXTRA_TARGET, BLIT, OTHER_DEPTH, WRITES };
static const char *const writes[] = {"upload", "copy", "clear", "draw", "mrt", "blit", "otherdepth"};

static void stale(int arg) { // something else writes the image between two equal frames
    static struct target t, other;
    int how = arg % WRITES, flush = arg / WRITES;
    if (!make(&t, RGBA8, depth_buffer()) || !make(&other, RGBA8, 0)) return;
    GLuint bare = framebuffer(t.tex, how == OTHER_DEPTH ? depth_buffer() : 0);
    GLuint own = t.fbo;
    clear(&other, C, -1);
    for (int n = 0; n < 4; n++) {
        frame(&t, A, 1);
        if (flush) glFlush();
    }
    switch (how) {
    case UPLOAD:
        upload(&t, 0, 0, W, H, B);
        break;
    case COPY:
        glBindFramebuffer(GL_FRAMEBUFFER, other.fbo);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, W, H);
        break;
    case PLAIN_CLEAR:
        t.fbo = bare;
        clear(&t, B, -1);
        break;
    case PLAIN_DRAW:
    case OTHER_DEPTH:
        t.fbo = bare;
        rect(&t, 0, 0, W, H, 0, B);
        break;
    case EXTRA_TARGET: {
        GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nlayout(location = 0) out vec4 a;\n"
                                    "layout(location = 1) out vec4 b;\n"
                                    "void main() { a = vec4(1.0); b = vec4(0.8, 0.2, 0.6, 1.0); }\n");
        const GLenum both[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
        glBindFramebuffer(GL_FRAMEBUFFER, other.fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, both[1], GL_TEXTURE_2D, t.tex, 0);
        glDrawBuffers(2, both);
        draw_rect(p, 0, 0, W, H, 0);
        break;
    }
    case BLIT:
        glBindFramebuffer(GL_READ_FRAMEBUFFER, other.fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, own);
        glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        break;
    }
    no_error("the other write");
    if (flush) glFlush();
    t.fbo = own;
    frame(&t, A, 1);
    check(&t, "after the next frame");
}

// ------------------------------------------------------------------- depth

enum { BUFFER, TEXTURE_D24S8, TEXTURE_D24, TEXTURE_D16, DEPTHS };
static const char *const depths[] = {"rb", "d24s8", "d24", "d16"};

// A target with a depth plane of its own, and that plane as a texture.
static int make_with_depth(struct target *t, int kind, struct target *z) {
    static const GLenum internal[] = {0, GL_DEPTH24_STENCIL8, GL_DEPTH_COMPONENT24, GL_DEPTH_COMPONENT16};
    if (kind == BUFFER) return make(t, RGBA8, depth_buffer());
    int both = kind == TEXTURE_D24S8;
    z->f = &formats[2]; // only red counts
    z->tex = texture(internal[kind], both ? GL_DEPTH_STENCIL : GL_DEPTH_COMPONENT,
                     both ? GL_UNSIGNED_INT_24_8 : GL_UNSIGNED_INT);
    if (!make(t, RGBA8, 0)) return 0;
    glFramebufferTexture2D(GL_FRAMEBUFFER, both ? GL_DEPTH_STENCIL_ATTACHMENT : GL_DEPTH_ATTACHMENT,
                           GL_TEXTURE_2D, z->tex, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) return 1;
    fail("incomplete with a depth texture");
    return 0;
}
static void put_depth(struct target *z, int x0, int y0, int x1, int y1, float depth) {
    const color c = {depth, 0, 0, 1};
    put(z, x0, y0, x1, y1, c);
}
static void check_depth(struct target *z, const char *when) {
    static GLuint p;
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                             "void main() { o = vec4(texelFetch(t, ivec2(gl_FragCoord.xy), 0).r, 0.0, 0.0, 1.0); }\n");
    look(z, p, 0, when);
}
// Takes the GPU some milliseconds. The driver hands such draws to its worker
// threads, and submits plain ones itself.
static void busy_rect(struct target *t, int x0, int y0, int x1, int y1, float z, const color c) {
    static GLuint p;
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout vec4 o;\n"
                             "void main() { float x = gl_FragCoord.x; for (int i = 0; i < 400; i++) x = sin(x + 1.0);\n"
                             "  o = color + vec4(x * 0.0001); }\n");
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    glViewport(0, 0, W, H);
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
    draw_rect(p, x0, y0, x1, y1, z);
    put(t, x0, y0, x1, y1, c);
}
static void any_rect(int busy, struct target *t, int x0, int y0, int x1, int y1, float z, const color c) {
    (busy ? busy_rect : rect)(t, x0, y0, x1, y1, z, c);
}

enum { ONLY_CLEAR, CLEAR_AND_PAINT, DRAWN_BEFORE, TWO_CLEARS, COMPARED, READS };
static const char *const reads[] = {"clear", "paint", "drawn", "twice", "shadow"};

static void sampled_depth(int arg) { // a shader reads a depth texture after a pass that only cleared it
    static struct target t, z;
    int how = arg / DEPTHS;
    if (!make_with_depth(&t, arg % DEPTHS, &z)) return;
    if (how == DRAWN_BEFORE) {
        glEnable(GL_DEPTH_TEST);
        clear(&t, A, 1);
        rect(&t, 0, 0, W, H, -.6f, B);
        put_depth(&z, 0, 0, W, H, .2f);
        glDisable(GL_DEPTH_TEST);
        check_depth(&z, "drawn depth");
    }
    clear(&t, A, .25f);
    if (how == CLEAR_AND_PAINT) busy_rect(&t, 0, 0, W, H, 0, C);
    put_depth(&z, 0, 0, W, H, .25f);
    if (how == COMPARED) {
        static GLuint p;
        if (!p)
            p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2DShadow t;\nout vec4 o;\n"
                                 "void main() { vec2 at = gl_FragCoord.xy / 64.0; float ref = at.x;\n"
                                 "  o = vec4(texture(t, vec3(at, ref)), 0.0, 0.0, 1.0); }\n");
        glBindTexture(GL_TEXTURE_2D, z.tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_MODE, GL_COMPARE_REF_TO_TEXTURE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_COMPARE_FUNC, GL_LEQUAL);
        put_depth(&z, 0, 0, W / 4, H, 1);
        put_depth(&z, W / 4, 0, W, H, 0);
        look(&z, p, 0, "compared with cleared depth");
        return;
    }
    check_depth(&z, "cleared depth");
    if (how == TWO_CLEARS) {
        clear(&t, B, .75f);
        put_depth(&z, 0, 0, W, H, .75f);
        check_depth(&z, "depth cleared again");
        clear(&t, B, .5f);
        put_depth(&z, 0, 0, W, H, .5f);
        check_depth(&z, "depth cleared a third time");
    }
    check(&t, "the color beside it");
}

static void own_image(int depth) { // a draw samples an image of its own framebuffer
    static struct target t, z, other;
    if (!make_with_depth(&t, TEXTURE_D24S8, &z) || !make(&other, RGBA8, 0)) return;
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                "void main() { o = vec4(texelFetch(t, ivec2(gl_FragCoord.xy), 0).r, 0.4, 0.8, 1.0); }\n");
    for (int n = 0; n < 4 && !failures; n++) {
        const color mixed = {.2f, .4f, .8f, 1};
        glEnable(GL_DEPTH_TEST);
        clear(&t, A, 1);
        rect(&t, 0, 0, W, H, -.6f, palette[n]); // at a depth of .2
        rect(&other, 0, 0, W, H, 0, D);
        glFlush(); // the next pass finds the depth in memory
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glBindTexture(GL_TEXTURE_2D, depth ? z.tex : t.tex);
        glDepthMask(GL_FALSE);
        draw_rect(p, 10, 10, 50, 50, -.8f);
        glDepthMask(GL_TRUE);
        no_error("the draw");
        if (depth) put(&t, 10, 10, 50, 50, mixed);
        else rect(&t, 10, 10, 50, 50, -.9f, mixed); // the draw itself has no defined result
        check(&t, depth ? "after sampling the depth buffer" : "after sampling the target");
    }
}

enum { CLEARED_ONLY, CLEAR_THEN_LATE, FIRST_USE, PART_CLEAR, KEPT_STENCIL, STENCIL_VALUE, KEEPS };
static const char *const keeps[] = {"clearonly", "late", "first", "part", "stencil", "stencilvalue"};

static void kept_depth(int arg) { // a later pass goes on with the depth and stencil of earlier ones
    static struct target t, z, other;
    int early = arg & 1, late = arg >> 1 & 1; // which pass has busy draws
    arg /= 4;
    int how = arg / DEPTHS, kind = arg % DEPTHS;
    if (how >= KEPT_STENCIL && kind > TEXTURE_D24S8) {
        skip("no stencil");
        return;
    }
    if (!make(&other, RGBA8, 0) || !make_with_depth(&t, kind, &z)) return;
    glEnable(GL_DEPTH_TEST);
    if (how < KEPT_STENCIL && how != FIRST_USE) { // near everywhere, in memory
        clear(&t, A, 1);
        any_rect(early, &t, 0, 0, W, H, -.8f, B);
        glDisable(GL_DEPTH_TEST);
        rect(&other, 0, 0, W, H, 0, C);
        glEnable(GL_DEPTH_TEST);
        glFinish();
    }
    switch (how) {
    case CLEARED_ONLY: // a pass without a draw
        clear(&t, C, 1);
        break;
    case CLEAR_THEN_LATE: // depth is not used before the second pass
        clear(&t, C, 1);
        glDisable(GL_DEPTH_TEST);
        any_rect(early, &t, 0, 0, W, H, 0, D);
        break;
    case FIRST_USE: // the plane is new
        clear(&t, C, 1);
        any_rect(early, &t, 0, 0, W / 2, H, -.5f, D);
        break;
    case PART_CLEAR:
        glEnable(GL_SCISSOR_TEST);
        glScissor(0, 0, W / 2, H);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glClearDepthf(1);
        glClear(GL_DEPTH_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        break;
    case KEPT_STENCIL: // ones on the left
        clear(&t, A, 1);
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(GL_ALWAYS, 1, 255);
        glStencilOp(GL_REPLACE, GL_REPLACE, GL_REPLACE);
        any_rect(early, &t, 0, 0, W / 2, H, 0, B);
        glDisable(GL_STENCIL_TEST);
        break;
    case STENCIL_VALUE: // ones everywhere
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glClearDepthf(1);
        glClearStencil(1);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        break;
    }
    glDisable(GL_DEPTH_TEST);
    rect(&other, 0, 0, W, H, 0, A);
    glEnable(GL_DEPTH_TEST);
    if (how >= KEPT_STENCIL) {
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glClearColor(C[0], C[1], C[2], C[3]);
        glClearDepthf(1);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); // not the stencil
        put(&t, 0, 0, W, H, C);
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(GL_EQUAL, 1, 255);
        glStencilOp(GL_KEEP, GL_KEEP, GL_KEEP);
        any_rect(late, &t, 0, 0, W, H, 0, D);
        if (how == KEPT_STENCIL) put(&t, W / 2, 0, W, H, C);
        glDisable(GL_STENCIL_TEST);
    } else {
        any_rect(late, &t, 0, 0, W, H, .5f, A);
        if (how == FIRST_USE) put(&t, 0, 0, W / 2, H, D);
        if (how == PART_CLEAR) put(&t, W / 2, 0, W, H, B);
    }
    no_error("the passes");
    check(&t, "behind the depth of an earlier pass");
    check(&other, "the other target");
}

// ------------------------------------------------------------------ window

static int window(struct target *t) { // a pbuffer takes the same path as a window
    static const EGLint want[] = {EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
                                  EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
                                  EGL_DEPTH_SIZE, 24, EGL_STENCIL_SIZE, 8, EGL_NONE};
    static const EGLint size[] = {EGL_WIDTH, W, EGL_HEIGHT, H, EGL_NONE};
    EGLDisplay d = eglGetCurrentDisplay();
    EGLConfig config;
    EGLint n = 0;
    EGLSurface s = EGL_NO_SURFACE;
    if (eglChooseConfig(d, want, &config, 1, &n) && n) s = eglCreatePbufferSurface(d, config, size);
    if (s == EGL_NO_SURFACE || !eglMakeCurrent(d, s, s, eglGetCurrentContext())) {
        fail("no pbuffer, EGL error 0x%x", eglGetError());
        return 0;
    }
    t->f = &formats[RGBA8];
    t->fbo = 0;
    return 1;
}
static void check_window(struct target *t, int extra, const char *when) {
    static unsigned char got[H][W][4];
    glBindFramebuffer(GL_FRAMEBUFFER, t->fbo);
    memset(got, 0x77, sizeof got);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    no_error(when);
    compare(t, got, 0, extra, when);
}

enum { W_DEPTH, W_LATE, W_STENCIL, W_STENCIL_SWITCH, W_STENCIL_OLD, W_CLEARONLY, WINDOWS };
static const char *const windows[] = {"depth", "late", "stencil", "stencilswitch", "stencilold", "clearonly"};

static void window_depth(int arg) { // the window keeps depth and stencil while other targets are drawn
    static struct target t, other;
    int how = arg / 2, busy = arg % 2;
    if (!make(&other, RGBA8, 0) || !window(&t)) return;
    glEnable(GL_DEPTH_TEST);
    clear(&t, A, 1);
    if (how == W_DEPTH) any_rect(busy, &t, 0, 0, W / 2, H, -.5f, B);
    else any_rect(busy, &t, 0, 0, W, H, -.8f, B);
    if (how != W_DEPTH) {
        rect(&other, 0, 0, W, H, 0, C);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glClearColor(C[0], C[1], C[2], C[3]);
        glClearDepthf(1);
        glClearStencil(how == W_STENCIL || how == W_STENCIL_SWITCH || how == W_STENCIL_OLD);
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        put(&t, 0, 0, W, H, C);
    }
    glDisable(GL_DEPTH_TEST);
    if (how == W_LATE || how == W_STENCIL_OLD) any_rect(busy, &t, 0, 0, W, H, 0, D);
    if (how != W_STENCIL) rect(&other, 0, 0, W, H, 0, C);
    glEnable(GL_DEPTH_TEST);
    if (how == W_STENCIL || how == W_STENCIL_SWITCH || how == W_STENCIL_OLD) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glEnable(GL_SCISSOR_TEST); // of the whole window, and only for depth
        glScissor(0, 0, W, H);
        glClear(GL_DEPTH_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        glEnable(GL_STENCIL_TEST);
        glStencilFunc(GL_EQUAL, 1, 255);
        any_rect(busy, &t, 0, 0, W, H, .5f, A);
        glDisable(GL_STENCIL_TEST);
    } else {
        any_rect(busy, &t, 0, 0, W, H, .5f, A);
        if (how == W_DEPTH) put(&t, 0, 0, W / 2, H, B);
    }
    glDisable(GL_DEPTH_TEST);
    check_window(&t, 0, "the window");
}

// Small changes of a large texture, while the GPU still draws with its earlier contents.
static void patches(int arg) { // 1: also between the draws of one pass, 2: draws to the window
    enum { SIDE = 256 };
    static struct target t[3];
    static unsigned char have[SIDE][SIDE]; // colors of the palette
    int late = arg & 1, in_window = arg >> 1 & 1;
    const struct format *f = &formats[arg / 4];
    unsigned seed = 1;
    for (int i = 0; i < 3; i++)
        if (!(in_window ? window(&t[i]) : make(&t[i], RGBA8, 0))) return;
    GLuint tex, p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform vec2 from;\nout vec4 o;\n"
                                     "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy + from), 0); }\n");
    void *data[4], *all = texels(f, SIDE * SIDE, palette[0]);
    for (int i = 0; i < 4; i++) data[i] = texels(f, 48 * 32, palette[i]);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, f->internal, SIDE, SIDE, 0, f->format, f->type, all);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    no_error("creating the texture");
    memset(have, 0, sizeof have);
    for (int n = 0; n < 30 && !failures; n++) {
        struct target *to = &t[n % 3];
        int fx = n * 37 % (SIDE - W), fy = n * 53 % (SIDE - H);
        clear(to, D, -1);
        for (int half = 0; half < 2; half++) {
            for (int i = 0; i < (half ? late : 3); i++) {
                seed = seed * 1103515245 + 12345;
                int c = (n + i + half) % 4, w = 8 + (seed >> 8 & 31), h = 8 + (seed >> 16 & 15);
                int x = i ? (int)((seed >> 12) % (SIDE - w)) : fx + 10 + n % 16, y = i ? (int)((seed >> 20) % (SIDE - h)) : fy + 5; // the first one is seen
                glTexSubImage2D(GL_TEXTURE_2D, 0, x, y, w, h, f->format, f->type, data[c]);
                for (int k = 0; k < h; k++) memset(&have[y + k][x], c, w);
            }
            int x0 = half * W / 2, x1 = x0 + W / 2;
            glBindTexture(GL_TEXTURE_2D, tex);
            glUseProgram(p);
            glUniform2f(glGetUniformLocation(p, "from"), fx, fy);
            draw_rect(p, x0, 0, x1, H, 0);
            for (int y = 0; y < H; y++)
                for (int x = x0; x < x1; x++)
                    for (int k = 0; k < 4; k++) to->want[y][x][k] = k < f->parts ? palette[have[y + fy][x + fx]][k] : k == 3;
        }
        no_error("the updates");
        if (in_window) check_window(to, f->tol, "the window after updates");
        else if (n % 3 == 2) {
            for (int i = 0; i < 3; i++) check_blended(&t[i], f->tol, "after updates");
            glBindTexture(GL_TEXTURE_2D, tex);
        } else glFlush();
    }
}

// The same, and the next command is an indirect draw into another image.
static void patch_then_indirect(int arg) {
    (void)arg;
    enum { SIDE = 256 };
    static struct target shown, other;
    static const float left[] = {-1, -1, 0, -1, -1, 1, -1, 1, 0, -1, 0, 1};
    static const GLuint call[] = {6, 1, 0, 0};
    const struct format *f = &formats[RGBA8];
    if (!make(&shown, RGBA8, 0) || !make(&other, RGBA8, 0)) return;
    GLuint tex, vao, b[2];
    GLuint show = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                   "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
    GLuint plain = program("#version 310 es\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n",
                           "#version 310 es\nprecision highp float;\nlayout(location = 0) out vec4 o;\nvoid main() { o = vec4(0.4, 0.8, 0.2, 1.0); }\n");
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof left, left, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, b[1]);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof call, call, GL_STATIC_DRAW);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glTexImage2D(GL_TEXTURE_2D, 0, f->internal, SIDE, SIDE, 0, f->format, f->type, texels(f, SIDE * SIDE, A));
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    const float *patch = A;
    for (int n = 0; n < 24 && !failures; n++) {
        clear(&shown, D, -1);
        glBindTexture(GL_TEXTURE_2D, tex);
        draw_rect(show, 0, 0, W, H, 0);
        put(&shown, 0, 0, W, H, A);
        put(&shown, 8, 8, 24, 24, patch);
        clear(&other, B, -1);
        patch = palette[1 + n % 3];
        glTexSubImage2D(GL_TEXTURE_2D, 0, 8, 8, 16, 16, f->format, f->type, texels(f, 16 * 16, patch));
        no_error("the update");
        glUseProgram(plain);
        glBindVertexArray(vao);
        glDrawArraysIndirect(GL_TRIANGLES, 0);
        no_error("the indirect draw");
        put(&other, 0, 0, W / 2, H, C);
        if (n % 4 < 2) continue; // and without a look in between
        check(&other, "the indirect draw");
        check(&shown, "the texture");
    }
}

// Copies between images of any format, with glBlitFramebuffer.
enum { B_FROM, B_INTO, B_SAME, B_UPLOAD, B_BUFFER, B_WINDOW, B_WINDOW_BUFFER, BLITS };
static const char *const blits[] = {"blitfrom-%s",   "blitinto-%s",        "blitsame-%s",         "blitupload-%s",
                                    "blitbuffer-%s", "blitwindow-from-%s", "blitwindow-buffer-%s"};
static void blit_format(int arg) { // the format is that of the source, or for B_INTO of the target
    static struct target from, t;
    int i = arg / BLITS, how = arg % BLITS;
    int source = how == B_INTO ? RGBA8 : i, in_window = how == B_WINDOW || how == B_WINDOW_BUFFER;
    if (in_window ? !window(&t) : !make(&t, how == B_INTO || how == B_SAME ? i : RGBA8, 0)) return;
    if (how == B_BUFFER || how == B_WINDOW_BUFFER ? !make_buffer(&from, source) : !make(&from, source, 0)) return;
    if (how == B_UPLOAD) {
        upload(&from, 0, 0, W, H, A);
        upload(&from, 0, 0, 24, 16, B);
        upload(&from, 40, 48, W, H, C);
    } else {
        clear(&from, A, -1);
        rect(&from, 0, 0, 24, 16, 0, B);
        rect(&from, 40, 48, W, H, 0, C);
    }
    clear(&t, D, -1);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, from.fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    glBlitFramebuffer(2, 2, 22, 14, 8, 20, 48, 44, GL_COLOR_BUFFER_BIT, GL_LINEAR); // all of one color
    no_error("glBlitFramebuffer");
    memcpy(t.want, from.want, sizeof t.want);
    put(&t, 8, 20, 48, 44, B);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++)
            for (int k = from.f->parts; k < 4; k++) t.want[y][x][k] = k == 3;
    if (in_window) check_window(&t, from.f->tol, "after copies to the window");
    else check_blended(&t, from.f->tol, "after the copies");
}

// Fill one level of a texture from another one, as in a chain of bloom passes.
static void between_levels(int how) { // 1: the levels come from glGenerateMipmap, 2: from the small one to the large one, 4: drawn
    static unsigned char got[H][W][4];
    GLuint tex, fbo[2], p = 0;
    if (how & 4)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform float scale;\n"
                             "out vec4 o;\nvoid main() { o = texelFetch(t, ivec2(gl_FragCoord.xy * scale), 0); }\n");
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexStorage2D(GL_TEXTURE_2D, 4, GL_RGBA8, W, H);
    glGenFramebuffers(2, fbo);
    for (int i = 0; i < 2; i++) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, i);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    if (how & 1) glGenerateMipmap(GL_TEXTURE_2D);
    int from = how >> 1 & 1, size = W >> from, to = W >> !from;
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, from);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAX_LEVEL, from);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    for (int n = 0; n < 4 && !failures; n++) {
        const float *a = palette[n], *b = palette[(n + 1) % 4];
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[from]);
        glViewport(0, 0, size, size);
        glClearColor(a[0], a[1], a[2], a[3]);
        glClear(GL_COLOR_BUFFER_BIT);
        flat(b, 0, 0, W / 2, H / 4, 0); // a half by a quarter of the level
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, fbo[!from]);
        if (p) {
            glViewport(0, 0, to, to);
            glUseProgram(p);
            glUniform1f(glGetUniformLocation(p, "scale"), (float)size / to);
            draw_rect(p, 0, 0, W, H, 0);
        } else {
            glBlitFramebuffer(0, 0, size, size, 0, 0, to, to, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        }
        no_error("filling the other level");
        for (int i = 0; i < 2; i++) { // the source has to stay as it was
            int side = W >> i;
            glBindFramebuffer(GL_FRAMEBUFFER, fbo[i]);
            glReadPixels(0, 0, side, side, GL_RGBA, GL_UNSIGNED_BYTE, got);
            no_error("glReadPixels");
            for (int y = 0; y < side; y++)
                for (int x = 0; x < side; x++) {
                    const float *want = x < side / 2 && y < side / 4 ? b : a;
                    const unsigned char *g = (unsigned char *)got + 4 * (y * side + x);
                    for (int k = 0; k < 4; k++)
                        if (abs(g[k] - (int)lroundf(want[k] * 255)) > 1)
                            return fail("level %d in round %d is %d %d %d %d at %d,%d", i, n, g[0], g[1], g[2], g[3], x, y);
                }
        }
    }
}

// Copies from a texture to the window, between other draws of the same frame.
static void blit_window(int how) { // 1: the last draw on the window uses depth, 2: scissored, 4: enlarged and turned over, 8: a source with another format
    static struct target from, t;
    if (!make(&from, how & 8 ? SRGB : RGBA8, 0) || !window(&t)) return;
    for (int n = 0; n < 6 && !failures; n++) {
        const float *a = palette[n % 4], *b = palette[(n + 1) % 4], *c = palette[(n + 2) % 4];
        clear(&from, a, -1);
        rect(&from, 0, 0, 24, 16, 0, b);
        rect(&from, 40, 48, W, H, 0, c);
        clear(&t, D, 1);
        rect(&t, 4, 4, 30, 60, 0, b);
        if (n & 1) glFlush(); // the window has a pass in flight
        int size = how & 4 ? 32 : W;
        int x0 = 0, y0 = 0, x1 = W, y1 = H;
        if (how & 2) {
            glEnable(GL_SCISSOR_TEST);
            glScissor(x0 = 10, y0 = 6, 40, 50);
            x1 = 50, y1 = 56;
        }
        glBindFramebuffer(GL_READ_FRAMEBUFFER, from.fbo);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, t.fbo);
        if (how & 4) glBlitFramebuffer(0, 0, size, size, W, H, 0, 0, GL_COLOR_BUFFER_BIT, GL_NEAREST);
        else glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, n & 2 ? GL_LINEAR : GL_NEAREST);
        no_error("glBlitFramebuffer");
        glDisable(GL_SCISSOR_TEST);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++) {
                int sx = how & 4 ? (W - 1 - x) / 2 : x, sy = how & 4 ? (H - 1 - y) / 2 : y;
                memcpy(t.want[y][x], from.want[sy][sx], sizeof(color));
            }
        if (how & 1) {
            glEnable(GL_DEPTH_TEST);
            rect(&t, 20, 20, 44, 44, 0.5f, C);
            flat(A, 30, 30, 60, 60, 0.75f); // only seen where it is not behind the last one
            for (int y = 30; y < 60; y++)
                for (int x = 30; x < 60; x++)
                    if (x >= 44 || y >= 44) memcpy(t.want[y][x], A, sizeof A);
            glDisable(GL_DEPTH_TEST);
        }
        check_window(&t, from.f->tol - 1, "after a copy to the window");
    }
}

static void crowd(int arg) { // more draws than fit in one job, against a depth buffer in software
    static struct target t, other;
    static float depth[H][W];
    int in_window = arg & 1, busy = arg >> 1 & 1, leaves = arg >> 2 & 1;
    unsigned seed = 7;
    if (!make(&other, RGBA8, 0) || !(in_window ? window(&t) : make(&t, RGBA8, depth_buffer()))) return;
    glEnable(GL_DEPTH_TEST);
    clear(&t, A, 1);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) depth[y][x] = 1;
    for (int n = 0; n < 700; n++) {
        int v[4];
        for (int i = 0; i < 4; i++) seed = seed * 1103515245 + 12345, v[i] = seed >> 16 & 63;
        int x0 = v[0], y0 = v[1], x1 = x0 + 1 + v[2] / 4, y1 = y0 + 1 + v[3] / 4;
        seed = seed * 1103515245 + 12345;
        float z = (seed >> 16 & 255) / 128.f - 1;
        x1 = x1 > W ? W : x1, y1 = y1 > H ? H : y1;
        const float *c = palette[n % 4];
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        static GLuint p;
        if (!p)
            p = program(RECT_VS, busy ? "#version 300 es\nprecision highp float;\nuniform vec4 color;\nuniform int n;\nout vec4 o;\n"
                                        "void main() { vec4 c = vec4(0.0); for (int i = 0; i < n; i++) c += color * 0.25; o = c; }\n"
                                      : PLAIN_FS);
        glUseProgram(p);
        glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
        if (busy) glUniform1i(glGetUniformLocation(p, "n"), 4);
        draw_rect(p, x0, y0, x1, y1, z);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
                if (z * .5f + .5f <= depth[y][x]) {
                    depth[y][x] = z * .5f + .5f;
                    memcpy(t.want[y][x], c, sizeof(color));
                }
        if (leaves && n % 90 == 89) {
            glDisable(GL_DEPTH_TEST);
            rect(&other, 0, 0, W, H, 0, D);
            glEnable(GL_DEPTH_TEST);
        }
    }
    glDisable(GL_DEPTH_TEST);
    if (in_window) check_window(&t, 0, "after many draws");
    else check(&t, "after many draws");
}

// Squares over a whole target as large as a screen, each one step brighter.
// The GPU lists them in many bins, which takes several megabytes.
static void layers(int draws) { // 0: one draw with an instance for each square
    enum { WIDTH = 1024, HEIGHT = 768, N = 150 };
    static const float corners[6][2] = {{0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1}};
    static float v[N][6][2];
    static unsigned char got[HEIGHT][WIDTH][4];
    GLuint t, b, vao, p = program(RECT_VS, PLAIN_FS);
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, WIDTH, HEIGHT);
    framebuffer(t, 0);
    glViewport(0, 0, WIDTH, HEIGHT);
    for (int i = 0; i < N; i++) memcpy(v[i], corners, sizeof corners);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "rect"), -1, -1, 1, 1);
    glUniform4f(glGetUniformLocation(p, "color"), 1 / 255.f, 1 / 255.f, 1 / 255.f, 1 / 255.f);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_BLEND);
    glBlendFunc(GL_ONE, GL_ONE);
    for (int i = 0; i < draws; i++) glDrawArrays(GL_TRIANGLES, i * (6 * N / draws), 6 * N / draws);
    if (!draws) glDrawArraysInstanced(GL_TRIANGLES, 0, 6, N);
    glDisable(GL_BLEND);
    glReadPixels(0, 0, WIDTH, HEIGHT, GL_RGBA, GL_UNSIGNED_BYTE, got);
    int wrong = 0, first = 0;
    for (int i = 0; i < WIDTH * HEIGHT * 4; i++)
        if (((unsigned char *)got)[i] != N && !wrong++) first = i;
    if (wrong) fail("%d values wrong, first at %d,%d: %d instead of %d", wrong, first / 4 % WIDTH, first / 4 / WIDTH, got[0][0][first], N);
}

// ----------------------------------------------------------------- shaders

static void vertex_id(int how) { // a shader without attributes covers one quarter per draw
    static struct target t;
    GLuint p = program("#version 300 es\nuniform vec4 rect;\nuniform int first;\n"
                       "void main() { int i = gl_VertexID - first;\n"
                       "  vec2 c = vec2(i == 1 || i == 3 || i == 4, i == 2 || i == 4 || i == 5);\n"
                       "  gl_Position = vec4(mix(rect.xy, rect.zw, c), 0.0, 1.0); }\n", PLAIN_FS);
    static const GLushort list[2][6] = {{0, 1, 2, 3, 4, 5}, {70, 71, 72, 73, 74, 75}};
    GLuint vao, indices;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &indices);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STATIC_DRAW);
    glUseProgram(p);
    for (int k = 0; k < 4; k++) {
        int x = k % 2 * W / 2, y = k / 2 * H / 2, second = k / 2;
        int first = how == 0 ? 0 : how == 1 ? 9 * k : second ? 70 : 0;
        glUniform4f(glGetUniformLocation(p, "rect"), x * 2.f / W - 1, y * 2.f / H - 1, (x + W / 2) * 2.f / W - 1,
                    (y + H / 2) * 2.f / H - 1);
        glUniform1i(glGetUniformLocation(p, "first"), first);
        glUniform4fv(glGetUniformLocation(p, "color"), 1, palette[k]);
        if (how < 2) glDrawArrays(GL_TRIANGLES, first, 6);
        else glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, (void *)(sizeof *list * second));
        put(&t, x, y, x + W / 2, y + H / 2, palette[k]);
    }
    no_error("drawing");
    check(&t, "from gl_VertexID");
}

static void both_ids(int how) { // corners from gl_VertexID, quarters from gl_InstanceID
    static struct target t;
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 zero;\nlayout(location = 1) in vec4 paint;\n"
                       "uniform int first;\nout vec4 tint;\n"
                       "void main() { int i = gl_VertexID - first;\n"
                       "  vec2 c = vec2(i == 1 || i == 3 || i == 4, i == 2 || i == 4 || i == 5);\n"
                       "  tint = paint + zero.x; gl_Position = vec4(c - 1.0 + zero + vec2(gl_InstanceID & 1, gl_InstanceID >> 1), 0.0, 1.0); }\n",
                       "#version 300 es\nprecision highp float;\nin vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
    static const GLfloat zeros[64][2];
    static const GLubyte strip[] = {40, 41, 42, 255, 43, 44, 45};
    GLuint vao, buffers[3];
    int first = how == 0 ? 0 : 40;
    color all[4];
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    for (int k = 0; k < 4; k++) memcpy(all[k], palette[k], sizeof all[k]);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, buffers);
    glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof zeros, zeros, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    glEnableVertexAttribArray(0);
    glBindBuffer(GL_ARRAY_BUFFER, buffers[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof all, all, GL_STATIC_DRAW);
    glVertexAttribPointer(1, 4, GL_FLOAT, 0, 0, 0);
    glVertexAttribDivisor(1, 1);
    glEnableVertexAttribArray(1);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "first"), first);
    if (glGetAttribLocation(p, "gl_VertexID") != -1) fail("gl_VertexID has a location");
    no_error("asking for the location of gl_VertexID");
    if (how == 2) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffers[2]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof strip, strip, GL_STATIC_DRAW);
        glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
        glDrawElementsInstanced(GL_TRIANGLE_STRIP, 7, GL_UNSIGNED_BYTE, 0, 4);
    } else {
        glDrawArraysInstanced(GL_TRIANGLES, first, 6, 4);
    }
    for (int k = 0; k < 4; k++) put(&t, k % 2 * W / 2, k / 2 * H / 2, (k % 2 + 1) * W / 2, (k / 2 + 1) * H / 2, palette[k]);
    no_error("drawing");
    check(&t, "from both numbers");
}

static void instance_id(int indexed) { // four quarters in one draw
    static struct target t;
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nflat out int n;\n"
                       "void main() { n = gl_InstanceID;\n"
                       "  gl_Position = vec4(p - 1.0 + vec2(n & 1, n >> 1), 0.0, 1.0); }\n",
                       "#version 300 es\nprecision highp float;\nflat in int n;\nuniform vec4 colors[4];\nout vec4 o;\n"
                       "void main() { o = colors[n]; }\n");
    static const GLubyte list[] = {0, 1, 2, 2, 1, 3};
    GLuint indices;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "colors"), 4, palette[0]);
    color all[4];
    for (int k = 0; k < 4; k++) memcpy(all[k], palette[k], sizeof all[k]);
    glUniform4fv(glGetUniformLocation(p, "colors"), 4, all[0]);
    glBindVertexArray(unit_square());
    if (indexed) {
        glGenBuffers(1, &indices);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, indices);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STATIC_DRAW);
        glDrawElementsInstanced(GL_TRIANGLES, 6, GL_UNSIGNED_BYTE, 0, 4);
    } else {
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 4);
    }
    for (int k = 0; k < 4; k++) put(&t, k % 2 * W / 2, k / 2 * H / 2, (k % 2 + 1) * W / 2, (k / 2 + 1) * H / 2, palette[k]);
    no_error("drawing");
    check(&t, "from gl_InstanceID");
}

// The numbers of a draw come from a buffer. A quarter of the target has room
// for four instances, but not every command draws all of them.
enum { I_ELEMENTS = 1, I_REWRITTEN = 2, I_DISPATCHED = 4 };
static void indirect(int how) {
    enum { FIRST = 6, BASE = 4 };
    static struct target t;
    static const float corners[] = {0, 0, 1, 0, 0, 1, 1, 1};
    static const char fill[] = // one of the few forms that this driver accepts
        "#version 310 es\nprecision highp int;\nlayout(local_size_x = 5) in;\nlayout(location = 0) uniform uint c;\n"
        "layout(location = 1) uniform uint m;\nlayout(location = 2) uniform uint n;\nlayout(location = 3) uniform uint d;\n"
        "layout(std430, binding = 0) writeonly buffer Output { uint value[]; } dst;\n"
        "void main() { uint i = gl_GlobalInvocationID.x;\n"
        "  dst.value[i] = (4u - i) * (c + i * (m + (i - 1u) * (n - (i - 2u) * d))); }\n";
    static const GLuint terms[2][2][2] = { // of two or four instances, with an offset of the vertices or without one
        {{0xaaaaaaac, 0x55555556}, {0x55555556, 0xaaaaaaab}}, {{0xaaaaaaac, 0xaaaaaaac}, {0x55555556, 1}}};
    int elements = how & I_ELEMENTS, base = elements ? BASE : 0;
    float vertices[FIRST + 4][2];
    GLuint commands[4][6], vao, b[3], tex, writer = 0;
    color all[4];
    GLuint p = program("#version 310 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform int n;\nflat out int which;\n"
                       "void main() { which = (n + gl_InstanceID) & 3;\n"
                       "  gl_Position = vec4(mix(rect.xy, rect.zw, vec2((p.x + float(gl_InstanceID)) / 4.0, p.y)), 0.0, 1.0); }\n",
                       "#version 310 es\nprecision highp float;\nuniform highp sampler2D t;\nflat in int which;\nout vec4 o;\n"
                       "void main() { o = texelFetch(t, ivec2(which, 0), 0); }\n");
    if (how & I_DISPATCHED) {
        GLuint s = glCreateShader(GL_COMPUTE_SHADER);
        const char *text = fill;
        GLint ok;
        glShaderSource(s, 1, &text, 0);
        glCompileShader(s);
        glAttachShader(writer = glCreateProgram(), s);
        glLinkProgram(writer);
        glGetProgramiv(writer, GL_LINK_STATUS, &ok);
        char log[200] = "";
        glGetShaderInfoLog(s, sizeof log, 0, log);
        if (!ok) fail("the compute shader does not link: %s", log);
    }
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    for (int k = 0; k < 4; k++) memcpy(all[k], palette[k], sizeof all[k]);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, 4, 1, 0, GL_RGBA, GL_FLOAT, all);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    for (int i = 0; i < FIRST + 4; i++) { // what no command asks for would cover everything
        int c = i - (elements ? BASE : FIRST);
        for (int j = 0; j < 2; j++) vertices[i][j] = c >= 0 && c < 4 ? corners[2 * c + j] : 9.f * (i % 3 == j) - 4;
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof vertices, vertices, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    glEnableVertexAttribArray(0);
    for (int k = 0; k < 4; k++) {
        GLuint one[] = {4, k & 1 ? 4 : 2, FIRST, base, 0, 0xffffffff};
        memcpy(commands[k], one, sizeof one);
    }
    glBindBuffer(GL_DRAW_INDIRECT_BUFFER, b[1]);
    glBufferData(GL_DRAW_INDIRECT_BUFFER, sizeof commands, commands, GL_DYNAMIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[2]);
    for (int k = 0; k < 4; k++) {
        int x = k % 2 * W / 2, y = k / 2 * H / 2, one = how & (I_REWRITTEN | I_DISPATCHED), wide = k % 3;
        void *at = (void *)(one ? 0 : k * sizeof *commands);
        if (how & I_DISPATCHED) {
            GLuint n = terms[!elements][k & 1][0], c[] = {1, 1 - n, n, terms[!elements][k & 1][1]};
            glUseProgram(writer);
            for (int i = 0; i < 4; i++) glUniform1ui(i, c[i]);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b[1]);
            glDispatchCompute(1, 1, 1);
            glMemoryBarrier(GL_COMMAND_BARRIER_BIT);
        } else if (one) {
            glBufferSubData(GL_DRAW_INDIRECT_BUFFER, 0, sizeof *commands, commands[k]);
        }
        glUseProgram(p);
        glUniform4f(glGetUniformLocation(p, "rect"), x * 2.f / W - 1, y * 2.f / H - 1, (x + W / 2) * 2.f / W - 1,
                    (y + H / 2) * 2.f / H - 1);
        glUniform1i(glGetUniformLocation(p, "n"), k);
        if (elements) {
            unsigned char list[4 * (FIRST + 4)] = {0};
            for (int i = 0; i < 4; i++) {
                if (wide == 0) list[FIRST + i] = i;
                else if (wide == 1) ((GLushort *)list)[FIRST + i] = i;
                else ((GLuint *)list)[FIRST + i] = i;
            }
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STREAM_DRAW);
            glDrawElementsIndirect(GL_TRIANGLE_STRIP, GL_UNSIGNED_BYTE + 2 * wide, at);
        } else {
            glDrawArraysIndirect(GL_TRIANGLE_STRIP, at);
        }
        for (int j = 0; j < (k & 1 ? 4 : 2); j++) put(&t, x + j * W / 8, y, x + (j + 1) * W / 8, y + H / 2, palette[(k + j) & 3]);
    }
    no_error("drawing");
    check(&t, "with the numbers of a buffer");
}

// Draws whose vertices and indices are new each time, in the ways that programs
// hand them over.
enum { V_SUBDATA, V_DATA, V_MAP, V_MAPWHOLE, V_RING, V_RINGMAP, V_ROUND, V_NEW, V_CLIENT, V_CLIENTINDEX, V_KEPT, V_WAYS };
static const char *const stream_ways[] = {"subdata", "data", "map", "mapwhole", "ring", "ringmap", "round", "new", "client", "clientindex", "kept"};
enum { V_ARRAYS, V_BYTES, V_SHORTS, V_INTS, V_STRIP, V_KINDS };
static const char *const stream_kinds[] = {"arrays", "bytes", "shorts", "ints", "strip"};
enum { V_CONSTANT = 1, V_APART = 2, V_LAYOUTS };
static const char *const stream_layouts[] = {"", "-constant", "-apart"};
static const int stream_sizes[] = {1, 10, 60}; // squares of a draw
enum { V_SIZES = 3, STREAMS = V_WAYS * V_KINDS * V_LAYOUTS * V_SIZES, V_ROOM = 1 << 15 };

struct stream { // a buffer, or memory of the application
    GLenum target;
    GLuint b;
    int head;
    const char *at; // what to pass to the draw or as a pointer
    char *memory;
};
static void hand_over(struct stream *s, int way, const void *data, int bytes) {
    if (way == V_CLIENT || (way == V_CLIENTINDEX && s->target == GL_ELEMENT_ARRAY_BUFFER)) {
        if (!s->memory) s->memory = malloc(V_ROOM);
        memcpy(s->memory, data, bytes);
        s->at = s->memory;
        glBindBuffer(s->target, 0);
        return;
    }
    if (way == V_NEW) {
        glDeleteBuffers(1, &s->b);
        s->b = 0;
    }
    int whole = way == V_DATA || way == V_NEW || way == V_KEPT;
    if (!s->b) {
        glGenBuffers(1, &s->b);
        glBindBuffer(s->target, s->b);
        if (!whole) glBufferData(s->target, way == V_MAPWHOLE ? bytes : V_ROOM, 0, GL_DYNAMIC_DRAW);
    }
    glBindBuffer(s->target, s->b);
    int ring = way == V_RING || way == V_RINGMAP || way == V_ROUND;
    if (ring && s->head + bytes > V_ROOM) { // back to the start, where only V_ROUND finds the old contents
        if (way != V_ROUND) glBufferData(s->target, V_ROOM, 0, GL_DYNAMIC_DRAW);
        s->head = 0;
    }
    int from = ring ? s->head : 0;
    s->head += (bytes + 15) & ~15;
    s->at = (const char *)(size_t)from;
    if (whole) glBufferData(s->target, bytes, data, way == V_DATA ? GL_STREAM_DRAW : GL_STATIC_DRAW);
    else if (way == V_SUBDATA || way == V_RING || way == V_ROUND) glBufferSubData(s->target, from, bytes, data);
    else {
        void *m = glMapBufferRange(s->target, from, bytes, GL_MAP_WRITE_BIT | (way == V_MAPWHOLE ? GL_MAP_INVALIDATE_BUFFER_BIT : GL_MAP_INVALIDATE_RANGE_BIT | (ring ? GL_MAP_UNSYNCHRONIZED_BIT : 0)));
        if (!m) fail("glMapBufferRange returns nothing, GL error 0x%x", glGetError());
        memcpy(m, data, bytes);
        if (!glUnmapBuffer(s->target)) fail("glUnmapBuffer fails");
    }
}
static void streamed(int arg) {
    int way = arg % V_WAYS, kind = arg / V_WAYS % V_KINDS, layout = arg / V_WAYS / V_KINDS % V_LAYOUTS;
    int size = stream_sizes[arg / V_WAYS / V_KINDS / V_LAYOUTS], corners = kind == V_ARRAYS ? 6 : 4;
    enum { SIDE = 16, SQUARES = SIDE * SIDE };
    struct vertex { float p[2]; unsigned char c[4]; } mixed[SQUARES * 6];
    float places[SQUARES * 6][2];
    unsigned char colors[SQUARES * 6][4], bytes[SQUARES * 6];
    unsigned short shorts[SQUARES * 6];
    unsigned ints[SQUARES * 6];
    static struct target t;
    struct stream s[3] = {{.target = GL_ARRAY_BUFFER}, {.target = GL_ARRAY_BUFFER}, {.target = GL_ELEMENT_ARRAY_BUFFER}};
    GLuint vao = 0, p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nout vec4 tint;\n"
                                "void main() { tint = c; gl_Position = vec4(p / 32.0 - 1.0, 0.0, 1.0); }\n",
                                "#version 300 es\nprecision highp float;\nin vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
    if (!make(&t, RGBA8, 0)) return;
    if (way != V_CLIENT && way != V_CLIENTINDEX) glGenVertexArrays(1, &vao); // only the array object 0 takes pointers
    glBindVertexArray(vao);
    glEnableVertexAttribArray(0);
    if (layout == V_CONSTANT) glDisableVertexAttribArray(1); else glEnableVertexAttribArray(1);
    for (int round = 0; round < 3; round++) {
        clear(&t, D, -1);
        glUseProgram(p);
        glBindVertexArray(vao);
        for (int first = 0; first < SQUARES; first += size) {
            static const int order[6] = {0, 1, 2, 2, 1, 3};
            int n = 0, squares = SQUARES - first < size ? SQUARES - first : size;
            for (int i = 0; i < squares; i++) {
                int at = first + i, x = at % SIDE * 4, y = at / SIDE * 4;
                const float *c = palette[((layout == V_CONSTANT ? first : at) * 7 / 3 + round) % 3];
                for (int k = 0; k < corners; k++, n++) {
                    int j = corners == 6 ? order[k] : k;
                    mixed[n] = (struct vertex){{x + (j & 1) * 4, y + (j >> 1) * 4}, {0}};
                    for (int m = 0; m < 4; m++) mixed[n].c[m] = lroundf(c[m] * 255);
                    memcpy(places[n], mixed[n].p, sizeof *places);
                    memcpy(colors[n], mixed[n].c, sizeof *colors);
                }
                for (int k = 0; k < 6; k++) bytes[6 * i + k] = shorts[6 * i + k] = ints[6 * i + k] = 4 * i + order[k];
                put(&t, x, y, x + 4, y + 4, c);
                if (layout == V_CONSTANT) glVertexAttrib4fv(1, c);
            }
            if (layout == V_APART) {
                hand_over(s, way, places, n * sizeof *places);
                glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, s->at);
                hand_over(s + 1, way, colors, n * sizeof *colors);
                glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, 0, s[1].at);
            } else {
                hand_over(s, way, mixed, n * sizeof *mixed);
                glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *mixed, s->at);
                if (!layout) glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *mixed, s->at + 8);
            }
            int count = 6 * squares;
            if (kind == V_BYTES) hand_over(s + 2, way, bytes, count);
            else if (kind == V_SHORTS) hand_over(s + 2, way, shorts, 2 * count);
            else if (kind == V_INTS) hand_over(s + 2, way, ints, 4 * count);
            for (int times = way == V_KEPT ? 20 : 1; times; times--) { // often enough to be worth a buffer of its own
                if (kind == V_ARRAYS) glDrawArrays(GL_TRIANGLES, 0, n);
                else if (kind == V_STRIP) glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
                else glDrawElements(GL_TRIANGLES, count, kind == V_BYTES ? GL_UNSIGNED_BYTE : kind == V_SHORTS ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT, s[2].at);
            }
        }
        no_error("drawing");
        check(&t, round ? "in a later round" : "in the first round");
    }
}

static void patched(int how) { // changes parts of a buffer and draws other parts of it; 1: with indices, 2: maps the parts
    enum { SIDE = 16, SQUARES = SIDE * SIDE };
    static struct target t;
    struct vertex { float p[2]; unsigned char c[4]; } all[SQUARES][6];
    unsigned ints[SQUARES][6], seed = 5;
    int shown[SQUARES], now[SQUARES];
    GLuint vao, b[2], p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nout vec4 tint;\n"
                                  "void main() { tint = c; gl_Position = vec4(p / 32.0 - 1.0, 0.0, 1.0); }\n",
                                  "#version 300 es\nprecision highp float;\nin vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    if (!make(&t, RGBA8, 0)) return;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
    for (int i = 0; i < SQUARES; i++) {
        static const int order[6] = {0, 1, 2, 2, 1, 3};
        shown[i] = -1, now[i] = 0;
        for (int k = 0; k < 6; k++) {
            all[i][k] = (struct vertex){{(i % SIDE + (order[k] & 1)) * 4, (i / SIDE + (order[k] >> 1)) * 4}, {0}};
            for (int m = 0; m < 4; m++) all[i][k].c[m] = lroundf(A[m] * 255);
            ints[i][k] = 6 * i + k;
        }
    }
    glBufferData(GL_ARRAY_BUFFER, sizeof all, all, GL_DYNAMIC_DRAW);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof ints, ints, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof **all, 0);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof **all, (void *)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    clear(&t, D, -1);
    for (int step = 1; step <= 600; step++) {
        int n = 1 + RANDOM(step % 3 ? 20 : 120), first = RANDOM(SQUARES - n + 1), k = RANDOM(3), bytes = n * sizeof *all;
        for (int i = first; i < first + n; i++) {
            now[i] = k;
            for (int v = 0; v < 6; v++) for (int m = 0; m < 4; m++) all[i][v].c[m] = lroundf(palette[k][m] * 255);
        }
        if (how & 2) {
            void *m = glMapBufferRange(GL_ARRAY_BUFFER, first * sizeof *all, bytes, GL_MAP_WRITE_BIT | (step % 2 ? GL_MAP_INVALIDATE_RANGE_BIT : 0));
            if (!m) fail("glMapBufferRange returns nothing, GL error 0x%x", glGetError());
            memcpy(m, all + first, bytes);
            glUnmapBuffer(GL_ARRAY_BUFFER);
        } else glBufferSubData(GL_ARRAY_BUFFER, first * sizeof *all, bytes, all + first);
        n = 1 + RANDOM(step % 4 ? 30 : SQUARES), first = RANDOM(SQUARES - n + 1);
        glUseProgram(p);
        glBindVertexArray(vao);
        if (how & 1) glDrawElements(GL_TRIANGLES, 6 * n, GL_UNSIGNED_INT, (void *)(first * sizeof *ints));
        else glDrawArrays(GL_TRIANGLES, 6 * first, 6 * n);
        for (int i = first; i < first + n; i++) shown[i] = now[i];
        if (step % 60) continue;
        no_error("drawing");
        for (int i = 0; i < SQUARES; i++)
            if (shown[i] >= 0) put(&t, i % SIDE * 4, i / SIDE * 4, i % SIDE * 4 + 4, i / SIDE * 4 + 4, palette[shown[i]]);
        check(&t, "after some steps");
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    }
#undef RANDOM
}

// Draws that read one part of the same buffers after the other, with whatever
// changes between them: the shape, the indices, the texture, a uniform, the
// window, the program, the pointers, or the contents of the buffers.
enum { PT_QUADS, PT_TRIANGLES, PT_LINES, PT_POINTS, PT_REGIONS, PT_BYTES = PT_REGIONS, PT_SHAPES = PT_BYTES + 3 };
enum { PT_SIDE = 16, PT_SQUARES = PT_SIDE * PT_SIDE, PT_FEW = 64, PT_SHIFT = 3 };
static const int part_corners[PT_REGIONS] = {4, 6, 8, 1}, part_start[PT_REGIONS] = {0, 4 * PT_SQUARES, 10 * PT_SQUARES, 18 * PT_SQUARES};
static struct { // what is in the buffers, and which place and color each square has
    struct vertex { float p[2]; unsigned char c[4]; } all[19 * PT_SQUARES + PT_SHIFT];
    unsigned char bytes[6 * PT_FEW];
    unsigned short shorts[6 * PT_SQUARES];
    unsigned ints[6 * PT_SQUARES];
    int place[PT_REGIONS][PT_SQUARES], shade[PT_REGIONS][PT_SQUARES], quad[3][PT_SQUARES];
} part;
static const unsigned char part_shades[3][4] = {{255, 255, 255, 255}, {102, 255, 204, 255}, {255, 51, 153, 255}};
static void part_vertices(int region, int i) { // of the square `i` of this shape
    static const int order[6] = {0, 1, 2, 2, 1, 3};
    float x = part.place[region][i] % PT_SIDE * 4, y = part.place[region][i] / PT_SIDE * 4;
    for (int k = 0; k < part_corners[region]; k++) {
        struct vertex *v = &part.all[part_start[region] + i * part_corners[region] + k];
        int j = region == PT_TRIANGLES ? order[k] : k;
        if (region == PT_POINTS) v->p[0] = x + 2, v->p[1] = y + 2;
        else if (region == PT_LINES) v->p[0] = x + k % 2 * 4, v->p[1] = y + k / 2 + .5f;
        else v->p[0] = x + (j & 1) * 4, v->p[1] = y + (j >> 1) * 4;
        memcpy(v->c, part_shades[part.shade[region][i]], 4);
    }
}
static void part_indices(int type, int i) {
    static const int order[6] = {0, 1, 2, 2, 1, 3};
    for (int k = 0; k < 6; k++) {
        int v = 4 * part.quad[type][i] + order[k];
        if (type == 0) part.bytes[6 * i + k] = v; else if (type == 1) part.shorts[6 * i + k] = v; else part.ints[6 * i + k] = v;
    }
}
static void mixed_parts(int seed_) {
    enum { TEXTURES = 6, DRAWS = 70 };
    static const GLenum modes[PT_REGIONS] = {GL_TRIANGLE_STRIP, GL_TRIANGLES, GL_LINES, GL_POINTS};
    static const int lists[3] = {0, 6 * PT_FEW, 6 * PT_FEW + 12 * PT_SQUARES};
    static const float tints[3][4] = {{1, 1, 1, 1}, {.4f, 1, .8f, 1}, {.2f, .6f, 1, 1}};
    static const color more[3] = {{1, .2f, 0, 1}, {0, .4f, 1, 1}, {.8f, 1, .2f, 1}};
    static struct target t;
    unsigned seed = 77 + seed_;
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    GLuint vao[2], b[2], tex[TEXTURES], drawn, p[2];
    color colors[TEXTURES];
    const char *vs = "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nout vec4 shade;\n"
                     "void main() { shade = c; gl_Position = vec4(p / 32.0 - 1.0, 0.0, 1.0);";
    for (int i = 0; i < 2; i++) {
        char text[2][400];
        snprintf(text[0], sizeof *text, "%s%s }\n", vs, i ? "" : " gl_PointSize = 4.0;");
        snprintf(text[1], sizeof *text, "#version 300 es\nprecision highp float;\nuniform sampler2D t;\nuniform vec4 tint;\nin vec4 shade;\nout vec4 o;\n"
                                        "void main() { o = texture(t, vec2(0.5))%s * tint * shade; }\n", i ? ".gbra" : "");
        p[i] = program(text[0], text[1]);
    }
    if (!make(&t, RGBA8, 0)) return;
    for (int i = 0; i < TEXTURES; i++) {
        memcpy(colors[i], i < 4 ? palette[i] : more[i - 4], sizeof(color));
        tex[i] = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
        void *data = texels(&formats[RGBA8], W * H, colors[i]);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, data);
        free(data);
    }
    drawn = framebuffer(tex[0], 0);
    for (int i = 0; i < PT_SQUARES; i++) {
        for (int r = 0; r < PT_REGIONS; r++) part.place[r][i] = i, part.shade[r][i] = 0, part_vertices(r, i);
        for (int k = 0; k < 3; k++) if (k || i < PT_FEW) part.quad[k][i] = i, part_indices(k, i);
    }
    glGenVertexArrays(2, vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof part.all, part.all, GL_DYNAMIC_DRAW);
    for (int i = 0; i < 2; i++) { // the second one starts a few vertices later
        glBindVertexArray(vao[i]);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
        glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *part.all, (void *)(i * PT_SHIFT * sizeof *part.all));
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *part.all, (void *)(i * PT_SHIFT * sizeof *part.all + 8));
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
    }
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, lists[2] + sizeof part.ints, 0, GL_DYNAMIC_DRAW);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 0, sizeof part.bytes, part.bytes);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, lists[1], sizeof part.shorts, part.shorts);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, lists[2], sizeof part.ints, part.ints);
    clear(&t, D, -1);
    for (int round = 0; round < 4; round++) {
        int now = 0, tint[2] = {0, 0}, image = 0, cut[4] = {0, 0, PT_SIDE, PT_SIDE};
        if (round) { // another pass draws one of the textures
            memcpy(colors[0], palette[round], sizeof(color));
            glBindFramebuffer(GL_FRAMEBUFFER, drawn);
            glClearColor(colors[0][0], colors[0][1], colors[0][2], colors[0][3]);
            glClear(GL_COLOR_BUFFER_BIT);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glScissor(0, 0, W, H);
        glEnable(GL_SCISSOR_TEST);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex[0]);
        glBindVertexArray(vao[0]);
        glBindBuffer(GL_ARRAY_BUFFER, b[0]);
        for (int i = 0; i < 2; i++) {
            glUseProgram(p[i]);
            glUniform4fv(glGetUniformLocation(p[i], "tint"), 1, tints[0]);
        }
        glUseProgram(p[0]);
        for (int step = 0; step < DRAWS; step++) {
            if (RANDOM(10) < 6) glBindTexture(GL_TEXTURE_2D, tex[image = RANDOM(seed_ % 2 ? 3 : TEXTURES)]);
            if (RANDOM(10) < 2) glUseProgram(p[now = !now]);
            if (RANDOM(10) < 3) glUniform4fv(glGetUniformLocation(p[now], "tint"), 1, tints[tint[now] = RANDOM(3)]);
            if (RANDOM(12) == 0) {
                for (int k = 0; k < 2; k++) cut[k] = RANDOM(PT_SIDE / 2), cut[k + 2] = cut[k] + 1 + RANDOM(PT_SIDE - cut[k]);
                glScissor(cut[0] * 4, cut[1] * 4, (cut[2] - cut[0]) * 4, (cut[3] - cut[1]) * 4);
            }
            if (RANDOM(8) == 0) { // some squares move and change their colors
                int r = RANDOM(PT_REGIONS), n = 1 + RANDOM(20), first = RANDOM(PT_SQUARES - n + 1), from = part_start[r] + first * part_corners[r];
                for (int i = first; i < first + n; i++) part.place[r][i] = RANDOM(PT_SQUARES), part.shade[r][i] = RANDOM(3), part_vertices(r, i);
                glBufferSubData(GL_ARRAY_BUFFER, from * sizeof *part.all, n * part_corners[r] * sizeof *part.all, part.all + from);
            }
            if (RANDOM(12) == 0) { // or lists name others
                int type = RANDOM(3), most = type ? PT_SQUARES : PT_FEW, n = 1 + RANDOM(20), first = RANDOM(most - n + 1), wide = 6 << type;
                for (int i = first; i < first + n; i++) part.quad[type][i] = RANDOM(most), part_indices(type, i);
                const char *from = type == 0 ? (void *)part.bytes : type == 1 ? (void *)part.shorts : (void *)part.ints;
                glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, lists[type] + first * wide, n * wide, from + first * wide);
            }
            if (RANDOM(50) == 0) glFlush();
            int shape = RANDOM(PT_SHAPES), type = shape - PT_BYTES, most = shape == PT_BYTES ? PT_FEW : PT_SQUARES, twice = RANDOM(12) == 0;
            if (shape == PT_POINTS && now) shape = PT_LINES; // the other program has no size
            int n = shape == PT_QUADS ? 1 : 1 + RANDOM(step % 5 ? 12 : 60), first = RANDOM(most - n + 1), later = shape < PT_REGIONS && RANDOM(4) == 0;
            glBindVertexArray(vao[later]);
            if (shape < PT_REGIONS) {
                int from = part_start[shape] + first * part_corners[shape] - later * PT_SHIFT, count = n * part_corners[shape];
                if (from < 0) from += PT_SHIFT, glBindVertexArray(vao[0]);
                if (twice) glDrawArraysInstanced(modes[shape], from, count, 2); else glDrawArrays(modes[shape], from, count);
            } else {
                void *at = (void *)(size_t)(lists[type] + first * (6 << type));
                GLenum wide = type == 0 ? GL_UNSIGNED_BYTE : type == 1 ? GL_UNSIGNED_SHORT : GL_UNSIGNED_INT;
                if (twice) glDrawElementsInstanced(GL_TRIANGLES, 6 * n, wide, at, 2); else glDrawElements(GL_TRIANGLES, 6 * n, wide, at);
            }
            for (int i = first; i < first + n; i++) {
                int r = shape < PT_REGIONS ? shape : PT_QUADS, one = shape < PT_REGIONS ? i : part.quad[type][i];
                int x = part.place[r][one] % PT_SIDE, y = part.place[r][one] / PT_SIDE;
                color c;
                for (int k = 0; k < 4; k++) c[k] = colors[image][now && k < 3 ? (k + 1) % 3 : k] * tints[tint[now]][k] * part_shades[part.shade[r][one]][k] / 255;
                if (x >= cut[0] && x < cut[2] && y >= cut[1] && y < cut[3]) put(&t, 4 * x, 4 * y, 4 * x + 4, 4 * y + 4, c);
            }
        }
        glDisable(GL_SCISSOR_TEST);
        no_error("drawing");
        check(&t, round ? "in a later pass" : "in the first pass");
    }
#undef RANDOM
}

// Colors with ten bits. The checks of all formats only see eight of them.
enum { TEN = 8 };
static GLuint ten_word(int k) { // different ones for all pixels of the target
    return (k & 1023) | (GLuint)((k * 7 + 5) & 1023) << 10 | (GLuint)(k * 3 / 4 & 1023) << 20 | (GLuint)(k * 5 >> 3) << 30;
}
static int ten_near(GLuint a, GLuint b, int most) {
    for (int i = 0; i < 4; i++) if (abs((int)(a >> 10 * i & 1023) - (int)(b >> 10 * i & 1023)) > (i == 3 ? 0 : most)) return 0;
    return 1;
}
static void ten_check(GLuint fbo, int w, int h, const GLuint *want, int most, const char *when) {
    static GLuint got[H * W];
    GLint format, type;
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_FORMAT, &format);
    glGetIntegerv(GL_IMPLEMENTATION_COLOR_READ_TYPE, &type);
    if (format != GL_RGBA || (type != GL_UNSIGNED_INT_2_10_10_10_REV && type != GL_UNSIGNED_BYTE)) fail("the driver wants to read 0x%x, 0x%x", format, type);
    memset(got, 0x55, sizeof got);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, got);
    no_error(when);
    for (int i = 0; i < w * h; i++)
        if (!ten_near(got[i], want[i], most)) fail("%s, texel %d,%d is 0x%08x instead of 0x%08x", when, i % w, i / w, got[i], want[i]);
}
static GLuint ten_drawer(void) { // draws `ten_word`
    return program(RECT_VS, "#version 300 es\nprecision highp float;\nprecision highp int;\nout vec4 o;\n"
                            "void main() { int k = int(gl_FragCoord.x) + 64 * int(gl_FragCoord.y);\n"
                            "  o = vec4(ivec4(k & 1023, k * 7 + 5 & 1023, k * 3 / 4 & 1023, k * 5 >> 3 & 3)) / vec4(1023, 1023, 1023, 3); }\n");
}
enum { TEN_DRAWN, TEN_UPLOADED, TEN_PATCHED, TEN_BUFFER, TEN_SAMPLED, TEN_BLENDED, TEN_MIPMAP, TEN_DRAWNMIPMAP, TEN_NARROWMIPMAP, TEN_COPIED, TEN_WAYS };
static const char *const ten_ways[] = {"drawn", "uploaded", "patched", "renderbuffer", "sampled", "blended", "mipmap", "drawn-mipmap", "narrow-mipmap", "copied"};
static void ten_bits(int way) {
    static struct target t;
    static GLuint words[H * W], small[H * W];
    int w = way == TEN_NARROWMIPMAP ? 48 : W, h = H;
    for (int i = 0; i < H * W; i++) words[i] = ten_word(i);
    if (way == TEN_BUFFER) {
        GLuint r;
        glGenRenderbuffers(1, &r);
        glBindRenderbuffer(GL_RENDERBUFFER, r);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGB10_A2, W, H);
        glGenFramebuffers(1, &t.fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, r);
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("the framebuffer is incomplete");
        glViewport(0, 0, W, H);
        draw_rect(ten_drawer(), 0, 0, W, H, 0);
        ten_check(t.fbo, W, H, words, 0, "in a renderbuffer");
        return;
    }
    if (!make(&t, TEN, 0)) return;
    glViewport(0, 0, W, H);
    int uploads = way == TEN_UPLOADED || way == TEN_SAMPLED || way == TEN_MIPMAP || way == TEN_NARROWMIPMAP || way == TEN_COPIED;
    if (w != W) glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB10_A2, w, h, 0, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, words);
    else if (uploads) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, words);
    else if (way != TEN_BLENDED) draw_rect(ten_drawer(), 0, 0, W, H, 0);
    if (way == TEN_PATCHED) { // a part of what a pass has drawn
        GLuint part[8 * 5];
        for (int i = 0; i < 40; i++) words[(20 + i / 8) * W + 13 + i % 8] = part[i] = 0x9abcdef1u * (i + 1);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 13, 20, 8, 5, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, part);
    }
    if (way == TEN_SAMPLED || way == TEN_COPIED) { // into another one
        static struct target other;
        if (!make(&other, TEN, 0)) return;
        if (way == TEN_COPIED) {
            glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
            glBindTexture(GL_TEXTURE_2D, other.tex);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, W, H);
        } else {
            GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                        "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
            glBindTexture(GL_TEXTURE_2D, t.tex);
            draw_rect(p, 0, 0, W, H, 0);
        }
        t = other;
    }
    if (way == TEN_BLENDED) { // steps that eight bits do not have
        clear(&t, (color){0, 0, 0, 1}, -1);
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        for (int i = 0; i < 5; i++) flat((color){1 / 1023.f, 3 / 1023.f, 200 / 1023.f, 0}, 0, 0, W / 2, H, 0);
        glBlendEquationSeparate(GL_MAX, GL_MIN); // the blend unit cannot do this
        for (int i = 0; i < 2; i++) flat((color){700 / 1023.f, i ? 1 / 1023.f : 13 / 1023.f, 0, 1 / 3.f}, 0, 0, W, H / 2, 0);
        glDisable(GL_BLEND);
        for (int i = 0; i < H * W; i++) {
            int left = i % W < W / 2, low = i / W < H / 2;
            words[i] = (low ? 700 : left ? 5 : 0) | (low && !left ? 13 : left ? 15 : 0) << 10 | (left ? 1000 : 0) << 20 | (low ? 1u : 3u) << 30;
        }
    }
    if (way == TEN_MIPMAP || way == TEN_DRAWNMIPMAP || way == TEN_NARROWMIPMAP) {
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glGenerateMipmap(GL_TEXTURE_2D);
        for (int level = 1; w > 1 && h > 1 && w % 2 == 0; level++, w /= 2, h /= 2) {
            for (int i = 0; i < w / 2 * h / 2; i++) {
                int sum[4] = {0};
                for (int k = 0; k < 16; k++) sum[k / 4] += words[(i / (w / 2) * 2 + k % 4 / 2) * w + i % (w / 2) * 2 + k % 2] >> k / 4 * 10 & 1023;
                small[i] = 0;
                for (int k = 0; k < 4; k++) small[i] |= (GLuint)((sum[k] + 2) / 4 & 1023) << 10 * k;
            }
            glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t.tex, level);
            static GLuint got[H * W];
            glReadPixels(0, 0, w / 2, h / 2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, got);
            no_error("reading a level");
            for (int i = 0; i < w / 2 * h / 2; i++) { // the average of a level can be off by one, which the next one takes over
                int bad = abs((int)(got[i] >> 30) - (int)(small[i] >> 30)) > 1;
                for (int k = 0; k < 3; k++) bad |= abs((int)(got[i] >> 10 * k & 1023) - (int)(small[i] >> 10 * k & 1023)) > 1;
                if (bad) fail("texel %d of level %d is 0x%08x instead of 0x%08x", i, level, got[i], small[i]);
            }
            memcpy(words, got, sizeof words);
        }
        return;
    }
    ten_check(t.fbo, W, H, words, way == TEN_BLENDED ? 1 : 0, "in the texture");
}

// The numbers in a texture, bit by bit.
static void read_floats(GLuint tex, color (*out)[W]) {
    static GLuint p, fbo;
    static unsigned char got[H][W][4];
    if (!p) {
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform highp sampler2D t;\nuniform int part;\nout vec4 o;\nvoid main() {\n"
                             "  vec4 v = texelFetch(t, ivec2(gl_FragCoord.xy), 0);\n"
                             "  uint b = floatBitsToUint(part == 0 ? v.x : part == 1 ? v.y : part == 2 ? v.z : v.w);\n"
                             "  o = vec4(b & 255u, b >> 8 & 255u, b >> 16 & 255u, b >> 24) / 255.0; }\n");
        fbo = framebuffer(texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), 0);
    }
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glColorMask(1, 1, 1, 1);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, W, H);
    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, tex);
    for (int k = 0; k < 4; k++) {
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "part"), k);
        draw_rect(p, 0, 0, W, H, 0);
        glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) memcpy(&out[y][x][k], got[y][x], 4);
    }
    no_error("reading the numbers");
}

// Blending into half floats, whose values have no limits, beside bytes, which
// go from zero to one. A model on the CPU does the same in random order.
struct mixing {
    int on;
    GLenum eq[2], from[2], to[2]; // for colors and for alpha
    color constant;
    int mask;
};
static float stored_as(const struct format *f, float v) {
    if (f->type != GL_FLOAT) return roundf(fminf(fmaxf(v, 0), 1) * 255) / 255;
    int e;
    float m = frexpf(v, &e);
    return ldexpf(roundf(m * 2048), e - 11); // no value here is too small or too large
}
// `top` is the largest number that a pixel has seen, which its errors depend on.
static void mix(const struct format *f, const struct mixing *m, const color source, float *d, float *top) {
    color s, k, out;
    int bytes = f->type != GL_FLOAT;
    for (int i = 0; i < 4; i++) {
        s[i] = bytes ? fminf(fmaxf(source[i], 0), 1) : source[i];
        k[i] = bytes ? fminf(fmaxf(m->constant[i], 0), 1) : m->constant[i];
    }
    for (int i = 0; i < 4; i++) {
        int a = i == 3;
        float x = s[i], y = d[i], v = s[i];
        if (m->on && m->eq[a] != GL_MIN && m->eq[a] != GL_MAX) {
            x *= mix_factor(m->from[a], i, s, d, k), y *= mix_factor(m->to[a], i, s, d, k);
            v = m->eq[a] == GL_FUNC_ADD ? x + y : m->eq[a] == GL_FUNC_SUBTRACT ? x - y : y - x;
        } else if (m->on) {
            v = m->eq[a] == GL_MIN ? fminf(x, y) : fmaxf(x, y);
        }
        out[i] = m->mask >> i & 1 ? stored_as(f, v) : d[i];
        if (i < f->parts) *top = fmaxf(*top, fmaxf(fabsf(x), fmaxf(fabsf(y), fabsf(out[i]))));
    }
    for (int i = 0; i < f->parts; i++) d[i] = out[i];
}
enum { FM_FOUR, FM_TWO, FM_AFTER, FM_BEFORE, FM_KINDS };
static const char *const mix_kinds[FM_KINDS] = {"rgba16f", "rg16f", "rgba8-rgba16f", "rg16f-rgba8"};
static void float_mix(int arg) {
    static const int kinds[FM_KINDS][2] = {{RGBA16F, -1}, {RG16F, -1}, {RGBA8, RGBA16F}, {RG16F, RGBA8}};
    static const GLenum equations[] = {GL_FUNC_ADD, GL_FUNC_ADD, GL_FUNC_ADD, GL_FUNC_SUBTRACT, GL_FUNC_REVERSE_SUBTRACT, GL_MIN, GL_MAX};
    static const GLenum factors[] = {GL_ZERO, GL_ONE, GL_SRC_COLOR, GL_ONE_MINUS_SRC_COLOR, GL_DST_COLOR, GL_ONE_MINUS_DST_COLOR, GL_SRC_ALPHA,
        GL_ONE_MINUS_SRC_ALPHA, GL_DST_ALPHA, GL_ONE_MINUS_DST_ALPHA, GL_CONSTANT_COLOR, GL_ONE_MINUS_CONSTANT_COLOR, GL_CONSTANT_ALPHA,
        GL_ONE_MINUS_CONSTANT_ALPHA, GL_SRC_ALPHA_SATURATE};
    static color want[2][H][W], got[H][W];
    static float top[2][H][W];
    const int *formats_ = kinds[arg % FM_KINDS], count = formats_[1] < 0 ? 1 : 2;
    unsigned seed = 1234 + 77 * arg;
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    GLuint tex[2] = {0}, fbo;
    GLuint p = program(RECT_VS, count == 1 ? "#version 300 es\nprecision highp float;\nuniform vec4 color[2];\nout vec4 o;\nvoid main() { o = color[0]; }\n"
        : "#version 300 es\nprecision highp float;\nuniform vec4 color[2];\nlayout(location = 0) out vec4 a;\nlayout(location = 1) out vec4 b;\n"
          "void main() { a = color[0]; b = color[1]; }\n");
    glGenFramebuffers(1, &fbo);
    for (int i = 0; i < count; i++) {
        const struct format *f = &formats[formats_[i]];
        tex[i] = texture(f->internal, f->format, f->type);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0 + i, GL_TEXTURE_2D, tex[i], 0);
    }
    glDrawBuffers(count, (const GLenum[]){GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1});
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) skip("cannot be rendered to");
    glViewport(0, 0, W, H);
    for (int step = 0, fresh = 1; step < 60; step++) {
        struct mixing m = {0, {GL_FUNC_ADD, GL_FUNC_ADD}, {GL_ONE, GL_ONE}, {GL_ZERO, GL_ZERO}, {0}, 15};
        color c[2];
        int box[4] = {0, 0, W, H};
        for (int i = 0; i < 2; i++)
            for (int k = 0; k < 4; k++) c[i][k] = RANDOM(29) / 8.f - 1; // from -1 to 2.5
        if (!fresh && RANDOM(8)) {
            for (int k = 0; k < 2; k++) box[k] = RANDOM(6) * 8, box[k + 2] = box[k] + 8 + RANDOM((64 - box[k]) / 8) * 8;
            if (RANDOM(3) == 0) m.mask = RANDOM(16);
        }
        if (!fresh && RANDOM(6)) {
            m.on = RANDOM(5) != 0;
            for (int k = 0; k < 2; k++) m.eq[k] = equations[RANDOM(7)], m.from[k] = factors[RANDOM(15)], m.to[k] = factors[RANDOM(14)];
            for (int k = 0; k < 4; k++) m.constant[k] = RANDOM(13) / 4.f - 1;
            if (m.on) glEnable(GL_BLEND); else glDisable(GL_BLEND);
            glBlendEquationSeparate(m.eq[0], m.eq[1]);
            glBlendFuncSeparate(m.from[0], m.to[0], m.from[1], m.to[1]);
            glBlendColor(m.constant[0], m.constant[1], m.constant[2], m.constant[3]);
            glColorMask(m.mask & 1, m.mask >> 1 & 1, m.mask >> 2 & 1, m.mask >> 3 & 1);
            glUseProgram(p);
            glUniform4fv(glGetUniformLocation(p, "color"), 2, c[0]);
            draw_rect(p, box[0], box[1], box[2], box[3], 0);
        } else {
            memcpy(c[1], c[0], sizeof *c);
            glClearColor(c[0][0], c[0][1], c[0][2], c[0][3]);
            glColorMask(m.mask & 1, m.mask >> 1 & 1, m.mask >> 2 & 1, m.mask >> 3 & 1);
            glEnable(GL_SCISSOR_TEST);
            glScissor(box[0], box[1], box[2] - box[0], box[3] - box[1]);
            if (fresh) glDisable(GL_SCISSOR_TEST);
            glClear(GL_COLOR_BUFFER_BIT);
            glDisable(GL_SCISSOR_TEST);
            if (fresh) memset(top, 0, sizeof top);
        }
        float most = 0;
        for (int i = 0; i < count; i++) {
            const struct format *f = &formats[formats_[i]];
            for (int y = 0; y < H; y++)
                for (int x = 0; x < W; x++) {
                    float *d = want[i][y][x];
                    if (fresh) memcpy(d, (color){0, 0, 0, 1}, sizeof(color));
                    if (x >= box[0] && x < box[2] && y >= box[1] && y < box[3]) mix(f, &m, c[i], d, &top[i][y][x]);
                    most = fmaxf(most, top[i][y][x]);
                }
        }
        fresh = most > 100; // before they are too large
        if (RANDOM(12) == 0) glFlush();
        if (step == 59 || fresh || RANDOM(20) == 0) {
            for (int i = 0; i < count; i++) {
                const struct format *f = &formats[formats_[i]];
                read_floats(tex[i], got);
                for (int at = 0; at < H * W * 4; at++) {
                    int y = at / 4 / W, x = at / 4 % W, k = at % 4;
                    float off = f->type == GL_FLOAT ? .004f * fmaxf(top[i][y][x], 1) : 5 / 255.f;
                    if (!(fabsf(got[y][x][k] - want[i][y][x][k]) <= off))
                        return fail("part %d of pixel %d,%d in target %d is %g instead of %g in step %d", k, x, y, i, got[y][x][k], want[i][y][x][k], step);
                }
            }
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        }
    }
    no_error("blending");
#undef RANDOM
}

// A clear gives a target the color that is nearest among those it can hold.
static void clear_color(int i) {
    static const color colors[] = {{.002f, .0031f, .01f, .5f}, {.1f, .333f, .9f, .25f}, {1.5f, -2, 1000, .75f}, {.0004f, .6004f, .75f, 1}};
    static const char *const ways[] = {"by glClear", "in a rectangle", "with a mask", "by glClearBufferfv"};
    static struct target t;
    static unsigned char bytes[H][W][4];
    static GLuint words[H][W];
    static color got[H][W];
    if (!make(&t, i, 0)) return;
    const struct format *f = t.f;
    int floats = f->type == GL_FLOAT;
    for (int turn = 0; turn < 16; turn++) {
        const float *c = colors[turn / 4];
        color want, before = {1, 0, 1, 0};
        int way = turn % 4;
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glClearColor(before[0], before[1], before[2], before[3]);
        glClear(GL_COLOR_BUFFER_BIT);
        if (way == 1) glEnable(GL_SCISSOR_TEST), glScissor(0, 0, W, H - 8);
        if (way == 2) glColorMask(1, 0, 1, 1), glFlush();
        glClearColor(c[0], c[1], c[2], c[3]);
        if (way == 3) glClearBufferfv(GL_COLOR, 0, c); else glClear(GL_COLOR_BUFFER_BIT);
        glDisable(GL_SCISSOR_TEST);
        glColorMask(1, 1, 1, 1);
        no_error("glClear");
        for (int k = 0; k < 4; k++) want[k] = k >= f->parts ? k == 3 : way == 2 && k == 1 ? before[k] : c[k];
        if (floats) {
            read_floats(t.tex, got);
        } else {
            glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, bytes);
            if (i == TEN) glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, words);
        }
        for (int k = 0; k < 4; k++) {
            float v = want[k], have = floats ? got[9][11][k] : bytes[9][11][k], off = 0;
            if (floats) {
                if (f->internal == GL_R11F_G11F_B10F) v = fmaxf(v, 0);
                off = fabsf(v) / (f->internal == GL_R11F_G11F_B10F ? 32 : 1000) + 1e-6f;
            } else {
                int most = i == TEN ? k == 3 ? 3 : 1023 : f->tol == 5 && k < 3 ? f->internal == GL_RGB565 && k == 1 ? 63 : 31 : f->tol == 9 ? 15 : 255;
                if (f->internal == GL_RGB5_A1 && k == 3) continue;
                v = fminf(fmaxf(v, 0), 1);
                if (f->srgb && k < 3) v = to_srgb(v);
                v *= most;
                float step = i == TEN ? 1 : 255.f / most;
                // What is halfway between two numbers can become either of them.
                off = (step > 1 ? f->tol : 0) + (fabsf(v - floorf(v) - .5f) < .01f ? step : 0);
                if (i == TEN) have = words[9][11] >> 10 * k & 1023;
                v = roundf(roundf(v) * step);
            }
            if (!(fabsf(have - v) <= off)) return fail("part %d is %g instead of %g after a clear %s", k, have, v, ways[way]);
        }
    }
    no_error("clearing");
}

// Smaller levels of a texture that a pass has drawn. 1: it has had them before,
// 2: the framebuffer is not bound anymore
static void drawn_mipmap(int arg) {
    static struct target t;
    static color level[H][W], half[H][W];
    int i = arg / 4;
    if (!make(&t, i, 0)) return;
    const struct format *f = t.f;
    if ((f->internal == GL_R32F || f->internal == GL_RGBA32F) && !strstr((const char *)glGetString(GL_EXTENSIONS), "GL_OES_texture_float_linear"))
        skip("no GL_OES_texture_float_linear");
    if (arg & 1) {
        clear(&t, A, -1);
        glGenerateMipmap(GL_TEXTURE_2D);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform int l;\nout vec4 o;\n"
                                "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), l); }\n");
    GLuint squares = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform int turn;\nout vec4 o;\nvoid main() {\n"
                                      "  ivec2 at = ivec2(gl_FragCoord.xy) / 4; if (turn == 1) at = 15 - at;\n"
                                      "  o = vec4(at.x, at.y, (at.x + at.y) / 2, 15) / vec4(15); }\n");
    GLuint seen = framebuffer(texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), 0);
    for (int turn = 0; turn < 3 && !failures; turn++) {
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(squares);
        glUniform1i(glGetUniformLocation(squares, "turn"), turn);
        draw_rect(squares, 0, 0, W, H, 0);
        for (int y = 0; y < H; y++)
            for (int x = 0; x < W; x++) {
                int u = turn == 1 ? 15 - x / 4 : x / 4, v = turn == 1 ? 15 - y / 4 : y / 4;
                color c = {u / 15.f, v / 15.f, (u + v) / 2 / 15.f, 1};
                for (int k = 0; k < 4; k++) level[y][x][k] = k < f->parts ? c[k] : k == 3;
            }
        if (arg & 2) glBindFramebuffer(GL_FRAMEBUFFER, seen);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glGenerateMipmap(GL_TEXTURE_2D);
        no_error("glGenerateMipmap");
        for (int l = 0, w = W, h = H; w; l++, w /= 2, h /= 2) {
            static unsigned char got[H][W][4];
            glBindFramebuffer(GL_FRAMEBUFFER, seen);
            glUseProgram(p);
            glUniform1i(glGetUniformLocation(p, "l"), l);
            draw_rect(p, 0, 0, W, H, 0);
            glPixelStorei(GL_PACK_ROW_LENGTH, W);
            glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, got);
            glPixelStorei(GL_PACK_ROW_LENGTH, 0);
            no_error("reading a level");
            for (int at = 0; at < w * h * 4; at++) {
                int y = at / 4 / w, x = at / 4 % w, k = at % 4, want = lroundf(level[y][x][k] * 255);
                if (abs(got[y][x][k] - want) > f->tol + l + 1)
                    return fail("part %d of texel %d,%d in level %d is %d instead of %d in turn %d", k, x, y, l, got[y][x][k], want, turn);
            }
            for (int y = 0; y < h / 2; y++)
                for (int x = 0; x < w / 2; x++)
                    for (int k = 0; k < 4; k++)
                        half[y][x][k] = (level[2 * y][2 * x][k] + level[2 * y][2 * x + 1][k] + level[2 * y + 1][2 * x][k] + level[2 * y + 1][2 * x + 1][k]) / 4;
            memcpy(level, half, sizeof level);
        }
    }
}

// Buffers that keep parts of what they were given while the program writes many
// other megabytes. 1: they start with zeros, 2: which are not their first contents
static void lasting(int how) {
    enum { SIDE = 16, SQUARES = SIDE * SIDE, BUFFERS = 64, EACH = SQUARES / BUFFERS, APART = 1024, OTHERS = 640 << 10 };
    struct vertex { float p[2]; unsigned char c[4], unused[4]; };
    static struct vertex all[BUFFERS][EACH * APART], none[EACH * APART]; // 64 KB each
    static char others[OTHERS];
    static struct target t;
    int shown[SQUARES], now[SQUARES];
    unsigned seed = 11;
    GLuint vao[BUFFERS], b[BUFFERS], other, p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nout vec4 tint;\n"
                                                        "void main() { tint = c; gl_Position = vec4(p / 32.0 - 1.0, 0.0, 1.0); }\n",
                                                        "#version 300 es\nprecision highp float;\nin vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    if (!make(&t, RGBA8, 0)) return;
    glGenVertexArrays(BUFFERS, vao);
    glGenBuffers(BUFFERS, b);
    glGenBuffers(1, &other);
    for (int i = 0; i < SQUARES; i++) shown[i] = now[i] = -1; // nothing to see
    for (int i = 0; i < BUFFERS; i++) {
        memset(all[i], 0, sizeof *all);
        glBindVertexArray(vao[i]);
        glBindBuffer(GL_ARRAY_BUFFER, b[i]);
        if (how == 2) {
            struct vertex *full = malloc(sizeof *all);
            memset(full, 0x3f, sizeof *all);
            glBufferData(GL_ARRAY_BUFFER, sizeof *all, full, GL_DYNAMIC_DRAW);
            free(full);
        }
        if (how) glBufferData(GL_ARRAY_BUFFER, sizeof *all, none, GL_DYNAMIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof(struct vertex), 0);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof(struct vertex), (void *)8);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
    }
    clear(&t, D, -1);
    for (int round = 0; round < 6; round++) {
        for (int i = 0; i < BUFFERS; i++) {
            int kind = round || how ? RANDOM(4) : 1, one = RANDOM(EACH), k = RANDOM(3);
            for (int j = 0; j < EACH; j++) {
                static const int order[6] = {0, 1, 2, 2, 1, 3};
                int square = i * EACH + j;
                if (kind == 0 || (kind > 1 && j != one)) continue;
                now[square] = k;
                for (int v = 0; v < 6; v++) {
                    struct vertex *to = &all[i][j * APART + v];
                    to->p[0] = (square % SIDE + (order[v] & 1)) * 4, to->p[1] = (square / SIDE + (order[v] >> 1)) * 4;
                    for (int m = 0; m < 4; m++) to->c[m] = lroundf(palette[k][m] * 255);
                }
            }
            glBindBuffer(GL_ARRAY_BUFFER, b[i]);
            if (kind == 1 && !how && !round) glBufferData(GL_ARRAY_BUFFER, sizeof *all, all[i], GL_DYNAMIC_DRAW);
            else if (kind == 1) glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof *all, all[i]);
            else if (kind) glBufferSubData(GL_ARRAY_BUFFER, one * sizeof *all / EACH, sizeof *all / EACH, all[i] + one * APART);
            others[RANDOM(OTHERS)]++;
            glBindBuffer(GL_ARRAY_BUFFER, other);
            glBufferData(GL_ARRAY_BUFFER, OTHERS, others, GL_STREAM_DRAW);
            for (int times = RANDOM(3); times; times--) {
                int which = RANDOM(round || how ? BUFFERS : i + 1), j = RANDOM(EACH);
                glUseProgram(p);
                glBindVertexArray(vao[which]);
                glDrawArrays(GL_TRIANGLES, j * APART, 6);
                if (now[which * EACH + j] >= 0) shown[which * EACH + j] = now[which * EACH + j];
            }
        }
        for (int i = 0; i < SQUARES && round % 2; i++) { // all of them
            glUseProgram(p);
            glBindVertexArray(vao[i / EACH]);
            glDrawArrays(GL_TRIANGLES, i % EACH * APART, 6);
            shown[i] = now[i];
        }
        no_error("drawing");
        for (int i = 0; i < SQUARES; i++)
            if (shown[i] >= 0) put(&t, i % SIDE * 4, i / SIDE * 4, i % SIDE * 4 + 4, i / SIDE * 4 + 4, palette[shown[i]]);
        check(&t, "with buffers that stay");
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
    }
#undef RANDOM
}

// Strips and fans. Each of their triangles has the color of its last vertex.
enum { R_STATIC, R_DATA, R_RING, R_CLIENT, R_ELEMENTS, R_WAYS };
static const char *const row_ways[] = {"static", "data", "ring", "client", "elements"};
static const int row_sizes[] = {3, 4, 5, 18, 5000, 65536}; // vertices
enum { R_SIZES = sizeof row_sizes / sizeof *row_sizes, R_FAN = 1, R_FIRST = 2, R_INSTANCES = 4, R_NUMBER = 8, R_FORMS = 16 };

static int within(const float a[2], const float b[2], const float c[2], float x, float y) {
    const float *p[4] = {a, b, c, a};
    int left = 0;
    for (int i = 0; i < 3; i++) left += (p[i + 1][0] - p[i][0]) * (y - p[i][1]) > (p[i + 1][1] - p[i][1]) * (x - p[i][0]);
    return left % 3 == 0;
}
static void rows(int arg) {
    enum { SHOWN = 16, BAND = 8, SKIPPED = 7 };
    int form = arg % R_FORMS, way = arg / R_FORMS % R_WAYS, n = row_sizes[arg / R_FORMS / R_WAYS];
    int fan = form & R_FAN, before = form & R_FIRST ? SKIPPED : 0, copies = form & R_INSTANCES ? 3 : 1;
    int shown = n - 2 < SHOWN ? n - 2 : SHOWN, draws = H / BAND / copies, each = before + n; // the others have no area
    struct corner { float p[2]; unsigned char c[4]; } *all = malloc(draws * each * sizeof *all);
    unsigned *list = malloc(draws * each * sizeof *list);
    static struct target t;
    static const float shifts[] = {0, BAND, 2 * BAND};
    GLuint vao = 0, b[3];
    char vs[500];
    int numbered = form & R_NUMBER; // the color depends on gl_VertexID
    snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\n%s\n%s"
             "flat out vec4 tint;\nvoid main() { tint = %s; gl_Position = vec4((p + vec2(0.0, %s)) / 32.0 - 1.0, 0.0, 1.0); }\n",
             numbered ? "uniform int zero;\nuniform vec4 colors[4];" : "layout(location = 1) in vec4 c;",
             copies > 1 ? "layout(location = 2) in float shift;\n" : "", numbered ? "colors[(gl_VertexID - zero) & 3]" : "c",
             copies > 1 ? "shift" : "0.0");
    GLuint p = program(vs, "#version 300 es\nprecision highp float;\nflat in vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
    if (!make(&t, RGBA8, 0)) return;
    if (way != R_CLIENT) glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, b);
    glEnableVertexAttribArray(0);
    if (!numbered) glEnableVertexAttribArray(1);
    if (copies > 1) {
        glBindBuffer(GL_ARRAY_BUFFER, way == R_CLIENT ? 0 : b[1]);
        if (way != R_CLIENT) glBufferData(GL_ARRAY_BUFFER, sizeof shifts, shifts, GL_STATIC_DRAW);
        glVertexAttribPointer(2, 1, GL_FLOAT, 0, 0, way == R_CLIENT ? shifts : 0);
        glVertexAttribDivisor(2, 1);
        glEnableVertexAttribArray(2);
    }
    clear(&t, D, -1);
    int bytes = each * sizeof *all, stays = way == R_STATIC || way == R_ELEMENTS, head = 0;
    for (int round = 0; round < 3; round++) { // the later ones keep the picture
        for (int d = 0; d < draws; d++) {
            float at[SHOWN + 2][2];
            const float *tints[SHOWN + 2];
            for (int k = 0; k < shown + 2; k++) { // edges stay away from the centers of pixels
                float x = fan ? k == 0 ? 0 : k == 1 ? W : W - 4 * (k - 2) : k / 2 * 8, y = fan ? k > 1 ? BAND : 0 : k % 2 * BAND;
                at[k][0] = x + (fan ? .53125f : .37f), at[k][1] = y + d * copies * BAND + (fan ? .46875f : .21f);
                tints[k] = palette[(k + d + (stays ? 0 : round)) % 4];
            }
            for (int j = 0; j < each; j++) {
                static const float everywhere[3][2] = {{-500, -500}, {1500, -500}, {-500, 1500}};
                struct corner *v = all + d * each + j;
                int k = j - before, late = k - (n - 2 - shown), least = fan && k > 0;
                if (late < least) late = least;
                memcpy(v->p, k < 0 ? everywhere[j % 3] : at[late], sizeof v->p);
                for (int m = 0; m < 4; m++) v->c[m] = k < 0 ? 255 : lroundf(tints[late][m] * 255);
                list[d * each + j] = d * each + j;
            }
            for (int copy = 0; copy < copies; copy++)
                for (int y = 0; y < H; y++)
                    for (int x = 0; x < W; x++)
                        for (int i = 0; i < shown; i++)
                            if (within(at[fan ? 0 : i], at[i + 1], at[i + 2], x + .5f, y + .5f - copy * BAND))
                                memcpy(t.want[y][x], tints[i + 2], sizeof(color));
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glBindVertexArray(vao);
        for (int d = 0; d < draws; d++) {
            const char *from = 0;
            int first = before;
            glBindBuffer(GL_ARRAY_BUFFER, way == R_CLIENT ? 0 : b[0]);
            if (stays) {
                if (!round && !d) {
                    glBufferData(GL_ARRAY_BUFFER, draws * bytes, all, GL_STATIC_DRAW);
                    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[2]);
                    glBufferData(GL_ELEMENT_ARRAY_BUFFER, draws * each * sizeof *list, list, GL_STATIC_DRAW);
                }
                first += d * each;
            } else if (way == R_DATA) {
                glBufferData(GL_ARRAY_BUFFER, bytes, all + d * each, GL_STREAM_DRAW);
            } else if (way == R_RING) {
                int room = (draws + 1) * each;
                if (!round && !d) glBufferData(GL_ARRAY_BUFFER, room * sizeof *all, 0, GL_DYNAMIC_DRAW);
                if (head + each > room) head = 0;
                glBufferSubData(GL_ARRAY_BUFFER, head * sizeof *all, bytes, all + d * each);
                first += head;
                head += each;
            } else from = (const char *)(all + d * each);
            glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *all, from);
            glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *all, from + 8);
            if (numbered) {
                color four[4];
                for (int i = 0; i < 4; i++) memcpy(four[i], palette[i], sizeof four[i]);
                glUniform4fv(glGetUniformLocation(p, "colors"), 4, four[0]);
                glUniform1i(glGetUniformLocation(p, "zero"), first + n - 2 - shown - d - (stays ? 0 : round));
            }
            GLenum mode = fan ? GL_TRIANGLE_FAN : GL_TRIANGLE_STRIP;
            void *indices = (void *)(first * sizeof *list);
            if (way == R_ELEMENTS && copies > 1) glDrawElementsInstanced(mode, n, GL_UNSIGNED_INT, indices, copies);
            else if (way == R_ELEMENTS) glDrawElements(mode, n, GL_UNSIGNED_INT, indices);
            else if (copies > 1) glDrawArraysInstanced(mode, first, n, copies);
            else glDrawArrays(mode, first, n);
        }
        no_error("drawing");
        check(&t, round ? "in a later round" : "in the first round");
    }
}

// Points and lines. The lines go through the whole picture, so that it does not
// matter where they end, and what joins them in strips and loops is outside.
// Each has the color of its last vertex, the others have a wrong one.
enum { SH_POINTS, SH_LINES, SH_STRIP, SH_LOOP, SH_KINDS };
static const struct { const char *name; GLenum mode; int size, rows; } shape_kinds[] = {
    {"points", GL_POINTS, 4, 4}, {"lines", GL_LINES, 4, 2}, {"strip", GL_LINE_STRIP, 8, 4}, {"loop", GL_LINE_LOOP, 4, 2},
};
enum { SH_STATIC, SH_DATA, SH_RING, SH_CLIENT, SH_BYTES, SH_SHORTS, SH_WORDS, SH_CLIENTINDEX, SH_RESTART, SH_INSTANCES, SH_STEPS, SH_INDEXSTEPS, SH_NUMBER, SH_CONSTANT, SH_DEPTH, SH_WAYS };
static const char *const shape_ways[] = {"static", "data", "ring", "client", "bytes", "shorts", "words", "clientindex", "restart",
                                         "instances", "steps", "indexsteps", "number", "constant", "depth"};
static void shapes(int arg) {
    enum { ROWS = 8, MOST_VERTICES = 16, FAR = 8 };
    int kind = arg / SH_WAYS, way = arg % SH_WAYS, size = shape_kinds[kind].size, each = shape_kinds[kind].rows, draws = ROWS / each;
    int client = way == SH_CLIENT || way == SH_CLIENTINDEX, steps = way == SH_STEPS || way == SH_INDEXSTEPS, copies = steps || way == SH_INSTANCES ? draws : 1;
    int indexed = (way >= SH_BYTES && way <= SH_RESTART) || way == SH_INDEXSTEPS, wide = way == SH_BYTES ? 1 : way == SH_WORDS ? 4 : 2;
    GLenum mode = shape_kinds[kind].mode;
    static struct target t;
    static const color wrong = {1, 0, 1, 1};
    struct vertex { float p[2]; unsigned char c[4]; } all[MOST_VERTICES];
    struct step { float shift; unsigned char c[4]; } step[ROWS];
    float table[MOST_VERTICES][4];
    unsigned char list[3 * MOST_VERTICES * 4];
    GLuint vao = 0, b[3];
    char vs[600];
    snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nlayout(location = 2) in float shift;\n"
             "uniform vec4 table[16];\nuniform float z;\nflat out vec4 tint;\nvoid main() {\n    tint = %s;\n    gl_PointSize = 8.0;\n"
             "    gl_Position = vec4((p + %s) / 32.0 - 1.0, z, 1.0);\n}\n",
             way == SH_NUMBER ? "table[gl_VertexID]" : "c",
             copies == 1 ? "0.0" : kind == SH_POINTS ? steps ? "shift" : "float(gl_InstanceID * 32)"
             : steps ? "vec2(0.0, shift)" : each == 4 ? "vec2(0.0, gl_InstanceID * 32)" : "vec2(0.0, gl_InstanceID * 16)");
    GLuint p = program(vs, "#version 300 es\nprecision highp float;\nflat in vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
    if (!make(&t, RGBA8, way == SH_DEPTH ? depth_buffer() : 0)) return;
    if (!client) glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, b);
    glEnableVertexAttribArray(0);
    if (way != SH_CONSTANT) glEnableVertexAttribArray(1);
    glUseProgram(p);
    int n = 0, first_of[ROWS + 1];
    for (int d = 0; d < (copies > 1 ? 1 : draws); d++) { // the indices name the vertices backwards
        first_of[d] = n;
        for (int k = 0; k < size + (way == SH_RESTART); k++, n++) {
            unsigned v = k < size ? (unsigned)(MOST_VERTICES - 1 - (d * size + k)) : ~0u;
            if (k == size && kind == SH_LINES) { // an end without another one
                unsigned short alone = MOST_VERTICES - 1;
                memcpy(list + n++ * wide, &alone, wide);
            }
            memcpy(list + n * wide, &v, wide);
        }
    }
    first_of[draws] = n;
    if (indexed && !client) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[2]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, n * wide, list, GL_STATIC_DRAW);
    }
    if (way == SH_RESTART) glEnable(GL_PRIMITIVE_RESTART_FIXED_INDEX);
    if (way == SH_DEPTH) glEnable(GL_DEPTH_TEST);
    int stays = way != SH_DATA && way != SH_RING && way != SH_CLIENT, head = 0;
    for (int round = 0; round < 3; round++) { // in the later ones the driver knows the draws
        if (!round) clear(&t, D, way == SH_DEPTH ? 1 : -1);
        if (way == SH_DEPTH) rect(&t, 0, 0, W / 2, H, 0, B);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glBindVertexArray(vao);
        for (int d = 0; d < draws; d++) {
            for (int k = 0; k < size; k++) {
                int row = kind == SH_POINTS ? k : k / 2, right = k % 2, shown = kind == SH_POINTS || k % 2;
                if (kind == SH_STRIP) right = (row + k) % 2;
                if (kind == SH_LOOP) row = k == 1 || k == 2, right = k < 2, shown = !(k % 2);
                const float *c = shown ? palette[(row + d + (stays ? 0 : round)) % 4] : wrong;
                int at = d * size + k;
                struct vertex *v = &all[indexed ? MOST_VERTICES - 1 - at : at];
                row += d * each;
                v->p[0] = kind == SH_POINTS ? row * 8 + 4 : right ? W + FAR : -FAR;
                v->p[1] = row * 8 + (kind == SH_POINTS ? 4 : 4.5f);
                for (int m = 0; m < 4; m++) v->c[m] = lroundf(c[m] * 255);
                memcpy(table[at], c, sizeof(color));
                if (!shown) continue;
                if (steps || way == SH_CONSTANT) c = palette[(d + round) % 4];
                else if (way == SH_INSTANCES) c = palette[row % each % 4];
                int from = way == SH_DEPTH && d % 2 ? W / 2 : 0;
                if (kind != SH_POINTS) put(&t, from, row * 8 + 4, W, row * 8 + 5, c);
                else if (row * 8 >= from) put(&t, row * 8, row * 8, row * 8 + 8, row * 8 + 8, c);
            }
            step[d].shift = d * each * 8;
            for (int m = 0; m < 4; m++) step[d].c[m] = lroundf(palette[(d + round) % 4][m] * 255);
        }
        glUniform4fv(glGetUniformLocation(p, "table"), MOST_VERTICES, table[0]);
        if (steps) {
            glBindBuffer(GL_ARRAY_BUFFER, b[1]);
            glBufferData(GL_ARRAY_BUFFER, sizeof step, step, round ? GL_STREAM_DRAW : GL_STATIC_DRAW);
            glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *step, (void *)4);
            glVertexAttribPointer(2, 1, GL_FLOAT, 0, sizeof *step, 0);
            glEnableVertexAttribArray(2);
            glVertexAttribDivisor(1, 1), glVertexAttribDivisor(2, 1);
        }
        for (int d = 0; d < draws / copies; d++) {
            const char *from = client ? (const char *)all : 0;
            int first = d * size, bytes = size * sizeof *all;
            glBindBuffer(GL_ARRAY_BUFFER, client ? 0 : b[0]);
            if (way == SH_DATA) glBufferData(GL_ARRAY_BUFFER, bytes, all + first, GL_STREAM_DRAW), first = 0;
            else if (way == SH_RING) {
                if (!round && !d) glBufferData(GL_ARRAY_BUFFER, 2 * sizeof all, 0, GL_DYNAMIC_DRAW);
                if (head + size > 2 * MOST_VERTICES) head = 0;
                glBufferSubData(GL_ARRAY_BUFFER, head * sizeof *all, bytes, all + first);
                first = head, head += size;
            } else if (!client && !round && !d) glBufferData(GL_ARRAY_BUFFER, sizeof all, all, GL_STATIC_DRAW);
            glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *all, from);
            if (!steps) glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *all, from + 8);
            if (way == SH_CONSTANT) glVertexAttrib4fv(1, palette[(d + round) % 4]);
            glUniform1f(glGetUniformLocation(p, "z"), way != SH_DEPTH ? 0 : d % 2 ? .5f : -.5f);
            GLenum type = wide == 1 ? GL_UNSIGNED_BYTE : wide == 4 ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT;
            const void *indices = (client ? (const char *)list : 0) + first_of[d] * wide;
            int some = way == SH_RESTART ? n : size;
            if (indexed && copies > 1) glDrawElementsInstanced(mode, some, type, indices, copies);
            else if (indexed) glDrawElements(mode, some, type, indices);
            else if (copies > 1) glDrawArraysInstanced(mode, first, size, copies);
            else glDrawArrays(mode, first, size);
            if (way == SH_RESTART) break;
        }
        no_error("drawing");
        check(&t, round ? "in a later round" : "in the first round");
    }
}

// Lines, points and triangles by turns, with one program and from one buffer.
static void mixed_shapes(int way) {
    enum { ROWS = 8, EACH = 2 + 1 + 6, ALL = ROWS * EACH };
    static struct target t;
    struct vertex { float p[2]; unsigned char c[4]; } all[ALL];
    unsigned short list[ALL];
    GLuint vao, b[2], p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nuniform float up;\nout vec4 tint;\n"
                                  "void main() { tint = c; gl_PointSize = 6.0; gl_Position = vec4((p + vec2(0.0, up)) / 32.0 - 1.0, 0.0, 1.0); }\n",
                                  "#version 300 es\nprecision highp float;\nin vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
    if (!make(&t, RGBA8, 0)) return;
    for (int i = 0; i < ALL; i++) {
        int row = i / EACH, k = i % EACH, part = k < 2 ? 0 : k == 2 ? 1 : 2;
        int right = k == 4 || k == 6 || k == 7, high = k == 5 || k >= 7;
        all[i].p[0] = part == 0 ? k ? W + 8 : -8 : part == 1 ? row * 4 + 4 : right ? 56 : 40;
        all[i].p[1] = part == 0 ? 4.5f : part == 1 ? 4 : high ? 7 : 1;
        for (int m = 0; m < 4; m++) all[i].c[m] = lroundf(palette[(row + part) % 4][m] * 255);
        list[i] = i;
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof all, all, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0), glEnableVertexAttribArray(1);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *all, 0);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *all, (void *)8);
    clear(&t, D, -1);
    glUseProgram(p);
    static const struct { GLenum mode; int first, count; } parts[] = {{GL_LINES, 0, 2}, {GL_POINTS, 2, 1}, {GL_TRIANGLES, 3, 6}};
    for (int round = 0; round < 3; round++)
        for (int row = 0; row < ROWS; row++)
            for (int i = 0; i < 3; i++) {
                int at = row * EACH + parts[i].first, count = parts[i].count, y = row * 8;
                glUniform1f(glGetUniformLocation(p, "up"), y);
                if (way == 2) { // what is there does not change
                    glBufferSubData(GL_ARRAY_BUFFER, at * sizeof *all, count * sizeof *all, all + at);
                }
                if (way) glDrawElements(parts[i].mode, count, GL_UNSIGNED_SHORT, (void *)(at * sizeof *list));
                else glDrawArrays(parts[i].mode, at, count);
                const float *c = palette[(row + i) % 4];
                if (i == 0) put(&t, 0, y + 4, W, y + 5, c);
                else if (i == 1) put(&t, row * 4 + 1, y + 1, row * 4 + 7, y + 7, c);
                else put(&t, 40, y + 1, 56, y + 7, c);
            }
    no_error("drawing");
    check(&t, "with all kinds of primitives");
}

// Two squares whose vertices are far apart in their buffer, once for each cell
// of the picture.
static void sparse(int how) {
    enum { FAR = 65600, CELLS = 16 };
    struct corner { float p[2]; unsigned char c[4]; } *all = calloc(FAR + 4, sizeof *all);
    static struct target t;
    int copies = how & 1 ? CELLS : 1, changes = how & 2;
    GLuint vao, b[2], p = program(
        "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nuniform int first;\nflat out vec4 tint;\n"
        "void main() { int i = first + gl_InstanceID; tint = c; gl_Position = vec4((p + vec2(i % 4, i / 4) * 16.0) / 32.0 - 1.0, 0.0, 1.0); }\n",
        "#version 300 es\nprecision highp float;\nflat in vec4 tint;\nout vec4 o;\nvoid main() { o = tint; }\n");
    static const unsigned list[] = {0, 1, 2, 2, 1, 3, FAR, FAR + 1, FAR + 2, FAR + 2, FAR + 1, FAR + 3};
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    glBufferData(GL_ARRAY_BUFFER, (FAR + 4) * sizeof *all, all, changes ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *all, 0);
    glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *all, (void *)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof list, list, GL_STATIC_DRAW);
    glUseProgram(p);
    for (int round = 0; round < 3; round++) {
        for (int side = 0; side < 2 && (changes || !round); side++) {
            struct corner four[4];
            const float *tint = palette[(side + round) % 4];
            for (int k = 0; k < 4; k++) {
                four[k].p[0] = 8 * side + k % 2 * 8;
                four[k].p[1] = k / 2 * 16;
                for (int m = 0; m < 4; m++) four[k].c[m] = lroundf(tint[m] * 255);
            }
            glBufferSubData(GL_ARRAY_BUFFER, side * FAR * sizeof *all, sizeof four, four);
            for (int i = 0; i < CELLS; i++) put(&t, i % 4 * 16 + 8 * side, i / 4 * 16, i % 4 * 16 + 8 * side + 8, i / 4 * 16 + 16, tint);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glBindVertexArray(vao);
        for (int i = 0; i < CELLS; i += copies) {
            glUniform1i(glGetUniformLocation(p, "first"), i);
            if (copies > 1) glDrawElementsInstanced(GL_TRIANGLES, 12, GL_UNSIGNED_INT, 0, copies);
            else glDrawElements(GL_TRIANGLES, 12, GL_UNSIGNED_INT, 0);
        }
        no_error("drawing");
        check(&t, round ? "in a later round" : "in the first round");
        glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    }
}

// Textures that change, or go away, right after a draw that samples them.
enum { G_UPDATE, G_PART, G_IMAGE, G_SIZE, G_NEW, G_STORAGE, G_DRAWN, G_COPY, G_MIPMAP, G_ATTACHED, G_WAYS };
static const char *const change_ways[] = {"update", "part", "image", "size", "new", "storage", "drawn", "copy", "mipmap", "attached"};
static void changed_texture(int arg) {
    enum { SIDE = 8, SQUARES = SIDE * SIDE, SIZE = 32 };
    int way = arg % G_WAYS;
    const struct format *f = &formats[arg / G_WAYS];
    static struct target t;
    struct target other; // where a copy comes from
    GLuint tex = 0, fbo, p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nout vec2 uv;\n"
                                     "void main() { uv = p; gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n",
                                     "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nin vec2 uv;\nout vec4 o;\n"
                                     "void main() { o = texture(t, uv); }\n");
    const float *half[2] = {A, A};
    if ((way >= G_DRAWN && way != G_MIPMAP) || !f->renders)
        if (!make(&other, arg / G_WAYS, 0)) return;
    if (!make(&t, RGBA8, 0)) return;
    struct format shown = {f->name, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, f->parts, f->tol + 1, 0, 1};
    t.f = &shown; // colors come back as exact as the texture stores them
    glGenFramebuffers(1, &fbo);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    clear(&t, D, -1);
    for (int step = 0; step < 4 * SQUARES; step++) {
        int size = way == G_SIZE ? 8 << step % 3 : SIZE, at = step % SQUARES, x = at % SIDE * 8, y = at / SIDE * 8;
        const float *c = palette[(step * 5 / 3 + step / SQUARES) % 3];
        void *data = texels(f, size * size, c);
        int fresh = !tex || way == G_NEW || way == G_STORAGE || way == G_ATTACHED;
        if (fresh) {
            glDeleteTextures(1, &tex);
            glGenTextures(1, &tex);
        }
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        if (fresh) {
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, way == G_MIPMAP ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        }
        half[1] = c;
        if (way != G_PART || step % 2 == 0) half[0] = c;
        if (way == G_PART && step) glTexSubImage2D(GL_TEXTURE_2D, 0, step % 2 ? size / 2 : 0, 0, step % 2 ? size / 2 : size, size, f->format, f->type, data);
        else if (fresh && way != G_NEW && way != G_IMAGE && way != G_SIZE) {
            glTexStorage2D(GL_TEXTURE_2D, way == G_MIPMAP ? 6 : 1, f->internal, size, size);
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, size, size, f->format, f->type, data);
        } else if (way == G_UPDATE || way == G_MIPMAP) glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, size, size, f->format, f->type, data);
        else if (way == G_DRAWN) {
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glClearColor(c[0], c[1], c[2], c[3]);
            glClear(GL_COLOR_BUFFER_BIT);
        } else if (way == G_COPY) {
            clear(&other, c, -1);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 7, 9, size, size);
        } else glTexImage2D(GL_TEXTURE_2D, 0, f->internal, size, size, 0, f->format, f->type, data);
        free(data);
        if (way == G_MIPMAP) glGenerateMipmap(GL_TEXTURE_2D);
        if (way == G_ATTACHED) { // the framebuffer keeps the image
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glUniform4f(glGetUniformLocation(p, "rect"), x * 2.f / W - 1, y * 2.f / H - 1, (x + 8) * 2.f / W - 1, (y + 8) * 2.f / H - 1);
        glBindVertexArray(unit_square());
        if (way != G_ATTACHED) glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        else {
            glDeleteTextures(1, &tex);
            tex = 0;
            glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
            glBlitFramebuffer(3, 5, 11, 13, x, y, x + 8, y + 8, GL_COLOR_BUFFER_BIT, GL_NEAREST);
            half[0] = c;
        }
        put(&t, x, y, x + 4, y + 8, half[0]);
        put(&t, x + 4, y, x + 8, y + 8, half[1]);
        if (at != SQUARES - 1) continue;
        no_error("drawing");
        check(&t, step < SQUARES ? "in the first round" : "in a later round");
    }
}

// Attributes that name a binding for their buffer, as in OpenGL ES 3.1.
enum { BIND_OFFSET, BIND_APART, BIND_INSTANCES, BIND_CONSTANT, BIND_INTEGERS, BIND_POINTER, BIND_WAYS };
static const char *const binding_ways[] = {"offset", "apart", "instances", "constant", "integers", "pointer"};
static void bindings(int way) {
    struct vertex { float at[2]; unsigned char c[4]; };
    static struct target t;
    struct vertex both[16];
    unsigned char colors[16][4];
    float corners[4][2], places[4][2];
    unsigned numbers[4];
    GLuint vao, b[5];
    char vs[600];
    for (int i = 0; i < 16; i++) { // four squares after each other
        both[i].at[0] = (i / 4 % 2 + i % 2) * .5f, both[i].at[1] = (i / 8 + i / 2 % 2) * .5f;
        for (int k = 0; k < 4; k++) both[i].c[k] = colors[i][k] = lroundf(palette[i / 4][k] * 255);
        if (i < 4) memcpy(corners[i], both[i].at, sizeof *corners);
    }
    for (int i = 0; i < 4; i++) places[i][0] = i % 2 * .5f, places[i][1] = i / 2 * .5f, numbers[i] = i;
    snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in %s c;\nlayout(location = 2) in vec2 shift;\n"
             "uniform vec4 colors[4];\nflat out vec4 v;\nvoid main() { gl_Position = vec4((p + shift) * 2.0 - 1.0, 0.0, 1.0); v = %s; }\n",
             way == BIND_INTEGERS ? "uint" : "vec4", way == BIND_INTEGERS ? "colors[c]" : "c");
    GLuint p = program(vs, "#version 300 es\nprecision highp float;\nflat in vec4 v;\nout vec4 o;\nvoid main() { o = v; }\n");
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    const void *data[5] = {both, corners, colors, places, numbers};
    const size_t sizes[5] = {sizeof both, sizeof corners, sizeof colors, sizeof places, sizeof numbers};
    glGenBuffers(5, b);
    for (int i = 0; i < 5; i++) glBindBuffer(GL_ARRAY_BUFFER, b[i]), glBufferData(GL_ARRAY_BUFFER, sizes[i], data[i], GL_STATIC_DRAW);
    glBindBuffer(GL_ARRAY_BUFFER, 0);
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glUseProgram(p);
    glEnableVertexAttribArray(0), glEnableVertexAttribArray(1);
    glVertexAttribFormat(0, 2, GL_FLOAT, 0, 0);
    if (way == BIND_INTEGERS) glVertexAttribIFormat(1, 1, GL_UNSIGNED_INT, 0);
    else glVertexAttribFormat(1, 4, GL_UNSIGNED_BYTE, 1, way == BIND_OFFSET || way == BIND_POINTER ? 8 : 0);
    glVertexAttribBinding(0, 3);
    glVertexAttribBinding(1, way == BIND_OFFSET || way == BIND_POINTER ? 3 : 5);
    if (way == BIND_INSTANCES || way == BIND_INTEGERS) {
        glEnableVertexAttribArray(2);
        glVertexAttribFormat(2, 2, GL_FLOAT, 0, 0);
        glVertexAttribBinding(2, 7);
        glBindVertexBuffer(3, b[1], 0, 8);
        glBindVertexBuffer(7, b[3], 0, 8);
        for (int i = 0; i < 4 && way == BIND_INTEGERS; i++) {
            char name[16];
            snprintf(name, sizeof name, "colors[%d]", i);
            glUniform4fv(glGetUniformLocation(p, name), 1, palette[i]);
        }
        glBindVertexBuffer(5, way == BIND_INTEGERS ? b[4] : b[2], 0, way == BIND_INTEGERS ? 4 : 16);
        glVertexBindingDivisor(5, 1), glVertexBindingDivisor(7, 1);
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 4);
    } else for (int i = 0; i < 4; i++) {
        if (way == BIND_OFFSET || way == BIND_POINTER) glBindVertexBuffer(3, b[0], i * 4 * sizeof *both, sizeof *both);
        else glBindVertexBuffer(3, b[0], i * 4 * sizeof *both, sizeof *both), glBindVertexBuffer(5, b[2], i * 16, way == BIND_CONSTANT ? 0 : 4);
        if (way == BIND_POINTER && i % 2) { // the color comes from another buffer for this square
            glBindBuffer(GL_ARRAY_BUFFER, b[2]);
            glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, 0, (void *)(intptr_t)(i * 16));
            glBindBuffer(GL_ARRAY_BUFFER, 0);
        } else if (way == BIND_POINTER) {
            glVertexAttribFormat(1, 4, GL_UNSIGNED_BYTE, 1, 8);
            glVertexAttribBinding(1, 3);
        }
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    }
    no_error("drawing");
    for (int i = 0; i < 4; i++) put(&t, i % 2 * 32, i / 2 * 32, i % 2 * 32 + 32, i / 2 * 32 + 32, palette[i]);
    check(&t, "with bindings for the buffers");
}

// Integers for the vertices, in types of all sizes. The shader puts together a color from their bits.
static const struct { const char *name; GLenum type; int bytes, parts; } integer_types[] = {
    {"u8", GL_UNSIGNED_BYTE, 1, 4}, {"i8", GL_BYTE, 1, 4}, {"u16", GL_UNSIGNED_SHORT, 2, 2}, {"i16", GL_SHORT, 2, 3},
    {"u32", GL_UNSIGNED_INT, 4, 1}, {"i32", GL_INT, 4, 4}, {"u32x3", GL_UNSIGNED_INT, 4, 3},
};
enum { INTEGER_TYPES = sizeof integer_types / sizeof *integer_types };
static void integer_vertices(int arg) {
    int kind = arg / 2, indexed = arg % 2, bytes = integer_types[kind].bytes, parts = integer_types[kind].parts;
    int is_signed = integer_types[kind].name[0] == 'i', stride = 8 + 16;
    static struct target t;
    unsigned char data[64 * 6 * 24];
    unsigned short order[64 * 6];
    char vs[700];
    GLuint vao, b[2];
    memset(data, 0x5a, sizeof data);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    for (int i = 0; i < 64 * 6; i++) {
        static const float corner[6][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 0}, {1, 1}, {0, 1}};
        int cell = i / 6, x = cell % 8, y = cell / 8, at = i * stride;
        float place[2] = {(x + corner[i % 6][0]) / 4 - 1, (y + corner[i % 6][1]) / 4 - 1};
        color want = {0, 0, 0, 1};
        memcpy(data + at, place, 8);
        for (int k = 0; k < parts; k++) { // numbers with the top bit set in half of the cells
            long long v = (cell * 37 + k * 11) % 100 + (cell % 2 ? is_signed ? -128 : 1ll << (bytes * 8 - 1) : 0);
            memcpy(data + at + 8 + k * bytes, &v, bytes);
            if (k < 3) want[k] = ((cell * 37 + k * 11) % 100 + (cell % 2 ? 128 : 0)) / 255.f;
        }
        put(&t, x * 8, y * 8, x * 8 + 8, y * 8 + 8, want);
        order[i] = i;
    }
    // The small number and whether there was a large part, for each component.
    snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 3) in highp %svec4 n;\nflat out vec4 v;\n"
             "void main() {\n    %svec4 low = n & %s;\n    bvec4 top = %s;\n    vec4 all = vec4(low) + mix(vec4(0.0), vec4(128.0), top);\n"
             "    v = vec4(all.xyz / 255.0 * vec3(1.0, %d.0, %d.0), 1.0);\n    gl_Position = vec4(p, 0.0, 1.0);\n}\n",
             is_signed ? "i" : "u", is_signed ? "i" : "u", is_signed ? "127" : "127u",
             is_signed ? "lessThan(n, ivec4(0))" : bytes == 1 ? "greaterThan(n, uvec4(127u))" : bytes == 2 ? "greaterThan(n, uvec4(32767u))" : "greaterThan(n, uvec4(2147483647u))",
             parts > 1, parts > 2);
    GLuint p = program(vs, "#version 300 es\nprecision highp float;\nflat in vec4 v;\nout vec4 o;\nvoid main() { o = v; }\n");
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(2, b);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]), glBufferData(GL_ARRAY_BUFFER, sizeof data, data, GL_STATIC_DRAW);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]), glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof order, order, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0), glEnableVertexAttribArray(3);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, stride, 0);
    glVertexAttribIPointer(3, parts, integer_types[kind].type, stride, (void *)8);
    glUseProgram(p);
    for (int half = 0; half < 2; half++) {
        if (indexed) glDrawElements(GL_TRIANGLES, 32 * 6, GL_UNSIGNED_SHORT, (void *)(intptr_t)(half * 32 * 6 * 2));
        else glDrawArrays(GL_TRIANGLES, half * 32 * 6, 32 * 6);
    }
    no_error("drawing");
    check(&t, "with integers for the vertices");
}

// Colors that are integers. Many of these look like floats that are no numbers.
enum { I_POINTS, I_LINES, I_SQUARES, I_INDEXED, I_STREAMED, I_SHAPES };
static const char *const integer_shapes_names[] = {"points", "lines", "squares", "squares-indexed", "squares-streamed"};
static void integer_shapes(int shape) {
    int lines = shape == I_LINES, squares = shape >= I_SQUARES;
    static struct target t;
    static const unsigned colors[8] = {0xffffffff, 0xff00ff00, 0x7f8000ff, 0xffc00000, 0x800000ff, 0xff7f80ff, 0x000000ff, 0xffffff00};
    struct { float at[2]; float unused; unsigned color; } data[48];
    unsigned short order[48];
    GLuint vao, b, p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in highp uint c;\nlayout(location = 2) in float unused;\n"
                               "flat out vec4 v;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); gl_PointSize = 8.0 + unused; v = vec4(uvec4(c, c >> 8, c >> 16, c >> 24) & 255u) / 255.0; }\n",
                               "#version 300 es\nprecision highp float;\nflat in vec4 v;\nout vec4 o;\nvoid main() { o = v; }\n");
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    for (int i = 0; i < 8; i++) {
        color c;
        for (int k = 0; k < 4; k++) c[k] = (colors[i] >> 8 * k & 255) / 255.f;
        for (int end = 0; end < (squares ? 6 : 1 + lines); end++) {
            int at = squares ? i * 6 + end : lines ? i * 2 + end : i;
            data[at].at[0] = lines ? end ? 1.2f : -1.2f : (i * 8 + 4) / 32.f - 1;
            data[at].at[1] = (i * 8 + (lines ? 4.5f : 4)) / 32.f - 1;
            if (squares) data[at].at[0] += end == 1 || end == 3 || end == 4 ? .125f : -.125f, data[at].at[1] += end == 2 || end > 3 ? .125f : -.125f;
            order[at] = at;
            data[at].unused = 0, data[at].color = colors[i];
        }
        if (lines) put(&t, 0, i * 8 + 4, W, i * 8 + 5, c); // one pixel high
        else put(&t, i * 8, i * 8, i * 8 + 8, i * 8 + 8, c);
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof data, data, shape == I_STREAMED ? GL_STREAM_DRAW : GL_STATIC_DRAW);
    for (int i = 0; i < 3; i++) glEnableVertexAttribArray(i);
    if (shape == I_INDEXED) glGenBuffers(1, &b), glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b), glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof order, order, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, sizeof *data, 0);
    glVertexAttribIPointer(1, 1, GL_UNSIGNED_INT, sizeof *data, (void *)12);
    glVertexAttribPointer(2, 1, GL_FLOAT, 0, sizeof *data, (void *)8);
    glUseProgram(p);
    if (shape == I_INDEXED) glDrawElements(GL_TRIANGLES, 48, GL_UNSIGNED_SHORT, 0);
    else glDrawArrays(squares ? GL_TRIANGLES : lines ? GL_LINES : GL_POINTS, 0, squares ? 48 : lines ? 16 : 8);
    no_error("drawing");
    check(&t, "with integers for the colors");
}

// Integers in the first attribute, with fewer parts than the shader reads, and in attributes without an array.
enum { N_POINTS, N_LINES, N_SQUARES, N_INDEXED, N_CONSTANT, N_NUMBERED };
static const struct { const char *name; int shape, parts, streamed; } integer_inputs[] = {
    {"first-points", N_POINTS, 4, 0}, {"first-points-pair", N_POINTS, 2, 0}, {"first-lines", N_LINES, 4, 0}, {"first-lines-pair", N_LINES, 2, 0},
    {"first-squares", N_SQUARES, 4, 0}, {"first-squares-indexed", N_INDEXED, 4, 0}, {"first-squares-streamed", N_SQUARES, 3, 1},
    {"constant", N_CONSTANT, 4, 0}, {"constant-streamed", N_CONSTANT, 4, 1}, {"numbered", N_NUMBERED, 4, 0},
};
enum { INTEGER_INPUTS = sizeof integer_inputs / sizeof *integer_inputs };
static void integer_input(int arg) {
    int shape = integer_inputs[arg].shape, parts = integer_inputs[arg].parts, streamed = integer_inputs[arg].streamed;
    int lines = shape == N_LINES, squares = shape == N_SQUARES || shape == N_INDEXED || shape == N_CONSTANT, corners = squares ? 6 : 1 + lines;
    static struct target t;
    static const unsigned colors[8] = {0xffffffff, 0xff00ff00, 0x7f8000ff, 0xffc00000, 0x800000ff, 0xff7f80ff, 0x000000ff, 0xffffff00};
    struct { short at[2]; unsigned color; } data[48]; // half pixels
    unsigned short order[48];
    char vs[700];
    GLuint vao, b;
    snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in highp ivec%d at;\nlayout(location = 1) in highp uint c;\nflat out vec4 v;\nvoid main() {\n"
             "    vec2 p = vec2(at.xy);\n%s%s    gl_Position = vec4(p / 64.0 - 1.0, 0.0, 1.0);\n    gl_PointSize = 8.0;\n"
             "    v = vec4(uvec4(c, c >> 8, c >> 16, c >> 24) & 255u) / 255.0;\n}\n",
             parts, parts > 2 ? parts > 3 ? "    p = (p + float(at.z)) * float(at.w);\n" : "    p += float(at.z);\n" : "",
             shape == N_NUMBERED ? "    p.x += float(gl_VertexID * 16);\n" : "");
    GLuint p = program(vs, "#version 300 es\nprecision highp float;\nflat in vec4 v;\nout vec4 o;\nvoid main() { o = v; }\n");
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    for (int i = 0; i < 8; i++) {
        color c;
        for (int k = 0; k < 4; k++) c[k] = (colors[i] >> 8 * k & 255) / 255.f;
        for (int end = 0; end < corners; end++) {
            int at = i * corners + end, right = end == 1 || end == 3 || end == 4, up = end == 2 || end > 3;
            data[at].at[0] = lines ? end ? 141 : -13 : squares ? (i + right) * 16 : (shape == N_NUMBERED ? 0 : i * 16) + 8;
            data[at].at[1] = i * 16 + (lines ? 9 : squares ? up * 16 : 8);
            data[at].color = colors[i];
            order[at] = at;
        }
        if (lines) put(&t, 0, i * 8 + 4, W, i * 8 + 5, c);
        else put(&t, i * 8, i * 8, i * 8 + 8, i * 8 + 8, c);
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof data, data, streamed ? GL_STREAM_DRAW : GL_STATIC_DRAW);
    glEnableVertexAttribArray(0);
    glVertexAttribIPointer(0, 2, GL_SHORT, sizeof *data, 0);
    glVertexAttribIPointer(1, 1, GL_UNSIGNED_INT, sizeof *data, (void *)4);
    if (shape != N_CONSTANT) glEnableVertexAttribArray(1);
    if (shape == N_INDEXED) glGenBuffers(1, &b), glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b), glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof order, order, GL_STATIC_DRAW);
    glUseProgram(p);
    if (shape == N_INDEXED) glDrawElements(GL_TRIANGLES, 48, GL_UNSIGNED_SHORT, 0);
    else if (shape == N_CONSTANT) for (int i = 0; i < 8; i++) {
        glVertexAttribI4ui(1, colors[i], 0, 0, 0);
        glDrawArrays(GL_TRIANGLES, i * 6, 6);
    } else glDrawArrays(squares ? GL_TRIANGLES : lines ? GL_LINES : GL_POINTS, 0, 8 * corners);
    glVertexAttribI4ui(1, 0, 0, 0, 1);
    no_error("drawing");
    check(&t, "with integers as inputs");
}

// Uniforms of a program change while another one is in use.
static void program_uniforms(int arg) {
    (void)arg;
    static struct target t;
    static const char VS[] = "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform mat4 m;\nvoid main() { gl_Position = m * vec4(p, 0.0, 1.0); }\n";
    static const char FS[] = "#version 300 es\nprecision highp float;\nuniform vec4 color[2];\nuniform int which;\nout vec4 o;\nvoid main() { o = color[which]; }\n";
    GLuint programs[2] = {program(VS, FS), program(VS, FS)};
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glBindVertexArray(unit_square());
    for (int i = 0; i < 16; i++) {
        GLuint now = programs[i / 2 % 2], other = programs[!(i / 2 % 2)];
        int x = i % 4 * 16, y = i / 4 * 16;
        const float *c = palette[(i * 5 + i / 4) % 3];
        const float m[16] = {.5f, 0, 0, 0, 0, .5f, 0, 0, 0, 0, 1, 0, x / 32.f - 1, y / 32.f - 1, 0, 1};
        glUseProgram(other); // the one that does not draw
        glProgramUniform4f(now, glGetUniformLocation(now, i % 2 ? "color[1]" : "color[0]"), c[0], c[1], c[2], c[3]);
        glProgramUniform1i(now, glGetUniformLocation(now, "which"), i % 2);
        if (i % 3) glUseProgram(now);
        glProgramUniformMatrix4fv(now, glGetUniformLocation(now, "m"), 1, 0, m);
        if (i % 3 == 0) glUseProgram(now);
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        put(&t, x, y, x + 16, y + 16, c);
    }
    no_error("drawing");
    check(&t, "with uniforms set by the name of the program");
}

// A fence is done when the work before it is, and not earlier.
static void fence_state(int waits) {
    static struct target t;
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nuniform int n;\nout vec4 o;\n"
                                "void main() { float s = gl_FragCoord.x; for (int i = 0; i < n; i++) s = fract(s * 1.37 + 0.11);\n"
                                "o = color + s * 1e-6; }\n");
    if (!make(&t, RGBA8, 0)) return;
    GLsync none = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    clear(&t, D, -1);
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, B);
    glUniform1i(glGetUniformLocation(p, "n"), 20000);
    draw_rect(p, 0, 0, W, H, 0);
    put(&t, 0, 0, W, H, B);
    GLsync f = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
    no_error("glFenceSync");
    if (!f || !none || f == none) fail("glFenceSync returns %p and %p", (void *)none, (void *)f);
    GLint state = 0, n = 0;
    glGetSynciv(f, GL_SYNC_STATUS, 1, &n, &state);
    if (n != 1 || state != GL_UNSIGNALED) fail("status 0x%x at the start of long work", state);
    GLenum now = glClientWaitSync(f, 0, 0);
    if (now != GL_TIMEOUT_EXPIRED) fail("the first wait gives 0x%x", now);
    if (waits) now = glClientWaitSync(f, GL_SYNC_FLUSH_COMMANDS_BIT, 3000000000ull);
    else for (int i = 0; i < 3000 && state != GL_SIGNALED; i++) usleep(1000), glGetSynciv(f, GL_SYNC_STATUS, 1, 0, &state);
    if (waits && now != GL_CONDITION_SATISFIED) fail("waiting gives 0x%x", now);
    glGetSynciv(f, GL_SYNC_STATUS, 1, 0, &state);
    if (state != GL_SIGNALED) fail("status 0x%x after the wait", state);
    if (glClientWaitSync(f, 0, 0) != GL_ALREADY_SIGNALED || glClientWaitSync(none, 0, 0) != GL_ALREADY_SIGNALED) fail("not signaled any more");
    glWaitSync(f, 0, GL_TIMEOUT_IGNORED);
    if (!glIsSync(f)) fail("glIsSync does not know it");
    glDeleteSync(f), glDeleteSync(none), glDeleteSync(0);
    if (glIsSync(f)) fail("a deleted fence is still there");
    no_error("the commands for fences");
    check(&t, "after the fence");
}

// A large texture that gets new parts between the draws, such as one with letters.
static const struct { const char *name; GLenum internal, format; int bytes; } atlas_formats[] = {
    {"rgba", GL_RGBA, GL_RGBA, 4}, {"rgb", GL_RGB, GL_RGB, 3}, {"r8", GL_R8, GL_RED, 1}, {"rg8", GL_RG8, GL_RG, 2},
    {"alpha", GL_ALPHA, GL_ALPHA, 1}, {"luminance", GL_LUMINANCE, GL_LUMINANCE, 1}, {"luminancealpha", GL_LUMINANCE_ALPHA, GL_LUMINANCE_ALPHA, 2},
};
enum { T_PARTS, T_WHOLE, T_COPY, T_MIPMAP, T_NEW, T_WAYS, T_FORMATS = sizeof atlas_formats / sizeof *atlas_formats };
static const char *const atlas_ways[] = {"parts", "whole", "copy", "mipmap", "new"};
static void atlas_color(GLenum format, const float *c, int copied, float *to) { // what a shader reads
    float l = c[0], a = copied ? c[3] : c[1];
    if (format == GL_RGBA) memcpy(to, c, sizeof(color));
    else if (format == GL_RGB) memcpy(to, (color){c[0], c[1], c[2], 1}, sizeof(color));
    else if (format == GL_RED) memcpy(to, (color){c[0], 0, 0, 1}, sizeof(color));
    else if (format == GL_RG) memcpy(to, (color){c[0], c[1], 0, 1}, sizeof(color));
    else if (format == GL_ALPHA) memcpy(to, (color){0, 0, 0, copied ? c[3] : c[0]}, sizeof(color));
    else memcpy(to, (color){l, l, l, format == GL_LUMINANCE ? 1 : a}, sizeof(color));
}
static void atlas_changed(int arg) {
    enum { CELLS = 8, CELL = 64, SIDE = W / 8, STEPS = 400 };
    int way = arg % T_WAYS, bytes = atlas_formats[arg / T_WAYS].bytes, level = way == T_MIPMAP ? 2 : 0;
    GLenum internal = atlas_formats[arg / T_WAYS].internal, format = atlas_formats[arg / T_WAYS].format;
    static const color tints[5] = {{.2f, .6f, .4f, .8f}, {.8f, .2f, .6f, .4f}, {.4f, .8f, .2f, 1}, {1, .4f, 0, .6f}, {0, 1, .8f, .2f}};
    static struct target t, other;
    static unsigned char data[CELLS * CELL * CELLS * CELL * 4];
    color cells[CELLS * CELLS];
    unsigned seed = 17;
    GLuint tex, p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\n"
                            "void main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n",
                            "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform vec4 at;\nout vec4 o;\n"
                            "void main() { o = textureLod(t, at.xy, at.z); }\n");
#define RANDOM(n) (int)((seed = seed * 1103515245 + 12345) / 65536 % (n))
    if (way == T_COPY && !make(&other, RGBA8, 0)) return;
    if (!make(&t, RGBA8, 0)) return;
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, level ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    memset(data, 0, sizeof data);
    glTexImage2D(GL_TEXTURE_2D, 0, internal, CELLS * CELL, CELLS * CELL, 0, format, GL_UNSIGNED_BYTE, data);
    for (int i = 0; i < CELLS * CELLS; i++) atlas_color(format, (color){0}, 0, cells[i]);
    if (level) glGenerateMipmap(GL_TEXTURE_2D);
    clear(&t, D, -1);
    for (int step = 0; step < STEPS; step++) {
        int whole = (way == T_WHOLE || way == T_NEW) && step % 9 == 8, x = whole ? 0 : RANDOM(CELLS), y = whole ? 0 : RANDOM(CELLS);
        int w = whole ? CELLS : 1 + RANDOM(CELLS - x), h = whole ? CELLS : 1, copied = way == T_COPY && step % 3 == 2;
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        const float *all = tints[RANDOM(5)];
        for (int i = 0; i < w * h; i++) {
            const float *c = copied ? all : tints[RANDOM(5)];
            atlas_color(format, c, copied, cells[(y + i / w) * CELLS + x + i % w]);
            for (int k = 0; k < CELL * CELL; k++) {
                size_t at = (size_t)((i / w * CELL + k / CELL) * w * CELL + i % w * CELL + k % CELL) * bytes;
                for (int m = 0; m < bytes; m++) data[at + m] = lroundf(c[m] * 255);
            }
        }
        if (copied) {
            clear(&other, all, -1);
            for (int i = 0; i < w; i++) glCopyTexSubImage2D(GL_TEXTURE_2D, 0, (x + i) * CELL, y * CELL, 0, 0, CELL, CELL);
        } else if (whole && way == T_NEW) glTexImage2D(GL_TEXTURE_2D, 0, internal, CELLS * CELL, CELLS * CELL, 0, format, GL_UNSIGNED_BYTE, data);
        else glTexSubImage2D(GL_TEXTURE_2D, 0, x * CELL, y * CELL, w * CELL, h * CELL, format, GL_UNSIGNED_BYTE, data);
        if (level) glGenerateMipmap(GL_TEXTURE_2D);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glBindVertexArray(unit_square());
        for (int times = RANDOM(4); times; times--) {
            int i = RANDOM(CELLS * CELLS), sx = RANDOM(SIDE) * 8, sy = RANDOM(SIDE) * 8;
            glUniform4f(glGetUniformLocation(p, "rect"), sx * 2.f / W - 1, sy * 2.f / H - 1, (sx + 8) * 2.f / W - 1, (sy + 8) * 2.f / H - 1);
            glUniform4f(glGetUniformLocation(p, "at"), (i % CELLS + .5f) / CELLS, (i / CELLS + .5f) / CELLS, level, 0);
            glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            put(&t, sx, sy, sx + 8, sy + 8, cells[i]);
        }
        // The next change finds draws that wait, run or are done.
        int end = RANDOM(6);
        if (end == 0) glFlush();
        else if (end == 1) glFinish();
        if (step % 100 != 99) continue;
        no_error("drawing");
        check(&t, "with a texture that keeps changing");
    }
#undef RANDOM
}

// Textures whose colors would fit into fewer bits, which a driver can make use of.
enum { C_WHITE, C_GRAY, C_BLACK, C_RED, C_GRAYALPHA, C_4444, C_565, C_5551, C_REDGREEN, C_FULL, C_KINDS };
static const char *const color_kinds[] = {"white", "gray", "black", "red", "grayalpha", "4444", "565", "5551", "redgreen", "full"};
enum { C_ONE, C_LEVELS, C_SWIZZLED, C_CHANGED, C_LINEAR, C_HOWS };
static const char *const color_hows[] = {"", "-levels", "-swizzled", "-changed", "-linear"};
static void few_colors(int arg) {
    int kind = arg % C_KINDS, how = arg / C_KINDS, w = how == C_LEVELS ? 74 : 64, h = how == C_LEVELS ? 90 : 64;
    static struct target t;
    unsigned char texels[64 * 128][4], shown[64 * 64][4] = {{0}};
    unsigned seed = 3;
    int level = how == C_LEVELS, sw = level ? 37 : w, sh = level ? 45 : h; // the size of what is drawn
    GLuint tex, p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform int level;\nuniform vec2 size;\nout vec4 o;\n"
                                     "void main() { o = level < 0 ? texture(t, gl_FragCoord.xy / size)\n"
                                     "  : texelFetch(t, ivec2(gl_FragCoord.xy) % textureSize(t, level), level); }\n");
    if (!make(&t, RGBA8, 0)) return;
    struct format near = formats[RGBA8];
    near.tol = how == C_LINEAR ? 3 : 1;
    t.f = &near;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    for (int i = 0, lw = w, lh = h; i == 0 || (how == C_LEVELS && (lw || lh)); i++, lw /= 2, lh /= 2) {
        if (!lw) lw = 1;
        if (!lh) lh = 1;
        for (int k = 0; k < lw * lh; k++) {
            int c[4];
            for (int j = 0; j < 4; j++) c[j] = (seed = seed * 1103515245 + 12345) >> 16 & 255;
            int five[3] = {c[0] >> 3, c[1] >> 3, c[2] >> 3}, r = c[0], g = c[1], b = c[2], a = c[3];
            if (kind == C_WHITE) r = g = b = 255;
            else if (kind == C_GRAY || kind == C_GRAYALPHA) g = b = r;
            else if (kind == C_BLACK) r = g = b = 0;
            else if (kind == C_RED) g = b = 0;
            else if (kind == C_REDGREEN) b = 0;
            else if (kind == C_4444) r = (r & 15) * 17, g = (g & 15) * 17, b = (b & 15) * 17, a = (a & 15) * 17;
            else if (kind == C_565 || kind == C_5551) {
                r = five[0] << 3 | five[0] >> 2, b = five[2] << 3 | five[2] >> 2;
                g = kind == C_565 ? (g & 0xfc) | g >> 6 : five[1] << 3 | five[1] >> 2;
                a = a & 1 ? 255 : 0;
            }
            if (kind == C_GRAY || kind == C_RED || kind == C_REDGREEN || kind == C_565) a = 255;
            unsigned char texel[4] = {r, g, b, a};
            memcpy(texels[k], texel, 4);
        }
        glTexImage2D(GL_TEXTURE_2D, i, GL_RGBA8, lw, lh, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
        if (i == level) memcpy(shown, texels, sw * sh * 4);
        if (lw == 1 && lh == 1) break;
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, how == C_LEVELS ? GL_NEAREST_MIPMAP_NEAREST : how == C_LINEAR ? GL_LINEAR : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, how == C_LINEAR ? GL_LINEAR : GL_NEAREST);
    static const GLenum from[] = {GL_ALPHA, GL_ONE, GL_RED, GL_GREEN};
    if (how == C_SWIZZLED) for (int j = 0; j < 4; j++) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_SWIZZLE_R + j, from[j]);
    for (int round = 0; round < 2; round++) {
        clear(&t, D, -1);
        glUseProgram(p);
        glUniform1i(glGetUniformLocation(p, "level"), how == C_LINEAR ? -1 : level);
        glUniform2f(glGetUniformLocation(p, "size"), W, H);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, tex);
        draw_rect(p, 0, 0, W, H, 0);
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
            const unsigned char *c = shown[y % sh * sw + x % sw];
            const int turned[4] = {c[3], 255, c[0], c[1]};
            for (int j = 0; j < 4; j++) t.want[y][x][j] = (how == C_SWIZZLED ? turned[j] : c[j]) / 255.f;
        }
        no_error("drawing");
        check(&t, round ? "after a change" : "from a texture");
        if (how != C_CHANGED) break;
        static const unsigned char other[2][4] = {{1, 2, 3, 4}, {250, 131, 77, 129}}; // needs all bits
        memcpy(shown[5 * sw + 7], other[0], 8);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 7, 5, 2, 1, GL_RGBA, GL_UNSIGNED_BYTE, other);
    }
}

static void empty_main(int how) { // a shader without outputs still writes depth
    static struct target t;
    static const char *const bodies[] = {
        "void main() {}", "void main() { if (gl_FragCoord.x < 32.0) discard; }",
        "out vec4 o; void main() { o = vec4(1.0); }",
        "out vec4 o; void main() { o = vec4(1.0); if (gl_FragCoord.x < 32.0) discard; }",
    };
    int discards = how & 1;
    char fs[200];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\n%s\n", bodies[how]);
    GLuint p = program(RECT_VS, fs);
    if (!make(&t, RGBA8, depth_buffer())) return;
    glEnable(GL_DEPTH_TEST);
    clear(&t, A, 1);
    glColorMask(0, 0, 0, 0);
    draw_rect(p, 16, 16, 48, 48, -.5f);
    glColorMask(1, 1, 1, 1);
    rect(&t, 0, 0, W, H, 0, B); // behind the depth from before
    put(&t, discards ? 32 : 16, 16, 48, 48, A);
    check(&t, "behind a draw without color");
}

static void narrow_output(int parts) { // fragment outputs with fewer components
    static struct target t;
    static const char *const kinds[] = {"float", "vec2", "vec3"}, *const lanes[] = {"r", "rg", "rgb"};
    static const int formats_of[] = {2, 3, 1}; // r8, rg8, rgb8
    char fs[300];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout %s o;\n"
             "void main() { o = color.%s; if (gl_FragCoord.x > 32.0) o *= 0.5; }\n", kinds[parts - 1], lanes[parts - 1]);
    GLuint p = program(RECT_VS, fs);
    if (!make(&t, formats_of[parts - 1], 0)) return;
    clear(&t, A, -1);
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, B);
    draw_rect(p, 0, 0, W, H, 0);
    const color half_b = {B[0] / 2, B[1] / 2, B[2] / 2, 1};
    put(&t, 0, 0, W / 2, H, B);
    put(&t, W / 2, 0, W, H, half_b);
    check(&t, "from a narrow output");
}

static void point_size(int form) { // the size depends on a uniform
    static struct target t;
    static const char *const forms[] = {
        "if (big > 0.5) gl_PointSize = 32.0; else gl_PointSize = 16.0;",
        "gl_PointSize = 16.0; if (big > 0.5) { gl_PointSize = 32.0; }",
        "gl_PointSize = 0.0; for (int i = 0; i < 8; i++) gl_PointSize += big > 0.5 ? 4.0 : 2.0;",
    };
    char vs[400];
    snprintf(vs, sizeof vs, "#version 300 es\nuniform vec2 at;\nuniform float big;\n"
             "layout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(at + p * 0.0, 0.0, 1.0); %s }\n", forms[form]);
    GLuint p = program(vs, PLAIN_FS);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    glUseProgram(p);
    glBindVertexArray(unit_square());
    for (int k = 0; k < 2; k++) {
        int x = 16 + 32 * k, r = k ? 16 : 8;
        glUniform2f(glGetUniformLocation(p, "at"), x * 2.f / W - 1, 0);
        glUniform1f(glGetUniformLocation(p, "big"), k);
        glUniform4fv(glGetUniformLocation(p, "color"), 1, palette[k + 1]);
        glDrawArrays(GL_POINTS, 0, 1);
        put(&t, x - r, H / 2 - r, x + r, H / 2 + r, palette[k + 1]);
    }
    no_error("drawing points");
    check(&t, "as points of two sizes");
}

static void compiles(int i) { // forms that must be accepted, and what they compute
    static const struct { const char *body; float want; } forms[] = {
        {"const int N = 4; for (int i = 0; i < N; i++) s += 1.0;", 4},
        {"for (int i = 0; i < int(k * 8.0); i++) s += 1.0;", 4},
        {"for (float i = 0.0; i < 4.0; i += 1.0) s += 1.0;", 4},
        {"for (int i = 4; i > 0; i--) s += 1.0;", 4},
        {"for (int i = 0; i < 4; i = i + 1) s += 1.0;", 4},
        {"for (int i = 0; i != 4; i++) s += 1.0;", 4},
        {"int i; for (i = 0; i < 4; i++) s += 1.0;", 4},
        {"for (;;) { s += 1.0; if (s > 3.5) break; }", 4},
        {"int i = 0; while (i < 40) { i++; if (k > 2.0) return; s += 0.25; }", 10},
        {"do { s += 1.0; } while (s < 40.0 * k);", 20},
        {"switch (int(k * 4.0)) { case 2: s = 4.0; break; default: s = 1.0; }", 4},
        {"for (int i = 0; i < 40; i++) { if (i >= int(k * 60.0)) break; s += texelFetch(t, ivec2(i % 8, 0), 0).a; }", 30},
        {"for (int i = 0; i < 200; i++) s += 0.25;", 50},
    };
    enum { N = sizeof forms / sizeof *forms };
    static struct target t, from;
    if (i >= N) {
        skip("no such form");
        return;
    }
    char fs[700];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform float k;\n"
             "uniform highp sampler2D t;\nout vec4 o;\nvoid main() { o = vec4(0.0); float s = 0.0; %s\n"
             "  o = vec4(s / 255.0, 0.0, 0.0, 1.0); }\n", forms[i].body);
    GLuint p = program(RECT_VS, fs);
    if (!make(&from, RGBA8, 0) || !make(&t, RGBA8, 0)) return;
    clear(&from, A, -1);
    clear(&t, B, -1);
    glBindTexture(GL_TEXTURE_2D, from.tex);
    glUseProgram(p);
    glUniform1f(glGetUniformLocation(p, "k"), .5f);
    draw_rect(p, 0, 0, W, H, 0);
    const color want = {forms[i].want / 255, 0, 0, 1};
    put(&t, 0, 0, W, H, want);
    check(&t, forms[i].body);
}

// Derivatives of values that the shader has just computed. The driver may take
// them per row and column of a quad or once per quad, so the functions are
// linear or change slowly, and the tolerance covers the rest.
static double slope_value(int form, double x, double y, int axis) {
    const double h = .5;
    #define F(x, y) (form == 0 ? (x) * .013 + (y) * .007 \
                    : form == 1 ? sqrt(((x) - 20) * ((x) - 20) + ((y) - 90) * ((y) - 90)) * .02 \
                    : ((x) * .03 + .2) * ((y) * .02 + .1) * .5)
    double r = axis ? F(x, y + h) - F(x, y - h) : F(x + h, y) - F(x - h, y);
    #undef F
    return r;
}
enum { SLOPES = 9 };
static void derivatives(int arg) {
    static struct target t;
    int form = arg % SLOPES, windowed = arg >= SLOPES; // whose rows can run down
    static const char *const forms[] = {
        "float v = p.x * k.x + p.y * k.y; o = vec4(dFdx(v), dFdy(v), 0.0, 0.0);",
        "float v = length(p - vec2(20.0, 90.0)) * k.w; o = vec4(dFdx(v), dFdy(v), 0.0, 0.0);",
        "vec2 q = p * vec2(0.03, 0.02) + vec2(0.2, 0.1); o = vec4(dFdx(q.x * q.y * k.z), dFdy(q.x * q.y * k.z), 0.0, 0.0);",
        "float v = p.x * k.x - p.y * k.y; o = vec4(fwidth(v), 0.0, 0.0, 0.0);",
        "vec3 a = vec3(p * k.xy, p.x * k.w); vec3 n = cross(dFdx(a), dFdy(a)); o = vec4(n.z * 1000.0, dFdx(k.x), 0.0, 0.0);",
        "vec3 q = far * k.xyw; vec3 n = cross(dFdx(q), dFdy(q)); o = vec4(abs(n) * 250.0, 0.0);",
        "float d = length(at - vec2(0.3, 1.4)) - k.z; float w = fwidth(d); o = vec4(w * 6.0, 0.0, 0.0, 0.0);",
        "vec3 q = far * k.xyw + 1.0; o = vec4(dFdx(q) * 8.0, 0.0);",
        "float a = far.x * k.x; float b = a * a + far.y; o = vec4(dFdx(a), dFdy(b) * 0.05, dFdx(a * 2.0), 0.0);",
    };
    char fs[600];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nin vec2 at;\nin vec3 far;\nuniform vec4 k;\nout vec4 o;\n"
             "void main() { vec2 p = at * 64.0; %s o = vec4(o.rgb * 4.0 + 0.25, 1.0); }\n", forms[form]);
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\nout vec2 at;\nout vec3 far;\n"
                       "void main() { at = p; far = vec3(p, p.x + 2.0 * p.y) * 64.0; gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n", fs);
    if (windowed ? !window(&t) : !make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "k"), .013f, .007f, .5f, .02f);
    draw_rect(p, 0, 0, W, H, 0);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            // Centers of the quad for the curved functions.
            double qx = x / 2 * 2 + 1, qy = y / 2 * 2 + 1;
            double v[3] = {0};
            if (form < 3) v[0] = slope_value(form, qx, qy, 0), v[1] = slope_value(form, qx, qy, 1);
            else if (form == 3) v[0] = .013 + .007;
            else if (form == 4) v[0] = .013 * .007 * 1000;
            else if (form == 5) v[0] = .02 * .007 * 250, v[1] = 2 * .013 * .02 * 250, v[2] = .013 * .007 * 250;
            else if (form == 6) {
                double dx = qx / 64 - .3, dy = qy / 64 - 1.4, l = sqrt(dx * dx + dy * dy);
                v[0] = (fabs(dx / l) + fabs(dy / l)) / 64 * 6;
            } else if (form == 7) v[0] = .013 * 8, v[2] = .02 * 8;
            else v[0] = .013, v[1] = .05, v[2] = .026;
            const color c = {v[0] * 4 + .25, v[1] * 4 + .25, v[2] * 4 + .25, 1};
            put(&t, x, y, x + 1, y + 1, c);
        }
    no_error("drawing");
    int extra = form == 1 || form == 2 || form == 6 ? 2 : 1;
    if (windowed) check_window(&t, extra, "derivatives in a window");
    else check_blended(&t, extra, "derivatives");
}

// ------------------------------------------------- parts that some pixels skip

// Long arms of an if. Pixels of one quad can need different ones, and a lookup
// finds its level only with the coordinates of all four.
enum { K_COLUMNS, K_ROWS, K_ONE, K_THREE, K_FIFTH, K_HALF, K_SHAPES };
static const char *const skip_shapes[] = {"columns", "rows", "one", "three", "fifth", "half"};
static const char *const skip_tests[] = {
    "mod(at.x, 2.0) < 1.0", "mod(at.y, 2.0) < 1.0", "mod(at.x, 2.0) + mod(at.y, 2.0) < 1.0",
    "mod(at.x, 2.0) + mod(at.y, 2.0) > 0.5", "mod(at.x, 5.0) < 1.0", "at.x > at.y",
};
static int skip_wanted(int shape, int x, int y) {
    switch (shape) {
    case K_COLUMNS: return x % 2 == 0;
    case K_ROWS: return y % 2 == 0;
    case K_ONE: return x % 2 + y % 2 == 0;
    case K_THREE: return x % 2 + y % 2 > 0;
    case K_FIFTH: return x % 5 == 0;
    default: return x > y;
    }
}
enum { K_LEVEL, K_SLOPE, K_NESTED, K_ELSE, K_EXACT, K_LOOP, K_PARTS };
static const char *const skip_parts[] = {"level", "slope", "nested", "else", "exact", "loop"};

static void skipped_part(int arg) {
    static struct target t;
    static unsigned char texels[64 * 64][4];
    int shape = arg / K_PARTS, part = arg % K_PARTS;
    // `busy` is long and returns 0. The steps between pixels are 4 and 8 texels.
    static const char *const bodies[] = {
        "o = texture(s, at * 0.0625 + busy());",
        "float v = at.x * 0.125 + at.y * 0.25 + busy(); o = vec4(dFdx(v), dFdy(v), 0.0, 1.0);",
        "o = texture(s, at * 0.0625 + busy()); if (at.y > 20.5) { vec4 a = texture(s, at * 0.125 + busy()); o = a; }",
        "o = texture(s, at * 0.0625 + busy()); } else { o = texture(s, at * 0.125 + busy());",
        "o = textureLod(s, at * 0.0625 + busy(), 4.0);",
        "float v = busy(); for (int i = 0; i < int(k.w); i++) v += k.x * k.z; o = texture(s, at * 0.0625 + v);",
    };
    char fs[1500];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform vec4 k;\nuniform sampler2D s;\nout vec4 o;\n"
             "float busy() { float a = k.x, b = k.y; a = a * a + b; b = b * a + k.x; a = a * b + k.y; b = b * b + a; a = a * a + b; b = b * a + k.x; return (a + b) * k.z; }\n"
             "void main() { vec2 at = floor(gl_FragCoord.xy); o = vec4(0.0, 0.0, 1.0, 1.0);\nif (%s) { %s } }\n", skip_tests[shape], bodies[part]);
    GLuint p = program(RECT_VS, fs), levels;
    if (!make(&t, RGBA8, 0)) return;
    glGenTextures(1, &levels);
    glBindTexture(GL_TEXTURE_2D, levels);
    for (int l = 0; l < 7; l++) {
        const color c = {l * 32 / 255.f, 1 - l * 32 / 255.f, 0, 1};
        for (int i = 0; i < 64 * 64; i++)
            for (int k = 0; k < 4; k++) texels[i][k] = c[k] * 255 + .5f;
        glTexImage2D(GL_TEXTURE_2D, l, GL_RGBA8, 64 >> l, 64 >> l, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    }
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
    clear(&t, D, -1);
    glUseProgram(p);
    glUniform4f(glGetUniformLocation(p, "k"), .3f, .2f, 0, 5);
    draw_rect(p, 0, 0, W, H, 0);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            int wanted = skip_wanted(shape, x, y), level = 2;
            if ((part == K_NESTED && y > 20) || (part == K_ELSE && !wanted)) level = 3;
            if (part == K_EXACT) level = 4;
            color c = {level * 32 / 255.f, 1 - level * 32 / 255.f, 0, 1};
            if (part == K_SLOPE) c[0] = .125f, c[1] = .25f;
            const color other = {0, 0, 1, 1};
            put(&t, x, y, x + 1, y + 1, wanted || part == K_ELSE ? c : other);
        }
    no_error("drawing");
    check(&t, "parts that some pixels skip");
}

// ---------------------------------------------- more values than registers

// All of these numbers are needed until the end, and a shader has at most 63
// registers.
enum { VALUES = 80, ROUNDS = 3 };
enum { Z_STRAIGHT, Z_LOOP, Z_ARMS, Z_INNER, Z_TEXELS, Z_FORMS };
static const char *const spill_forms[] = {"straight", "loop", "arms", "inner", "texels"};

// The texel at x, y has 3 x + 5 y.
static void spill_code(char *out, int form) {
    char up[VALUES * 32], down[VALUES * 32], *u = up, *d = down;
    for (int i = 0; i < VALUES; i++) {
        out += sprintf(out, "float v%d = mod(at.x * %d.0 + at.y * %d.0 + %d.0, 32.0);\n", i, i % 7 + 1, i % 5 + 2, i);
        u += sprintf(u, "s = mod(s * 5.0 + v%d, 64.0);\n", i);
        d += sprintf(d, "t = mod(t * 3.0 + v%d, 64.0);\n", VALUES - 1 - i);
    }
    out += sprintf(out, "float s = 1.0, t = 2.0;\n");
    if (form == Z_STRAIGHT) sprintf(out, "%s", up);
    else if (form == Z_LOOP) sprintf(out, "for (int j = 0; j < int(k.w); j++) { %s%s }\n", up, down);
    else if (form == Z_ARMS) sprintf(out, "if (v3 < 16.0) { %s } else { %s }\ns = mod(s + t, 64.0);\n%s", up, down, up);
    else if (form == Z_INNER) sprintf(out, "for (int j = 0; j < int(k.w); j++) { if (mod(v5 + float(j), 2.0) < 1.0) { %s }\nt = mod(t * 3.0 + s, 64.0); }\n", up);
    else sprintf(out, "for (int j = 0; j < int(k.w); j++) { %ss = floor(texelFetch(tex, ivec2(s, t), 0).r * 255.0 + 0.5);\nt = mod(t * 3.0 + s, 64.0); }\n", up);
    strcat(out, down);
}
static void spill_result(int form, int x, int y, color c) {
    int v[VALUES], s = 1, t = 2;
#define UP for (int i = 0; i < VALUES; i++) s = (s * 5 + v[i]) % 64
#define DOWN for (int i = VALUES; i-- > 0;) t = (t * 3 + v[i]) % 64
    for (int i = 0; i < VALUES; i++) v[i] = (x * (i % 7 + 1) + y * (i % 5 + 2) + i) % 32;
    if (form == Z_STRAIGHT) UP;
    else if (form == Z_ARMS) {
        if (v[3] < 16) UP;
        else DOWN;
        s = (s + t) % 64;
        UP;
    } else
        for (int j = 0; j < ROUNDS; j++) {
            if (form != Z_INNER || (v[5] + j) % 2 == 0) UP;
            if (form == Z_LOOP) { DOWN; continue; }
            if (form == Z_TEXELS) s = (3 * s + 5 * t) % 64;
            t = (t * 3 + s) % 64;
        }
    DOWN;
#undef UP
#undef DOWN
    c[0] = s / 255.f, c[1] = t / 255.f, c[2] = (s + t) % 64 / 255.f, c[3] = 1;
}

static void spilled(int arg) { // 1: in the vertex shader
    static struct target t;
    static unsigned char texel[H][W][4];
    static char code[VALUES * 200], text[VALUES * 200 + 1000];
    int form = arg / 2;
    static const char *const shapes[] = {
        "#version 300 es\nprecision highp float;\nuniform vec4 k;\nuniform highp sampler2D tex;\nout vec4 o;\n"
        "void main() { vec2 at = floor(gl_FragCoord.xy);\n%s o = vec4(s, t, mod(s + t, 64.0), 255.0) / 255.0; }\n",
        // One square of 4 x 4 pixels for each instance.
        "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 k;\nuniform highp sampler2D tex;\nflat out vec4 o;\n"
        "void main() { vec2 at = vec2(gl_InstanceID %% 16, gl_InstanceID / 16); gl_Position = vec4((at + p) * 0.125 - 1.0, 0.0, 1.0);\n"
        "%s o = vec4(s, t, mod(s + t, 64.0), 255.0) / 255.0; }\n",
    };
    spill_code(code, form);
    snprintf(text, sizeof text, shapes[arg & 1], code);
    GLuint p = arg & 1 ? program(text, "#version 300 es\nprecision highp float;\nflat in vec4 o;\nout vec4 c;\nvoid main() { c = o; }\n") : program(RECT_VS, text);
    if (!make(&t, RGBA8, 0)) return;
    GLuint tex = texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) texel[y][x][0] = (3 * x + 5 * y) % 64;
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, texel);
    clear(&t, D, -1);
    glUseProgram(p);
    glBindTexture(GL_TEXTURE_2D, tex);
    glUniform4f(glGetUniformLocation(p, "k"), 0, 0, 0, ROUNDS);
    if (arg & 1) {
        glBindVertexArray(unit_square());
        glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 256);
    } else draw_rect(p, 0, 0, W, H, 0);
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            color c;
            spill_result(form, arg & 1 ? x / 4 : x, arg & 1 ? y / 4 : y, c);
            put(&t, x, y, x + 1, y + 1, c);
        }
    no_error("drawing");
    check(&t, "more values than registers");
}

// ----------------------------------------------------------- large meshes

// The hardware can compute all positions first, and what else the vertex
// shader stores only for triangles that can be seen.
enum { Y_INSIDE, Y_OUTSIDE, Y_PART, Y_INSTANCES, Y_BEHIND, Y_NUMBER, Y_KINDS };
static const char *const large_kinds[] = {"inside", "outside", "part", "instances", "behind", "number"};
enum { Y_SHORT, Y_INT, Y_ARRAYS, Y_HOWS };
static const char *const large_hows[] = {"short", "int", "arrays"};
enum { CELLS = 32, EDGE = CELLS + 1, CORNERS = CELLS * CELLS * 6 };

static void large_mesh(int arg) { // 1: back faces are left out, 2: more draws in the pass
    static struct target t;
    static float points[EDGE * EDGE][2], apart[CORNERS][2];
    static uint32_t large[CORNERS];
    static uint16_t small[CORNERS];
    int how = arg / 4 % Y_HOWS, kind = arg / 4 / Y_HOWS;
    GLuint vao, buffers[3], p = program(
        "#version 300 es\nlayout(location = 0) in vec2 place;\nlayout(location = 1) in float shift;\n"
        "uniform vec4 rect;\nuniform float z;\nuniform int number;\nout vec2 at;\nflat out vec4 cell;\n"
        "void main() { vec2 p = place; int i = gl_VertexID / 6, k = gl_VertexID % 6;\n"
        "  if (number == 1) p = vec2(gl_VertexID % 33, gl_VertexID / 33);\n"
        "  if (number == 2) p = vec2(i % 32, i / 32) + vec2(k < 2 || k == 3, k == 1 || k == 3 || k == 4);\n"
        "  at = p / 32.0; gl_Position = vec4(mix(rect.xy, rect.zw, at) + vec2(shift, 0), z, 1.0);\n"
        "  cell = vec4(mod(p.x * 7.0 + p.y * 3.0, 16.0) / 16.0, mod(p.x * 5.0 + p.y, 16.0) / 16.0, gl_InstanceID, 0.0); }\n",
        "#version 300 es\nprecision highp float;\nin vec2 at;\nflat in vec4 cell;\nout vec4 o;\n"
        "void main() { o = vec4(at.x, (at.y + cell.z) * 0.5, cell.xy); }\n");
    if (!make(&t, RGBA8, depth_buffer())) return;
    for (int i = 0; i < EDGE * EDGE; i++) points[i][0] = i % EDGE, points[i][1] = i / EDGE;
    for (int i = 0; i < CORNERS; i++) {
        // Both triangles of a cell take their number from its first corner.
        static const int corners[] = {1, EDGE + 1, 0, EDGE + 1, EDGE, 0};
        large[i] = small[i] = i / 6 / CELLS * EDGE + i / 6 % CELLS + corners[i % 6];
        memcpy(apart[i], points[large[i]], sizeof *apart);
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(3, buffers);
    glBindBuffer(GL_ARRAY_BUFFER, buffers[0]);
    if (how == Y_ARRAYS) glBufferData(GL_ARRAY_BUFFER, sizeof apart, apart, GL_STATIC_DRAW);
    else glBufferData(GL_ARRAY_BUFFER, sizeof points, points, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    if (kind != Y_NUMBER) glEnableVertexAttribArray(0);
    if (kind == Y_INSTANCES) {
        static const float shifts[] = {0, 1};
        glBindBuffer(GL_ARRAY_BUFFER, buffers[2]);
        glBufferData(GL_ARRAY_BUFFER, sizeof shifts, shifts, GL_STATIC_DRAW);
        glVertexAttribPointer(1, 1, GL_FLOAT, 0, 0, 0);
        glVertexAttribDivisor(1, 1);
        glEnableVertexAttribArray(1);
    }
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffers[1]);
    if (how == Y_INT) glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof large, large, GL_STATIC_DRAW);
    else glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof small, small, GL_STATIC_DRAW);

    // Where the mesh is, in pixels. Two kinds draw only the upper half of it.
    float x0 = kind == Y_OUTSIDE ? -64 : 0, x1 = kind == Y_OUTSIDE ? 128 : kind == Y_INSTANCES ? 32 : 64, y0 = x0, y1 = kind == Y_OUTSIDE ? 128 : 64;
    int half = kind == Y_PART || kind == Y_NUMBER, first = half ? CORNERS / 2 : 0, instances = kind == Y_INSTANCES ? 2 : 1;
    clear(&t, D, 1);
    glEnable(GL_DEPTH_TEST);
    for (int i = 0; i < 4 && arg & 2; i++) rect(&t, 9 * i, 5 * i, 9 * i + 30, 5 * i + 9, .5f, palette[i % 4]);
    if (kind == Y_BEHIND) rect(&t, 0, 0, 32, 64, -.5f, B);
    if (arg & 1) glEnable(GL_CULL_FACE);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "number"), kind != Y_NUMBER ? 0 : how == Y_ARRAYS ? 2 : 1);
    glBindVertexArray(vao);
    for (int back = arg & 1; back >= 0; back--) { // nothing is left of the turned one
        glUniform4f(glGetUniformLocation(p, "rect"), (back ? x1 : x0) / 32 - 1, y0 / 32 - 1, (back ? x0 : x1) / 32 - 1, y1 / 32 - 1);
        glUniform1f(glGetUniformLocation(p, "z"), back ? -.9f : 0);
        if (how == Y_ARRAYS) glDrawArraysInstanced(GL_TRIANGLES, first, CORNERS - first, instances);
        else glDrawElementsInstanced(GL_TRIANGLES, CORNERS - first, how == Y_INT ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT,
                                     (void *)(intptr_t)(first * (how == Y_INT ? 4 : 2)), instances);
    }
    glDisable(GL_CULL_FACE);
    glDisable(GL_DEPTH_TEST);
    for (int y = half ? 32 : 0; y < H; y++)
        for (int x = kind == Y_BEHIND ? 32 : 0; x < W; x++) {
            int instance = kind == Y_INSTANCES && x >= 32;
            float u = (x + .5f - instance * 32 - x0) / (x1 - x0), v = (y + .5f - y0) / (y1 - y0);
            int cx = u * CELLS, cy = v * CELLS;
            const color c = {u, (v + instance) * .5f, (cx * 7 + cy * 3) % 16 / 16.f, (cx * 5 + cy) % 16 / 16.f};
            put(&t, x, y, x + 1, y + 1, c);
        }
    no_error("drawing");
    check(&t, "a large mesh");
}

// ------------------------------------------------------------- hard conditions

// A pass that keeps the GPU busy for a while, and paints `c`.
static void slow_at(GLuint fbo, int size, const color c, int rounds) {
    static GLuint p;
    if (!p)
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout vec4 o;\n"
                             "void main() { float s = color.r; for (int i = 0; i < 64; i++) s = fract(s * 1.7 + 0.1);\n"
                             "  o = color + vec4(s > 2.0 ? 1.0 : 0.0); }\n");
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glViewport(0, 0, size, size);
    glUseProgram(p);
    glUniform4fv(glGetUniformLocation(p, "color"), 1, c);
    for (int i = 0; i < rounds; i += 64) draw_rect(p, 0, 0, W, H, 0);
}
static void slow(struct target *t, const color c, int rounds) {
    slow_at(t->fbo, W, c, rounds);
    put(t, 0, 0, W, H, c);
}

enum { J_TEXTURE, J_DEPTH, J_STORAGE, J_BUFFER, J_FRAMEBUFFER, J_WAYS };
static const char *const attach_ways[] = {"texture", "depth", "storage", "buffer", "framebuffer"};

// What a framebuffer has changes or goes away while the GPU still draws into it.
static void attached(int way) {
    static struct target t[3];
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                "void main() { o = vec4(texelFetch(t, ivec2(gl_FragCoord.xy), 0).rgb + 1.0 / 255.0, 1.0); }\n");
    GLuint depth[2] = {depth_buffer(), depth_buffer()};
    for (int i = 0; i < 3; i++)
        if (!make(&t[i], RGBA8, way == J_DEPTH || way == J_BUFFER ? depth[0] : 0)) return;
    GLuint one = t[0].fbo;
    if (way == J_TEXTURE)
        for (int i = 0; i < 12; i++) {
            struct target *now = &t[i % 3], *before = &t[(i + 2) % 3];
            const color c = {(i + 1) / 255.f, (30 - i) / 255.f, .5f, 1};
            glBindFramebuffer(GL_FRAMEBUFFER, one);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, now->tex, 0);
            slow_at(one, W, c, 128);
            put(now, 0, 0, W, H, c);
            if (!i) continue;
            glBindTexture(GL_TEXTURE_2D, before->tex);
            draw_rect(p, 16, 16, 48, 48, 0);
            for (int y = 16; y < 48; y++)
                for (int x = 16; x < 48; x++)
                    for (int k = 0; k < 3; k++) now->want[y][x][k] = before->want[y][x][k] + 1 / 255.f;
        }
    else if (way == J_DEPTH) {
        // Each of the two keeps its own depth.
        clear(&t[0], A, 1);
        glEnable(GL_DEPTH_TEST);
        slow_at(one, W, A, 128);
        rect(&t[0], 0, 0, 32, 64, -.5f, B);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth[1]);
        glClear(GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
        rect(&t[0], 0, 0, 64, 32, 0, C);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth[0]);
        flat(D, 0, 0, 64, 64, -.25f);
        put(&t[0], 32, 0, 64, 64, D);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth[1]);
        flat(A, 0, 0, 64, 64, .5f);
        put(&t[0], 0, 32, 64, 64, A);
        glDisable(GL_DEPTH_TEST);
    } else if (way == J_STORAGE) {
        GLuint color_buffer;
        glGenRenderbuffers(1, &color_buffer);
        glBindRenderbuffer(GL_RENDERBUFFER, color_buffer);
        glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
        glBindFramebuffer(GL_FRAMEBUFFER, one);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_RENDERBUFFER, color_buffer);
        for (int i = 0; i < 9; i++) {
            const float *c = palette[i % 4];
            slow_at(one, W, c, 128);
            glBindTexture(GL_TEXTURE_2D, t[i % 3].tex);
            glCopyTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 0, 0, W, H);
            put(&t[i % 3], 0, 0, W, H, c);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_RGBA8, W, H);
        }
    } else if (way == J_BUFFER) {
        clear(&t[0], A, 1);
        glEnable(GL_DEPTH_TEST);
        slow_at(one, W, A, 128);
        rect(&t[0], 0, 0, 32, 64, -.5f, B);
        flat(D, 0, 0, 64, 64, -.25f);
        put(&t[0], 32, 0, 64, 64, D);
        glDeleteRenderbuffers(1, &depth[0]);
        // Now there is no depth that could hide something.
        rect(&t[0], 0, 0, 64, 16, .5f, C);
        glDisable(GL_DEPTH_TEST);
    } else
        for (int i = 0; i < 3; i++) {
            slow(&t[i], palette[i], 256);
            glDeleteFramebuffers(1, &t[i].fbo);
        }
    no_error("drawing");
    for (int i = 0; i < (way == J_DEPTH || way == J_BUFFER ? 1 : 3); i++) check(&t[i], "changed attachments");
}

static void many_waits(int n) { // one pass samples what `n` others are still drawing
    static struct target from[32], t;
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t0;\nuniform highp sampler2D t1;\nuniform highp sampler2D t2;\nuniform highp sampler2D t3;\nout vec4 o;\n"
                                "void main() { ivec2 at = ivec2(gl_FragCoord.xy);\n"
                                "  o = vec4((texelFetch(t0, at, 0) + texelFetch(t1, at, 0) + texelFetch(t2, at, 0)\n"
                                "            + texelFetch(t3, at, 0)).rgb, 1.0); }\n");
    for (int i = 0; i < n; i++)
        if (!make(&from[i], RGBA8, 0)) return;
    if (!make(&t, RGBA8, 0)) return;
    glUseProgram(p);
    for (int i = 0; i < 4; i++) {
        char name[4];
        sprintf(name, "t%d", i);
        glUniform1i(glGetUniformLocation(p, name), i);
    }
    for (int frame = 0; frame < 6; frame++) {
        for (int i = 0; i < n; i++) {
            const color c = {(i + 1 + frame) / 255.f, (n - i) / 255.f, frame / 255.f, 1};
            clear(&from[i], D, -1);
            slow(&from[i], c, 60);
        }
        clear(&t, A, -1);
        for (int d = 0; d < n / 4; d++) {
            color sum = {0, 0, 0, 1};
            int x0 = d * W / (n / 4), x1 = (d + 1) * W / (n / 4);
            for (int i = 0; i < 4; i++) {
                glActiveTexture(GL_TEXTURE0 + i);
                glBindTexture(GL_TEXTURE_2D, from[4 * d + i].tex);
                for (int j = 0; j < 3; j++) sum[j] += from[4 * d + i].want[0][0][j];
            }
            draw_rect(p, x0, 0, x1, H, 0);
            put(&t, x0, 0, x1, H, sum);
        }
        glFlush();
        if (frame % 2) check(&t, "after passes that wait for many others");
    }
}

// Some frames of two passes, the second one samples the first.
static void some_frames(int frames, int rounds, int finish) {
    static struct target from, t;
    static GLuint p;
    if (!p) {
        p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                             "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0).bgra; }\n");
        if (!make(&from, RGBA8, 0) || !make(&t, RGBA8, depth_buffer())) return;
    }
    for (int n = 0; n < frames && !failures; n++) {
        const float *c = palette[n % 4];
        clear(&from, D, -1);
        slow(&from, c, rounds);
        clear(&t, A, 1);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, from.tex);
        draw_rect(p, 8, 8, W, H, 0);
        const color swapped = {c[2], c[1], c[0], c[3]};
        put(&t, 8, 8, W, H, swapped);
        if (finish) glFinish();
        else glFlush();
        no_error("a frame");
    }
    check(&t, "after the frames");
}

static void no_descriptors(int finish) { // the program has every file descriptor in use
    int used = 0;
    some_frames(4, 10, 0);
    while (open("/dev/null", O_RDONLY) >= 0) used++;
    if (used < 100) fail("only %d descriptors were free", used);
    some_frames(finish ? 60 : 300, 10, finish);
}

static void ignore(int signal) { (void)signal; }
static void interrupted(int microseconds) { // signals arrive all the time
    struct sigaction quiet = {0};
    struct itimerval often = {{0, microseconds}, {0, microseconds}}, never = {0};
    quiet.sa_handler = ignore; // no SA_RESTART
    alarm(0);
    sigaction(SIGALRM, &quiet, 0);
    setitimer(ITIMER_REAL, &often, 0);
    some_frames(300, 10, 0);
    some_frames(60, 200, 1);
    setitimer(ITIMER_REAL, &never, 0);
}

static void stopped(int seconds) { // the process stands still while it waits for the GPU
    static struct target t;
    enum { BIG = 1024 };
    GLuint big, fbo;
    glGenTextures(1, &big);
    glBindTexture(GL_TEXTURE_2D, big);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, BIG, BIG);
    fbo = framebuffer(big, 0);
    if (!make(&t, RGBA8, 0)) return;
    slow(&t, A, 1); // compiles the program
    pid_t self = getpid(), helper = fork();
    if (!helper) {
        for (int i = 0; i < 2; i++) {
            usleep(1500000);
            kill(self, SIGSTOP);
            sleep(seconds);
            kill(self, SIGCONT);
        }
        _exit(0);
    }
    for (int i = 0, status = 0; i < 400 && !waitpid(helper, &status, WNOHANG); i++) {
        slow_at(fbo, BIG, C, 64 * 4);
        glFinish(); // most of the time is spent here
        no_error("a long pass");
        if (failures) return;
    }
    clear(&t, A, -1);
    rect(&t, 10, 10, 40, 40, 0, B);
    check(&t, "after two stops");
}

// Two contexts take turns on one thread. The first one samples what the GPU
// is still drawing for the second one when that leaves.
static void turns(int how) { // 0: one after the other, 1: with no context in between, 2: the second one is destroyed, 3: nobody looks before the end
    static const EGLint want[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    static const float corners[] = {-1, -1, 3, -1, -1, 3};
    static struct target from, t;
    EGLDisplay d = eglGetCurrentDisplay();
    EGLContext first = eglGetCurrentContext(), second = EGL_NO_CONTEXT;
    if (!make(&from, RGBA8, 0) || !make(&t, RGBA8, 0)) return;
    GLuint show = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                   "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
    GLuint busy = program("#version 300 es\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n",
                          "#version 300 es\nprecision highp float;\nuniform vec4 color;\nout vec4 o;\n"
                          "void main() { float s = color.r; for (int i = 0; i < 64; i++) s = fract(s * 1.7 + 0.1);\n"
                          "  o = color + vec4(s > 2.0 ? 1.0 : 0.0); }\n");
    clear(&t, D, -1);
    glFinish();
    for (int n = 0; n < (how == 3 ? 64 : 40) && !failures; n++) {
        const color c = {n / 64.f, 1 - n / 64.f, (n & 7) / 7.f, 1};
        if (!second) {
            second = eglCreateContext(d, EGL_NO_CONFIG_KHR, first, want);
            if (!second) fail("no shared context, EGL error 0x%x", eglGetError());
            if (!eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, second)) fail("eglMakeCurrent gives 0x%x", eglGetError());
            GLuint vao, b;
            framebuffer(from.tex, 0);
            glGenVertexArrays(1, &vao);
            glBindVertexArray(vao);
            glGenBuffers(1, &b);
            glBindBuffer(GL_ARRAY_BUFFER, b);
            glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
            glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
            glEnableVertexAttribArray(0);
            glViewport(0, 0, W, H);
            glUseProgram(busy);
        } else if (!eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, second)) fail("eglMakeCurrent gives 0x%x", eglGetError());
        glUniform4fv(glGetUniformLocation(busy, "color"), 1, c);
        if (how == 3) { // much to prepare, little to draw
            glEnable(GL_SCISSOR_TEST);
            glScissor(0, 0, 4, 4);
            for (int i = 0; i < 300; i++) glDrawArrays(GL_TRIANGLES, 0, 3);
            glDisable(GL_SCISSOR_TEST);
        }
        for (int i = 0; i < 30; i++) glDrawArrays(GL_TRIANGLES, 0, 3);
        GLsync drawn = glFenceSync(GL_SYNC_GPU_COMMANDS_COMPLETE, 0);
        no_error("the second context");
        if (how == 1 && !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT)) fail("releasing the context gives 0x%x", eglGetError());
        if (!eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, first)) fail("eglMakeCurrent gives 0x%x", eglGetError());
        if (how == 2) eglDestroyContext(d, second), second = EGL_NO_CONTEXT;
        glWaitSync(drawn, 0, GL_TIMEOUT_IGNORED);
        glBindTexture(GL_TEXTURE_2D, from.tex);
        if (how == 3) {
            int x = n % 8 * 8, y = n / 8 * 8;
            glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
            draw_rect(show, x, y, x + 8, y + 8, 0);
            put(&t, x, y, x + 8, y + 8, c);
        } else {
            clear(&t, D, -1);
            draw_rect(show, 0, 0, W, H, 0);
            put(&t, 0, 0, W, H, c);
            check(&t, "what the other context drew");
        }
        glDeleteSync(drawn);
    }
    check(&t, "what the other context drew in all rounds");
}

struct sharing {
    EGLDisplay d;
    EGLContext c;
    GLuint tex;
    volatile int stop;
};
static void *second_context(void *arg) {
    struct sharing *s = arg;
    if (!eglMakeCurrent(s->d, EGL_NO_SURFACE, EGL_NO_SURFACE, s->c)) return "eglMakeCurrent";
    struct target t = {.f = &formats[RGBA8], .tex = s->tex};
    t.fbo = framebuffer(s->tex, 0);
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n", PLAIN_FS);
    static const float corners[] = {-1, -1, 3, -1, -1, 3};
    GLuint vao, b;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    glEnableVertexAttribArray(0);
    glUseProgram(p);
    for (int n = 0; !s->stop; n++) {
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glUniform4fv(glGetUniformLocation(p, "color"), 1, n % 2 ? A : B);
        glDrawArrays(GL_TRIANGLES, 0, 3);
        glFlush();
        GLenum e = glGetError();
        if (e) return e == GL_CONTEXT_LOST ? "context lost" : "GL error";
    }
    glFinish();
    eglMakeCurrent(s->d, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    return 0;
}
static void shared_texture(int finish) { // another context draws into the texture that this one samples
    static const EGLint want[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    struct sharing s = {.d = eglGetCurrentDisplay()};
    static struct target from, t;
    pthread_t other;
    void *result;
    if (!make(&from, RGBA8, 0) || !make(&t, RGBA8, 0)) return;
    clear(&from, A, -1);
    glFinish();
    s.tex = from.tex;
    s.c = eglCreateContext(s.d, EGL_NO_CONFIG_KHR, eglGetCurrentContext(), want);
    if (!s.c) {
        skip("no shared context");
        return;
    }
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nout vec4 o;\n"
                                "void main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), 0); }\n");
    pthread_create(&other, 0, second_context, &s);
    for (int n = 0; n < 400 && !failures; n++) {
        clear(&t, D, -1);
        glBindTexture(GL_TEXTURE_2D, from.tex);
        draw_rect(p, 0, 0, W, H, 0);
        flat(palette[n % 4], 0, 0, 8, 8, 0);
        if (finish) glFinish();
        else glFlush();
        if (n % 8 == 7) { // no pass may be missing
            unsigned char got[4];
            glReadPixels(4, 4, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, got);
            if (abs(got[0] - (int)lroundf(palette[n % 4][0] * 255)) > 1) fail("the pass of frame %d is missing", n);
        }
        no_error("sampling the shared texture");
    }
    s.stop = 1;
    pthread_join(other, &result);
    if (result) fail("the second context: %s", (char *)result);
    // What was sampled is up to the driver. The context has to work on.
    clear(&t, C, -1);
    rect(&t, 10, 10, 40, 40, 0, B);
    check(&t, "after sharing a texture");
}

// Squares behind and in front of a wall. Each is a grid with many triangles.
static void visible(int how) { // 1: asks for the results all the time, 2: more triangles than one pass once had, 4: in the window
    enum { SQUARES = 8 };
    int cells = how & 2 ? 260 : 12, count = cells * cells * 6;
    static struct target t;
    GLuint p = program(RECT_VS, PLAIN_FS), vao, b, q[SQUARES + 1];
    if (!(how & 4 ? window(&t) : make(&t, RGBA8, depth_buffer()))) return;
    float (*v)[2] = malloc(count * sizeof *v);
    for (int i = 0; i < count; i++) {
        static const int corners[6][2] = {{0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1}};
        v[i][0] = (i / 6 % cells + corners[i % 6][0]) / (float)cells;
        v[i][1] = (i / 6 / cells + corners[i % 6][1]) / (float)cells;
    }
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &b);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, count * sizeof *v, v, GL_STATIC_DRAW);
    free(v);
    glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    glEnableVertexAttribArray(0);
    glGenQueries(SQUARES + 1, q);
    glEnable(GL_DEPTH_TEST);
    for (int frame = 0; frame < 3 && !failures; frame++) {
        clear(&t, D, 1);
        rect(&t, 0, 0, W, H / 2, 0, A);
        glUseProgram(p);
        glBindVertexArray(vao);
        for (int i = 0; i < SQUARES; i++) {
            // Every second one is behind the wall, the last two behind the edge.
            float z = i % 2 ? 0.5f : -0.5f;
            int y = i < SQUARES - 2 ? 8 : 26;
            glUniform4f(glGetUniformLocation(p, "rect"), i * 16.f / W - 1, y * 2.f / H - 1, (i * 8 + 6) * 2.f / W - 1, (y + 12) * 2.f / H - 1);
            glUniform1f(glGetUniformLocation(p, "z"), z);
            glUniform4fv(glGetUniformLocation(p, "color"), 1, palette[1 + i % 2]);
            glBeginQuery(GL_ANY_SAMPLES_PASSED, q[i]);
            glDrawArrays(GL_TRIANGLES, 0, count);
            glEndQuery(GL_ANY_SAMPLES_PASSED);
            put(&t, i * 8, i % 2 && y < H / 2 ? H / 2 : y, i * 8 + 6, y + 12 < H / 2 && i % 2 ? H / 2 : y + 12, palette[1 + i % 2]);
        }
        glBeginQuery(GL_ANY_SAMPLES_PASSED, q[SQUARES]);
        glEndQuery(GL_ANY_SAMPLES_PASSED);
        for (int i = 0; i <= SQUARES; i++) {
            GLuint ready = !(how & 1), passed = 7;
            for (int n = 0; !ready && n < 5000; n++) {
                glGetQueryObjectuiv(q[i], GL_QUERY_RESULT_AVAILABLE, &ready);
                if (!ready) usleep(1000);
            }
            if (!ready) fail("the result of query %d never comes", i);
            glGetQueryObjectuiv(q[i], GL_QUERY_RESULT, &passed);
            unsigned want = i < SQUARES && (i % 2 == 0 || i >= SQUARES - 2);
            if (passed != want) fail("frame %d: query %d says %u instead of %u, error 0x%x", frame, i, passed, want, glGetError());
        }
        no_error("the queries");
    }
    glDisable(GL_DEPTH_TEST);
    if (how & 4) check_window(&t, 0, "after draws with queries");
    else check(&t, "after draws with queries");
}

// --------------------------------------------------- uniforms of all kinds

// Each shader compares its uniforms with numbers that it has itself.
enum { K_STRUCTS, K_BLOCKS, K_NAMES, K_BOOLS, K_SAMPLERS, KINDS };
static const char *const kinds[] = {"structs", "blocks", "names", "bools", "samplers"};

// The words of the block count up in steps of a half.
#define SCENE \
    "struct Light { vec4 color; vec3 at; float reach; };\n" \
    "struct Group { mat3 turn; Light lights[2]; ivec2 ids; bool on; };\n" \
    "layout(std140) uniform Scene { float before; Group groups[2]; mat4 last; };\n"

static void uniforms(int kind) {
    static struct target t, two[2];
    static const char *const bodies[KINDS] = {
        SCENE
        "uniform int pick;\nflat in int seen;\nvoid main() {\n"
        "  Group g = groups[pick];\n  int k = 1 - pick;\n  float b = float(4 + 32 * pick), l = b + 12.0 + float(8 * k);\n"
        "  bool ok = seen == 1 && before == 0.0 && g.on == (pick == 1) && g.ids == ivec2(32, 33) + 32 * pick;\n"
        "  for (int c = 0; c < 3; c++) for (int r = 0; r < 3; r++) ok = ok && groups[pick].turn[c][r] == (b + float(4 * c + r)) * 0.5;\n"
        "  ok = ok && g.lights[k].color == (vec4(0, 1, 2, 3) + l) * 0.5;\n"
        "  ok = ok && groups[pick].lights[k].at == (vec3(4, 5, 6) + l) * 0.5 && g.lights[k].reach == (l + 7.0) * 0.5;\n"
        "  ok = ok && last[2] == (vec4(76, 77, 78, 79)) * 0.5;\n",
        "uniform int pick;\nuniform Paint { vec4 c[2]; } paints[3];\nvoid main() {\n"
        "  bool ok = true;\n  float n = float(4 * pick);\n  vec4 v = vec4(0, 1, 2, 3);\n"
        "  ok = ok && paints[0].c[pick] == v + n;\n  ok = ok && paints[1].c[pick] == v + n + 64.0;\n  ok = ok && paints[2].c[pick] == v + n + 128.0;\n",
        "struct Light { vec4 color; vec2 at; float reach; };\nuniform Light lights[2];\nuniform mat4 turns[2];\nuniform vec4 list[3];\nuniform int pick;\nvoid main() {\n"
        "  Light l = lights[pick];\n  float n = float(pick);\n"
        "  bool ok = l.color == vec4(n + 1.0) && l.at == vec2(n + 2.0, n + 3.0) && lights[pick].reach == n + 4.0;\n"
        "  for (int c = 0; c < 4; c++) for (int r = 0; r < 4; r++) ok = ok && turns[pick][c][r] == float(16 * pick + 4 * c + r);\n"
        "  ok = ok && list[pick + 1] == vec4(4, 5, 6, 7) + 4.0 * n;\n",
        "uniform int pick;\nuniform bool one, other;\nuniform bvec2 both;\nvoid main() {\n"
        "  bool ok = one == (pick == 1) && other != one && both == bvec2(one, true);\n",
        "uniform int pick;\nstruct Paint { sampler2D map; float dim; };\nuniform Paint paint;\nuniform sampler2D maps[2];\n"
        "vec4 at(sampler2D s, float x) { return texture(s, vec2(x)); }\nvoid main() {\n"
        "  vec4 a = at(maps[0], 0.5), b = at(maps[1], 0.25), c = at(paint.map, 0.75) * paint.dim;\n"
        "  bool ok = distance(a, vec4(0.2, 0.6, 0.4, 1.0)) < 0.01 && distance(b, vec4(0.8, 0.2, 0.6, 1.0)) < 0.01;\n"
        "  ok = ok && distance(c, 0.5 * (pick == 1 ? b : a)) < 0.01;\n",
    };
    static const char block_vs[] = "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n" SCENE
        "flat out int seen;\nvoid main() {\n"
        "  seen = groups[1].lights[0].reach == 27.5 && last[3].w == 41.5 ? 1 : 0;\n"
        "  gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n";
    char fs[2000];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nprecision highp int;\nout vec4 o;\n%s"
             "  o = ok ? vec4(0.2, 0.6, 0.4, 1.0) : vec4(1.0, 0.0, 0.0, 1.0);\n}\n", bodies[kind]);
    GLuint p = program(kind == K_STRUCTS ? block_vs : RECT_VS, fs), b;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glUseProgram(p);
    if (kind == K_STRUCTS || kind == K_BLOCKS) {
        float words[640];
        glGenBuffers(1, &b);
        glBindBuffer(GL_UNIFORM_BUFFER, b);
        for (int i = 0; i < 640; i++) words[i] = kind == K_BLOCKS ? i : i * .5f;
        for (int g = 0; g < 2 && kind == K_STRUCTS; g++) {
            int numbers[3] = {32 + 32 * g, 33 + 32 * g, g};
            memcpy(words + 32 + 32 * g, numbers, sizeof numbers);
        }
        glBufferData(GL_UNIFORM_BUFFER, sizeof words, words, GL_STATIC_DRAW);
        if (kind == K_STRUCTS) glBindBufferBase(GL_UNIFORM_BUFFER, 3, b), glUniformBlockBinding(p, glGetUniformBlockIndex(p, "Scene"), 3);
        for (int i = 0; i < 3 && kind == K_BLOCKS; i++) {
            char name[20];
            snprintf(name, sizeof name, "Paint[%d]", i);
            glUniformBlockBinding(p, glGetUniformBlockIndex(p, name), 5 - i);
            glBindBufferRange(GL_UNIFORM_BUFFER, 5 - i, b, 256 * i, 32);
        }
    }
    if (kind == K_NAMES) {
        float turns[2][16], list[2][4];
        for (int i = 0; i < 32; i++) turns[i / 16][i % 16] = i;
        for (int i = 0; i < 8; i++) list[i / 4][i % 4] = 4 + i;
        for (int i = 0; i < 2; i++) {
            char name[30];
            snprintf(name, sizeof name, "lights[%d].color", i);
            glUniform4f(glGetUniformLocation(p, name), i + 1, i + 1, i + 1, i + 1);
            snprintf(name, sizeof name, "lights[%d].at", i);
            glUniform2f(glGetUniformLocation(p, name), i + 2, i + 3);
            snprintf(name, sizeof name, "lights[%d].reach", i);
            glUniform1f(glGetUniformLocation(p, name), i + 4);
        }
        glUniformMatrix4fv(glGetUniformLocation(p, "turns"), 2, 0, turns[0]);
        glUniform4fv(glGetUniformLocation(p, "list[1]"), 2, list[0]);
    }
    if (kind == K_SAMPLERS) {
        for (int i = 0; i < 2; i++) {
            if (!make(&two[i], RGBA8, 0)) return;
            clear(&two[i], i ? B : A, -1);
            glActiveTexture(GL_TEXTURE0 + 3 + i);
            glBindTexture(GL_TEXTURE_2D, two[i].tex);
            glActiveTexture(GL_TEXTURE0);
        }
        glUniform1i(glGetUniformLocation(p, "maps[0]"), 3);
        glUniform1i(glGetUniformLocation(p, "maps[1]"), 4);
        glUniform1f(glGetUniformLocation(p, "paint.dim"), .5f);
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
    }
    for (int pick = 0; pick < 2; pick++) {
        glUniform1i(glGetUniformLocation(p, "pick"), pick);
        // Every function for numbers can set these.
        if (pick) glUniform1f(glGetUniformLocation(p, "one"), .25f), glUniform1i(glGetUniformLocation(p, "other"), 0);
        else glUniform1i(glGetUniformLocation(p, "one"), 0), glUniform1ui(glGetUniformLocation(p, "other"), 7);
        glUniform2f(glGetUniformLocation(p, "both"), pick, 3);
        glUniform1i(glGetUniformLocation(p, "paint.map"), 3 + pick);
        draw_rect(p, 8 + 24 * pick, 8, 32 + 24 * pick, 56, 0);
        put(&t, 8 + 24 * pick, 8, 32 + 24 * pick, 56, A);
    }
    no_error("setting the uniforms");
    check(&t, "from the uniforms");
}

// Programs bind buffers that are shorter than their block, or none, if the shader needs no more.
static void short_block(int how) { // a buffer, a range, none; the same in a dispatch
    static struct target t;
    enum { BYTES = 36 }; // of 112
    static const char BLOCK[] = "layout(std140) uniform Paint { vec4 first[2]; float scale; mat4 rest; };\nuniform int more, which;\nuniform vec4 own;\n"
                                "vec4 paint() {\n  vec4 c = own;\n  if (more > 0) c += first[which] * scale;\n  if (more > 1) c += rest[which] + rest[3];\n  return c;\n}\n";
    static const float own[4] = {.2f, .2f, 0, 1};
    float words[128];
    int dispatch = how / 3, range = how % 3 == 1, none = how % 3 == 2;
    for (int i = 0; i < 128; i++) words[i] = 7;
    memcpy(words + (range ? 64 : 0), (float[]){.1f, .2f, .3f, 0, .3f, .1f, .2f, 0, 2}, BYTES);
    char source[900];
    GLuint p, b, out;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    if (dispatch) {
        snprintf(source, sizeof source, "#version 310 es\nprecision highp float;\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) buffer Out { vec4 o; };\n%svoid main() { o = paint(); }\n", BLOCK);
        p = stage_program(GL_COMPUTE_SHADER, source);
        glGenBuffers(1, &out);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, out);
        glBufferData(GL_SHADER_STORAGE_BUFFER, 16, 0, GL_DYNAMIC_COPY);
    } else {
        snprintf(source, sizeof source, "#version 300 es\nprecision highp float;\nout vec4 o;\n%svoid main() { o = paint(); }\n", BLOCK);
        p = program(RECT_VS, source);
    }
    glGenBuffers(1, &b);
    glBindBuffer(GL_UNIFORM_BUFFER, b);
    glBufferData(GL_UNIFORM_BUFFER, range ? (GLsizeiptr)sizeof words : BYTES, words, GL_STATIC_DRAW);
    if (range) glBindBufferRange(GL_UNIFORM_BUFFER, 3, b, 256, BYTES);
    else glBindBufferBase(GL_UNIFORM_BUFFER, 3, none ? 0 : b);
    glUseProgram(p);
    glUniformBlockBinding(p, glGetUniformBlockIndex(p, "Paint"), 3);
    glUniform4fv(glGetUniformLocation(p, "own"), 1, own);
    glUniform1i(glGetUniformLocation(p, "more"), !none);
    for (int i = 0; i < 2; i++) {
        const float *first = words + (range ? 64 : 0) + 4 * i;
        color want;
        for (int k = 0; k < 4; k++) want[k] = own[k] + (none ? 0 : first[k] * 2);
        glUniform1i(glGetUniformLocation(p, "which"), i);
        if (!dispatch) {
            draw_rect(p, 32 * i, 8, 32 * i + 32, 40, 0);
            put(&t, 32 * i, 8, 32 * i + 32, 40, want);
            continue;
        }
        glDispatchCompute(1, 1, 1);
        glMemoryBarrier(GL_ALL_BARRIER_BITS);
        const float *got = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, 16, GL_MAP_READ_BIT);
        for (int k = 0; got && k < 4; k++)
            if (fabsf(got[k] - want[k]) > 1e-4f) fail("number %d is %g instead of %g", 4 * i + k, got[k], want[k]);
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    }
    no_error("a block that is not all there");
    check(&t, "a block that is not all there");
}

// ------------------------------------------- integers between the stages

// Each vertex is a pixel and has a word of its own. As a float, many of them
// would be no number, which a conversion changes.
enum { W_UINT, W_IVEC3, W_BESIDE, W_MOST, W_KINDS };
static const char *const word_kinds[] = {"uint", "ivec3", "beside-smooth", "most"};
#define WORDS "uint word(uint n) { return (n & 1u) << 31 | 0x7f800000u + (n >> 1) * 8191u; }\n"
static uint32_t word_of(uint32_t n) { return (n & 1) << 31 | (0x7f800000 + (n >> 1) * 8191); }
static void flat_words(int kind) {
    static struct target t;
    static unsigned char got[H * W][4];
    static const char *const outputs[W_KINDS] = {
        "%s uint a;\n",
        "%s ivec3 a;\n",
        "%s uvec2 a;\n#ifdef VERTEX\nout vec4 b;\n#else\nin vec4 b;\n#endif\n",
        "%s uvec4 a[16];\n",
    }, *const writes[W_KINDS] = {
        "a = w;",
        "a = ivec3(w, ~w, w * 3u);",
        "a = uvec2(w, ~w); b = vec4(0.5);",
        "for (uint i = 0u; i < 16u; i++) a[i] = uvec4(w, ~w, w ^ i, w + i);",
    }, *const reads[W_KINDS] = {
        "r = a;",
        "r = uint(a.x); if (a.y != ~a.x || a.z != a.x * 3) r = 0u;",
        "r = a.x; if (a.y != ~a.x || distance(b, vec4(0.5)) > 0.01) r = 0u;",
        "r = a[15].x; for (uint i = 0u; i < 16u; i++) if (a[i] != uvec4(r, ~r, r ^ i, r + i)) r = i;",
    };
    char between[2][300], vs[1200], fs[1200];
    snprintf(between[0], sizeof *between, outputs[kind], "flat out");
    snprintf(between[1], sizeof *between, outputs[kind], "flat in");
    snprintf(vs, sizeof vs, "#version 300 es\n#define VERTEX\n%s" WORDS "void main() { uint n = uint(gl_VertexID), w = word(n); %s\n"
             "  gl_PointSize = 1.0; gl_Position = vec4((vec2(n & 63u, n >> 6) + 0.5) / 32.0 - 1.0, 0.0, 1.0); }\n", between[0], writes[kind]);
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nprecision highp int;\n%sout vec4 o;\nvoid main() { uint r; %s\n"
             "  o = vec4(r & 255u, r >> 8 & 255u, r >> 16 & 255u, r >> 24) / 255.0; }\n", between[1], reads[kind]);
    GLuint p = program(vs, fs);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glUseProgram(p);
    glDisableVertexAttribArray(0);
    glDrawArrays(GL_POINTS, 0, W * H);
    glEnableVertexAttribArray(0);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    no_error("drawing the points");
    int wrong = 0;
    for (uint32_t n = 0; n < W * H; n++) {
        uint32_t found = 0, right = word_of(n);
        for (int i = 0; i < 4; i++) found |= (uint32_t)got[n][i] << 8 * i;
        if (found != right && !wrong++) fail("pixel %u got %#x instead of %#x", n, found, right);
    }
}

// Varyings of the medium precision beside others. All numbers fit in 16 bits,
// but for the position in a texture that is too wide for that.
enum { HALF_ONE, HALF_TWO, HALF_THREE, HALF_FOUR, HALF_MOST, HALF_SHARED, HALF_SCALARS, HALF_PLACE, HALF_KINDS };
static const char *const coarse_kinds[] = {"one", "two", "three", "four", "most", "shared", "scalars", "place"};
static void coarse(int which) {
    static struct target t;
    static unsigned char got[H * W][4];
    int kind = which / 3, how = which % 3;
    static const struct { const char *names, *write, *read; } k[HALF_KINDS] = {
        {"mediump float a; highp vec4 b;", "a = one(0); b = four(1);", "off(a, one(0)) + off(b, four(1))"},
        {"mediump vec2 a; highp vec3 b;", "a = four(0).xy; b = four(2).xyz;", "off(a, four(0).xy) + off(b, four(2).xyz)"},
        {"mediump vec3 a; highp vec4 b;", "a = four(0).xyz; b = four(3);", "off(a, four(0).xyz) + off(b, four(3))"},
        {"mediump vec4 a; highp vec2 b;", "a = four(0); b = four(4).xy;", "off(a, four(0)) + off(b, four(4).xy)"},
        {"mediump vec3 a[8]; highp vec4 b[8];", "for (int i = 0; i < 8; i++) { a[i] = four(i).xyz; b[i] = four(i + 8); }",
         "sum(8, off(a[i], four(i).xyz) + off(b[i], four(i + 8)))"},
        {"mediump float a[16]; highp vec3 b[16];", "for (int i = 0; i < 16; i++) { a[i] = one(i); b[i] = four(i + 16).xyz; }",
         "sum(16, off(a[i], one(i)) + off(b[i], four(i + 16).xyz))"},
        {"mediump float a[16], b[16]; highp float c[16], d[16];", "for (int i = 0; i < 16; i++) { vec4 v = four(i); a[i] = v.x; b[i] = v.y; c[i] = v.z; d[i] = v.w; }",
         "sum(16, off(vec4(a[i], b[i], c[i], d[i]), four(i)))"},
        {"mediump vec2 a;", "a = (vec2(n & 2047, n >> 11) + 0.5) / vec2(2048.0, 2.0);",
         "off(texture(wide, a).xy, vec2(n & 255, n >> 8) / 255.0)"},
    };
    char vs[1500], fs[1500], names[2][200];
    for (int stage = 0; stage < 2; stage++) { // a qualifier in front of each one
        char *to = names[stage];
        const char *between = stage ? "in " : "out ", *second = strstr(k[kind].names, " highp");
        size_t first = second ? (size_t)(second - k[kind].names) : strlen(k[kind].names);
        snprintf(to, sizeof *names, "%s%.*s%s%s\n", between, (int)first, k[kind].names, second ? between : "", second ? second : "");
    }
#define NUMBERS "#define one(i) (float((n * ((i) + 3)) & 1023) * 0.25)\n#define four(i) vec4(one(i), one((i) + 5), one((i) + 9), one((i) + 20))\n"
    snprintf(vs, sizeof vs, "#version 300 es\n%s" NUMBERS "void main() { int n = gl_VertexID + gl_InstanceID * 64; %s\n"
             "  gl_PointSize = 1.0; gl_Position = vec4((vec2(n & 63, n >> 6) + 0.5) / 32.0 - 1.0, 0.0, 1.0); }\n", names[0], k[kind].write);
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform sampler2D wide;\nout vec4 o;\n%s" NUMBERS
             "#define off(a, b) distance(a, b)\n#define sum(count, value) 0.0; for (int i = 0; i < count; i++) wrong += value\n"
             "void main() { int n = int(gl_FragCoord.x) + int(gl_FragCoord.y) * 64; float wrong = %s;\n"
             "  o = vec4(wrong > 0.003, wrong <= 0.003, 0.0, 1.0); }\n", names[1], k[kind].read);
#undef NUMBERS
    GLuint p = program(vs, fs), wide = 0;
    if (!make(&t, RGBA8, 0)) return;
    if (kind == HALF_PLACE) {
        static unsigned char texels[2][2048][4];
        for (int i = 0; i < 4096; i++) memcpy(texels[i >> 11][i & 2047], (unsigned char[]){(unsigned char)i, (unsigned char)(i >> 8), 0, 255}, 4);
        glGenTextures(1, &wide);
        glBindTexture(GL_TEXTURE_2D, wide);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2048, 2, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    clear(&t, D, -1);
    glUseProgram(p);
    glDisableVertexAttribArray(0);
    if (how == 1) {
        glDrawArraysInstanced(GL_POINTS, 0, 64, W * H / 64);
    } else if (how == 2) {
        static uint16_t indices[W * H];
        for (int i = 0; i < W * H; i++) indices[i] = (uint16_t)(W * H - 1 - i);
        GLuint buffer;
        glGenBuffers(1, &buffer);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, buffer);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof indices, indices, GL_STATIC_DRAW);
        glDrawElements(GL_POINTS, W * H, GL_UNSIGNED_SHORT, 0);
        glDeleteBuffers(1, &buffer);
    } else {
        glDrawArrays(GL_POINTS, 0, W * H);
    }
    glEnableVertexAttribArray(0);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    if (wide) glDeleteTextures(1, &wide);
    no_error("drawing the points");
    int wrong = 0;
    for (int n = 0; n < W * H; n++)
        if (memcmp(got[n], (unsigned char[]){0, 255, 0, 255}, 4) && !wrong++)
            fail("the varyings of vertex %d arrived as %d %d %d %d", n, got[n][0], got[n][1], got[n][2], got[n][3]);
}

// ---------------------------------- functions for the bits of numbers

// Each pixel has operands of its own. The shaders make them in the same way.
#define OPERANDS \
    "uint operand(uint n, uint by) { uint v = (n + 1u) * by >> (n & 31u); return (n & 32u) != 0u ? ~v : v; }\n" \
    "uint result(uint n) {\n" \
    "  uint a = operand(n, 0x9E3779B1u), b = operand(n * 7u + 3u, 0x85EBCA77u), c, d, r = 0u;\n" \
    "  int at = int(n % 33u), count = int(n / 33u % uint(33 - at)), e = int(b % 255u) - 126, i, j;\n" \
    "  uint exponent = 64u + b % 127u; float x = uintBitsToFloat((a & 0x807fffffu) | exponent << 23), y;\n"
static uint32_t operand(uint32_t n, uint32_t by) {
    uint32_t v = (n + 1) * by >> (n & 31);
    return n & 32 ? ~v : v;
}
static int highest(uint32_t v) { return v ? 31 - __builtin_clz(v) : -1; }
struct operands { uint32_t a, b; int at, count, e, exponent; float x; };
static uint32_t of_reverse(struct operands o) {
    uint32_t r = 0;
    for (int i = 0; i < 32; i++) r |= (o.a >> i & 1) << (31 - i);
    return r;
}
static uint32_t of_count(struct operands o) { return __builtin_popcount(o.a); }
static uint32_t of_lowest(struct operands o) { return o.a & o.b ? __builtin_ctz(o.a & o.b) : -1; }
static uint32_t of_highest(struct operands o) { return highest(o.a); }
static uint32_t of_highest_signed(struct operands o) { return highest(o.a >> 31 ? ~o.a : o.a); }
static uint32_t low_bits(int count) { return (1ull << count) - 1; }
static uint32_t of_extract(struct operands o) { return (uint64_t)o.a >> o.at & low_bits(o.count); }
static uint32_t of_extract_signed(struct operands o) {
    uint32_t v = of_extract(o);
    return o.count && v >> (o.count - 1) ? v | ~low_bits(o.count) : v;
}
static uint32_t of_insert(struct operands o) {
    uint32_t mask = (uint64_t)low_bits(o.count) << o.at;
    return (o.a & ~mask) | ((uint64_t)o.b << o.at & mask);
}
static uint32_t of_carry(struct operands o) { return (o.a + o.b) ^ (o.a + o.b < o.a) * 0x5555u; }
static uint32_t of_borrow(struct operands o) { return (o.a - o.b) ^ (o.a < o.b) * 0x5555u; }
static uint32_t of_product(struct operands o) {
    uint64_t v = (uint64_t)o.a * o.b;
    return (v >> 32) ^ (uint32_t)v * 3;
}
static uint32_t of_product_signed(struct operands o) {
    uint64_t v = (int64_t)(int32_t)o.a * (int32_t)o.b;
    return (v >> 32) ^ (uint32_t)v * 3;
}
static uint32_t of_parts(struct operands o) {
    int e;
    float m = frexpf(o.x, &e);
    return bits_of(m) + e * 977u;
}
static uint32_t of_scale(struct operands o) {
    int e = o.exponent + o.e; // nothing says what becomes of results that are too large or small
    return e > 0 && e < 255 ? bits_of(ldexpf(o.x, o.e)) : 0;
}
static uint32_t of_unorm(struct operands o) { return o.a; }
static uint32_t of_snorm(struct operands o) { // both 0x80 and 0x81 stand for -1
    for (int i = 0; i < 32; i += 8) o.a += (o.a >> i & 255) == 128 ? 1u << i : 0;
    return o.a;
}
static const struct { const char *name, *code; uint32_t (*right)(struct operands); } bit_functions[] = {
    {"reverse", "r = bitfieldReverse(a);", of_reverse},
    {"count", "r = uint(bitCount(a));", of_count},
    {"lowest", "r = uint(findLSB(a & b));", of_lowest},
    {"highest", "r = uint(findMSB(a));", of_highest},
    {"highest-signed", "r = uint(findMSB(int(a)));", of_highest_signed},
    {"extract", "r = bitfieldExtract(a, at, count);", of_extract},
    {"extract-signed", "r = uint(bitfieldExtract(int(a), at, count));", of_extract_signed},
    {"insert", "r = bitfieldInsert(a, b, at, count);", of_insert},
    {"carry", "r = uaddCarry(a, b, c); r ^= c * 0x5555u;", of_carry},
    {"borrow", "r = usubBorrow(a, b, c); r ^= c * 0x5555u;", of_borrow},
    {"product", "umulExtended(a, b, c, d); r = c ^ d * 3u;", of_product},
    {"product-signed", "imulExtended(int(a), int(b), i, j); r = uint(i ^ j * 3);", of_product_signed},
    {"parts", "y = frexp(x, i); r = floatBitsToUint(y) + uint(i) * 977u;", of_parts},
    {"scale", "y = ldexp(x, e); i = int(exponent) + e; if (i > 0 && i < 255) r = floatBitsToUint(y);", of_scale},
    {"unorm", "r = packUnorm4x8(unpackUnorm4x8(a));", of_unorm},
    {"snorm", "r = packSnorm4x8(unpackSnorm4x8(a));", of_snorm},
};
#define BIT_FUNCTIONS ((int)(sizeof bit_functions / sizeof *bit_functions))
static void bit_function(int k) { // in the pixels of a square, or in the vertices of points
    static struct target t;
    static unsigned char got[H * W][4];
    int points = k >= BIT_FUNCTIONS;
    k %= BIT_FUNCTIONS;
    char body[1500], vs[2200], fs[2200];
    snprintf(body, sizeof body, "#version 310 es\nprecision highp float;\nprecision highp int;\n%s  %s\n  return r;\n}\n", OPERANDS, bit_functions[k].code);
    snprintf(vs, sizeof vs, "%sflat out uint r;\nvoid main() { uint n = uint(gl_VertexID); r = result(n); gl_PointSize = 1.0;\n"
             "  gl_Position = vec4((vec2(n & 63u, n >> 6) + 0.5) / 32.0 - 1.0, 0.0, 1.0); }\n", body);
    snprintf(fs, sizeof fs, "%s%s;\nout vec4 o;\nvoid main() { uvec2 at = uvec2(gl_FragCoord.xy); uint n = at.x + at.y * 64u;\n"
             "  %s o = vec4(r & 255u, r >> 8 & 255u, r >> 16 & 255u, r >> 24) / 255.0; }\n",
             body, points ? "flat in uint r" : "", points ? "" : "uint r = result(n);");
    char square[600];
    snprintf(square, sizeof square, "#version 310 es%s", strchr(RECT_VS, '\n'));
    GLuint p = program(points ? vs : square, fs);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    if (points) {
        glUseProgram(p);
        glDisableVertexAttribArray(0);
        glDrawArrays(GL_POINTS, 0, W * H);
        glEnableVertexAttribArray(0);
    } else draw_rect(p, 0, 0, W, H, 0);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, got);
    no_error("calling the function");
    int wrong = 0;
    for (uint32_t n = 0; n < W * H; n++) {
        struct operands o = {operand(n, 0x9E3779B1u), operand(n * 7 + 3, 0x85EBCA77u), n % 33, 0, 0, 0, 0};
        o.count = n / 33 % (33 - o.at);
        o.e = (int)(o.b % 255) - 126;
        o.exponent = 64 + o.b % 127;
        uint32_t x = (o.a & 0x807fffff) | (uint32_t)o.exponent << 23, right, found = 0;
        memcpy(&o.x, &x, 4);
        right = bit_functions[k].right(o);
        for (int i = 0; i < 4; i++) found |= (uint32_t)got[n][i] << 8 * i;
        if (found != right && !wrong++)
            fail("%s of %#x and %#x, %d bits at %d, 2^%d: %#x instead of %#x", bit_functions[k].name, o.a, o.b, o.count, o.at, o.e, found, right);
    }
}

// ------------------------------------------- vertices that go to a buffer

// The number k of the words that a vertex writes is a float or an integer, as
// the letter k of `words` says. Both are other ones for each vertex and instance.
static const struct capture {
    const char *name, *declarations, *body, *words, *names[4];
} captures[] = {
    {"floats", "out float a; out vec2 b; out vec3 c; out vec4 d;",
     "a = f(0); b = vec2(f(1), f(2)); c = vec3(f(3), f(4), f(5)); d = vec4(f(6), f(7), f(8), f(9));", "ffffffffff", {"a", "b", "c", "d"}},
    {"integers", "flat out int a; flat out uvec2 b; flat out ivec3 c; flat out uvec4 d;",
     "a = int(w(0)); b = uvec2(w(1), w(2)); c = ivec3(w(3), w(4), w(5)); d = uvec4(w(6), w(7), w(8), w(9));", "wwwwwwwwww", {"a", "b", "c", "d"}},
    {"order", "out float a; out vec2 b; out vec3 c;", "a = f(5); b = vec2(f(3), f(4)); c = vec3(f(0), f(1), f(2));", "ffffff", {"c", "b", "a"}},
    {"position", "out vec2 a;", "gl_Position = vec4(f(0), f(1), f(2), f(3)); gl_PointSize = f(4); a = vec2(f(5), f(6));", "fffffff", {"gl_Position", "gl_PointSize", "a"}},
    {"matrix", "out mat3 m; out vec2 r[3];",
     "for (int k = 0; k < 3; k++) { m[k] = vec3(f(3 * k), f(3 * k + 1), f(3 * k + 2)); r[k] = vec2(f(9 + 2 * k), f(10 + 2 * k)); }", "fffffffffffffff", {"m", "r"}},
    {"element", "out vec4 r[3]; out float s[4];",
     "for (int k = 0; k < 3; k++) r[k] = vec4(k == 1 ? f(0) : 0.0, f(1), f(2), f(3)); for (int k = 0; k < 4; k++) s[k] = f(k + 1);", "fffff", {"r[1]", "s[3]"}},
    {"structure", "struct S { vec4 a; vec2 b; }; out S s;", "s.a = vec4(f(0), f(1), f(2), f(3)); s.b = vec2(f(4), f(5));", "ffffff", {"s.a", "s.b"}},
    {"uniforms", "out vec4 a; uniform vec4 many[80]; layout(std140) uniform Numbers { vec4 block[64]; };",
     "a = many[n % 80] - block[n % 64] + vec4(f(0), f(1), f(2), f(3));", "ffff", {"a"}},
    {"texture", "out vec4 a; uniform sampler2D t;", "a = round(texelFetch(t, ivec2(n % 64, 3), 0) * 255.0) - float(n % 64) + vec4(f(0), f(1), f(2), f(3));", "ffff", {"a"}},
    {"attributes", "in vec4 p0; in vec4 p1; in uvec2 p2; in vec3 p3; in float p4; out vec4 a; flat out uvec2 b; out vec4 c;",
     "a = vec4(p0.x + f(0), p1.w * 255.0 + f(1), f(2), f(3)); b = p2 ^ uvec2(w(4), w(5)); c = vec4(p3 + vec3(f(6), f(7), f(8)), p4 + f(9));", "ffffwwffff", {"a", "b", "c"}},
    {"unread", "out vec4 seen; out vec4 a;", "seen = vec4(1.0); a = vec4(f(0), f(1), f(2), f(3));", "ffff", {"a"}},
    {"branches", "out vec4 a;", "a = vec4(0.0); for (int k = 0; k < 4; k++) { if (n % 3 == 1 && k == 2) { a[k] = f(2); continue; } a[k] = f(k); }", "ffff", {"a"}},
};
enum { CAPTURES = sizeof captures / sizeof *captures, CAP_FLOATS = 0, CAP_INTEGERS = 1, CAP_TEXTURE = 8, CAP_ATTRIBUTES = 9 };
enum { CAP_JOINT, CAP_APART, CAP_LINES, CAP_TRIANGLES, CAP_INSTANCES, CAP_FIRST, CAP_RANGE, CAP_FULL, CAP_PAUSED, CAP_TWICE, CAP_OBJECTS, CAP_VISIBLE, CAP_LARGE, CAP_ALONE, CAP_PIPELINE, CAP_WAYS };
static const char *const capture_ways[] = {"", "apart", "lines", "triangles", "instances", "first", "range", "full", "paused", "twice", "objects", "visible", "large", "alone", "pipeline"};
#define CAPTURE_NUMBERS "float f(int k) { return float(gl_VertexID * 16 + k + gl_InstanceID * 4096) + 0.25; }\n" \
    "uint w(int k) { return 0x7f800001u + uint(gl_VertexID * 16 + k + gl_InstanceID * 4096) * 8191u; }\n"
static uint32_t captured_word(char type, int vertex, int instance, int k) {
    uint32_t number = (uint32_t)(vertex * 16 + k + instance * 4096);
    float f = (float)number + 0.25f;
    if (type == 'w') return 0x7f800001 + number * 8191;
    memcpy(&number, &f, 4);
    return number;
}

static GLuint capture_program(const char *vs, const char *fs, const char *const *names, int count, GLenum mode) { // without `fs`, one for a pipeline
    GLuint p = glCreateProgram();
    const char *src[2] = {vs, fs};
    if (!fs) glProgramParameteri(p, GL_PROGRAM_SEPARABLE, 1);
    for (int i = 0; i < (fs ? 2 : 1); i++) {
        GLuint s = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        glShaderSource(s, 1, &src[i], 0);
        glCompileShader(s);
        GLint ok;
        glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        char log[200] = "";
        if (!ok) glGetShaderInfoLog(s, sizeof log, 0, log), fail("shader rejected: %s", log);
        glAttachShader(p, s);
    }
    for (int i = 0; i < 8; i++) glBindAttribLocation(p, i, (const char *[]){"p0", "p1", "p2", "p3", "p4", "p5", "p6", "p7"}[i]);
    glTransformFeedbackVaryings(p, count, names, mode);
    no_error("glTransformFeedbackVaryings");
    glLinkProgram(p);
    GLint ok;
    glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) fail("program does not link, GL error 0x%x", glGetError());
    return p;
}

enum { CAP_BUFFERS = 4, CAP_GUARD = 0x5a5a5a5a };
static void capture_buffer(GLuint buffer, size_t bytes) {
    uint32_t *fill = malloc(bytes);
    for (size_t i = 0; i < bytes / 4; i++) fill[i] = CAP_GUARD;
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, (GLsizeiptr)bytes, fill, GL_DYNAMIC_COPY);
    free(fill);
}

static void capture(int which) {
    static struct target t;
    int kind = which < CAPTURES ? which : which < CAPTURES + CAP_WAYS ? CAP_FLOATS : CAP_INTEGERS;
    int way = which < CAPTURES ? CAP_JOINT : (which - CAPTURES) % CAP_WAYS;
    const struct capture *c = &captures[kind];
    int names = 0, per[CAP_BUFFERS] = {0}, words = (int)strlen(c->words);
    while (names < 4 && c->names[names]) names++;
    char vs[2500];
    const char *fs = "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    int seen = strstr(c->declarations, " seen;") != 0, visible = way == CAP_VISIBLE || way == CAP_PIPELINE;
    int alone = way == CAP_ALONE || way == CAP_PIPELINE;
    if (seen) fs = "#version 300 es\nprecision highp float;\nin vec4 seen;\nout vec4 o;\nvoid main() { o = seen; }\n";
    snprintf(vs, sizeof vs, "#version 300 es\n%s\n" CAPTURE_NUMBERS "void main() { int n = gl_VertexID; gl_Position = %s; gl_PointSize = 1.0;\n%s }\n", c->declarations,
             visible ? "vec4((vec2(n & 63, n >> 6) + 0.5) / 32.0 - 1.0, 0.0, 1.0)" : "vec4(0.0)", c->body);
    GLuint p = capture_program(vs, alone ? 0 : fs, c->names, names, way == CAP_APART ? GL_SEPARATE_ATTRIBS : GL_INTERLEAVED_ATTRIBS), pipeline = 0;
    GLenum mode = way == CAP_LINES ? GL_LINES : way == CAP_TRIANGLES || way == CAP_FULL ? GL_TRIANGLES : GL_POINTS;
    int vertices = way == CAP_LARGE ? 200000 : visible ? W * H : 300, instances = way == CAP_INSTANCES ? 5 : 1, first = way == CAP_FIRST ? 77 : 0;
    int all = vertices * instances, buffers = way == CAP_APART ? names : 1, corners = mode == GL_LINES ? 2 : mode == GL_TRIANGLES ? 3 : 1;
    if (way == CAP_APART) for (int i = 0; i < names; i++) per[i] = i + 1; // floats and integers have a, b, c, d
    else per[0] = words;
    size_t before = way == CAP_RANGE ? 256 : 0, room[CAP_BUFFERS];
    // With `full`, there is room for some of the triangles only. ES without
    // geometry shaders does not draw then.
    int fit = way == CAP_FULL ? 100 : all, whole = way == CAP_FULL ? 0 : all;
    GLuint b[CAP_BUFFERS], query, objects[2] = {0, 0};
    glGenBuffers(CAP_BUFFERS, b);
    glGenQueries(1, &query);
    if (way == CAP_OBJECTS) glGenTransformFeedbacks(2, objects), glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, objects[0]);
    for (int i = 0; i < buffers; i++) {
        room[i] = (size_t)fit * per[i] * 4;
        capture_buffer(b[i], before + room[i] + 64);
        glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, i, b[i], (GLintptr)before, (GLsizeiptr)room[i]);
    }
    no_error("binding the buffers");
    glUseProgram(p);
    // Inputs that take part in the numbers without changing them.
    GLint many = glGetUniformLocation(p, "many");
    if (many >= 0) {
        float v[80][4];
        for (int i = 0; i < 80; i++) for (int k = 0; k < 4; k++) v[i][k] = 3;
        glUniform4fv(many, 80, v[0]);
        GLuint block;
        glGenBuffers(1, &block);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, block);
        glBufferData(GL_UNIFORM_BUFFER, 64 * 16, v, GL_STATIC_DRAW);
        glUniformBlockBinding(p, glGetUniformBlockIndex(p, "Numbers"), 0);
    }
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    if (kind == CAP_TEXTURE) {
        static unsigned char texels[64][64][4];
        for (int y = 0; y < 64; y++) for (int x = 0; x < 64; x++) memset(texels[y][x], x, 4);
        GLuint tex;
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    }
    glDisableVertexAttribArray(0);
    if (kind == CAP_ATTRIBUTES) {
        static struct { float a; unsigned char b[4]; unsigned short c[2]; float d[3]; } in[300]; // zeros
        GLuint buffer;
        glGenBuffers(1, &buffer);
        glBindBuffer(GL_ARRAY_BUFFER, buffer);
        glBufferData(GL_ARRAY_BUFFER, sizeof in, in, GL_STATIC_DRAW);
        for (int i = 0; i < 4; i++) glEnableVertexAttribArray(i);
        glVertexAttribPointer(0, 1, GL_FLOAT, 0, sizeof *in, 0);
        glVertexAttribPointer(1, 4, GL_UNSIGNED_BYTE, 1, sizeof *in, (void *)4);
        glVertexAttribIPointer(2, 2, GL_UNSIGNED_SHORT, sizeof *in, (void *)8);
        glVertexAttribPointer(3, 3, GL_FLOAT, 0, sizeof *in, (void *)12);
        glVertexAttrib4f(4, 0, 0, 0, 1);
    }
    if (way == CAP_PIPELINE) {
        glUseProgram(0);
        glGenProgramPipelines(1, &pipeline);
        glUseProgramStages(pipeline, GL_VERTEX_SHADER_BIT, p);
        glUseProgramStages(pipeline, GL_FRAGMENT_SHADER_BIT, glCreateShaderProgramv(GL_FRAGMENT_SHADER, 1, &fs));
        glBindProgramPipeline(pipeline);
    }
    if (!visible) glEnable(GL_RASTERIZER_DISCARD);
    glBeginQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN, query);
    glBeginTransformFeedback(mode);
    no_error("glBeginTransformFeedback");
    if (way == CAP_INSTANCES) {
        glDrawArraysInstanced(mode, first, vertices, instances);
    } else if (way == CAP_PAUSED) {
        glDrawArrays(mode, 0, 100);
        glPauseTransformFeedback();
        glDrawArrays(mode, 0, 50);
        glResumeTransformFeedback();
        glDrawArrays(mode, 100, 200);
    } else if (way == CAP_TWICE) {
        glDrawArrays(mode, 0, 100);
        glDrawArrays(mode, 100, 200);
    } else if (way == CAP_OBJECTS) { // another one in between, which has a buffer of its own
        glDrawArrays(mode, 0, 100);
        glPauseTransformFeedback();
        glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, objects[1]);
        capture_buffer(b[1], 100 * words * 4);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b[1]);
        glBeginTransformFeedback(mode);
        glDrawArrays(mode, 200, 100);
        glEndTransformFeedback();
        glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, objects[0]);
        glResumeTransformFeedback();
        glDrawArrays(mode, 100, 200);
    } else {
        glDrawArrays(mode, first, vertices);
    }
    if (way != CAP_FULL) no_error("drawing");
    else if (glGetError() != GL_INVALID_OPERATION) fail("no error for buffers without enough room");
    glEndTransformFeedback();
    glEndQuery(GL_TRANSFORM_FEEDBACK_PRIMITIVES_WRITTEN);
    if (!visible) glDisable(GL_RASTERIZER_DISCARD);
    no_error("glEndTransformFeedback");
    GLuint written = 0;
    glGetQueryObjectuiv(query, GL_QUERY_RESULT, &written);
    int counted = whole / corners + (way == CAP_OBJECTS ? 100 : 0);
    if ((int)written != counted) fail("%u primitives were counted instead of %d", written, counted);
    if (way == CAP_OBJECTS) glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
    for (int i = 0, k = 0; i < buffers && !failures; k += per[i++]) {
        size_t bytes = before + room[i] + 64;
        glBindBuffer(GL_COPY_READ_BUFFER, b[i]);
        const uint32_t *got = glMapBufferRange(GL_COPY_READ_BUFFER, 0, (GLsizeiptr)bytes, GL_MAP_READ_BIT);
        if (!got) { fail("no mapping, GL error 0x%x", glGetError()); break; }
        for (size_t j = 0; j < bytes / 4; j++) {
            long at = (long)j - (long)before / 4, vertex = at / per[i];
            int word = (int)(at % per[i]) + k;
            uint32_t want = at >= 0 && vertex < whole ? captured_word(c->words[word], (int)(vertex % vertices) + first, (int)(vertex / vertices), word) : CAP_GUARD;
            if (got[j] != want) { fail("buffer %d, vertex %ld, word %d is %#x instead of %#x", i, vertex, word, got[j], want); break; }
        }
        glUnmapBuffer(GL_COPY_READ_BUFFER);
    }
    if (visible) { // each vertex is a pixel as well
        for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) memcpy(t.want[y][x], (color){0, 1, 0, 1}, sizeof(color));
        check(&t, "from the points");
    }
}

// Points that move: what one draw writes is what the next one reads.
static void capture_chain(int drawn) {
    static struct target t;
    const char *fs = "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(0.0, 1.0, 0.0, 1.0); }\n";
    const char *const names[] = {"place", "speed"};
    GLuint move = capture_program("#version 300 es\nin vec2 p0; in vec2 p1; uniform float dt; out vec2 place; out vec2 speed;\n"
                                  "void main() { place = p0 + p1 * dt; speed = p1; gl_Position = vec4(0.0); }\n", fs, names, 2, GL_INTERLEAVED_ATTRIBS);
    GLuint show = capture_program("#version 300 es\nin vec2 p0; void main() { gl_PointSize = 1.0; gl_Position = vec4((p0 + 0.5) / 32.0 - 1.0, 0.0, 1.0); }\n", fs, names, 0, GL_INTERLEAVED_ATTRIBS);
    enum { POINTS = 64, STEPS = 40 };
    float start[POINTS][4];
    for (int i = 0; i < POINTS; i++) { start[i][0] = (float)i; start[i][1] = 0; start[i][2] = 0; start[i][3] = (float)(i % 4); }
    GLuint b[2];
    glGenBuffers(2, b);
    for (int i = 0; i < 2; i++) glBindBuffer(GL_ARRAY_BUFFER, b[i]), glBufferData(GL_ARRAY_BUFFER, sizeof start, i ? 0 : start, GL_DYNAMIC_COPY);
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    for (int i = 0; i < STEPS; i++) {
        glUseProgram(move);
        glUniform1f(glGetUniformLocation(move, "dt"), 0.25f);
        glBindBuffer(GL_ARRAY_BUFFER, b[i & 1]);
        glEnableVertexAttribArray(0), glEnableVertexAttribArray(1);
        glVertexAttribPointer(0, 2, GL_FLOAT, 0, 16, 0), glVertexAttribPointer(1, 2, GL_FLOAT, 0, 16, (void *)8);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b[~i & 1]);
        glEnable(GL_RASTERIZER_DISCARD);
        glBeginTransformFeedback(GL_POINTS);
        glDrawArrays(GL_POINTS, 0, POINTS);
        glEndTransformFeedback();
        glDisable(GL_RASTERIZER_DISCARD);
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
        if (drawn && i % 4 == 3) { // whole steps
            glUseProgram(show);
            glBindBuffer(GL_ARRAY_BUFFER, b[~i & 1]);
            glVertexAttribPointer(0, 2, GL_FLOAT, 0, 16, 0);
            glDisableVertexAttribArray(1);
            glDrawArrays(GL_POINTS, 0, POINTS);
            for (int k = 0; k < POINTS; k++) memcpy(t.want[(i + 1) / 4 * (k % 4)][k], (color){0, 1, 0, 1}, sizeof(color));
        }
    }
    no_error("moving the points");
    if (drawn) { glDisableVertexAttribArray(1); check(&t, "after the points"); return; }
    glBindBuffer(GL_COPY_READ_BUFFER, b[STEPS & 1]);
    const float (*got)[4] = glMapBufferRange(GL_COPY_READ_BUFFER, 0, sizeof start, GL_MAP_READ_BIT);
    if (!got) { fail("no mapping, GL error 0x%x", glGetError()); return; }
    for (int i = 0; i < POINTS; i++)
        if (got[i][0] != (float)i || got[i][1] != (float)(i % 4) * STEPS / 4) { fail("point %d is at %g, %g", i, got[i][0], got[i][1]); break; }
    glUnmapBuffer(GL_COPY_READ_BUFFER);
}

// Vertices in buffers of any kind. The shader adds up what it reads for each
// vertex and each instance.
enum { FROM_MAPPED, FROM_OFTEN, FROM_FIXED, FROM_BUFFERS, FROM_WAYS };
static void capture_from(int way) {
    static struct target t; // nothing is drawn, but the draws need one
    if (!make(&t, RGBA8, 0)) return;
    enum { POINTS = 1009, SOURCES = 8, INSTANCES = 7 };
    int moves = way < FROM_FIXED, sources = way == FROM_BUFFERS ? SOURCES : 2, instances = moves ? 1 : INSTANCES;
    char vs[600];
    int n = snprintf(vs, sizeof vs, "#version 300 es\n");
    for (int i = 0; i < sources; i++) n += snprintf(vs + n, sizeof vs - (size_t)n, "in vec4 p%d;\n", i);
    n += snprintf(vs + n, sizeof vs - (size_t)n, "out vec4 sum;\nvoid main() { gl_Position = vec4(0.0); sum = vec4(0.0)");
    for (int i = 0; i < sources; i++) n += snprintf(vs + n, sizeof vs - (size_t)n, " + p%d * %d.0", i, i + 1);
    snprintf(vs + n, sizeof vs - (size_t)n, "; }\n");
    const char *const names[] = {"sum"};
    GLuint p = capture_program(vs, "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n", names, 1, GL_INTERLEAVED_ATTRIBS);
    static GLint value[SOURCES][POINTS][4];
    GLuint b[SOURCES], out[2];
    glGenBuffers(SOURCES, b);
    glGenBuffers(2, out);
    for (int i = 0; i < sources; i++) {
        int per_instance = !moves && i % 2, fixed = way == FROM_FIXED;
        float (*floats)[4] = (void *)value[i];
        for (int v = 0; v < POINTS; v++) for (int k = 0; k < 4; k++) {
            int number = (v * 7 + i * 13 + k) % 1000;
            if (fixed) value[i][v][k] = number * 65536 + 16384; else floats[v][k] = (float)number + 0.25f;
        }
        glBindBuffer(GL_ARRAY_BUFFER, b[i]);
        glBufferData(GL_ARRAY_BUFFER, sizeof *value, value[i], GL_DYNAMIC_COPY);
        glEnableVertexAttribArray((GLuint)i);
        glVertexAttribPointer((GLuint)i, 4, fixed ? GL_FIXED : GL_FLOAT, 0, 0, 0);
        glVertexAttribDivisor((GLuint)i, (GLuint)per_instance);
    }
    for (int i = 0; i < 2; i++) capture_buffer(out[i], (size_t)POINTS * INSTANCES * 16);
    glUseProgram(p);
    glEnable(GL_RASTERIZER_DISCARD);
    // The result is the first input of the next step.
    int steps = way == FROM_OFTEN ? 3000 : way == FROM_MAPPED ? 40 : 1;
    for (int s = 0; s < steps && !failures; s++) {
        if (s) {
            glBindBuffer(GL_ARRAY_BUFFER, out[~s & 1]);
            glVertexAttribPointer(0, 4, GL_FLOAT, 0, 0, 0);
            // Sums that stay exact.
            glDisableVertexAttribArray(1);
            glVertexAttrib4f(1, 0, 0, 0, 0);
        }
        glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, out[s & 1]);
        glBeginTransformFeedback(GL_POINTS);
        glDrawArraysInstanced(GL_POINTS, 0, POINTS, instances);
        glEndTransformFeedback();
        no_error("drawing");
        if (s != steps - 1 && way != FROM_MAPPED) continue;
        glBindBuffer(GL_COPY_READ_BUFFER, out[s & 1]);
        const float (*got)[4] = glMapBufferRange(GL_COPY_READ_BUFFER, 0, (GLsizeiptr)POINTS * instances * 16, GL_MAP_READ_BIT);
        if (!got) { fail("step %d: no mapping, GL error 0x%x", s, glGetError()); break; }
        for (int v = 0; v < POINTS * instances && !failures; v++) for (int k = 0; k < 4; k++) {
            float want = 0;
            for (int i = 0; i < sources; i++) {
                int at = !moves && i % 2 ? v / POINTS : v % POINTS;
                want += (float)(i + 1) * ((float)((at * 7 + i * 13 + k) % 1000) + 0.25f);
            }
            if (got[v][k] != want) { fail("step %d: vertex %d, number %d is %g instead of %g", s, v, k, got[v][k], want); break; }
        }
        glUnmapBuffer(GL_COPY_READ_BUFFER);
    }
    glDisable(GL_RASTERIZER_DISCARD);
    no_error("reading the sums");
}

static void capture_names(int none) {
    (void)none;
    const char *const names[] = {"a", "b", "m", "r", "gl_Position"};
    const struct { const char *name; GLenum type; int size; } want[] = {
        {"a", GL_FLOAT, 1}, {"b", GL_UNSIGNED_INT_VEC2, 1}, {"m", GL_FLOAT_MAT3, 1}, {"r", GL_FLOAT_VEC2, 3}, {"gl_Position", GL_FLOAT_VEC4, 1},
    };
    GLuint p = capture_program("#version 300 es\nout float a; flat out uvec2 b; out mat3 m; out vec2 r[3];\n"
                               "void main() { a = 1.0; b = uvec2(1u); m = mat3(1.0); r[0] = r[1] = r[2] = vec2(1.0); gl_Position = vec4(1.0); }\n",
                               "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(1.0); }\n", names, 5, GL_INTERLEAVED_ATTRIBS);
    GLint count = 0, mode = 0, longest = 0;
    glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_VARYINGS, &count);
    glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_BUFFER_MODE, &mode);
    glGetProgramiv(p, GL_TRANSFORM_FEEDBACK_VARYING_MAX_LENGTH, &longest);
    if (count != 5 || mode != GL_INTERLEAVED_ATTRIBS || longest != 12) fail("%d varyings, mode %#x, longest name %d", count, (unsigned)mode, longest);
    for (int i = 0; i < 5; i++) {
        char name[40] = "";
        GLsizei length = 0, size = 0;
        GLenum type = 0;
        glGetTransformFeedbackVarying(p, (GLuint)i, sizeof name, &length, &size, &type, name);
        if (strcmp(name, want[i].name) || length != (GLsizei)strlen(name) || type != want[i].type || size != want[i].size)
            fail("varying %d is %s, length %d, type %#x, size %d", i, name, length, type, size);
    }
    no_error("asking for the varyings");
}

static void facing(int how) { // which side of a triangle is seen, and where in a point a pixel is
    static struct target t;
    int dot = how == 2;
    GLuint p = program(RECT_VS, "#version 300 es\nprecision highp float;\nout vec4 o;\n"
                       "void main() { o = gl_FrontFacing ? vec4(0.2, 0.6, 0.4, 1.0) : vec4(0.8, 0.2, 0.6, 1.0); }\n");
    GLuint q = program("#version 300 es\nlayout(location = 0) in vec2 p;\nvoid main() { gl_PointSize = 32.0; gl_Position = vec4(p * 0.0, 0.0, 1.0); }\n",
                       "#version 300 es\nprecision highp float;\nout vec4 o;\nvoid main() { o = vec4(gl_PointCoord, gl_FrontFacing, 1.0); }\n");
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    if (dot) {
        glUseProgram(q);
        glBindVertexArray(unit_square());
        glDrawArrays(GL_POINTS, 0, 1);
        for (int y = 0; y < 32; y++) for (int x = 0; x < 32; x++) {
            const color at = {(x + .5f) / 32, 1 - (y + .5f) / 32, 1, 1};
            memcpy(t.want[y + H / 2 - 16][x + W / 2 - 16], at, sizeof at);
        }
    } else {
        glFrontFace(how ? GL_CW : GL_CCW);
        draw_rect(p, 0, 0, 32, 64, 0);
        draw_rect(p, 64, 0, 32, 64, 0);
        put(&t, 0, 0, 32, 64, how ? B : A);
        put(&t, 32, 0, 64, 64, how ? A : B);
    }
    no_error("drawing");
    check(&t, dot ? "in a point" : "of both sides");
}

static void helpers(int arg) { // pixels beside a triangle, which are there for the derivatives of those in it
    (void)arg;
    static struct target t;
    static unsigned char seen[H][W][4];
    int edges = 0;
    GLuint p = program("#version 310 es\nlayout(location = 0) in vec2 p;\nvoid main() { gl_Position = vec4(p * vec2(1.9, 1.7) - 0.9, 0.0, 1.0); }\n",
                       "#version 310 es\nprecision highp float;\nout vec4 o;\nvoid main() {\n    float beside = float(gl_HelperInvocation);\n"
                       "    o = vec4(beside, fwidth(beside), 1.0, 1.0);\n}\n");
    if (!make(&t, RGBA8, 0)) return;
    glViewport(0, 0, W, H);
    glClearColor(0, 0, 0, 0);
    glClear(GL_COLOR_BUFFER_BIT);
    glUseProgram(p);
    glBindVertexArray(unit_square());
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glReadPixels(0, 0, W, H, GL_RGBA, GL_UNSIGNED_BYTE, seen);
    no_error("drawing");
    for (int y = 0; y < H; y++) for (int x = 0; x < W; x++) {
        if (!seen[y][x][2]) continue;
        int around = 0;
        for (int k = 0; k < 4; k++) around += seen[(y & ~1) + (k >> 1)][(x & ~1) + (k & 1)][2] != 0;
        if (seen[y][x][0]) fail("pixel %d, %d of the triangle is one beside it", x, y);
        if (around == 4 && seen[y][x][1]) fail("pixel %d, %d has a neighbor beside the triangle", x, y);
        edges += seen[y][x][1] != 0;
    }
    if (!edges) fail("no pixel has a neighbor beside the triangle");
}

// ------------------------------------------------- values that come together

// A shader asks for two varyings or attributes at once, and then for the next
// two. The sum has to fit the pixel or the vertex. Errors of this kind are
// rare, so many pixels and vertices are drawn.
enum { SIDE = 512, POINTS = 256, PAIRS = 4 };

static void together(int how) {
    static char text[2][8192];
    static float grid[POINTS * POINTS][2], wide[POINTS * POINTS][8];
    static unsigned order[(POINTS - 1) * (POINTS - 1) * 6];
    static unsigned char seen[SIDE * SIDE][4], texels[64 * 64][4];
    int attributes = how & 1, pairs = how >> 1, cells = POINTS - 1, n = 0, wrong = 0, frames = 12;
    char *vs = text[0], *fs = text[1];
    vs += sprintf(vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nout float good;\nout vec4 first;\n");
    fs += sprintf(fs, "#version 300 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nin float good;\nin vec4 first;\n");
    for (int i = 0; i < 2 * pairs; i++) {
        if (attributes) vs += sprintf(vs, "layout(location = %d) in vec2 a%d;\n", i + 1, i);
        else vs += sprintf(vs, "out vec4 v%d;\n", i), fs += sprintf(fs, "in vec4 v%d;\n", i);
    }
    vs += sprintf(vs, "void main() {\ngl_Position = vec4(p, 0.0, 1.0);\nfirst = vec4(p, p);\nbool ok = true;\n");
    // While the lookup is on its way, the varyings are loaded.
    fs += sprintf(fs, "void main() {\nvec4 t = texture(s, first.xy);\nbool ok = good > 0.99;\nvec2 at = gl_FragCoord.xy / %d.0 - 1.0;\n", SIDE / 2);
    for (int i = 0; i < 2 * pairs; i++) {
        if (!attributes) vs += sprintf(vs, "v%d = vec4(p, p.yx) * %d.0;\n", i, i + 1);
        if (i % 2 == 0) continue;
        if (attributes) vs += sprintf(vs, "ok = ok && a%d + a%d == p * 2.0;\n", i - 1, i);
        else fs += sprintf(fs, "ok = ok && all(lessThan(abs(v%d + v%d - at.xyyx * %d.0), vec4(%f)));\n", i - 1, i, 2 * i + 1, (2 * i + 1) * 0.5 / SIDE);
    }
    sprintf(vs, "good = ok ? 1.0 : 0.0;\n}\n");
    sprintf(fs, "o = ok ? vec4(1.0) : vec4(1.0, 0.0, 0.0, 1.0);\no += t * 0.00001;\n}\n");
    GLuint pr = program(text[0], text[1]), b[2 * PAIRS + 2], tex[2], fbo;
    for (int i = 0; i < POINTS * POINTS; i++) {
        grid[i][0] = i % POINTS * 2.f / cells - 1;
        grid[i][1] = i / POINTS * 2.f / cells - 1;
    }
    for (int i = 0; i < cells * cells; i++) {
        unsigned at = i / cells * POINTS + i % cells;
        unsigned corners[6] = {at, at + 1, at + POINTS, at + POINTS, at + 1, at + POINTS + 1};
        for (int k = 0; k < 6; k++) order[n++] = corners[k];
    }
    // Each attribute lies in a buffer of its own, some closer than others.
    glGenBuffers(2 * PAIRS + 2, b);
    for (int i = 0; i <= (attributes ? 2 * pairs : 0); i++) {
        int step = 2 + i % 4 * 2;
        for (int k = 0; k < POINTS * POINTS; k++) memcpy((float *)wide + k * step, grid[k], sizeof grid[k]);
        glBindBuffer(GL_ARRAY_BUFFER, b[i]);
        glBufferData(GL_ARRAY_BUFFER, POINTS * POINTS * step * 4, wide, GL_STATIC_DRAW);
        glVertexAttribPointer(i, 2, GL_FLOAT, 0, step * 4, 0);
        glEnableVertexAttribArray(i);
    }
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[2 * PAIRS + 1]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, n * sizeof *order, order, GL_STATIC_DRAW);
    glGenTextures(2, tex);
    glBindTexture(GL_TEXTURE_2D, tex[0]);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, SIDE, SIDE);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex[0], 0);
    glBindTexture(GL_TEXTURE_2D, tex[1]);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 64, 64, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    glGenerateMipmap(GL_TEXTURE_2D);
    glViewport(0, 0, SIDE, SIDE);
    glUseProgram(pr);
    for (int f = 0; f < frames; f++) {
        glClearColor(0, 0, 1, 1);
        glClear(GL_COLOR_BUFFER_BIT);
        glDrawElements(GL_TRIANGLES, n, GL_UNSIGNED_INT, 0);
        glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, seen);
        for (int i = 0; i < SIDE * SIDE; i++) wrong += seen[i][1] != 255;
    }
    if (wrong) fail("%d of %d pixels are wrong", wrong, frames * SIDE * SIDE);
}

// ----------------------------------------------- as much as ES 3.0 asks for

enum { M_ATTRIBUTES, M_BUFFERS, M_ELEMENTS, M_INSTANCES, M_POINTS, M_LINES, M_VARYINGS, M_SIZE, M_TEXTURES, M_LOOKUPS, MANY };
static const char *const many_names[] = {"attributes", "buffers", "elements", "instances", "points", "lines", "varyings", "varyings-size", "textures", "lookups"};
// These many attributes, each in a buffer of its own.
enum { FEWEST = 4, MOST = 9 };

// A color for each number.
static void color_of(int n, float *c) {
    for (int k = 0; k < 4; k++) c[k] = (n * (3 + 2 * k) + 5 * k) % 17 * 15 / 255.f;
}

static char *add_text(char *at, const char *format, ...) {
    va_list args;
    va_start(args, format);
    at += vsprintf(at, format, args);
    va_end(args);
    return at;
}

static void many(int which) {
    int what = which % MANY, few = which / MANY;
    static struct target t;
    static char text[2][16384];
    static const float corners[4][2] = {{0, 0}, {1, 0}, {0, 1}, {1, 1}};
    static const unsigned short order[6] = {0, 1, 2, 2, 1, 3};
    int inputs = what <= M_LINES, varyings = what == M_VARYINGS || what == M_SIZE, count = few ? few : varyings ? 15 : 16;
    float colors[17][4];
    unsigned char image[8][8][4];
    if (!make(&t, RGBA8, depth_buffer())) return;
    for (int n = 0; n < 17; n++) color_of(n, colors[n]);
    char *vs = add_text(text[0], "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform int pick;\nuniform vec4 colors[16];\n");
    char *fs = add_text(text[1], "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform int pick;\nout vec4 o;\n");
    for (int i = 1; inputs && i < count; i++) vs = add_text(vs, "layout(location = %d) in vec4 a%d;\n", i, i);
    for (int i = 0; varyings && i < count; i++) vs = add_text(vs, "out vec4 v%d;\n", i), fs = add_text(fs, "in vec4 v%d;\n", i);
    for (int i = 0; what == M_TEXTURES && i < count; i++) fs = add_text(fs, "uniform sampler2D s%d;\n", i);
    if (inputs) vs = add_text(vs, "out vec4 v;\n"), fs = add_text(fs, "in vec4 v;\n");
    vs = add_text(vs, "void main() {\n");
    fs = add_text(fs, "%svoid main() {\no = vec4(0.0);\n", what == M_LOOKUPS ? "uniform sampler2D s;\n" : "");
    if (what == M_INSTANCES) vs = add_text(vs, "vec2 at = vec2(p.x, (p.y + float(gl_InstanceID)) * 0.5);\n");
    else vs = add_text(vs, "vec2 at = p;\n");
    vs = add_text(vs, "gl_Position = vec4(mix(rect.xy, rect.zw, at), 0.0, 1.0);\n");
    if (what == M_SIZE || what == M_POINTS) vs = add_text(vs, "gl_PointSize = %d.0;\n", what == M_POINTS ? 14 : 1);
    if (inputs) vs = add_text(vs, "v = vec4(0.0);\n"), fs = add_text(fs, "o = v;\n");
    for (int i = 1; inputs && i < count; i++) vs = add_text(vs, "v += a%d * float(pick == %d);\n", i, i);
    for (int i = 0; varyings && i < count; i++) {
        vs = add_text(vs, "v%d = mix(colors[%d], colors[%d], p.x);\n", i, i, i + 1);
        fs = add_text(fs, "o += v%d * float(pick == %d);\n", i, i);
    }
    for (int i = 0; what == M_TEXTURES && i < count; i++) fs = add_text(fs, "o += texture(s%d, vec2(0.5)) * float(pick == %d);\n", i, i);
    for (int i = 0; what == M_LOOKUPS && i < 100; i++)
        fs = add_text(fs, "o += texelFetch(s, (ivec2(gl_FragCoord.xy) + ivec2(%d + pick, %d)) & 7, 0) * 0.01;\n", i % 7, i % 11);
    add_text(vs, "}\n");
    add_text(fs, "}\n");
    GLuint pr = program(text[0], text[1]), vao, b[17], tex[16];
    glUseProgram(pr);
    glUniform4fv(glGetUniformLocation(pr, "colors"), 16, colors[0]);

    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(17, b);
    // Interleaved, or everything in a buffer of its own. Instances have the
    // inputs from 8 on, and the second one has the next color.
    float row[4][62], single[4][4];
    for (int v = 0; v < 4; v++) {
        memcpy(row[v], corners[v], sizeof corners[v]);
        for (int i = 1; i < 16; i++) memcpy(&row[v][4 * i - 2], colors[i], sizeof colors[i]);
    }
    for (int i = 0; i < (inputs ? count : 1); i++) {
        int own = few || what == M_BUFFERS || what == M_INSTANCES;
        glBindBuffer(GL_ARRAY_BUFFER, b[own ? i : 0]);
        if (own) {
            for (int v = 0; v < 4; v++) memcpy(single[v], i ? colors[what == M_INSTANCES && i >= 8 ? (i + v) % 17 : i] : corners[v], i ? 16 : 8);
            glBufferData(GL_ARRAY_BUFFER, sizeof single, single, GL_STATIC_DRAW);
            glVertexAttribPointer(i, i ? 4 : 2, GL_FLOAT, 0, 16, 0);
            if (what == M_INSTANCES && i >= 8) glVertexAttribDivisor(i, 1);
        } else {
            if (!i) glBufferData(GL_ARRAY_BUFFER, sizeof row, row, GL_STATIC_DRAW);
            glVertexAttribPointer(i, i ? 4 : 2, GL_FLOAT, 0, sizeof *row, (void *)(intptr_t)(i ? 16 * i - 8 : 0));
        }
        glEnableVertexAttribArray(i);
    }
    if (what == M_ELEMENTS) {
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[16]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof order, order, GL_STATIC_DRAW);
    }
    if (what >= M_TEXTURES) {
        glGenTextures(16, tex);
        srand(7);
        for (int i = 0; i < 256; i++) ((unsigned char *)image)[i] = rand() >> 8;
        for (int i = 0; i < (what == M_TEXTURES ? 16 : 1); i++) {
            char name[16];
            unsigned char texel[4];
            for (int k = 0; k < 4; k++) texel[k] = lroundf(colors[i][k] * 255);
            // The units in another order than the samplers.
            glActiveTexture(GL_TEXTURE0 + 15 - i);
            glBindTexture(GL_TEXTURE_2D, tex[i]);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
            if (what == M_TEXTURES) glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
            else glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 8, 8, 0, GL_RGBA, GL_UNSIGNED_BYTE, image);
            sprintf(name, what == M_TEXTURES ? "s%d" : "s", i);
            glUniform1i(glGetUniformLocation(pr, name), 15 - i);
        }
        glActiveTexture(GL_TEXTURE0);
    }
    no_error("the setup");

    clear(&t, D, 1);
    glUseProgram(pr);
    glBindVertexArray(vao);
    for (int i = inputs ? 1 : 0; i < count; i++) {
        int x = i % 4 * 16 + 1, y = i / 4 * 16 + 1, middle = what == M_POINTS ? 7 : 0;
        glUniform4f(glGetUniformLocation(pr, "rect"), (x + middle) * 2.f / W - 1, (y + middle) * 2.f / H - 1, (x + 14) * 2.f / W - 1, (y + 14) * 2.f / H - 1);
        glUniform1i(glGetUniformLocation(pr, "pick"), i);
        if (what == M_LINES) { // through the whole picture
            y = i * 4 + 2;
            glUniform4f(glGetUniformLocation(pr, "rect"), -1.25f, (y + .5f) * 2 / H - 1, 1.25f, 0);
            glDrawArrays(GL_LINES, 0, 2);
            put(&t, 0, y, W, y + 1, colors[i]);
            continue;
        }
        if (what == M_POINTS) glDrawArrays(GL_POINTS, 0, 1);
        else if (what == M_ELEMENTS) glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
        else if (what == M_INSTANCES) glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, 2);
        else glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        for (int dy = 0; dy < 14; dy++)
            for (int dx = 0; dx < 14; dx++) {
                color c = {0};
                for (int k = 0; k < 4; k++) {
                    float at = (dx + 0.5f) / 14;
                    c[k] = colors[i][k];
                    if (what == M_INSTANCES && i >= 8 && dy >= 7) c[k] = colors[(i + 1) % 17][k];
                    if (varyings) c[k] += (colors[i + 1][k] - colors[i][k]) * at;
                    if (what == M_LOOKUPS) {
                        c[k] = 0;
                        for (int n = 0; n < 100; n++) c[k] += image[(y + dy + n % 11) & 7][(x + dx + n % 7 + i) & 7][k] / 25500.f;
                    }
                }
                put(&t, x + dx, y + dy, x + dx + 1, y + dy + 1, c);
            }
    }
    check(&t, "after the draws");
    for (int i = 0; i < 16; i++) glVertexAttribDivisor(i, 0);
}

// ------------------------------------------------- the place and depth of a pixel

enum { P_PLAIN, P_TESTED, P_WRITTEN, P_SAME, P_DISCARD, P_ES2, PIXELS };
static const char *const pixels_of[] = {"coord", "coord-tested", "depth", "depth-same", "depth-discard", "depth-es2"};

// A plane whose depth grows upwards from 0.2 to 0.8, and whose w grows from 1
// to 3 on the way to the right. With a depth of its own, a plane of the depth
// 0.5 shows where it lies in front.
static void pixel_coord(int what) {
    static struct target t;
    static const char *const vs =
        "attribute vec2 p;\nvoid main() {\nfloat w = 1.0 + 2.0 * p.x;\n"
        "gl_Position = vec4(p * 2.0 - 1.0, 1.2 * p.y - 0.6, 1.0) * w;\n}";
    static const char *const fs[] = {
        "precision highp float;\nvoid main() { gl_FragColor = vec4(gl_FragCoord.z, 0.5, gl_FragCoord.w, 1.0); }",
        "precision highp float;\nvoid main() { gl_FragColor = vec4(gl_FragCoord.z, 0.5, gl_FragCoord.w, 1.0); }",
        "void main() { gl_FragDepth = 1.0 - gl_FragCoord.z; o = vec4(0.2, 0.6, 0.4, 1.0); }",
        "void main() { gl_FragDepth = gl_FragCoord.z; o = vec4(0.2, 0.6, 0.4, 1.0); }",
        "void main() { gl_FragDepth = 1.0 - gl_FragCoord.z;\nif (gl_FragCoord.x < 32.0) discard;\no = vec4(0.2, 0.6, 0.4, 1.0); }",
        "#extension GL_EXT_frag_depth : require\nprecision highp float;\nvoid main() { gl_FragDepthEXT = 1.0 - gl_FragCoord.z; gl_FragColor = vec4(0.2, 0.6, 0.4, 1.0); }",
    };
    char text[2][1024];
    int modern = what >= P_WRITTEN && what <= P_DISCARD;
    if (what == P_ES2 && !strstr((const char *)glGetString(GL_EXTENSIONS), "GL_EXT_frag_depth")) skip("no GL_EXT_frag_depth");
    sprintf(text[0], "%s%s", modern ? "#version 300 es\n#define attribute in\n" : "", vs);
    sprintf(text[1], "%s%s", modern ? "#version 300 es\nprecision highp float;\nout vec4 o;\n" : "", fs[what]);
    if (!make(&t, RGBA8, depth_buffer())) return;
    GLuint pr = program(text[0], text[1]), flat = program(RECT_VS, PLAIN_FS);
    if (glGetAttribLocation(pr, "p")) skip("the only attribute is not the first one");
    clear(&t, D, 1);
    if (what != P_PLAIN) glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    glUseProgram(pr);
    glBindVertexArray(unit_square());
    glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
    if (what >= P_WRITTEN) {
        glUseProgram(flat);
        glUniform4fv(glGetUniformLocation(flat, "color"), 1, B);
        draw_rect(flat, 0, 0, W, H, 0);
    }
    no_error("the draws");
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float z = 0.2f + 0.6f * (y + 0.5f) / H, w = 1 - (x + 0.5f) / W * 2 / 3;
            color c = {z, 0.5f, w, 1};
            if (what >= P_WRITTEN) {
                if (what != P_SAME) z = 1 - z;
                if (what == P_DISCARD && x < 32) z = 1;
                memcpy(c, 0.5f < z ? B : A, sizeof c);
            }
            put(&t, x, y, x + 1, y + 1, c);
        }
    check(&t, "after the draws");
    glDisable(GL_DEPTH_TEST);
}

// ------------------------------------------------------ textures for vertices

enum { V_FETCH, V_HALF, V_LEVELS, V_DRAWN, V_BOTH, V_ES2, VERTEX_TEXTURES };
static const char *const vertex_textures[] = {"fetch", "half", "levels", "drawn", "both", "es2"};

// Cells of 16 x 16 pixels whose colors, and with `half` whose places, come from
// a texture that the vertex shader reads.
static void vertex_texture(int what) {
    static struct target t, source;
    static const char *const vs =
        "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform highp sampler2D s;\nflat out vec4 v;\nout vec2 uv;\n"
        "void main() {\nint i = gl_InstanceID;\nvec2 cell = vec2(i & 3, i >> 2);\nuv = (cell + 0.5) / 4.0;\n"
        "gl_Position = vec4((cell + p) * 0.5 - 1.0, 0.0, 1.0);\n";
    static const char *const body[] = {
        "v = texelFetch(s, ivec2(cell), 0);\n",
        ("vec4 r = texelFetch(s, ivec2(cell), 0);\nv = texelFetch(s, ivec2(cell) + ivec2(4, 0), 0);\n"
         "gl_Position = vec4(mix(r.xy, r.zw, p) / 32.0 - 1.0, 0.0, 1.0);\n"),
        "v = i < 4 ? textureLod(s, vec2(0.5), float(i)) : texture(s, vec2(0.5));\n",
        "v = texture(s, uv);\n",
        "v = texture(s, uv);\n",
    };
    static const char *const fs = "#version 300 es\nprecision highp float;\nflat in vec4 v;\nin vec2 uv;\nout vec4 o;\nvoid main() { o = v; }";
    static const char *const both = "#version 300 es\nprecision highp float;\nuniform highp sampler2D s;\nflat in vec4 v;\nin vec2 uv;\nout vec4 o;\n"
                                    "void main() { o = (v + texelFetch(s, ivec2(uv * 4.0), 0).gbra) * 0.5; }";
    static const char *const old_vs = "attribute vec2 p;\nuniform sampler2D s;\nuniform vec4 rect;\nuniform float level;\nvarying lowp vec4 v;\n"
                                      "void main() {\ngl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0);\nv = texture2DLod(s, vec2(0.3), level);\n}";
    static const char *const old_fs = "varying lowp vec4 v;\nvoid main() { gl_FragColor = v; }";
    char text[2048];
    GLuint tex;
    unsigned char texels[8 * 8 * 4];
    int levels = what == V_LEVELS || what == V_ES2, cells = levels ? 5 : 16, rounds = what == V_DRAWN ? 4 : 1;
    if (!make(&t, RGBA8, depth_buffer())) return;
    if (what == V_DRAWN && !make(&source, RGBA8, depth_buffer())) return;
    sprintf(text, "%s%s}", vs, what == V_ES2 ? "" : body[what]);
    GLuint pr = what == V_ES2 ? program(old_vs, old_fs) : program(text, what == V_BOTH ? both : fs);
    float colors[17][4];
    for (int i = 0; i < 17; i++) color_of(i + 3, colors[i]);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, levels ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    if (levels) {
        for (int level = 0, size = 8; size; level++, size /= 2) {
            for (int i = 0; i < size * size * 4; i++) texels[i] = lroundf(colors[level][i & 3] * 255);
            glTexImage2D(GL_TEXTURE_2D, level, GL_RGBA8, size, size, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
        }
    } else if (what == V_HALF) {
        float half[4][8][4];
        for (int i = 0; i < 16; i++) {
            float x = i % 4 * 16 + 1, y = i / 4 * 16 + 2;
            memcpy(half[i / 4][i % 4], (float[]){x, y, x + 13, y + 12}, 16);
            memcpy(half[i / 4][i % 4 + 4], colors[i], 16);
        }
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F, 8, 4, 0, GL_RGBA, GL_FLOAT, half);
    } else {
        for (int i = 0; i < 64; i++) texels[i] = lroundf(colors[i / 4][i & 3] * 255);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, texels);
    }
    no_error("the setup");
    GLuint plain = program(RECT_VS, PLAIN_FS);
    for (int round = 0; round < rounds; round++) {
        if (what == V_DRAWN) {
            // Much to do for the pixels, so that a reader without patience
            // finds the colors of the round before.
            clear(&source, D, 1);
            glUseProgram(plain);
            glUniform4fv(glGetUniformLocation(plain, "color"), 1, B);
            for (int i = 0; i < 40; i++) draw_rect(plain, 0, 0, W, H, 0);
            for (int i = 0; i < 16; i++) {
                glUniform4fv(glGetUniformLocation(plain, "color"), 1, colors[(i + round) % 17]);
                draw_rect(plain, i % 4 * 16, i / 4 * 16, i % 4 * 16 + 16, i / 4 * 16 + 16, 0);
            }
        }
        clear(&t, D, 1);
        glBindTexture(GL_TEXTURE_2D, what == V_DRAWN ? source.tex : tex);
        glUseProgram(pr);
        glUniform1i(glGetUniformLocation(pr, "s"), 0);
        glBindVertexArray(unit_square());
        if (what == V_ES2) {
            for (int i = 0; i < cells; i++) {
                float x = i % 4 * 0.5f - 1, y = i / 4 * 0.5f - 1;
                glUniform4f(glGetUniformLocation(pr, "rect"), x, y, x + 0.5f, y + 0.5f);
                glUniform1f(glGetUniformLocation(pr, "level"), i < 4 ? i : 0);
                glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
            }
        } else {
            glDrawArraysInstanced(GL_TRIANGLE_STRIP, 0, 4, cells);
        }
        for (int i = 0; i < cells; i++) {
            int x = i % 4 * 16, y = i / 4 * 16;
            color c;
            memcpy(c, colors[levels ? i % 4 : (i + round) % 17], sizeof c);
            if (what == V_BOTH)
                for (int k = 0; k < 4; k++) c[k] = (colors[i][k] + colors[i][(int[]){1, 2, 0, 3}[k]]) / 2;
            if (what == V_HALF) put(&t, x + 1, y + 2, x + 14, y + 14, c);
            else put(&t, x, y, x + 16, y + 16, c);
        }
        if (what == V_DRAWN && round + 1 < rounds) continue;
        check(&t, "after the draws");
    }
}

// ------------------------------------------------------- draws that are alike

// Draws in a row differ only in their uniforms, except that one other command
// comes in between. The driver takes over from the draw before what it can.
enum { X_NOTHING, X_BLEND, X_MASK, X_SCISSOR, X_VIEWPORT, X_DEPTH, X_CULL, X_STENCIL, X_TEXTURE, X_UNIT, X_TEXELS, X_FILTER, X_SAMPLER, X_PROGRAM, X_TARGET, X_ARRAY,
       X_POINTER, X_VERTICES, X_CONSTANT, X_BRANCH, X_BLOCK, X_RANGE, X_BLOCKDATA, X_CLEARED, X_DELETED, CHANGES };
static const char *const changes[] = {"nothing", "blend", "mask", "scissor", "viewport", "depth", "cull", "stencil", "texture", "unit",
                                      "texels", "filter", "sampler", "program", "target", "array", "pointer", "vertices", "constant",
                                      "branch", "block", "range", "blockdata", "cleared", "deleted"};
static void alike(int arg) { // 1: with indices, 2: with a uniform block
    static const char VS[] =
        "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 tint;\nuniform vec4 rect;\n"
        "out vec4 v;\nvoid main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.5, 1.0); v = tint; }\n";
    static const char HEAD[] = "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nuniform vec4 color;\n"
                               "uniform int mode;\nin vec4 v;\nout vec4 o;\n";
    static const char *const more[2] = {"const vec4 more = vec4(1.0);\n", "layout(std140) uniform Block { vec4 more; };\n"};
    static const color T[2][2] = {{{1, .2f, .6f, 1}, {1, .8f, .6f, 1}}, {{.4f, 1, .2f, 1}, {.6f, 1, .8f, 1}}};
    static const color BACK = {.2f, .2f, .2f, 1}, WHITE = {1, 1, 1, 1}, TINT = {1, .5f, 1, 1}, MORE = {.5f, 1, 1, 1};
    static const uint16_t order[] = {0, 1, 2, 2, 1, 3};
    int form = arg % 4, change = arg / 4;
    struct target t, other;
    if (!make(&t, RGBA8, depth_buffer()) || !make(&other, RGBA8, 0)) return;
    char fs[2][600];
    GLuint p[2], tex[2], vao[2], b, e, blocks[2], sampler;
    for (int i = 0; i < 2; i++) {
        snprintf(fs[i], sizeof fs[i], "%s%svoid main() {\n    vec4 c = color * texture(t, vec2(0.6, 0.5)) * v * more;\n    if (mode == 1) c = c.%s;\n    o = c%s;\n}\n",
                 HEAD, more[form >> 1], "bgra", i ? ".grba" : "");
        p[i] = program(VS, fs[i]);
    }
    // Two rectangles with tints, the second one covers the lower half only.
    static const float v[2][4][6] = {{{0, 0, 1, 1, 1, 1}, {1, 0, 1, 1, 1, 1}, {0, 1, 1, 1, 1, 1}, {1, 1, 1, 1, 1, 1}},
                                     {{0, 0, 1, 1, 1, 1}, {1, 0, 1, 1, 1, 1}, {0, .5f, 1, 1, 1, 1}, {1, .5f, 1, 1, 1, 1}}};
    glGenVertexArrays(2, vao);
    glGenBuffers(1, &b);
    glGenBuffers(1, &e);
    glBindBuffer(GL_ARRAY_BUFFER, b);
    glBufferData(GL_ARRAY_BUFFER, sizeof v, v, change == X_VERTICES ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
#define POINT(i) \
    for (int j = 0; j < 2; j++) glVertexAttribPointer(j, j ? 4 : 2, GL_FLOAT, 0, sizeof v[0][0], (void *)(sizeof v[0] * (i) + 8 * j))
    for (int i = 0; i < 2; i++) {
        glBindVertexArray(vao[i]);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, e);
        POINT(i);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
    }
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof order, order, GL_STATIC_DRAW);
    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++) {
        unsigned char texel[2][4];
        for (int j = 0; j < 8; j++) texel[j / 4][j % 4] = lroundf(T[i][j / 4][j % 4] * 255);
        glActiveTexture(GL_TEXTURE0 + i);
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 2, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    glActiveTexture(GL_TEXTURE0);
    glGenSamplers(1, &sampler);
    glSamplerParameteri(sampler, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glSamplerParameteri(sampler, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glGenBuffers(2, blocks);
    static float data[2][64];
    memcpy(data[0], WHITE, sizeof WHITE);
    memcpy(data[1], MORE, sizeof MORE);
    for (int i = 0; i < 2; i++) {
        glBindBuffer(GL_UNIFORM_BUFFER, blocks[i]);
        glBufferData(GL_UNIFORM_BUFFER, sizeof data, data[i], GL_DYNAMIC_DRAW);
        if (!i) glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof data, data);
    }
    glBindBufferBase(GL_UNIFORM_BUFFER, 0, blocks[0]);
    no_error("creating the objects");
    clear(&t, BACK, 1);
    glVertexAttrib4f(1, TINT[0], TINT[1], TINT[2], TINT[3]);
    glUseProgram(p[0]);
    glBindVertexArray(vao[0]);
    glBindBuffer(GL_ARRAY_BUFFER, b);

    const float *texel = T[0][1], *tint = WHITE, *block = WHITE;
    color mixed;
    int top = H, hidden = 0, swapped = 0, blended = 0, masked = 0, current = 0;
    for (int n = 0; n < 9; n++) {
        if (n == 3 || n == 6) {
            int on = n == 3;
            switch (change) {
            case X_BLEND: (on ? glEnable : glDisable)(GL_BLEND), glBlendFunc(GL_ONE, GL_ONE), blended = on; break;
            case X_MASK: glColorMask(1, !on, 1, 1), masked = on; break;
            case X_SCISSOR: (on ? glEnable : glDisable)(GL_SCISSOR_TEST), glScissor(0, 0, W, H / 2), top = on ? H / 2 : H; break;
            case X_VIEWPORT: glViewport(0, 0, W, on ? H / 2 : H), top = on ? H / 2 : H; break;
            case X_DEPTH: (on ? glEnable : glDisable)(GL_DEPTH_TEST), glDepthFunc(on ? GL_GREATER : GL_LEQUAL), hidden = on; break;
            case X_CULL: (on ? glEnable : glDisable)(GL_CULL_FACE), glCullFace(GL_FRONT), hidden = on; break;
            case X_STENCIL: (on ? glEnable : glDisable)(GL_STENCIL_TEST), glStencilFunc(GL_NEVER, 0, 255), hidden = on; break;
            case X_TEXTURE: glBindTexture(GL_TEXTURE_2D, tex[on]), texel = T[on][1]; break;
            case X_UNIT: glUniform1i(glGetUniformLocation(p[0], "t"), on), texel = T[on][1]; break;
            case X_TEXELS: {
                unsigned char one[4];
                for (int j = 0; j < 4; j++) one[j] = lroundf(T[on][0][j] * 255);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 1, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, one);
                texel = T[on][0];
                break;
            }
            case X_FILTER:
            case X_SAMPLER:
                if (change == X_SAMPLER) glBindSampler(0, on ? sampler : 0);
                else glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, on ? GL_LINEAR : GL_NEAREST),
                     glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, on ? GL_LINEAR : GL_NEAREST);
                for (int j = 0; j < 4; j++) mixed[j] = .3f * T[0][0][j] + .7f * T[0][1][j];
                texel = on ? mixed : T[0][1];
                break;
            case X_PROGRAM: glUseProgram(p[on]), current = on; break;
            case X_TARGET: glBindFramebuffer(GL_FRAMEBUFFER, on ? other.fbo : t.fbo), hidden = on; break;
            case X_ARRAY: glBindVertexArray(vao[on]), top = on ? H / 2 : H; break;
            case X_POINTER: POINT(on); top = on ? H / 2 : H; break;
            case X_VERTICES: glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof v[0], v[on]), top = on ? H / 2 : H; break;
            case X_CONSTANT: (on ? glDisableVertexAttribArray : glEnableVertexAttribArray)(1), tint = on ? TINT : WHITE; break;
            case X_BRANCH: glUniform1i(glGetUniformLocation(p[0], "mode"), on), swapped = on; break;
            case X_BLOCK: glBindBufferBase(GL_UNIFORM_BUFFER, 0, blocks[on]), block = on ? MORE : WHITE; break;
            case X_RANGE: glBindBufferRange(GL_UNIFORM_BUFFER, 0, blocks[0], on * sizeof data[0], 16), block = on ? MORE : WHITE; break;
            case X_BLOCKDATA:
                glBindBuffer(GL_UNIFORM_BUFFER, blocks[0]);
                glBufferSubData(GL_UNIFORM_BUFFER, 0, 16, on ? MORE : WHITE), block = on ? MORE : WHITE;
                break;
            case X_CLEARED:
                glEnable(GL_SCISSOR_TEST);
                glScissor(0, 0, 14, H / 2);
                glClearColor(on ? 1 : 0, 1, 0, 1);
                glClear(GL_COLOR_BUFFER_BIT);
                glDisable(GL_SCISSOR_TEST);
                put(&t, 0, 0, 14, H / 2, (color){on ? 1 : 0, 1, 0, 1});
                break;
            case X_DELETED:
                if (on) glDeleteTextures(1, tex), texel = (const color){0, 0, 0, 1};
                break;
            }
            no_error(changes[change]);
        }
        if (form < 2) block = WHITE;
        color c, got;
        for (int j = 0; j < 4; j++) c[j] = (j == 3 ? 1 : (n * 37 % 11 + j) % 11 / 10.f) * texel[j] * tint[j] * block[j];
        if (swapped) memcpy(got, (color){c[2], c[1], c[0], c[3]}, sizeof c), memcpy(c, got, sizeof c);
        if (current) memcpy(got, (color){c[1], c[0], c[2], c[3]}, sizeof c), memcpy(c, got, sizeof c);
        for (int j = 0; j < 4; j++) {
            if (blended) c[j] = fminf(c[j] + BACK[j], 1);
            if (masked && j == 1) c[j] = BACK[j];
        }
        glUniform4f(glGetUniformLocation(p[current], "rect"), n * 14.f / W - 1, -1, (n + 1) * 14.f / W - 1, 1);
        glUniform4f(glGetUniformLocation(p[current], "color"), (n * 37 % 11) / 10.f, (n * 37 % 11 + 1) % 11 / 10.f, (n * 37 % 11 + 2) % 11 / 10.f, 1);
        if (form & 1) glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
        else glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        if (!hidden) put(&t, 7 * n, 0, 7 * n + 7, top, c);
    }
#undef POINT
    glDisable(GL_BLEND);
    glDisable(GL_SCISSOR_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_CULL_FACE);
    glBindSampler(0, 0);
    no_error("drawing");
    check_blended(&t, 1, "after draws that are alike");
}

// ------------------------------------------------------- parts of a batch

// Programs fill their buffers once and draw them in parts, each with another
// texture. Now and then one of these things comes in between.
enum { B_NOTHING, B_LINES, B_PLACES, B_TINTS, B_LIST, B_POINTER, B_OBJECT, B_CONSTANT, B_TEXELS, B_ALL, B_RESIZED, B_INSTANCES, B_WIDTH, B_EVENTS };
static const char *const batch_events[] = {"nothing", "lines", "places", "tints", "list", "pointer", "object", "constant", "texels", "all", "resized", "instances", "width"};
enum { B_SEPARATE, B_WOVEN, B_BEHIND, B_LAYOUTS };
static const char *const batch_layouts[] = {"separate", "woven", "behind"};
enum { SQUARES = 96, SHIFT = 5, LINES = 8, ALL_POINTS = 4 * SQUARES + 2 * LINES };

static struct batch {
    struct { float x, y; unsigned char tint[4]; } point[ALL_POINTS];
    uint16_t list[6 * SQUARES];
    int layout;
    GLuint buffers[3];
    unsigned seed;
} batch;

static int pick(int n) { return (batch.seed = batch.seed * 1103515245u + 12345) >> 16 & 0x7fff ? (int)((batch.seed >> 16 & 0x7fff) % n) : 0; }

// Where the places and the tints start, and their stride.
static size_t batch_at(int tint, int point) {
    return batch.layout == B_WOVEN ? 12 * point + 8 * tint : (tint ? 4 : 8) * point + (tint && batch.layout == B_BEHIND ? 8 * ALL_POINTS : 0);
}
static void batch_aim(int shift) {
    for (int j = 0; j < 2; j++) {
        glBindBuffer(GL_ARRAY_BUFFER, batch.buffers[j && batch.layout == B_SEPARATE]);
        glVertexAttribPointer(j, j ? 4 : 2, j ? GL_UNSIGNED_BYTE : GL_FLOAT, j, batch.layout == B_WOVEN ? 12 : 0, (void *)batch_at(j, shift));
    }
}
static void batch_send(int first, int count, int parts) { // 1: places, 2: tints
    static unsigned char bytes[12 * ALL_POINTS];
    if (batch.layout == B_WOVEN) {
        glBindBuffer(GL_ARRAY_BUFFER, batch.buffers[0]);
        glBufferSubData(GL_ARRAY_BUFFER, 12 * first, 12 * count, &batch.point[first]);
        return;
    }
    for (int j = 0; j < 2; j++) {
        if (!(parts >> j & 1)) continue;
        int size = j ? 4 : 8;
        for (int i = 0; i < count; i++) memcpy(bytes + size * i, j ? (void *)batch.point[first + i].tint : (void *)&batch.point[first + i].x, size);
        glBindBuffer(GL_ARRAY_BUFFER, batch.buffers[j && batch.layout == B_SEPARATE]);
        glBufferSubData(GL_ARRAY_BUFFER, batch_at(j, first), size * count, bytes);
    }
}
static void batch_fill(int first, int count, int parts) { // squares go to other places or get other tints
    for (int i = first; i < first + count; i++) {
        int x = pick(8), y = pick(8), tint[] = {51 * pick(6), 51 * pick(6), 51 * pick(6), 255};
        for (int k = 0; k < 4; k++) {
            if (parts & 1) batch.point[4 * i + k].x = (x + (k & 1)) / 4.f - 1, batch.point[4 * i + k].y = (y + (k >> 1)) / 4.f - 1;
            for (int c = 0; c < 4 && parts & 2; c++) batch.point[4 * i + k].tint[c] = tint[c];
        }
    }
}
static void batch_order(int first, int count, int mixed) {
    static const int corner[] = {0, 1, 2, 2, 1, 3};
    uint32_t wide[6 * SQUARES];
    for (int i = first; i < first + count; i++) {
        int square = mixed ? pick(SQUARES - SHIFT) : i % (SQUARES - SHIFT);
        for (int k = 0; k < 6; k++) batch.list[6 * i + k] = 4 * square + corner[k];
    }
    for (int i = 0; i < 6 * count; i++) wide[i] = batch.list[6 * first + i];
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, 12 * first, 12 * count, &batch.list[6 * first]);
    glBufferSubData(GL_ELEMENT_ARRAY_BUFFER, sizeof batch.list + 24 * first, 24 * count, wide);
}

static void drawn_in_parts(int arg) {
    static struct target t;
    int event = arg % B_EVENTS, size = sizeof batch.point;
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 tint;\nout vec4 v;\n"
                       "void main() { gl_Position = vec4(p, 0.0, 1.0); v = tint; }\n",
                       "#version 300 es\nprecision highp float;\nuniform highp sampler2D t;\nin vec4 v;\nout vec4 o;\nvoid main() { o = v * texture(t, vec2(0.5)); }\n");
    GLuint tex[4], vao[2];
    unsigned char texel[4][4];
    if (!make(&t, RGBA8, 0)) return;
    batch.layout = arg / B_EVENTS, batch.seed = arg + 1;
    glGenTextures(4, tex);
    for (int i = 0; i < 4; i++) {
        for (int c = 0; c < 4; c++) texel[i][c] = c == 3 ? 255 : 85 * (1 + pick(3));
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    }
    glGenBuffers(3, batch.buffers);
    for (int i = 0; i < 2; i++) {
        glBindBuffer(GL_ARRAY_BUFFER, batch.buffers[i]);
        glBufferData(GL_ARRAY_BUFFER, size, NULL, GL_DYNAMIC_DRAW);
    }
    glGenVertexArrays(2, vao);
    for (int i = 0; i < 2; i++) {
        glBindVertexArray(vao[!i]);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, batch.buffers[2]);
        batch_aim(i ? 0 : 4 * SHIFT);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
    }
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, 3 * sizeof batch.list, NULL, event == B_LIST ? GL_DYNAMIC_DRAW : GL_STATIC_DRAW);
    batch_order(0, SQUARES, 0);
    batch_fill(0, SQUARES, 3);
    for (int i = 0; i < 2 * LINES; i++) { // one across the whole picture each
        batch.point[4 * SQUARES + i].x = i & 1 ? 1.5f : -1.5f;
        batch.point[4 * SQUARES + i].y = (8 * (i / 2) + 3.5f) / 32 - 1;
        for (int c = 0; c < 4; c++) batch.point[4 * SQUARES + i].tint[c] = c == 3 ? 255 : 51 * (1 + i / 2 % 5);
    }
    batch_send(0, ALL_POINTS, 3);
    clear(&t, D, -1);
    glUseProgram(p);
    glBindVertexArray(vao[0]);
    static const float constant[] = {.2f, .8f, .6f, 1};
    int shift = 0, bare = 0;
    for (int n = 0; n < 60; n++) {
        int first = pick(SQUARES), count = 1 + pick(n & 4 ? 3 : 24), k = pick(4), wide = 0, twice = 0, some = pick(SQUARES - 8);
        if (first + count > SQUARES) count = SQUARES - first;
        glBindTexture(GL_TEXTURE_2D, tex[k]);
        if (n % 3 == 2) switch (event) {
            case B_LINES: {
                int line = pick(LINES);
                color c;
                glDrawArrays(GL_LINES, 4 * SQUARES + 2 * line, 2);
                for (int j = 0; j < 4; j++) c[j] = batch.point[4 * SQUARES + 2 * line].tint[j] / 255.f * texel[k][j] / 255.f;
                put(&t, 0, 8 * line + 3, W, 8 * line + 4, c);
                break;
            }
            case B_PLACES:
            case B_TINTS:
                batch_fill(some, 8, event == B_PLACES ? 1 : 2);
                batch_send(4 * some, 32, event == B_PLACES ? 1 : 2);
                break;
            case B_LIST: batch_order(some, 8, 1); break;
            case B_POINTER: batch_aim(4 * (shift = SHIFT - shift)); break;
            case B_OBJECT: glBindVertexArray(vao[!!(shift = SHIFT - shift)]); break;
            case B_CONSTANT:
                (bare ? glEnableVertexAttribArray : glDisableVertexAttribArray)(1);
                glVertexAttrib4fv(1, constant);
                bare = !bare;
                break;
            case B_TEXELS:
                for (int j = 0; j < 3; j++) texel[k][j] = 85 * (1 + pick(3));
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel[k]);
                break;
            case B_RESIZED:
                glBindBuffer(GL_ARRAY_BUFFER, batch.buffers[0]);
                glBufferData(GL_ARRAY_BUFFER, size += 1000, NULL, GL_DYNAMIC_DRAW); // fall through
            case B_ALL:
                batch_fill(0, SQUARES, 3);
                batch_send(0, ALL_POINTS, 3);
                break;
            case B_INSTANCES: twice = 1; break;
            case B_WIDTH: wide = 1; break;
            }
        const void *at = (void *)(wide ? sizeof batch.list + 24 * first : (size_t)12 * first);
        if (twice) glDrawElementsInstanced(GL_TRIANGLES, 6 * count, GL_UNSIGNED_SHORT, at, 2);
        else glDrawElements(GL_TRIANGLES, 6 * count, wide ? GL_UNSIGNED_INT : GL_UNSIGNED_SHORT, at);
        for (int i = first; i < first + count; i++) {
            int v = batch.list[6 * i] + 4 * shift, x = lroundf((batch.point[v].x + 1) * 32), y = lroundf((batch.point[v].y + 1) * 32);
            color c;
            for (int j = 0; j < 4; j++) c[j] = (bare ? constant[j] : batch.point[v].tint[j] / 255.f) * texel[k][j] / 255.f;
            put(&t, x, y, x + 8, y + 8, c);
        }
    }
    no_error("drawing");
    check(&t, "parts of a batch");
}

// ------------------------------------------------------------ compute shaders

#include "compute_gl.h"

// -------------------------------------------------------- images of integers

#include "integers_gl.h"
#include "floats_gl.h"
#include "signed_gl.h"

// ------------------------------------------------ images in compute shaders

#include "images_gl.h"
#include "blocks_gl.h"
#include "colors_gl.h"
#include "vertices_gl.h"
#include "counters_gl.h"
#include "layers_gl.h"
#include "stencil_gl.h"
#include "copies_gl.h"
#include "depths_gl.h"
#include "samples_gl.h"
#include "programs_gl.h"
#include "extensions_gl.h"
#include "settled_gl.h"
#include "clients_gl.h"
#include "levels_gl.h"

// ---------------------------------------------------------------------- main

static void start(void) {
    void *lib = dlopen("libEGL.so.1", RTLD_NOW);
    if (!lib) skip("no libEGL.so.1: %s", dlerror());
    eglGetProcAddress = (PFNEGLGETPROCADDRESSPROC)dlsym(lib, "eglGetProcAddress");
#define LOAD_EGL(name, NAME) if (!(name = (PFNEGL##NAME##PROC)dlsym(lib, #name))) skip("no " #name);
#define LOAD_GL(name, NAME) if (!(name = (PFNGL##NAME##PROC)eglGetProcAddress(#name))) skip("no " #name);
    EGL_CALLS(LOAD_EGL)
    GL_CALLS(LOAD_GL)
#define FIND_GL(name, NAME) name = (PFNGL##NAME##PROC)eglGetProcAddress(#name);
    MORE_GL_CALLS(FIND_GL)
    PFNEGLGETPLATFORMDISPLAYEXTPROC get =
        (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    EGLDisplay d = get ? get(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, 0) : EGL_NO_DISPLAY;
    static const EGLint want[] = {EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE};
    EGLContext c = EGL_NO_CONTEXT;
    if (d != EGL_NO_DISPLAY && eglInitialize(d, 0, 0) && eglBindAPI(EGL_OPENGL_ES_API))
        c = eglCreateContext(d, EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, want);
    if (!c || !eglMakeCurrent(d, EGL_NO_SURFACE, EGL_NO_SURFACE, c)) {
        fail("no context, EGL error 0x%x", eglGetError());
        finish();
    }
    glDisable(GL_DITHER);
    glDepthFunc(GL_LEQUAL);
}

static void end(void) { no_error("the check"); }

int main(int argc, char **argv) {
    for (int i = 0; i < FORMATS; i++) {
        const char *f = formats[i].name;
        add(uploaded, i, "upload-%s", f);
        add(update, i, "update-%s", f);
        add(keep, i, "keep-%s", f);
        add(mesh, i, "mesh-%s", f);
        add(stored, i, "storage-%s", f);
        add(opaque_blend, i, "opaque-%s", f);
        for (int j = 0; j < 4; j++) add(hidden, 4 * i + j, "hidden-%s%s%s", f, j & 2 ? "-depth" : "", j & 1 ? "-keep" : "");
        add(two_targets, i, "mrt2-%s", f);
        add(cube_upload, i, "cube-upload-%s", f);
        add(cube_storage, i, "cube-storage-%s", f);
        add(cube_render, i, "cube-render-%s", f);
        add(cube_copy, i, "cube-copy-%s", f);
        add(readback, i, "read-%s", f);
        add(renderbuffer, i, "readrb-%s", f);
        add(copy, i, "copy-%s", f);
        add(switched, i, "switch-%s", f);
        for (int j = 0; j < BLENDS; j++) add(blended, i * BLENDS + j, "blend-%s-%s", f, blends[j].name);
        add(frames, i, "frames-%s", f);
    }
    for (int i = 0; i < 16; i++) add(own_blending, i, "ownblend-%d", i);
    for (int i = 0; i < UPLOADS; i++) add(types, i, "types-%s", uploads[i].name);
    add(blue_first, 0, "bgra-renderbuffer");
    add(blue_first, 1, "bgra-texture");
    add(cube_blocks, 0, "cube-etc2");
    add(cube_blocks, 1, "cube-etc2-part");
    for (int i = 0; i < 4; i++) add(cube_level, i, "cube-level%d", i);
    for (int i = 0; i < I_KINDS * I_WAYS; i++) add(images, i, "images-%s-%s", image_kinds[i / I_WAYS], image_ways[i % I_WAYS]);
    for (int i = 0; i < I_KINDS * FORMATS; i++) add(image_format, i, "images-%s-%s", image_kinds[i % I_KINDS], formats[i / I_KINDS].name);
    for (int i = 0; i < 8; i++)
        add(image_blocks, i, "images-%s-etc2%s%s", image_kinds[i % 2], i & 2 ? "-defined" : "", i & 4 ? "-part" : "");
    for (int i = 0; i < 6 * F_FORMS; i++)
        add(image_shadow, i, "images-%s-shadow%d%s%s", image_kinds[i % 3 == 2 ? I_FLAT : i % 3], i / 3 % 2 ? 24 : 16, i / 6 ? "-" : "", i / 6 ? lookup_forms[i / 6] : "");
    for (int i = I_KINDS + 1; i < (I_KINDS + 1) * F_FORMS; i++)
        add(image_lookup, i, "images-%s-%s", image_kinds[i % (I_KINDS + 1)], lookup_forms[i / (I_KINDS + 1)]);
    for (int i = 0; i < 4; i++) add(cube_edges, i, "images-cube-edges%d", i);
    for (int i = 0; i < 2 * (I_KINDS + 1); i++) add(image_anywhere, i, "images-%s-%s", image_kinds[i % (I_KINDS + 1)], i > I_KINDS ? "nowhere" : "beside");
    for (int i = 0; i < 2 * I_KINDS * N_CASES; i++)
        add(images_missing, i, "images-%s-missing-%s%s", image_kinds[i % I_KINDS], missing_cases[i / I_KINDS % N_CASES], i / I_KINDS / N_CASES ? "-shadow" : "");
    add(image_state, 0, "images-errors");
    for (int i = 0; i < 2 * FORMATS; i++) add(resolved, i, "msaa-%s%s", formats[i / 2].name, i % 2 ? "-texture" : "");
    for (int i = 0; i < FORMATS; i++) add(fetched, i, "msaa-fetch-%s", formats[i].name);
    add(masked_samples, 0, "msaa-mask");
    add(masked_samples, 1, "msaa-mask-texture");
    add(depth_samples, 0, "msaa-depth");
    add(depth_samples, 1, "msaa-depth-clear");
    add(depth_samples, 2, "msaa-depth-only");
    add(samples_state, 0, "msaa-errors");
    add(level_state, 0, "level-state");
    add(no_images, 0, "empty-one");
    add(no_images, 4, "empty-four");
    for (int i = 0; i < P_WAYS; i++) add(pipelines, i, "pipeline-%s", pipeline_ways[i]);
    add(pipeline_state, 0, "pipeline-errors");
    add(pipeline_compute, 0, "pipeline-compute");
    add(uniform_locations, 0, "locations-program");
    add(uniform_locations, 1, "locations-pipeline");
    add(copy_bits, 0, "copybits-rgba8-srgb8a8");
    add(copy_bits, 1, "copybits-srgb8a8-rgba8");
    add(copy_bits, 2, "copybits-rg16f-rgba8");
    for (int i = 2; i <= 8; i += 2) add(many_textures, i, "textures-3x%d", i);
    add(stencil_faces, 0, "stencil-front");
    add(stencil_faces, 1, "stencil-back");
    for (int i = 1; i <= 6; i += 5) {
        add(clear_pair, i, "clearpair-%d", i);
        add(shared_depth, i, "shareddepth-%d", i);
        add(skipped_depth, i, "skippeddepth-%d", i);
    }
    for (int i = 0; i < READS * DEPTHS; i++)
        if (i % DEPTHS != BUFFER) add(sampled_depth, i, "depthread-%s-%s", reads[i / DEPTHS], depths[i % DEPTHS]);
    for (int i = 0; i < 4 * KEEPS * DEPTHS; i++)
        add(kept_depth, i, "depthkeep-%s-%s-%d", keeps[i / 4 / DEPTHS], depths[i / 4 % DEPTHS], i % 4);
    for (int i = 0; i < 2 * WINDOWS; i++) add(window_depth, i, "window-%s-%d", windows[i / 2], i % 2);
    for (int i = 0; i < 4 * FORMATS; i++) add(patches, i, "patches-%s%s%s", formats[i / 4].name, i & 1 ? "-late" : "", i & 2 ? "-window" : "");
    add(patch_then_indirect, 0, "patches-indirect");
    for (int i = 0; i < BLITS * FORMATS; i++) add(blit_format, i, blits[i % BLITS], formats[i / BLITS].name);
    for (int i = 0; i < 8; i++)
        add(between_levels, i, "%slevels-%s%s", i & 4 ? "draw" : "blit", i & 2 ? "up" : "down", i & 1 ? "-mipmap" : "");
    for (int i = 0; i < 16; i++)
        add(blit_window, i, "blitwindow%s%s%s%s", i & 1 ? "-depth" : "", i & 2 ? "-scissor" : "", i & 4 ? "-turned" : "", i & 8 ? "-srgb" : "");
    for (int i = 0; i < 8; i++)
        add(crowd, i, "crowd-%s%s%s", i & 1 ? "window" : "fbo", i & 2 ? "-busy" : "", i & 4 ? "-leaves" : "");
    add(own_image, 0, "own-color");
    add(own_image, 1, "own-depth");
    for (int i = 0; i < 2 * LEAVES; i++) add(leave, i, "leave-%s%s", leaves[i % LEAVES], i < LEAVES ? "" : "-mrt");
    add(hidden_depth, 0, "hidden-depth");
    add(hidden_depth, 1, "hidden-stencil");
    add(layers, 1, "layers-one");
    add(layers, 3, "layers-three");
    add(layers, 150, "layers-many");
    add(layers, 0, "layers-instances");
    add(vertex_id, 0, "shader-vertexid");
    add(vertex_id, 1, "shader-vertexid-first");
    add(vertex_id, 2, "shader-vertexid-elements");
    add(both_ids, 0, "shader-bothids");
    add(both_ids, 1, "shader-bothids-first");
    add(both_ids, 2, "shader-bothids-strip");
    add(instance_id, 0, "shader-instanceid");
    add(instance_id, 1, "shader-instanceid-elements");
    for (int i = 0; i < 6; i++)
        add(indirect, i, "indirect-%s%s", i & I_REWRITTEN ? "rewritten" : i & I_DISPATCHED ? "dispatched" : "listed", i & 1 ? "-elements" : "");
    for (int i = 0; i < STREAMS; i++) {
        int size = stream_sizes[i / V_WAYS / V_KINDS / V_LAYOUTS], kind = i / V_WAYS % V_KINDS;
        if ((kind == V_STRIP && size > 1) || (i % V_WAYS == V_CLIENTINDEX && (kind == V_ARRAYS || kind == V_STRIP))) continue;
        add(streamed, i, "stream-%s-%s%s-%d", stream_ways[i % V_WAYS], stream_kinds[kind], stream_layouts[i / V_WAYS / V_KINDS % V_LAYOUTS], size);
    }
    for (int i = 0; i < 4; i++) add(patched, i, "stream-patched%s%s", i & 1 ? "-elements" : "", i & 2 ? "-map" : "");
    for (int i = 0; i < 3; i++) add(lasting, i, "stream-lasting%s", i == 2 ? "-zeroed" : i ? "-zeros" : "");
    for (int i = 0; i < 24; i++) add(mixed_parts, i, "part-mixed-%d", i);
    for (int i = 0; i < TEN_WAYS; i++) add(ten_bits, i, "ten-%s", ten_ways[i]);
    for (int i = 0; i < 4 * FORMATS; i++) add(drawn_mipmap, i, "drawnmipmap-%s%s%s", formats[i / 4].name, i & 1 ? "-again" : "", i & 2 ? "-left" : "");
    for (int i = 0; i < 8 * FM_KINDS; i++) add(float_mix, i, "floatmix-%s-%d", mix_kinds[i % FM_KINDS], i / FM_KINDS);
    for (int i = 0; i < FORMATS; i++) add(clear_color, i, "clearcolor-%s", formats[i].name);
    for (int i = 0; i < R_FORMS * R_WAYS * R_SIZES; i++)
        add(rows, i, "row-%s-%s-%d%s%s%s", i & R_FAN ? "fan" : "strip", row_ways[i / R_FORMS % R_WAYS], row_sizes[i / R_FORMS / R_WAYS],
            i & R_FIRST ? "-first" : "", i & R_INSTANCES ? "-instances" : "", i & R_NUMBER ? "-number" : "");
    for (int i = 0; i < SH_KINDS * SH_WAYS; i++) add(shapes, i, "shapes-%s-%s", shape_kinds[i / SH_WAYS].name, shape_ways[i % SH_WAYS]);
    for (int i = 0; i < 3; i++) add(mixed_shapes, i, "shapes-mixed-%s", i == 2 ? "written" : i ? "elements" : "arrays");
    for (int i = 0; i < C_KINDS * C_HOWS; i++) add(few_colors, i, "colors-%s%s", color_kinds[i % C_KINDS], color_hows[i / C_KINDS]);
    static const int change_formats[] = {RGBA8, 1, 2, 4, 5, SRGB, 11};
    for (int i = 0; i < 7 * G_WAYS; i++) add(changed_texture, change_formats[i / G_WAYS] * G_WAYS + i % G_WAYS, "change-%s-%s", formats[change_formats[i / G_WAYS]].name, change_ways[i % G_WAYS]);
    for (int i = 0; i < T_FORMATS * T_WAYS; i++) add(atlas_changed, i, "atlas-%s-%s", atlas_formats[i / T_WAYS].name, atlas_ways[i % T_WAYS]);
    for (int i = 0; i < BIND_WAYS; i++) add(bindings, i, "bindings-%s", binding_ways[i]);
    for (int i = 0; i < INTEGER_TYPES * 2; i++) add(integer_vertices, i, "integers-%s-%s", integer_types[i / 2].name, i % 2 ? "indexed" : "plain");
    for (int i = 0; i < I_SHAPES; i++) add(integer_shapes, i, "integers-%s", integer_shapes_names[i]);
    for (int i = 0; i < INTEGER_INPUTS; i++) add(integer_input, i, "integers-%s", integer_inputs[i].name);
    add(program_uniforms, 0, "program-uniforms");
    add(fence_state, 0, "fence-poll");
    add(fence_state, 1, "fence-wait");
    add(empty_main, 0, "shader-emptymain");
    add(empty_main, 1, "shader-onlydiscard");
    add(empty_main, 2, "shader-masked");
    add(empty_main, 3, "shader-masked-discard");
    for (int i = 1; i <= 3; i++) add(narrow_output, i, "shader-output%d", i);
    for (int i = 0; i < 3; i++) add(point_size, i, "shader-pointsize%d", i);
    for (int i = 0; i < 4; i++) add(one_level, i, "onelevel-%s-%s", i & 1 ? "smaller" : "larger", i & 2 ? "linear" : "nearest");
    for (int i = 0; i < 13; i++) add(compiles, i, "shader-form%d", i);
    for (int i = 0; i < 2 * SLOPES; i++) add(derivatives, i, "%s-derivative%d", i < SLOPES ? "shader" : "window", i % SLOPES);
    for (int i = 0; i < 2 * Z_FORMS; i++) add(spilled, i, "spill-%s-%s", spill_forms[i / 2], i & 1 ? "vertex" : "pixel");
    for (int i = 0; i < 4 * Y_HOWS * Y_KINDS; i++)
        add(large_mesh, i, "largemesh-%s-%s%s%s", large_hows[i / 4 % Y_HOWS], large_kinds[i / 4 / Y_HOWS], i & 1 ? "-culled" : "",
            i & 2 ? "-many" : "");
    for (int i = 0; i < J_WAYS; i++) add(attached, i, "attach-%s", attach_ways[i]);
    for (int i = 0; i < B_EVENTS * B_LAYOUTS; i++) add(drawn_in_parts, i, "part-%s-%s", batch_events[i % B_EVENTS], batch_layouts[i / B_EVENTS]);
    for (int i = 0; i < K_SHAPES * K_PARTS; i++) add(skipped_part, i, "skip-%s-%s", skip_shapes[i / K_PARTS], skip_parts[i % K_PARTS]);
    for (int i = 0; i < 2 * WRITES; i++) add(stale, i, "stale-%s%s", writes[i % WRITES], i < WRITES ? "" : "-flush");

    for (int i = 0; i < 8; i++)
        add(visible, i, "samples-%s%s%s", i & 4 ? "window" : "fbo", i & 1 ? "-polled" : "", i & 2 ? "-large" : "");
    for (int i = 0; i < 4; i++) add(sparse, i, "sparse%s%s", i & 1 ? "-instances" : "", i & 2 ? "-changed" : "");
    for (int i = 0; i < KINDS; i++) add(uniforms, i, "uniforms-%s", kinds[i]);
    for (int i = 0; i < 6; i++) add(short_block, i, "uniforms-short-%s%s", i % 3 == 2 ? "none" : i % 3 ? "range" : "buffer", i < 3 ? "" : "-dispatch");
    for (int i = 0; i < W_KINDS; i++) add(flat_words, i, "words-%s", word_kinds[i]);
    for (int i = 0; i < 3 * HALF_KINDS; i++) add(coarse, i, "coarse-%s%s", coarse_kinds[i / 3], (const char *[]){"", "-instances", "-indexed"}[i % 3]);
    for (int i = 0; i < 2 * BIT_FUNCTIONS; i++) add(bit_function, i, "bits-%s%s", bit_functions[i % BIT_FUNCTIONS].name, i < BIT_FUNCTIONS ? "" : "-vertex");
    for (int i = 0; i < CAPTURES; i++) add(capture, i, "capture-%s", captures[i].name);
    for (int i = 1; i < 2 * CAP_WAYS; i++)
        if (i % CAP_WAYS) add(capture, CAPTURES + i, "capture-%s-%s", capture_ways[i % CAP_WAYS], i < CAP_WAYS ? "floats" : "integers");
    add(capture_chain, 0, "capture-chain");
    add(capture_chain, 1, "capture-chain-drawn");
    add(capture_names, 0, "capture-names");
    for (int i = 0; i < FROM_WAYS; i++) add(capture_from, i, "capture-from-%s", (const char *[]){"mapped", "often", "fixed", "buffers"}[i]);
    add_compute();
    add_integers();
    add_floats();
    add_signed();
    add_images();
    add_blocks();
    add_colors();
    add_vertices();
    add_counters();
    add_layers();
    add_stencils();
    add_copies();
    add_depths();
    add_raw_samples();
    add_programs();
    add_extensions();
    add_settled();
    add_clients();
    add_levels();
    add(facing, 0, "sides");
    add(facing, 1, "sides-clockwise");
    add(facing, 2, "sides-point");
    add(helpers, 0, "helper-pixels");
    for (int i = 1; i <= PAIRS; i++) {
        add(together, i * 2, "together-varyings%d", i);
        add(together, i * 2 + 1, "together-attributes%d", i);
    }
    for (int i = 0; i < MANY; i++) add(many, i, "many-%s", many_names[i]);
    for (int i = FEWEST; i <= MOST; i++) {
        add(many, i * MANY + M_BUFFERS, "attributes-%d", i);
        add(many, i * MANY + M_ELEMENTS, "attributes-%d-elements", i);
        add(many, i * MANY + M_POINTS, "attributes-%d-points", i);
        add(many, i * MANY + M_LINES, "attributes-%d-lines", i);
    }
    for (int i = 0; i < VERTEX_TEXTURES; i++) add(vertex_texture, i, "vertextexture-%s", vertex_textures[i]);
    for (int i = 0; i < PIXELS; i++) add(pixel_coord, i, "pixel-%s", pixels_of[i]);
    for (int i = 0; i < 4 * CHANGES; i++)
        if (i % 4 > 1 || i / 4 < X_BLOCK || i / 4 > X_BLOCKDATA)
            add(alike, i, "alike-%s%s%s", changes[i / 4], i & 1 ? "-elements" : "", i & 2 ? "-block" : "");
    for (int i = 4; i <= 32; i += i < 16 ? 4 : 8) add(many_waits, i, "waits-%d", i);
    add(no_descriptors, 0, "hard-descriptors");
    add(no_descriptors, 1, "hard-descriptors-finish");
    add(interrupted, 150, "hard-signals");
    add(stopped, 6, "hard-stopped");
    add(turns, 0, "turns-direct");
    add(turns, 1, "turns-release");
    add(turns, 2, "turns-destroy");
    add(turns, 3, "turns-many");
    add(shared_texture, 0, "hard-shared");
    add(shared_texture, 1, "hard-shared-finish");
    return run_checks(argc, argv, start, end);
}
