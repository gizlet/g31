/* Fixed and programmable color zero, after texturing and before depth,
 * stencil, occlusion and color writes. See gl-probe.h for isolated providers. */
#define PROBE_NAME "legacy alpha"
#define PROBE_SCENES 1
#include "gl-probe.h"

enum {
    ALPHA_TEST = 0x0bc0, ALPHA_FUNC = 0x0bc1, ALPHA_REF = 0x0bc2,
    COMPILE_LIST = 0x1300, QUADS = 7, VERTEX_ARRAY = 0x8074
};
typedef void (*alpha_fn)(GLenum, GLfloat);
typedef void (*enum_fn)(GLenum);
typedef void (*color_fn)(GLfloat, GLfloat, GLfloat, GLfloat);
typedef void (*vertex_fn)(GLfloat, GLfloat, GLfloat);
typedef void (*pointer_fn)(GLint, GLenum, GLsizei, const void *);
typedef GLuint (*gen_fn)(GLsizei);
typedef void (*new_fn)(GLuint, GLenum);
typedef void (*call_fn)(GLuint);
typedef void (*delete_fn)(GLuint, GLsizei);

static bool rejected(bool reference)
{
    glEnable(ALPHA_TEST);
    TEST(glGetError() == GL_INVALID_ENUM);
    /* llvmpipe 25.0.7 still returns GL_ALWAYS for this inactive token
     * in a core context. G31 must reject the query and preserve output. */
    if (reference)
        return true;
    GLint sentinel = -71;
    glGetIntegerv(ALPHA_FUNC, &sentinel);
    const GLenum error = glGetError();
    if (error != GL_INVALID_ENUM || sentinel != -71) {
        fprintf(stderr, "GL_ALPHA_TEST_FUNC error=0x%x value=%d (initial -71)\n", error, sentinel);
        return false;
    }
    CHECK_GL();
    return true;
}

static bool explicit_desktop(void)
{
    EGLDisplay d = eglGetCurrentDisplay();
    EGLContext owner = eglGetCurrentContext();
    EGLSurface draw = eglGetCurrentSurface(EGL_DRAW), read = eglGetCurrentSurface(EGL_READ);
    EGLint id, count;
    EGLConfig cfg;
    TEST(eglQueryContext(d, owner, EGL_CONFIG_ID, &id));
    const EGLint match[] = {EGL_CONFIG_ID, id, EGL_NONE};
    TEST(eglChooseConfig(d, match, &cfg, 1, &count) && count == 1);
    const EGLint request[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    EGLContext modern = eglCreateContext(d, cfg, EGL_NO_CONTEXT, request);
    TEST(modern != EGL_NO_CONTEXT);
    bool ok = eglMakeCurrent(d, draw, read, modern) && rejected(false);
    if (ok) {
        alpha_fn alpha = (alpha_fn)eglGetProcAddress("glAlphaFunc");
        if (alpha) alpha(GL_GREATER, 0.25f);
        ok = alpha && glGetError() == GL_INVALID_OPERATION;
    }
    TEST(eglMakeCurrent(d, draw, read, owner));
    TEST(eglDestroyContext(d, modern));
    TEST(ok);
    puts("G31 explicit 3.1 rejected legacy alpha");
    return true;
}

static void clear(void)
{
    glClearColor(0, 0, 1, 1);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT | GL_STENCIL_BUFFER_BIT);
}

static bool pixels(const char *pass, unsigned lane)
{
    GLubyte image[SIDE * SIDE][4];
    glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, image);
    CHECK_GL();
    for (unsigned i = 0; i < SIDE * SIDE; ++i) {
        for (unsigned j = 0; j < 3; ++j) {
            if (image[i][j] == (lane == j ? 255 : 0))
                continue;
            fprintf(stderr, "%s pixel %u,%u expected lane %u got %u/%u/%u/%u\n", pass,
                    i % SIDE, i / SIDE, lane, image[i][0], image[i][1], image[i][2], image[i][3]);
            return false;
        }
    }
    return true;
}

static bool programmable(alpha_fn alpha)
{
    static const GLfloat v[] = {
        -1,-1,0,1, 1,-1,0,1, 1,1,0,1,
        -1,-1,0,1, 1, 1,0,1,-1,1,0,1
    };
    const char *vs = "#version 120\nvoid main(){gl_Position=ftransform();}";
    const char *fs = "#version 120\nuniform vec4 tint;void main(){gl_FragColor=tint;}";
    pointer_fn vertex = (pointer_fn)eglGetProcAddress("glVertexPointer");
    enum_fn enable = (enum_fn)eglGetProcAddress("glEnableClientState");
    enum_fn disable = (enum_fn)eglGetProcAddress("glDisableClientState");
    TEST(vertex && enable && disable);
    GLuint p = glCreateProgram();
    TEST(p && shader_source(p, GL_VERTEX_SHADER, COMPAT, 1, &vs) &&
         shader_source(p, GL_FRAGMENT_SHADER, COMPAT, 1, &fs) && link_stages(p, COMPAT, false));
    GLint tint = glGetUniformLocation(p, "tint");
    TEST(tint >= 0);
    vertex(4, GL_FLOAT, 0, v);
    enable(VERTEX_ARRAY);
    alpha(GL_GREATER, 0.5f);
    clear();
    glUniform4f(tint, 1, 0, 0, 0.5f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    TEST(pixels("uniform equal", 2));
    glUniform4f(tint, 0, 1, 0, 0.75f);
    glDrawArrays(GL_TRIANGLES, 0, 6);
    TEST(pixels("uniform above", 1));
    disable(VERTEX_ARRAY);
    glUseProgram(0);
    glDeleteProgram(p);
    CHECK_GL();
    return true;
}

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    (void)scene;
    if (profile != COMPAT)
        return rejected(reference);
    if (!reference)
        TEST(explicit_desktop());
    alpha_fn alpha = (alpha_fn)eglGetProcAddress("glAlphaFunc");
    gen_fn gen = (gen_fn)eglGetProcAddress("glGenLists");
    new_fn open = (new_fn)eglGetProcAddress("glNewList");
    void (*close)(void) = eglGetProcAddress("glEndList");
    call_fn call = (call_fn)eglGetProcAddress("glCallList");
    delete_fn destroy = (delete_fn)eglGetProcAddress("glDeleteLists");
    enum_fn begin = (enum_fn)eglGetProcAddress("glBegin");
    void (*end)(void) = eglGetProcAddress("glEnd");
    color_fn color = (color_fn)eglGetProcAddress("glColor4f");
    vertex_fn vertex = (vertex_fn)eglGetProcAddress("glVertex3f");
    TEST(alpha && gen && open && close && call && destroy && begin && end && color && vertex);
    TEST(!glIsEnabled(ALPHA_TEST) && integer(ALPHA_FUNC, GL_ALWAYS));
    GLfloat value = -1;
    alpha(GL_EQUAL, 2);
    glGetFloatv(ALPHA_REF, &value);
    TEST(value == 1);
    alpha(GL_NOTEQUAL, -1);
    glGetFloatv(ALPHA_REF, &value);
    TEST(value == 0);
    alpha(0x0208, 0.25f);
    TEST(glGetError() == GL_INVALID_ENUM && integer(ALPHA_FUNC, GL_NOTEQUAL));
    GLuint fb, rb[2], query, tex;
    glGenFramebuffers(1, &fb);
    glBindFramebuffer(GL_FRAMEBUFFER, fb);
    glGenRenderbuffers(2, rb);
    for (int i = 0; i < 2; i++) {
        glBindRenderbuffer(GL_RENDERBUFFER, rb[i]);
        glRenderbufferStorage(GL_RENDERBUFFER, i ? GL_DEPTH24_STENCIL8 : GL_RGBA8, SIDE, SIDE);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, i ? GL_DEPTH_STENCIL_ATTACHMENT : GL_COLOR_ATTACHMENT0,
                                  GL_RENDERBUFFER, rb[i]);
    }
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE);
    glViewport(0, 0, SIDE, SIDE);
    glDisable(GL_DITHER);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    GLuint id = gen(4);
    TEST(id);
    /* Only ENABLE and CURRENT. Do not depend on the COLOR_BUFFER group
     * or on glClearColor/glClear inside a display list. */
    enum { STACK_DEPTH = 0xbb0, STACK_MAX = 0xd35, ENABLE = 0x2000, CURRENT = 1,
           CURRENT_COLOR = 0xb00, CURRENT_TEX = 0xb03 };
    enum_fn push = (enum_fn)eglGetProcAddress("glPushAttrib");
    void (*pop)(void) = eglGetProcAddress("glPopAttrib");
    typedef void (*coord_fn)(GLenum, GLfloat, GLfloat);
    coord_fn coord = (coord_fn)eglGetProcAddress("glMultiTexCoord2f");
    TEST(push && pop && coord && integer(STACK_DEPTH, 0));
    GLint max_depth = 0;
    glGetIntegerv(STACK_MAX, &max_depth);
    TEST(max_depth >= 16 && max_depth <= 1024);
    pop();
    TEST(glGetError() == GL_STACK_UNDERFLOW && integer(STACK_DEPTH, 0));
    for (GLint i = 0; i < max_depth; i++) push(CURRENT);
    push(ENABLE);
    TEST(glGetError() == GL_STACK_OVERFLOW && integer(STACK_DEPTH, max_depth));
    for (GLint i = 0; i < max_depth; i++) pop();
    TEST(integer(STACK_DEPTH, 0));
    open(id + 3, COMPILE_LIST);
    push(CURRENT | ENABLE);
    glDisable(GL_DEPTH_TEST);
    glEnable(ALPHA_TEST);
    glEnable(GL_BLEND);
    alpha(GL_GREATER, 0.75f);
    color(0,0,1,1);
    glActiveTexture(GL_TEXTURE1);
    glEnable(GL_TEXTURE_2D);
    coord(GL_TEXTURE1,1,1);
    close();
    TEST(integer(STACK_DEPTH, 0) && glIsEnabled(GL_DEPTH_TEST));
    TEST(!glIsEnabled(ALPHA_TEST) && !glIsEnabled(GL_BLEND));
    TEST(integer(ALPHA_FUNC, GL_NOTEQUAL) && integer(GL_ACTIVE_TEXTURE, GL_TEXTURE0));
    color(0,1,0,0.5f);
    coord(GL_TEXTURE1,0.25f,0.75f);
    call(id + 3);
    TEST(integer(STACK_DEPTH, 1) && !glIsEnabled(GL_DEPTH_TEST));
    TEST(glIsEnabled(ALPHA_TEST) && glIsEnabled(GL_BLEND));
    TEST(integer(GL_ACTIVE_TEXTURE, GL_TEXTURE1) && glIsEnabled(GL_TEXTURE_2D));
    /* Verify that the list set both attributes before saving them again.
     * Keep the nested restoration checks independent of deferred updates. */
    GLfloat got[4];
    glGetFloatv(CURRENT_TEX, got);
    TEST(got[0] == 1 && got[1] == 1 && got[2] == 0 && got[3] == 1);
    glGetFloatv(CURRENT_COLOR, got);
    TEST(got[0] == 0 && got[1] == 0 && got[2] == 1 && got[3] == 1);
    push(CURRENT);
    color(1,0,1,1);
    pop();
    glGetFloatv(CURRENT_COLOR, got);
    TEST(got[0] == 0 && got[1] == 0 && got[2] == 1 && got[3] == 1);
    pop();
    TEST(integer(STACK_DEPTH, 0) && glIsEnabled(GL_DEPTH_TEST));
    TEST(!glIsEnabled(ALPHA_TEST) && !glIsEnabled(GL_BLEND));
    TEST(integer(GL_ACTIVE_TEXTURE, GL_TEXTURE1) && !glIsEnabled(GL_TEXTURE_2D));
    glGetFloatv(CURRENT_TEX, got);
    TEST(got[0] == 0.25f && got[1] == 0.75f && got[2] == 0 && got[3] == 1);
    glGetFloatv(CURRENT_COLOR, got);
    TEST(got[0] == 0 && got[1] == 1 && got[2] == 0 && got[3] == 0.5f);
    TEST(integer(ALPHA_FUNC, GL_GREATER));
    glGetFloatv(ALPHA_REF, &value);
    TEST(value == 0.75f);
    glActiveTexture(GL_TEXTURE0);
    alpha(GL_NOTEQUAL, 0);
    CHECK_GL();
    printf("stack ENABLE+CURRENT depth=%d replay=1 nested=1 units=2 raised=overflow/underflow\n", max_depth);
    for (unsigned i = 0; i < 2; i++) {
        GLfloat z = i ? 0.5f : -0.5f;
        open(id + i, COMPILE_LIST);
        begin(QUADS);
        vertex(-1, -1, z); vertex(1, -1, z); vertex(1, 1, z); vertex(-1, 1, z);
        end();
        close();
    }
    open(id + 2, COMPILE_LIST);
    glEnable(ALPHA_TEST);
    alpha(GL_GREATER, 0.5f);
    call(id);
    close();
    TEST(!glIsEnabled(ALPHA_TEST) && integer(ALPHA_FUNC, GL_NOTEQUAL));
    clear();
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_ALWAYS, 1, 255);
    glStencilOp(GL_KEEP, GL_KEEP, GL_REPLACE);
    color(1, 0, 0, 0.5f);
    glGenQueries(1, &query);
    glBeginQuery(GL_SAMPLES_PASSED, query);
    call(id + 2);
    glEndQuery(GL_SAMPLES_PASSED);
    GLuint samples = ~0u;
    glGetQueryObjectuiv(query, GL_QUERY_RESULT, &samples);
    TEST(samples == 0 && glIsEnabled(ALPHA_TEST) && integer(ALPHA_FUNC, GL_GREATER));
    TEST(pixels("list rejected", 2));
    glStencilFunc(GL_EQUAL, 0, 255);
    color(0, 1, 0, 1);
    glBeginQuery(GL_SAMPLES_PASSED, query);
    call(id + 1);
    glEndQuery(GL_SAMPLES_PASSED);
    glGetQueryObjectuiv(query, GL_QUERY_RESULT, &samples);
    TEST(samples == SIDE * SIDE && pixels("depth and stencil preserved", 1));
    glDisable(GL_STENCIL_TEST);
    color(1, 0, 0, 0.5f);
    const bool accept[8] = { false, false, true, true, false, false, true, true };
    for (unsigned i = 0; i < 8; i++) {
        clear();
        alpha(GL_NEVER + i, 0.5f);
        call(id);
        if (!pixels("equality", accept[i] ? 0 : 2)) {
            fprintf(stderr, "comparison 0x%x\n", GL_NEVER + i);
            return false;
        }
    }
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    const GLubyte white[4] = {255,255,255,64};
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, white);
    glEnable(GL_TEXTURE_2D);
    color(1, 0, 0, 1);
    clear();
    alpha(GL_GREATER, 0.5f);
    call(id);
    TEST(pixels("texture rejected", 2));
    alpha(GL_GREATER, 0.1f);
    call(id);
    TEST(pixels("texture passed", 0));
    glDisable(GL_TEXTURE_2D);
    TEST(programmable(alpha));
    glDisable(ALPHA_TEST);
    destroy(id, 4);
    glDeleteTextures(1, &tex);
    glDeleteQueries(1, &query);
    glDeleteRenderbuffers(2, rb);
    glDeleteFramebuffers(1, &fb);
    CHECK_GL();
    puts("legacy alpha comparisons=8 samples=0/256 depth=kept stencil=kept texture=2 glsl=2");
    return true;
}
