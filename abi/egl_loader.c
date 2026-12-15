// System libEGL only. Exercise GLVND discovery without an attached GPU.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <link.h>
#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#include <limits.h>

#define REQUIRE(x) do { if (!(x)) {fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); return 1;} } while (0)
typedef const char *(*Query)(void *, int);
typedef void *(*Create)(uint32_t, void *, const intptr_t *);
typedef void *(*CreateExt)(uint32_t, void *, const int32_t *);
typedef void *(*Lookup)(const char *);
typedef unsigned (*Terminate)(void *);

struct check { const char *dir; int core, vendor, unexpected; };
static int loaded(struct dl_phdr_info *info, size_t size, void *data) {
    (void)size;
    struct check *state = data;
    const char *name = strrchr(info->dlpi_name, '/');
    name = name ? name+1 : info->dlpi_name;
    if (!strcmp(name,"libg31_core.so.1")) state->core++;
    else if (!strcmp(name,"libEGL_g31.so.0")) state->vendor++;
    else {
        if (strstr(name,"libEGL_") || strstr(name,"gallium") || strstr(name,"_dri.so"))
            state->unexpected++;
        return 0;
    }
    char path[PATH_MAX], actual[PATH_MAX], expected[PATH_MAX];
    int n = snprintf(path,sizeof(path),"%s/%s",state->dir,name);
    if (n < 0 || (size_t)n>=sizeof(path) || !realpath(path,expected) ||
        !realpath(info->dlpi_name,actual) || strcmp(actual,expected)) state->unexpected++;
    return 0;
}
static int token(const char *s, const char *key) {
    if (!s) return 0;
    size_t n=strlen(key);
    for (const char *p=s; (p=strstr(p,key))!=NULL; p+=n)
        if ((p==s || p[-1]==' ') && (p[n]==' ' || !p[n])) return 1;
    return 0;
}
int main(int argc, char **argv) {
    REQUIRE(argc==2);
    void *lib=dlopen("libEGL.so.1",RTLD_NOW|RTLD_LOCAL);
    REQUIRE(lib);
    Query query=(Query)dlsym(lib,"eglQueryString");
    Lookup lookup=(Lookup)dlsym(lib,"eglGetProcAddress");
    Create create=(Create)dlsym(lib,"eglGetPlatformDisplay");
    Terminate terminate=(Terminate)dlsym(lib,"eglTerminate");
    REQUIRE(query && lookup && create && terminate);
    const char *ext=query(NULL,0x3055);
    fprintf(stderr,"GLVND client extensions %s\n",ext?ext:"(null)");
    REQUIRE(token(ext,"EGL_EXT_client_extensions"));
    REQUIRE(token(ext,"EGL_EXT_platform_base"));
    REQUIRE(token(ext,"EGL_KHR_platform_gbm"));
    REQUIRE(token(ext,"EGL_MESA_platform_surfaceless"));
    struct check state={.dir=argv[1]};
    dl_iterate_phdr(loaded,&state);
    REQUIRE(state.vendor==1 && state.core==1 && !state.unexpected);
    const char *mrt[]={
        "glDrawBuffers","glReadBuffer","glClearBufferfv","glBlitFramebuffer",
        "glEnablei","glDisablei","glIsEnabledi","glColorMaski",
        "glGetBooleani_v","glGetIntegeri_v","glGetFragDataLocation",
        "glLogicOp","glBlendColor","glGetFragDataIndex","glBindFragDataLocationIndexed",
        "glBlendFunci","glBlendFuncSeparatei","glBlendEquationi","glBlendEquationSeparatei",
        "glBlendBarrier","glTransformFeedbackVaryings","glGetTransformFeedbackVarying",
        "glBeginTransformFeedback","glEndTransformFeedback","glPauseTransformFeedback",
        "glResumeTransformFeedback","glBindTransformFeedback","glGenTransformFeedbacks",
        "glIsTransformFeedback","glDeleteTransformFeedbacks","glBindBufferRange",
        "glBindBufferBase","glGenQueries","glBeginQuery","glEndQuery",
        "glGetQueryiv","glGetQueryObjectuiv","glPrimitiveRestartIndex",
        "glLineWidth","glPointSize","glPointParameteri","glProvokingVertex",
        "glPolygonOffset","glCompressedTexImage2D","glCompressedTexSubImage2D","glGetCompressedTexImage",
        "glPolygonMode","glPatchParameteri","glEdgeFlag","glEdgeFlagv","glEdgeFlagPointer"
    };
    for(size_t i=0;i<sizeof(mrt)/sizeof(*mrt);i++) REQUIRE(lookup(mrt[i]));
    CreateExt legacy=(CreateExt)lookup("eglGetPlatformDisplayEXT");
    REQUIRE(legacy && lookup("eglCreatePlatformWindowSurfaceEXT") &&
        lookup("eglCreatePlatformPixmapSurfaceEXT"));
    const int32_t narrow[]={0x3038};
    const intptr_t wide[]={0x3038};
    void *a=legacy(0x31dd,NULL,narrow);
    REQUIRE(a && create(0x31dd,NULL,wide)==a);
    REQUIRE(!create(0x31d7,(void *)(uintptr_t)0x1234,wide));
    REQUIRE(terminate(a));
    REQUIRE(dlclose(lib)==0);
    return 0;
}
