/* Run against an isolated Xvfb server. A successful discovery test has
 * no GPU and must never claim a direct G31 screen or a passing render. */
#include <assert.h>
#include <dlfcn.h>
#include <glvnd/libglxabi.h>
#include <GL/glx.h>
#include <stdint.h>
#include <stdio.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#define LOOKUP(name) __typeof__(&name) p_##name = (__typeof__(&name))i.getProcAddress((const GLubyte *)#name); assert(p_##name)
_Static_assert(sizeof(XVisualInfo) == 64, "XVisualInfo");
_Static_assert(sizeof(__GLXapiImports) == 72, "GLVND GLX imports");
_Static_assert(offsetof(__GLXapiExports,removeVendorFBConfigMapping)==64,"GLVND config release");

static unsigned released=0;
static void remove_config(Display *d, GLXFBConfig config) {
    assert(d && config);
    ++released;
}

int main(void) {
    void *so = dlopen("libGLX_g31.so.0", RTLD_NOW | RTLD_LOCAL);
    if (!so) { fprintf(stderr,"%s\n",dlerror()); return 1; }
    __PFNGLXMAINPROC start = (__PFNGLXMAINPROC)dlsym(so, "__glx_Main");
    __GLXapiImports i = {0};
    __GLXapiExports e = {0};
    e.removeVendorFBConfigMapping=remove_config;
    assert(start && start(GLX_VENDOR_ABI_VERSION, &e, (__GLXvendorInfo *)&e, &i));
    LOOKUP(glXGetClientString);
    LOOKUP(glXQueryServerString);
    LOOKUP(glXGetFBConfigs);
    LOOKUP(glXGetFBConfigAttrib);
    LOOKUP(glXChooseFBConfig);
    LOOKUP(glXGetVisualFromFBConfig);
    LOOKUP(glXChooseVisual);
    LOOKUP(glXGetConfig);
    const char *required[]={
        "glXChooseVisual","glXCopyContext","glXCreateContext","glXCreateGLXPixmap",
        "glXDestroyContext","glXDestroyGLXPixmap","glXGetConfig","glXIsDirect",
        "glXMakeCurrent","glXSwapBuffers","glXUseXFont","glXWaitGL","glXWaitX",
        "glXQueryServerString","glXGetClientString","glXQueryExtensionsString",
        "glXChooseFBConfig","glXCreateNewContext","glXCreatePbuffer","glXCreatePixmap",
        "glXCreateWindow","glXDestroyPbuffer","glXDestroyPixmap","glXDestroyWindow",
        "glXGetFBConfigAttrib","glXGetFBConfigs","glXGetSelectedEvent","glXGetVisualFromFBConfig",
        "glXMakeContextCurrent","glXQueryContext","glXQueryDrawable","glXSelectEvent",
        "glCreateShader","glShaderSource","glCompileShader","glGetError",
        "glDrawBuffers","glReadBuffer","glClearBufferfv","glBlitFramebuffer",
        "glEnablei","glDisablei","glIsEnabledi","glColorMaski","glGetBooleani_v",
        "glGetIntegeri_v","glBindFragDataLocation","glGetFragDataLocation",
        "glLogicOp","glBlendColor","glGetFragDataIndex","glBindFragDataLocationIndexed",
        "glTransformFeedbackVaryings","glGetTransformFeedbackVarying",
        "glBeginTransformFeedback","glEndTransformFeedback","glBindBufferBase","glBindBufferRange",
        "glGetInteger64i_v","glGenQueries","glBeginQuery","glEndQuery","glGetQueryObjectuiv",
        "glGetInteger64v","glQueryCounter","glGetQueryiv","glGetQueryObjectiv",
        "glGetQueryObjecti64v","glGetQueryObjectui64v","glDeleteQueries","glIsQuery",
        "glDrawArrays","glDrawArraysInstanced","glDrawArraysInstancedARB",
        "glDrawElements","glDrawElementsInstanced","glDrawElementsInstancedARB",
        "glDrawElementsBaseVertex","glDrawElementsInstancedBaseVertex",
        "glDrawRangeElements","glDrawRangeElementsBaseVertex",
        "glMultiDrawArrays","glMultiDrawElements","glMultiDrawElementsBaseVertex",
        "glPrimitiveRestartIndex","glMapBufferRange","glUnmapBuffer","glFlush","glFinish",
        "glLineWidth","glPointSize","glPointParameteri","glProvokingVertex","glPolygonOffset",
        "glCompressedTexImage2D","glCompressedTexSubImage2D","glGetCompressedTexImage",
        "glPolygonMode","glEdgeFlag","glEdgeFlagv","glEdgeFlagPointer",
        "glXCreateContextAttribsARB","glBindFramebuffer","glBindFramebufferEXT",
        "glEGLImageTargetTexture2DOES","glEGLImageTargetRenderbufferStorageOES"
    };
    for(size_t j=0;j<sizeof(required)/sizeof(*required);j++)
        assert(i.getProcAddress((const GLubyte *)required[j]));
    unsigned expected=0;
    uintptr_t old[2]={0,0};
    for(int round=0;round<3;round++) {
        Display *d=XOpenDisplay(NULL);
        assert(d && ScreenCount(d)==2);
        assert(!strcmp(p_glXGetClientString(d, GLX_VENDOR),"G31"));
        for(int s=0;s<ScreenCount(d);s++) {
            assert(!i.isScreenSupported(d,s));
            const char *server=p_glXQueryServerString(d,s,GLX_VENDOR);
            assert(server && *server);
            int n=0;
            GLXFBConfig *all=p_glXGetFBConfigs(d,s,&n);
            assert(all && n>0);
            if(old[s]) {
                int rejected=0;
                assert((uintptr_t)all[0]!=old[s]);
                assert(p_glXGetFBConfigAttrib(d,(GLXFBConfig)old[s],GLX_FBCONFIG_ID,&rejected)!=0);
            }
            old[s]=(uintptr_t)all[0];
            expected+=(unsigned)n;
            int again=0;
            GLXFBConfig *dup=p_glXGetFBConfigs(d,s,&again);
            assert(dup && n==again && dup[0]==all[0]);
            int id=0;
            assert(!p_glXGetFBConfigAttrib(d,all[0],GLX_FBCONFIG_ID,&id));
            assert(id>0 && (uintptr_t)all[0]!=(uint32_t)id);
            int attrs[]={GLX_FBCONFIG_ID,id,None};
            int n2=0;
            GLXFBConfig *by_id=p_glXChooseFBConfig(d,s,attrs,&n2);
            assert(by_id && n2==1 && by_id[0]==all[0]);
            int old[]={GLX_RGBA,GLX_DOUBLEBUFFER,GLX_DEPTH_SIZE,16,None};
            XVisualInfo *vi=p_glXChooseVisual(d,s,old);
            assert(vi && vi->screen==s);
            int depth=0;
            assert(!p_glXGetConfig(d,vi,GLX_DEPTH_SIZE,&depth) && depth>=16);
            XFree(vi);
            int found=0;
            for(int j=0;j<n && !found;j++) {
                vi=p_glXGetVisualFromFBConfig(d,all[j]);
                if(vi){assert(vi->screen==s);found=1;XFree(vi);}
            }
            assert(found);
            printf("round=%d screen=%d glx=%s configs=%d depth=%d\n",round,s,server,n,depth);
            XFree(all);XFree(dup);XFree(by_id);
        }
        assert(!i.isScreenSupported(d,2));
        XCloseDisplay(d);
        assert(released==expected);
    }
    dlclose(so);
    return 0;
}
