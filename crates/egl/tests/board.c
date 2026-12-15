/* Public-loader diagnostic. Only invoke with a dedicated G31 render file
 * and explicit --submit. No KMS changes, no software fallback or baseline
 * update. A pass demonstrates only these operations, never conformance. */
#define _GNU_SOURCE
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <fcntl.h>
#include <gbm.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define CHECK(call) do { if (!(call)) { \
    fprintf(stderr,"failed %s line %d EGL 0x%x GL 0x%x\n",#call,__LINE__,eglGetError(),glGetError()); \
    return 1; } } while(0)
#define LOOKUP(T,fn,api) T fn = (T)eglGetProcAddress(#api); CHECK(fn)
enum { SIDE = 16, STRIDE = SIDE*4 };

static int color(const uint8_t expected[4]) {
    uint8_t pixels[STRIDE*SIDE] = {0};
    glReadPixels(0,0,SIDE,SIDE,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
    CHECK(glGetError()==GL_NO_ERROR);
    for (size_t i=0;i<sizeof(pixels);i+=4) CHECK(memcmp(expected,pixels+i,4)==0);
    return 0;
}

static int native_fences(EGLDisplay d) {
    LOOKUP(PFNEGLCREATESYNCKHRPROC,create,eglCreateSyncKHR);
    LOOKUP(PFNEGLDESTROYSYNCKHRPROC,destroy,eglDestroySyncKHR);
    LOOKUP(PFNEGLCLIENTWAITSYNCKHRPROC,wait,eglClientWaitSyncKHR);
    LOOKUP(PFNEGLWAITSYNCKHRPROC,server,eglWaitSyncKHR);
    LOOKUP(PFNEGLDUPNATIVEFENCEFDANDROIDPROC,duplicate,eglDupNativeFenceFDANDROID);
    EGLSyncKHR a=create(d,EGL_SYNC_NATIVE_FENCE_ANDROID,NULL);
    CHECK(a);
    CHECK(duplicate(d,a)==-1 && eglGetError()==EGL_BAD_PARAMETER);
    glFlush();
    int fd=duplicate(d,a),second=duplicate(d,a);
    CHECK(fd>=0 && second>=0 && fd!=second);
    close(second);
    EGLint attrs[]={EGL_SYNC_NATIVE_FENCE_FD_ANDROID,fd,EGL_NONE};
    EGLSyncKHR b=create(d,EGL_SYNC_NATIVE_FENCE_ANDROID,attrs);
    CHECK(b);
    CHECK(destroy(d,a));
    CHECK(server(d,b,0));
    CHECK(wait(d,b,0,5000000000ULL)==EGL_CONDITION_SATISFIED_KHR);
    glFinish();
    CHECK(destroy(d,b));
    CHECK(fcntl(fd,F_GETFD)==-1);
    EGLSync core=eglCreateSync(d,EGL_SYNC_FENCE,NULL);
    CHECK(core && eglClientWaitSync(d,core,EGL_SYNC_FLUSH_COMMANDS_BIT,5000000000ULL)==EGL_CONDITION_SATISFIED);
    EGLAttrib value=0;
    CHECK(eglGetSyncAttrib(d,core,EGL_SYNC_STATUS,&value) && value==EGL_SIGNALED);
    CHECK(eglDestroySync(d,core));
    return 0;
}

static int image(EGLDisplay d,struct gbm_device *device) {
    LOOKUP(PFNEGLCREATEIMAGEKHRPROC,create,eglCreateImageKHR);
    LOOKUP(PFNEGLDESTROYIMAGEKHRPROC,destroy,eglDestroyImageKHR);
    LOOKUP(PFNGLEGLIMAGETARGETTEXTURE2DOESPROC,bind_tex,glEGLImageTargetTexture2DOES);
    LOOKUP(PFNGLEGLIMAGETARGETRENDERBUFFERSTORAGEOESPROC,bind_rb,glEGLImageTargetRenderbufferStorageOES);
    const uint8_t initial[]={2,5,113,255}, changed[]={0,255,0,255};
    struct gbm_bo *bo=gbm_bo_create(device,SIDE,SIDE,GBM_FORMAT_ABGR8888,
        GBM_BO_USE_RENDERING|GBM_BO_USE_LINEAR|GBM_BO_USE_WRITE);
    CHECK(bo && gbm_bo_get_stride(bo)==STRIDE);
    uint8_t bytes[STRIDE*SIDE];
    for (size_t i=0;i<sizeof(bytes);i+=4) memcpy(bytes+i,initial,4);
    CHECK(!gbm_bo_write(bo,bytes,sizeof(bytes)));
    int fd=gbm_bo_get_fd(bo);
    CHECK(fd>=0);
    EGLint attrs[]={
        EGL_WIDTH,SIDE,EGL_HEIGHT,SIDE,EGL_LINUX_DRM_FOURCC_EXT,GBM_FORMAT_ABGR8888,
        EGL_DMA_BUF_PLANE0_FD_EXT,fd,EGL_DMA_BUF_PLANE0_OFFSET_EXT,0,
        EGL_DMA_BUF_PLANE0_PITCH_EXT,STRIDE,EGL_NONE
    };
    EGLImageKHR imported=create(d,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,NULL,attrs);
    CHECK(imported && fcntl(fd,F_GETFD)>=0);
    EGLAttrib wide[]={
        EGL_WIDTH,SIDE,EGL_HEIGHT,SIDE,EGL_LINUX_DRM_FOURCC_EXT,GBM_FORMAT_ABGR8888,
        EGL_DMA_BUF_PLANE0_FD_EXT,fd,EGL_DMA_BUF_PLANE0_OFFSET_EXT,0,
        EGL_DMA_BUF_PLANE0_PITCH_EXT,STRIDE,EGL_DMA_BUF_PLANE0_MODIFIER_LO_EXT,0,
        EGL_DMA_BUF_PLANE0_MODIFIER_HI_EXT,0,EGL_NONE
    };
    EGLImage other=eglCreateImage(d,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,NULL,wide);
    CHECK(other && fcntl(fd,F_GETFD)>=0);
    close(fd);
    struct gbm_bo *sibling=gbm_bo_import(device,GBM_BO_IMPORT_EGL_IMAGE,imported,GBM_BO_USE_RENDERING);
    CHECK(sibling);
    GLuint tex=0,rb=0,fb=0;
    glGenTextures(1,&tex); glBindTexture(GL_TEXTURE_2D,tex);
    bind_tex(GL_TEXTURE_2D,imported);
    glGenRenderbuffers(1,&rb); glBindRenderbuffer(GL_RENDERBUFFER,rb);
    bind_rb(GL_RENDERBUFFER,other);
    CHECK(tex && rb && glGetError()==GL_NO_ERROR);
    CHECK(destroy(d,imported) && eglDestroyImage(d,other));
    CHECK(!gbm_bo_import(device,GBM_BO_IMPORT_EGL_IMAGE,imported,0));
    gbm_bo_destroy(bo);
    glGenFramebuffers(1,&fb); glBindFramebuffer(GL_FRAMEBUFFER,fb);
    glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex,0);
    CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE);
    CHECK(!color(initial));
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_RENDERBUFFER,rb);
    CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE);
    glClearColor(0,1,0,1); glClear(GL_COLOR_BUFFER_BIT);
    CHECK(!color(changed));
    glBindFramebuffer(GL_FRAMEBUFFER,0);
    glDeleteFramebuffers(1,&fb); glDeleteRenderbuffers(1,&rb); glDeleteTextures(1,&tex);
    CHECK(glGetError()==GL_NO_ERROR);
    void *map_data=NULL;
    uint32_t pitch=0;
    const uint8_t *p=gbm_bo_map(sibling,0,0,SIDE,SIDE,GBM_BO_TRANSFER_READ,&pitch,&map_data);
    CHECK(p && pitch>=STRIDE);
    for(int y=0;y<SIDE;y++)for(int x=0;x<SIDE;x++) CHECK(!memcmp(p+y*pitch+x*4,changed,4));
    gbm_bo_unmap(sibling,map_data);
    gbm_bo_destroy(sibling);
    return 0;
}

int main(int argc,char **argv) {
    if (argc!=2 || strcmp(argv[1],"--submit") || !getenv("G31_DIAGNOSTIC") ||
        strcmp(getenv("G31_DIAGNOSTIC"),"1")) {
        fprintf(stderr,"requires G31_DIAGNOSTIC=1 and --submit\n");
        return 2;
    }
    EGLDisplay d=eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,NULL,NULL);
    if(!d || !eglInitialize(d,NULL,NULL)) {
        fprintf(stderr,"no usable G31 display, EGL 0x%x\n",eglGetError());
        return 2;
    }
    const char *vendor=eglQueryString(d,EGL_VENDOR);
    CHECK(vendor && !strcmp(vendor,"G31"));
    LOOKUP(PFNEGLQUERYDISPLAYATTRIBEXTPROC,display_attr,eglQueryDisplayAttribEXT);
    LOOKUP(PFNEGLQUERYDEVICESTRINGEXTPROC,device_string,eglQueryDeviceStringEXT);
    EGLAttrib key=0;
    CHECK(display_attr(d,EGL_DEVICE_EXT,&key));
    const char *node=device_string((EGLDeviceEXT)key,EGL_DRM_RENDER_NODE_FILE_EXT);
    CHECK(node);
    int fd=open(node,O_RDWR|O_CLOEXEC);
    CHECK(fd>=0);
    struct gbm_device *device=gbm_create_device(fd);
    CHECK(device && !strcmp(gbm_device_get_backend_name(device),"g31"));
    EGLint attrs[]={EGL_SURFACE_TYPE,EGL_PBUFFER_BIT,EGL_RED_SIZE,8,EGL_ALPHA_SIZE,8,
        EGL_DEPTH_SIZE,24,EGL_STENCIL_SIZE,8,EGL_RENDERABLE_TYPE,EGL_OPENGL_ES3_BIT,EGL_NONE};
    EGLint count=0,conformant=1;
    EGLConfig config=NULL;
    CHECK(eglChooseConfig(d,attrs,&config,1,&count) && count==1);
    CHECK(eglGetConfigAttrib(d,config,EGL_CONFORMANT,&conformant) && conformant==0);
    EGLint pixels[]={EGL_WIDTH,SIDE,EGL_HEIGHT,SIDE,EGL_NONE};
    EGLSurface surface=eglCreatePbufferSurface(d,config,pixels);
    CHECK(surface);
    for(int pass=0;pass<2;pass++) {
        CHECK(eglBindAPI(pass?EGL_OPENGL_API:EGL_OPENGL_ES_API));
        EGLint args[]={EGL_CONTEXT_MAJOR_VERSION,3,EGL_CONTEXT_MINOR_VERSION,pass?3:0,EGL_NONE};
        EGLContext c=eglCreateContext(d,config,EGL_NO_CONTEXT,args);
        CHECK(c && eglMakeCurrent(d,surface,surface,c));
        const char *renderer=(const char *)glGetString(GL_RENDERER);
        CHECK(renderer && strstr(renderer,"G31"));
        glClearColor(0,0,1,1);
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
        const uint8_t blue[]={0,0,255,255};
        CHECK(!color(blue));
        CHECK(!native_fences(d) && !image(d,device));
        CHECK(eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT));
        CHECK(eglDestroyContext(d,c));
    }
    CHECK(eglDestroySurface(d,surface));
    gbm_device_destroy(device); close(fd);
    CHECK(eglTerminate(d));
    puts("G31 diagnostic color, native fences and live EGLImage siblings passed");
    return 0;
}
