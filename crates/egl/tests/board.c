/* Public-loader diagnostic. --submit requires a dedicated G31 render file.
 * --reference selects only the host software vendor. No KMS changes,
 * automatic fallback, baseline update or conformance claim. */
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
#define CHECK_GL() do { GLenum error=glGetError(); if(error!=GL_NO_ERROR) { \
    fprintf(stderr,"failed GL line %d error 0x%x\n",__LINE__,error); return 1; } } while(0)
enum { SIDE = 16, STRIDE = SIDE*4 };

static int halves(const uint8_t left[4],const uint8_t right[4]) {
    uint8_t pixels[STRIDE*SIDE] = {0};
    glReadPixels(0,0,SIDE,SIDE,GL_RGBA,GL_UNSIGNED_BYTE,pixels);
    CHECK_GL();
    for (size_t i=0;i<sizeof(pixels);i+=4) {
        const uint8_t *expected=i%STRIDE < STRIDE/2 ? left : right;
        if(memcmp(expected,pixels+i,4)==0) continue;
        fprintf(stderr,"pixel (%zu,%zu) expected %u,%u,%u,%u got %u,%u,%u,%u\n",
            i/4%SIDE,i/STRIDE,expected[0],expected[1],expected[2],expected[3],
            pixels[i],pixels[i+1],pixels[i+2],pixels[i+3]);
        return 1;
    }
    return 0;
}

static int color(const uint8_t expected[4]) {
    return halves(expected,expected);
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
    CHECK(tex && rb);
    CHECK_GL();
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
    CHECK_GL();
    void *map_data=NULL;
    uint32_t pitch=0;
    const uint8_t *p=gbm_bo_map(sibling,0,0,SIDE,SIDE,GBM_BO_TRANSFER_READ,&pitch,&map_data);
    CHECK(p && pitch>=STRIDE);
    for(int y=0;y<SIDE;y++)for(int x=0;x<SIDE;x++) CHECK(!memcmp(p+y*pitch+x*4,changed,4));
    gbm_bo_unmap(sibling,map_data);
    gbm_bo_destroy(sibling);
    return 0;
}

static int pass_program(int desktop,int sampled,GLuint *out) {
    const char *version=desktop ? "#version 330 core\n" : "#version 300 es\nprecision highp float;\n";
    const char *body[]={
        sampled ? "in vec2 pos; in vec2 coords; out vec2 uv; void main(){uv=coords;gl_Position=vec4(pos,0.0,1.0);}"
                : "in vec3 pos; void main(){gl_Position=vec4(pos,1.0);}",
        sampled ? "in vec2 uv; uniform sampler2D image; out vec4 frag; void main(){frag=texture(image,uv);}"
                : "uniform vec4 tint; out vec4 frag; void main(){frag=tint;}",
    };
    GLuint program=glCreateProgram();
    CHECK(program);
    for(int i=0;i<2;i++) {
        const char *source[]={version,body[i]};
        GLuint shader=glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        CHECK(shader);
        glShaderSource(shader,2,source,NULL);
        glCompileShader(shader);
        GLint ok=0;
        glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
        CHECK(ok);
        glAttachShader(program,shader);
        glDeleteShader(shader);
    }
    glBindAttribLocation(program,0,"pos");
    if(sampled) glBindAttribLocation(program,1,"coords");
    glLinkProgram(program);
    GLint ok=0;
    glGetProgramiv(program,GL_LINK_STATUS,&ok);
    CHECK(ok);
    *out=program;
    return 0;
}

/* The first two visits per target use 62 triangles each plus one clear
 * pair, or 126 triangles. A third visit would require 129. The two
 * successors still fit the aggregate limit at 254 triangles. */
static int pass_windows(const GLuint fb[2],GLint tint) {
    const uint8_t blue[]={0,0,255,255}, ink[][4]={{255,0,0,255},{0,255,0,255}};
    for(int round=0;round<2;round++) {
        for(int visit=0;visit<3;visit++) for(int slot=0;slot<2;slot++) {
            int i=slot^round;
            glBindFramebuffer(GL_FRAMEBUFFER,fb[i]);
            glClearColor(0,0,visit==2,1);
            glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
            if(visit<2) {
                glUniform4f(tint,1,1,visit,1);
                for(int k=0;k<20;k++) glDrawArrays(GL_TRIANGLES,0,9);
                glDrawArrays(GL_TRIANGLES,0,6);
            } else {
                /* The z=0 triangle must pass after the earlier z=-0.5.
                 * Swap halves on reuse so stale data cannot pass twice. */
                glUniform4f(tint,i==0,i==1,0,1);
                glScissor(slot*SIDE/2,0,SIDE/2,SIDE);
                glEnable(GL_SCISSOR_TEST);
                glDrawArrays(GL_TRIANGLES,0,3);
                glDisable(GL_SCISSOR_TEST);
            }
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            CHECK_GL();
        }
        if(round) glFinish();
        for(int i=0;i<2;i++) {
            glBindFramebuffer(GL_FRAMEBUFFER,fb[i]);
            CHECK(!halves(i==round ? ink[i] : blue,i==round ? blue : ink[i]));
        }
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }
    glClearColor(0,0,0,1);
    glScissor(0,0,SIDE,SIDE);
    CHECK_GL();
    return 0;
}

/* Two disjoint targets followed by a third binding which aliases the
 * first color and second depth. Read every surviving pixel before reuse.
 * Exercise both explicit completion and a direct read after handoff. */
static int offscreen_passes(int desktop,int windows_only) {
    GLuint program,sampled;
    CHECK(!pass_program(desktop,0,&program));
    CHECK(!pass_program(desktop,1,&sampled));
    GLint tint=glGetUniformLocation(program,"tint");
    CHECK(tint>=0);
    glUseProgram(program);
    GLuint vao,vbo,fb[3],tex[2],zs[2];
    const GLfloat vertices[]={
        -1,-1,0,      3,-1,0,      -1,3,0,
        -1,-1,-0.5f,  3,-1,-0.5f,  -1,3,-0.5f,
        -1,-1,-0.25f, 3,-1,-0.25f, -1,3,-0.25f,
    };
    glGenVertexArrays(1,&vao);
    glBindVertexArray(vao);
    glGenBuffers(1,&vbo);
    glBindBuffer(GL_ARRAY_BUFFER,vbo);
    glBufferData(GL_ARRAY_BUFFER,sizeof(vertices),vertices,GL_STATIC_DRAW);
    glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,NULL);
    glEnableVertexAttribArray(0);
    glViewport(0,0,SIDE,SIDE);
    glGenFramebuffers(3,fb);
    glGenTextures(2,tex);
    glGenRenderbuffers(2,zs);
    for(int i=0;i<3;i++) {
        if(i<2) {
            glBindTexture(GL_TEXTURE_2D,tex[i]);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
            glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
            glTexImage2D(GL_TEXTURE_2D,0,GL_RGBA8,SIDE,SIDE,0,GL_RGBA,GL_UNSIGNED_BYTE,NULL);
            glBindRenderbuffer(GL_RENDERBUFFER,zs[i]);
            glRenderbufferStorage(GL_RENDERBUFFER,GL_DEPTH24_STENCIL8,SIDE,SIDE);
        }
        glBindFramebuffer(GL_FRAMEBUFFER,fb[i]);
        glFramebufferTexture2D(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_TEXTURE_2D,tex[i%2],0);
        glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_STENCIL_ATTACHMENT,GL_RENDERBUFFER,zs[i!=0]);
        CHECK(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE);
    }
    glBindTexture(GL_TEXTURE_2D,0);
    glBindRenderbuffer(GL_RENDERBUFFER,0);
    glBindFramebuffer(GL_FRAMEBUFFER,0);
    glClearColor(0,0,0,1);
    glEnable(GL_DEPTH_TEST);
    glDepthFunc(GL_LESS);
    if(windows_only) {
        CHECK(!pass_windows(fb,tint));
        goto done;
    }
    const uint8_t colors[][4]={{255,0,0,255},{0,255,0,255},{0,0,255,255},{255,255,0,255},{0,255,255,255}};
    for(int round=0;round<2;round++) {
        for(int i=0;i<2+round;i++) {
            const uint8_t *v=colors[2*round+i];
            glBindFramebuffer(GL_FRAMEBUFFER,fb[i]);
            glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
            glUniform4f(tint,v[0]/255.f,v[1]/255.f,v[2]/255.f,1);
            glDrawArrays(GL_TRIANGLES,i==2 ? 3 : 0,3);
            glBindFramebuffer(GL_FRAMEBUFFER,0);
            CHECK_GL();
        }
        if(!round) glFinish();
        for(int i=0;i<2+round;i++) {
            glBindFramebuffer(GL_FRAMEBUFFER,fb[i]);
            CHECK(!color(colors[round ? (i==1 ? 3 : 4) : i]));
        }
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }
    /* At 0.375 the test must pass against A's unchanged 0.5, but
     * fail against the 0.25 written through C into B's depth plane. */
    glUniform4f(tint,1,0,0,1);
    for(int i=0;i<2;i++) {
        glBindFramebuffer(GL_FRAMEBUFFER,fb[i]);
        glDrawArrays(GL_TRIANGLES,6,3);
        CHECK(!color(colors[i ? 3 : 0]));
    }
    glBindFramebuffer(GL_FRAMEBUFFER,0);
    /* Temporarily detach one aspect of D24S8. A full clear through
     * this view must leave the hidden aspect readable on reattachment. */
    glBindFramebuffer(GL_FRAMEBUFFER,fb[0]);
    glClearColor(0,0,0,1);
    glClearStencil(73);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_STENCIL_ATTACHMENT,GL_RENDERBUFFER,0);
    glClearStencil(0);
    glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_STENCIL_ATTACHMENT,GL_RENDERBUFFER,zs[0]);
    glEnable(GL_STENCIL_TEST);
    glStencilFunc(GL_EQUAL,73,255);
    glDrawArrays(GL_TRIANGLES,3,3);
    CHECK(!color(colors[0]));
    glDisable(GL_STENCIL_TEST);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,0);
    glClear(GL_COLOR_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_DEPTH_ATTACHMENT,GL_RENDERBUFFER,zs[0]);
    glDrawArrays(GL_TRIANGLES,0,3);
    const uint8_t black[]={0,0,0,255};
    CHECK(!color(black));
    glBindFramebuffer(GL_FRAMEBUFFER,0);

    /* Revisit the same target with a new full clear. The half-width
     * draw needs the second depth clear to pass. The uncovered half
     * must keep the new blue background. No finish before sampling. */
    for(int i=0;i<2;i++) {
        glBindFramebuffer(GL_FRAMEBUFFER,fb[0]);
        glClearColor(0,0,(GLfloat)i,1);
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
        glUniform4f(tint,(GLfloat)i,1,0,1);
        if(i) {
            glScissor(0,0,SIDE/2,SIDE);
            glEnable(GL_SCISSOR_TEST);
        }
        glDrawArrays(GL_TRIANGLES,i ? 0 : 3,3);
        glDisable(GL_SCISSOR_TEST);
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }
    glDisable(GL_DEPTH_TEST);
    glUseProgram(sampled);
    GLint image=glGetUniformLocation(sampled,"image");
    CHECK(image>=0);
    glUniform1i(image,0);
    glBindTexture(GL_TEXTURE_2D,tex[0]);
    for(int i=0;i<2;i++) {
        glBindFramebuffer(GL_FRAMEBUFFER,fb[1]);
        glClearColor(1,0,0,1);
        glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
        glVertexAttrib2f(1,i ? 0.75f : 0.25f,0.5f);
        glDrawArrays(GL_TRIANGLES,0,3);
        CHECK(!color(colors[i ? 2 : 3]));
        glBindFramebuffer(GL_FRAMEBUFFER,0);
    }
    glBindTexture(GL_TEXTURE_2D,0);
done:
    glDeleteFramebuffers(3,fb);
    glDeleteTextures(2,tex);
    glDeleteRenderbuffers(2,zs);
    glBindVertexArray(0);
    glDeleteVertexArrays(1,&vao);
    glDeleteBuffers(1,&vbo);
    glUseProgram(0);
    glDeleteProgram(sampled);
    glDeleteProgram(program);
    CHECK_GL();
    return 0;
}

/* Explicit CPU reference for the same two windows, without the board
 * probe's render node, dma-buf operations or native fence requirements. */
static int reference(void) {
    CHECK(!setenv("LIBGL_ALWAYS_SOFTWARE","1",1));
    CHECK(!setenv("GALLIUM_DRIVER","llvmpipe",1));
    CHECK(!setenv("MESA_LOADER_DRIVER_OVERRIDE","swrast",1));
    EGLDisplay d=eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,NULL,NULL);
    CHECK(d && eglInitialize(d,NULL,NULL));
    const char *vendor=eglQueryString(d,EGL_VENDOR);
    CHECK(vendor && !strcmp(vendor,"Mesa Project"));
    for(int pass=0;pass<2;pass++) {
        CHECK(eglBindAPI(pass?EGL_OPENGL_API:EGL_OPENGL_ES_API));
        EGLint args[]={EGL_CONTEXT_MAJOR_VERSION,3,EGL_CONTEXT_MINOR_VERSION,pass?3:0,EGL_NONE};
        EGLContext c=eglCreateContext(d,EGL_NO_CONFIG_KHR,EGL_NO_CONTEXT,args);
        CHECK(c && eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,c));
        const char *renderer=(const char *)glGetString(GL_RENDERER);
        CHECK(renderer && !strncmp(renderer,"llvmpipe (",10));
        CHECK(!offscreen_passes(pass,1));
        printf("CPU reference %s %s retained windows and reuse passed\n",pass?"GL":"ES",renderer);
        CHECK(eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT));
        CHECK(eglDestroyContext(d,c));
    }
    CHECK(eglTerminate(d));
    return 0;
}

int main(int argc,char **argv) {
    if(argc==2 && !strcmp(argv[1],"--reference")) return reference();
    int windows=argc==3 && !strcmp(argv[2],"--windows");
    if ((argc!=2 && !windows) || strcmp(argv[1],"--submit") || !getenv("G31_DIAGNOSTIC") ||
        strcmp(getenv("G31_DIAGNOSTIC"),"1")) {
        fprintf(stderr,"use --reference or G31_DIAGNOSTIC=1 and --submit [--windows]\n");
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
        if(windows) {
            CHECK(!offscreen_passes(pass,1));
            printf("G31 diagnostic %s retained windows and reuse passed\n",pass?"GL":"ES");
        } else {
            glClearColor(0,0,1,1);
            glClear(GL_COLOR_BUFFER_BIT|GL_DEPTH_BUFFER_BIT|GL_STENCIL_BUFFER_BIT);
            const uint8_t blue[]={0,0,255,255};
            CHECK(!color(blue));
            CHECK(!native_fences(d) && !image(d,device));
            CHECK(!offscreen_passes(pass,0));
        }
        CHECK(eglMakeCurrent(d,EGL_NO_SURFACE,EGL_NO_SURFACE,EGL_NO_CONTEXT));
        CHECK(eglDestroyContext(d,c));
    }
    CHECK(eglDestroySurface(d,surface));
    gbm_device_destroy(device); close(fd);
    CHECK(eglTerminate(d));
    if(!windows) puts("G31 diagnostic color, native fences, live EGLImage siblings and offscreen passes passed");
    return 0;
}
