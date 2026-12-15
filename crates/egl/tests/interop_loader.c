/* Run with only the G31 vendor on a CPU-only ARM64 builder. Verify actual
 * GLVND dispatch and negative contracts without attempting GPU rendering. */
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <assert.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

#define LOAD(T, name) T name=(T)eglGetProcAddress(#name); assert(name)
#define UNINITIALIZED(test) do { assert(test); assert(eglGetError()==EGL_NOT_INITIALIZED); } while(0)

int main(void) {
    const char *ext=eglQueryString(EGL_NO_DISPLAY,EGL_EXTENSIONS);
    assert(ext && strstr(ext,"EGL_EXT_device_query"));
    LOAD(PFNEGLQUERYDEVICESEXTPROC,eglQueryDevicesEXT);
    LOAD(PFNEGLQUERYDEVICEATTRIBEXTPROC,eglQueryDeviceAttribEXT);
    LOAD(PFNEGLQUERYDEVICESTRINGEXTPROC,eglQueryDeviceStringEXT);
    LOAD(PFNEGLQUERYDISPLAYATTRIBEXTPROC,eglQueryDisplayAttribEXT);
    LOAD(PFNEGLCREATEIMAGEKHRPROC,eglCreateImageKHR);
    LOAD(PFNEGLDESTROYIMAGEKHRPROC,eglDestroyImageKHR);
    LOAD(PFNEGLQUERYDMABUFFORMATSEXTPROC,eglQueryDmaBufFormatsEXT);
    LOAD(PFNEGLQUERYDMABUFMODIFIERSEXTPROC,eglQueryDmaBufModifiersEXT);
    LOAD(PFNEGLEXPORTDMABUFIMAGEQUERYMESAPROC,eglExportDMABUFImageQueryMESA);
    LOAD(PFNEGLEXPORTDMABUFIMAGEMESAPROC,eglExportDMABUFImageMESA);
    LOAD(PFNEGLCREATESYNCKHRPROC,eglCreateSyncKHR);
    LOAD(PFNEGLDESTROYSYNCKHRPROC,eglDestroySyncKHR);
    LOAD(PFNEGLCLIENTWAITSYNCKHRPROC,eglClientWaitSyncKHR);
    LOAD(PFNEGLGETSYNCATTRIBKHRPROC,eglGetSyncAttribKHR);
    LOAD(PFNEGLWAITSYNCKHRPROC,eglWaitSyncKHR);
    LOAD(PFNEGLDUPNATIVEFENCEFDANDROIDPROC,eglDupNativeFenceFDANDROID);
    EGLint n=-19;
    EGLAttrib out=-31;
    assert(eglQueryDevicesEXT(0,NULL,&n) && n==0);
    assert(!eglQueryDeviceStringEXT((EGLDeviceEXT)(uintptr_t)1,EGL_EXTENSIONS));
    assert(eglGetError()==EGL_BAD_DEVICE_EXT);
    assert(!eglQueryDeviceAttribEXT((EGLDeviceEXT)(uintptr_t)1,0,&out));
    assert(eglGetError()==EGL_BAD_DEVICE_EXT && out==-31);
    EGLDisplay d=eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA,NULL,NULL);
    assert(d!=EGL_NO_DISPLAY);
    UNINITIALIZED(!eglInitialize(d,NULL,NULL));
    UNINITIALIZED(!eglQueryDisplayAttribEXT(d,EGL_DEVICE_EXT,&out));
    UNINITIALIZED(!eglCreateImageKHR(d,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,NULL,NULL));
    UNINITIALIZED(!eglCreateImage(d,EGL_NO_CONTEXT,EGL_LINUX_DMA_BUF_EXT,NULL,NULL));
    UNINITIALIZED(!eglDestroyImageKHR(d,EGL_NO_IMAGE_KHR));
    UNINITIALIZED(!eglDestroyImage(d,EGL_NO_IMAGE));
    UNINITIALIZED(!eglQueryDmaBufFormatsEXT(d,0,NULL,&n));
    UNINITIALIZED(!eglQueryDmaBufModifiersEXT(d,0,0,NULL,NULL,&n));
    UNINITIALIZED(!eglExportDMABUFImageQueryMESA(d,NULL,NULL,NULL,NULL));
    UNINITIALIZED(!eglExportDMABUFImageMESA(d,NULL,NULL,NULL,NULL));
    int fds[2];
    assert(pipe(fds)==0);
    EGLint attrs[]={EGL_SYNC_NATIVE_FENCE_FD_ANDROID,fds[0],EGL_NONE};
    UNINITIALIZED(!eglCreateSyncKHR(d,EGL_SYNC_NATIVE_FENCE_ANDROID,attrs));
    assert(fcntl(fds[0],F_GETFD)>=0);
    close(fds[0]); close(fds[1]);
    UNINITIALIZED(!eglCreateSync(d,EGL_SYNC_FENCE,NULL));
    UNINITIALIZED(!eglGetSyncAttribKHR(d,NULL,EGL_SYNC_TYPE,&n));
    UNINITIALIZED(!eglGetSyncAttrib(d,NULL,EGL_SYNC_TYPE,&out));
    UNINITIALIZED(!eglClientWaitSyncKHR(d,NULL,0,0));
    UNINITIALIZED(!eglClientWaitSync(d,NULL,0,0));
    UNINITIALIZED(!eglWaitSync(d,NULL,0));
    UNINITIALIZED(!eglWaitSyncKHR(d,NULL,0));
    UNINITIALIZED(eglDupNativeFenceFDANDROID(d,NULL)==-1);
    UNINITIALIZED(!eglDestroySyncKHR(d,NULL));
    UNINITIALIZED(!eglDestroySync(d,NULL));
    assert(out==-31 && n==0);
    assert(eglTerminate(d));
    puts("GLVND device, image, sync and fd rejection contracts passed");
}
