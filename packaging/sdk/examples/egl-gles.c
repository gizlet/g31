/* cc -std=c11 egl-gles.c -o egl-gles -lEGL -lGLESv2 -lgbm
 * Without arguments, check linkage only. To render into a pbuffer:
 *   ./egl-gles --render-node /dev/dri/renderD128
 * Exit 2 means unavailable, 1 means a failed operation, 64 means bad usage.
 */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES2/gl2.h>
#include <gbm.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static int egl_error(const char *operation, int status)
{
    fprintf(stderr, "%s failed (EGL 0x%04x)\n", operation, (unsigned)eglGetError());
    return status;
}

static int readback(void)
{
    const GLubyte *renderer = glGetString(GL_RENDERER);
    if (!renderer) {
        fprintf(stderr, "GL renderer unavailable (GL 0x%04x)\n", (unsigned)glGetError());
        return 1;
    }
    printf("GL renderer %s\n", (const char *)renderer);
    const GLubyte expected[] = {255, 0, 255, 255};
    GLubyte pixel[4] = {0xa5, 0xa5, 0xa5, 0xa5};
    glClearColor(1.0f, 0.0f, 1.0f, 1.0f);
    glClear(GL_COLOR_BUFFER_BIT);
    glReadPixels(8, 8, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, pixel);
    GLenum error = glGetError();
    if (error != GL_NO_ERROR || memcmp(pixel, expected, sizeof(pixel))) {
        fprintf(stderr, "Readback failed (GL 0x%04x, RGBA %u %u %u %u)\n",
                (unsigned)error, pixel[0], pixel[1], pixel[2], pixel[3]);
        return 1;
    }
    return 0;
}

static int render(struct gbm_device *device)
{
    const EGLint attributes[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_ES2_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    const EGLint size[] = {EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE};
    const EGLint version[] = {EGL_CONTEXT_CLIENT_VERSION, 2, EGL_NONE};
    EGLSurface surface = EGL_NO_SURFACE;
    EGLContext context = EGL_NO_CONTEXT;
    EGLConfig config;
    EGLint count = 0;
    int result = 2;

    /* Pass the caller's GBM device explicitly. Never select a default display. */
    EGLDisplay display = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, device, NULL);
    if (display == EGL_NO_DISPLAY)
        return egl_error("eglGetPlatformDisplay", 2);
    if (!eglInitialize(display, NULL, NULL))
        return egl_error("eglInitialize", 2);
    if (!eglBindAPI(EGL_OPENGL_ES_API)) {
        result = egl_error("eglBindAPI", 2);
        goto done;
    }
    if (!eglChooseConfig(display, attributes, &config, 1, &count)) {
        result = egl_error("eglChooseConfig", 1);
        goto done;
    }
    if (!count) {
        fputs("No RGBA8 ES2 pbuffer configuration\n", stderr);
        goto done;
    }
    surface = eglCreatePbufferSurface(display, config, size);
    if (surface == EGL_NO_SURFACE) {
        result = egl_error("eglCreatePbufferSurface", 1);
        goto done;
    }
    context = eglCreateContext(display, config, EGL_NO_CONTEXT, version);
    if (context == EGL_NO_CONTEXT) {
        result = egl_error("eglCreateContext", 2);
        goto done;
    }
    if (!eglMakeCurrent(display, surface, surface, context)) {
        result = egl_error("eglMakeCurrent", 1);
        goto done;
    }
    result = readback();
    if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT))
        result = egl_error("eglMakeCurrent unbind", 1);

done:
    if (context != EGL_NO_CONTEXT && !eglDestroyContext(display, context))
        result = egl_error("eglDestroyContext", 1);
    if (surface != EGL_NO_SURFACE && !eglDestroySurface(display, surface))
        result = egl_error("eglDestroySurface", 1);
    if (!eglTerminate(display))
        result = egl_error("eglTerminate", 1);
    return result;
}

int main(int argc, char **argv)
{
    if (argc == 1) {
        /* Resolve exports without calling GBM or GLES with invalid handles. */
        struct gbm_device *(*volatile create)(int) = gbm_create_device;
        void (GL_APIENTRY *volatile clear)(GLbitfield) = glClear;
        if (!create || !clear || eglGetCurrentContext() != EGL_NO_CONTEXT)
            return 1;
        puts("EGL, GLES and GBM linked. No render node requested.");
        return 0;
    }
    if (argc != 3 || strcmp(argv[1], "--render-node") || argv[2][0] != '/') {
        fprintf(stderr, "Usage: %s [--render-node /dev/dri/renderD128]\n", argv[0]);
        return 64;
    }

    struct stat info;
    if (stat(argv[2], &info) || !S_ISCHR(info.st_mode)) {
        fprintf(stderr, "Render node unavailable: %s\n", argv[2]);
        return 2;
    }
    int fd = open(argv[2], O_RDWR | O_CLOEXEC | O_NOCTTY);
    if (fd < 0) {
        perror(argv[2]);
        return 2;
    }
    struct gbm_device *device = gbm_create_device(fd);
    int result = 2;
    if (device) {
        result = render(device);
        gbm_device_destroy(device);
    } else {
        fputs("GBM device unavailable\n", stderr);
    }
    close(fd);
    if (!result)
        puts("GLES pbuffer clear and pixel readback matched.");
    return result;
}
