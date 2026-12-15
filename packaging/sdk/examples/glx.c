/* cc -std=c11 glx.c -o glx -lGLX -lOpenGL -lX11
 * Without arguments, check linkage only. To render into an X pbuffer:
 *   ./glx --display :0
 * Exit 2 means unavailable, 1 means a failed operation, 64 means bad usage.
 */
#include <X11/Xlib.h>
#include <GL/gl.h>
#include <GL/glx.h>
#include <stdio.h>
#include <string.h>

/* This single-threaded example owns the X connection. Collect asynchronous
 * GLX errors before releasing the pbuffer and context. */
static int x_error;

static int on_error(Display *display, XErrorEvent *event)
{
    (void)display;
    x_error = event->error_code;
    fprintf(stderr, "X error %d for request %u.%u\n", x_error,
            event->request_code, event->minor_code);
    return 0;
}

static int readback(void)
{
    const GLubyte *renderer = glGetString(GL_RENDERER);
    if (!renderer) {
        fprintf(stderr, "GL renderer unavailable (GL 0x%04x)\n", (unsigned)glGetError());
        return 1;
    }
    printf("GL renderer %s\n", (const char *)renderer);
    const GLubyte expected[] = {0, 255, 255, 255};
    GLubyte pixel[4] = {0xa5, 0xa5, 0xa5, 0xa5};
    glClearColor(0.0f, 1.0f, 1.0f, 1.0f);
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

static int render(Display *display)
{
    const int attributes[] = {
        GLX_DRAWABLE_TYPE, GLX_PBUFFER_BIT, GLX_RENDER_TYPE, GLX_RGBA_BIT,
        GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8,
        GLX_STEREO, False, None
    };
    const int size[] = {GLX_PBUFFER_WIDTH, 16, GLX_PBUFFER_HEIGHT, 16, None};
    int major = 0, minor = 0, count = 0, result = 2;
    GLXPbuffer surface = None;
    GLXContext context = NULL;

    if (!glXQueryVersion(display, &major, &minor) ||
        major < 1 || (major == 1 && minor < 3)) {
        fputs("GLX 1.3 pbuffer support unavailable\n", stderr);
        return 2;
    }
    GLXFBConfig *configs = glXChooseFBConfig(display, DefaultScreen(display), attributes, &count);
    if (!configs || !count) {
        fputs("No RGB8 GLX pbuffer configuration\n", stderr);
        goto done;
    }
    context = glXCreateNewContext(display, configs[0], GLX_RGBA_TYPE, NULL, True);
    XSync(display, False);
    if (!context || x_error) {
        fputs("GLX context unavailable\n", stderr);
        goto done;
    }
    result = 1;
    surface = glXCreatePbuffer(display, configs[0], size);
    XSync(display, False);
    if (surface == None || x_error) {
        fputs("GLX pbuffer creation failed\n", stderr);
        goto done;
    }
    if (!glXMakeContextCurrent(display, surface, surface, context)) {
        fputs("GLX context binding failed\n", stderr);
        goto done;
    }
    result = readback();
    if (!glXMakeContextCurrent(display, None, None, NULL)) {
        fputs("GLX context unbinding failed\n", stderr);
        result = 1;
    }

done:
    if (surface != None)
        glXDestroyPbuffer(display, surface);
    if (context)
        glXDestroyContext(display, context);
    if (configs)
        XFree(configs);
    XSync(display, False);
    return x_error && result == 0 ? 1 : result;
}

int main(int argc, char **argv)
{
    if (argc == 1) {
        Display *(*volatile open_display)(const char *) = XOpenDisplay;
        void (*volatile clear)(GLbitfield) = glClear;
        if (!open_display || !clear || glXGetCurrentContext())
            return 1;
        puts("GLX, OpenGL and X11 linked. No X display requested.");
        return 0;
    }
    if (argc != 3 || strcmp(argv[1], "--display") || !argv[2][0]) {
        fprintf(stderr, "Usage: %s [--display :0]\n", argv[0]);
        return 64;
    }
    Display *display = XOpenDisplay(argv[2]);
    if (!display) {
        fprintf(stderr, "Cannot open X display %s\n", argv[2]);
        return 2;
    }
    XErrorHandler previous = XSetErrorHandler(on_error);
    int result = render(display);
    XCloseDisplay(display);
    XSetErrorHandler(previous);
    if (!result && x_error)
        return 1;
    if (!result)
        puts("GLX pbuffer clear and pixel readback matched.");
    return result;
}
