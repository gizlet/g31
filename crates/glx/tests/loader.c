/*
 * Explicit GLVND dispatch diagnostic only. Xvfb cannot expose a G31 so
 * direct context creation must fail even when client lookup is overridden.
 */
#include <GL/glx.h>
#include <X11/Xutil.h>
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void probe_screen(Display *display, int screen) {
    int count = 0;
    const int attrs[] = {
        GLX_X_RENDERABLE, True, GLX_DRAWABLE_TYPE, GLX_WINDOW_BIT,
        GLX_RENDER_TYPE, GLX_RGBA_BIT, GLX_DOUBLEBUFFER, True,
        GLX_RED_SIZE, 8, GLX_GREEN_SIZE, 8, GLX_BLUE_SIZE, 8, None
    };
    GLXFBConfig *configs = glXChooseFBConfig(display, screen, attrs, &count);
    assert(configs && count > 0);
    XVisualInfo *v = glXGetVisualFromFBConfig(display, configs[0]);
    assert(v && v->screen == screen);
    int id = 0;
    assert(glXGetFBConfigAttrib(display, configs[0], GLX_FBCONFIG_ID, &id) == Success);
    assert(id > 0);
    assert(!glXCreateNewContext(display, configs[0], GLX_RGBA_TYPE, NULL, True));
    PFNGLXCREATECONTEXTATTRIBSARBPROC create=(PFNGLXCREATECONTEXTATTRIBSARBPROC)
        glXGetProcAddress((const GLubyte *)"glXCreateContextAttribsARB");
    int request[]={GLX_CONTEXT_MAJOR_VERSION_ARB,3,GLX_CONTEXT_MINOR_VERSION_ARB,3,
        GLX_CONTEXT_PROFILE_MASK_ARB,GLX_CONTEXT_CORE_PROFILE_BIT_ARB,None};
    assert(create && !create(display,configs[0],NULL,True,request));
    Window root = RootWindow(display, screen);
    Colormap cmap = XCreateColormap(display, root, v->visual, AllocNone);
    XSetWindowAttributes options = {.colormap = cmap, .border_pixel = 0};
    Window window = XCreateWindow(display,root,0,0,72,81,0,v->depth,InputOutput,
        v->visual,CWColormap | CWBorderPixel,&options);
    XSync(display, False);
    GLXWindow draw = glXCreateWindow(display, configs[0], window, NULL);
    assert(draw != None && draw != window);
    unsigned int w=0,h=0,actual=0;
    glXQueryDrawable(display, draw, GLX_WIDTH, &w);
    glXQueryDrawable(display, draw, GLX_HEIGHT, &h);
    glXQueryDrawable(display, draw, GLX_FBCONFIG_ID, &actual);
    assert(w==72 && h==81 && actual==(unsigned int)id);
    XResizeWindow(display,window,192,108);
    XSync(display,False);
    glXQueryDrawable(display,draw,GLX_WIDTH,&w);
    glXQueryDrawable(display,draw,GLX_HEIGHT,&h);
    assert(w==192 && h==108);
    glXDestroyWindow(display,draw);
    XDestroyWindow(display,window);
    XFreeColormap(display,cmap);
    XFree(v);
    XFree(configs);

    int pbuf[] = { GLX_DRAWABLE_TYPE,GLX_PBUFFER_BIT,None };
    configs = glXChooseFBConfig(display,screen,pbuf,&count);
    assert(configs && count>0);
    int size[]={GLX_PBUFFER_WIDTH,32,GLX_PBUFFER_HEIGHT,31,None};
    GLXPbuffer offscreen=glXCreatePbuffer(display,configs[0],size);
    assert(offscreen!=None);
    glXQueryDrawable(display,offscreen,GLX_WIDTH,&w);
    glXQueryDrawable(display,offscreen,GLX_HEIGHT,&h);
    assert(w==32 && h==31);
    glXDestroyPbuffer(display,offscreen);
    XFree(configs);
    printf("GLVND screen=%d config=%d window resize and pbuffer ok\n",screen,id);
}

int main(void) {
    assert(getenv("__GLX_VENDOR_LIBRARY_NAME") && !strcmp(getenv("__GLX_VENDOR_LIBRARY_NAME"),"g31"));
    for (int n=0;n<3;n++) {
        Display *d=XOpenDisplay(NULL);
        assert(d && ScreenCount(d)==2);
        int major=0,minor=0;
        assert(glXQueryVersion(d,&major,&minor));
        assert(major==1 && minor>=3);
        const char *vendor=glXGetClientString(d, GLX_VENDOR);
        printf("GLVND client vendor %s\n",vendor ? vendor : "(null)");
        assert(vendor && (!strcmp(vendor,"G31") || !strcmp(vendor,"G31, G31")));
        for(int s=0;s<ScreenCount(d);s++) probe_screen(d,s);
        XSync(d,False);
        XCloseDisplay(d);
    }
    FILE *maps=fopen("/proc/self/maps","r");
    assert(maps);
    char buf[4096];
    int core=0,glx=0;
    while (fgets(buf,sizeof(buf),maps)) {
        assert(!strstr(buf,"libGLX_mesa") && !strstr(buf,"libgallium") && !strstr(buf,"swrast_dri"));
        core|=strstr(buf,"libg31_core.so.1")!=NULL;
        glx|=strstr(buf,"libGLX_g31.so.0")!=NULL;
    }
    fclose(maps);
    assert(core && glx);
    return 0;
}
