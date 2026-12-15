#include "g31_core.h"
#include <string.h>
_Static_assert(sizeof(struct g31_header) == 16, "g31_header size");
_Static_assert(_Alignof(struct g31_header) == 8, "g31_header alignment");
_Static_assert(sizeof(struct g31_api_v1) == 144, "g31_api_v1 size");
_Static_assert(sizeof(struct g31_compute) == 56, "compute callbacks");
_Static_assert(offsetof(struct g31_api_v1,compute) == 136, "compute table");
_Static_assert(offsetof(struct g31_api_v1,interop) == 128, "interop offset");
_Static_assert(sizeof(struct g31_interop) == 88, "interop callbacks");
_Static_assert(sizeof(struct g31_image_desc) == 128, "image description");
_Static_assert(sizeof(struct g31_plane) == 24, "plane size");
_Static_assert(sizeof(struct g31_gl_api) == 104, "GL callbacks");
_Static_assert(sizeof(struct g31_frame_api) == 40, "framebuffer callbacks");
_Static_assert(offsetof(struct g31_api_v1,open) == 16, "ABI prefix");
_Static_assert(offsetof(struct g31_api_v1,transfer) == 72, "transfer call offset");
_Static_assert(offsetof(struct g31_api_v1,surfaces) == 88, "surface registry");
_Static_assert(sizeof(struct g31_surface_registry) == 104, "surface callbacks");
_Static_assert(sizeof(struct g31_surface_image) == 32, "surface lease");

/* Exercise the actual packaged callbacks without creating a physical device. */
static int shaders(const struct g31_gl_api *gl) {
    void *ctx = gl->create(0x30a0, NULL);
    if (!ctx || !gl->bind(ctx)) return 5;
    uint32_t (*make)(uint32_t) = gl->get_proc("glCreateShader");
    uint32_t (*program)(void) = gl->get_proc("glCreateProgram");
    void (*source)(uint32_t,int,const char *const *,const int *)=gl->get_proc("glShaderSource");
    void (*compile)(uint32_t)=gl->get_proc("glCompileShader");
    void (*attach)(uint32_t,uint32_t)=gl->get_proc("glAttachShader");
    void (*link)(uint32_t)=gl->get_proc("glLinkProgram");
    void (*use)(uint32_t)=gl->get_proc("glUseProgram");
    void (*query)(uint32_t,uint32_t,int*)=gl->get_proc("glGetProgramiv");
    int (*uniform)(uint32_t,const char*)=gl->get_proc("glGetUniformLocation");
    uint32_t (*get_error)(void)=gl->get_proc("glGetError");
    void (*del_shader)(uint32_t)=gl->get_proc("glDeleteShader");
    void (*del_program)(uint32_t)=gl->get_proc("glDeleteProgram");
    if (!make || !program || !source || !compile || !attach || !link || !use ||
        !query || !uniform || !get_error || !del_shader || !del_program ||
        gl->get_proc("glNotAFunction")) return 6;
    const char *inputs[]={
        "layout(location=0) in vec2 pos; void main(){gl_Position=vec4(pos,0.0,1.0);}",
        "precision highp float; uniform vec4 gain; layout(location=0) out vec4 color; void main(){color=gain;}"
    };
    uint32_t p=program();
    for (int i=0;i<2;i++){
        uint32_t s=make(i ? 0x8b30 : 0x8b31);
        const char *parts[]={"#version 300 es\n",inputs[i]};
        int lengths[]={-1,(int)strlen(inputs[i])};
        source(s,2,parts,lengths);
        compile(s);
        attach(p,s);
        del_shader(s);
    }
    link(p);
    int success=0;
    query(p,0x8b82,&success);
    if (success!=1 || uniform(p,"gain")!=0 || uniform(p,"absent")!=-1) return 7;
    use(p);
    del_program(p);
    use(0);
    if (get_error() || !gl->unbind(ctx) || gl->unbind(ctx)) return 8;
    gl->destroy(ctx);
    return 0;
}

int main(void) {
    const struct g31_header *h=g31_get_api_v1(1,0,sizeof(struct g31_api_v1),G31_LINEAR|G31_PRIME);
    if (!h || h->major != 1 || h->bytes != sizeof(struct g31_api_v1) ||
        g31_get_api_v1(2,0,16,0) || g31_get_api_v1(1,0,sizeof(struct g31_api_v1)+1,0)) return 1;
    const struct g31_api_v1 *api=(const struct g31_api_v1 *)h;
    if (!api->compute() || api->compute()->gpu_id(NULL) ||
        api->compute()->compile(NULL,0,"main",NULL,0) ||
        api->compute()->map(NULL,0,1) || api->compute()->submit(NULL,NULL,NULL,0,NULL,0)) return 10;
    struct g31_image_desc desc = {0};
    if (api->interop()->describe_image(NULL,&desc) || api->interop()->render_fd(NULL) >= 0) return 9;
    if (api->open(-1) || api->create(NULL,1) || api->export_fd(NULL) >= 0) return 2;
    if (api->surfaces() == NULL || api->surfaces()->has_free(NULL, 0)) return 3;
    if (api->clear_async(NULL, NULL, 1, 1, 64, 0) != NULL || api->fence_status(NULL) >= 0) return 4;
    api->fence_destroy(NULL);
    api->close(NULL);
    api->destroy(NULL);
    return shaders(api->gl());
}
