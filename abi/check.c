#include "g31_core.h"
#include <string.h>
_Static_assert(sizeof(struct g31_header) == 16, "g31_header size");
_Static_assert(_Alignof(struct g31_header) == 8, "g31_header alignment");
_Static_assert(sizeof(struct g31_api_v1) == 160, "g31_api_v1 size");
_Static_assert(offsetof(struct g31_api_v1,graphics) == 152, "graphics extension");
_Static_assert(offsetof(struct g31_graphics,submit4)==24,"graphics prefix");
_Static_assert(offsetof(struct g31_graphics,resolve4)==32,"resolve callback");
_Static_assert(offsetof(struct g31_graphics,resolve_region4)==40,"region callback");
_Static_assert(sizeof(struct g31_graphics)==80,"graphics callbacks");
_Static_assert(sizeof(struct g31_graphics_parameters)==96,"draw callback table");
_Static_assert(G31_GRAPHICS_COUNT==(UINT64_C(1)<<39),"count graphics feature");
_Static_assert(sizeof(struct g31_graphics_count)==120,"count graphics table");
_Static_assert(offsetof(struct g31_graphics_count,base)==0,"indirect graphics prefix");
_Static_assert(offsetof(struct g31_graphics_count,submit_count)==112,"count graphics tail");
_Static_assert(G31_GRAPHICS_SCISSOR==(UINT64_C(1)<<47),"scissor feature");
_Static_assert(sizeof(struct g31_scissored_draw)==40,"scissored draw");
_Static_assert(offsetof(struct g31_scissored_draw,rect)==24,"scissored rectangle");
_Static_assert(sizeof(struct g31_graphics_scissor)==136,"scissor table");
_Static_assert(offsetof(struct g31_graphics_scissor,base)==0,"clear prefix");
_Static_assert(offsetof(struct g31_graphics_scissor,submit_scissored)==128,"scissor tail");
_Static_assert(G31_GRAPHICS_CLEAR==(UINT64_C(1)<<46),"attachment clear feature");
_Static_assert(sizeof(struct g31_attachment_clear)==24,"attachment clear input");
_Static_assert(offsetof(struct g31_attachment_clear,color)==16,"logical color");
_Static_assert(offsetof(struct g31_attachment_clear,samples)==20,"attachment samples");
_Static_assert(sizeof(struct g31_graphics_clear)==128,"attachment clear table");
_Static_assert(offsetof(struct g31_graphics_clear,base)==0,"count prefix");
_Static_assert(offsetof(struct g31_graphics_clear,clear_attachment)==120,"attachment clear tail");
_Static_assert(sizeof(struct g31_count_draw)==112,"count draw");
_Static_assert(offsetof(struct g31_count_draw,base)==0,"indirect draw prefix");
_Static_assert(offsetof(struct g31_count_draw,count_buffer)==96,"count buffer");
_Static_assert(offsetof(struct g31_count_draw,count_offset)==104,"count offset");
_Static_assert(G31_GRAPHICS_INDIRECT==(UINT64_C(1)<<38),"graphics indirect feature");
_Static_assert(sizeof(struct g31_graphics_indirect)==112,"indirect graphics table");
_Static_assert(offsetof(struct g31_graphics_indirect,base)==0,"graphics indexed prefix");
_Static_assert(offsetof(struct g31_graphics_indirect,submit_indirect)==104,"indirect graphics tail");
_Static_assert(sizeof(struct g31_indirect_draw)==96,"indirect batch");
_Static_assert(offsetof(struct g31_indirect_draw,arguments)==0,"indirect arguments");
_Static_assert(offsetof(struct g31_indirect_draw,argument_offset)==8,"indirect argument_offset");
_Static_assert(offsetof(struct g31_indirect_draw,indices)==16,"indirect indices");
_Static_assert(offsetof(struct g31_indirect_draw,index_offset)==24,"indirect index_offset");
_Static_assert(offsetof(struct g31_indirect_draw,index_bytes)==32,"indirect index_bytes");
_Static_assert(offsetof(struct g31_indirect_draw,vertex_bytes)==40,"indirect vertex_bytes");
_Static_assert(offsetof(struct g31_indirect_draw,attribute)==48,"indirect attribute");
_Static_assert(offsetof(struct g31_indirect_draw,index_width)==52,"indirect index_width");
_Static_assert(offsetof(struct g31_indirect_draw,draw_index)==56,"indirect draw_index");
_Static_assert(offsetof(struct g31_indirect_draw,robust)==60,"indirect robust");
_Static_assert(offsetof(struct g31_indirect_draw,first_instance)==64,"indirect first_instance");
_Static_assert(offsetof(struct g31_indirect_draw,samples)==68,"indirect samples");
_Static_assert(offsetof(struct g31_indirect_draw,sample_mask)==72,"indirect sample_mask");
_Static_assert(offsetof(struct g31_indirect_draw,alpha_to_coverage)==76,"indirect alpha_to_coverage");
_Static_assert(offsetof(struct g31_indirect_draw,first_lane)==80,"indirect first_lane");
_Static_assert(offsetof(struct g31_indirect_draw,count)==84,"indirect count");
_Static_assert(offsetof(struct g31_indirect_draw,instance)==88,"indirect instance");
_Static_assert(offsetof(struct g31_indirect_draw,reserved)==92,"indirect reserved");
_Static_assert(G31_GRAPHICS_INDEXED==(UINT64_C(1)<<37),"indexed graphics feature");
_Static_assert(G31_GATHER_BYTES==40960 && G31_GATHER_OFFSET==64,"vertex scratch layout");
_Static_assert(sizeof(struct g31_graphics_indexed)==104,"gather callback table");
_Static_assert(offsetof(struct g31_graphics_indexed,base)==0,"draw parameters prefix");
_Static_assert(offsetof(struct g31_graphics_indexed,gather)==96,"gather callback");
_Static_assert(sizeof(struct g31_vertex_gather)==48,"vertex gather request");
_Static_assert(offsetof(struct g31_vertex_gather,index_offset)==0,"gather index offset");
_Static_assert(offsetof(struct g31_vertex_gather,vertex_offset)==8,"gather vertex offset");
_Static_assert(offsetof(struct g31_vertex_gather,vertex_bytes)==16,"gather vertex range");
_Static_assert(offsetof(struct g31_vertex_gather,width)==24,"gather index width");
_Static_assert(offsetof(struct g31_vertex_gather,count)==28,"gather index count");
_Static_assert(offsetof(struct g31_vertex_gather,base)==32,"gather signed base");
_Static_assert(offsetof(struct g31_vertex_gather,attribute)==36,"gather attribute");
_Static_assert(offsetof(struct g31_vertex_gather,stride)==40,"gather stride");
_Static_assert(offsetof(struct g31_vertex_gather,robust)==44,"gather robustness");
_Static_assert(offsetof(struct g31_graphics_parameters,base)==0,"graphics prefix");
_Static_assert(offsetof(struct g31_graphics_parameters,compile_draw)==80,"draw compiler");
_Static_assert(offsetof(struct g31_graphics_parameters,submit_draw)==88,"draw submission");
_Static_assert(sizeof(struct g31_draw_values)==24,"draw state");
_Static_assert(offsetof(struct g31_draw_values,base_instance)==4,"base instance");
_Static_assert(offsetof(struct g31_draw_values,draw_index)==8,"draw index");
_Static_assert(offsetof(struct g31_draw_values,samples)==12,"samples");
_Static_assert(offsetof(struct g31_draw_values,sample_mask)==16,"sample mask");
_Static_assert(offsetof(struct g31_draw_values,alpha_to_coverage)==20,"alpha to coverage");
_Static_assert(offsetof(struct g31_graphics,gpu_revision)==72,"graphics revision tail");
_Static_assert(G31_GRAPHICS_REVISION==(1u<<24),"graphics revision bit");
_Static_assert(offsetof(struct g31_graphics,sampled_binding)==48,"sample reflection");
_Static_assert(offsetof(struct g31_graphics,submit_sampled)==56,"sample submission");
_Static_assert(offsetof(struct g31_graphics,blit_sampled)==64,"blit submission");
_Static_assert(sizeof(struct g31_graphics_sampling)==80,"sample layout");
_Static_assert(offsetof(struct g31_graphics_sampling,format)==28,"sample format");
_Static_assert(offsetof(struct g31_graphics_sampling,min_lod)==56,"sample LOD");
_Static_assert(offsetof(struct g31_graphics_sampling,samples)==68,"target samples");
_Static_assert(sizeof(struct g31_graphics_mip)==16,"mip layout");
_Static_assert(sizeof(struct g31_graphics_blit)==32,"blit corners");
_Static_assert(sizeof(struct g31_graphics_region)==24,"resolve region");
_Static_assert(sizeof(struct g31_graphics_target)==32 && offsetof(struct g31_graphics_target,row_pitch)==16,"resolve target");
_Static_assert(sizeof(struct g31_graphics_draw) == 64, "graphics draw");
_Static_assert(offsetof(struct g31_graphics_draw,target) == 24, "target BO");
_Static_assert(offsetof(struct g31_graphics_draw,clear) == 56, "clear RGBA");
_Static_assert(offsetof(struct g31_api_v1,transfer_buffer) == 144, "buffer transfer extension");
_Static_assert(offsetof(struct g31_compute,grid) == 56, "compute prefix");
_Static_assert(sizeof(struct g31_compute) == 80, "compute callbacks");
_Static_assert(G31_COMPUTE_UNIFORMS == (1u<<25), "compute uniforms feature");
_Static_assert(offsetof(struct g31_compute_uniforms,base) == 0, "compute prefix");
_Static_assert(offsetof(struct g31_compute_uniforms,uniforms) == 80, "uniform reflection tail");
_Static_assert(offsetof(struct g31_compute_uniforms,read_uniform) == 88, "uniform BO read");
_Static_assert(sizeof(struct g31_compute_uniforms) == 96, "compute extension");
_Static_assert(offsetof(struct g31_compute_address,base)==0,"compute uniform prefix");
_Static_assert(offsetof(struct g31_compute_address,buffer_address)==96,"buffer address");
_Static_assert(offsetof(struct g31_compute_address,compile_address)==104,"address compile");
_Static_assert(offsetof(struct g31_compute_address,destroy_address)==112,"address destroy");
_Static_assert(offsetof(struct g31_compute_address,submit_address)==120,"address submit");
_Static_assert(sizeof(struct g31_address_info)==12,"address reflection");
_Static_assert(sizeof(struct g31_compute_address)==128,"compute address extension");
_Static_assert(sizeof(struct g31_compute_layout)==208,"compute layout extension");
_Static_assert(offsetof(struct g31_compute_layout,base)==0,"compute ballot prefix");
_Static_assert(offsetof(struct g31_compute_layout,compile_layout)==200,"layout compile");
_Static_assert(sizeof(struct g31_dot_info)==28,"dot metadata");
_Static_assert(sizeof(struct g31_workgroup_info)==16,"workgroup metadata");
_Static_assert(sizeof(struct g31_timestamp_info)==16,"timestamp metadata");
_Static_assert(offsetof(struct g31_timestamp_info,valid_bits)==8,"timestamp width");
_Static_assert(sizeof(struct g31_compute_timestamp)==344,"timestamp extension");
_Static_assert(sizeof(struct g31_indirect_dispatch)==24,"indirect command");
_Static_assert(offsetof(struct g31_indirect_dispatch,offset)==8,"argument offset");
_Static_assert(offsetof(struct g31_indirect_dispatch,robust)==16,"robust output");
_Static_assert(offsetof(struct g31_indirect_dispatch,reserved)==20,"request padding");
_Static_assert(sizeof(struct g31_compute_indirect)==400,"indirect extension");
_Static_assert(offsetof(struct g31_compute_indirect,base)==0,"clock prefix");
_Static_assert(offsetof(struct g31_compute_indirect,standard)==344,"indirect indexed");
_Static_assert(offsetof(struct g31_compute_indirect,visibility)==352,"indirect visibility");
_Static_assert(offsetof(struct g31_compute_indirect,subgroup)==360,"indirect subgroup");
_Static_assert(offsetof(struct g31_compute_indirect,ballot)==368,"indirect ballot");
_Static_assert(offsetof(struct g31_compute_indirect,dot)==376,"indirect dot");
_Static_assert(offsetof(struct g31_compute_indirect,workgroup)==384,"indirect workgroup");
_Static_assert(offsetof(struct g31_compute_indirect,address)==392,"indirect address");
_Static_assert(G31_COMPUTE_ATOMIC==(UINT64_C(1)<<42),"atomic feature");
_Static_assert(sizeof(struct g31_atomic_info)==32,"atomic reflection");
_Static_assert(offsetof(struct g31_atomic_info,set)==0,"atomic descriptor set");
_Static_assert(offsetof(struct g31_atomic_info,binding)==4,"atomic binding");
_Static_assert(offsetof(struct g31_atomic_info,local_x)==8,"atomic group width");
_Static_assert(offsetof(struct g31_atomic_info,push_bytes)==12,"atomic push size");
_Static_assert(offsetof(struct g31_atomic_info,return_values)==16,"atomic output mode");
_Static_assert(offsetof(struct g31_atomic_info,reserved)==20,"atomic zero reserved");
_Static_assert(offsetof(struct g31_atomic_info,push_mask)==24,"atomic live push words");
_Static_assert(sizeof(struct g31_compute_atomic)==432,"atomic extension");
_Static_assert(offsetof(struct g31_compute_atomic,base)==0,"indirect prefix");
_Static_assert(offsetof(struct g31_compute_atomic,compile_atomic)==400,"atomic compile");
_Static_assert(offsetof(struct g31_compute_atomic,submit_atomic)==408,"atomic submit");
_Static_assert(offsetof(struct g31_compute_atomic,submit_atomic_indirect)==416,"atomic indirect");
_Static_assert(offsetof(struct g31_compute_atomic,destroy_atomic)==424,"atomic destroy");
_Static_assert(G31_COMPUTE_VECTOR==(UINT64_C(1)<<52),"vector feature");
_Static_assert(sizeof(struct g31_vector_info)==40,"vector reflection");
_Static_assert(sizeof(struct g31_vector_dispatch)==80,"vector dispatch");
_Static_assert(offsetof(struct g31_vector_dispatch,image)==24,"vector image");
_Static_assert(offsetof(struct g31_vector_dispatch,groups)==52,"vector groups");
_Static_assert(offsetof(struct g31_vector_dispatch,words)==64,"vector uniform words");
_Static_assert(sizeof(struct g31_compute_vector)==496,"vector table");
_Static_assert(offsetof(struct g31_compute_vector,base)==0,"scatter prefix");
_Static_assert(offsetof(struct g31_compute_vector,compile_vector)==456,"vector compile");
_Static_assert(offsetof(struct g31_compute_vector,vector_storage_bytes)==464,"vector proof");
_Static_assert(offsetof(struct g31_compute_vector,submit_vector)==472,"vector submit");
_Static_assert(offsetof(struct g31_compute_vector,destroy_vector)==480,"vector destroy");
_Static_assert(offsetof(struct g31_compute_vector,vector_limit)==488,"vector residency");
_Static_assert(G31_COMPUTE_SCATTER==(UINT64_C(1)<<45),"scatter feature");
_Static_assert(sizeof(struct g31_scatter_info)==24,"scatter reflection");
_Static_assert(offsetof(struct g31_scatter_info,set)==0,"scatter descriptor set");
_Static_assert(offsetof(struct g31_scatter_info,binding)==4,"scatter binding");
_Static_assert(offsetof(struct g31_scatter_info,push_bytes)==8,"scatter push size");
_Static_assert(offsetof(struct g31_scatter_info,push_mask)==12,"scatter live words");
_Static_assert(offsetof(struct g31_scatter_info,required_bytes)==16,"scatter storage size");
_Static_assert(offsetof(struct g31_scatter_info,maintenance4)==20,"scatter local size ID");
_Static_assert(sizeof(struct g31_compute_scatter)==456,"scatter extension");
_Static_assert(offsetof(struct g31_compute_scatter,base)==0,"atomic prefix");
_Static_assert(offsetof(struct g31_compute_scatter,compile_scatter)==432,"scatter compile");
_Static_assert(offsetof(struct g31_compute_scatter,submit_scatter)==440,"scatter submit");
_Static_assert(offsetof(struct g31_compute_scatter,destroy_scatter)==448,"scatter destroy");
_Static_assert(offsetof(struct g31_compute_timestamp,base)==0,"workgroup prefix");
_Static_assert(offsetof(struct g31_compute_timestamp,timestamp_info)==312,"clock capabilities");
_Static_assert(offsetof(struct g31_compute_timestamp,write_timestamp)==320,"write timestamp");
_Static_assert(offsetof(struct g31_compute_timestamp,read_timestamp)==328,"read timestamp");
_Static_assert(offsetof(struct g31_compute_timestamp,destroy_timestamp)==336,"destroy timestamp");
_Static_assert(sizeof(struct g31_compute_workgroup)==312,"workgroup extension");
_Static_assert(offsetof(struct g31_compute_workgroup,base)==0,"robust prefix");
_Static_assert(offsetof(struct g31_compute_workgroup,workgroup_limit)==280,"workgroup limit");
_Static_assert(offsetof(struct g31_compute_workgroup,compile_workgroup)==288,"workgroup compile");
_Static_assert(offsetof(struct g31_compute_workgroup,destroy_workgroup)==296,"workgroup destroy");
_Static_assert(offsetof(struct g31_compute_workgroup,submit_workgroup)==304,"workgroup submit");
_Static_assert(sizeof(struct g31_compute_robust)==280,"robust extension");
_Static_assert(sizeof(struct g31_uniform_block)==12,"block extent");
_Static_assert(offsetof(struct g31_compute_robust,uniform_block)==272,"uniform declaration");
_Static_assert(offsetof(struct g31_compute_robust,base)==0,"dot prefix");
_Static_assert(offsetof(struct g31_compute_robust,standard)==232,"robust standard");
_Static_assert(offsetof(struct g31_compute_robust,visibility)==240,"robust visibility");
_Static_assert(offsetof(struct g31_compute_robust,subgroup)==248,"robust subgroup");
_Static_assert(offsetof(struct g31_compute_robust,ballot)==256,"robust ballot");
_Static_assert(offsetof(struct g31_compute_robust,dot)==264,"robust dot");
_Static_assert(sizeof(struct g31_compute_dot)==232,"dot extension");
_Static_assert(offsetof(struct g31_compute_dot,base)==0,"layout prefix");
_Static_assert(offsetof(struct g31_compute_dot,compile_dot)==208,"dot compile");
_Static_assert(offsetof(struct g31_compute_dot,destroy_dot)==216,"dot destroy");
_Static_assert(offsetof(struct g31_compute_dot,submit_dot)==224,"dot submit");
_Static_assert(sizeof(struct g31_ballot_info)==32,"ballot metadata");
_Static_assert(offsetof(struct g31_ballot_info,declared_push_mask)==28,"declared push mask");
_Static_assert(offsetof(struct g31_ballot_info,push_mask)==24,"ballot push mask");
_Static_assert(offsetof(struct g31_ballot_info,requirements)==20,"ballot feature mask");
_Static_assert(sizeof(struct g31_compute_ballot)==200,"ballot extension");
_Static_assert(offsetof(struct g31_compute_ballot,base)==0,"subgroup prefix");
_Static_assert(offsetof(struct g31_compute_ballot,compile_ballot)==176,"ballot compile");
_Static_assert(offsetof(struct g31_compute_ballot,destroy_ballot)==184,"ballot destroy");
_Static_assert(offsetof(struct g31_compute_ballot,submit_ballot)==192,"ballot submit");
_Static_assert(sizeof(struct g31_subgroup_info)==12,"subgroup metadata");
_Static_assert(sizeof(struct g31_compute_subgroup)==176,"subgroup extension");
_Static_assert(offsetof(struct g31_compute_subgroup,base)==0,"visibility prefix");
_Static_assert(offsetof(struct g31_compute_subgroup,compile_subgroup)==152,"subgroup compile");
_Static_assert(offsetof(struct g31_compute_subgroup,destroy_subgroup)==160,"subgroup destroy");
_Static_assert(offsetof(struct g31_compute_subgroup,submit_subgroup)==168,"subgroup submit");
_Static_assert(sizeof(struct g31_visibility_info)==20,"visibility metadata");
_Static_assert(sizeof(struct g31_compute_visibility)==152,"visibility extension");
_Static_assert(offsetof(struct g31_compute_visibility,base)==0,"address prefix");
_Static_assert(offsetof(struct g31_compute_visibility,compile_visibility)==128,"visibility compile");
_Static_assert(offsetof(struct g31_compute_visibility,destroy_visibility)==136,"visibility destroy");
_Static_assert(offsetof(struct g31_compute_visibility,submit_visibility)==144,"visibility submit");
_Static_assert(sizeof(struct g31_uniform_word) == 12 && offsetof(struct g31_uniform_word,offset) == 8, "uniform address");
_Static_assert(sizeof(struct g31_uniforms) == 748 && offsetof(struct g31_uniforms,words) == 4, "uniform layout");
_Static_assert(offsetof(struct g31_api_v1,compute) == 136, "compute table");
_Static_assert(offsetof(struct g31_api_v1,interop) == 128, "interop offset");
_Static_assert(sizeof(struct g31_interop) == 88, "interop callbacks");
_Static_assert(sizeof(struct g31_image_desc) == 128, "image description");
_Static_assert(sizeof(struct g31_plane) == 24, "plane size");
_Static_assert(offsetof(struct g31_gl_api,finish_compute) == 104, "GL prefix");
_Static_assert(offsetof(struct g31_gl_api,read_pixels) == 112, "GL readback offset");
_Static_assert(sizeof(struct g31_gl_api) == 120, "GL callbacks");
_Static_assert(G31_GL_OCCLUSION == (UINT64_C(1)<<43), "GL occlusion feature");
_Static_assert(offsetof(struct g31_gl_occlusion,base) == 0, "GL prefix");
_Static_assert(offsetof(struct g31_gl_occlusion,pending) == 120, "GL occlusion predicate");
_Static_assert(offsetof(struct g31_gl_occlusion,poll) == 128, "GL occlusion poll");
_Static_assert(sizeof(struct g31_gl_occlusion) == 136, "GL occlusion callbacks");
_Static_assert(G31_OCCLUSION_PENDING == 1 && G31_OCCLUSION_RETRY == 2, "GL poll status");
_Static_assert(sizeof(struct g31_pixel_request)==32 && offsetof(struct g31_pixel_request,data)==24,"pack request");
_Static_assert(sizeof(struct g31_pixel_source)==24 && offsetof(struct g31_pixel_source,top_down)==20,"pixel source");
_Static_assert(offsetof(struct g31_frame_api,blit)==48, "framebuffer prefix");
_Static_assert(sizeof(struct g31_frame_api) == 56, "framebuffer callbacks");
_Static_assert(G31_GL_COPY_TEX == (UINT64_C(1)<<40), "copy texture feature");
_Static_assert(sizeof(struct g31_copy_request)==44, "texture copy request");
_Static_assert(offsetof(struct g31_copy_request,sub)==40, "subimage selector");
_Static_assert(sizeof(struct g31_frame_copy)==64, "extended framebuffer table");
_Static_assert(G31_GL_COPY_LIST == (UINT64_C(1)<<41), "display list copy feature");
_Static_assert(sizeof(struct g31_frame_replay)==88, "display list table");
_Static_assert(G31_GL_FRAME_HANDOFF == (UINT64_C(1)<<44), "FBO handoff feature");
_Static_assert(sizeof(struct g31_frame_handoff)==96, "FBO handoff table");
_Static_assert(offsetof(struct g31_frame_handoff,base)==0, "display list prefix");
_Static_assert(offsetof(struct g31_frame_handoff,try_bind)==88, "FBO handoff entry");
_Static_assert(offsetof(struct g31_frame_replay,base)==0,"texture copy prefix");
_Static_assert(offsetof(struct g31_frame_replay,copy)==64,"copy entry");
_Static_assert(offsetof(struct g31_frame_replay,call)==72,"call entry");
_Static_assert(offsetof(struct g31_frame_replay,calls)==80,"call array entry");
_Static_assert(offsetof(struct g31_frame_copy,base)==0, "framebuffer prefix");
_Static_assert(offsetof(struct g31_frame_copy,copy_tex)==56, "copy texture callback");
_Static_assert(sizeof(struct g31_blit_request)==40 && sizeof(struct g31_blit_target)==32, "blit argument layouts");
_Static_assert(offsetof(struct g31_api_v1,open) == 16, "ABI prefix");
_Static_assert(offsetof(struct g31_api_v1,transfer) == 72, "transfer call offset");
_Static_assert(offsetof(struct g31_api_v1,surfaces) == 88, "surface registry");
_Static_assert(sizeof(struct g31_surface_registry) == 104, "surface callbacks");
_Static_assert(sizeof(struct g31_surface_image) == 32, "surface lease");

/* The G31 ABI uses the same representation for function and data
 * addresses. Keep a missing symbol as a typed null pointer. */
#define LOAD_AS(ret, name, symbol, ...) \
    ret (*name)(__VA_ARGS__) = NULL; \
    do { \
        const void *address = gl->get_proc(symbol); \
        _Static_assert(sizeof(name) == sizeof(address), "G31 pointer width"); \
        if (address) memcpy(&name, &address, sizeof(name)); \
    } while (0)

static int feedback(const struct g31_gl_api *gl, uint32_t program);

/* Exercise the actual packaged callbacks without creating a physical device. */
static int shaders(const struct g31_gl_api *gl) {
    void *ctx = gl->create(0x30a0, NULL);
    if (!ctx || !gl->bind(ctx)) return 5;
    LOAD_AS(uint32_t, make, "glCreateShader", uint32_t);
    LOAD_AS(uint32_t, program, "glCreateProgram", void);
    LOAD_AS(void, source, "glShaderSource", uint32_t, int, const char *const *, const int *);
    LOAD_AS(void, compile, "glCompileShader", uint32_t);
    LOAD_AS(void, attach, "glAttachShader", uint32_t, uint32_t);
    LOAD_AS(void, link, "glLinkProgram", uint32_t);
    LOAD_AS(void, use, "glUseProgram", uint32_t);
    LOAD_AS(void, query, "glGetProgramiv", uint32_t, uint32_t, int *);
    LOAD_AS(int, uniform, "glGetUniformLocation", uint32_t, const char *);
    LOAD_AS(uint32_t, get_error, "glGetError", void);
    LOAD_AS(void, del_shader, "glDeleteShader", uint32_t);
    LOAD_AS(void, del_program, "glDeleteProgram", uint32_t);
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
    int result=feedback(gl,p);
    if (result) return result;
    del_program(p);
    use(0);
    /* Compute reflection and validation use the very same resident DSO.
     * A nonempty dispatch without a device must fail, never CPU-emulate. */
    LOAD_AS(void, dispatch, "glDispatchCompute", uint32_t, uint32_t, uint32_t);
    LOAD_AS(void, set_uint, "glUniform1ui", int, uint32_t);
    LOAD_AS(void, get_uint, "glGetUniformuiv", uint32_t, int, uint32_t *);
    LOAD_AS(uint32_t, index, "glGetProgramResourceIndex", uint32_t, uint32_t, const char *);
    LOAD_AS(void, props, "glGetProgramResourceiv",
            uint32_t, uint32_t, uint32_t, int, const uint32_t *, int, int *, int *);
    if (!dispatch || !set_uint || !get_uint || !index || !props || !gl->finish_compute) return 81;
    const char *cs="#version 310 es\nprecision highp int; layout(local_size_x=7) in;"
        "layout(location=4) uniform uint base;"
        "layout(std430,binding=2) writeonly buffer Result{uint data[];} dest;"
        "void main(){dest.data[gl_GlobalInvocationID.x]=gl_GlobalInvocationID.x+base;}";
    uint32_t shader=make(0x91b9);
    p=program();
    source(shader,1,&cs,NULL);
    compile(shader);
    attach(p,shader);
    del_shader(shader);
    link(p);
    int local[4]={0,0,0,-1};
    query(p,0x8b82,&success);
    query(p,0x8267,local);
    if (!success || local[0]!=7 || local[1]!=1 || local[2]!=1 || local[3]!=-1 ||
        index(p,0x92e5,"Result.data[0]")!=0 || uniform(p,"base")!=4) return 82;
    const uint32_t keys[]={0x92fa,0x92fb,0x92fe,0x930b};
    int info[4]={0}, written=0;
    props(p,0x92e5,0,4,keys,4,&written,info);
    if (written!=4 || info[0]!=0x1405 || info[1]!=0 || info[2]!=4 || info[3]!=1) return 83;
    use(p);
    uint32_t base=0;
    set_uint(4,0xabcdef01u);
    get_uint(p,4,&base);
    dispatch(0,1,1);
    if (get_error() || base!=0xabcdef01u || gl->finish_compute()) return 84;
    dispatch(1,1,1);
    if (get_error()!=0x502) return 85;
    use(0);
    del_program(p);

    /* Link an ES geometry shader after retiring a compute program. The
     * scalar counter belongs only to the geometry stage. A short scalar
     * query must not overwrite either neighbor. */
    const uint32_t stages[]={0x8b31,0x8dd9,0x8b30};
    const char *bodies[]={
        "layout(location=0) in vec4 p;void main(){gl_Position=p;}",
        "layout(points) in;layout(invocations=2) in;layout(points,max_vertices=1) out;"
        "layout(std430,binding=0) buffer Counters { uint calls; };out vec4 tint;"
        "void main(){atomicAdd(calls,1u);if(gl_InvocationID==0)return;"
        "gl_Position=gl_in[0].gl_Position;tint=vec4(1.0);EmitVertex();}",
        "in vec4 tint;layout(location=0) out vec4 color;void main(){color=tint;}"
    };
    p=program();
    for (int i=0;i<3;i++) {
        const char *parts[]={"#version 320 es\nprecision highp float;\n",bodies[i]};
        shader=make(stages[i]);
        if (!shader) return 112;
        source(shader,2,parts,NULL);
        compile(shader);
        attach(p,shader);
        del_shader(shader);
    }
    link(p);
    query(p,0x8b82,&success);
    int invocations[3]={91,-1,37};
    query(p,0x887f,invocations+1);
    if (!success || invocations[0]!=91 || invocations[1]!=2 || invocations[2]!=37) return 113;
    if (index(p,0x92e6,"Counters")!=0 || index(p,0x92e5,"calls")!=0) return 114;
    const uint32_t properties[]={0x9306,0x9309,0x930a,0x930b};
    props(p,0x92e5,0,4,properties,4,&written,info);
    if (written!=4 || info[0] || info[1]!=1 || info[2] || info[3]) return 115;
    use(p);
    del_program(p);
    use(0);

    /* A patch program has two separate programmable tessellation stages.
     * Setting the input size never overwrites the linked output size. */
    LOAD_AS(void, patch, "glPatchParameteri", uint32_t, int);
    LOAD_AS(void, integer, "glGetIntegerv", uint32_t, int *);
    if (!patch || !integer || get_error()) return 116;
    int size[3]={13,0,17};
    integer(0x8e72,size+1);
    if (size[1]!=3) return 117;
    patch(0x8e72,4);
    patch(0x8e72,0);
    if (get_error()!=0x501) return 118;
    integer(0x8e72,size+1);
    if (size[0]!=13 || size[1]!=4 || size[2]!=17) return 119;
    const uint32_t tess_stages[]={0x8b31,0x8e88,0x8e87,0x8b30};
    const char *parts_tess[]={
        bodies[0],
        "layout(vertices=3) out;layout(std430,binding=0) buffer Calls {uint count;};"
        "void main(){atomicAdd(count,1u);"
        "gl_out[gl_InvocationID].gl_Position=gl_in[gl_InvocationID].gl_Position;"
        "if(gl_InvocationID==0){gl_TessLevelInner[0]=2.5;"
        "gl_TessLevelOuter[0]=2.5;gl_TessLevelOuter[1]=2.5;gl_TessLevelOuter[2]=2.5;}}",
        "layout(triangles,fractional_odd_spacing,cw) in;out vec4 tint;"
        "void main(){gl_Position=gl_in[0].gl_Position*gl_TessCoord.x+"
        "gl_in[1].gl_Position*gl_TessCoord.y+gl_in[2].gl_Position*gl_TessCoord.z;"
        "tint=vec4(gl_TessCoord,1.0);}",
        bodies[2]
    };
    p=program();
    for (int i=0;i<4;i++) {
        const char *parts[]={"#version 320 es\nprecision highp float;\n",parts_tess[i]};
        shader=make(tess_stages[i]);
        if (!shader) return 120;
        source(shader,2,parts,NULL);
        compile(shader);
        attach(p,shader);
        del_shader(shader);
        if (i==1) {
            link(p);
            query(p,0x8b82,&success);
            if (success) return 121;
        }
    }
    link(p);
    query(p,0x8b82,&success);
    if (!success || index(p,0x92e6,"Calls")!=0 || index(p,0x92e5,"count")!=0) return 122;
    const int expected[]={3,4,0x8e7b,0x900,0};
    for (int i=0;i<5;i++) {
        size[1]=-1;
        query(p,0x8e75+i,size+1);
        if (size[0]!=13 || size[1]!=expected[i] || size[2]!=17) return 123;
    }
    const uint32_t referenced[]={0x9306,0x9307,0x9308,0x9309};
    props(p,0x92e5,0,4,referenced,4,&written,info);
    if (written!=4 || info[0] || info[1]!=1 || info[2] || info[3]) return 124;
    use(p);
    del_program(p);
    use(0);
    if (get_error() || !gl->unbind(ctx) || gl->unbind(ctx)) return 8;
    gl->destroy(ctx);
    return 0;
}

/* Exercise desktop compatibility via the packaged function table. This
 * deliberately stops before submission and needs no DRM device. */
static int legacy(const struct g31_gl_api *gl) {
    LOAD_AS(void, begin, "glBegin", uint32_t);
    LOAD_AS(void, vertex, "glVertex3f", float, float, float);
    LOAD_AS(void, end, "glEnd", void);
    LOAD_AS(void, new_list, "glNewList", uint32_t, uint32_t);
    LOAD_AS(void, end_list, "glEndList", void);
    LOAD_AS(void, call_list, "glCallList", uint32_t);
    LOAD_AS(void, translate, "glTranslatef", float, float, float);
    LOAD_AS(void, mode, "glPolygonMode", uint32_t, uint32_t);
    LOAD_AS(void, edge, "glEdgeFlag", uint8_t);
    LOAD_AS(void, integer, "glGetIntegerv", uint32_t, int *);
    LOAD_AS(void, flags, "glEdgeFlagPointer", int, const void *);
    LOAD_AS(void, pointer, "glGetPointerv", uint32_t, void **);
    if (!mode||!edge||!integer||!flags||!pointer) return 107;
    LOAD_AS(uint32_t, error, "glGetError", void);
    if (!begin||!vertex||!end||!new_list||!end_list||!call_list||!translate||!error) return 11;
    void *modern=gl->create(0x30a2,NULL);
    if (!modern||!gl->bind(modern)) return 12;
    int poly[4]={19,0,0,23};
    mode(0x404,0x1b01);
    if (error()!=0x500) return 108;
    mode(0x408,0x1b00);
    integer(0xb40,poly+1);
    if (error()||poly[0]!=19||poly[1]!=0x1b00||poly[2]!=0x1b00||poly[3]!=23) return 109;
    begin(7);
    if (error()!=0x502||!gl->unbind(modern)) return 13;
    gl->destroy(modern);
    void *ctx=gl->create(G31_DESKTOP_COMPAT,NULL);
    if (!ctx||!gl->bind(ctx)) return 14;
    gl->configure(64,48,false);
    uint8_t mask[]={1,0,0,1};
    void *found=NULL;
    int stride=0;
    flags(2,mask);
    pointer(0x8093,&found);
    integer(0x808c,&stride);
    if (error()||found!=mask||stride!=2) return 111;
    new_list(42,0x1300);
    mode(0x404,0x1b01);
    mode(0x405,0x1b00);
    begin(7);
    edge(0);
    vertex(-0.5f,-0.5f,0.0f);
    edge(1);
    vertex(0.5f,-0.5f,0.0f);
    vertex(0.5f,0.5f,0.0f);
    vertex(-0.5f,0.5f,0.0f);
    end();
    end_list();
    if (gl->pending()||error()) return 15;
    translate(0.1f,0.0f,0.0f);
    call_list(42);
    integer(0xb40,poly+1);
    if (error()||poly[1]!=0x1b01||poly[2]!=0x1b00) return 110;
    if (!gl->pending()||error()||!gl->unbind(ctx)) return 16;
    gl->destroy(ctx);
    return 0;
}

#define LOAD(ret, name, ...) \
    LOAD_AS(ret, name, #name, __VA_ARGS__); \
    if (!name) return 21

/* Capacity is four bytes short of one whole clip-space triangle. The draw
 * still generates one primitive. A writable full triangle must reach the
 * missing-render-device boundary, without advancing either count. */
static int feedback(const struct g31_gl_api *gl, uint32_t program) {
    typedef uint32_t U;
    enum { BUFFER=0x8c8e, DISCARD=0x8c89, ANY=0x8c2f, GENERATED=0x8c87, WRITTEN=0x8c88 };
    LOAD(U, glGetError, void);
    LOAD(void, glTransformFeedbackVaryings, U, int, const char *const *, U);
    LOAD(void, glLinkProgram, U);
    LOAD(void, glGetProgramiv, U, U, int *);
    LOAD(void, glGenBuffers, int, U *);
    LOAD(void, glBindBuffer, U, U);
    LOAD(void, glBufferData, U, intptr_t, const void *, U);
    LOAD(void, glBindBufferRange, U, U, U, intptr_t, intptr_t);
    LOAD(void, glGenQueries, int, U *);
    LOAD(void, glBeginQuery, U, U);
    LOAD(void, glEndQuery, U);
    LOAD(void, glGetQueryObjectuiv, U, U, U *);
    LOAD(void, glBeginTransformFeedback, U);
    LOAD(void, glEndTransformFeedback, void);
    LOAD(void, glEnable, U);
    LOAD(void, glDisable, U);
    LOAD(void, glDrawArrays, U, int, int);
    LOAD(void *, glMapBufferRange, U, intptr_t, intptr_t, U);
    LOAD(uint8_t, glUnmapBuffer, U);
    const char *name="gl_Position";
    glTransformFeedbackVaryings(program,1,&name,0x8c8c);
    glLinkProgram(program);
    int n=0;
    glGetProgramiv(program,0x8c83,&n);
    if (glGetError() || n!=1) return 96;
    U b=0, q[3]={0};
    uint8_t guard[80];
    memset(guard,0xa5,sizeof guard);
    glGenBuffers(1,&b);
    glBindBuffer(BUFFER,b);
    glBufferData(BUFFER,sizeof guard,guard,0x88e8);
    glGenQueries(3,q);
    glEnable(DISCARD);
    glBeginQuery(GENERATED,q[0]);
    glBeginQuery(WRITTEN,q[1]);
    glBeginQuery(ANY,q[2]);
    for (int full=0;full<2;full++) {
        glBindBufferRange(BUFFER,0,b,12,44+4*full);
        glBeginTransformFeedback(4);
        if (glGetError()) return 97;
        glDrawArrays(4,0,3);
        if (glGetError()!=(full ? 0x502u : 0u)) return 98;
        glEndTransformFeedback();
    }
    glEndQuery(ANY);
    glEndQuery(WRITTEN);
    glEndQuery(GENERATED);
    U counts[3]={~0u,~0u,~0u};
    glGetQueryObjectuiv(q[0],0x8866,counts);
    glGetQueryObjectuiv(q[1],0x8866,counts+1);
    glGetQueryObjectuiv(q[2],0x8866,counts+2);
    if (glGetError() || counts[0]!=1 || counts[1] || counts[2] || gl->pending()) return 99;
    void *data=glMapBufferRange(BUFFER,0,sizeof guard,1);
    if (!data || memcmp(data,guard,sizeof guard) || !glUnmapBuffer(BUFFER)) return 100;
    glDisable(DISCARD);
    LOAD(void, glGetFloatv, U, float *);
    LOAD(void, glLineWidth, float);
    LOAD(void, glPolygonOffset, float, float);
    float range[4]={-1,-1,-1,-1};
    glGetFloatv(0x846e,range+1);
    if (range[0]!=-1 || range[1]!=1 || range[2]<3 || range[3]!=-1) return 101;
    glLineWidth(3.f);
    glLineWidth(0.f);
    if (glGetError()!=0x501) return 102;
    glGetFloatv(0xb21,range+1);
    if (range[1]!=3) return 103;
    glPolygonOffset(-1.25f,2.f);
    glGetFloatv(0x8038,range+1);
    if (range[1]!=-1.25f) return 104;
    glBeginQuery(GENERATED,q[0]);
    glDrawArrays(0,0,1);
    glDrawArrays(1,0,2);
    glDrawArrays(2,0,4);
    glEndQuery(GENERATED);
    glGetQueryObjectuiv(q[0],0x8866,counts);
    if (glGetError() || !gl->pending() || counts[0]!=6) return 105;
    /* The fixture's device-less context has no presentation destination. */
    gl->begin(0);
    return gl->pending() ? 106 : 0;
}

/* Read two padded, top-down BGRA rows through the vendor callback. The
 * destination is a PBO using a different pitch and component order. */
struct rows { int count, fail; };
static uint32_t fetch(void *opaque, uint64_t pos, uint8_t *out, size_t len) {
    struct rows *r=opaque;
    if (len!=8 || (pos!=80 && pos!=64)) return 0x501;
    if (++r->count==r->fail) return 0x502;
    const uint8_t source[2][8]={{39,29,19,49,131,121,111,141},{3,2,1,4,7,6,5,8}};
    memcpy(out,source[pos==80],len);
    return 0;
}

/* Desktop glGetTexImage must honor the same skips, row alignment and
 * bounds with client memory and a nonzero pixel pack buffer offset. */
static int packed_level(const struct g31_gl_api *gl) {
    typedef uint32_t U;
    enum { TEX=0xde1, PACK=0x88eb, RGBA=0x1908, U8=0x1401 };
    LOAD(U, glGetError, void);
    LOAD(void, glGetIntegerv, U, int *);
    LOAD(void, glTexSubImage2D, U, int, int, int, int, int, U, U, const void *);
    LOAD(void, glGetTexImage, U, int, U, U, void *);
    LOAD(void, glPixelStorei, U, int);
    LOAD(void, glGenBuffers, int, U *);
    LOAD(void, glBindBuffer, U, U);
    LOAD(void, glBufferData, U, ptrdiff_t, const void *, U);
    LOAD(void *, glMapBufferRange, U, ptrdiff_t, ptrdiff_t, U);
    LOAD(uint8_t, glUnmapBuffer, U);
    LOAD(void, glDeleteBuffers, int, const U *);
    const uint8_t pixels[16]={1,2,3,4, 5,6,7,8, 19,29,39,49, 111,121,131,141};
    glTexSubImage2D(TEX,1,0,0,2,2,RGBA,U8,pixels);
    glPixelStorei(0xd02,5); /* Five pixels, rounded up to 24 bytes. */
    glPixelStorei(0xd03,1);
    glPixelStorei(0xd04,2);
    glPixelStorei(0xd05,8);
    enum { OFFSET=12, FIRST=OFFSET+24+8, BYTES=96 };
    uint8_t actual[BYTES], expected[BYTES];
    memset(actual,0xa5,BYTES);
    memcpy(expected,actual,BYTES);
    memcpy(expected+FIRST,pixels,8);
    memcpy(expected+FIRST+24,pixels+8,8);
    glGetTexImage(TEX,1,RGBA,U8,actual+OFFSET);
    if (glGetError() || memcmp(expected,actual,BYTES)) return 51;
    U buffer=0;
    int bound=0;
    glGenBuffers(1,&buffer);
    glBindBuffer(PACK,buffer);
    glGetIntegerv(0x88ed,&bound);
    memset(actual,0xa5,BYTES);
    glBufferData(PACK,BYTES,actual,0x88e1);
    if (!buffer || bound!=(int)buffer || glGetError()) return 52;
    /* Offset 33 puts the final texel one byte past the store. */
    glGetTexImage(TEX,1,RGBA,U8,(void *)(uintptr_t)33);
    if (glGetError()!=0x502) return 53;
    glGetTexImage(TEX,1,RGBA,U8,(void *)(uintptr_t)OFFSET);
    const void *mapped=glMapBufferRange(PACK,0,BYTES,1);
    if (!mapped || glGetError() || memcmp(expected,mapped,BYTES)) return 54;
    if (!glUnmapBuffer(PACK)) return 55;
    glBufferData(PACK,BYTES,actual,0x88e1);
    struct g31_pixel_request q={{0,0,2,2},RGBA,U8,(void *)(uintptr_t)OFFSET};
    struct g31_pixel_source src={{2,2},64,16,true,true,false};
    struct rows reader={0,2};
    if (!gl->read_pixels || gl->read_pixels(q,src,&reader,fetch)!=0x502 ||
        reader.count!=2) return 57;
    mapped=glMapBufferRange(PACK,0,BYTES,1);
    if (!mapped || memcmp(actual,mapped,BYTES) || !glUnmapBuffer(PACK)) return 58;
    reader=(struct rows){0,0};
    if (gl->read_pixels(q,src,&reader,fetch) || reader.count!=2) return 59;
    mapped=glMapBufferRange(PACK,0,BYTES,1);
    if (!mapped || memcmp(expected,mapped,BYTES) || !glUnmapBuffer(PACK)) return 60;
    glDeleteBuffers(1,&buffer);
    glGetIntegerv(0x88ed,&bound);
    return bound || glGetError() ? 56 : 0;
}

/* The context has no device. Check the packaged GL entry point and the
 * vendor callback against the same bindings, including a clipped resolve. */
static int blits(const struct g31_gl_api *gl) {
    typedef uint32_t U;
    enum { FRAME=0x8d40, READ=0x8ca8, RB=0x8d41, COLOR=0x4000, NEAREST=0x2600 };
    LOAD(U, glGetError, void);
    LOAD(void, glGetIntegerv, U, int *);
    LOAD(void, glGenFramebuffers, int, U *);
    LOAD(void, glBindFramebuffer, U, U);
    LOAD(void, glDeleteFramebuffers, int, const U *);
    LOAD(void, glGenRenderbuffers, int, U *);
    LOAD(void, glBindRenderbuffer, U, U);
    LOAD(void, glRenderbufferStorageMultisample, U, int, U, int, int);
    LOAD(void, glGetRenderbufferParameteriv, U, U, int *);
    LOAD(void, glDeleteRenderbuffers, int, const U *);
    LOAD(void, glFramebufferRenderbuffer, U, U, U, U);
    LOAD(U, glCheckFramebufferStatus, U);
    LOAD(void, glBlitFramebuffer, int, int, int, int, int, int, int, int, U, U);
    LOAD(void, glEnable, U);
    LOAD(void, glDisable, U);
    LOAD(void, glScissor, int, int, int, int);
    const struct g31_frame_api *frame=gl->framebuffer();
    struct g31_blit_request q={{0,0,16,16},{0,0,16,16},COLOR,NEAREST};
    U written=~0u;
    if (!frame || !frame->blit || frame->blit(q,NULL,NULL,&written)!=0x506 || written) return 61;
    glBlitFramebuffer(0,0,16,16,0,0,16,16,COLOR,NEAREST);
    if (glGetError()!=0x506) return 62;
    U fb[2]={0}, rb[2]={0};
    glGenFramebuffers(2,fb);
    glGenRenderbuffers(2,rb);
    for (int i=0;i<2;i++) {
        int count=i ? 0 : 4, allocated=-1, samples=-1, buffers=-1;
        glBindFramebuffer(FRAME,fb[i]);
        glBindRenderbuffer(RB,rb[i]);
        glRenderbufferStorageMultisample(RB,count,0x8058,16,16);
        glGetRenderbufferParameteriv(RB,0x8cab,&allocated);
        glFramebufferRenderbuffer(FRAME,0x8ce0,RB,rb[i]);
        if (!fb[i] || !rb[i] || glCheckFramebufferStatus(FRAME)!=0x8cd5) return 63;
        glGetIntegerv(0x80a9,&samples);
        glGetIntegerv(0x80a8,&buffers);
        if (allocated!=count || samples!=count || buffers!=(count!=0) || glGetError()) return 64;
    }
    glBindFramebuffer(READ,fb[0]);
    glEnable(0xc11);
    glScissor(20,20,1,1);
    glBlitFramebuffer(0,0,16,16,0,0,16,16,COLOR,NEAREST);
    written=~0u;
    if (glGetError() || frame->blit(q,NULL,NULL,&written) || written ||
        frame->blit(q,NULL,NULL,NULL)) return 65;
    glDisable(0xc11);
    q.mask=0x500; /* Neither side has a depth or stencil attachment. */
    written=~0u;
    if (frame->blit(q,NULL,NULL,&written) || written) return 66;
    q.mask=COLOR;
    written=~0u;
    /* A live color copy must reach the missing-device check. */
    if (frame->blit(q,NULL,NULL,&written)!=0x502 || written) return 67;
    glBlitFramebuffer(0,0,16,16,0,0,16,16,COLOR,NEAREST);
    if (glGetError()!=0x502) return 68;
    glDeleteFramebuffers(2,fb);
    glDeleteRenderbuffers(2,rb);
    return glGetError() ? 69 : 0;
}

static _Thread_local const struct g31_gl_api *copy_gl;
static _Thread_local unsigned replayed, unexpected;
static void replay_copy(struct g31_copy_request r) {
    const struct g31_frame_copy *frame=(const void *)copy_gl->framebuffer();
    /* This calls back into the current context. The list runner must have
     * released its state lock before asking the vendor for the image. */
    uint32_t e=frame->copy_tex(r,NULL);
    if (e) copy_gl->record_error(e);
    ++replayed;
}
static void wrong_provider(struct g31_copy_request r) {
    (void)r;
    ++unexpected;
}

/* Check the actual installed core without a display or a DRM file. Distinct
 * uploaded pixels catch implementations that always read attachment zero. */
static int color_slots(const struct g31_gl_api *gl, uint32_t client) {
    typedef uint32_t U;
    enum { FRAME=0x8d40, TEX=0x0de1, RGBA=0x1908, BYTE=0x1401,
           FIRST=0x8ce0, MASK=0xc23, BLEND=0x0be2 };
    LOAD(U, glGetError, void);
    LOAD(void, glGenFramebuffers, int, U *);
    LOAD(void, glGenTextures, int, U *);
    LOAD(void, glBindTexture, U, U);
    LOAD(void, glTexImage2D, U, int, int, int, int, int, U, U, const void *);
    LOAD(void, glFramebufferTexture2D, U, U, U, U, int);
    LOAD(U, glCheckFramebufferStatus, U);
    LOAD(void, glReadBuffer, U);
    LOAD(void, glDrawBuffers, int, const U *);
    LOAD(void, glGetIntegerv, U, int *);
    LOAD(void, glColorMaski, U, uint8_t, uint8_t, uint8_t, uint8_t);
    LOAD(void, glGetBooleani_v, U, U, uint8_t *);
    LOAD(void, glEnablei, U, U);
    LOAD(uint8_t, glIsEnabledi, U, U);
    void *ctx=gl->create(client,NULL);
    const struct g31_frame_api *frame=gl->framebuffer();
    if (!ctx || !gl->bind(ctx) || !frame || !frame->read || !frame->bind) return 86;
    U fb=0, tex[8]={0}, slots[8]={0}, pixels[8]={0};
    glGenFramebuffers(1,&fb);
    glGenTextures(8,tex);
    frame->bind(FRAME,fb);
    for (U i=0;i<8;i++) {
        const U dst=client==0x30a2 ? 7-i : i;
        slots[i]=FIRST+dst;
        pixels[i]=0xf035ca10u+i;
        glBindTexture(TEX,tex[i]);
        glTexImage2D(TEX,0,0x8058,1,1,0,RGBA,BYTE,&pixels[i]);
        glFramebufferTexture2D(FRAME,FIRST+i,TEX,tex[i],0);
    }
    glDrawBuffers(8,slots);
    if (!fb || glCheckFramebufferStatus(FRAME)!=0x8cd5 || glGetError()) return 87;
    glEnablei(BLEND,7);
    glColorMaski(7,1,0,0,1);
    for (U i=0;i<8;i++) {
        uint8_t mask[5]={0,0,0,0,37};
        U got[3]={19,0,23};
        int location=-1;
        glGetIntegerv(0x8825+i,&location);
        glGetBooleani_v(MASK,i,mask);
        glReadBuffer(FIRST+i);
        frame->read(0,0,1,1,RGBA,BYTE,&got[1]);
        if (glGetError() || location!=(int)slots[i] || glIsEnabledi(BLEND,i)!=(i==7) ||
            mask[0]!=1 || mask[1]!=(i!=7) || mask[2]!=(i!=7) || mask[3]!=1 ||
            mask[4]!=37 || got[0]!=19 || got[1]!=pixels[i] || got[2]!=23) return 88;
    }
    /* Read attachment 7 into a distinct mip level. Patch it from 3,
     * switch the read route and verify through the original table prefix. */
    const struct g31_frame_copy *copy=(const void *)frame;
    LOAD(void, glTexParameteri, U, U, int);
    LOAD(void, glCopyTexImage2D, U, int, U, int, int, int, int, int);
    LOAD(void, glCopyTexSubImage2D, U, int, int, int, int, int, int, int);
    if (!copy->copy_tex) return 146;
    U dst=0, got=0;
    glGenTextures(1,&dst);
    glBindTexture(TEX,dst);
    glTexParameteri(TEX,0x813d,1);
    glTexParameteri(TEX,0x813c,1);
    glCopyTexImage2D(TEX,1,0x8058,0,0,1,1,0);
    if (!dst || glGetError()) return 147;
    glFramebufferTexture2D(FRAME,FIRST,TEX,dst,1);
    glReadBuffer(FIRST);
    frame->read(0,0,1,1,RGBA,BYTE,&got);
    if (glGetError() || got!=pixels[7]) return 148;
    glReadBuffer(FIRST+3);
    glCopyTexSubImage2D(TEX,1,0,0,0,0,1,1);
    glCopyTexSubImage2D(TEX,1,1,0,0,0,1,1);
    if (glGetError()!=0x501) return 149;
    glReadBuffer(FIRST);
    frame->read(0,0,1,1,RGBA,BYTE,&got);
    if (glGetError() || got!=pixels[3]) return 150;
    glReadBuffer(FIRST+6);
    struct g31_copy_request req={.target=TEX,.level=1,.rect={0,0,1,1},.sub=true};
    if (copy->copy_tex(req,NULL)) return 151;
    glReadBuffer(FIRST);
    frame->read(0,0,1,1,RGBA,BYTE,&got);
    if (glGetError() || got!=pixels[6]) return 152;
    if (client==G31_DESKTOP_COMPAT) {
        LOAD(void, glNewList,U,U);
        LOAD(void, glEndList,void);
        LOAD(void, glCallList,U);
        LOAD(void, glCallLists,int,U,const void *);
        LOAD(void, glListBase,U);
        const struct g31_frame_replay *list=(const void *)frame;
        if (!list->copy || !list->call || !list->calls) return 153;
        copy_gl=gl;
        glReadBuffer(0);
        glNewList(42,0x1300);
        list->copy(req,wrong_provider);
        glEndList();
        U ids[2]={1,1};
        glNewList(47,0x1300);
        glListBase(41);
        glCallLists(2,0x1405,ids);
        glEndList();
        ids[0]=ids[1]=99;
        if (replayed || unexpected || glGetError()) return 154;
        glReadBuffer(FIRST+2);
        list->call(47,replay_copy);
        if (glGetError() || replayed!=2 || unexpected) return 155;
        glReadBuffer(FIRST);
        frame->read(0,0,1,1,RGBA,BYTE,&got);
        if (glGetError() || got!=pixels[2]) return 156;
        glReadBuffer(FIRST+5);
        glNewList(42,0x1301);
        list->copy(req,replay_copy);
        glEndList();
        if (replayed!=3 || glGetError()) return 157;
        glReadBuffer(FIRST+1);
        const uint8_t names[]={6};
        list->calls(1,BYTE,names,replay_copy);
        if (replayed!=5 || unexpected || glGetError()) return 158;
        glReadBuffer(FIRST);
        frame->read(0,0,1,1,RGBA,BYTE,&got);
        if (glGetError() || got!=pixels[1]) return 159;
        glReadBuffer(FIRST+4);
        glCallList(42);
        glReadBuffer(FIRST);
        frame->read(0,0,1,1,RGBA,BYTE,&got);
        if (glGetError() || got!=pixels[4]) return 160;
        copy_gl=NULL;
    }
    if (glGetError() || !gl->unbind(ctx)) return 89;
    gl->destroy(ctx);
    return 0;
}

/* A barrier belongs to this command stream. With no render node the
 * recorded clear must still be pending when the boundary is inserted. */
static int advanced(const struct g31_gl_api *gl) {
    typedef uint32_t U;
    LOAD(U, glGetError, void);
    LOAD(void, glBlendBarrier, void);
    LOAD(void, glBlendEquation, U);
    LOAD(void, glBlendEquationi, U, U);
    LOAD(void, glBlendEquationSeparate, U, U);
    LOAD(void, glGetIntegeri_v, U, U, int *);
    void *ctx=gl->create(0x30a0,NULL);
    if (!ctx || !gl->bind(ctx)) return 90;
    const U modes[]={0x9294,0x9295,0x9296,0x9297,0x9298,0x9299,0x929a,0x929b,
                     0x929c,0x929e,0x92a0,0x92ad,0x92ae,0x92af,0x92b0};
    glBlendBarrier();
    if (glGetError() || gl->pending()) return 91;
    for (size_t i=0;i<sizeof(modes)/sizeof(*modes);i++) {
        int eq[3]={0,0,0xabc};
        glBlendEquation(modes[i]);
        glBlendEquationi(7,0x8006);
        glGetIntegeri_v(0x8009,0,eq);
        glGetIntegeri_v(0x883d,7,eq+1);
        if (glGetError() || eq[0]!=(int)modes[i] || eq[1]!=0x8006 || eq[2]!=0xabc) return 92;
        glBlendEquationSeparate(modes[i],modes[i]);
        if (glGetError()!=0x500) return 93;
    }
    gl->configure(8,8,false);
    if (gl->clear_mask(0x4000,0xff008000u)) return 94;
    glBlendBarrier();
    glBlendBarrier();
    if (!gl->pending() || glGetError() || !gl->unbind(ctx)) return 95;
    gl->destroy(ctx);
    return 0;
}

static int samplers(const struct g31_gl_api *gl, uint32_t client) {
    typedef uint32_t U;
    enum { TEX=0xde1, MAG=0x2800, BINDING=0x8919 };
    LOAD(U, glGetError, void);
    LOAD(void, glGetIntegerv, U, int *);
    LOAD(void, glGenSamplers, int, U *);
    LOAD(void, glBindSampler, U, U);
    LOAD(void, glSamplerParameteri, U, U, int);
    LOAD(void, glGetSamplerParameteriv, U, U, int *);
    LOAD(uint8_t, glIsSampler, U);
    LOAD(void, glDeleteSamplers, int, const U *);
    LOAD(void, glGenTextures, int, U *);
    LOAD(void, glBindTexture, U, U);
    LOAD(void, glTexStorage2D, U, int, U, int, int);
    LOAD(void, glGetTexLevelParameteriv, U, int, U, int *);
    LOAD(void, glGetTexParameteriv, U, U, int *);
    LOAD(void, glDeleteTextures, int, const U *);
    void *ctx=gl->create(client,NULL);
    if (!ctx || !gl->bind(ctx)) return 41;
    U sampler=0, texture=0;
    int value=-1, bound=-1, levels=-1, width=-1;
    glGenSamplers(1,&sampler);
    glBindSampler(0,sampler);
    glSamplerParameteri(sampler,MAG,0x2600);
    glGetIntegerv(BINDING,&bound);
    if (!glIsSampler(sampler) || bound!=(int)sampler || glGetError()) return 42;
    glSamplerParameteri(sampler,MAG,0x2700);
    if (glGetError()!=0x500) return 43;
    glGetSamplerParameteriv(sampler,MAG,&value);
    if (value!=0x2600 || glGetError()) return 44;
    glGenTextures(1,&texture);
    glBindTexture(TEX,texture);
    glTexStorage2D(TEX,3,0x8058,4,4);
    glGetTexParameteriv(TEX,0x912f,&value);
    glGetTexParameteriv(TEX,0x82df,&levels);
    glGetTexLevelParameteriv(TEX,1,0x1000,&width);
    if (!texture || value!=1 || levels!=3 || width!=2 || glGetError()) return 45;
    glTexStorage2D(TEX,1,0x8058,1,1);
    if (glGetError()!=0x502) return 46;
    glGetTexParameteriv(TEX,MAG,&value);
    if (value!=0x2601 || glGetError()) return 47;
    glDeleteSamplers(1,&sampler);
    glGetIntegerv(BINDING,&bound);
    if (bound || glIsSampler(sampler) || glGetError()) return 48;
    int result=client==0x30a2 ? packed_level(gl) : 0;
    if (!result) result=blits(gl);
    glDeleteTextures(1,&texture);
    glGetIntegerv(0x8069,&bound);
    if (bound || glGetError() || !gl->unbind(ctx)) return 49;
    gl->destroy(ctx);
    return result;
}

/* Packaged callbacks must preserve compressed bytes even if the device
 * would need to materialize another format on first sample. */
static int blocks(const struct g31_gl_api *gl, uint32_t client) {
    typedef uint32_t U;
    LOAD(U,glGetError,void);
    LOAD(void,glGetIntegerv,U,int *);
    LOAD(void,glGetTexLevelParameteriv,U,int,U,int *);
    LOAD(void,glCompressedTexImage2D,U,int,U,int,int,int,int,const void *);
    LOAD(void,glCompressedTexSubImage2D,U,int,int,int,int,int,U,int,const void *);
    LOAD(void,glGetCompressedTexImage,U,int,void *);
    void *c=gl->create(client,NULL);
    if (!c || !gl->bind(c)) return 125;
    int es=client==0x30a0;
    int count=0, formats[40]={-2};
    glGetIntegerv(0x86a2,&count);
    if (count!=(es?38:4)) return 126;
    formats[count+1]=-3;
    glGetIntegerv(0x86a3,formats+1);
    if (glGetError() || formats[0]!=-2 || formats[count+1]!=-3) return 127;
    for (int i=0;i<(es?2:1);i++) {
        const U target=0x0de1, format=es ? (i?0x93b0:0x9276) : 0x8dbc;
        int span=i?16:8;
        unsigned char raw[32], last[16], output[34];
        for (int j=0;j<32;j++) raw[j]=(unsigned char)(9*j+7);
        memset(last,89,sizeof(last));
        glCompressedTexImage2D(target,0,format,5,3,0,2*span,raw);
        glCompressedTexSubImage2D(target,0,4,0,1,3,format,span,last);
        int compressed=0, id=0;
        glGetTexLevelParameteriv(target,0,0x86a1,&compressed);
        glGetTexLevelParameteriv(target,0,0x1003,&id);
        if (glGetError() || !compressed || id!=(int)format) return 128;
        glCompressedTexSubImage2D(target,0,1,0,4,3,format,span,last);
        if (glGetError()!=0x502) return 129;
        if (!es) {
            int length=0;
            glGetTexLevelParameteriv(target,0,0x86a0,&length);
            memset(output,0xa5,sizeof(output));
            glGetCompressedTexImage(target,0,output+1);
            if (glGetError() || length!=2*span ||
                memcmp(raw,output+1,span) || memcmp(last,output+1+span,span) ||
                output[0]!=0xa5 || output[1+length]!=0xa5) return 130;
        }
    }
    if (!gl->unbind(c)) return 131;
    gl->destroy(c);
    return 0;
}

/* Record an indexed textured quad through the same public command names
 * used by a GLES application. Pending work stops at the actual DRM boundary.
 * The sources are arguments so an external compatibility check can also run
 * the versions packaged by an engine through this sequence. */
static int textured(const struct g31_gl_api *gl, uint32_t client,
                    const char *vs, const char *fs) {
    void *ctx = gl->create(client, NULL);
    if (!ctx || !gl->bind(ctx)) return 20;
    gl->configure(320, 240, false);
    typedef const void *Data;
    typedef uint32_t U;
    typedef uint8_t B;
    LOAD(U, glGetError, void);
    LOAD(U, glCreateShader, U);
    LOAD(U, glCreateProgram, void);
    LOAD(void, glShaderSource, U, int, const char *const *, const int *);
    LOAD(void, glCompileShader, U);
    LOAD(void, glGetShaderiv, U, U, int *);
    LOAD(void, glAttachShader, U, U);
    LOAD(void, glDeleteShader, U);
    LOAD(void, glLinkProgram, U);
    LOAD(void, glBindAttribLocation, U, U, const char *);
    LOAD(void, glGetProgramiv, U, U, int *);
    LOAD(int, glGetAttribLocation, U, const char *);
    LOAD(int, glGetUniformLocation, U, const char *);
    LOAD(void, glUseProgram, U);
    LOAD(void, glUniformMatrix4fv, int, int, B, const float *);
    LOAD(void, glUniform4fv, int, int, const float *);
    LOAD(void, glUniform1i, int, int);
    LOAD(void, glGenTextures, int, U *);
    LOAD(void, glBindTexture, U, U);
    LOAD(void, glTexImage2D, U, int, int, int, int, int, U, U, Data);
    LOAD(void, glTexParameteri, U, U, int);
    LOAD(void, glGenVertexArrays, int, U *);
    LOAD(void, glBindVertexArray, U);
    LOAD(void, glGenBuffers, int, U *);
    LOAD(void, glBindBuffer, U, U);
    LOAD(void, glBufferData, U, ptrdiff_t, Data, U);
    LOAD(void, glEnableVertexAttribArray, U);
    LOAD(void, glVertexAttribPointer, U, int, U, B, int, Data);
    LOAD(void, glDrawElements, U, int, U, Data);
    LOAD(void, glFrontFace, U);
    LOAD(void, glCullFace, U);
    LOAD(void, glEnable, U);
    LOAD(void, glBlendFunc, U, U);
    LOAD(void, glDeleteBuffers, int, const U *);
    LOAD(void, glDeleteTextures, int, const U *);
    LOAD(void, glDeleteProgram, U);
#undef LOAD
#undef LOAD_AS
    const U p = glCreateProgram();
    for (int i=0; i<2; ++i) {
        U s = glCreateShader(i ? 0x8b30 : 0x8b31);
        glShaderSource(s, 1, i ? &fs : &vs, NULL);
        glCompileShader(s);
        int ok = 0;
        glGetShaderiv(s, 0x8b81, &ok);
        if (!ok) return 22 + i;
        glAttachShader(p, s);
        glDeleteShader(s);
    }
    const char *names[] = {"vertexPosition", "vertexTexCoord", "vertexNormal", "vertexColor"};
    for (U i=0; i<4; ++i) glBindAttribLocation(p, i, names[i]);
    glLinkProgram(p);
    int linked = 0, inputs = 0, uniforms = 0;
    glGetProgramiv(p, 0x8b82, &linked);
    glGetProgramiv(p, 0x8b89, &inputs);
    glGetProgramiv(p, 0x8b86, &uniforms);
    if (!linked || inputs != 3 || uniforms != 3 || glGetError()) return 24;
    for (int i=0; i<4; ++i)
        if (glGetAttribLocation(p, names[i]) != (i == 2 ? -1 : i)) return 25;
    glUseProgram(p);
    int matrix = glGetUniformLocation(p, "mvp");
    int color = glGetUniformLocation(p, "colDiffuse");
    int unit = glGetUniformLocation(p, "texture0");
    if (matrix < 0 || color < 0 || unit < 0) return 26;
    const float mvp[16] = {1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    const float tint[4] = {1,.75f,1,.5f};
    glUniformMatrix4fv(matrix, 1, 0, mvp);
    glUniform4fv(color, 1, tint);
    glUniform1i(unit, 0);
    U texture = 0, vao = 0, buffers[2] = {0};
    glGenTextures(1, &texture);
    glBindTexture(0xde1, texture);
    const B texels[8] = {255,128,32,255, 0,0,0,128};
    glTexImage2D(0xde1, 0, 0x1908, 2, 1, 0, 0x1908, 0x1401, texels);
    glTexParameteri(0xde1, 0x2801, 0x2600);
    glFrontFace(0x901);
    glCullFace(0x405);
    glEnable(0xb44);
    glBlendFunc(0x302, 0x303);
    glEnable(0xbe2);
    if (glGetError()) return 27;
    struct Vertex { float xyz[3], uv[2]; B rgba[4]; };
    const struct Vertex quad[] = {
        {{-1,-1,0}, {0,0}, {255,255,255,255}},
        {{ 1,-1,0}, {1,0}, {  0,255,255,255}},
        {{ 1, 1,0}, {1,1}, {255,128,255,255}},
        {{-1, 1,0}, {0,1}, {255,255,  0,128}},
    };
    const uint16_t order[] = {0,1,2,0,2,3};
    glGenVertexArrays(1,&vao);
    glBindVertexArray(vao);
    glGenBuffers(2,buffers);
    glBindBuffer(0x8892,buffers[0]);
    glBufferData(0x8892,sizeof(quad),quad,0x88e8);
    glBindBuffer(0x8893,buffers[1]);
    glBufferData(0x8893,sizeof(order),order,0x88e4);
    glVertexAttribPointer(0,3,0x1406,0,sizeof(struct Vertex),NULL);
    glVertexAttribPointer(1,2,0x1406,0,sizeof(struct Vertex),(Data)offsetof(struct Vertex,uv));
    glVertexAttribPointer(3,4,0x1401,1,sizeof(struct Vertex),(Data)offsetof(struct Vertex,rgba));
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glEnableVertexAttribArray(3);
    if (glGetError() || gl->pending()) return 28;
    glDrawElements(4,6,0x1403,NULL);
    if (glGetError() || !gl->pending()) return 29;
    glDeleteBuffers(2,buffers);
    glDeleteTextures(1,&texture);
    glDeleteProgram(p);
    glUseProgram(0);
    if (glGetError() || !gl->pending() || !gl->unbind(ctx)) return 30;
    gl->destroy(ctx);
    return 0;
}

int main(void) {
    const struct g31_header *h=g31_get_api_v1(1,0,sizeof(struct g31_api_v1),G31_LINEAR|G31_PRIME|G31_BUFFER_TRANSFER|G31_GRAPHICS|G31_GL_COMPUTE|G31_COMPUTE_1D|G31_GL_PIXEL_TRANSFER|G31_GL_FRAME_BLIT|G31_GRAPHICS_MSAA4|G31_GRAPHICS_RESOLVE_REGIONS|G31_GRAPHICS_SAMPLED|G31_GRAPHICS_REVISION|G31_COMPUTE_UNIFORMS|G31_COMPUTE_ADDRESS|G31_COMPUTE_VISIBILITY|G31_COMPUTE_SUBGROUP|G31_COMPUTE_BALLOT|G31_COMPUTE_LAYOUT|G31_COMPUTE_DOT|G31_COMPUTE_ROBUST|G31_COMPUTE_WORKGROUP|G31_COMPUTE_TIMESTAMP|G31_GRAPHICS_PARAMETERS|G31_COMPUTE_INDIRECT|G31_GRAPHICS_INDEXED|G31_GRAPHICS_INDIRECT|G31_GRAPHICS_COUNT|G31_GL_COPY_TEX|G31_GL_COPY_LIST|G31_COMPUTE_ATOMIC|G31_GL_OCCLUSION);
    if (!h || h->major != 1 || h->bytes != sizeof(struct g31_api_v1) ||
        g31_get_api_v1(2,0,16,0) || g31_get_api_v1(1,0,sizeof(struct g31_api_v1)+1,0)) return 1;
    const struct g31_api_v1 *api=(const struct g31_api_v1 *)h;
    if (g31_get_api_v1(1,0,152,G31_BUFFER_TRANSFER) != h || !api->graphics()) return 12;
    const struct g31_graphics *graphics=api->graphics();
    if (graphics->compile(NULL,0,"main",NULL,0,"main") ||
        graphics->submit(NULL,NULL,NULL) || graphics->submit4(NULL,NULL,NULL,15,0)
        || graphics->resolve4(NULL,NULL,NULL)
        || graphics->resolve_region4(NULL,NULL,NULL,NULL)
        || graphics->sampled_binding(NULL,NULL,NULL) != -1
        || graphics->submit_sampled(NULL,NULL,NULL,NULL)
        || graphics->blit_sampled(NULL,NULL,NULL,NULL)
        || !graphics->gpu_revision || graphics->gpu_revision(NULL) != 0) return 13;
    graphics->destroy(NULL);
    const struct g31_graphics_parameters *params=(const void *)graphics;
    if (!params->compile_draw || !params->submit_draw ||
        params->compile_draw(NULL,0,"main",NULL,0,"main") ||
        params->submit_draw(NULL,NULL,NULL,NULL,NULL)) return 23;
    const struct g31_graphics_indexed *indexed=(const void *)graphics;
    const struct g31_vertex_gather gather={.index_offset=2,.vertex_offset=4,
        .vertex_bytes=24,.width=2,.count=3,.base=-7,.stride=8,.robust=1};
    if (!indexed->gather || indexed->gather(NULL,NULL,NULL,NULL,NULL) ||
        indexed->gather(NULL,NULL,NULL,NULL,&gather)) return 25;
    const struct g31_graphics_indirect *draw_ops=(const void *)graphics;
    const struct g31_indirect_draw command={.count=6,.samples=1,.sample_mask=1};
    if (!draw_ops->submit_indirect || draw_ops->submit_indirect(NULL,NULL,NULL,NULL,NULL) ||
        draw_ops->submit_indirect(NULL,NULL,NULL,&command,NULL)) return 26;
    const struct g31_graphics_count *count_ops=(const void *)graphics;
    const struct g31_count_draw counted={.base=command,.count_offset=4};
    if (!count_ops->submit_count || count_ops->submit_count(NULL,NULL,NULL,NULL,NULL) ||
        count_ops->submit_count(NULL,NULL,NULL,&counted,NULL)) return 27;
    if (g31_get_api_v1(1,0,sizeof(*api),G31_GRAPHICS_CLEAR)!=h) return 28;
    const struct g31_graphics_clear *clear_ops=(const void *)graphics;
    if (!clear_ops->clear_attachment || clear_ops->clear_attachment(NULL,NULL,NULL)) return 28;
    if (g31_get_api_v1(1,0,sizeof(*api),G31_GRAPHICS_SCISSOR)!=h) return 29;
    const struct g31_graphics_scissor *clip_ops=(const void *)graphics;
    if (!clip_ops->submit_scissored || clip_ops->submit_scissored(NULL,NULL,NULL,NULL,NULL)) return 29;
    if (g31_get_api_v1(1,0,144,G31_LINEAR|G31_PRIME) != h || !api->transfer_buffer ||
        api->transfer_buffer(NULL,NULL,0,NULL,0,4,0,NULL)) return 11;
    const struct g31_compute_uniforms *compute=(const struct g31_compute_uniforms *)api->compute();
    const struct g31_compute_address *address=(const struct g31_compute_address *)api->compute();
    if (!address || !address->buffer_address || !address->compile_address ||
        !address->destroy_address || !address->submit_address ||
        address->buffer_address(NULL,NULL) ||
        address->compile_address(NULL,0,NULL,NULL,0,NULL) ||
        address->submit_address(NULL,NULL,NULL,0,1,NULL,0)) return 15;
    address->destroy_address(NULL);
    const struct g31_compute_visibility *visibility=(const struct g31_compute_visibility *)api->compute();
    if (!visibility || !visibility->compile_visibility || !visibility->destroy_visibility ||
        !visibility->submit_visibility || visibility->compile_visibility(NULL,0,NULL,NULL,0,NULL) ||
        visibility->submit_visibility(NULL,NULL,NULL,0,NULL,0,1,0)) return 16;
    visibility->destroy_visibility(NULL);
    const struct g31_compute_subgroup *subgroup=(const struct g31_compute_subgroup *)api->compute();
    if (!subgroup || !subgroup->compile_subgroup || !subgroup->destroy_subgroup ||
        !subgroup->submit_subgroup || subgroup->compile_subgroup(NULL,0,NULL,NULL,0,NULL) ||
        subgroup->submit_subgroup(NULL,NULL,NULL,0,1,G31_SUBGROUP_STRIDE)) return 17;
    subgroup->destroy_subgroup(NULL);
    const struct g31_compute_ballot *ballot=(const struct g31_compute_ballot *)api->compute();
    if (!ballot || !ballot->compile_ballot || !ballot->destroy_ballot || !ballot->submit_ballot ||
        ballot->compile_ballot(NULL,0,NULL,NULL,0,NULL) ||
        ballot->submit_ballot(NULL,NULL,NULL,0,NULL,0,1,128)) return 18;
    ballot->destroy_ballot(NULL);
    const struct g31_compute_dot *dot=(const struct g31_compute_dot *)api->compute();
    uint32_t needs_standard=9;
    if (!dot || !dot->base.compile_layout ||
        dot->base.compile_layout(NULL,0,NULL,NULL,0,&needs_standard) || needs_standard ||
        !dot->compile_dot || !dot->destroy_dot || !dot->submit_dot ||
        dot->compile_dot(NULL,0,NULL,NULL,0,NULL) ||
        dot->submit_dot(NULL,NULL,NULL,0,NULL,0,1,G31_DOT_STRIDE)) return 19;
    dot->destroy_dot(NULL);
    const struct g31_compute_robust *robust=(const struct g31_compute_robust *)api->compute();
    if (!robust || !robust->uniform_block) return 20;
    struct g31_uniform_block block={1,2,3};
    if (robust->uniform_block(NULL,0,&block)!=-1 || block.bytes!=0) return 20;
    const g31_robust_submit slots[]={robust->standard,robust->visibility,
        robust->subgroup,robust->ballot,robust->dot};
    for (size_t i=0;i<sizeof(slots)/sizeof(*slots);i++)
        if (!slots[i] || slots[i](NULL,NULL,NULL,0,NULL,0,1,1)) return 20;
    const struct g31_compute_workgroup *wg=(const struct g31_compute_workgroup *)api->compute();
    struct g31_workgroup_info info={1,2,3,4};
    if (!wg || !wg->compile_workgroup || !wg->destroy_workgroup || !wg->submit_workgroup ||
        !wg->workgroup_limit || wg->workgroup_limit(NULL) ||
        wg->compile_workgroup(NULL,0,NULL,NULL,0,&info) ||
        info.set || info.binding || info.local_x || info.maintenance4 ||
        wg->submit_workgroup(NULL,NULL,NULL,0,NULL,0,1,G31_WORKGROUP_STRIDE)) return 21;
    wg->destroy_workgroup(NULL);
    const struct g31_compute_timestamp *ts=(const void *)api->compute();
    struct g31_timestamp_info timer={0};
    void *marker=NULL;
    uint64_t ticks=0;
    if (!ts->timestamp_info || !ts->write_timestamp || !ts->read_timestamp ||
        !ts->destroy_timestamp || ts->timestamp_info(NULL,&timer) ||
        ts->write_timestamp(NULL,&marker) || marker || ts->read_timestamp(NULL,&ticks)) return 22;
    ts->destroy_timestamp(NULL);
    const struct g31_compute_indirect *ind=(const void *)api->compute();
    const g31_indirect_submit submits[]={ind->standard,ind->visibility,ind->subgroup,ind->ballot,ind->dot,ind->workgroup};
    if (!ind->address || ind->address(NULL,NULL,NULL,0,0,NULL,0,NULL)) return 24;
    for (size_t i=0;i<sizeof(submits)/sizeof(*submits);i++)
        if (!submits[i] || submits[i](NULL,NULL,NULL,0,NULL,0,4,NULL)) return 24;
    const struct g31_compute_atomic *atom=(const void *)api->compute();
    struct g31_atomic_info atomic_info={0};
    if (!atom || !atom->compile_atomic || !atom->destroy_atomic || !atom->submit_atomic ||
        !atom->submit_atomic_indirect || atom->compile_atomic(NULL,0,NULL,NULL,0,&atomic_info) ||
        atom->submit_atomic(NULL,NULL,NULL,0,NULL,0,1,4) ||
        atom->submit_atomic_indirect(NULL,NULL,NULL,0,NULL,0,4,NULL)) return 25;
    atom->destroy_atomic(NULL);
    if (g31_get_api_v1(1,0,sizeof(*api),G31_COMPUTE_SCATTER)!=h) return 26;
    const struct g31_compute_scatter *scatter=(const void *)api->compute();
    struct g31_scatter_info scatter_info={0};
    if (!scatter || !scatter->compile_scatter || !scatter->submit_scatter || !scatter->destroy_scatter ||
        scatter->compile_scatter(NULL,0,NULL,NULL,0,&scatter_info) ||
        scatter->submit_scatter(NULL,NULL,NULL,0,NULL,0,1,4)) return 26;
    scatter->destroy_scatter(NULL);
    if (g31_get_api_v1(1,0,sizeof(*api),G31_COMPUTE_VECTOR)!=h) return 30;
    const struct g31_compute_vector *vec=(const void *)api->compute();
    struct g31_vector_info vector_info={0};
    if (!vec || !vec->compile_vector || !vec->vector_storage_bytes || !vec->submit_vector ||
        !vec->destroy_vector || !vec->vector_limit || vec->vector_limit(NULL) || vec->compile_vector(NULL,0,NULL,NULL,0,&vector_info) ||
        vec->vector_storage_bytes(NULL,1,1) || vec->submit_vector(NULL,NULL,NULL)) return 30;
    vec->destroy_vector(NULL);
    struct g31_uniforms uniforms = { .count=99 };
    if (!compute || !compute->uniforms || !compute->read_uniform ||
        g31_get_api_v1(1,0,144,G31_COMPUTE|G31_COMPUTE_1D) != h ||
        compute->uniforms(NULL,&uniforms) || compute->read_uniform(NULL,NULL,0,&uniforms.count) ||
        uniforms.count != 99) return 14;
    if (!api->compute() || api->compute()->gpu_id(NULL) ||
        api->compute()->grid(NULL,NULL,NULL) || api->compute()->read_dispatch(NULL,NULL,0,NULL) ||
        api->compute()->submit_1d(NULL,NULL,NULL,0,NULL,0,1,4) ||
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
    const struct g31_gl_occlusion *queries=(const void *)api->gl();
    if (!queries || !queries->pending || !queries->poll || queries->pending(1,false,false)) return 62;
    if (g31_get_api_v1(1,0,sizeof(*api),G31_GL_FRAME_HANDOFF)!=h) return 198;
    const struct g31_frame_handoff *transition=(const void *)api->gl()->framebuffer();
    if (!transition || !transition->try_bind ||
        transition->try_bind(0x8d40,0)!=G31_FRAME_DECLINED) return 199;
    int result=shaders(api->gl());
    if (result) return result;
    result = legacy(api->gl());
    if (result) return result;
    result = color_slots(api->gl(), 0x30a0);
    if (result) return result;
    result = color_slots(api->gl(), G31_DESKTOP_COMPAT);
    if (result) return result;
    result = color_slots(api->gl(), 0x30a2);
    if (result) return result;
    result = advanced(api->gl());
    if (result) return result;
    result = blocks(api->gl(), 0x30a0);
    if (result) return result;
    result = blocks(api->gl(), 0x30a2);
    if (result) return result;
    result = blocks(api->gl(), G31_DESKTOP_COMPAT);
    if (result) return result;
    result = samplers(api->gl(), 0x30a0);
    if (result) return result;
    result = samplers(api->gl(), 0x30a2);
    if (result) return result;
    return textured(api->gl(), 0x30a0,
        "#version 300 es\nprecision highp float; in vec3 vertexPosition; in vec2 vertexTexCoord;"
        "in vec4 vertexColor; uniform mat4 mvp; out vec4 c; out vec2 uv;"
        "void main(){c=vertexColor; uv=vertexTexCoord; gl_Position=mvp*vec4(vertexPosition,1.0);}",
        "#version 300 es\nprecision highp float; in vec2 uv; in vec4 c; out vec4 dst;"
        "uniform sampler2D texture0; uniform vec4 colDiffuse;"
        "void main(){vec4 t=texture(texture0,uv); dst=t*colDiffuse*c;}");
}
