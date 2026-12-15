/* Public EGL/GLVND application. Check compressed blocks and edge updates
 * in desktop core, compatibility and ES contexts. --reference is confined
 * to software Mesa. --board NODE requires G31_DIAGNOSTIC=1 and 50_g31.json.
 * Link with -lEGL -lOpenGL -lGLESv2 -lgbm. Neither route tests conformance. */
#define _POSIX_C_SOURCE 200809L
#include <EGL/egl.h>
#include <EGL/eglext.h>
#define GL_GLEXT_PROTOTYPES 1
#include <GL/glcorearb.h>
#include <gbm.h>
#include <fcntl.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

#define MESA_JSON "/usr/share/glvnd/egl_vendor.d/50_mesa.json"
#define TEST(condition) do { if (!(condition)) { \
    fprintf(stderr, "line %d failed %s (GL 0x%x)\n", __LINE__, #condition, glGetError()); \
    return false; } } while (0)

#define CHECK_GL() do { GLenum error = glGetError(); if (error != GL_NO_ERROR) { \
    fprintf(stderr, "line %d unexpected GL error 0x%x\n", __LINE__, error); return false; } } while (0)

enum profile { CORE, COMPAT, ES };
static const char *names[] = {"GL core", "GL compatibility", "GLES"};
enum { SIDE = 16, GUARD = 0xa5, PREFIX = 16, RAW = 96, PACK = SIDE*SIDE*4+32 };
enum { RGTC, EAC, ETC, PUNCH, ALPHA, ASTC };
struct format {
    GLenum token;
    int kind, width, height, bytes;
    bool snorm, srgb;
};
struct scene {
    GLuint program[2], framebuffer, color, vao, vbo, texture, unpack, pack;
    bool es;
};
static const char vertex[] =
    "in vec2 position;\n"
    "in vec2 coords;\n"
    "out vec2 uv;\n"
    "void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}\n";
static const char fragment[] =
    "in vec2 uv;\n"
    "uniform highp sampler2D source;\n"
    "out vec4 color;\n"
    "void main(){color=texture(source,uv);}\n";
static const char signed_fragment[] =
    "in vec2 uv;\n"
    "uniform highp sampler2D source;\n"
    "out vec4 color;\n"
    "void main(){color=texture(source,uv)*0.5+vec4(0.5);}\n";

static bool attach(GLuint program, enum profile api, GLenum stage, const char *body)
{
    const char *parts[] = {
        api == ES ? "#version 300 es\nprecision highp float;\n" :
        api == COMPAT ? "#version 140\n" : "#version 330 core\n", body
    };
    GLuint shader = glCreateShader(stage);
    TEST(shader);
    glShaderSource(shader,2,parts,NULL);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader,GL_COMPILE_STATUS,&ok);
    if (!ok) {
        char log[1024] = {0};
        glGetShaderInfoLog(shader,sizeof(log),NULL,log);
        fprintf(stderr,"Compile stage 0x%x failed %s\n",stage,log);
    } else {
        glAttachShader(program,shader);
    }
    glDeleteShader(shader);
    CHECK_GL();
    return ok == GL_TRUE;
}

static bool prepare(struct scene *s, enum profile api)
{
    for (int i = 0; i < 2; ++i) {
        GLuint p = s->program[i] = glCreateProgram();
        TEST(p && attach(p,api,GL_VERTEX_SHADER,vertex));
        TEST(attach(p,api,GL_FRAGMENT_SHADER,i ? signed_fragment : fragment));
        glBindAttribLocation(p,0,"position");
        glBindAttribLocation(p,1,"coords");
        glLinkProgram(p);
        GLint linked = 0;
        glGetProgramiv(p,GL_LINK_STATUS,&linked);
        TEST(linked && glGetAttribLocation(p,"position")==0 && glGetAttribLocation(p,"coords")==1);
        GLint unit = glGetUniformLocation(p,"source");
        TEST(unit >= 0);
        glUseProgram(p);
        glUniform1i(unit,0);
    }
    const GLfloat vertices[][4] = {
        {-1,-1,0,0}, {1,-1,1,0}, {-1,1,0,1},
        {-1,1,0,1}, {1,-1,1,0},  {1,1,1,1}
    };
    glGenFramebuffers(1,&s->framebuffer);
    glGenRenderbuffers(1,&s->color);
    glBindRenderbuffer(GL_RENDERBUFFER,s->color);
    glRenderbufferStorage(GL_RENDERBUFFER,GL_RGBA8,SIDE,SIDE);
    glBindFramebuffer(GL_FRAMEBUFFER,s->framebuffer);
    glFramebufferRenderbuffer(GL_FRAMEBUFFER,GL_COLOR_ATTACHMENT0,GL_RENDERBUFFER,s->color);
    TEST(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE);
    glGenVertexArrays(1,&s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1,&s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER,s->vbo);
    glBufferData(GL_ARRAY_BUFFER,sizeof(vertices),vertices,GL_STATIC_DRAW);
    glVertexAttribPointer(0,2,GL_FLOAT,GL_FALSE,16,NULL);
    glVertexAttribPointer(1,2,GL_FLOAT,GL_FALSE,16,(const void *)(uintptr_t)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glGenBuffers(1,&s->unpack);
    glGenBuffers(1,&s->pack);
    glGenTextures(1,&s->texture);
    glBindTexture(GL_TEXTURE_2D,s->texture);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MIN_FILTER,GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAG_FILTER,GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_S,GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_WRAP_T,GL_CLAMP_TO_EDGE);
    CHECK_GL();
    return true;
}

/* The following encoders construct known blocks, independently of the
 * installed driver. The pixel oracle uses the chosen endpoints and grid,
 * never compressed bytes returned by GL. */
static int selector(int x, int y, int seed) { return (3*x+y+seed)&7; }
static int endpoint(bool snorm, int seed, int end)
{
    int lo = snorm ? -96+seed : 24+seed;
    int hi = snorm ? 84-seed : 214-seed;
    return ((seed&1)==end) ? hi : lo;
}

static void encode_rgtc(GLubyte *dst, bool snorm, int seed)
{
    dst[0] = (GLubyte)endpoint(snorm,seed,0);
    dst[1] = (GLubyte)endpoint(snorm,seed,1);
    uint64_t indices = 0;
    for (int i = 0; i < 16; ++i)
        indices |= (uint64_t)selector(i%4,i/4,seed) << (3*i);
    for (int i = 0; i < 6; ++i)
        dst[2+i] = (GLubyte)(indices>>(8*i));
}

static int base(bool snorm, int seed)
{
    return snorm ? (seed&1 ? 31 : -26) : 84+5*seed;
}

static void encode_eac(GLubyte *dst, bool snorm, int seed)
{
    dst[0] = (GLubyte)base(snorm,seed);
    dst[1] = 0x40; /* multiplier 4, modifier table 0 */
    uint64_t indices = 0;
    for (int i = 0; i < 16; ++i)
        indices = (indices<<3) | (unsigned)selector(i/4,i%4,seed);
    for (int i = 0; i < 6; ++i)
        dst[2+i] = (GLubyte)(indices>>(40-8*i));
}

static int etc_base(bool punch, int channel, int seed)
{
    return punch ? 9+4*channel+seed : 2+channel+seed;
}

static void encode_etc(GLubyte *dst, bool punch, int seed)
{
    for (int i = 0; i < 3; ++i) {
        int n = etc_base(punch,i,seed);
        dst[i] = (GLubyte)(punch ? (n<<3)|2 : (n<<4)|(13-i));
    }
    dst[3] = 4; /* table pair 0/1, two 2x4 halves, opaque bit off */
    uint32_t selectors = 0;
    for (int i = 0; i < 16; ++i) {
        unsigned s = selector(i/4,i%4,seed)&3;
        selectors |= (s&1)<<i | (s>>1)<<(16+i);
    }
    for (int i = 0; i < 4; ++i)
        dst[4+i] = (GLubyte)(selectors>>(24-8*i));
}

static void bits(GLubyte *dst, int start, int n, unsigned value)
{
    for (int i = 0; i < n; ++i)
        dst[(start+i)/8] |= (GLubyte)(((value>>i)&1)<<((start+i)%8));
}

static int astc_endpoint(int channel, int seed, int end)
{
    const int low[] = {32,64,90,230}, high[] = {224,194,186,44};
    return end ? high[channel]-seed : low[channel]+seed;
}
static int grid(int x, int y, int seed) { return (x+2*y+seed)&3; }

static void encode_astc(GLubyte *dst, int seed)
{
    /* KHR_texture_compression_astc_hdr appendix C. A 4x4 grid of
     * two-bit weights fits even the smallest footprint. One partition,
     * LDR direct RGBA endpoints (CEM 12) and no blue contraction. */
    bits(dst,0,11,0x42);
    bits(dst,13,4,12);
    for (int i = 0; i < 8; ++i)
        bits(dst,17+8*i,8,(unsigned)astc_endpoint(i/2,seed,i&1));
    for (int i = 0; i < 16; ++i) {
        unsigned q = (unsigned)grid(i%4,i/4,seed);
        bits(dst,126-2*i,2,((q&1)<<1)|(q>>1));
    }
}

static void encode(const struct format *f, GLubyte *dst, int seed)
{
    memset(dst,0,(size_t)f->bytes);
    if (f->kind == ASTC)
        encode_astc(dst,seed);
    else if (f->kind == RGTC || f->kind == EAC) {
        for (int i=0; i<f->bytes; i+=8) {
            if (f->kind == RGTC)
                encode_rgtc(dst+i,f->snorm,seed+i/8);
            else
                encode_eac(dst+i,f->snorm,seed+i/8);
        }
    } else {
        if (f->kind == ALPHA)
            encode_eac(dst,false,seed);
        encode_etc(dst+f->bytes-8,f->kind==PUNCH,seed);
    }
}

static double rgtc(bool snorm, int x, int y, int seed)
{
    int a = endpoint(snorm,seed,0), b = endpoint(snorm,seed,1);
    int s = selector(x,y,seed);
    double scale = snorm ? 127.0 : 255.0;
    if (s < 2)
        return (s ? b : a)/scale;
    if (a <= b && s >= 6)
        return s == 7 ? 1.0 : snorm ? -1.0 : 0.0;
    int n = a > b ? 7 : 5;
    return ((n+1-s)*a+(s-1)*b)/(n*scale);
}

static double eac(bool snorm, bool alpha, int x, int y, int seed)
{
    const int table[] = {-3,-6,-9,-15,2,5,8,14};
    int v = base(snorm,seed)+4*table[selector(x,y,seed)];
    if (alpha)
        return v/255.0;
    return snorm ? v/1023.0*8 : (8*v+4)/2047.0;
}

static int weight(int x, int y, int seed)
{
    const int levels[] = {0,21,43,64};
    return levels[grid(x,y,seed)];
}
static int coord(int x, int n) { return (x*((1024+n/2)/(n-1))*3+32)>>6; }

static int astc_weight(const struct format *f, int x, int y, int seed)
{
    int u = coord(x,f->width), v = coord(y,f->height);
    int a = u>>4, b = v>>4, s = u&15, t = v&15;
    int diagonal = (s*t+8)>>4;
    return ((16-s-t+diagonal)*weight(a,b,seed)+(s-diagonal)*weight(a+1,b,seed)
          + (t-diagonal)*weight(a,b+1,seed)+diagonal*weight(a+1,b+1,seed)+8)>>4;
}

/* Invert the sRGB curve in double precision. Raising to 12/5 using
 * bisection keeps this SDK fixture independent of a separate math DSO. */
static double linear(double v)
{
    if (v <= 0.04045)
        return v/12.92;
    double x = (v+0.055)/1.055;
    double x4 = x*x*x*x;
    double target = x4*x4*x4, lo = 0., hi = 1.;
    for (int i = 0; i < 24; ++i) {
        double mid = (lo+hi)*0.5;
        if (mid*mid*mid*mid*mid < target)
            lo = mid;
        else
            hi = mid;
    }
    return (lo+hi)*0.5;
}

static void expected(const struct format *f, int x, int y, int seed, int rgba[4])
{
    double v[] = {0.,0.,0.,1.};
    if (f->kind == RGTC || f->kind == EAC) {
        for (int c = 0; c < f->bytes/8; ++c)
            v[c] = f->kind == RGTC ? rgtc(f->snorm,x,y,seed+c) : eac(f->snorm,false,x,y,seed+c);
    } else if (f->kind == ASTC) {
        int w = astc_weight(f,x,y,seed);
        for (int c = 0; c < 4; ++c) {
            int a = astc_endpoint(c,seed,0), b = astc_endpoint(c,seed,1);
            int blend = (64-w)*a + w*b;
            v[c] = f->srgb ? ((blend+32)>>6)/255.0 : blend/(64.0*255.0);
        }
    } else {
        bool punch = f->kind == PUNCH;
        int s = selector(x,y,seed)&3;
        int sub = x >= 2;
        int modifier = s&1 ? (sub ? 17 : 8) : punch ? 0 : sub ? 5 : 2;
        for (int c = 0; c < 3; ++c) {
            int n = etc_base(punch,c,seed);
            if (punch) {
                n += 2*sub;
                n = (n<<3)|(n>>2);
            } else {
                n = 17*(sub ? 13-c : n);
            }
            v[c] = (n+(s >= 2 ? -modifier : modifier))/255.0;
        }
        if (punch && s == 2)
            memset(v,0,sizeof(v));
        if (f->kind == ALPHA)
            v[3] = eac(false,true,x,y,seed);
    }
    for (int i = 0; i < 4; ++i) {
        if (f->snorm)
            v[i] = v[i]*0.5+0.5;
        if (f->srgb && i != 3)
            v[i] = linear(v[i]);
        rgba[i] = (int)(255*v[i]+0.5);
    }
}

static bool property(GLint level, GLenum key, GLint want)
{
    GLint values[] = {11,-1,37};
    glGetTexLevelParameteriv(GL_TEXTURE_2D,level,key,values+1);
    CHECK_GL();
    TEST(values[0]==11 && values[2]==37 && values[1]==want);
    return true;
}

static bool metadata(const struct format *f, int level, int w, int h, bool es)
{
    TEST(property(level,GL_TEXTURE_WIDTH,w) && property(level,GL_TEXTURE_HEIGHT,h));
    TEST(property(level,GL_TEXTURE_INTERNAL_FORMAT,(GLint)f->token));
    TEST(property(level,GL_TEXTURE_COMPRESSED,GL_TRUE));
    if (!es)
        TEST(property(level,GL_TEXTURE_COMPRESSED_IMAGE_SIZE,level ? f->bytes : 4*f->bytes));
    return true;
}

static bool map_bytes(GLenum target, GLubyte *data, size_t n)
{
    const void *src = glMapBufferRange(target,0,(GLsizeiptr)n,GL_MAP_READ_BIT);
    TEST(src);
    memcpy(data,src,n);
    TEST(glUnmapBuffer(target)==GL_TRUE);
    CHECK_GL();
    return true;
}

/* Desktop only. Raw output must keep the precise bit patterns of partial
 * blocks, including selectors for texels beyond the right/bottom edges. */
static bool compressed(const struct scene *s, int level, const GLubyte *want, int n, bool pbo)
{
    TEST(!s->es);
    GLubyte result[RAW], expected_bytes[RAW];
    memset(result,GUARD,sizeof(result));
    memset(expected_bytes,GUARD,sizeof(expected_bytes));
    memcpy(expected_bytes+PREFIX,want,(size_t)n);
    if (pbo) {
        glBindBuffer(GL_PIXEL_PACK_BUFFER,s->pack);
        glBufferData(GL_PIXEL_PACK_BUFFER,RAW,result,GL_DYNAMIC_DRAW);
        glGetCompressedTexImage(GL_TEXTURE_2D,level,(void *)(uintptr_t)(RAW-4));
        TEST(glGetError() == GL_INVALID_OPERATION);
        TEST(map_bytes(GL_PIXEL_PACK_BUFFER,result,RAW));
        for (int i = 0; i < RAW; ++i)
            TEST(result[i] == GUARD);
        glGetCompressedTexImage(GL_TEXTURE_2D,level,(void *)(uintptr_t)PREFIX);
        CHECK_GL();
        TEST(map_bytes(GL_PIXEL_PACK_BUFFER,result,RAW));
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
    } else {
        glGetCompressedTexImage(GL_TEXTURE_2D,level,result+PREFIX);
    }
    CHECK_GL();
    TEST(!memcmp(result,expected_bytes,RAW));
    return true;
}

static bool sample(const struct scene *s, const struct format *f, int level,
                   int w, int h, bool updated)
{
    glUseProgram(s->program[f->snorm]);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAX_LEVEL,level);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_BASE_LEVEL,level);
    glViewport(0,0,w,h);
    glClearColor(1.f,0.f,1.f,0.f);
    glClear(GL_COLOR_BUFFER_BIT);
    glDrawArrays(GL_TRIANGLES,0,6);
    glFinish();
    CHECK_GL();
    /* Use an aligned pack destination at a nonzero byte offset, including
     * row padding for odd widths. Check every byte in the backing store. */
    GLubyte got[PACK];
    memset(got,GUARD,PACK);
    int stride = (4*w+7)&~7;
    bool pbo = updated && level == 0;
    glPixelStorei(GL_PACK_ALIGNMENT,8);
    if (pbo) {
        glBindBuffer(GL_PIXEL_PACK_BUFFER,s->pack);
        glBufferData(GL_PIXEL_PACK_BUFFER,PACK,got,GL_DYNAMIC_DRAW);
        glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,(void *)(uintptr_t)PREFIX);
        CHECK_GL();
        TEST(map_bytes(GL_PIXEL_PACK_BUFFER,got,PACK));
        glBindBuffer(GL_PIXEL_PACK_BUFFER,0);
    } else {
        glReadPixels(0,0,w,h,GL_RGBA,GL_UNSIGNED_BYTE,got+PREFIX);
    }
    glPixelStorei(GL_PACK_ALIGNMENT,4);
    CHECK_GL();
    for (int i = 0; i < PACK; ++i) {
        int n = i-PREFIX;
        if (n < 0 || n >= h*stride || n%stride >= 4*w)
            TEST(got[i] == GUARD);
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            int block = x/f->width + 2*(y/f->height);
            int seed = level ? 4+level : updated && block == 3 ? 4 : block;
            int rgba[4];
            expected(f,x%f->width,y%f->height,seed,rgba);
            const GLubyte *pixel = got+PREFIX+y*stride+x*4;
            /* The software RGTC SNORM path rounds interpolated signed
             * endpoints and the final RGBA8 conversion independently.
             * Its largest observed difference is two codes. The extremes,
             * encoded endpoints and every other format allow just one. */
            int code = selector(x%f->width,y%f->height,seed);
            for (int c = 0; c < 4; ++c) {
                int index = (code+c)&7;
                int tolerance = f->kind==RGTC && f->snorm && c<f->bytes/8 &&
                                index>=2 && index<6 && ((seed+c)&1) ? 2 : 1;
                if (abs(rgba[c]-pixel[c]) > tolerance) {
                    fprintf(stderr, "Format 0x%x level %d updated %d pixel %d,%d expected "
                                    "%d,%d,%d,%d got %d,%d,%d,%d\n",
                            f->token,level,updated,x,y,rgba[0],rgba[1],rgba[2],rgba[3],
                            pixel[0],pixel[1],pixel[2],pixel[3]);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool reject(GLenum want)
{
    GLenum got = glGetError();
    if (got != want) {
        fprintf(stderr,"Expected GL error 0x%x got 0x%x\n",want,got);
        return false;
    }
    return glGetError()==GL_NO_ERROR;
}

static bool exercise_format(const struct scene *s, struct format format)
{
    const struct format *f = &format;
    int w = f->width+3, h = f->height+2, n = 4*f->bytes;
    TEST(w <= SIDE && h <= SIDE && PREFIX+n < RAW);
    GLubyte bytes[RAW], source[RAW], mapped[RAW];
    memset(bytes,GUARD,RAW);
    for (int i = 0; i < 4; ++i)
        encode(f,bytes+i*f->bytes,i);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_BASE_LEVEL,0);
    glTexParameteri(GL_TEXTURE_2D,GL_TEXTURE_MAX_LEVEL,0);
    memset(source,GUARD,RAW);
    memcpy(source+PREFIX,bytes,(size_t)n);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,s->unpack);
    glBufferData(GL_PIXEL_UNPACK_BUFFER,RAW,source,GL_STATIC_DRAW);
    glCompressedTexImage2D(GL_TEXTURE_2D,0,f->token,w,h,0,n,(const void *)(uintptr_t)PREFIX);
    CHECK_GL();
    TEST(map_bytes(GL_PIXEL_UNPACK_BUFFER,mapped,RAW) && !memcmp(mapped,source,RAW));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);
    TEST(metadata(f,0,w,h,s->es));
    if (!s->es)
        TEST(compressed(s,0,bytes,n,false));
    TEST(sample(s,f,0,w,h,false));

    GLubyte replacement[16];
    encode(f,replacement,4);
    glCompressedTexImage2D(GL_TEXTURE_2D,0,f->token,w,h,0,n-1,bytes);
    TEST(reject(GL_INVALID_VALUE));
    glCompressedTexSubImage2D(GL_TEXTURE_2D,0,1,0,f->width,f->height,f->token,f->bytes,replacement);
    TEST(reject(GL_INVALID_OPERATION));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,s->unpack);
    glCompressedTexSubImage2D(GL_TEXTURE_2D,0,f->width,f->height,3,2,
                              f->token,f->bytes,(const void *)(uintptr_t)(RAW-4));
    TEST(reject(GL_INVALID_OPERATION));
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER,0);

    glCompressedTexSubImage2D(GL_TEXTURE_2D,0,f->width,f->height,3,2,f->token,f->bytes,replacement);
    CHECK_GL();
    memcpy(bytes+3*f->bytes,replacement,(size_t)f->bytes);
    memset(replacement,0,sizeof(replacement));
    TEST(metadata(f,0,w,h,s->es));
    if (!s->es)
        TEST(compressed(s,0,bytes,n,true));
    TEST(sample(s,f,0,w,h,true));

    /* Every subsequent level fits in one block, down to a single texel. */
    for (int level = 1; w > 1 || h > 1; ++level) {
        w = w > 1 ? w/2 : 1;
        h = h > 1 ? h/2 : 1;
        encode(f,bytes,4+level);
        glCompressedTexImage2D(GL_TEXTURE_2D,level,f->token,w,h,0,f->bytes,bytes);
        CHECK_GL();
        TEST(metadata(f,level,w,h,s->es));
        if (!s->es)
            TEST(compressed(s,level,bytes,f->bytes,level%2 != 0));
        TEST(sample(s,f,level,w,h,true));
    }
    return true;
}

static bool features(enum profile api, bool reference)
{
    GLint count = -1;
    glGetIntegerv(GL_NUM_COMPRESSED_TEXTURE_FORMATS,&count);
    TEST(count >= 0 && count <= 512);
    unsigned listed = 0;
    if (count) {
        GLint formats[514] = {0};
        formats[0] = 73;
        formats[count+1] = 97;
        glGetIntegerv(GL_COMPRESSED_TEXTURE_FORMATS,formats+1);
        TEST(formats[0] == 73 && formats[count+1] == 97);
        for (int i = 1; i <= count; ++i)
            if (formats[i] >= 0x83f0 && formats[i] <= 0x83f3)
                listed |= 1u << (formats[i]-0x83f0);
    }
    GLint n = -1;
    glGetIntegerv(GL_NUM_EXTENSIONS,&n);
    TEST(n >= 0);
    bool compat = false, s3tc = false;
    for (int i = 0; i < n; ++i) {
        const char *ext = (const char *)glGetStringi(GL_EXTENSIONS,(GLuint)i);
        TEST(ext);
        compat |= !strcmp(ext,"GL_ARB_compatibility");
        s3tc |= !strcmp(ext,"GL_EXT_texture_compression_s3tc");
    }
    printf("%s compressed list %d, S3TC extension %d, DXT1 RGB/RGBA, DXT3, DXT5 mask 0x%x\n",
           names[api],count,s3tc,listed);
    CHECK_GL();
    if (reference) {
        GLint major = 0, minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION,&major);
        glGetIntegerv(GL_MINOR_VERSION,&minor);
        TEST(major>3 || (major==3 && minor >= (api==ES ? 2 : api==CORE ? 3 : 1)));
        if (api == CORE) {
            GLint profile = 0;
            glGetIntegerv(GL_CONTEXT_PROFILE_MASK,&profile);
            TEST(profile == GL_CONTEXT_CORE_PROFILE_BIT);
        }
        if (api == COMPAT)
            TEST(compat);
    }
    if (api == COMPAT) {
        typedef void (*edge_flag)(GLboolean);
        edge_flag edge = (edge_flag)eglGetProcAddress("glEdgeFlag");
        TEST(edge);
        GLboolean value = GL_TRUE;
        edge(GL_FALSE);
        glGetBooleanv(0x0b43 /* GL_EDGE_FLAG */,&value);
        TEST(value == GL_FALSE);
        edge(GL_TRUE);
        glGetBooleanv(0x0b43,&value);
        TEST(value == GL_TRUE);
    }
    CHECK_GL();
    return true;
}

static bool formats(const struct scene *s)
{
    int count = 0;
    if (!s->es) {
        for (int i = 0; i < 4; ++i) {
            struct format f = {GL_COMPRESSED_RED_RGTC1+(GLenum)i, RGTC,4,4,i<2?8:16,i&1,false};
            TEST(exercise_format(s,f));
            ++count;
        }
        printf("RGTC %d/4 signed and unsigned formats passed\n",count);
        return true;
    }
    for (int i = 0; i < 10; ++i) {
        int kind = i<4 ? EAC : i<6 ? ETC : i<8 ? PUNCH : ALPHA;
        int bytes = i==2 || i==3 || i>=8 ? 16 : 8;
        struct format f = {GL_COMPRESSED_R11_EAC+(GLenum)i,kind,4,4,bytes,i<4 && (i&1),i>=4 && (i&1)};
        TEST(exercise_format(s,f));
        ++count;
    }
    printf("ETC2/EAC %d/10 formats passed\n",count);
    static const int footprints[][2] = {
        {4,4},{5,4},{5,5},{6,5},{6,6},{8,5},{8,6},{8,8},
        {10,5},{10,6},{10,8},{10,10},{12,10},{12,12}
    };
    for (int srgb = 0; srgb < 2; ++srgb) {
        GLenum base_token = srgb ? GL_COMPRESSED_SRGB8_ALPHA8_ASTC_4x4_KHR : GL_COMPRESSED_RGBA_ASTC_4x4_KHR;
        for (int i = 0; i < 14; ++i) {
            struct format f = {base_token+(GLenum)i,ASTC,footprints[i][0],footprints[i][1],16,false,srgb};
            TEST(exercise_format(s,f));
            ++count;
        }
    }
    printf("ASTC LDR %d/28 linear and sRGB formats passed\n",count-10);
    return true;
}

static bool exercise(enum profile api, bool reference)
{
    struct scene s = {.es=api==ES};
    bool ok = features(api,reference) && prepare(&s,api) && formats(&s);
    glUseProgram(0);
    glDeleteProgram(s.program[0]);
    glDeleteProgram(s.program[1]);
    glDeleteBuffers(1,&s.vbo);
    glDeleteBuffers(1,&s.unpack);
    glDeleteBuffers(1,&s.pack);
    glDeleteTextures(1,&s.texture);
    glDeleteVertexArrays(1,&s.vao);
    glDeleteFramebuffers(1,&s.framebuffer);
    glDeleteRenderbuffers(1,&s.color);
    CHECK_GL();
    return ok;
}

static bool reference_env(void)
{
    /* Select the software stack before making any EGL or GL call. */
    return !setenv("__EGL_VENDOR_LIBRARY_FILENAMES", MESA_JSON, 1) &&
           !setenv("LIBGL_ALWAYS_SOFTWARE", "1", 1) &&
           !setenv("GALLIUM_DRIVER", "llvmpipe", 1) &&
           !setenv("MESA_LOADER_DRIVER_OVERRIDE", "swrast", 1) &&
           !setenv("EGL_PLATFORM", "surfaceless", 1) &&
           !unsetenv("G31_DIAGNOSTIC") && !unsetenv("DRI_PRIME") &&
           !unsetenv("LIBGL_DRIVERS_PATH");
}

static int render_node(const char *path)
{
    const char *enable = getenv("G31_DIAGNOSTIC");
    if (!enable || strcmp(enable, "1"))
        return -1;
    for (unsigned i = 128; i < 192; ++i) {
        char node[32];
        snprintf(node, sizeof(node), "/dev/dri/renderD%u", i);
        if (strcmp(node, path))
            continue;
        int fd = open(path, O_RDWR | O_CLOEXEC | O_NOFOLLOW | O_NOCTTY);
        struct stat st;
        if (fd < 0)
            return -1;
        if (fstat(fd, &st) == 0 && S_ISCHR(st.st_mode) &&
            major(st.st_rdev) == 226 && minor(st.st_rdev) == i)
            return fd;
        close(fd);
        break;
    }
    return -1;
}

static int run(EGLDisplay display, bool reference, enum profile client_api)
{
    int result = 2;
    bool es = client_api == ES;
    EGLenum api = es ? EGL_OPENGL_ES_API : EGL_OPENGL_API;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surface = EGL_NO_SURFACE;
    const EGLint attrs[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, es ? EGL_OPENGL_ES3_BIT : EGL_OPENGL_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8, EGL_NONE
    };
    const EGLint size[] = {EGL_WIDTH, SIDE, EGL_HEIGHT, SIDE, EGL_NONE};
    const EGLint core[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
    };
    const EGLint gles[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2, EGL_NONE};
    const EGLint old[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
    /* Mesa can upgrade an unprofiled 3.1 request to a core context.
     * Explicitly request compatibility on the reference and verify the
     * ARB extension, while the G31 diagnostic selector takes 3.1. */
    const EGLint compat[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 2,
        EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_COMPATIBILITY_PROFILE_BIT, EGL_NONE
    };
    EGLConfig config = NULL;
    EGLint n = 0, client = 0, major = 0;
    if (!eglBindAPI(api) || eglQueryAPI() != api ||
        !eglChooseConfig(display, attrs, &config, 1, &n) || n != 1)
        goto done;
    surface = eglCreatePbufferSurface(display, config, size);
    const EGLint *requested = es ? gles : client_api==CORE ? core : reference ? compat : old;
    ctx = eglCreateContext(display, config, EGL_NO_CONTEXT, requested);
    if (ctx == EGL_NO_CONTEXT || surface == EGL_NO_SURFACE ||
        !eglMakeCurrent(display, surface, surface, ctx) ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_TYPE, &client) || client != (EGLint)api ||
        !eglQueryContext(display, ctx, EGL_CONTEXT_CLIENT_VERSION, &major) || major < 3)
        goto done;
    const char *renderer = (const char *)glGetString(GL_RENDERER);
    const char *vendor = (const char *)glGetString(GL_VENDOR);
    if (!renderer || !vendor ||
        (reference && (strncmp(renderer, "llvmpipe (", 10) ||
                       (strcmp(vendor, "Mesa/X.org") && strcmp(vendor, "Mesa")))) ||
        (!reference && (strcmp(renderer, "Mali-G31 (Gizlet G31)") || strcmp(vendor, "Gizlet")))) {
        fprintf(stderr, "Unexpected GL vendor %s / renderer %s\n", vendor ? vendor : "(null)",
                renderer ? renderer : "(null)");
        goto done;
    }
    printf("%s %s vendor=%s renderer=%s\n", reference ? "CPU reference" : "G31 diagnostic",
           names[client_api], vendor, renderer);
    result = exercise(client_api, reference) ? 0 : 1;
done:
    if (result)
        fprintf(stderr, "Failed %s blocks test (EGL 0x%04x)\n", names[client_api], eglGetError());
    if (ctx != EGL_NO_CONTEXT) {
        if (!eglMakeCurrent(display, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT))
            result = 1;
        if (!eglDestroyContext(display, ctx))
            result = 1;
    }
    if (surface != EGL_NO_SURFACE && !eglDestroySurface(display, surface))
        result = 1;
    return result;
}

int main(int argc, char **argv)
{
    bool reference = argc == 2 && !strcmp(argv[1], "--reference");
    bool board = argc == 3 && !strcmp(argv[1], "--board");
    if (!reference && !board) {
        fprintf(stderr, "Usage: %s (--reference | --board /dev/dri/renderDNNN)\n", argv[0]);
        return 2;
    }
    int fd = -1, result = 2;
    struct gbm_device *gbm = NULL;
    EGLDisplay display = EGL_NO_DISPLAY;
    if (reference) {
        if (!reference_env())
            return 2;
        display = eglGetPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, NULL, NULL);
    } else {
        const char *json = getenv("__EGL_VENDOR_LIBRARY_FILENAMES");
        if (!json || json[0] != '/' || strchr(json, ':') ||
            strcmp(strrchr(json, '/') + 1, "50_g31.json")) {
            fputs("Select only the packaged 50_g31.json for board diagnostics\n", stderr);
            return 2;
        }
        fd = render_node(argv[2]);
        if (fd < 0) {
            fputs("Board mode requires G31_DIAGNOSTIC=1 and an explicit render node\n", stderr);
            return 2;
        }
        gbm = gbm_create_device(fd);
        const char *backend = gbm ? gbm_device_get_backend_name(gbm) : NULL;
        if (!backend || strcmp(backend, "g31"))
            goto done;
        display = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm, NULL);
    }
    if (display == EGL_NO_DISPLAY || !eglInitialize(display, NULL, NULL))
        goto done;
    const char *vendor = eglQueryString(display, EGL_VENDOR);
    if (!vendor || strcmp(vendor, reference ? "Mesa Project" : "G31")) {
        fprintf(stderr, "Unexpected EGL vendor %s\n", vendor ? vendor : "(null)");
        goto done;
    }
    result = run(display,reference,CORE);
    if (!result)
        result = run(display,reference,COMPAT);
    if (!result)
        result = run(display,reference,ES);
done:
    if (result == 2)
        fprintf(stderr, "Required EGL/GL provider unavailable (EGL 0x%04x)\n", eglGetError());
    if (display != EGL_NO_DISPLAY && !eglTerminate(display) && !result)
        result = 1;
    if (gbm)
        gbm_device_destroy(gbm);
    if (fd >= 0)
        close(fd);
    if (!result)
        puts(reference ? "llvmpipe blocks reference passed" : "G31 diagnostic blocks readback passed");
    return result;
}
