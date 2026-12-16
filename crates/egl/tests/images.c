/* GLES 3.1/3.2 image stores. The core-only recorder checks both shader
 * versions and rejects real work. Only a rendering context checks pixels. */
#define PROBE_NAME "image stores"
#define PROBE_SCENES 1
#define PROBE_ES_ONLY
#define EXTRA_PROCEDURES(X)                                          \
    X(glActiveTexture, PFNGLACTIVETEXTUREPROC)                       \
    X(glBindImageTexture, PFNGLBINDIMAGETEXTUREPROC)                 \
    X(glBindTexture, PFNGLBINDTEXTUREPROC)                           \
    X(glDeleteTextures, PFNGLDELETETEXTURESPROC)                     \
    X(glDispatchCompute, PFNGLDISPATCHCOMPUTEPROC)                   \
    X(glGenTextures, PFNGLGENTEXTURESPROC)                           \
    X(glGetActiveUniform, PFNGLGETACTIVEUNIFORMPROC)                 \
    X(glGetIntegeri_v, PFNGLGETINTEGERI_VPROC)                       \
    X(glGetUniformiv, PFNGLGETUNIFORMIVPROC)                         \
    X(glMemoryBarrier, PFNGLMEMORYBARRIERPROC)                       \
    X(glTexImage2D, PFNGLTEXIMAGE2DPROC)                             \
    X(glTexParameteri, PFNGLTEXPARAMETERIPROC)                       \
    X(glTexStorage2D, PFNGLTEXSTORAGE2DPROC)                         \
    X(glTexSubImage2D, PFNGLTEXSUBIMAGE2DPROC)                       \
    X(glUniform1i, PFNGLUNIFORM1IPROC)
#include "gl-probe.h"

enum { W = 13, H = 7, LEVELS = 3, UNIT = 2, SAMPLE = 1, TEX = GL_TEXTURE_2D };
struct pixel { GLubyte r, g, b, a; };
_Static_assert(sizeof(struct pixel) == 4, "RGBA8 texel");
struct scene {
    GLuint compute, sampler, vao, vbo, textures[2];
    struct pixel want[2][LEVELS][W * H];
    unsigned rejects, batches, dispatches, zero, written, clipped, images, sampled, guards;
};

static const char cs[] =
    "layout(local_size_x=4,local_size_y=2,local_size_z=1) in;\n"
    "layout(rgba8,binding=2) writeonly uniform highp image2D dst;\n"
    "void main(){ivec2 p=ivec2(gl_GlobalInvocationID.xy);"
    "imageStore(dst,p,vec4(float(p.x)*0.0625,float(p.y)*0.125,0.25,1.0));}\n";
static const char vs[] =
    "layout(location=0) in vec2 position;\n"
    "layout(location=1) in vec2 coords;\n"
    "out vec2 uv;\n"
    "void main(){uv=coords;gl_Position=vec4(position,0.0,1.0);}\n";
static const char fs[] =
    "in vec2 uv;\n"
    "uniform highp sampler2D source;\n"
    "layout(location=0) out vec4 color;\n"
    "void main(){color=texture(source,uv);}\n";

static bool attach(GLuint p, GLenum stage, unsigned profile, const char *body)
{
    const char *parts[] = {profile == ES31 ? "#version 310 es\n" : "#version 320 es\n",
                           "precision highp float;precision highp int;\n", body};
    return shader_source(p, stage, profile, 3, parts);
}

static bool prepare(struct scene *s, unsigned profile)
{
    s->compute = glCreateProgram();
    TEST(s->compute && attach(s->compute, GL_COMPUTE_SHADER, profile, cs));
    TEST(link_stages(s->compute, profile, false));
    GLint size[3] = {0};
    glGetProgramiv(s->compute, GL_COMPUTE_WORK_GROUP_SIZE, size);
    TEST(size[0] == 4 && size[1] == 2 && size[2] == 1);
    GLint location = glGetUniformLocation(s->compute, "dst"), unit = -1;
    TEST(location >= 0);
    glGetUniformiv(s->compute, location, &unit);
    TEST(unit == UNIT);
    GLint limit = 0, active = 0, length = -1, count = -1;
    GLenum type = 0;
    char name[8] = {0};
    glGetIntegerv(GL_MAX_COMPUTE_IMAGE_UNIFORMS, &limit);
    glGetProgramiv(s->compute, GL_ACTIVE_UNIFORMS, &active);
    glGetActiveUniform(s->compute, 0, sizeof(name), &length, &count, &type, name);
    CHECK_GL();
    TEST(limit >= 1 && active == 1 && count == 1 && type == GL_IMAGE_2D);
    TEST(length == 3 && !memcmp(name, "dst", 4));
    /* ES image bindings come from the shader layout qualifier. */
    glUniform1i(location, UNIT - 1);
    TEST(glGetError() == GL_INVALID_OPERATION);
    ++s->rejects;
    unit = -1;
    glGetUniformiv(s->compute, location, &unit);
    TEST(unit == UNIT);
    s->sampler = glCreateProgram();
    TEST(s->sampler && attach(s->sampler, GL_VERTEX_SHADER, profile, vs));
    TEST(attach(s->sampler, GL_FRAGMENT_SHADER, profile, fs) && link_program(s->sampler, profile));
    location = glGetUniformLocation(s->sampler, "source");
    TEST(location >= 0);
    glUniform1i(location, SAMPLE);
    const GLfloat quad[6][4] = {
        {-1,-1,0,0}, {1,-1,1,0}, {-1,1,0,1}, {-1,1,0,1}, {1,-1,1,0}, {1,1,1,1}
    };
    glGenVertexArrays(1, &s->vao);
    glBindVertexArray(s->vao);
    glGenBuffers(1, &s->vbo);
    glBindBuffer(GL_ARRAY_BUFFER, s->vbo);
    glBufferData(GL_ARRAY_BUFFER, sizeof(quad), quad, GL_STATIC_DRAW);
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 16, NULL);
    glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 16, (const void *)(uintptr_t)8);
    glEnableVertexAttribArray(0);
    glEnableVertexAttribArray(1);
    glActiveTexture(GL_TEXTURE0 + SAMPLE);
    glGenTextures(2, s->textures);
    TEST(s->textures[0] && s->textures[1] && s->vao && s->vbo);
    for (int t = 0; t < 2; ++t) {
        glBindTexture(TEX, s->textures[t]);
        glTexStorage2D(TEX, LEVELS, GL_RGBA8, W, H);
        TEST(integer(GL_TEXTURE_BINDING_2D, (GLint)s->textures[t]));
        glTexParameteri(TEX, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(TEX, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(TEX, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(TEX, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        for (int m = 0; m < LEVELS; ++m) {
            const int w = W >> m, h = H >> m;
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x)
                    s->want[t][m][x + w * y] = (struct pixel){
                        21 + x + t * 37, 97 + y + m * 23, 17 + x + 7 * y, 121 + t * 31 + m
                    };
            glTexSubImage2D(TEX, m, 0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, s->want[t][m]);
        }
    }
    CHECK_GL();
    return true;
}

static const GLenum keys[] = {
    GL_IMAGE_BINDING_NAME, GL_IMAGE_BINDING_LEVEL, GL_IMAGE_BINDING_LAYERED,
    GL_IMAGE_BINDING_LAYER, GL_IMAGE_BINDING_ACCESS, GL_IMAGE_BINDING_FORMAT
};

static bool binding(GLuint name, GLint level, GLenum access, GLenum format)
{
    const GLint expected[] = {(GLint)name, level, 0, 0, (GLint)access, (GLint)format};
    for (int i = 0; i < 6; ++i) {
        GLint got = -1;
        glGetIntegeri_v(keys[i], UNIT, &got);
        CHECK_GL();
        if (got != expected[i]) {
            fprintf(stderr, "binding %#x got %d expected %d\n", keys[i], got, expected[i]);
            return false;
        }
    }
    return true;
}

static bool reject(struct scene *s, GLenum expected)
{
    GLenum got = glGetError();
    if (got != expected) {
        fprintf(stderr, "reject %u expected %#x got %#x\n", s->rejects, expected, got);
        return false;
    }
    CHECK_GL();
    ++s->rejects;
    return binding(s->textures[0], 1, GL_WRITE_ONLY, GL_RGBA8);
}

static bool invalid(struct scene *s)
{
    GLint max = 0;
    glGetIntegerv(GL_MAX_IMAGE_UNITS, &max);
    TEST(max > UNIT && binding(0, 0, GL_READ_ONLY, GL_R32UI));
    GLuint a = s->textures[0], temp = 0, deleted = 0;
    glGenTextures(1, &temp);
    glGenTextures(1, &deleted);
    TEST(temp && deleted);
    glDeleteTextures(1, &deleted);
    glBindTexture(TEX, temp);
    glTexImage2D(TEX, 0, GL_RGBA8, 4, 4, 0, GL_RGBA, GL_UNSIGNED_BYTE, NULL);
    glBindImageTexture(UNIT, a, 1, GL_FALSE, 0, GL_WRITE_ONLY, GL_RGBA8);
    CHECK_GL();
    glBindImageTexture(max, a, 0, 0, 0, GL_READ_ONLY, GL_RGBA8);
    TEST(reject(s, GL_INVALID_VALUE));
    glBindImageTexture(UNIT, deleted, 0, 0, 0, GL_READ_ONLY, GL_RGBA8);
    TEST(reject(s, GL_INVALID_VALUE));
    glBindImageTexture(UNIT, a, -1, 0, 0, GL_READ_ONLY, GL_RGBA8);
    TEST(reject(s, GL_INVALID_VALUE));
    glBindImageTexture(UNIT, a, 0, 0, -1, GL_READ_ONLY, GL_RGBA8);
    TEST(reject(s, GL_INVALID_VALUE));
    glBindImageTexture(UNIT, a, 0, 0, 0, GL_WRITE_ONLY, GL_RGB8);
    TEST(reject(s, GL_INVALID_VALUE));
    glBindImageTexture(UNIT, temp, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    TEST(reject(s, GL_INVALID_OPERATION));
    for (int i = 0; i < 6; ++i) {
        GLint value = -1;
        glGetIntegeri_v(keys[i], max, &value);
        TEST(reject(s, GL_INVALID_VALUE) && value == -1);
        glGetIntegerv(keys[i], &value);
        TEST(reject(s, GL_INVALID_ENUM) && value == -1);
    }
    glDispatchCompute(1, 1, 1);
    TEST(reject(s, GL_INVALID_OPERATION));
    glDeleteTextures(1, &temp);
    glBindImageTexture(UNIT, 0, 2, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    TEST(binding(0, 2, GL_WRITE_ONLY, GL_RGBA8));
    return true;
}

static bool submit_image(struct scene *s, int t, int m, GLenum access, int gx, int gy, int gz)
{
    glBindImageTexture(UNIT, s->textures[t], m, GL_FALSE, 0, access, GL_RGBA8);
    TEST(binding(s->textures[t], m, access, GL_RGBA8));
    glDispatchCompute(gx, gy, gz);
    CHECK_GL();
    if (!(gx && gy && gz)) {
        ++s->zero;
        return true;
    }
#ifdef G31_UBO_RECORD
    /* This helper is only used for zero-sized dispatches in the recorder. */
    return false;
#else
    unsigned written = 0;
    const int w = W >> m, h = H >> m;
    for (int y = 0; y < gy * 2 && y < h; ++y) {
        for (int x = 0; x < gx * 4 && x < w; ++x) {
            s->want[t][m][x + y * w] = (struct pixel){
                (255 * x + 8) / 16, (255 * y + 4) / 8, 64, 255
            };
            ++written;
        }
    }
    ++s->dispatches;
    s->written += written;
    s->clipped += gx * gy * 8 - written;
    return true;
#endif
}

#ifndef G31_UBO_RECORD
static bool sample_all(struct scene *s)
{
    /* The next consumer fetches through a sampler. */
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    glUseProgram(s->sampler);
    for (int t = 0; t < 2; ++t) {
        glBindTexture(TEX, s->textures[t]);
        for (int m = 0; m < LEVELS; ++m) {
            const int w = W >> m, h = H >> m;
            glTexParameteri(TEX, GL_TEXTURE_MAX_LEVEL, m);
            glTexParameteri(TEX, GL_TEXTURE_BASE_LEVEL, m);
            glClearColor(0, 0, 0, 0);
            glClear(GL_COLOR_BUFFER_BIT);
            glViewport(1, 2, w, h);
            glDrawArrays(GL_TRIANGLES, 0, 6);
            struct pixel got[SIDE][SIDE];
            memset(got, 0x55, sizeof(got));
            glReadPixels(0, 0, SIDE, SIDE, GL_RGBA, GL_UNSIGNED_BYTE, got);
            CHECK_GL();
            for (int y = 0; y < SIDE; ++y) {
                for (int x = 0; x < SIDE; ++x) {
                    const bool inside = x >= 1 && x <= w && y >= 2 && y < h + 2;
                    const struct pixel expected = inside ? s->want[t][m][(y - 2) * w + x - 1] :
                                                         (struct pixel){0, 0, 0, 0};
                    const struct pixel a = got[y][x];
                    if (memcmp(&expected, &a, sizeof(a))) {
                        fprintf(stderr, "batch=%u tex=%d mip=%d (%d,%d) got %u/%u/%u/%u expected %u/%u/%u/%u\n",
                                s->batches, t, m, x, y, a.r, a.g, a.b, a.a,
                                expected.r, expected.g, expected.b, expected.a);
                        return false;
                    }
                    s->sampled += inside;
                    s->guards += !inside;
                }
            }
            ++s->images;
        }
        glTexParameteri(TEX, GL_TEXTURE_BASE_LEVEL, 0);
        glTexParameteri(TEX, GL_TEXTURE_MAX_LEVEL, LEVELS - 1);
    }
    ++s->batches;
    CHECK_GL();
    return true;
}

#endif

static bool probe(unsigned profile, bool reference, unsigned scene)
{
    (void)reference;
    (void)scene;
    struct scene s = {0};
    TEST(prepare(&s, profile));
    TEST(invalid(&s));
    glUseProgram(s.compute);
    TEST(submit_image(&s, 0, 0, GL_WRITE_ONLY, 0, 4, 1));
    TEST(submit_image(&s, 0, 0, GL_WRITE_ONLY, 4, 0, 1));
    TEST(submit_image(&s, 0, 0, GL_WRITE_ONLY, 4, 4, 0));
    TEST(s.zero == 3 && s.rejects == 20);
#ifdef G31_UBO_RECORD
    TEST(!dispatch->pending());
    glBindImageTexture(UNIT, s.textures[1], 1, GL_FALSE, 0, GL_READ_WRITE, GL_RGBA8);
    TEST(binding(s.textures[1], 1, GL_READ_WRITE, GL_RGBA8));
    glDispatchCompute(1, 1, 1);
    TEST(glGetError() == GL_INVALID_OPERATION && !dispatch->pending());
    glMemoryBarrier(GL_TEXTURE_FETCH_BARRIER_BIT);
    CHECK_GL();
#else
    TEST(sample_all(&s));
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    glUseProgram(s.compute);
    /* A1 gets a partial write. B0 is over-dispatched in both dimensions. */
    TEST(submit_image(&s, 0, 1, GL_WRITE_ONLY, 1, 1, 1));
    TEST(submit_image(&s, 1, 0, GL_READ_WRITE, 4, 4, 1));
    /* Redirect before the barrier. Both earlier destinations must be visible. */
    glBindImageTexture(UNIT, s.textures[0], 2, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
    TEST(sample_all(&s));
    glMemoryBarrier(GL_SHADER_IMAGE_ACCESS_BARRIER_BIT);
    glUseProgram(s.compute);
    TEST(submit_image(&s, 0, 0, GL_WRITE_ONLY, 3, 3, 1));
    TEST(submit_image(&s, 0, 2, GL_WRITE_ONLY, 1, 1, 1));
    TEST(submit_image(&s, 1, 1, GL_READ_WRITE, 2, 2, 1));
    TEST(sample_all(&s));
    TEST(s.batches == 3 && s.dispatches == 5 && s.written == 192 && s.clipped == 56);
    TEST(s.images == 18 && s.sampled == 672 && s.guards == 3936);
#endif
    glDeleteTextures(2, s.textures);
    TEST(binding(0, 0, GL_READ_ONLY, GL_R32UI));
    glDeleteBuffers(1, &s.vbo);
    glDeleteVertexArrays(1, &s.vao);
    glUseProgram(0);
    glDeleteProgram(s.sampler);
    glDeleteProgram(s.compute);
    CHECK_GL();
    printf(PREFIX "images glsl=%d dst=2 local=4x2x1 levels=3 rejected=%u empty=%u ",
           profile == ES31 ? 310 : 320, s.rejects, s.zero);
#ifdef G31_UBO_RECORD
    puts("no-device=invalid-operation pending=0 pixels=not-read");
#else
    printf("batches=%u dispatches=%u written=%u clipped=%u readbacks=%u sampled=%u guards=%u\n",
           s.batches, s.dispatches, s.written, s.clipped, s.images, s.sampled, s.guards);
#endif
    return true;
}
