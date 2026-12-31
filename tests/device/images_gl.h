// Images that compute shaders load and store, a part of glcheck.c. The model keeps
// the bytes of all texels.

struct texels {
    const char *name; // in shaders
    GLenum internal, format, type;
    int parts, bits;
    char kind; // f: floats, i and u: integers, n: from 0 to 1, s: from -1 to 1
};
static const struct texels image_texel[] = {
    {"rgba32f", GL_RGBA32F, GL_RGBA, GL_FLOAT, 4, 32, 'f'},
    {"rgba16f", GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, 4, 16, 'f'},
    {"r32f", GL_R32F, GL_RED, GL_FLOAT, 1, 32, 'f'},
    {"rgba8", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 8, 'n'},
    {"rgba8_snorm", GL_RGBA8_SNORM, GL_RGBA, GL_BYTE, 4, 8, 's'},
    {"rgba32i", GL_RGBA32I, GL_RGBA_INTEGER, GL_INT, 4, 32, 'i'},
    {"rgba16i", GL_RGBA16I, GL_RGBA_INTEGER, GL_SHORT, 4, 16, 'i'},
    {"rgba8i", GL_RGBA8I, GL_RGBA_INTEGER, GL_BYTE, 4, 8, 'i'},
    {"r32i", GL_R32I, GL_RED_INTEGER, GL_INT, 1, 32, 'i'},
    {"rgba32ui", GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, 4, 32, 'u'},
    {"rgba16ui", GL_RGBA16UI, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT, 4, 16, 'u'},
    {"rgba8ui", GL_RGBA8UI, GL_RGBA_INTEGER, GL_UNSIGNED_BYTE, 4, 8, 'u'},
    {"r32ui", GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, 1, 32, 'u'},
};
enum { IMAGE_FORMATS = sizeof image_texel / sizeof *image_texel, IT_RGBA8 = 3, IT_R32I = 8, IT_R32UI = 12, IT_R32F = 2 };

static int texel_size(const struct texels *f) { return f->parts * f->bits / 8; }
// Bytes that stand for ordinary numbers.
static void any_texel(const struct texels *f, void *to) {
    uint32_t v[4];
    for (int i = 0; i < 4; i++) v[i] = whole_next();
    if (f->kind == 'f' && f->bits == 32) for (int i = 0; i < 4; i++) v[i] = v[i] % 9 ? (v[i] & 0x807fffff) | ((v[i] >> 23 & 15) + 119) << 23 : 0;
    if (f->kind == 'f' && f->bits == 16) for (int i = 0; i < 4; i++) v[i] = (v[i] & 0x87ff87ff) | 0x38003800;
    if (f->kind == 's') for (int i = 0; i < 4; i++) ((signed char *)v)[i] = (signed char)((int)(v[i] % 255) - 127); // -128 is -1 as well
    memcpy(to, v, (size_t)texel_size(f));
}
static float half_float(uint32_t h) {
    float v = ldexpf((float)(h & 1023) + ((h >> 10 & 31) ? 1024 : 0), (int)(h >> 10 & 31) - ((h >> 10 & 31) ? 25 : 24));
    return h >> 15 & 1 ? -v : v;
}
// What a shader finds.
static void texel_load(const struct texels *f, const void *from, numbers n) {
    const unsigned char *b = from;
    for (int i = 0; i < 4; i++) {
        uint32_t v = 0;
        if (i >= f->parts) {
            n[i] = i < 3 ? 0 : f->kind == 'i' || f->kind == 'u' ? 1 : bits_of(1);
            continue;
        }
        memcpy(&v, b + i * f->bits / 8, (size_t)f->bits / 8);
        int32_t s = (int32_t)(v << (32 - f->bits)) >> (32 - f->bits);
        n[i] = f->bits == 32 || f->kind == 'u' ? v : f->kind == 'i' ? (uint32_t)s : f->kind == 'f' ? bits_of(half_float(v))
             : f->kind == 'n' ? bits_of((float)v / 255) : bits_of(s < -127 ? -1 : (float)s / 127);
    }
}
static int same_texel(const struct texels *f, const numbers want, const numbers got) {
    for (int i = 0; i < 4; i++) {
        if (want[i] == got[i]) continue;
        if (f->kind != 'n' && f->kind != 's') return 0;
        if (!(fabsf(as_float(want[i]) - as_float(got[i])) < 1e-6f)) return 0;
    }
    return 1;
}

// A texture with levels, and the bytes that it has to have.
struct stored {
    const struct texels *f;
    struct images t;
    unsigned char *bytes[6];
    int layer, level; // that shaders see alone, if there is one, and the first level
};
static void bind_stored(int unit, const struct stored *s, int level, GLenum access) {
    glBindImageTexture((GLuint)unit, s->t.tex, s->level + level, s->layer < 0, s->layer < 0 ? 0 : s->layer, access, s->f->internal);
}
static const char *const image_types[] = {"imageCube", "image2DArray", "image3D", "image2D"};
static size_t texels_in(const struct images *t, int level) { return (size_t)(at_level(t->w, level) * at_level(t->h, level) * images_in(t, level)); }
static struct stored stored_new(int format, int kind, int w, int h, int n, int levels) {
    struct stored s = {.f = &image_texel[format], .layer = -1};
    images_new(&s.t, kind, w, h, n, GL_NEAREST_MIPMAP_NEAREST, GL_NEAREST);
    if (levels < s.t.levels) s.t.levels = levels;
    images_storage(&s.t, s.f->internal);
    for (int l = 0; l < s.t.levels; l++) s.bytes[l] = calloc(texels_in(&s.t, l), (size_t)texel_size(s.f));
    return s;
}
static void *stored_texel(const struct stored *s, int image, int level, int x, int y) {
    return s->bytes[level] + ((size_t)(image * at_level(s->t.h, level) + y) * (size_t)at_level(s->t.w, level) + (size_t)x) * (size_t)texel_size(s->f);
}
static void stored_any(struct stored *s, int level) { // other numbers in the model
    for (size_t i = 0; i < texels_in(&s->t, level); i++) any_texel(s->f, s->bytes[level] + i * (size_t)texel_size(s->f));
}
static void stored_upload(const struct stored *s, int level) {
    const struct images *t = &s->t;
    int w = at_level(t->w, level), h = at_level(t->h, level), n = images_in(t, level);
    size_t layer = (size_t)(w * h * texel_size(s->f));
    glBindTexture(images_target(t), t->tex);
    if (t->kind == I_ARRAY || t->kind == I_VOLUME) glTexSubImage3D(images_target(t), level, 0, 0, 0, w, h, n, s->f->format, s->f->type, s->bytes[level]);
    else for (int i = 0; i < n; i++) glTexSubImage2D(t->kind == I_CUBE ? GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)i : GL_TEXTURE_2D, level, 0, 0, w, h, s->f->format, s->f->type, s->bytes[level] + layer * (size_t)i);
    no_error("uploading a level");
}

// A compute shader for images. `$t` in the text is the type of one of these, `$f` its
// format, and `$v` the type of its texels.
static GLuint image_kernel(const struct texels *f, int kind, const char *text) {
    char all[3000] = "#version 310 es\n#extension GL_OES_shader_image_atomic : enable\nprecision highp float;\nprecision highp int;\n", *at = all + strlen(all);
    const char *letter = f->kind == 'i' ? "i" : f->kind == 'u' ? "u" : "";
    for (; *text; text++) {
        if (*text != '$') { *at++ = *text; continue; }
        text++;
        if (*text == 't') at += sprintf(at, "highp %s%s", letter, image_types[kind]);
        else if (*text == 's') at += sprintf(at, "highp %ssampler%s", letter, image_types[kind] + 5);
        else if (*text == 'f') at += sprintf(at, "%s", f->name);
        else at += sprintf(at, "%svec4", letter);
    }
    *at = 0;
    return kernel(all);
}

// Fill a level with the numbers of the model, and try to write beside it.
static GLuint filler_of(const struct texels *f, int kind) {
    static struct { const struct texels *f; int kind; GLuint p; } known[8];
    static int used;
    for (int i = 0; i < 8; i++) if (known[i].f == f && known[i].kind == kind && known[i].p) return known[i].p;
    char text[1500];
    snprintf(text, sizeof text, "layout(local_size_x = 8, local_size_y = 4) in;\nlayout($f, binding = 1) writeonly uniform $t to;\n"
             "layout(std430, binding = 0) readonly buffer In { uvec4 v[]; };\nuniform ivec3 size;\nvoid main() {\n"
             "  ivec3 p = ivec3(gl_GlobalInvocationID) - 1;\n  uint n = uint((p.z * size.y + p.y) * size.x + p.x);\n"
             "  bool inside = all(greaterThanEqual(p, ivec3(0))) && all(lessThan(p, size));\n"
             "  uvec4 bits = inside ? v[n] : uvec4(1u);\n  %simageStore(to, %s, %s);\n}\n",
             kind == I_FLAT ? "if (p.z == 0) " : "", kind == I_FLAT ? "p.xy" : "p", // a flat one has no third axis to leave
             f->kind == 'i' ? "ivec4(bits)" : f->kind == 'u' ? "bits" : "uintBitsToFloat(bits)");
    int i = used++ % 8;
    known[i].f = f, known[i].kind = kind;
    return known[i].p = image_kernel(f, kind, text);
}
static void stored_fill(const struct stored *s, int level) {
    const struct images *t = &s->t;
    int w = at_level(t->w, level), h = at_level(t->h, level), n = images_in(t, level);
    size_t count = texels_in(t, level);
    numbers *v = malloc(count * sizeof *v);
    for (size_t i = 0; i < count; i++) texel_load(s->f, s->bytes[level] + i * (size_t)texel_size(s->f), v[i]);
    GLuint p = filler_of(s->f, t->kind), b = storage(0, count * 4, v);
    free(v);
    bind_stored(1, s, level, GL_WRITE_ONLY);
    glUseProgram(p);
    glUniform3i(uniform_of(p, "size"), w, h, n);
    dispatch((w + 2 + 7) / 8, (h + 2 + 3) / 4, n + 2);
    glDeleteBuffers(1, &b);
}

// All texels of a level as a shader loads them, and some beside it. `how`: 0 with
// imageLoad, 1 with a sampler. The result comes later.
static const char SIDES[] = "vec3 side(int i, vec2 c) {\n  return i == 0 ? vec3(1.0, -c.y, -c.x) : i == 1 ? vec3(-1.0, -c.y, c.x) : i == 2 ? vec3(c.x, 1.0, c.y)\n"
                            "       : i == 3 ? vec3(c.x, -1.0, -c.y) : i == 4 ? vec3(c.x, -c.y, 1.0) : vec3(-c.x, -c.y, -1.0);\n}\n";
static GLuint loader_of(const struct texels *f, int kind, int how) {
    static struct { const struct texels *f; int kind, how; GLuint p; } known[8];
    static int used;
    for (int i = 0; i < 8; i++) if (known[i].f == f && known[i].kind == kind && known[i].how == how && known[i].p) return known[i].p;
    char text[2000];
    const char *lookup = !how ? kind == I_FLAT ? "imageLoad(from, p.xy)" : "imageLoad(from, p)"
                       : kind == I_CUBE ? "textureLod(from, side(p.z, (vec2(p) + 0.5) / vec2(size) * 2.0 - 1.0), float(level))"
                       : kind == I_FLAT ? "texelFetch(from, p.xy, level)" : "texelFetch(from, p, level)";
    snprintf(text, sizeof text, "layout(local_size_x = 8, local_size_y = 4) in;\n%s\nlayout(std430, binding = 0) writeonly buffer Out { ivec4 seen; uvec4 v[]; };\n"
             "uniform ivec3 size;\nuniform int level;\n%svoid main() {\n  ivec3 p = ivec3(gl_GlobalInvocationID) - %d;\n  ivec3 g = size + ivec3(%s);\n"
             "  if (any(greaterThanEqual(gl_GlobalInvocationID, uvec3(g)))) return;\n"
             "  uint n = (gl_GlobalInvocationID.z * uint(g.y) + gl_GlobalInvocationID.y) * uint(g.x) + gl_GlobalInvocationID.x;\n"
             "  $v c = %s;\n  v[n] = %s;\n  if (n == 0u) seen = ivec4(%s);\n}\n",
             how ? "uniform $s from;" : "layout($f, binding = 1) readonly uniform $t from;", how ? SIDES : "", !how, how ? "0" : kind == I_FLAT ? "2, 2, 0" : "2",
             lookup, f->kind == 'i' || f->kind == 'u' ? "uvec4(c)" : "floatBitsToUint(c)",
             how ? "0" : kind == I_ARRAY || kind == I_VOLUME ? "imageSize(from), 0" : "imageSize(from), 0, 0");
    int i = used++ % 8;
    known[i].f = f, known[i].kind = kind, known[i].how = how;
    return known[i].p = image_kernel(f, kind, text);
}
static GLuint stored_load(const struct stored *s, int level, int how) {
    const struct images *t = &s->t;
    int w = at_level(t->w, level), h = at_level(t->h, level), n = images_in(t, level), more = how ? 0 : 2, deep = t->kind == I_FLAT ? 0 : more;
    GLuint p = loader_of(s->f, t->kind, how), b = storage(0, 4 + (size_t)((w + more) * (h + more) * (n + deep)) * 4, 0);
    glUseProgram(p);
    if (how) glActiveTexture(GL_TEXTURE0), glBindTexture(images_target(t), t->tex), glUniform1i(uniform_of(p, "level"), level);
    else bind_stored(1, s, level, GL_READ_ONLY);
    glUniform3i(uniform_of(p, "size"), w, h, n);
    dispatch((w + more + 7) / 8, (h + more + 3) / 4, n + deep);
    return b;
}
static void stored_compare(const struct stored *s, int level, int how, GLuint b, const char *when) {
    const struct images *t = &s->t;
    int w = at_level(t->w, level), h = at_level(t->h, level), n = images_in(t, level), more = how ? 0 : 1, deep = t->kind == I_FLAT ? 0 : more;
    const uint32_t *got = look_into(b, 0, 4 + (size_t)((w + 2 * more) * (h + 2 * more) * (n + 2 * deep)) * 4), *at = got + 4;
    if (!how && (got[0] != (uint32_t)w || got[1] != (uint32_t)h || got[2] != (uint32_t)(t->kind == I_ARRAY || t->kind == I_VOLUME ? n : 0)))
        fail("%s: level %d has a size of %d %d %d", when, level, (int)got[0], (int)got[1], (int)got[2]);
    for (int i = -deep; i < n + deep; i++)
        for (int y = -more; y < h + more; y++)
            for (int x = -more; x < w + more; x++, at += 4) {
                numbers want = {0};
                int inside = i >= 0 && i < n && y >= 0 && y < h && x >= 0 && x < w;
                if (inside) texel_load(s->f, stored_texel(s, i, level, x, y), want);
                else want[3] = at[3] ? s->f->kind == 'i' || s->f->kind == 'u' ? 1 : bits_of(1) : 0; // both are right
                if (!same_texel(s->f, want, at))
                    fail("%s: image %d level %d, texel %d,%d is %x %x %x %x instead of %x %x %x %x", when, i, level, x, y, at[0], at[1], at[2], at[3], want[0], want[1], want[2], want[3]);
            }
    look_away();
    glDeleteBuffers(1, &b);
}
static void stored_check(const struct stored *s, const char *when) { // both ways, all levels
    GLuint b[2][6];
    for (int how = 0; how < 2; how++) for (int l = 0; l < s->t.levels; l++) b[how][l] = stored_load(s, l, how);
    for (int how = 0; how < 2; how++) for (int l = 0; l < s->t.levels; l++) stored_compare(s, l, how, b[how][l], when);
    no_error(when);
}
// The same images as a framebuffer has them.
static void stored_pixels(const struct stored *s, int image, int level, const char *when) {
    static GLuint fbo;
    static unsigned char got[64 * 64 * 16];
    int w = at_level(s->t.w, level), h = at_level(s->t.h, level), size = texel_size(s->f);
    if (!fbo) glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    if (s->t.kind == I_FLAT) glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, s->t.tex, level);
    else attach_image(&s->t, image, level);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) return; // some formats of floats need an extension
    int own = s->f->kind == 'n' || s->f->kind == 's'; // these come as they are, the others with 32 bits
    GLenum type = own || s->f->bits == 32 ? s->f->type : s->f->kind == 'i' ? GL_INT : s->f->kind == 'u' ? GL_UNSIGNED_INT : GL_FLOAT;
    GLenum format = s->f->kind == 'i' || s->f->kind == 'u' ? GL_RGBA_INTEGER : GL_RGBA;
    glReadPixels(0, 0, w, h, format, type, got);
    no_error("glReadPixels");
    for (int i = 0; i < w * h; i++) {
        numbers want, found;
        const unsigned char *texel = stored_texel(s, image, level, i % w, i / w);
        texel_load(s->f, texel, want);
        if (own) texel_load(s->f, got + size * i, found);
        else memcpy(found, got + 16 * i, 16);
        if (!same_texel(s->f, want, found))
            fail("%s: image %d level %d, pixel %d,%d is %x %x %x %x instead of %x %x %x %x", when, image, level, i % w, i / w, found[0], found[1], found[2], found[3], want[0], want[1], want[2], want[3]);
    }
}

// Each format and kind of image: loaded as uploaded, or stored and found again.
static void images_moved(int arg) {
    int stores = arg % 2, kind = arg / 2 % 4, format = arg / 8;
    static const int sizes[4][3] = {{16, 16, 6}, {21, 9, 5}, {13, 10, 7}, {37, 22, 1}};
    struct stored s = stored_new(format, kind, sizes[kind][0], sizes[kind][1], sizes[kind][2], 3);
    for (int round = 0; round < 2; round++) {
        for (int l = 0; l < s.t.levels; l++) {
            stored_any(&s, l);
            if (stores) stored_fill(&s, l);
            else stored_upload(&s, l);
        }
        stored_check(&s, stores ? "as a shader has stored it" : "as uploaded");
        if (!stores) continue;
        stored_pixels(&s, s.t.n - 1, 0, "in a framebuffer");
        stored_pixels(&s, 0, 1, "in a framebuffer");
    }
}

// Lookups with filters in what a shader has stored, by draws.
enum { IS_TEXELS, IS_LINEAR, IS_BETWEEN, IS_IMPLICIT, IS_MIPMAPS, IS_WINDOW, IS_DRAWN, IS_COPIED, IS_WAYS };
static const char *const image_seen[] = {"texels", "linear", "between", "implicit", "mipmaps", "window", "drawn", "copied"};
static void model_image(struct stored *s, int i, int level) { // the numbers of the checks for all textures
    for (int y = 0; y < at_level(s->t.h, level); y++)
        for (int x = 0; x < at_level(s->t.w, level); x++) texel_of(i, level, x, y, stored_texel(s, i, level, x, y));
}
static void images_seen(int arg) {
    int kind = arg / IS_WAYS, way = arg % IS_WAYS, even = way == IS_IMPLICIT || way == IS_MIPMAPS;
    static const int sizes[2][4][3] = {{{32, 32, 6}, {37, 19, 5}, {13, 22, 9}, {40, 25, 1}}, {{32, 32, 6}, {32, 16, 5}, {16, 32, 8}, {32, 32, 1}}};
    const int *size = sizes[even][kind];
    if (kind == I_FLAT && way != IS_TEXELS && way != IS_LINEAR && way != IS_BETWEEN && way != IS_MIPMAPS) skip("the others are for textures with several images");
    struct stored s = stored_new(IT_RGBA8, kind, size[0], size[1], size[2], 6);
    GLenum target = images_target(&s.t);
    if (kind == I_FLAT) asked_for = "o = textureLod(t, p.xy, p.w);";
    if (way == IS_LINEAR) glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_LINEAR_MIPMAP_NEAREST), glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    if (way == IS_BETWEEN) glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_LINEAR);
    for (int l = 0; l < s.t.levels; l++) {
        for (int i = 0; i < images_in(&s.t, l); i++) model_image(&s, i, l);
        if (l && way == IS_MIPMAPS) continue;
        stored_fill(&s, l);
    }
    GLuint fbo;
    glGenFramebuffers(1, &fbo);
    switch (way) {
    case IS_LINEAR: return ask_corners(&s.t);
    case IS_BETWEEN: return ask_between(&s.t);
    case IS_IMPLICIT:
        for (int l = 0; l < s.t.levels; l++) for (int i = 0; i < images_in(&s.t, l); i++) draw_level(&s.t, i, l, "with the level that fits");
        return;
    case IS_MIPMAPS:
        glBindTexture(target, s.t.tex);
        glGenerateMipmap(target);
        no_error("glGenerateMipmap");
        ask_texels(&s.t, 0, 1, "in the first level");
        return ask_mipmaps(&s.t);
    case IS_WINDOW:
        glBindTexture(target, s.t.tex);
        glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 1), glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, 2);
        for (int i = 0; i < images_in(&s.t, 1); i++) {
            unsigned char c[4];
            texel_of(i, 1, 1, 1, c);
            place(&s.t, 0, at_level(s.t.w, 1), at_level(s.t.h, 1), images_in(&s.t, 1), 1.5f, 1.5f, (float)i + .5f, asked[questions]);
            memcpy(answers[questions++], c, 4);
        }
        return answer(&s.t, 0, "in a window of levels");
    case IS_DRAWN: // some images come from passes, then again from a shader
    case IS_COPIED:
        for (int l = 0; l < s.t.levels; l++)
            for (int i = 1; i < images_in(&s.t, l); i += 2) {
                int w = at_level(s.t.w, l), h = at_level(s.t.h, l);
                memset(stored_texel(&s, i, l, 0, 0), 9, (size_t)(4 * w * h));
                stored_fill(&s, l);
                model_image(&s, i, l);
                if (way == IS_DRAWN) {
                    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
                    attach_image(&s.t, i, l);
                    draw_image(&s.t, i, l, fbo);
                    continue;
                }
                static struct target from;
                if (!from.tex && !make(&from, RGBA8, 0)) return;
                draw_image(&s.t, i, l, from.fbo);
                glBindTexture(target, s.t.tex);
                if (kind == I_CUBE) glCopyTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)i, l, 0, 0, 0, 0, w, h);
                else glCopyTexSubImage3D(target, l, 0, 0, i, 0, 0, w, h);
            }
        ask_texels(&s.t, 0, s.t.levels, "after passes");
        return stored_check(&s, "after passes, in a shader");
    default: return ask_texels(&s.t, 0, s.t.levels, "as stored");
    }
}

// Two textures take turns: each dispatch reads the neighbours in one of them, with
// imageLoad or a sampler, and writes the other one.
static void images_turns(int sampled) {
    enum { S = 24, STEPS = 21 };
    struct stored s[2] = {stored_new(IT_R32UI, I_FLAT, S, S, 1, 1), stored_new(IT_R32UI, I_FLAT, S, S, 1, 1)};
    static uint32_t v[2][S][S];
    GLuint p = kernel(sampled ? "#version 310 es\nlayout(local_size_x = 4, local_size_y = 4) in;\nuniform highp usampler2D from;\nlayout(r32ui, binding = 3) writeonly uniform highp uimage2D to;\n"
                                "void main() {\n  ivec2 p = ivec2(gl_GlobalInvocationID.xy), m = textureSize(from, 0) - 1;\n"
                                "  highp uint a = texelFetch(from, clamp(p + ivec2(1, 0), ivec2(0), m), 0).x, b = texelFetch(from, clamp(p - ivec2(0, 1), ivec2(0), m), 0).x;\n"
                                "  imageStore(to, p, uvec4(a * 3u + b));\n}\n"
                              : "#version 310 es\nlayout(local_size_x = 4, local_size_y = 4) in;\nlayout(r32ui, binding = 2) readonly uniform highp uimage2D from;\nlayout(r32ui, binding = 3) writeonly uniform highp uimage2D to;\n"
                                "void main() {\n  ivec2 p = ivec2(gl_GlobalInvocationID.xy), m = imageSize(from) - 1;\n"
                                "  highp uint a = imageLoad(from, clamp(p + ivec2(1, 0), ivec2(0), m)).x, b = imageLoad(from, clamp(p - ivec2(0, 1), ivec2(0), m)).x;\n"
                                "  imageStore(to, p, uvec4(a * 3u + b));\n}\n");
    stored_any(&s[0], 0);
    stored_upload(&s[0], 0);
    memcpy(v[0], s[0].bytes[0], sizeof v[0]);
    for (int k = 0; k < STEPS; k++) {
        int a = k % 2;
        glUseProgram(p);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, s[a].t.tex);
        glBindImageTexture(2, s[a].t.tex, 0, 0, 0, GL_READ_ONLY, GL_R32UI);
        glBindImageTexture(3, s[!a].t.tex, 0, 0, 0, GL_WRITE_ONLY, GL_R32UI);
        dispatch(S / 4, S / 4, 1);
        for (int y = 0; y < S; y++) for (int x = 0; x < S; x++) v[!a][y][x] = v[a][y][x + 1 < S ? x + 1 : x] * 3 + v[a][y ? y - 1 : 0][x];
    }
    for (int k = 0; k < 2; k++) memcpy(s[k].bytes[0], v[k], sizeof v[k]), stored_check(&s[k], k ? "the other texture" : "one texture");
}

// Passes and dispatches in a row, without a wait of the program in between.
enum { IO_LOAD, IO_SAMPLE, IO_SHOW, IO_WINDOW, IO_BLEND, IO_BUSY, IO_UPLOAD, IO_COPY, IO_MIPMAP, IO_ORDERS };
static const char *const image_orders[] = {"load", "sample", "show", "window", "blend", "busy", "upload", "copy", "mipmap"};
static const char FLAT_LOAD[] = "layout(local_size_x = 8, local_size_y = 8) in;\nlayout($f, binding = 1) readonly uniform $t from;\nlayout(std430, binding = 0) writeonly buffer Out { uvec4 v[]; };\n"
                                "uniform uint at;\nvoid main() { uvec2 p = gl_GlobalInvocationID.xy; v[at + p.y * 64u + p.x] = floatBitsToUint(imageLoad(from, ivec2(p))); }\n";
static const char FLAT_FETCH[] = "layout(local_size_x = 8, local_size_y = 8) in;\nuniform $s from;\nlayout(std430, binding = 0) writeonly buffer Out { uvec4 v[]; };\n"
                                 "uniform uint at;\nuniform int level;\nvoid main() { uvec2 p = gl_GlobalInvocationID.xy; v[at + p.y * 64u + p.x] = floatBitsToUint(texelFetch(from, ivec2(p), level)); }\n";
static const char FLAT_COLOR[] = "layout(local_size_x = 8, local_size_y = 8) in;\nlayout($f, binding = 1) writeonly uniform $t to;\nuniform vec4 color;\n"
                                 "void main() { imageStore(to, ivec2(gl_GlobalInvocationID.xy), color); }\n";
static void images_order(int arg) {
    enum { ROUNDS = 9 };
    int way = arg;
    const struct texels *f = &image_texel[IT_RGBA8];
    static struct target t, out;
    if (!make(&t, RGBA8, 0) || !make(&out, RGBA8, 0)) return;
    GLuint stores; // glBindImageTexture wants a texture of a fixed size
    glGenTextures(1, &stores);
    glBindTexture(GL_TEXTURE_2D, stores);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, way == IO_MIPMAP ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexStorage2D(GL_TEXTURE_2D, way == IO_MIPMAP ? 7 : 1, GL_RGBA8, W, H);
    t.tex = stores;
    t.fbo = framebuffer(stores, 0);
    if (way == IO_WINDOW && !window(&out)) return;
    static color seen[ROUNDS][H][W];
    int half = way == IO_MIPMAP ? 2 : 1; // the second level
    GLuint b = storage(0, ROUNDS * W * H * 4, 0), p = 0, show = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform sampler2D s;\nout vec4 o;\nvoid main() { o = texelFetch(s, ivec2(gl_FragCoord.xy) % 64, 0); }\n");
    int reads = way == IO_LOAD || way == IO_SAMPLE || way == IO_BUSY || way == IO_UPLOAD || way == IO_COPY || way == IO_MIPMAP;
    int fetches = way == IO_SAMPLE || way == IO_BUSY || way == IO_MIPMAP;
    p = image_kernel(f, I_FLAT, reads ? fetches ? FLAT_FETCH : FLAT_LOAD : FLAT_COLOR);
    glBindImageTexture(1, stores, 0, 0, 0, reads ? GL_READ_ONLY : GL_WRITE_ONLY, GL_RGBA8);
    glActiveTexture(GL_TEXTURE0);
    clear(&t, D, -1);
    clear(&out, D, -1);
    for (int n = 0; n < ROUNDS; n++) {
        const float *c = palette[n % 4];
        int x = n % 3 * 20, y = n / 3 * 20;
        if (reads) {
            glBindTexture(GL_TEXTURE_2D, stores);
            if (way == IO_UPLOAD) upload(&t, x, y, x + 24, y + 20, c);
            else if (way == IO_COPY) {
                static struct target from;
                if (!from.tex && !make(&from, RGBA8, 0)) return;
                clear(&from, c, -1);
                glBindTexture(GL_TEXTURE_2D, stores);
                glCopyTexSubImage2D(GL_TEXTURE_2D, 0, x, y, 3, 5, 24, 20);
                copied(&t, x, y, &from, 3, 5, 24, 20);
            } else rect(&t, x, y, x + 24, y + 20, 0, c);
            if (way == IO_MIPMAP) glBindTexture(GL_TEXTURE_2D, stores), glGenerateMipmap(GL_TEXTURE_2D);
            glBindTexture(GL_TEXTURE_2D, stores);
            glUseProgram(p);
            glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, b);
            glUniform1ui(uniform_of(p, "at"), (GLuint)(n * W * H));
            if (fetches) glUniform1i(uniform_of(p, "level"), half - 1);
            dispatch(W / 8 / half, H / 8 / half, 1);
            for (int j = 0; j < H / half; j++) for (int i = 0; i < W / half; i++) memcpy(seen[n][j][i], t.want[j * half][i * half], sizeof(color));
            if (way == IO_BUSY) clear(&t, palette[(n + 1) % 4], -1); // while the dispatch may still read
            continue;
        }
        glUseProgram(p);
        glUniform4fv(uniform_of(p, "color"), 1, c);
        dispatch(n % 2 ? W / 8 : W / 16, H / 8, 1); // every other one only half of it
        put(&t, 0, 0, n % 2 ? W : W / 2, H, c);
        if (way == IO_BLEND) { // the pass goes on with what the shader has left
            glEnable(GL_BLEND), glBlendFunc(GL_ONE, GL_ONE);
            glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
            glViewport(0, 0, W, H);
            flat((color){.2f, .4f, 0, 0}, x, y, x + 24, y + 20, 0);
            glDisable(GL_BLEND);
            for (int j = y; j < y + 20; j++) for (int i = x; i < x + 24; i++) t.want[j][i][0] = fminf(1, t.want[j][i][0] + .2f), t.want[j][i][1] = fminf(1, t.want[j][i][1] + .4f);
            continue;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
        glViewport(0, 0, W, H);
        glBindTexture(GL_TEXTURE_2D, stores);
        draw_rect(show, x, y, x + 24, y + 20, 0);
        for (int j = y; j < y + 20; j++) for (int i = x; i < x + 24; i++) memcpy(out.want[j][i], t.want[j][i], sizeof(color));
    }
    no_error("passes and dispatches");
    if (!reads) {
        if (way == IO_WINDOW) check_window(&out, 0, "after dispatches between draws");
        else if (way == IO_SHOW) check(&out, "after dispatches between draws");
        return check(&t, "what the shader has stored");
    }
    const float *got = (const float *)look_into(b, 0, ROUNDS * W * H * 4);
    for (int i = 0; i < ROUNDS * W * H * 4; i++) {
        float want = ((float *)seen)[i];
        if (i / 4 % W >= W / half || i / 4 / W % H >= H / half) continue;
        if (fabsf(got[i] - want) > .003f) {
            fail("round %d: pixel %d,%d is %g instead of %g in part %d", i / (W * H * 4), i / 4 % W, i / 4 / W % H, got[i], want, i % 4);
            break;
        }
    }
    look_away();
}

// Each level comes from the one before it, in the same texture: with imageLoad, or
// with a sampler that sees all levels.
static void images_chain(int arg) {
    int sampled = arg % 2, kind = arg / 2;
    static const int sizes[4][3] = {{32, 32, 6}, {24, 16, 4}, {16, 16, 8}, {48, 32, 1}};
    struct stored s = stored_new(IT_RGBA8, kind, sizes[kind][0], sizes[kind][1], sizes[kind][2], 5);
    char text[1600];
    snprintf(text, sizeof text, "layout(local_size_x = 4, local_size_y = 4) in;\n%s\nlayout($f, binding = 2) writeonly uniform $t to;\nuniform ivec3 size;\nuniform int level;\n%s"
             "void main() {\n  ivec3 p = ivec3(gl_GlobalInvocationID), q = %s;\n  $v c = %s;\n  imageStore(to, %s, c.yzwx);\n}\n",
             sampled ? "uniform $s from;" : "layout($f, binding = 1) readonly uniform $t from;", sampled ? SIDES : "",
             kind == I_VOLUME ? "min(2 * p + 1, size - 1)" : "ivec3(min(2 * p.xy + ivec2(1, 0), size.xy - 1), p.z)",
             !sampled ? kind == I_FLAT ? "imageLoad(from, q.xy)" : "imageLoad(from, q)"
             : kind == I_CUBE ? "textureLod(from, side(q.z, (vec2(q) + 0.5) / vec2(size) * 2.0 - 1.0), float(level))"
             : kind == I_FLAT ? "texelFetch(from, q.xy, level)" : "texelFetch(from, q, level)", kind == I_FLAT ? "p.xy" : "p");
    GLuint p = image_kernel(s.f, kind, text);
    for (int round = 0; round < 3; round++) {
        stored_any(&s, 0);
        if (round == 1) stored_fill(&s, 0);
        else stored_upload(&s, 0);
        glUseProgram(p);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(images_target(&s.t), s.t.tex);
        for (int l = 1; l < s.t.levels; l++) {
            int w = at_level(s.t.w, l - 1), h = at_level(s.t.h, l - 1), n = images_in(&s.t, l - 1);
            glBindImageTexture(1, s.t.tex, l - 1, 1, 0, GL_READ_ONLY, GL_RGBA8);
            glBindImageTexture(2, s.t.tex, l, 1, 0, GL_WRITE_ONLY, GL_RGBA8);
            glUniform3i(uniform_of(p, "size"), w, h, n);
            if (sampled) glUniform1i(uniform_of(p, "level"), l - 1);
            dispatch(at_level(w, 1), at_level(h, 1), images_in(&s.t, l));
            for (int i = 0; i < images_in(&s.t, l); i++)
                for (int y = 0; y < at_level(h, 1); y++)
                    for (int x = 0; x < at_level(w, 1); x++) {
                        int v = kind == I_VOLUME, qx = 2 * x + 1 < w ? 2 * x + 1 : w - 1, qy = 2 * y + v < h ? 2 * y + v : h - 1, qi = v ? 2 * i + 1 < n ? 2 * i + 1 : n - 1 : i;
                        unsigned char *c = stored_texel(&s, qi, l - 1, qx, qy), *to = stored_texel(&s, i, l, x, y);
                        for (int k = 0; k < 4; k++) to[k] = c[(k + 1) % 4];
                    }
        }
        stored_check(&s, "a chain of levels");
    }
}

// Many threads change a few texels.
static const char *const image_changes[] = {"Add", "Min", "Max", "And", "Or", "Xor", "Exchange", "CompSwap"};
static uint32_t changed_texel(int op, int sign, uint32_t old, uint32_t x) {
    int less = sign ? (int32_t)x < (int32_t)old : x < old;
    switch (op) {
    case 0: return old + x;
    case 1: return less ? x : old;
    case 2: return less ? old : x;
    case 3: return old & x;
    case 4: return old | x;
    case 5: return old ^ x;
    case 6: return x;
    default: return old ? old : x; // only a zero is replaced
    }
}
static void images_atomic(int arg) {
    enum { GROUPS = 9, ALL = GROUPS * 32, PLACES = 6 };
    int op = arg % 8, format = arg / 8 == 2 ? IT_R32F : arg / 8 ? IT_R32I : IT_R32UI, layers = op % 2;
    struct stored s = stored_new(format, layers ? I_ARRAY : I_FLAT, 7, 5, layers ? 3 : 1, 1);
    const char *type = s.f->kind == 'u' ? "uint" : s.f->kind == 'i' ? "int" : "float";
    char text[1500];
    snprintf(text, sizeof text, "layout(local_size_x = 32) in;\nlayout($f, binding = 4) coherent uniform $t i;\nlayout(std430, binding = 0) buffer Data { uvec2 v[]; };\n"
             "void main() {\n  uint n = gl_GlobalInvocationID.x, k = n %% %du;\n  %s p = %s;\n  %s x = %s(v[n].x);\n"
             "  v[n].y = %s(imageAtomic%s(i, p, %sx));\n}\n", PLACES, layers ? "ivec3" : "ivec2", layers ? "ivec3(k % 3u + 2u, 4, k % 3u)" : "ivec2(k + 1u, 3)",
             type, s.f->kind == 'f' ? "uintBitsToFloat" : type, s.f->kind == 'f' ? "floatBitsToUint" : "uint", image_changes[op],
             op != 7 ? "" : s.f->kind == 'i' ? "0, " : "0u, ");
    GLuint p = image_kernel(s.f, s.t.kind, text);
    static uint32_t v[ALL][2], final[PLACES];
    int places = layers ? 3 : PLACES;
    for (int k = 0; k < places; k++) {
        final[k] = op == 7 || op == 6 ? 0 : s.f->kind == 'f' ? bits_of((float)k) : whole_next();
        memcpy(stored_texel(&s, layers ? k : 0, 0, layers ? k + 2 : k + 1, layers ? 4 : 3), &final[k], 4);
    }
    for (int n = 0; n < ALL; n++) v[n][0] = s.f->kind == 'f' ? bits_of((float)(n + 1)) : op >= 6 ? (uint32_t)n + 1 : op < 3 ? whole_next() : whole_next() | whole_next(), v[n][1] = 0;
    stored_upload(&s, 0);
    GLuint b = storage(0, ALL * 2, v);
    glBindImageTexture(4, s.t.tex, 0, 1, 0, GL_READ_WRITE, s.f->internal);
    glUseProgram(p);
    dispatch(GROUPS, 1, 1);
    const uint32_t *got = look_into(b, 0, ALL * 2);
    // The old numbers and the last one have to be a chain that uses each change once.
    for (int k = 0; k < places; k++) {
        static char done[ALL];
        memset(done, 0, sizeof done);
        uint32_t now = final[k];
        for (int left = 1; left;) {
            int next = -1;
            left = 0;
            for (int n = 0; n < ALL; n++) {
                if (n % PLACES % places != k || done[n]) continue;
                left++;
                if (got[2 * n + 1] != now) continue;
                if (changed_texel(op, s.f->kind == 'i', now, v[n][0]) == now) done[n] = 1, left--;
                else next = n;
            }
            if (next < 0) {
                if (left) fail("place %d: no thread has found %x, and %d are left", k, now, left);
                break;
            }
            now = changed_texel(op, s.f->kind == 'i', now, v[next][0]);
            done[next] = 1;
        }
        memcpy(stored_texel(&s, layers ? k : 0, 0, layers ? k + 2 : k + 1, layers ? 4 : 3), &now, 4);
    }
    look_away();
    stored_check(&s, "after the changes");
}

// Single layers, slices or sides as flat images, and the other way round.
static void images_layer(int arg) {
    int kind = arg % 3, format = arg / 3 ? IT_R32F : IT_RGBA8;
    static const int sizes[3][3] = {{16, 16, 6}, {21, 9, 5}, {13, 10, 7}};
    struct stored s = stored_new(format, kind, sizes[kind][0], sizes[kind][1], sizes[kind][2], 3), one[24];
    int count = 0;
    for (int l = 0; l < s.t.levels; l++) {
        for (int i = 0; i < images_in(&s.t, l); i++) {
            struct stored *o = &one[count++];
            *o = (struct stored){.f = s.f, .t = {.kind = I_FLAT, .w = at_level(s.t.w, l), .h = at_level(s.t.h, l), .n = 1, .levels = 1, .tex = s.t.tex}, .layer = i, .level = l};
            o->bytes[0] = stored_texel(&s, i, l, 0, 0);
            stored_any(o, 0);
            stored_fill(o, 0);
        }
    }
    stored_check(&s, "all of them after a store into each");
    for (int l = 0; l < s.t.levels; l++) stored_any(&s, l), stored_fill(&s, l);
    GLuint b[24];
    for (int i = 0; i < count; i++) b[i] = stored_load(&one[i], 0, 0);
    for (int i = 0; i < count; i++) stored_compare(&one[i], 0, 0, b[i], "one of them after a store into all");
}

// Image units with another format than the texture. The bytes stay as they are.
static const struct { const char *name; struct texels own; int as; } image_views[] = {
    {"rgba8-r32ui", {0, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 8, 'n'}, 12},
    {"srgb8a8-rgba8", {0, GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, 0, 8, 'n'}, 3},
    {"rgb10a2-r32ui", {0, GL_RGB10_A2, GL_RGBA, GL_UNSIGNED_INT_2_10_10_10_REV, 0, 8, 'n'}, 12},
    {"rgb10a2ui-r32i", {0, GL_RGB10_A2UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT_2_10_10_10_REV, 0, 8, 'u'}, 8},
    {"r11g11b10f-r32ui", {0, GL_R11F_G11F_B10F, GL_RGB, GL_UNSIGNED_INT_10F_11F_11F_REV, 0, 8, 'f'}, 12},
    {"rg16f-rgba8ui", {0, GL_RG16F, GL_RG, GL_HALF_FLOAT, 2, 16, 'f'}, 11},
    {"rg16ui-r32i", {0, GL_RG16UI, GL_RG_INTEGER, GL_UNSIGNED_SHORT, 2, 16, 'u'}, 8},
    {"r32f-rgba8i", {0, GL_R32F, GL_RED, GL_FLOAT, 1, 32, 'f'}, 7},
    {"r32ui-rgba8", {0, GL_R32UI, GL_RED_INTEGER, GL_UNSIGNED_INT, 1, 32, 'u'}, 3},
    {"rgba16f-rgba16ui", {0, GL_RGBA16F, GL_RGBA, GL_HALF_FLOAT, 4, 16, 'f'}, 10},
    {"rg32f-rgba16i", {0, GL_RG32F, GL_RG, GL_FLOAT, 2, 32, 'f'}, 6},
    {"rg32ui-rgba16ui", {0, GL_RG32UI, GL_RG_INTEGER, GL_UNSIGNED_INT, 2, 32, 'u'}, 10},
    {"rgba32f-rgba32ui", {0, GL_RGBA32F, GL_RGBA, GL_FLOAT, 4, 32, 'f'}, 9},
    {"rgba32ui-rgba32f", {0, GL_RGBA32UI, GL_RGBA_INTEGER, GL_UNSIGNED_INT, 4, 32, 'u'}, 0},
    {"rgba8-snorm-r32ui", {0, GL_RGBA8_SNORM, GL_RGBA, GL_BYTE, 4, 8, 's'}, 12},
    {"rgb9e5-r32ui", {0, GL_RGB9_E5, GL_RGB, GL_UNSIGNED_INT_5_9_9_9_REV, 0, 8, 'f'}, 12},
};
enum { IMAGE_VIEWS = sizeof image_views / sizeof *image_views };
static void images_view(int arg) {
    const struct texels *own = &image_views[arg].own, *as = &image_texel[image_views[arg].as];
    if (careless() && (own->internal == GL_SRGB8_ALPHA8 || own->internal == GL_RGB9_E5)) skip("Mesa crashes");
    struct stored s = {.f = as, .layer = -1};
    images_new(&s.t, I_FLAT, 27, 14, 1, GL_NEAREST, GL_NEAREST);
    s.t.levels = 1;
    images_storage(&s.t, own->internal);
    s.bytes[0] = calloc(27 * 14, 16);
    const struct texels *numbers_of = own->parts && as->kind != 'f' ? own : as;
    for (int round = 0; round < 2; round++) {
        for (int i = 0; i < 27 * 14; i++) any_texel(numbers_of, s.bytes[0] + i * texel_size(as));
        s.f = own;
        if (!round) stored_upload(&s, 0);
        s.f = as;
        if (round) stored_fill(&s, 0);
        stored_compare(&s, 0, 0, stored_load(&s, 0, 0), round ? "after a store" : "after the upload");
        if (!own->parts) continue; // the model does not know these numbers
        s.f = own;
        stored_compare(&s, 0, 1, stored_load(&s, 0, 1), round ? "a lookup after a store" : "a lookup after the upload");
    }
}

// Units without anything that the shader can use: loads find zeros, and nothing changes.
enum { IN_NONE, IN_DELETED, IN_LEVEL, IN_WINDOW, IN_LAYER, IN_SIZE, IN_NOTHINGS };
static const char *const image_nothings[] = {"unit", "deleted", "level", "window", "layer", "size"};
static void images_nothing(int way) {
    GLuint t[3];
    static const GLenum formats_[3] = {GL_RGBA8, GL_RGBA8, GL_R32UI};
    GLenum target = way == IN_LAYER ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D;
    static uint32_t data[2][32 * 32 * 4];
    for (int i = 0; i < 32 * 32 * 4; i++) data[0][i] = whole_next();
    GLuint p = image_kernel(&image_texel[IT_RGBA8], I_FLAT,
                            "layout(local_size_x = 8, local_size_y = 8) in;\nlayout(rgba8, binding = 1) readonly uniform $t a;\nlayout(rgba8, binding = 2) writeonly uniform $t b;\n"
                            "layout(r32ui, binding = 3) uniform highp uimage2D c;\nlayout(std430, binding = 0) writeonly buffer Out { uvec4 v[]; };\n"
                            "void main() {\n  ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n  uint n = gl_GlobalInvocationID.y * 32u + gl_GlobalInvocationID.x;\n"
                            "  uvec4 x = floatBitsToUint(imageLoad(a, p));\n  imageStore(b, p, vec4(0.5));\n  x.y += imageAtomicAdd(c, p, 5u);\n  x.z += imageLoad(c, p).x;\n  v[n] = x + uvec4(n, 0, 0, 0);\n}\n");
    glGenTextures(3, t);
    for (int i = 0; i < 3 && way != IN_NONE; i++) {
        glBindTexture(target, t[i]);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST), glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        GLenum internal = way == IN_SIZE ? GL_RGBA16UI : formats_[i];
        if (way == IN_LAYER) glTexStorage3D(target, 2, internal, 32, 32, 3);
        else glTexStorage2D(target, 2, internal, 32, 32);
        if (way == IN_SIZE) glTexSubImage2D(target, 0, 0, 0, 32, 32, GL_RGBA_INTEGER, GL_UNSIGNED_SHORT, data[0]);
        else if (way != IN_LAYER) glTexSubImage2D(target, 0, 0, 0, 32, 32, i < 2 ? GL_RGBA : GL_RED_INTEGER, i < 2 ? GL_UNSIGNED_BYTE : GL_UNSIGNED_INT, data[0]);
        if (way == IN_WINDOW) glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 1);
        glBindImageTexture((GLuint)i + 1, t[i], way == IN_LEVEL ? 2 : 0, 0, way == IN_LAYER ? 3 : 0, (GLenum[]){GL_READ_ONLY, GL_WRITE_ONLY, GL_READ_WRITE}[i], formats_[i]);
    }
    if (way == IN_DELETED) glDeleteTextures(3, t);
    no_error("binding the images");
    GLuint b = storage(0, 32 * 32 * 4, 0);
    glUseProgram(p);
    dispatch(4, 4, 1);
    const uint32_t *got = look_into(b, 0, 32 * 32 * 4);
    for (uint32_t i = 0; i < 32 * 32; i++)
        if (got[4 * i] != i || got[4 * i + 1] || got[4 * i + 2] || (got[4 * i + 3] && got[4 * i + 3] != bits_of(1)))
            fail("texel %u is %x %x %x %x", i, got[4 * i] - i, got[4 * i + 1], got[4 * i + 2], got[4 * i + 3]);
    look_away();
    if (way != IN_WINDOW && way != IN_LEVEL && way != IN_SIZE) return;
    for (int i = 1; i < 3; i++) { // the textures are as they were
        GLuint fbo;
        glBindTexture(target, t[i]);
        glTexParameteri(target, GL_TEXTURE_BASE_LEVEL, 0);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, target, t[i], 0);
        int whole = way == IN_SIZE || i == 2;
        glReadPixels(0, 0, 32, 32, whole ? GL_RGBA_INTEGER : GL_RGBA, whole ? GL_UNSIGNED_INT : GL_UNSIGNED_BYTE, data[1]);
        no_error("reading the texture");
        for (int k = 0; k < 32 * 32; k++) {
            uint32_t want = way == IN_SIZE ? ((uint16_t *)data[0])[4 * k] : data[0][k], found = data[1][whole ? 4 * k : k];
            if (found != want) fail("texel %d of image %d is %x instead of %x", k, i, found, want);
        }
    }
}

// All units of one shader, some of them as arrays, beside an array of samplers.
static void images_many(int arg) {
    (void)arg;
    enum { S = 16 };
    struct stored from[3], to[3], looked[2], sum = stored_new(IT_R32UI, I_FLAT, S, S, 1, 1);
    for (int i = 0; i < 3; i++) from[i] = stored_new(11, I_FLAT, S, S, 1, 1), stored_any(&from[i], 0), stored_upload(&from[i], 0);
    for (int i = 0; i < 2; i++) looked[i] = stored_new(9, I_FLAT, S, S, 1, 1), stored_any(&looked[i], 0), stored_upload(&looked[i], 0);
    to[0] = stored_new(9, I_ARRAY, S, S, 2, 1), to[1] = stored_new(9, I_ARRAY, S, S, 2, 1), to[2] = stored_new(2, I_VOLUME, S, S, 2, 1);
    GLuint p = image_kernel(&image_texel[IT_R32UI], I_FLAT,
                            "layout(local_size_x = 8, local_size_y = 8) in;\nlayout(rgba8ui, binding = 0) readonly uniform highp uimage2D from[3];\nlayout(r32ui, binding = 3) uniform highp uimage2D sum;\n"
                            "layout(rgba32ui, binding = 4) writeonly uniform highp uimage2DArray to[2];\nlayout(r32f, binding = 7) writeonly uniform highp image3D last;\n"
                            "layout(binding = 5) uniform highp usampler2D looked[2];\nuniform uint add[2];\n"
                            "void main() {\n  ivec2 p = ivec2(gl_GlobalInvocationID.xy);\n  const int first = 0;\n"
                            "  uvec4 a = imageLoad(from[first], p), b = imageLoad(from[first + 1], p), c = imageLoad(from[2], p);\n"
                            "  uvec4 d = texelFetch(looked[0], p, 0), e = texelFetch(looked[1], p, 0);\n"
                            "  imageStore(sum, p, uvec4(a.x + 1000u * b.y + 1000000u * c.z));\n  imageStore(to[0], ivec3(p, 0), a + add[0]);\n  imageStore(to[1], ivec3(p, 1), d ^ b);\n"
                            "  imageStore(to[0], ivec3(p, 1), e + c);\n  imageStore(to[1], ivec3(p, 0), a * add[1]);\n"
                            "  imageStore(last, ivec3(p, 1), vec4(a.w));\n  imageStore(last, ivec3(p, 0), vec4(-float(b.x)));\n}\n");
    for (int i = 0; i < 3; i++) bind_stored(i, &from[i], 0, GL_READ_ONLY);
    for (int i = 0; i < 2; i++) glActiveTexture(GL_TEXTURE5 + (GLenum)i), glBindTexture(GL_TEXTURE_2D, looked[i].t.tex);
    glActiveTexture(GL_TEXTURE0);
    bind_stored(3, &sum, 0, GL_READ_WRITE), bind_stored(4, &to[0], 0, GL_WRITE_ONLY), bind_stored(5, &to[1], 0, GL_WRITE_ONLY), bind_stored(7, &to[2], 0, GL_WRITE_ONLY);
    glUniform1ui(uniform_of(p, "add[0]"), 77), glUniform1ui(uniform_of(p, "add[1]"), 3);
    dispatch(S / 8, S / 8, 1);
    for (int i = 0; i < S * S; i++) {
        unsigned char *a = from[0].bytes[0] + 4 * i, *b = from[1].bytes[0] + 4 * i, *c = from[2].bytes[0] + 4 * i;
        uint32_t *d = (uint32_t *)looked[0].bytes[0] + 4 * i, *e = (uint32_t *)looked[1].bytes[0] + 4 * i, *t0 = (uint32_t *)to[0].bytes[0], *t1 = (uint32_t *)to[1].bytes[0];
        ((uint32_t *)sum.bytes[0])[i] = a[0] + 1000u * b[1] + 1000000u * c[2];
        for (int k = 0; k < 4; k++) t0[4 * i + k] = a[k] + 77, t1[4 * (S * S + i) + k] = d[k] ^ b[k], t0[4 * (S * S + i) + k] = e[k] + c[k], t1[4 * i + k] = a[k] * 3u;
        ((float *)to[2].bytes[0])[S * S + i] = a[3], ((float *)to[2].bytes[0])[i] = -(float)b[0];
    }
    stored_check(&sum, "the first image");
    for (int i = 0; i < 3; i++) stored_check(&to[i], "the other images");
    // An array is one uniform.
    static const struct { const char *name; GLenum type; int size, value; } known[] = {
        {"from[0]", GL_UNSIGNED_INT_IMAGE_2D, 3, 0}, {"sum", GL_UNSIGNED_INT_IMAGE_2D, 1, 3}, {"to[0]", GL_UNSIGNED_INT_IMAGE_2D_ARRAY, 2, 4}, {"last", GL_IMAGE_3D, 1, 7},
        {"looked[0]", GL_UNSIGNED_INT_SAMPLER_2D, 2, 5}, {"add[0]", GL_UNSIGNED_INT, 2, 77}};
    GLint active = 0, resources = 0;
    glGetProgramiv(p, GL_ACTIVE_UNIFORMS, &active);
    glGetProgramInterfaceiv(p, GL_UNIFORM, GL_ACTIVE_RESOURCES, &resources);
    if (active != 6 || resources != 6) fail("%d active uniforms and %d resources instead of 6", active, resources);
    for (int i = 0; i < active; i++) {
        char name[32];
        GLint size, value = -1, length;
        GLenum type;
        glGetActiveUniform(p, (GLuint)i, sizeof name, &length, &size, &type, name);
        int k = 0;
        while (k < 6 && strcmp(known[k].name, name)) k++;
        if (k == 6) { fail("an active uniform with the name %s", name); break; }
        glGetUniformiv(p, uniform_of(p, name), &value);
        if (type != known[k].type || size != known[k].size || value != known[k].value) fail("%s has type 0x%x, size %d and value %d", name, type, size, value);
        GLuint index = glGetProgramResourceIndex(p, GL_UNIFORM, name);
        static const GLenum asked_[] = {GL_TYPE, GL_ARRAY_SIZE, GL_LOCATION, GL_BLOCK_INDEX, GL_REFERENCED_BY_COMPUTE_SHADER};
        GLint found[5] = {0};
        glGetProgramResourceiv(p, GL_UNIFORM, index, 5, asked_, 5, 0, found);
        if (found[0] != (GLint)type || found[1] != size || found[2] != uniform_of(p, name) || found[3] != -1 || !found[4])
            fail("the resource %s has type 0x%x, size %d, location %d, block %d, referenced %d", name, (GLuint)found[0], found[1], found[2], found[3], found[4]);
    }
    if (uniform_of(p, "from[2]") != uniform_of(p, "from") + 2 || uniform_of(p, "from[3]") != -1) fail("locations of the elements: %d %d %d", uniform_of(p, "from"), uniform_of(p, "from[2]"), uniform_of(p, "from[3]"));
    no_error("asking for the uniforms");
    glUniform1i(uniform_of(p, "sum"), 1); // units of images are fixed in ES
    GLenum e = glGetError();
    if (e != GL_INVALID_OPERATION) fail("another unit for an image gives GL error 0x%x", e);
}

// What is bound to a unit, and wrong arguments.
static void images_units(int arg) {
    (void)arg;
    GLuint t[4];
    glGenTextures(4, t);
    glBindTexture(GL_TEXTURE_2D, t[0]), glTexStorage2D(GL_TEXTURE_2D, 3, GL_RGBA8, 16, 16);
    glBindTexture(GL_TEXTURE_2D_ARRAY, t[1]), glTexStorage3D(GL_TEXTURE_2D_ARRAY, 2, GL_R32F, 16, 16, 4);
    glBindTexture(GL_TEXTURE_CUBE_MAP, t[2]), glTexStorage2D(GL_TEXTURE_CUBE_MAP, 1, GL_RGBA16F, 16, 16);
    glBindTexture(GL_TEXTURE_2D, t[3]), glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 16, 16, 0, GL_RGBA, GL_UNSIGNED_BYTE, 0);
    static const GLenum names[] = {GL_IMAGE_BINDING_NAME, GL_IMAGE_BINDING_LEVEL, GL_IMAGE_BINDING_LAYERED, GL_IMAGE_BINDING_LAYER, GL_IMAGE_BINDING_ACCESS, GL_IMAGE_BINDING_FORMAT};
    struct { GLuint t; GLint level; GLboolean layered; GLint layer; GLenum access, format; GLint want[6]; } bound[] = {
        {0, 0, 0, 0, GL_READ_ONLY, GL_R32UI, {0, 0, 0, 0, GL_READ_ONLY, GL_R32UI}},
        {t[1], 1, 1, 2, GL_WRITE_ONLY, GL_R32F, {(GLint)t[1], 1, 1, 2, GL_WRITE_ONLY, GL_R32F}},
        {t[1], 0, 0, 3, GL_READ_WRITE, GL_R32UI, {(GLint)t[1], 0, 0, 3, GL_READ_WRITE, GL_R32UI}},
        {t[2], 0, 1, 0, GL_READ_ONLY, GL_RGBA16F, {(GLint)t[2], 0, 1, 0, GL_READ_ONLY, GL_RGBA16F}},
        {t[0], 2, 0, 0, GL_READ_ONLY, GL_RGBA8, {(GLint)t[0], 2, 0, 0, GL_READ_ONLY, GL_RGBA8}},
    };
    for (int i = 0; i < 5; i++) {
        glBindImageTexture(5, bound[i].t, bound[i].level, bound[i].layered, bound[i].layer, bound[i].access, bound[i].format);
        no_error("glBindImageTexture");
        for (int k = 0; k < 6; k++) {
            GLint v = -1;
            GLboolean flag = 7;
            glGetIntegeri_v(names[k], 5, &v);
            glGetBooleani_v(names[k], 5, &flag);
            if (v != bound[i].want[k]) fail("binding %d: state 0x%x is %d instead of %d", i, names[k], v, bound[i].want[k]);
            if (flag != !!bound[i].want[k]) fail("binding %d: state 0x%x is %d as a boolean", i, names[k], flag);
        }
    }
    no_error("the state of a unit");
    struct { GLenum want, got; const char *what; } calls[12];
    int n = 0;
#define TRY(error, call) (call, calls[n].want = error, calls[n].got = glGetError(), calls[n++].what = #call)
    GLint units = 0;
    glGetIntegerv(GL_MAX_IMAGE_UNITS, &units);
    TRY(GL_INVALID_VALUE, glBindImageTexture((GLuint)units, t[0], 0, 0, 0, GL_READ_ONLY, GL_RGBA8));
    TRY(GL_INVALID_VALUE, glBindImageTexture(0, 12345, 0, 0, 0, GL_READ_ONLY, GL_RGBA8));
    TRY(GL_INVALID_OPERATION, glBindImageTexture(0, t[3], 0, 0, 0, GL_READ_ONLY, GL_RGBA8));
    TRY(GL_INVALID_VALUE, glBindImageTexture(0, t[0], -1, 0, 0, GL_READ_ONLY, GL_RGBA8));
    TRY(GL_INVALID_VALUE, glBindImageTexture(0, t[0], 0, 0, -1, GL_READ_ONLY, GL_RGBA8));
    TRY(GL_INVALID_VALUE, glBindImageTexture(0, t[0], 0, 0, 0, GL_READ_ONLY, GL_RGB8));
#undef TRY
    for (int i = 0; i < n; i++) if (calls[i].want != calls[i].got) fail("GL error 0x%x instead of 0x%x after %s", calls[i].got, calls[i].want, calls[i].what);
    static const struct { GLenum name; GLint least; } limits[] = {
        {GL_MAX_IMAGE_UNITS, 4}, {GL_MAX_COMPUTE_IMAGE_UNIFORMS, 4}, {GL_MAX_COMBINED_IMAGE_UNIFORMS, 4}, {GL_MAX_VERTEX_IMAGE_UNIFORMS, 0}, {GL_MAX_FRAGMENT_IMAGE_UNIFORMS, 0}, {GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES, 4}};
    for (int i = 0; i < 6; i++) {
        GLint v = -1;
        glGetIntegerv(limits[i].name, &v);
        if (v < limits[i].least) fail("limit 0x%x is %d", limits[i].name, v);
    }
    // A shader knows the same limits.
    GLuint p = kernel("#version 310 es\nlayout(local_size_x = 1) in;\nlayout(std430, binding = 0) writeonly buffer Out { int v[4]; };\n"
                      "void main() { v[0] = gl_MaxImageUnits; v[1] = gl_MaxComputeImageUniforms; v[2] = gl_MaxCombinedShaderOutputResources; v[3] = gl_MaxComputeWorkGroupSize.y; }\n");
    GLuint b = storage(0, 4, 0);
    glUseProgram(p);
    dispatch(1, 1, 1);
    GLint want[4] = {0};
    glGetIntegerv(GL_MAX_IMAGE_UNITS, &want[0]), glGetIntegerv(GL_MAX_COMPUTE_IMAGE_UNIFORMS, &want[1]), glGetIntegerv(GL_MAX_COMBINED_SHADER_OUTPUT_RESOURCES, &want[2]);
    glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_SIZE, 1, &want[3]);
    const uint32_t *got = look_into(b, 0, 4);
    for (int i = 0; i < 4; i++) if ((GLint)got[i] != want[i]) fail("limit %d is %d in a shader and %d outside", i, (int)got[i], want[i]);
    look_away();
}

// Transform feedback of vertices that sample a texture which has just changed.
static void images_captured(int stored_) {
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    GLuint other = framebuffer(texture(GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE), 0);
    if (stored_) {
        glGenTextures(1, &t.tex);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
        t.fbo = framebuffer(t.tex, 0);
    }
    GLuint fill = image_kernel(&image_texel[IT_RGBA8], I_FLAT, FLAT_COLOR), p = glCreateProgram(), b, vao;
    static const char *const text[2] = {"#version 300 es\nuniform highp sampler2D s;\nout highp vec4 c;\nvoid main() { c = texelFetch(s, ivec2(gl_VertexID % 64, gl_VertexID / 64), 0); gl_Position = vec4(0.0); }\n",
                                        "#version 300 es\nvoid main() {}\n"};
    for (int i = 0; i < 2; i++) {
        GLuint s = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
        glShaderSource(s, 1, &text[i], 0), glCompileShader(s), glAttachShader(p, s);
    }
    glTransformFeedbackVaryings(p, 1, (const char *const[]){"c"}, GL_INTERLEAVED_ATTRIBS);
    glLinkProgram(p);
    glGenVertexArrays(1, &vao), glGenBuffers(1, &b);
    enum { ROUNDS = 5 };
    glBindBuffer(GL_TRANSFORM_FEEDBACK_BUFFER, b);
    glBufferData(GL_TRANSFORM_FEEDBACK_BUFFER, ROUNDS * W * H * 16, 0, GL_DYNAMIC_READ);
    clear(&t, D, -1);
    static color seen[ROUNDS][H][W];
    for (int n = 0; n < ROUNDS; n++) {
        const float *c = palette[(n + 1) % 4];
        if (stored_) {
            glUseProgram(fill);
            glBindImageTexture(1, t.tex, 0, 0, 0, GL_WRITE_ONLY, GL_RGBA8);
            glUniform4fv(uniform_of(fill, "color"), 1, c);
            dispatch(n + 2, W / 8, 1);
            put(&t, 0, 0, 8 * (n + 2), H, c);
        } else rect(&t, n * 9, n * 5, n * 9 + 20, n * 5 + 30, 0, c);
        memcpy(seen[n], t.want, sizeof t.want);
        glBindFramebuffer(GL_FRAMEBUFFER, other); // no feedback
        glUseProgram(p);
        glBindVertexArray(vao);
        glActiveTexture(GL_TEXTURE0);
        glBindTexture(GL_TEXTURE_2D, t.tex);
        glEnable(GL_RASTERIZER_DISCARD);
        glBindBufferRange(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b, n * W * H * 16, W * H * 16);
        glBeginTransformFeedback(GL_POINTS);
        glDrawArrays(GL_POINTS, 0, W * H);
        glEndTransformFeedback();
        glDisable(GL_RASTERIZER_DISCARD);
        no_error("a capture");
    }
    glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, 0);
    check(&t, "the texture");
    const float *got = (const float *)look_into(b, 0, ROUNDS * W * H * 4);
    for (int i = 0; i < ROUNDS * W * H * 4; i++) {
        float want = ((float *)seen)[i];
        if (fabsf(got[i] - want) > .003f) { fail("round %d: vertex %d has %g instead of %g", i / (W * H * 4), i / 4 % (W * H), got[i], want); break; }
    }
    look_away();
}

// A pass draws into two layers, or two sides, that a shader has stored to before.
static void images_targets(int kind) {
    enum { S = 32 };
    struct stored s = stored_new(IT_RGBA8, kind, S, S, kind == I_CUBE ? 6 : 4, 1);
    static const GLenum both[] = {GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1};
    GLuint fbo, p = program(RECT_VS, "#version 300 es\nprecision highp float;\nuniform vec4 color;\nlayout(location = 0) out vec4 a;\nlayout(location = 1) out vec4 b;\nvoid main() { a = color; b = color.yxwz; }\n");
    for (int round = 0; round < 3; round++) {
        stored_any(&s, 0);
        stored_fill(&s, 0);
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        for (int i = 0; i < 2; i++) {
            if (kind == I_CUBE) glFramebufferTexture2D(GL_FRAMEBUFFER, both[i], GL_TEXTURE_CUBE_MAP_POSITIVE_X + 1 + 2 * (GLenum)i, s.t.tex, 0);
            else glFramebufferTextureLayer(GL_FRAMEBUFFER, both[i], s.t.tex, 0, 1 + 2 * i);
        }
        glDrawBuffers(2, both);
        no_error("two layers in a framebuffer");
        if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) fail("two layers in a framebuffer: status 0x%x", glCheckFramebufferStatus(GL_FRAMEBUFFER));
        glViewport(0, 0, W, H);
        glUseProgram(p);
        for (int n = 0; n < 3; n++) {
            const float *c = palette[(n + round) % 4];
            glUniform4fv(uniform_of(p, "color"), 1, c);
            int x = 7 * n, y = 5 * n;
            draw_rect(p, x, y, x + 12, y + 14, 0);
            for (int j = y; j < y + 14; j++) for (int i = x; i < x + 12; i++) for (int k = 0; k < 4; k++) {
                static const int other[] = {1, 0, 3, 2};
                ((unsigned char *)stored_texel(&s, 1, 0, i, j))[k] = (unsigned char)lroundf(c[k] * 255);
                ((unsigned char *)stored_texel(&s, 3, 0, i, j))[k] = (unsigned char)lroundf(c[other[k]] * 255);
            }
        }
        no_error("drawing into two layers");
        stored_check(&s, "after a pass into two of them");
    }
}

static void add_images(void) {
    for (int i = 0; i < IMAGE_FORMATS * 8; i++) add(images_moved, i, "image-%s-%s-%s", image_texel[i / 8].name, image_kinds[i / 2 % 4], i % 2 ? "store" : "load");
    for (int i = 0; i < 4 * IS_WAYS; i++) add(images_seen, i, "image-seen-%s-%s", image_kinds[i / IS_WAYS], image_seen[i % IS_WAYS]);
    for (int i = 0; i < 2; i++) add(images_turns, i, "image-turns-%s", i ? "sampled" : "loaded");
    for (int i = 0; i < IO_ORDERS; i++) add(images_order, i, "image-order-%s", image_orders[i]);
    for (int i = 0; i < 8; i++) add(images_chain, i, "image-chain-%s-%s", image_kinds[i / 2], i % 2 ? "sampled" : "loaded");
    for (int i = 0; i < 16; i++) add(images_atomic, i, "image-atomic-%s-%s", image_changes[i % 8], i / 8 ? "r32i" : "r32ui");
    add(images_atomic, 22, "image-atomic-Exchange-r32f");
    for (int i = 0; i < 6; i++) add(images_layer, i, "image-layer-%s-%s", image_kinds[i % 3], i / 3 ? "r32f" : "rgba8");
    for (int i = 0; i < IMAGE_VIEWS; i++) add(images_view, i, "image-view-%s", image_views[i].name);
    for (int i = 0; i < IN_NOTHINGS; i++) add(images_nothing, i, "image-missing-%s", image_nothings[i]);
    add(images_many, 0, "image-many");
    add(images_units, 0, "image-units");
    for (int i = 0; i < 2; i++) add(images_captured, i, "image-captured-%s", i ? "stored" : "drawn");
    for (int i = 0; i < 3; i++) add(images_targets, i, "image-targets-%s", image_kinds[i]);
}
