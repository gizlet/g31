// Passes that draw to the images of arrays, cubes and volumes again and again, with
// lookups after each of them, as for shadows. A part of glcheck.c.
enum { AGAIN_COLOR, AGAIN_DEPTH, AGAIN_BOTH, AGAINS };
static const char *const layer_ways[] = {"color", "depth", "both"};

static void layer_again(int arg) {
    int cube = arg / AGAINS, way = arg % AGAINS;
    GLenum target = cube ? GL_TEXTURE_CUBE_MAP : GL_TEXTURE_2D_ARRAY;
    static const int layers[2] = {1, 3};
    GLuint tex[2], fbo[2];
    static struct target out;
    if (!make(&out, RGBA8, 0)) return;
    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++) {
        GLenum format = i ? GL_DEPTH_COMPONENT24 : GL_RGBA8;
        glActiveTexture(GL_TEXTURE0 + (GLenum)i);
        glBindTexture(target, tex[i]);
        if (cube) glTexStorage2D(target, 1, format, W, H);
        else glTexStorage3D(target, 1, format, W, H, 4);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    }
    glGenFramebuffers(2, fbo);
    for (int k = 0; k < 2; k++) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo[k]);
        for (int i = 0; i < 2; i++) {
            if (way != AGAIN_BOTH && way != (i ? AGAIN_DEPTH : AGAIN_COLOR)) continue;
            GLenum at = i ? GL_DEPTH_ATTACHMENT : GL_COLOR_ATTACHMENT0;
            if (cube) glFramebufferTexture2D(GL_FRAMEBUFFER, at, GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)layers[k], tex[i], 0);
            else glFramebufferTextureLayer(GL_FRAMEBUFFER, at, tex[i], 0, layers[k]);
        }
    }
    no_error("the framebuffers of two layers");
    char fs[600];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform highp %s c, d;\nout vec4 o;\nvoid main() {\n"
                            "    bool first = gl_FragCoord.x < 32.0;\n    vec3 at = %s;\n    o = vec4(%s, %s, 1.0);\n}\n",
             cube ? "samplerCube" : "sampler2DArray",
             cube ? "first ? vec3(-1.0, 0.0, 0.0) : vec3(0.0, -1.0, 0.0)" : "vec3(0.5, 0.5, first ? 1.0 : 3.0)",
             way == AGAIN_DEPTH ? "0.0, 0.0" : "texture(c, at).rg", way == AGAIN_COLOR ? "0.0" : "texture(d, at).r");
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\nvoid main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n", fs);
    glUseProgram(p);
    glUniform1i(glGetUniformLocation(p, "d"), 1);
    glViewport(0, 0, W, H);
    float red[2] = {0, 0}, depth[2] = {0, 0};
    for (int round = 0; round < 7; round++) {
        for (int k = 0; k < 2; k++) {
            if (k && round % 3 == 1) continue; // only one of them
            red[k] = (float)(40 + 30 * round + k) / 255, depth[k] = (float)(20 + 32 * round + 7 * k) / 255;
            const color c = {red[k], 1, 0, 1};
            glBindFramebuffer(GL_FRAMEBUFFER, fbo[k]);
            glEnable(GL_DEPTH_TEST);
            glDepthFunc(GL_ALWAYS);
            if (round & 1) flat(c, 0, 0, W, H, depth[k] * 2 - 1);
            else {
                glClearColor(c[0], c[1], c[2], c[3]), glClearDepthf(depth[k]);
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);
            }
            glDisable(GL_DEPTH_TEST);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
        for (int i = 0; i < 2; i++) glActiveTexture(GL_TEXTURE0 + (GLenum)i), glBindTexture(target, tex[i]);
        draw_rect(p, 0, 0, W, H, 0);
        for (int k = 0; k < 2; k++) {
            const color c = {way == AGAIN_DEPTH ? 0 : red[k], way != AGAIN_DEPTH, way == AGAIN_COLOR ? 0 : depth[k], 1};
            put(&out, k * W / 2, 0, (k + 1) * W / 2, H, c);
        }
        char when[40];
        snprintf(when, sizeof when, "round %d", round);
        glActiveTexture(GL_TEXTURE0);
        check(&out, when);
    }
}

// Draws, copies and uploads to all images of a texture in turns, and after each of
// them a picture of all images. Every color is 0 or 1, which all formats keep.
enum { KEEP_ARRAY, KEEP_CUBE, KEEP_VOLUME, KEEP_LEVELS, KEEP_SHAPES };
static const char *const keep_shapes[] = {"array", "cube", "volume", "levels"};
static const struct { const char *name; GLenum internal, format, type; int parts; } keep_formats[] = {
    {"rgba8", GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4}, {"rgb8", GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE, 3},
    {"r8", GL_R8, GL_RED, GL_UNSIGNED_BYTE, 1}, {"rg8", GL_RG8, GL_RG, GL_UNSIGNED_BYTE, 2},
    {"rgb565", GL_RGB565, GL_RGB, GL_UNSIGNED_BYTE, 3}, {"srgb8-alpha8", GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, 4},
    {"rgba16f", GL_RGBA16F, GL_RGBA, GL_FLOAT, 4}, {"r11g11b10f", GL_R11F_G11F_B10F, GL_RGB, GL_FLOAT, 3},
};
enum { KEEP_FORMATS = sizeof keep_formats / sizeof *keep_formats, KEEP_IMAGES = 4, KEEP_SIDE = 32 };
static void keep_color(color c, int bits, int parts) {
    for (int i = 0; i < 4; i++) c[i] = i < parts ? (float)(bits >> i & 1) : i == 3;
}
static void keep_attach(int shape, GLuint tex, int image, int level) {
    if (shape == KEEP_CUBE) glFramebufferTexture2D(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)image, tex, level);
    else glFramebufferTextureLayer(GL_READ_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, level, image);
    if (shape == KEEP_CUBE) glFramebufferTexture2D(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)image, tex, level);
    else glFramebufferTextureLayer(GL_DRAW_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, tex, level, image);
}
static void layer_kept(int arg) {
    const int shape = arg % KEEP_SHAPES, kind = arg / KEEP_SHAPES, parts = keep_formats[kind].parts;
    const int levels = shape == KEEP_LEVELS ? 3 : 1;
    const GLenum target = shape == KEEP_CUBE ? GL_TEXTURE_CUBE_MAP : shape == KEEP_VOLUME ? GL_TEXTURE_3D : GL_TEXTURE_2D_ARRAY;
    static struct target out;
    if (!make(&out, RGBA8, 0)) return;
    GLuint tex, fbo;
    glGenTextures(1, &tex);
    glBindTexture(target, tex);
    // Without a fixed number of levels, as older programs do.
    for (int level = 0; level < levels; level++) {
        const int side = KEEP_SIDE >> level;
        if (shape != KEEP_CUBE) glTexImage3D(target, level, (GLint)keep_formats[kind].internal, side, side, KEEP_IMAGES, 0, keep_formats[kind].format, keep_formats[kind].type, 0);
        else for (GLenum i = 0; i < 6; i++) glTexImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + i, level, (GLint)keep_formats[kind].internal, side, side, 0, keep_formats[kind].format, keep_formats[kind].type, 0);
    }
    glTexParameteri(target, GL_TEXTURE_MIN_FILTER, levels > 1 ? GL_NEAREST_MIPMAP_NEAREST : GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(target, GL_TEXTURE_MAX_LEVEL, levels - 1);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    keep_attach(shape, tex, 0, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) { skip("no such target"); return; }
    char fs[900];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nprecision highp int;\nuniform highp %s t;\nout vec4 o;\nvoid main() {\n"
                            "    ivec2 p = ivec2(gl_FragCoord.xy);\n    int image = p.x / %d + p.y / %d * 2;\n    vec2 at = (vec2(p %% %d) + 0.5) / %d.0;\n"
                            "    float level = float(min(p.y %% %d / 11, %d));\n    o = textureLod(t, %s, level);\n}\n",
             shape == KEEP_CUBE ? "samplerCube" : shape == KEEP_VOLUME ? "sampler3D" : "sampler2DArray", W / 2, H / 2, W / 2, W / 2, H / 2, levels - 1,
             // The sides +x, -x, +y and -y, with the same direction of the first coordinate.
             shape == KEEP_CUBE ? "image == 0 ? vec3(1.0, 0.0, 1.0 - 2.0 * at.x) : image == 1 ? vec3(-1.0, 0.0, 2.0 * at.x - 1.0) : vec3(2.0 * at.x - 1.0, image == 2 ? 1.0 : -1.0, 0.0)"
             : shape == KEEP_VOLUME ? "vec3(at, (float(image) + 0.5) / 4.0)" : "vec3(at, float(image))");
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nvoid main() { gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n", fs);
    // The colors of the left and the right half of each image and level.
    static int now[KEEP_IMAGES][3][2];
    memset(now, 0, sizeof now);
    for (int image = 0; image < KEEP_IMAGES; image++) for (int level = 0; level < levels; level++) {
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        keep_attach(shape, tex, image, level);
        glClearColor(0, 0, 0, 0);
        glClear(GL_COLOR_BUFFER_BIT);
    }
    for (int round = 0; round < 12; round++) {
        const int image = round * 3 % KEEP_IMAGES, level = round % levels, side = KEEP_SIDE >> level;
        int *own = now[image][level];
        const int bits[2] = {(round * 5 + 1) & 15, (round * 3 + 6) & 15};
        glBindTexture(target, tex);
        if (round % 4 == 3) {
            // The right half comes from the program.
            static float many[KEEP_SIDE * KEEP_SIDE * 4];
            unsigned char *bytes = (unsigned char *)many;
            for (int i = 0; i < side * side / 2; i++) for (int k = 0; k < parts; k++) {
                if (keep_formats[kind].type == GL_FLOAT) many[i * parts + k] = (float)(bits[1] >> k & 1);
                else bytes[i * parts + k] = bits[1] >> k & 1 ? 255 : 0;
            }
            glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
            if (shape == KEEP_CUBE) glTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)image, level, side / 2, 0, side / 2, side, keep_formats[kind].format, keep_formats[kind].type, many);
            else glTexSubImage3D(target, level, side / 2, 0, image, side / 2, side, 1, keep_formats[kind].format, keep_formats[kind].type, many);
            glPixelStorei(GL_UNPACK_ALIGNMENT, 4);
            own[1] = bits[1];
        } else if (round % 4 == 2) {
            // The left half becomes that of another image.
            const int from = (image + 1) % KEEP_IMAGES;
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            keep_attach(shape, tex, from, level);
            if (shape == KEEP_CUBE) glCopyTexSubImage2D(GL_TEXTURE_CUBE_MAP_POSITIVE_X + (GLenum)image, level, 0, 0, 0, 0, side / 2, side);
            else glCopyTexSubImage3D(target, level, 0, 0, image, 0, 0, side / 2, side);
            own[0] = now[from][level][0];
        } else {
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            keep_attach(shape, tex, image, level);
            glEnable(GL_SCISSOR_TEST);
            for (int half = 0; half < 2; half++) {
                color c;
                keep_color(c, bits[half], 4);
                glScissor(half * side / 2, 0, side / 2, side);
                glViewport(0, 0, side, side);
                if (round & 1) flat(c, 0, 0, W, H, 0);
                else glClearColor(c[0], c[1], c[2], c[3]), glClear(GL_COLOR_BUFFER_BIT);
                own[half] = bits[half];
            }
            glDisable(GL_SCISSOR_TEST);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, out.fbo);
        glViewport(0, 0, W, H);
        glBindTexture(target, tex);
        draw_rect(p, 0, 0, W, H, 0);
        for (int i = 0; i < KEEP_IMAGES; i++) for (int y = 0; y < H / 2; y++) for (int half = 0; half < 2; half++) {
            const int row = y / 11 < levels ? y / 11 : levels - 1, x0 = i % 2 * W / 2 + half * W / 4, y0 = i / 2 * H / 2 + y;
            color c;
            keep_color(c, now[i][row][half], parts);
            put(&out, x0, y0, x0 + W / 4, y0 + 1, c);
        }
        char when[40];
        snprintf(when, sizeof when, "round %d", round);
        check(&out, when);
    }
}

static void add_layers(void) {
    for (int i = 0; i < 2 * AGAINS; i++) add(layer_again, i, "layer-again-%s-%s", i < AGAINS ? "array" : "cube", layer_ways[i % AGAINS]);
    for (int i = 0; i < KEEP_FORMATS * KEEP_SHAPES; i++) add(layer_kept, i, "layer-kept-%s-%s", keep_shapes[i % KEEP_SHAPES], keep_formats[i / KEEP_SHAPES].name);
}
