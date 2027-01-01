// Passes that draw to the same layer of an array or side of a cube again and again,
// with a lookup after each of them, as for shadows. A part of glcheck.c.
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

static void add_layers(void) {
    for (int i = 0; i < 2 * AGAINS; i++) add(layer_again, i, "layer-again-%s-%s", i < AGAINS ? "array" : "cube", layer_ways[i % AGAINS]);
}
