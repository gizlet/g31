// Integers and floats in images with four samples, a part of glcheck.c. Each sample
// gets numbers of its own, and the model has all of them.
enum { SN_FORMATS = WHOLE_TARGETS + FLOAT_TARGETS };
static numbers sn_want[4][W * H];

static const char *sn_name(int i) { return i < WHOLE_TARGETS ? wholes[i].name : float_formats[i - WHOLE_TARGETS].name; }
static GLenum sn_internal(int i) { return i < WHOLE_TARGETS ? wholes[i].internal : float_formats[i - WHOLE_TARGETS].internal; }
static void sn_any(int i, numbers n) {
    if (i < WHOLE_TARGETS) any_numbers(&wholes[i], n);
    else any_floats(&float_formats[i - WHOLE_TARGETS], n);
}
// What the numbers are in a shader: 'u', 'i' or a float.
static char sn_class(int i) { return i >= WHOLE_TARGETS ? 'f' : wholes[i].sign ? 'i' : 'u'; }

// Draw the numbers to the samples in `samples`.
static void sn_rect(int i, const numbers n, int samples, int x0, int y0, int x1, int y1) {
    static GLuint p[3];
    char class = sn_class(i);
    GLuint *own = &p[class == 'f' ? 2 : class == 'i'];
    if (!*own) {
        char fs[400];
        snprintf(fs, sizeof fs, "#version 310 es\nprecision highp float;\nprecision highp int;\nuniform uint n[4];\nout %s o;\n"
                                "void main() { o = %s(uvec4(n[0], n[1], n[2], n[3])); }\n",
                 class == 'f' ? "vec4" : class == 'i' ? "ivec4" : "uvec4", class == 'f' ? "uintBitsToFloat" : class == 'i' ? "ivec4" : "");
        *own = program(ZF_VS, fs);
    }
    glUseProgram(*own);
    for (int k = 0; k < 4; k++) glUniform1ui(glGetUniformLocation(*own, (const char *[]){"n[0]", "n[1]", "n[2]", "n[3]"}[k]), n[k]);
    glEnable(GL_SAMPLE_MASK);
    glSampleMaski(0, (GLbitfield)samples);
    draw_rect(*own, x0, y0, x1, y1, 0);
    glDisable(GL_SAMPLE_MASK);
}
static void sn_put(const numbers n, int samples, int mask, int x0, int y0, int x1, int y1) {
    for (int s = 0; s < 4; s++)
        for (int y = y0; y < y1 && samples >> s & 1; y++)
            for (int x = x0; x < x1; x++)
                for (int k = 0; k < 4; k++) if (mask >> k & 1) sn_want[s][y * W + x][k] = n[k];
}
static void sn_same(int i, const numbers *want, const numbers *got, const char *when) {
    if (i < WHOLE_TARGETS) same_numbers(W, H, want, got, when);
    else same_floats(W, H, want, got, when);
}
static void sn_missing(int i, numbers n) { // the numbers that the format does not have
    int parts = i < WHOLE_TARGETS ? wholes[i].parts : float_formats[i - WHOLE_TARGETS].parts;
    for (int k = parts; k < 4; k++) n[k] = k < 3 ? 0 : i < WHOLE_TARGETS ? 1 : ONE_BITS;
}

static void raw_samples(int arg) {
    int i = arg / 2, buffer = arg % 2, whole = i < WHOLE_TARGETS;
    GLuint names[2];
    numbers n;
    whole_seed = (unsigned)arg;
    GLuint fbo = samples_target(!buffer, sn_internal(i), 0, names);
    sn_any(i, n);
    if (sn_class(i) == 'f') glClearBufferfv(GL_COLOR, 0, (const GLfloat *)n);
    else if (sn_class(i) == 'i') glClearBufferiv(GL_COLOR, 0, (const GLint *)n);
    else glClearBufferuiv(GL_COLOR, 0, n);
    sn_put(n, 15, 15, 0, 0, W, H);
    for (int s = 0; s < 4; s++) {
        sn_any(i, n);
        sn_rect(i, n, 1 << s, 8, 8, 56, 56);
        sn_put(n, 1 << s, 15, 8, 8, 56, 56);
    }
    glFlush(); // the next pass keeps them
    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    sn_any(i, n);
    sn_rect(i, n, 6, 20, 30, 40, 64);
    sn_put(n, 6, 15, 20, 30, 40, 64);
    if (whole) { // some of the numbers
        sn_any(i, n);
        glColorMask(1, 0, 1, 0);
        sn_rect(i, n, 11, 4, 40, 30, 60);
        glColorMask(1, 1, 1, 1);
        sn_put(n, 11, 5, 4, 40, 30, 60);
    } else { // sums that all of the formats have
        static const float added[4] = {.25f, 4, 8, .5f};
        for (int s = 0; s < 4; s++) {
            const float first[4] = {1 + s, 2 + 2 * s, .5f + .5f * s, 1};
            numbers sum;
            memcpy(n, first, sizeof n);
            sn_rect(i, n, 1 << s, 44, 4, 60, 44);
            for (int k = 0; k < 4; k++) sum[k] = bits_of(first[k] + (s == 2 ? 0 : added[k]));
            sn_missing(i, sum);
            sn_put(sum, 1 << s, 15, 44, 4, 60, 44);
        }
        glEnable(GL_BLEND);
        glBlendFunc(GL_ONE, GL_ONE);
        memcpy(n, added, sizeof n);
        sn_rect(i, n, 11, 44, 4, 60, 44);
        glDisable(GL_BLEND);
    }
    no_error("drawing to samples");
    for (int s = 0; s < 4 && !buffer; s++) {
        static GLuint p[3], out;
        char what[40], class = sn_class(i);
        GLuint *own = &p[class == 'f' ? 2 : class == 'i'];
        if (!*own) {
            char fs[400];
            snprintf(fs, sizeof fs, "#version 310 es\nprecision highp float;\nprecision highp int;\nuniform highp %ssampler2DMS t;\nuniform int k;\nout uvec4 o;\n"
                                    "void main() { o = %s(texelFetch(t, ivec2(gl_FragCoord.xy), k)); }\n",
                     class == 'f' ? "" : class == 'i' ? "i" : "u", class == 'f' ? "floatBitsToUint" : "uvec4");
            *own = program(ZF_VS, fs);
        }
        if (!out) out = whole_target(&wholes[RGBA32UI]);
        glBindFramebuffer(GL_FRAMEBUFFER, out);
        glUseProgram(*own);
        glUniform1i(glGetUniformLocation(*own, "k"), s);
        glBindTexture(GL_TEXTURE_2D_MULTISAMPLE, names[0]);
        draw_rect(*own, 0, 0, W, H, 0);
        glReadPixels(0, 0, W, H, GL_RGBA_INTEGER, GL_UNSIGNED_INT, whole_got);
        no_error("looking at a sample");
        snprintf(what, sizeof what, "sample %d", s);
        sn_same(i, sn_want[s], whole_got, what);
    }
    // One of the samples, or the average of floats.
    GLuint one = whole ? whole_target(&wholes[i]) : float_target(&float_formats[i - WHOLE_TARGETS]);
    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo);
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, one);
    glBlitFramebuffer(0, 0, W, H, 0, 0, W, H, GL_COLOR_BUFFER_BIT, GL_NEAREST);
    no_error("glBlitFramebuffer");
    glBindFramebuffer(GL_FRAMEBUFFER, one);
    if (whole) glReadPixels(0, 0, W, H, GL_RGBA_INTEGER, wholes[i].sign ? GL_INT : GL_UNSIGNED_INT, whole_got);
    else glReadPixels(0, 0, W, H, GL_RGBA, GL_FLOAT, whole_got);
    no_error("glReadPixels");
    for (int t = 0; t < W * H; t++) {
        if (whole) {
            int known = 0;
            for (int s = 0; s < 4; s++) known |= !memcmp(whole_got[t], sn_want[s][t], sizeof(numbers));
            if (!known) fail("texel %d,%d has the numbers of no sample: %u %u %u %u", t % W, t / W, whole_got[t][0], whole_got[t][1], whole_got[t][2], whole_got[t][3]);
            continue;
        }
        for (int k = 0; k < 4; k++) {
            double sum = 0, most = 0;
            for (int s = 0; s < 4; s++) sum += as_float(sn_want[s][t][k]) / 4, most = fmax(most, fabs(as_float(sn_want[s][t][k])));
            float got = as_float(whole_got[t][k]);
            if (!(fabs(got - sum) <= ldexp(most, -float_formats[i - WHOLE_TARGETS].fraction)))
                fail("number %d of texel %d,%d is %.9g instead of an average of %.9g", k, t % W, t / W, got, sum);
        }
    }
}

static void add_raw_samples(void) {
    for (int i = 0; i < 2 * SN_FORMATS; i++) add(raw_samples, i, "raw-samples-%s-%s", i % 2 ? "buffer" : "texture", sn_name(i / 2));
}
