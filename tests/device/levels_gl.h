// Levels that glGenerateMipmap makes, for all sorts of sizes and formats, and for whoever looks at
// them. A part of glcheck.c.
enum { LV_SHOWN, LV_CORNERS, LV_TARGET, LV_KEPT, LV_CHANGED, LV_AGAIN, LV_BASE, LV_STORAGE, LV_WAYS };
static const char *const level_ways[] = {"shown", "corners", "target", "kept", "changed", "again", "base", "storage"};
static const struct level_format {
    const char *name;
    GLenum internal, sized, format, type;
    int bytes, near; // how far a byte can be from the average
} level_formats[] = {
    {"rgba8", GL_RGBA, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 3},
    {"rgb8", GL_RGB, GL_RGB8, GL_RGB, GL_UNSIGNED_BYTE, 3, 3},
    {"rgb565", GL_RGB, GL_RGB565, GL_RGB, GL_UNSIGNED_SHORT_5_6_5, 2, 16}, // all levels round up
    {"rgba4", GL_RGBA, GL_RGBA4, GL_RGBA, GL_UNSIGNED_SHORT_4_4_4_4, 2, 28},
    {"rgb5a1", GL_RGBA, GL_RGB5_A1, GL_RGBA, GL_UNSIGNED_SHORT_5_5_5_1, 2, 16},
    {"r8", GL_R8, GL_R8, GL_RED, GL_UNSIGNED_BYTE, 1, 3},
    {"rg8", GL_RG8, GL_RG8, GL_RG, GL_UNSIGNED_BYTE, 2, 3},
    {"luminance", GL_LUMINANCE, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, 1, 3},
    {"alpha", GL_ALPHA, 0, GL_ALPHA, GL_UNSIGNED_BYTE, 1, 3},
    {"luminance-alpha", GL_LUMINANCE_ALPHA, 0, GL_LUMINANCE_ALPHA, GL_UNSIGNED_BYTE, 2, 3},
    {"white-alpha", GL_RGBA, GL_RGBA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 3}, // as for letters
    {"srgb8", GL_SRGB8_ALPHA8, GL_SRGB8_ALPHA8, GL_RGBA, GL_UNSIGNED_BYTE, 4, 3},
};
enum { LV_FORMATS = sizeof level_formats / sizeof *level_formats, LV_WHITE = 10, LV_MOST = 256, LV_LEVELS = 9 };
static const int level_sizes[][2] = {{256, 256}, {256, 64}, {128, 128}, {16, 256}, {64, 64}, {100, 60}, {7, 1}};

static float level_light(float v) { return v <= .04045f ? v / 12.92f : powf((v + .055f) / 1.055f, 2.4f); }
static int level_random(uint32_t *seed) { return (int)((*seed = *seed * 1664525u + 1013904223u) >> 24); }

// Texels for a format, and the colors that a shader sees, in light.
static void level_texels(int format, const int *size, uint32_t seed, unsigned char *out, float (*seen)[4]) {
    const struct level_format *f = &level_formats[format];
    for (int i = 0; i < size[0] * size[1]; i++) {
        unsigned char *p = out + i * f->bytes, v[4] = {255, 255, 255, 255};
        float *s = seen[i];
        for (int k = 0; k < 4; k++) v[k] = (unsigned char)level_random(&seed);
        if (format == LV_WHITE) memset(v, 255, 3);
        if (f->type == GL_UNSIGNED_BYTE) {
            memcpy(p, v, (size_t)f->bytes);
            float l = v[0] / 255.f, a = v[f->bytes - 1] / 255.f;
            for (int k = 0; k < 4; k++) s[k] = k < f->bytes ? v[k] / 255.f : k == 3;
            if (f->format == GL_LUMINANCE) s[0] = s[1] = s[2] = l, s[3] = 1;
            else if (f->format == GL_ALPHA) s[0] = s[1] = s[2] = 0, s[3] = a;
            else if (f->format == GL_LUMINANCE_ALPHA) s[0] = s[1] = s[2] = l, s[3] = a;
            else if (f->internal == GL_SRGB8_ALPHA8)
                for (int k = 0; k < 3; k++) s[k] = level_light(s[k]);
        } else {
            static const int bits[][4] = {{5, 6, 5, 0}, {4, 4, 4, 4}, {5, 5, 5, 1}};
            const int *b = bits[f->type == GL_UNSIGNED_SHORT_5_6_5 ? 0 : f->type == GL_UNSIGNED_SHORT_4_4_4_4 ? 1 : 2];
            uint32_t word = 0;
            for (int k = 0; k < 4; k++) {
                int most = (1 << b[k]) - 1, n = v[k] & most;
                if (b[k] == 1) n = 1; // one bit has no room for averages
                word = word << b[k] | (uint32_t)n, s[k] = most ? (float)n / most : 1;
            }
            p[0] = (unsigned char)word, p[1] = (unsigned char)(word >> 8);
        }
    }
}

// The averages for the next level.
static void level_next(float (*from)[4], const int *size, float (*to)[4], int *next) {
    for (int i = 0; i < 2; i++) next[i] = size[i] > 1 ? size[i] / 2 : 1;
    for (int y = 0; y < next[1]; y++)
        for (int x = 0; x < next[0]; x++) {
            float sum[4] = {0}, all = (float)size[0] * size[1];
            int x0 = x * size[0], x1 = x0 + size[0], y0 = y * size[1], y1 = y0 + size[1];
            for (int v = y0 / next[1]; v * next[1] < y1; v++)
                for (int u = x0 / next[0]; u * next[0] < x1; u++) {
                    int l = u * next[0], r = l + next[0], b = v * next[1], t = b + next[1];
                    float part = (float)((r < x1 ? r : x1) - (l > x0 ? l : x0)) * ((t < y1 ? t : y1) - (b > y0 ? b : y0));
                    for (int k = 0; k < 4; k++) sum[k] += part * from[v * size[0] + u][k];
                }
            for (int k = 0; k < 4; k++) to[y * next[0] + x][k] = sum[k] / all;
        }
}

static float level_seen[LV_LEVELS][LV_MOST * LV_MOST][4];
static unsigned char level_bytes[LV_MOST * LV_MOST * 4];

static void levels(int arg) {
    int format = arg / LV_WAYS, way = arg % LV_WAYS;
    const struct level_format *f = &level_formats[format];
    if ((way == LV_TARGET && (!f->sized || f->internal == GL_SRGB8_ALPHA8)) || (way == LV_STORAGE && !f->sized)) skip("not for this format");
    GLuint show = program("#version 300 es\nin vec2 p;\nvoid main() { gl_Position = vec4(p, 0.0, 1.0); }\n",
                          "#version 300 es\nprecision highp float;\nuniform sampler2D t;\nuniform int level;\nout vec4 o;\nvoid main() { o = texelFetch(t, ivec2(gl_FragCoord.xy), level); }\n");
    // The vertex shader reads the texels, and each of them is a point.
    GLuint corners = program("#version 300 es\nuniform highp sampler2D t;\nuniform int level;\nuniform int width;\nuniform vec2 scale;\nout vec4 c;\n"
                             "void main() { ivec2 at = ivec2(gl_VertexID % width, gl_VertexID / width); c = texelFetch(t, at, level);\n"
                             "  gl_PointSize = 1.0; gl_Position = vec4((vec2(at) + 0.5) * scale - 1.0, 0.0, 1.0); }\n",
                             "#version 300 es\nprecision highp float;\nin vec4 c;\nout vec4 o;\nvoid main() { o = c; }\n");
    GLuint target, fbo, other;
    glGenTextures(1, &target);
    glBindTexture(GL_TEXTURE_2D, target);
    glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, LV_MOST, LV_MOST);
    glGenFramebuffers(1, &fbo);
    glGenFramebuffers(1, &other);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, target, 0);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    static const float cover[] = {-1, -1, 3, -1, -1, 3};
    GLuint vao, buffer;
    glGenVertexArrays(1, &vao);
    glBindVertexArray(vao);
    glGenBuffers(1, &buffer);
    glBindBuffer(GL_ARRAY_BUFFER, buffer);
    glBufferData(GL_ARRAY_BUFFER, sizeof cover, cover, GL_STATIC_DRAW);
    GLint place = glGetAttribLocation(show, "p");
    for (size_t s = 0; s < sizeof level_sizes / sizeof *level_sizes; s++) {
        int sizes[LV_LEVELS][2] = {{level_sizes[s][0], level_sizes[s][1]}}, count = 1, first = way == LV_BASE && sizes[0][0] > 16;
        GLuint t;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST_MIPMAP_NEAREST);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        while (sizes[count - 1][0] * sizes[count - 1][1] > 1) {
            for (int i = 0; i < 2; i++) sizes[count][i] = sizes[count - 1][i] > 1 ? sizes[count - 1][i] / 2 : 1;
            count++;
        }
        if (way == LV_STORAGE) glTexStorage2D(GL_TEXTURE_2D, count, f->sized, sizes[0][0], sizes[0][1]);
        for (int round = 0; round < (way == LV_AGAIN ? 3 : 1); round++) {
            for (int i = 0; i <= first; i++) {
                level_texels(format, sizes[i], (uint32_t)(arg * 100 + (int)s * 10 + round + i * 7), level_bytes, level_seen[i]);
                if (way == LV_STORAGE || round) glTexSubImage2D(GL_TEXTURE_2D, i, 0, 0, sizes[i][0], sizes[i][1], f->format, f->type, level_bytes);
                else glTexImage2D(GL_TEXTURE_2D, i, (GLint)(f->sized ? f->sized : f->internal), sizes[i][0], sizes[i][1], 0, f->format, f->type, level_bytes);
            }
            no_error("the upload");
            if (first) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, first);
            glGenerateMipmap(GL_TEXTURE_2D);
            if (first) glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_BASE_LEVEL, 0);
            no_error("glGenerateMipmap");
            for (int i = first; i + 1 < count; i++) {
                int next[2];
                level_next(level_seen[i], sizes[i], level_seen[i + 1], next);
            }
            int changed = count > 2 ? 2 : count - 1;
            if (way == LV_KEPT) { // the others stay as they are
                level_texels(format, sizes[0], (uint32_t)arg + 999, level_bytes, level_seen[0]);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, sizes[0][0], sizes[0][1], f->format, f->type, level_bytes);
            } else if (way == LV_CHANGED) { // but one
                level_texels(format, sizes[changed], (uint32_t)arg + 999, level_bytes, level_seen[changed]);
                glTexSubImage2D(GL_TEXTURE_2D, changed, 0, 0, sizes[changed][0], sizes[changed][1], f->format, f->type, level_bytes);
            }
            no_error("the change");
            for (int i = 0; i < count; i++) {
                const int *size = sizes[i];
                static unsigned char pixels[LV_MOST * LV_MOST * 4];
                if (way == LV_TARGET) {
                    glBindFramebuffer(GL_FRAMEBUFFER, other);
                    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, t, i);
                    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
                        fail("level %d is no target", i);
                        break;
                    }
                } else {
                    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
                    glViewport(0, 0, size[0], size[1]);
                    glClearColor(.5f, .5f, .5f, .5f);
                    glClear(GL_COLOR_BUFFER_BIT);
                    GLuint prog = way == LV_CORNERS ? corners : show;
                    glUseProgram(prog);
                    glUniform1i(glGetUniformLocation(prog, "level"), i);
                    if (way == LV_CORNERS) {
                        glDisableVertexAttribArray((GLuint)place);
                        glUniform1i(glGetUniformLocation(prog, "width"), size[0]);
                        glUniform2f(glGetUniformLocation(prog, "scale"), 2.f / size[0], 2.f / size[1]);
                        glDrawArrays(GL_POINTS, 0, size[0] * size[1]);
                    } else {
                        glEnableVertexAttribArray((GLuint)place);
                        glVertexAttribPointer((GLuint)place, 2, GL_FLOAT, GL_FALSE, 0, NULL);
                        glDrawArrays(GL_TRIANGLES, 0, 3);
                    }
                }
                glReadPixels(0, 0, size[0], size[1], GL_RGBA, GL_UNSIGNED_BYTE, pixels);
                no_error("a look at a level");
                // What is rounded in one level counts in the next ones as well.
                int exact = i <= first || (way == LV_CHANGED && i == changed), near = exact ? 1 : f->near;
                // Nobody says how three texels become one.
                for (int k = first; k < i && !exact; k++)
                    if ((sizes[k][0] > 1 && sizes[k][0] & 1) || (sizes[k][1] > 1 && sizes[k][1] & 1)) near = 255;
                for (int at = 0; at < size[0] * size[1]; at++)
                    for (int k = 0; k < 4; k++) {
                        float want = level_seen[i][at][k] * 255;
                        if (fabsf(pixels[at * 4 + k] - want) > (float)near + .51f) {
                            fail("size %d x %d, round %d, level %d: channel %d of texel %d, %d is %d instead of %.1f", sizes[0][0], sizes[0][1], round, i, k, at % size[0], at / size[0], pixels[at * 4 + k], want);
                            return;
                        }
                    }
            }
        }
        glDeleteTextures(1, &t);
    }
    glDisableVertexAttribArray((GLuint)place);
}

static void add_levels(void) {
    for (int i = 0; i < LV_FORMATS * LV_WAYS; i++) add(levels, i, "levels-%s-%s", level_formats[i / LV_WAYS].name, level_ways[i % LV_WAYS]);
}
