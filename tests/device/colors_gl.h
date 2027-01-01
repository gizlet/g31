// Fragment shaders with many colors of their own, a part of glcheck.c. Each color takes
// registers that the others need, too, and more of them if a shader blends it.
static void own_colors(int arg) {
    int count = 3 + arg % 2, lanes = 1 + arg / 2 % 4, blend = arg / 8;
    static struct target t[4];
    GLuint fbo;
    GLenum all[4];
    char vs[900], fs[1200];
    static const char *const types[] = {"float", "vec2", "vec3", "vec4"};
    int v = snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\n");
    int f = snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\n");
    for (int i = 0; i < count; i++) {
        if (!make(&t[i], RGBA8, 0)) return;
        clear(&t[i], A, -1);
        all[i] = GL_COLOR_ATTACHMENT0 + (GLenum)i;
        v += snprintf(vs + v, sizeof vs - (size_t)v, "out %s v%d;\n", types[lanes - 1], i);
        f += snprintf(fs + f, sizeof fs - (size_t)f, "in %s v%d;\nlayout(location = %d) out %s o%d;\n", types[lanes - 1], i, i, types[lanes - 1], i);
    }
    v += snprintf(vs + v, sizeof vs - (size_t)v, "void main() {\n");
    f += snprintf(fs + f, sizeof fs - (size_t)f, "void main() {\n");
    for (int i = 0; i < count; i++) {
        v += snprintf(vs + v, sizeof vs - (size_t)v, "    v%d = %s(vec4(%d.0, %d.0, %d.0, %d.0) / 255.0);\n", i, types[lanes - 1], 40 * i + 5, 40 * i + 20, 40 * i + 90, 40 * i + 130);
        f += snprintf(fs + f, sizeof fs - (size_t)f, "    o%d = v%d;\n", i, i);
    }
    snprintf(vs + v, sizeof vs - (size_t)v, "    gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0);\n}\n");
    snprintf(fs + f, sizeof fs - (size_t)f, "}\n");
    GLuint p = program(vs, fs);
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    for (int i = 0; i < count; i++) glFramebufferTexture2D(GL_FRAMEBUFFER, all[i], GL_TEXTURE_2D, t[i].tex, 0);
    glDrawBuffers(count, all);
    glViewport(0, 0, W, H);
    // The equation keeps the larger number, so that the colors stay the same.
    if (blend) glEnable(GL_BLEND), glBlendEquation(GL_MAX);
    glColorMask(1, lanes > 1, lanes > 2, lanes > 3);
    glClear(GL_COLOR_BUFFER_BIT);
    draw_rect(p, 8, 8, 56, 40, 0);
    glColorMask(1, 1, 1, 1);
    glDisable(GL_BLEND), glBlendEquation(GL_FUNC_ADD);
    no_error("several colors");
    for (int i = 0; i < count; i++) {
        color c;
        memcpy(c, A, sizeof c);
        for (int k = 0; k < lanes; k++) {
            static const int first[] = {5, 20, 90, 130};
            float own = (float)(40 * i + first[k]) / 255;
            c[k] = blend && A[k] > own ? A[k] : own;
        }
        put(&t[i], 8, 8, 56, 40, c);
        char what[20];
        snprintf(what, sizeof what, "color %d", i);
        check_blended(&t[i], 1, what);
    }
}

// So many colors make the tiles of a pass smaller than the blocks of compressed images. Each
// pass draws into a part and leaves the rest alone, the depths as well.
static void kept_colors(int arg) {
    int count = arg % 10, depths = arg / 10;
    static struct target t[8], aside;
    GLenum all[8];
    GLuint fbo;
    char fs[900];
    int f = snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform vec4 color[%d];\n", count);
    for (int i = 0; i < count; i++) {
        if (!make(&t[i], RGBA8, 0)) return;
        clear(&t[i], palette[i % 4], -1);
        all[i] = GL_COLOR_ATTACHMENT0 + (GLenum)i;
        f += snprintf(fs + f, sizeof fs - (size_t)f, "layout(location = %d) out vec4 o%d;\n", i, i);
    }
    f += snprintf(fs + f, sizeof fs - (size_t)f, "void main() {\n");
    for (int i = 0; i < count; i++) f += snprintf(fs + f, sizeof fs - (size_t)f, "    o%d = color[%d];\n", i, i);
    snprintf(fs + f, sizeof fs - (size_t)f, "}\n");
    GLuint p = program(RECT_VS, fs);
    if (!make(&aside, RGBA8, 0)) return;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    for (int i = 0; i < count; i++) glFramebufferTexture2D(GL_FRAMEBUFFER, all[i], GL_TEXTURE_2D, t[i].tex, 0);
    if (depths) {
        glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_STENCIL_ATTACHMENT, GL_RENDERBUFFER, depth_buffer());
        glEnable(GL_DEPTH_TEST), glDepthFunc(GL_LESS);
        glClearDepthf(1), glClear(GL_DEPTH_BUFFER_BIT);
    }
    glDrawBuffers(count, all);
    static unsigned char drawn[H][W];
    for (int n = 0; n <= 24; n++) {
        // The last one covers all that is left, if there are depths to tell.
        int last = n == 24, x0 = last ? 0 : n * 13 % 44, y0 = last ? 0 : n * 7 % 46, x1 = last ? W : x0 + 20, y1 = last ? H : y0 + 18;
        float colors[8][4];
        if (last && !depths) break;
        for (int i = 0; i < count; i++) memcpy(colors[i], palette[(n + i) % 4], sizeof colors[i]);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glViewport(0, 0, W, H);
        glUseProgram(p);
        glUniform4fv(glGetUniformLocation(p, "color"), count, colors[0]);
        draw_rect(p, x0, y0, x1, y1, last ? .9f : .5f - (float)n / 64);
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++) {
                if (last && drawn[y][x]) continue;
                drawn[y][x] = 1;
                for (int i = 0; i < count; i++) memcpy(t[i].want[y][x], colors[i], sizeof(color));
            }
        clear(&aside, palette[n % 4], -1);
        glFlush();
    }
    no_error("passes with many colors");
    glDisable(GL_DEPTH_TEST);
    for (int i = 0; i < count; i++) {
        char what[20];
        snprintf(what, sizeof what, "color %d", i);
        check(&t[i], what);
    }
}

// Passes that keep their image and draw one small rectangle, whose place comes to the shader
// in different ways. Nothing of it may be missing, and nothing else may change.
enum {
    PLACE_UNIFORM, PLACE_NUMBER, PLACE_TABLE, PLACE_ARRAY, PLACE_MATRIX, PLACE_BLOCK, PLACE_TURNED, PLACE_FAR, PLACE_SHORTS, PLACE_WHOLE,
    PLACE_INDEXED, PLACE_RANGE, PLACE_CLIENT, PLACE_CHANGED, PLACE_CAPTURED, PLACE_PARTS, PLACE_MODES
};
static const struct { const char *name, *declared, *place; } place_ways[] = {
    [PLACE_UNIFORM] = {"uniform", "", "mix(rect.xy, rect.zw, p)"},
    [PLACE_NUMBER] = {"number", "", "mix(rect.xy, rect.zw, vec2(gl_VertexID & 1, gl_VertexID >> 1))"},
    [PLACE_TABLE] = {"table", "const vec2 all[4] = vec2[4](vec2(0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(1.0));\n", "mix(rect.xy, rect.zw, all[gl_VertexID])"},
    [PLACE_ARRAY] = {"array", "uniform vec4 corners[4];\n", "corners[gl_VertexID].xy"},
    [PLACE_MATRIX] = {"matrix", "uniform mat4 view;\n", "(view * vec4(p, 0.0, 1.0)).xy"},
    [PLACE_BLOCK] = {"block", "layout(std140) uniform Place { vec4 unused; vec4 at; };\n", "mix(at.xy, at.zw, p)"},
    [PLACE_TURNED] = {"turned", "uniform float turn;\n", "vec2(rect.y * cos(turn) + rect.x * sin(turn), rect.y * sin(turn) - rect.x * cos(turn)) + (rect.zw - rect.xy) * p"},
    [PLACE_FAR] = {"far", "", "mix(rect.xy, rect.zw, p) * 3.0"},
    [PLACE_SHORTS] = {"shorts", "", "mix(rect.xy, rect.zw, p / 700.0)"},
    [PLACE_WHOLE] = {"whole", "layout(location = 1) in ivec2 q;\n", "mix(rect.xy, rect.zw, vec2(q / 9))"},
    [PLACE_INDEXED] = {"indexed", "", "mix(rect.xy, rect.zw, p)"},
    [PLACE_RANGE] = {"range", "", "p"},
    [PLACE_CLIENT] = {"client", "", "p"},
    [PLACE_CHANGED] = {"changed", "", "p"},
    [PLACE_CAPTURED] = {"captured", "", "p"},
    [PLACE_PARTS] = {"several", "", "p"},
};
enum { PLACE_ROUNDS = 24 };
static void place_at(int n, int at[4]) {
    at[0] = n * 13 % 50, at[1] = n * 7 % 51, at[2] = at[0] + 3 + n % 11, at[3] = at[1] + 3 + n % 10;
}
// The corners of a strip in normalized coordinates.
static void place_corners(const int at[4], float v[4][2]) {
    for (int i = 0; i < 4; i++) v[i][0] = (float)at[i & 1 ? 2 : 0] * 2 / W - 1, v[i][1] = (float)at[i & 2 ? 3 : 1] * 2 / H - 1;
}
static void kept_places(int arg) {
    int way = arg % PLACE_MODES, deep = arg / PLACE_MODES;
    struct target t, aside;
    GLuint depth = deep ? depth_buffer() : 0;
    if (!make(&t, RGBA8, depth) || !make(&aside, RGBA8, 0)) return;
    clear(&t, palette[2], deep ? 1 : -1);
    rect(&t, 5, 9, 60, 47, 0.9f, palette[3]);
    clear(&aside, palette[0], -1);
    char vs[900];
    snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\n%svoid main() { gl_Position = vec4(%s, %s); }\n",
             place_ways[way].declared, place_ways[way].place, way == PLACE_FAR ? "0.9, 3.0" : "0.3, 1.0");
    GLuint prog = program(vs, PLAIN_FS), capture = 0, feedback = 0, vao, b[3];
    if (way == PLACE_CAPTURED) {
        static const char *const out[] = {"at"};
        capture = glCreateProgram();
        const char *src[2] = {"#version 300 es\nuniform vec4 rect;\nout vec2 at;\nvoid main() { at = mix(rect.xy, rect.zw, vec2(gl_VertexID & 1, gl_VertexID >> 1)); gl_Position = vec4(0.0); }\n", PLAIN_FS};
        for (int i = 0; i < 2; i++) {
            GLuint s = glCreateShader(i ? GL_FRAGMENT_SHADER : GL_VERTEX_SHADER);
            glShaderSource(s, 1, &src[i], 0), glCompileShader(s), glAttachShader(capture, s);
        }
        glTransformFeedbackVaryings(capture, 1, out, GL_INTERLEAVED_ATTRIBS);
        glLinkProgram(capture);
        glGenTransformFeedbacks(1, &feedback);
    }
    glGenVertexArrays(1, &vao);
    glGenBuffers(3, b);
    glBindVertexArray(way == PLACE_CLIENT ? 0 : vao);
    glBindBuffer(GL_ARRAY_BUFFER, b[0]);
    float all[PLACE_ROUNDS][4][2];
    for (int n = 0; n < PLACE_ROUNDS; n++) {
        int at[4];
        place_at(n, at), place_corners(at, all[n]);
    }
    static const float square[6][2] = {{7, 7}, {7, 7}, {0, 0}, {1, 0}, {0, 1}, {1, 1}};
    static const GLshort shorts[4][2] = {{0, 0}, {700, 0}, {0, 700}, {700, 700}};
    static const GLbyte bytes[4][4] = {{0, 0}, {9, 0}, {0, 9}, {9, 9}};
    static const GLushort index[6] = {2, 3, 4, 4, 3, 5};
    GLint stride = 0;
    size_t first = 2 * sizeof square[0];
    if (way == PLACE_SHORTS) glBufferData(GL_ARRAY_BUFFER, sizeof shorts, shorts, GL_STATIC_DRAW), glVertexAttribPointer(0, 2, GL_SHORT, 0, 0, 0);
    else if (way == PLACE_RANGE || way == PLACE_PARTS) glBufferData(GL_ARRAY_BUFFER, sizeof all, all, GL_STATIC_DRAW), glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    else if (way == PLACE_CHANGED || way == PLACE_CAPTURED) glBufferData(GL_ARRAY_BUFFER, sizeof all[0], 0, GL_DYNAMIC_DRAW), glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
    else glBufferData(GL_ARRAY_BUFFER, sizeof square, square, GL_STATIC_DRAW), glVertexAttribPointer(0, 2, GL_FLOAT, 0, stride, (void *)(way == PLACE_INDEXED ? 0 : first));
    glEnableVertexAttribArray(0);
    if (way == PLACE_WHOLE) {
        glBindBuffer(GL_ARRAY_BUFFER, b[1]);
        glBufferData(GL_ARRAY_BUFFER, sizeof bytes, bytes, GL_STATIC_DRAW);
        glVertexAttribIPointer(1, 2, GL_BYTE, 4, 0), glEnableVertexAttribArray(1);
    }
    if (way == PLACE_INDEXED) glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]), glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof index, index, GL_STATIC_DRAW);
    if (way == PLACE_BLOCK) {
        glBindBuffer(GL_UNIFORM_BUFFER, b[2]);
        glBufferData(GL_UNIFORM_BUFFER, 32, 0, GL_DYNAMIC_DRAW);
        glBindBufferBase(GL_UNIFORM_BUFFER, 0, b[2]);
        glUniformBlockBinding(prog, glGetUniformBlockIndex(prog, "Place"), 0);
    }
    glDepthFunc(GL_LEQUAL);
    for (int n = 0; n < PLACE_ROUNDS; n++) {
        int at[4];
        float v[4][2];
        place_at(n, at), place_corners(at, v);
        float r[4] = {v[0][0], v[0][1], v[3][0], v[3][1]};
        const float *c = palette[n % 2];
        if (capture) {
            glUseProgram(capture);
            glUniform4fv(glGetUniformLocation(capture, "rect"), 1, r);
            glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, feedback);
            glBindBufferBase(GL_TRANSFORM_FEEDBACK_BUFFER, 0, b[0]);
            glEnable(GL_RASTERIZER_DISCARD);
            glBeginTransformFeedback(GL_POINTS);
            glDrawArrays(GL_POINTS, 0, 4);
            glEndTransformFeedback();
            glDisable(GL_RASTERIZER_DISCARD);
            glBindTransformFeedback(GL_TRANSFORM_FEEDBACK, 0);
        }
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        if (deep) glEnable(GL_DEPTH_TEST);
        glUseProgram(prog);
        glUniform4fv(glGetUniformLocation(prog, "color"), 1, c);
        glUniform4fv(glGetUniformLocation(prog, "rect"), 1, r);
        GLint place = glGetUniformLocation(prog, way == PLACE_ARRAY ? "corners" : way == PLACE_MATRIX ? "view" : "turn");
        if (way == PLACE_ARRAY) {
            float corners[4][4] = {{0}};
            for (int i = 0; i < 4; i++) memcpy(corners[i], v[i], sizeof v[i]);
            glUniform4fv(place, 4, corners[0]);
        }
        if (way == PLACE_MATRIX) {
            const float view[16] = {r[2] - r[0], 0, 0, 0, 0, r[3] - r[1], 0, 0, 0, 0, 1, 0, r[0], r[1], 0, 1};
            glUniformMatrix4fv(place, 1, 0, view);
        }
        if (way == PLACE_BLOCK) glBindBuffer(GL_UNIFORM_BUFFER, b[2]), glBufferSubData(GL_UNIFORM_BUFFER, 16, sizeof r, r);
        if (way == PLACE_TURNED) glUniform1f(place, 1.57079633f);
        if (way == PLACE_CHANGED) glBindBuffer(GL_ARRAY_BUFFER, b[0]), glBufferSubData(GL_ARRAY_BUFFER, 0, sizeof v, v);
        if (way == PLACE_CLIENT) glBindBuffer(GL_ARRAY_BUFFER, 0), glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, v);
        if (way == PLACE_INDEXED) glDrawElements(GL_TRIANGLES, 6, GL_UNSIGNED_SHORT, 0);
        else glDrawArrays(GL_TRIANGLE_STRIP, way == PLACE_RANGE || way == PLACE_PARTS ? 4 * n : 0, 4);
        put(&t, at[0], at[1], at[2], at[3], c);
        if (way == PLACE_PARTS) {
            int next[4];
            n++;
            place_at(n, next);
            glUniform4fv(glGetUniformLocation(prog, "color"), 1, palette[n % 2]);
            if (n < PLACE_ROUNDS) glDrawArrays(GL_TRIANGLE_STRIP, 4 * n, 4), put(&t, next[0], next[1], next[2], next[3], palette[n % 2]);
        }
        glDisable(GL_DEPTH_TEST);
        clear(&aside, palette[n % 4], -1);
    }
    no_error("passes with small rectangles");
    glBindVertexArray(0), glDisableVertexAttribArray(0);
    glDepthFunc(GL_LESS);
    check(&t, "after passes with small rectangles");
}

static void add_colors(void) {
    static const char *const types[] = {"float", "vec2", "vec3", "vec4"};
    for (int i = 0; i < 16; i++) add(own_colors, i, "owncolors-%d-%s%s", 3 + i % 2, types[i / 2 % 4], i / 8 ? "-blended" : "");
    for (int i = 0; i < 10; i++) add(kept_colors, i % 5 + 4 + i / 5 * 10, "keptcolors-%d%s", i % 5 + 4, i / 5 ? "-depth" : "");
    for (int i = 0; i < 2 * PLACE_MODES; i++) add(kept_places, i, "keptplace-%s%s", place_ways[i % PLACE_MODES].name, i < PLACE_MODES ? "" : "-depth");
}
