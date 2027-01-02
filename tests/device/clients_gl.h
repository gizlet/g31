// Draws whose few vertices lie in the memory of the program, one after the other and with all sorts
// of changes between them. A part of glcheck.c.
enum { CL_ROUNDS = 4, CL_DRAWS = 160, CL_MOST = 480, CL_BEFORE = 24 };
enum { CL_SHORTS, CL_FLOATS, CL_APART, CL_GAP, CL_BEHIND, CL_MIXED, CL_LAYOUTS };
static const char *const client_layouts[] = {"shorts", "floats", "apart", "gap", "behind", "mixed"};
enum { CL_ALIKE, CL_CHANGES, CL_WAYS };
static const char *const client_ways[] = {"alike", "changes"};

static uint32_t client_seed;
static int client_random(int n) {
    client_seed = client_seed * 1664525u + 1013904223u;
    return (int)((client_seed >> 16) * (uint32_t)n >> 16);
}

struct client_vertex { int x, y; unsigned char c[4]; };
// Vertices from `first` on, in one of the ways in which programs lay them out.
static void client_arrays(int layout, const struct client_vertex *v, int n, int first, unsigned char *at) {
    static const int strides[] = {8, 24, 0, 20, 12}, colors[] = {4, 8, 8 * (CL_MOST + CL_BEFORE), 8, 0}, places[] = {0, 0, 0, 0, 4};
    int step = strides[layout], shorts = layout == CL_SHORTS, whole = layout == CL_FLOATS;
    for (int i = 0; i < n; i++) {
        unsigned char *p = at + places[layout] + (first + i) * (step ? step : 8), *c = at + colors[layout] + (first + i) * (step ? step : 4);
        const float floats[2] = {(float)v[i].x, (float)v[i].y}, tint[4] = {v[i].c[0] / 255.f, v[i].c[1] / 255.f, v[i].c[2] / 255.f, v[i].c[3] / 255.f};
        const int16_t words[2] = {(int16_t)v[i].x, (int16_t)v[i].y};
        if (shorts) memcpy(p, words, sizeof words);
        else memcpy(p, floats, sizeof floats);
        if (whole) memcpy(c, tint, sizeof tint);
        else memcpy(c, v[i].c, 4);
    }
    glVertexAttribPointer(0, 2, shorts ? GL_SHORT : GL_FLOAT, GL_FALSE, step, at + places[layout]);
    glVertexAttribPointer(1, 4, whole ? GL_FLOAT : GL_UNSIGNED_BYTE, whole ? GL_FALSE : GL_TRUE, step, at + colors[layout]);
}

static void clients(int arg) {
    int layouts = arg % CL_LAYOUTS, changes = arg / CL_LAYOUTS == CL_CHANGES;
    static unsigned char memory[24 * (CL_MOST + CL_BEFORE) + 64];
    static struct client_vertex v[CL_MOST];
    static struct target t;
    // Each triangle has the color of its last vertex.
    GLuint programs[3];
    for (int i = 0; i < 3; i++) {
        char vs[500];
        snprintf(vs, sizeof vs, "#version 300 es\nlayout(location = 0) in vec2 p;\nlayout(location = 1) in vec4 c;\nuniform vec2 by;\nflat out vec4 tint;\n"
                 "void main() { tint = c; %sgl_Position = vec4((p + by) / 32.0 - 1.0, 0.0, 1.0); }\n", i == 1 ? "gl_PointSize = 2.0; " : "");
        programs[i] = program(vs, i == 2 ? "#version 300 es\nprecision highp float;\nflat in vec4 tint;\nuniform float level;\nuniform sampler2D t;\nout vec4 o;\nvoid main() { o = tint * level * texture(t, vec2(0.5)); }\n"
                                         : "#version 300 es\nprecision highp float;\nflat in vec4 tint;\nuniform float level;\nout vec4 o;\nvoid main() { o = tint * level; }\n");
    }
    GLint by[3], level[3];
    for (int i = 0; i < 3; i++) by[i] = glGetUniformLocation(programs[i], "by"), level[i] = glGetUniformLocation(programs[i], "level");
    GLuint tex[2];
    static const unsigned char texels[2][4] = {{255, 255, 255, 255}, {51, 255, 102, 255}};
    glGenTextures(2, tex);
    for (int i = 0; i < 2; i++) {
        glBindTexture(GL_TEXTURE_2D, tex[i]);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, 1, 1);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texels[i]);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    }
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, D, -1);
    glBlendFunc(GL_ONE, GL_ONE);
    client_seed = (uint32_t)arg * 77 + 5;
    int added = 0, used = 0, shown = 0, layout = layouts % (CL_LAYOUTS - 1);
    float shift[3][2] = {{0}}, levels[3] = {1, 1, 1};
    for (int round = 0; round < CL_ROUNDS; round++) { // the later ones keep the picture
        glBindFramebuffer(GL_FRAMEBUFFER, t.fbo);
        glViewport(0, 0, W, H);
        glBindVertexArray(0);
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
        glEnableVertexAttribArray(0);
        glEnableVertexAttribArray(1);
        glBindTexture(GL_TEXTURE_2D, tex[shown]);
        for (int i = 0; i < 3; i++) {
            glUseProgram(programs[i]);
            glUniform1f(level[i], levels[i]);
        }
        glUseProgram(programs[used]);
        for (int d = 0; d < CL_DRAWS; d++) {
            if (layouts == CL_MIXED && !client_random(3)) layout = client_random(CL_LAYOUTS - 1);
            int change = changes ? client_random(16) : 99;
            if (change == 0) { // a part of the picture is new
                int x = client_random(W - 8), y = client_random(H - 8);
                static const color plain = {.2f, .4f, .6f, 1};
                glEnable(GL_SCISSOR_TEST);
                glScissor(x, y, 8, 8);
                glClearColor(plain[0], plain[1], plain[2], plain[3]);
                glClear(GL_COLOR_BUFFER_BIT);
                glDisable(GL_SCISSOR_TEST);
                put(&t, x, y, x + 8, y + 8, plain);
            } else if (change == 1) {
                added = !added;
                if (added) glEnable(GL_BLEND);
                else glDisable(GL_BLEND);
            } else if (change == 2) {
                glUniform2f(by[used], shift[used][0] = (float)client_random(5), shift[used][1] = (float)client_random(5));
            } else if (change == 3) {
                glUniform1f(level[used], levels[used] = (float)(1 + client_random(5)) / 5);
            } else if (change == 4) {
                glUseProgram(programs[used = client_random(3)]);
            } else if (change == 5) {
                glBindTexture(GL_TEXTURE_2D, tex[shown = !shown]);
            } else if (change == 6) {
                glFlush();
            }
            int points = used == 1 && client_random(2), mode = points ? 0 : 1 + client_random(6);
            int parts = mode == 3 ? 1 + client_random(4) : 1, n = 0, count = 0;
            int across = points ? 2 + 2 * client_random(15) : parts * (2 + client_random(12 / parts)), down = points ? 2 : 2 + client_random(mode == 5 ? 38 : 12);
            int x0 = client_random(W - across - 4), y0 = client_random(H - down - 4), first = client_random(CL_BEFORE);
            // The color of what the triangles of vertex `n` cover.
            unsigned char tints[8][4];
            for (int i = 0; i < 8; i++)
                for (int k = 0; k < 4; k++) tints[i][k] = (unsigned char)(client_random(256) >> added);
            unsigned char order[6 * 4];
            static const int wide[] = {1, 2, 4};
            static const GLenum kinds[] = {GL_UNSIGNED_BYTE, GL_UNSIGNED_SHORT, GL_UNSIGNED_INT};
            int width = client_random(3);
            GLenum what = GL_TRIANGLES;
#define V(X, Y, C) v[n++] = (struct client_vertex){x0 + (X), y0 + (Y), {tints[C][0], tints[C][1], tints[C][2], tints[C][3]}}
            if (mode == 0) { // points in a row
                what = GL_POINTS;
                for (int i = 1; i < across; i += 2) V(i, 1, 0);
            } else if (mode == 1) { // the first two corners of a triangle have another color
                V(0, 0, 1), V(across, 0, 2), V(0, down, 0), V(0, down, 3), V(across, 0, 4), V(across, down, 0);
            } else if (mode == 2) {
                what = GL_TRIANGLE_FAN;
                V(0, 0, 1), V(across, 0, 2), V(across, down, 0), V(0, down, 0);
            } else if (mode == 3) { // columns with a color each
                what = GL_TRIANGLE_STRIP;
                for (int i = 0; i <= parts; i++)
                    for (int k = 0; k < 2; k++) V(across / parts * i, k * down, i ? i - 1 : 7);
            } else if (mode == 4) { // the corners in some order, with the color at the last one of each triangle
                int turn = client_random(4);
                static const int corners[4][2] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
                for (int i = 0; i < 4; i++) V(corners[(i + turn) & 3][0] * across, corners[(i + turn) & 3][1] * down, i > 1 ? 0 : i + 1);
                static const int list[6] = {0, 1, 2, 0, 2, 3};
                for (int i = 0; i < 6; i++) {
                    uint32_t at = (uint32_t)(first + list[i]);
                    memcpy(order + i * wide[width], &at, (size_t)wide[width]);
                }
                count = 6;
            } else if (mode == 5) { // many triangles
                for (int i = 0; i < down; i++) V(0, i, 1), V(across, i, 1), V(0, i + 1, 0), V(0, i + 1, 1), V(across, i, 1), V(across, i + 1, 0);
            } else { // a strip with indices
                what = GL_TRIANGLE_STRIP;
                V(0, 0, 1), V(across, 0, 2), V(0, down, 0), V(across, down, 0);
                for (int i = 0; i < 4; i++) {
                    uint32_t at = (uint32_t)(first + i);
                    memcpy(order + i * wide[width], &at, (size_t)wide[width]);
                }
                count = 4;
            }
#undef V
            client_arrays(layout, v, n, first, memory + 4 * client_random(8));
            if (count) glDrawElements(what, count, kinds[width], order);
            else glDrawArrays(what, first, n);
            // The draw has taken what it needs.
            memset(memory, 0x55, sizeof memory);
            memset(order, 0xff, sizeof order);
            for (int i = 0; i < parts; i++) {
                int left = x0 + (int)shift[used][0] + across / parts * i, bottom = y0 + (int)shift[used][1];
                for (int y = bottom; y < bottom + down; y++)
                    for (int x = left; x < left + across / parts; x++)
                        for (int k = 0; k < 4; k++) {
                            float c = tints[i][k] / 255.f * levels[used] * (used == 2 ? texels[shown][k] / 255.f : 1);
                            float sum = added ? t.want[y][x][k] + c : c;
                            t.want[y][x][k] = sum > 1 ? 1 : roundf(sum * 255) / 255;
                        }
            }
        }
        no_error("drawing");
        check_blended(&t, changes, round ? "in a later round" : "in the first round");
    }
    glDisable(GL_BLEND);
    glDisableVertexAttribArray(0);
    glDisableVertexAttribArray(1);
}

static void add_clients(void) {
    for (int i = 0; i < CL_LAYOUTS * CL_WAYS; i++) add(clients, i, "clients-%s-%s", client_layouts[i % CL_LAYOUTS], client_ways[i / CL_LAYOUTS]);
}
