// Vertices at places that are no multiples of the size of their numbers, a part of glcheck.c.
enum { UN_FLOATS, UN_SHORTS, UN_PACKED, UN_WORDS, UN_TYPES };
static const char *const unaligned_types[] = {"floats", "shorts", "packed", "integers"};
static const char *const unaligned_ways[] = {"client", "buffer", "client-elements", "buffer-elements"};

static void unaligned(int arg) {
    int type = arg % UN_TYPES, way = arg / UN_TYPES, client = !(way & 1), indexed = way >> 1;
    enum { STEP = 17, SQUARES = 32, POINTS = SQUARES * 6 };
    static unsigned char data[STEP * POINTS + 16];
    static uint16_t order[POINTS];
    static struct target t;
    if (!make(&t, RGBA8, 0)) return;
    clear(&t, A, -1);
    unsigned char *at = data + 1;
    for (int i = 0; i < POINTS; i++) {
        static const int corners[6][2] = {{0, 0}, {1, 0}, {0, 1}, {0, 1}, {1, 0}, {1, 1}};
        int square = i / 6, row = square / 4, column = 2 * (square % 4) + (row & 1);
        float x = (float)(column + corners[i % 6][0]) / 4 - 1, y = (float)(row + corners[i % 6][1]) / 4 - 1;
        const float floats[4] = {x, y, 0, 1};
        const int16_t shorts[4] = {(int16_t)lroundf(x * 32767), (int16_t)lroundf(y * 32767), 0, 32767};
        const int32_t words[4] = {(int32_t)lroundf(x * 4), (int32_t)lroundf(y * 4), 0, 4};
        uint32_t packed = ((uint32_t)lroundf(x * 511) & 1023) | ((uint32_t)lroundf(y * 511) & 1023) << 10 | 1u << 30;
        const void *from[] = {floats, shorts, &packed, words};
        static const size_t sizes[] = {16, 8, 4, 16};
        memcpy(at + STEP * i, from[type], sizes[type]);
        order[i] = (uint16_t)(POINTS - 1 - i);
    }
    GLuint p = program(type == UN_WORDS ? "#version 300 es\nlayout(location = 0) in ivec4 p;\nvoid main() { gl_Position = vec4(p) / 4.0; }\n"
                                        : "#version 300 es\nlayout(location = 0) in vec4 p;\nvoid main() { gl_Position = p; }\n",
                       "#version 300 es\nprecision mediump float;\nout vec4 o;\nvoid main() { o = vec4(1.0, 0.0, 0.0, 1.0); }\n");
    glUseProgram(p);
    glBindVertexArray(0);
    GLuint vao, b[2];
    glGenBuffers(2, b);
    if (!client) {
        glGenVertexArrays(1, &vao);
        glBindVertexArray(vao);
        glBindBuffer(GL_ARRAY_BUFFER, b[0]);
        glBufferData(GL_ARRAY_BUFFER, sizeof data, data, GL_STATIC_DRAW);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, b[1]);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof order, order, GL_STATIC_DRAW);
    } else {
        glBindBuffer(GL_ARRAY_BUFFER, 0);
        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0);
    }
    static const GLenum types[] = {GL_FLOAT, GL_SHORT, GL_INT_2_10_10_10_REV, GL_INT};
    const void *from = client ? (const void *)at : (const void *)1;
    if (type == UN_WORDS) glVertexAttribIPointer(0, 4, GL_INT, STEP, from);
    else glVertexAttribPointer(0, 4, types[type], GL_TRUE, STEP, from);
    glEnableVertexAttribArray(0);
    for (int round = 0; round < 3; round++) { // the driver learns from draws that come again
        if (indexed) glDrawElements(GL_TRIANGLES, POINTS, GL_UNSIGNED_SHORT, client ? order : 0);
        else glDrawArrays(GL_TRIANGLES, 0, POINTS);
    }
    glDisableVertexAttribArray(0);
    no_error("vertices with seventeen bytes");
    for (int i = 0; i < SQUARES; i++) {
        int row = i / 4, column = 2 * (i % 4) + (row & 1);
        const color red = {1, 0, 0, 1};
        put(&t, column * 8, row * 8, column * 8 + 8, row * 8 + 8, red);
    }
    check(&t, "squares");
}

static void add_vertices(void) {
    for (int i = 0; i < 4 * UN_TYPES; i++) add(unaligned, i, "unaligned-%s-%s", unaligned_types[i % UN_TYPES], unaligned_ways[i / UN_TYPES]);
}
