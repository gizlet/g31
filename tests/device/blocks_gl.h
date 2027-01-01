// Compressed textures whose last row of blocks ends with a page of memory, a part of
// glcheck.c. Lookups take four rows of texels at once and so can read behind blocks
// with five, six or ten rows, where nothing may be mapped.
static const struct { GLenum format; int w, h, columns, rows; } tall_blocks[] = {
    {0x93b2, 5, 5, 44, 17}, {0x93b3, 6, 5, 44, 17}, {0x93b4, 6, 6, 44, 17}, {0x93b5, 8, 5, 44, 17}, {0x93b6, 8, 6, 44, 17},
    {0x93b8, 10, 5, 36, 35}, {0x93b9, 10, 6, 36, 35}, {0x93bb, 10, 10, 36, 35}, {0x93bc, 12, 10, 36, 35},
};
enum { TALL_BLOCKS = sizeof tall_blocks / sizeof *tall_blocks };

static void block_end(int arg) {
    int kind = arg % TALL_BLOCKS, layers = arg < TALL_BLOCKS ? 0 : 2;
    int w = tall_blocks[kind].w * tall_blocks[kind].columns, h = tall_blocks[kind].h * tall_blocks[kind].rows;
    GLenum target = layers ? GL_TEXTURE_2D_ARRAY : GL_TEXTURE_2D, format = tall_blocks[kind].format;
    int count = tall_blocks[kind].columns * tall_blocks[kind].rows * (layers ? layers : 1);
    unsigned char *data = malloc((size_t)(16 * count));
    // One color for each row of blocks: ff, then 0 or ff.
    for (int i = 0; i < count; i++) {
        memcpy(data + 16 * i, "\xfc\xfd\xff\xff\xff\xff\xff\xff\xff\xff\0\0\0\0\xff\xff", 16);
        if (i / tall_blocks[kind].columns & 1) memset(data + 16 * i + 10, 255, 2);
    }
    char fs[400];
    snprintf(fs, sizeof fs, "#version 300 es\nprecision highp float;\nuniform highp %s t;\nin vec2 at;\nout vec4 o;\nvoid main() { o = texture(t, %s); }\n",
             layers ? "sampler2DArray" : "sampler2D", layers ? "vec3(at, 1.0)" : "at");
    // The last 64 by 64 texels.
    GLuint p = program("#version 300 es\nlayout(location = 0) in vec2 p;\nuniform vec4 rect;\nuniform float z;\nuniform vec2 near;\nout vec2 at;\n"
                       "void main() { at = 1.0 - near + p * near; gl_Position = vec4(mix(rect.xy, rect.zw, p), z, 1.0); }\n", fs);
    static struct target t;
    if (!make(&t, RGBA8, 0)) { free(data); return; }
    glViewport(0, 0, W, H);
    glUseProgram(p);
    glUniform2f(glGetUniformLocation(p, "near"), (float)W / (float)w, (float)H / (float)h);
    // The buffers of earlier rounds are there again, so that the last texture has nothing behind it.
    for (int round = 0; round < 6; round++) {
        int high = round < 5 ? tall_blocks[kind].h * 8 : h, rows = high / tall_blocks[kind].h;
        GLuint name;
        glGenTextures(1, &name);
        glBindTexture(target, name);
        glTexParameteri(target, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
        glTexParameteri(target, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(target, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        int bytes = 16 * tall_blocks[kind].columns * rows;
        if (layers) glCompressedTexImage3D(target, 0, format, w, high, layers, 0, bytes * layers, data);
        else glCompressedTexImage2D(target, 0, format, w, high, 0, bytes, data);
        no_error("compressed texels");
        draw_rect(p, 0, 0, W, H, 0);
        glFinish();
    }
    for (int y = 0; y < H; y++) {
        int row = (h - H + y) / tall_blocks[kind].h + (layers ? tall_blocks[kind].rows : 0);
        const color c = {1, (float)(row & 1), 0, 1};
        put(&t, 0, y, W, y + 1, c);
    }
    check(&t, "the last rows");
    free(data);
}

static void add_blocks(void) {
    for (int i = 0; i < 2 * TALL_BLOCKS; i++)
        add(block_end, i, "blocks-end-%dx%d%s", tall_blocks[i % TALL_BLOCKS].w, tall_blocks[i % TALL_BLOCKS].h, i < TALL_BLOCKS ? "" : "-array");
}
