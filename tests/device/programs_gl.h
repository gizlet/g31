// Programs that take turns while little else changes, a part of glcheck.c. A driver
// that remembers the last draw of each has to see what has changed since.
enum { TURN_UNIFORMS, TURN_BLEND, TURN_TEXTURES, TURN_BLOCKS, TURN_ARRAYS, TURN_LINKS, TURN_DELETED, TURN_TARGETS, TURN_STAGES, TURN_CHANGED, TURN_MANY, TURN_WAYS };
static const char *const turn_ways[] = {"uniforms", "blend", "textures", "blocks", "arrays", "links", "deleted", "targets", "stages", "changed-stages", "many"};

static const char TURN_VS[] =
    "#version 310 es\n"
    "layout(location = 0) in vec2 p;\n"
    "layout(location = 1) in vec4 tone;\n"
    "layout(location = 0) uniform vec4 rect;\n"
    "layout(location = 0) out vec4 v_tone;\n"
    "void main() { v_tone = tone; gl_Position = vec4(mix(rect.xy, rect.zw, p), 0.0, 1.0); }\n";
static const char TURN_FS[] =
    "#version 310 es\n"
    "precision highp float;\n"
    "layout(location = 0) in vec4 v_tone;\n"
    "layout(location = 1) uniform vec4 color;\n"
    "layout(location = 2, binding = 0) uniform sampler2D image;\n"
    "layout(location = 3, binding = 1) uniform sampler2D other;\n"
    "layout(std140, binding = 2) uniform Block { vec4 more; };\n"
    "layout(location = 0) out vec4 o;\n"
    "void main() { o = %s; }\n";
static const char *const turn_colors[] = {
    "color",
    "texelFetch(image, ivec2(0), 0) * color",
    "texelFetch(image, ivec2(0), 0) * color + texelFetch(other, ivec2(0), 0) * 0.5",
    "color * v_tone",
    "color.gbra + more",
};
enum { TURNS = sizeof turn_colors / sizeof *turn_colors, MANY_TURNS = 80, TURN_RGB565 = 4 };

static const char *turn_source(int k) {
    static char source[sizeof TURN_FS + 200], own[100];
    if (k >= TURNS) snprintf(own, sizeof own, "color * %d.0 / 128.0", k);
    snprintf(source, sizeof source, TURN_FS, k < TURNS ? turn_colors[k] : own);
    return source;
}

// What a program makes of its inputs.
static void turn_color(int k, const color c, const color images[2], const color tone, const color more, color out) {
    for (int i = 0; i < 4; i++) {
        static const int order[4] = {1, 2, 0, 3};
        switch (k) {
        case 0: out[i] = c[i]; break;
        case 1: out[i] = images[0][i] * c[i]; break;
        case 2: out[i] = images[0][i] * c[i] + images[1][i] * .5f; break;
        case 3: out[i] = c[i] * tone[i]; break;
        case 4: out[i] = c[order[i]] + more[i]; break;
        default: out[i] = c[i] * (float)k / 128; break;
        }
    }
}

static void turns_gl(int way) {
    static struct target targets[2];
    int stages = way == TURN_STAGES || way == TURN_CHANGED, count = way == TURN_MANY ? MANY_TURNS : TURNS, draws = way == TURN_MANY ? 300 : 192;
    for (int i = 1; i >= 0; i--) {
        if (!make(&targets[i], i ? TURN_RGB565 : RGBA8, 0)) return;
        clear(&targets[i], A, -1);
    }
    GLuint p[MANY_TURNS], fixed[2 * TURNS], changing, vertex[2], images[4], blocks[2], tones, arrays[2];
    color texels[4], tone = {1, 1, 1, 1}, more = {0, 0, 0, 0};
    // Objects.
    int kinds[MANY_TURNS];
    for (int k = 0; k < count; k++) {
        kinds[k] = way == TURN_MANY ? TURNS + k : k;
        const char *source = turn_source(kinds[k]);
        p[k] = stages ? stage_program(GL_FRAGMENT_SHADER, source) : program(TURN_VS, source);
    }
    for (int v = 0; v < 2 && stages; v++) vertex[v] = stage_program(GL_VERTEX_SHADER, TURN_VS);
    if (stages) {
        glGenProgramPipelines(2 * TURNS, fixed);
        for (int i = 0; i < 2 * TURNS; i++) {
            glUseProgramStages(fixed[i], GL_VERTEX_SHADER_BIT, vertex[i % 2]);
            glUseProgramStages(fixed[i], GL_FRAGMENT_SHADER_BIT, p[i / 2]);
        }
        glGenProgramPipelines(1, &changing);
    }
    glGenTextures(4, images);
    for (int i = 0; i < 4; i++) {
        unsigned char texel[4] = {(unsigned char)(50 * i + 100), (unsigned char)(250 - 60 * i), (unsigned char)(i % 2 * 120 + 60), 255};
        for (int j = 0; j < 4; j++) texels[i][j] = texel[j] / 255.f;
        glActiveTexture(GL_TEXTURE0 + i % 2);
        glBindTexture(GL_TEXTURE_2D, images[i]);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, 1, 1, 0, GL_RGBA, GL_UNSIGNED_BYTE, texel);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    }
    int bound[2] = {2, 3}; // the last ones that were bound to the units
    glGenBuffers(2, blocks);
    for (int i = 0; i < 2; i++) {
        float values[4] = {0, i * .25f, 0, 0};
        glBindBuffer(GL_UNIFORM_BUFFER, blocks[i]);
        glBufferData(GL_UNIFORM_BUFFER, sizeof values, values, GL_DYNAMIC_DRAW);
    }
    glBindBufferBase(GL_UNIFORM_BUFFER, 2, blocks[0]);
    glGenVertexArrays(2, arrays);
    glGenBuffers(1, &tones);
    static const float corners[8] = {0, 0, 1, 0, 0, 1, 1, 1};
    float four[4][4];
    for (int i = 0; i < 4; i++) memcpy(four[i], C, sizeof(color));
    for (int i = 0; i < 2; i++) { // the second one has an array for what is constant in the first one
        GLuint b;
        glBindVertexArray(arrays[i]);
        glGenBuffers(1, &b);
        glBindBuffer(GL_ARRAY_BUFFER, b);
        glBufferData(GL_ARRAY_BUFFER, sizeof corners, corners, GL_STATIC_DRAW);
        glVertexAttribPointer(0, 2, GL_FLOAT, 0, 0, 0);
        glEnableVertexAttribArray(0);
        if (i) {
            glBindBuffer(GL_ARRAY_BUFFER, tones);
            glBufferData(GL_ARRAY_BUFFER, sizeof four, four, GL_STATIC_DRAW);
            glVertexAttribPointer(1, 4, GL_FLOAT, 0, 0, 0);
            glEnableVertexAttribArray(1);
        }
    }
    glBindVertexArray(arrays[0]);
    glVertexAttrib4f(1, 1, 1, 1, 1);
    glUseProgram(0);
    no_error("setting up the programs");
    // Draws. No query may come in between: some drivers forget everything then.
    int blend = 0, mask = 1, array = 0, block = 0, target = 0;
    for (int i = 0; i < draws; i++) {
        int k = (i * 3 + i / 16) % count, cell = i % 64;
        switch (way) {
        case TURN_BLEND:
            if (i % 7 == 3) {
                blend = !blend;
                if (blend) glEnable(GL_BLEND);
                else glDisable(GL_BLEND);
                glBlendFunc(GL_ONE, GL_ONE);
            }
            if (i % 11 == 5) mask = !mask, glColorMask((GLboolean)mask, 1, 1, 1);
            break;
        case TURN_TEXTURES:
            if (i % 3 == 1) {
                int unit = i / 3 % 2;
                bound[unit] = bound[unit] ^ 2;
                glActiveTexture(GL_TEXTURE0 + unit);
                glBindTexture(GL_TEXTURE_2D, images[bound[unit]]);
            }
            if (i % 10 == 9) { // another texel in the same texture
                int unit = i / 10 % 2;
                unsigned char texel[4] = {(unsigned char)(i % 64 * 4), 200, 90, 255};
                glActiveTexture(GL_TEXTURE0 + unit);
                glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, texel);
                for (int j = 0; j < 4; j++) texels[bound[unit]][j] = texel[j] / 255.f;
            }
            break;
        case TURN_BLOCKS:
            if (i % 6 == 2) block = !block, glBindBufferBase(GL_UNIFORM_BUFFER, 2, blocks[block]);
            if (i % 16 == 15) {
                float values[4] = {(float)(i % 32) / 128, 0, 0, 0};
                glBindBuffer(GL_UNIFORM_BUFFER, blocks[0]);
                glBufferSubData(GL_UNIFORM_BUFFER, 0, sizeof values, values);
                more[0] = values[0];
            }
            break;
        case TURN_ARRAYS:
            if (i % 5 == 2) array = !array, glBindVertexArray(arrays[array]);
            if (i % 8 == 7) {
                for (int j = 0; j < 3; j++) tone[j] = (float)((i * (j + 1)) % 32) / 32;
                glVertexAttrib4fv(1, tone);
            }
            break;
        case TURN_LINKS:
        case TURN_DELETED:
            if (i % 24 == 13) { // the same name or a new one, with another shader
                int old = (k + 1) % TURNS;
                kinds[old] = (kinds[old] + 1) % TURNS;
                GLuint q = program(TURN_VS, turn_source(kinds[old]));
                if (way == TURN_DELETED) {
                    if (i % 48 == 13) glUseProgram(p[old]); // it goes once another one is in use
                    glDeleteProgram(p[old]);
                    p[old] = q;
                } else {
                    GLuint shaders[2];
                    glGetAttachedShaders(p[old], 2, 0, shaders);
                    const char *source = turn_source(kinds[old]);
                    GLint kind;
                    glGetShaderiv(shaders[1], GL_SHADER_TYPE, &kind);
                    GLuint fragment = shaders[kind == GL_FRAGMENT_SHADER];
                    glShaderSource(fragment, 1, &source, 0);
                    glCompileShader(fragment);
                    glUseProgram(p[old]);
                    glLinkProgram(p[old]);
                    glDeleteProgram(q);
                }
            }
            break;
        case TURN_TARGETS:
            if (i % 9 == 4) target = !target, glBindFramebuffer(GL_FRAMEBUFFER, targets[target].fbo);
            break;
        }
        color c = {(float)(cell + 64) / 128, (float)(64 - cell) / 64, (float)(cell * 7 % 64) / 64, 1};
        float x = (float)(cell % 8) / 4 - 1, y = (float)(cell / 8) / 4 - 1;
        if (stages) {
            int v = i / 3 % 2;
            glProgramUniform4f(vertex[v], 0, x, y, x + .25f, y + .25f);
            glProgramUniform4f(p[k], 1, c[0], c[1], c[2], c[3]);
            if (way == TURN_STAGES) glBindProgramPipeline(fixed[2 * k + v]);
            else {
                glBindProgramPipeline(changing);
                glUseProgramStages(changing, GL_VERTEX_SHADER_BIT, vertex[v]);
                glUseProgramStages(changing, GL_FRAGMENT_SHADER_BIT, p[k]);
            }
        } else {
            if (i % 3 == 0) glProgramUniform4f(p[k], 1, c[0], c[1], c[2], c[3]);
            glUseProgram(p[k]);
            if (i % 3) glUniform4fv(1, 1, c);
            glUniform4f(0, x, y, x + .25f, y + .25f);
        }
        glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
        struct target *t = &targets[target];
        color now[2];
        for (int j = 0; j < 2; j++) memcpy(now[j], texels[bound[j]], sizeof now[j]);
        const color added = {block ? 0 : more[0], block ? .25f : 0, 0, 0};
        color out;
        turn_color(kinds[k], c, now, array ? C : tone, added, out);
        const float *before = t->want[cell / 8 * 8][cell % 8 * 8];
        for (int j = 0; j < 4; j++) {
            out[j] = fminf(out[j], 1);
            if (blend) out[j] = fminf(out[j] + before[j], 1);
            if (j == 0 && !mask) out[j] = before[j];
        }
        put(t, cell % 8 * 8, cell / 8 * 8, cell % 8 * 8 + 8, cell / 8 * 8 + 8, out);
    }
    glDisable(GL_BLEND);
    glColorMask(1, 1, 1, 1);
    glBindVertexArray(0);
    glActiveTexture(GL_TEXTURE0);
    if (stages) glBindProgramPipeline(0);
    no_error("programs in turns");
    check(&targets[0], "programs in turns");
    if (way == TURN_TARGETS) check(&targets[1], "the other target");
}

static void add_programs(void) {
    for (int i = 0; i < TURN_WAYS; i++) add(turns_gl, i, "programs-%s", turn_ways[i]);
}
