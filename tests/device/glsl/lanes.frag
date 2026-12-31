#version 310 es
// Elements, columns and components of uniform blocks that are known at run time.
precision highp float;
precision highp int;
layout(std140, binding = 0) uniform Block { vec4 w[4]; layout(row_major) mat4 r; mat3 c; ivec4 n[2]; layout(row_major) mat2x3 s[3]; };
layout(push_constant) uniform Push { float few[8]; ivec2 pairs[3]; };
layout(location = 0) out vec4 o;
void main() {
    int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    o = vec4(w[x >> 2 & 3][x & 3] + r[y & 3][x & 3], c[x % 3][y % 3] + float(n[y & 1][x & 3]),
             few[x + y & 7] + s[x % 3][y & 1][(x >> 3) % 3], pairs[y % 3][x & 1]) / 255.0;
}
