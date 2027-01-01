#version 450
// A table in a storage buffer, and more uniform buffers than a draw has constants for.
layout(std430, set = 0, binding = 2) readonly buffer Table { vec4 table[]; };
#define ONE(n) layout(std140, set = 1, binding = n) uniform Part##n { vec4 part##n[2]; };
ONE(0) ONE(1) ONE(2) ONE(3) ONE(4) ONE(5) ONE(6) ONE(7) ONE(8) ONE(9)
layout(location = 0) flat in uint color;
layout(location = 0) out vec4 o;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy) / 8;
    int half_ = at.x & 1;
    vec4 sum = part0[half_] + part1[1 - half_] + part2[0] + part3[1] + part4[half_] + part5[0] + part6[1] + part7[half_] + part8[1 - half_] + part9[at.y & 1];
    o = unpackUnorm4x8(color) * 0.5 + table[(at.y * 8 + at.x) % table.length()] * 0.25 + sum / 64.0;
}
