#version 450
#extension GL_GOOGLE_include_directive : require
#include "memory.inc"
layout(location = 0) flat in int of_vertex;
layout(location = 0) out vec4 color;
void main() {
    int n = int(gl_FragCoord.x) + 64 * int(gl_FragCoord.y), sum = (shuffled(n) ^ carried(n)) + of_vertex;
    color = vec4(sum & 255, sum >> 8 & 255, sum >> 16, 255) / 255.0;
}
