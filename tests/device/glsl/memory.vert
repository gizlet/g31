#version 450
#extension GL_GOOGLE_include_directive : require
#include "memory.inc"
// A triangle around everything, whose corners are in an array.
layout(location = 0) flat out int of_vertex;
void main() {
    int n = gl_VertexIndex;
    vec2 places[30];
    for (int i = 0; i < 30; i++) places[i] = vec2(9.0);
    places[(n + 43) % 30] = vec2(n == 1 ? 3.0 : -1.0, n == 2 ? 3.0 : -1.0);
    gl_Position = vec4(places[n + 13], 0.5, 1.0);
    of_vertex = shuffled(n + 7);
}
