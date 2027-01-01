#version 450
// A rectangle from a buffer.
layout(set = 0, binding = 0) uniform Place {
    vec4 rect;
    vec4 color;
} place;
layout(location = 0) out vec4 v;

const vec2 corners[4] = vec2[4](vec2(0.0), vec2(1.0, 0.0), vec2(0.0, 1.0), vec2(1.0));

void main() {
    gl_Position = vec4(mix(place.rect.xy, place.rect.zw, corners[gl_VertexIndex]), 0.3, 1.0);
    v = place.color;
}
