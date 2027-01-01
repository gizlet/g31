#version 450
// A rectangle from push constants.
layout(push_constant) uniform Place {
    vec4 rect;
    vec4 color;
} place;
layout(location = 0) out vec4 v;

void main() {
    vec2 corner = vec2(gl_VertexIndex & 1, gl_VertexIndex >> 1);
    gl_Position = vec4(mix(place.rect.xy, place.rect.zw, corner), 0.3, 1.0);
    v = place.color;
}
