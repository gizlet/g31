#version 450
// A rectangle whose place, color and depth are push constants.
layout(push_constant) uniform Push { vec4 rect; vec4 color; float z; };
layout(location = 0) in vec2 corner;
layout(location = 0) out vec4 shade;
void main() {
    gl_Position = vec4(mix(rect.xy, rect.zw, corner), z, 1);
    shade = color;
}
