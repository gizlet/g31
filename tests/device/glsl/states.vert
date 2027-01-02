#version 450
// A rectangle as large as the viewport, with a color from a buffer and one from push constants.
layout(location = 0) in vec3 place;
layout(location = 1) in vec4 color;
layout(push_constant) uniform Push { vec4 more; float deep; };
layout(location = 0) out vec4 shade;
void main() {
    gl_Position = vec4(place.xy, place.z + deep, 1.0);
    shade = color + more;
}
