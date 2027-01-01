#version 450
// The push constants of both stages, and a buffer with an offset of the draw.
layout(push_constant) uniform Push { vec4 color; vec2 shift; };
layout(location = 0) in vec2 position;
layout(location = 0) out vec4 shown;
void main() {
    gl_Position = vec4(position + shift, 0, 1);
    shown = color;
}
