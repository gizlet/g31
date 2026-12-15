#version 300 es
layout(location = 0) in vec2 position;
uniform vec2 scale;
out vec4 tint;
void main() {
    gl_Position = vec4(position * scale, 0.0, 1.0);
    tint = vec4(position * 0.5 + 0.5, 0.25, 1.0);
}
