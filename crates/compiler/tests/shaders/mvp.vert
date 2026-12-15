#version 300 es
layout(location=0) in vec2 position;
uniform mat4 mvp;
out vec4 tint;
void main() {
    gl_Position = mvp * vec4(position, 0.0, 1.0);
    tint = vec4(position * 0.5 + 0.5, 0.25, 1.0);
}
