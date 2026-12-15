#version 450
layout(location = 0) in vec2 point;
layout(location = 0) out vec4 tint;
void main() {
    gl_Position = vec4(point, 0.0, 1.0);
    tint = vec4(point * 0.5 + vec2(0.5), 0.25, 1.0);
}
