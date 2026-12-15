#version 450
layout(location=0) in vec2 p;
layout(location=0) out vec3 tint;
void main() {
    gl_Position = vec4(p, 0.0, 1.0);
    tint = vec3(p * 0.5 + vec2(0.5), 0.375);
}
