#version 330 core
layout(location=0) in vec2 pos;
uniform vec2 shift;
void main() {
    vec2 xy = pos + shift;
    gl_Position = vec4(xy, 0.0, 1.0);
}
