#version 300 es
precision highp float;
in vec4 tint;
uniform vec4 gain;
layout(location = 0) out vec4 color;
void main() {
    color = tint.bgra * gain;
}
