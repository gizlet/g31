#version 300 es
precision highp float;
in vec2 uv;
uniform highp sampler2D source;
layout(location=0) out vec4 color;
void main() {
    color = texture(source, uv);
}
