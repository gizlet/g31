#version 300 es
layout(location=0) in vec2 position;
layout(location=1) in vec2 vertexTexCoord;
out vec2 uv;
void main() {
    uv = vertexTexCoord;
    gl_Position = vec4(position, -1.0, 1.0);
}
