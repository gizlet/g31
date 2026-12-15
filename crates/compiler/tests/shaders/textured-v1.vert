#version 100
attribute vec2 position;
attribute vec2 texCoord;
uniform mat4 mvp;
varying vec2 uv;
void main() {
    uv = texCoord;
    gl_Position = mvp * vec4(position, 0.0, 1.0);
}
