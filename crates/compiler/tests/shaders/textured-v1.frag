#version 100
precision highp float;
uniform sampler2D texture0;
uniform vec4 colDiffuse;
varying vec2 uv;
void main() {
    gl_FragColor = texture2D(texture0, uv) * colDiffuse;
}
