#version 300 es
precision highp float;
in float haze;
in vec3 tint;
uniform vec4 sky;
out vec4 result;
void main() { result=vec4(mix(tint,sky.rgb,haze),1.0); }
