#version 450
layout(binding = 0) uniform sampler2D image;
layout(location = 0) out vec4 o;
void main() { o = texelFetch(image, ivec2(gl_FragCoord.xy), 0); }
