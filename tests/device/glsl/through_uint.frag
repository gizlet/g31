#version 450
layout(binding = 0) uniform usampler2D image;
layout(location = 0) out uvec4 o;
void main() { o = texelFetch(image, ivec2(gl_FragCoord.xy), 0); }
