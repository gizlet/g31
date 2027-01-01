#version 450
layout(binding = 0) uniform isampler2D image;
layout(location = 0) out ivec4 o;
void main() { o = texelFetch(image, ivec2(gl_FragCoord.xy), 0); }
