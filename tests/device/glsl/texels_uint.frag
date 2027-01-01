#version 450
layout(binding = 0) uniform usampler2D image;
layout(location = 0) out vec4 o;
void main() { o = vec4(texelFetch(image, ivec2(gl_FragCoord.xy), 0) & 255u) / 255.0; }
