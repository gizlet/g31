#version 450
// The lowest byte of each number.
layout(binding = 0) uniform isampler2D image;
layout(location = 0) out vec4 o;
void main() { o = vec4(texelFetch(image, ivec2(gl_FragCoord.xy), 0) & 255) / 255.0; }
