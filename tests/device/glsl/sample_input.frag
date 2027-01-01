#version 450
// Each column of a cell shows one of the samples.
layout(input_attachment_index = 0, binding = 0) uniform subpassInputMS before;
layout(location = 0) out vec4 o;
void main() { o = subpassLoad(before, int(gl_FragCoord.x) >> 2 & 3); }
