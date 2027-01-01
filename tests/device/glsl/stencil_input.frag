#version 450
layout(input_attachment_index = 1, binding = 0) uniform subpassInput depth;
layout(input_attachment_index = 1, binding = 1) uniform usubpassInput stencil;
layout(location = 0) out vec4 o;
void main() { o = vec4(subpassLoad(depth).r, float(subpassLoad(stencil).r) / 255.0, 0.0, 1.0); }
