#version 450
layout(input_attachment_index = 0, binding = 0) uniform subpassInput before;
layout(push_constant) uniform Push { vec4 rect; vec4 color; vec4 z; } push;
layout(location = 0) out vec4 o;
void main() { o = subpassLoad(before) + push.color; }
