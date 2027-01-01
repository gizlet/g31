#version 450
// A picture by coordinates that count its texels, or that go beyond its edges.
layout(binding = 0) uniform sampler2D image;
layout(push_constant) uniform Push { vec4 rect; vec4 color; vec4 z; } push;
layout(location = 0) in vec2 at;
layout(location = 0) out vec4 o;
void main() { o = textureLod(image, at * push.color.xy + push.color.zw, 0.0); }
