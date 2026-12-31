#version 450
// The color of the draw through the masks of a buffer and of a texture.
layout(push_constant) uniform Push { layout(offset = 36) float more; };
layout(set = 0, binding = 0) uniform Tint { vec4 tint; };
layout(set = 1, binding = 0) uniform sampler2D image;
layout(location = 0) in vec4 shade;
layout(location = 0) out vec4 color;
void main() { color = shade * tint * texture(image, vec2(0.5)) + vec4(more, 0, 0, 0); }
