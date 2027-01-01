#version 450
layout(binding = 0) uniform sampler2D image;
layout(location = 0) in vec2 at;
layout(location = 0) out vec4 o;
void main() { o = texture(image, at); }
