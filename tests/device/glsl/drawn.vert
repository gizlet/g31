#version 310 es
layout(location = 0) in vec2 at;
layout(location = 1) in uint number;
layout(std140, binding = 0) uniform Tint { vec4 tint[4]; };
layout(location = 0) flat out vec4 c;
void main() { gl_Position = vec4(at, 0.0, 1.0); c = tint[number]; }
