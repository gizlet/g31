#version 450
// Places and colors come from storage buffers.
layout(std430, set = 0, binding = 0) readonly buffer Places { vec4 places[]; };
layout(std430, set = 0, binding = 1) readonly buffer Colors { uint first; uint colors[]; };
layout(location = 0) flat out uint color;
void main() {
    gl_Position = places[gl_VertexIndex];
    color = colors[(first + uint(gl_VertexIndex) / 6u) % uint(colors.length())];
}
