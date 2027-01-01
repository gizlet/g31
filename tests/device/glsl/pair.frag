#version 450
// Floats and whole numbers in one pass.
layout(binding = 0) uniform sampler2D image;
layout(location = 0) out vec4 floats;
layout(location = 1) out uvec4 numbers;
void main() {
    uvec2 at = uvec2(gl_FragCoord.xy);
    floats = texelFetch(image, ivec2(at), 0) * 2.0 - 1.0;
    numbers = uvec4(at * 4u, 200u, 255u) + 0xabcd00u;
}
