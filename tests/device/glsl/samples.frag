#version 450
layout(binding = 0) uniform sampler2DMS image;
layout(location = 0) out vec4 o;
// Each sample in a column of its own, and below that a sum of all.
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    if (at.y < 32) {
        o = texelFetch(image, at, at.x / 16);
        return;
    }
    vec4 sum = vec4(0.0);
    for (int i = 0; i < textureSamples(image); i++) sum += texelFetch(image, at, i) * float(i + 1);
    o = sum / 10.0;
}
