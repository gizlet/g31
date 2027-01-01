#version 450
layout(binding = 0) uniform sampler2D depth;
layout(binding = 1) uniform usampler2D stencil;
layout(location = 0) out vec4 o;
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    o = vec4(texelFetch(depth, at, 0).r, float(texelFetch(stencil, at, 0).r) / 255.0, float(texture(stencil, gl_FragCoord.xy / 64.0).r) / 255.0, 1.0);
}
