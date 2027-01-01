#version 450
#extension GL_EXT_samplerless_texture_functions : require
// Descriptors in arrays, a few rows for each way to use them.
layout(location = 0) out vec4 color;
layout(set = 0, binding = 0) uniform sampler2D both[3];
layout(set = 0, binding = 4) uniform texture2D pictures[2];
layout(set = 0, binding = 2) uniform sampler ways[2];
layout(set = 1, binding = 5) uniform Block { vec4 add; vec4 scale[2]; } blocks[4];
layout(constant_id = 0) const int LAST = 1;
vec4 of(sampler2D s, vec2 at) { return textureLod(s, at, 0.0); }
void main() {
    vec2 at = gl_FragCoord.xy / vec2(textureSize(both[0], 0));
    vec2 between = at + 0.5 / vec2(textureSize(both[0], 0));
    vec4 c;
    switch (int(gl_FragCoord.y) / 8) {
    case 0: c = of(both[0], at); break;
    case 1: c = of(both[LAST + 1], at); break;
    case 2: c = textureLod(sampler2D(pictures[LAST], ways[0]), at, 0.0); break;
    case 3: c = textureLod(sampler2D(pictures[0], ways[1]), between, 0.0); break;
    case 4: c = blocks[LAST].add + blocks[2].scale[int(gl_FragCoord.x) & 1]; break;
    case 5: c = blocks[3].add * blocks[0].scale[1]; break;
    case 6: c = texelFetch(pictures[1], ivec2(gl_FragCoord.yx), 0); break;
    default: c = texelFetch(both[1], ivec2(gl_FragCoord.xy), 0); break;
    }
    color = c;
}
