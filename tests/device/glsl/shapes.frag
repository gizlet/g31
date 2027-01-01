#version 450
// Images of each shape, in bands of twelve rows.
layout(binding = 0) uniform sampler1D line;
layout(binding = 1) uniform sampler1DArray lines;
layout(binding = 2) uniform sampler2DArray sheets;
layout(binding = 3) uniform samplerCube cube;
layout(binding = 4) uniform sampler3D volume;
layout(location = 0) out vec4 o;
void main() {
    ivec2 p = ivec2(gl_FragCoord.xy);
    int y = p.y % 12, part = p.x / 16, x = p.x % 16, level = part % 3;
    switch (p.y / 12) {
    case 0: o = texelFetch(line, p.x >> y / 4, y / 4); break;
    case 1: o = texelFetch(lines, ivec2(p.x >> y / 6, y % 6), y / 6); break;
    case 2: o = texelFetch(sheets, ivec3(x >> part % 2, y >> part % 2, part), part % 2); break;
    case 3: {
        int side = p.x / 10;
        level = side % 2;
        ivec2 at = ivec2(p.x % 10, y) >> level;
        vec2 t = (vec2(at) + 0.5) / float(8 >> level) - 1.0;
        vec3 to[6] = vec3[](vec3(1.0, -t.y, -t.x), vec3(-1.0, -t.y, t.x), vec3(t.x, 1.0, t.y),
                            vec3(t.x, -1.0, -t.y), vec3(t.x, -t.y, 1.0), vec3(-t.x, -t.y, -1.0));
        o = side < 6 ? textureLod(cube, to[side], float(level)) : vec4(0.0, 0.0, 0.0, 1.0);
        break;
    }
    case 4: o = texelFetch(volume, ivec3(x, y, 2 * part + 1) >> level, level); break;
    default: o = vec4(0.0, 0.0, 0.0, 1.0);
    }
}
