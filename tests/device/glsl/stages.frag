#version 450
layout(location = 0) in Colors {
    vec3 rgb;
    flat int number;
    mat3x2 wide;
    vec4 list[2];
} both;
struct Pair { vec2 a; float b[2]; };
layout(location = 7) in Pair pair;
layout(location = 10) in float x;
layout(location = 10, component = 1) in vec2 yz;
layout(location = 11) in vec2 grid[2][2];
layout(location = 0, component = 0) out vec2 red_green;
layout(location = 0, component = 2) out float blue;
layout(location = 0, component = 3) out float alpha;

// The picture has sixteen cells, each with a part of what the vertex shader gives.
void main() {
    int cell = int(gl_FragCoord.x) / 16 + int(gl_FragCoord.y) / 16 * 4;
    vec4 c = vec4(1.0, 0.0, 1.0, 1.0);
    Pair all = pair;
    switch (cell) {
    case 0: c.rgb = both.rgb; break;
    case 1: c.rgb = vec3(float(both.number) / 255.0); break;
    case 2: c.rg = both.wide[0]; break;
    case 3: c.rg = both.wide[1]; break;
    case 4: c.rg = both.wide[2]; break;
    case 5: c.rgb = both.list[0].xyz; break;
    case 6: c = both.list[1]; break;
    case 7: c.rg = all.a * 0.5; break;
    case 8: c.rgb = vec3(all.b[0], all.b[1], 0.0); break;
    case 9: c.rgb = vec3(x, yz); break;
    case 10: c.rg = grid[0][0]; break;
    case 11: c.rg = grid[0][1]; break;
    case 12: c.rg = grid[1][0]; break;
    case 13: c.rg = grid[1][1]; break;
    case 14: c.rgb = both.wide * vec3(0.5, 0.25, 0.125) * mat3x2(1.0); break;
    case 15: c.rgb = vec3(outerProduct(both.wide[0], both.list[1].zw)[1], 0.0); break;
    }
    red_green = c.rg;
    blue = c.b;
    alpha = c.a;
}
