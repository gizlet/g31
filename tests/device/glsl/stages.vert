#version 450
// Blocks, structures, matrices and parts of locations between the stages, and matrices of
// every shape as inputs.
layout(location = 0) in vec2 at;
layout(location = 1) in mat2x3 tall;
layout(location = 3, component = 0) in float first;
layout(location = 3, component = 1) in vec3 rest;
struct Pair { vec2 a; float b[2]; };
layout(location = 0) out Colors {
    vec3 rgb;
    flat int number;
    mat3x2 wide;
    vec4 list[2];
} both;
layout(location = 7) out Pair pair;
layout(location = 10) out float x;
layout(location = 10, component = 1) out vec2 yz;
layout(location = 11) out vec2 grid[2][2];

void main() {
    both.rgb = tall * vec2(1.0, 2.0);
    both.number = int(first) * 3;
    mat3x2 turned = transpose(tall);
    both.wide = turned;
    both.list[0] = vec4(rest, first);
    for (int i = 0; i < 2; i++) both.list[1][i] = tall[i][2];
    both.list[1].zw = vec2(0.25, 0.5);
    Pair made = Pair(at * 2.0, float[2](rest.x, rest.z));
    pair = made;
    x = at.x;
    yz = vec2(rest.y, 0.75);
    vec2 cells[2][2];
    for (int i = 0; i < 4; i++) cells[i / 2][i % 2] = vec2(float(i) * 0.25, at.y);
    cells[1][1] += vec2(0.1, 0.0);
    grid = cells;
    gl_Position = vec4(at * 2.0 - 1.0, 0.0, 1.0);
}
