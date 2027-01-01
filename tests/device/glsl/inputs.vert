#version 450
// Sixteen attributes, each with a value of its own for every vertex or instance. The
// instance is one of four by four cells, which is red if something is wrong.
layout(constant_id = 0) const uint INSTANCED = 0u;
layout(location = 0) in vec2 first;
layout(location = 1) in vec4 few[3];
layout(location = 4) in mat3 square;
layout(location = 7) in ivec4 whole;
layout(location = 8) in uvec2 plain;
layout(location = 9) in float one;
layout(location = 10) in vec4 more[6];
layout(location = 0) out vec4 color;

bool wrong = false;

void expect(int i, int parts, vec4 got) {
    int n = (INSTANCED >> i & 1u) != 0u ? gl_InstanceIndex : gl_VertexIndex;
    for (int k = 0; k < parts; k++) wrong = wrong || got[k] != float(3 * n + 7 * i + k);
}

void main() {
    expect(0, 2, vec4(first, 0.0, 0.0));
    for (int i = 0; i < 3; i++) expect(1 + i, 4, few[i]);
    for (int i = 0; i < 3; i++) expect(4 + i, 3, vec4(square[i], 0.0));
    expect(7, 4, vec4(whole));
    expect(8, 2, vec4(plain, 0.0, 0.0));
    expect(9, 1, vec4(one));
    for (int i = 0; i < 6; i++) expect(10 + i, 4, more[i]);
    int cell = gl_InstanceIndex % 16, corner = gl_VertexIndex % 6;
    vec2 at = vec2(cell % 4, cell / 4) + vec2(corner == 1 || corner > 3, corner == 2 || corner == 3 || corner == 5);
    gl_Position = vec4(at / 2.0 - 1.0, 0.5, 1.0);
    color = wrong ? vec4(1.0, 0.0, 0.0, 1.0) : vec4(0.2, 0.6, float(cell) / 15.0, 1.0);
}
