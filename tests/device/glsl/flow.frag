#version 450
#extension GL_GOOGLE_include_directive : require
#include "flow.inc"
layout(location = 0) flat in int same;
layout(location = 0) out vec4 color;
void main() {
    int x = int(gl_FragCoord.x), y = int(gl_FragCoord.y);
    if (x == y) {
        color = vec4(0.0, 1.0, 0.0, 1.0);
        return;
    }
    int sum = same;
    for (int i = 0; i < 8; i++) {
        sum += i * x;
        if (sum > 3 * y + 200) {
            color = vec4(ivec4(i, x, y, 255)) / 255.0;
            return;
        }
        if (sum == 3 * y) discard;
    }
    color = vec4(ivec4(found(x, y & 3), section(y % 6, x), rounds(x & 15, y), 255) & 255) / 255.0;
}
