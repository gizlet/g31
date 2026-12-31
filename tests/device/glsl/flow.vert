#version 450
// A triangle around everything. Each corner returns from another place.
layout(location = 0) flat out int same;
void main() {
    same = 40;
    int n = gl_VertexIndex;
    gl_Position = vec4(-1.0, -1.0, 0.5, 1.0);
    if (n == 0) return;
    for (int i = 0; i < 3; i++) {
        gl_Position[i % 2] = i == 0 ? 3.0 : -1.0;
        if (n == 1) return;
        gl_Position = vec4(-1.0, 3.0, 0.5, 1.0);
        if (i == n - 2) return;
    }
    same = 80;
    gl_Position = vec4(0.0);
}
