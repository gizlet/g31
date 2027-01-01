#version 450
// The last number of the place is the size of the point.
layout(location = 0) in vec3 at;
layout(location = 1) in vec4 tint;
layout(location = 0) out vec4 v;

void main() {
    gl_Position = vec4(at.xy, 0.5, 1.0);
    gl_PointSize = at.z;
    v = tint;
}
