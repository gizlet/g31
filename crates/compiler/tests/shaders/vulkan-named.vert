#version 450
layout(location = 0) in vec2 point;
layout(location = 0) out vec4 varyingColor;
void main() {
    vec2 swapped = point.yx;
    float x = point.x;
    gl_Position = vec4(swapped, 1.0, 1.0);
    varyingColor = vec4(-x, point.y, 0.25, 1.0);
}
