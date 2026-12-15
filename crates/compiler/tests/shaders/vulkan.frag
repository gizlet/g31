#version 450
layout(location = 0) in vec4 interpolated;
layout(location = 0) out vec4 rgba;
void main() {
    rgba = interpolated;
}
