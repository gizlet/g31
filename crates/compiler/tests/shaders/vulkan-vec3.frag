#version 450
layout(location=0) in vec3 incoming;
layout(location=0) out vec4 color;
void main() {
    color = vec4(incoming, 1.0);
}
