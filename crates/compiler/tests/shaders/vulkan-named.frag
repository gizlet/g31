#version 450
layout(location = 0) in vec4 source;
layout(location = 0) out vec4 result;
void main() {
    vec4 scaled = source.bgra * vec4(0.5, 0.25, 1.0, 1.0);
    result = fma(scaled, vec4(1.0), vec4(0.25)) - vec4(0.125, 0.0, 0.25, 0.25);
}
