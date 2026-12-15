#version 450
layout(set = 0, binding = 0) uniform sampler2D source;
layout(location = 0) in vec2 coordinates;
layout(location = 0) out vec4 color;
void main() {
    color = texture(source, coordinates) * 0.5 + vec4(0.5);
}
