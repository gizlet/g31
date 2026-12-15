#version 450
layout(set = 1, binding = 3) uniform sampler2D tex;
layout(location = 0) in vec2 coords;
layout(location = 0) out vec4 result;
void main() {
    vec2 uv = coords;
    result = texture(tex, uv);
}
