#version 460
// glslang -g0 -Os -V --target-env vulkan1.1 -o sampled.vert.spv sampled.vert
layout(location = 0) in vec2 position;
layout(location = 0) out vec2 uv;
void main() {
    gl_Position = vec4(position, 0.0, 1.0);
    vec2 offset = vec2(float(gl_BaseVertex) + float(gl_DrawID), float(gl_BaseInstance));
    uv = position * 0.5 + vec2(0.5) + offset * vec2(0.0625, 0.125);
}
