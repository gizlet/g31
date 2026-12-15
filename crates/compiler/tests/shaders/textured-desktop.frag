#version 330 core
uniform vec4 color;
out vec4 target;
in vec2 uv;
uniform sampler2D image;
void main() {
    target = color * texture(image, uv);
}
