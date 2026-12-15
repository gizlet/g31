#version 330 core
uniform vec4 albedo;
out vec4 target;
void main() {
    target = vec4(albedo.rgb * 0.5, albedo.a);
}
