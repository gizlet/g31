#version 450
layout(binding = 0) uniform samplerCubeArrayShadow image;
layout(location = 0) out vec4 o;
// The sides of a cube beside each other, and the cubes below each other.
void main() {
    ivec2 at = ivec2(gl_FragCoord.xy);
    vec2 p = (vec2(at % ivec2(10, 16)) + 0.5) / vec2(5.0, 8.0) - 1.0;
    vec3 sides[6] = vec3[](vec3(1.0, -p.y, -p.x), vec3(-1.0, -p.y, p.x), vec3(p.x, 1.0, p.y), vec3(p.x, -1.0, -p.y), vec3(p.x, -p.y, 1.0), vec3(-p, -1.0));
    o = at.x < 60 ? vec4(texture(image, vec4(sides[at.x / 10], at.y / 16), 0.5), 0.0, 1.0, 1.0) : vec4(0.0, 0.0, 0.0, 1.0);
}
