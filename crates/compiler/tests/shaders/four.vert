#version 300 es
precision highp float;
in vec3 point;
in vec3 axis;
in vec4 offsetScale;
in vec4 pigment;
uniform mat4 transform;
uniform vec4 phase;
uniform vec4 observer;
out vec3 tint;
out float haze;
void main() {
    float a = phase.x + pigment.w;
    float c = cos(a);
    float s = sin(a);
    vec3 p = point * offsetScale.w;
    p = vec3(c*p.x + s*p.z, p.y, c*p.z - s*p.x);
    vec3 n = vec3(c*axis.x + s*axis.z, axis.y, c*axis.z - s*axis.x);
    float light = max(dot(n,normalize(vec3(1.0,2.0,3.0))),0.0);
    tint = pigment.xyz * (0.25 + 0.75*light);
    vec3 world = p + offsetScale.xyz;
    haze = clamp(length(world-observer.xyz) * observer.w,0.0,1.0);
    gl_Position = transform * vec4(world,1.0);
}
