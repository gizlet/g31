#version 450
// Each of four by four cells keeps other samples of its pixels, and shows how many of them
// the triangle covers.
layout(location = 0) in vec4 color;
layout(location = 0) out vec4 shown;
void main() {
    ivec2 cell = ivec2(gl_FragCoord.xy) / 16;
    shown = vec4(color.rgb * float(bitCount(gl_SampleMaskIn[0])) / 4.0, 1.0);
    gl_SampleMask[0] = cell.y * 4 + cell.x;
}
