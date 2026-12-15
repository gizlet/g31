#version 330 core
layout(location=0) in vec2 position;
uniform vec2 clip;
out vec4 tint;
out float gl_ClipDistance[8];
void main(){
    gl_Position = vec4(position, 0.0, 1.0);
    gl_ClipDistance[0] = position.x - clip.x;
    gl_ClipDistance[1] = 1.0;
    gl_ClipDistance[2] = 1.0;
    gl_ClipDistance[3] = 1.0;
    gl_ClipDistance[4] = 1.0;
    gl_ClipDistance[5] = 1.0;
    gl_ClipDistance[6] = 1.0;
    gl_ClipDistance[7] = clip.y - position.y;
    tint = vec4(1.0, 0.0, 0.0, 1.0);
}
