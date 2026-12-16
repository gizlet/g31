#version 460
layout(location=0) in vec2 position;
layout(location=0) out vec4 tint;
void main(){
  gl_Position=vec4(position,0.,1.);
  tint=vec4(float(gl_BaseInstance), float(gl_BaseInstance), 1.0, 1.0);
}
