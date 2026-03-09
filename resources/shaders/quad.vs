//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable

#include "./common/GLSLDefines.h"

/*-- layout(location = 0) in --*/ vec2 position;

___out vec2 tex_coords;

uniform mat4 transform;

void main(void){

	tex_coords = vec2(0.5 + position.x * 0.5, 0.5 - position.y * 0.5);

	gl_Position = transform * vec4(position, 0.0, 1.0);
}
