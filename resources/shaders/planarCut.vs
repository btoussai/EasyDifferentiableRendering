//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable
//-- #extension GL_ARB_bindless_texture : enable

#include "common/GLSLDefines.h"

/*-- layout(location = 0) in --*/ vec2 position;

___out vec3 world_pos;

uniform mat4 projectionView;
uniform mat4 transform;

void main(void){

	vec4 ws = transform * vec4(position * 1.0f, 0.0, 1.0);
	world_pos = vec3(ws);
	
	gl_Position = projectionView * ws;
}
