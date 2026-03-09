//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable

#include "./common/GLSLDefines.h"

___out vec4 out_Color;

void main(void){
	out_Color = vec4(0, 1, 1, 1);
}
