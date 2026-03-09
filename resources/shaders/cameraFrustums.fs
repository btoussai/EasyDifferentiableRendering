//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable

#include "./common/GLSLDefines.h"

___out vec4 out_Color;

___flat ___in int camID;

uniform uvec4 batch;

void main(void){

	const bool inBatch = ((batch[camID / 32] >> (camID%32)) & 1u) == 1u;
	
	if(inBatch){
		out_Color = vec4(0, 1, 0, 1);
	}else{
		out_Color = vec4(1, 0, 0, 1);
	}
	
}
