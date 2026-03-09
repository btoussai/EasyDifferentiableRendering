//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable
//-- #extension GL_ARB_bindless_texture : enable
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_NV_gpu_shader_fp64 : 				enable
//-- #extension GL_NV_shader_atomic_float64 : 		enable
//-- #extension GL_NV_shader_atomic_int64 : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable

#include "./common/GLSLDefines.h"

___in vec2 tex_coords;

___out vec4 out_Color;

uniform int DrawVolumeType;
uniform uint64_t TexHandle;

void main(void){

	sampler2D img = sampler2D(TexHandle);

	const ivec2 sampleCoords = ivec2(tex_coords * textureSize(img, 0));
	
	vec4 C = vec4(texelFetch(img, sampleCoords, 0));

	if(DrawVolumeType == 0){
		out_Color = vec4(vec3(C), 1.0f);
	}else{
		out_Color = vec4(vec3(C.w), 1.0f);
	}

	if(C.w == 1.0f){
		___discard;
	}


}
