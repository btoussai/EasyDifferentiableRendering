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
#include "common/GL_GPUData.h"

___in vec2 tex_coords;

uniform int viewpoint;
uniform int displayMode;

___out vec4 out_Color;

const int ORIGINAL_IMAGE = 0;
const int BACKGROUND = 1;
const int RENDER_RGB = 2;
const int RENDER_TRANSMITTANCE = 3;
const int LOSS = 4;
const int GRADIENTS = 5;
const int DEPTH = 6;
const int DEPTH_LOSS = 7;

void main(void){

	sampler2D originalImage = sampler2D(sceneUniforms.images[viewpoint].tex);
	sampler2D backgroundImage = sampler2D(sceneUniforms.backgrounds[viewpoint].tex);
	sampler2D renderImage = sampler2D(sceneUniforms.render_images[viewpoint].tex);
	sampler2D lossImage = sampler2D(sceneUniforms.loss_images[viewpoint].tex);
	sampler2D gradientImage = sampler2D(sceneUniforms.gradient_images[viewpoint].tex);
	sampler2D depthImage = sampler2D(sceneUniforms.depth_images[viewpoint].tex);

	const ivec2 sampleCoords = ivec2(tex_coords * textureSize(originalImage, 0));
	
	if(displayMode == ORIGINAL_IMAGE){
		vec4 C = vec4(texelFetch(originalImage, sampleCoords, 0));
		out_Color = vec4(C);
	}else if(displayMode == BACKGROUND){
		vec4 C = vec4(texelFetch(backgroundImage, sampleCoords, 0));
		out_Color = vec4(C);
	}else if(displayMode == RENDER_RGB){
		vec4 Cbg = vec4(texelFetch(backgroundImage, sampleCoords, 0));
		vec4 C = vec4(texelFetch(renderImage, sampleCoords, 0));
		out_Color = vec4(vec3(C) + C.w * vec3(Cbg), 1.0f);
	}else if(displayMode == RENDER_TRANSMITTANCE){
		vec4 C = vec4(texelFetch(renderImage, sampleCoords, 0));
		out_Color = vec4(vec3(C.w), 1.0f);
	}else if(displayMode == LOSS){
		vec4 C = vec4(texelFetch(lossImage, sampleCoords, 0));
		out_Color = vec4(vec3(C.x) * 10.0f, 1.0f);
	}else if(displayMode == GRADIENTS){
		vec4 C = vec4(texelFetch(gradientImage, sampleCoords, 0));
		out_Color = vec4(vec3(abs(C)) * 0.25f, 1.0f);
	}else if(displayMode == DEPTH){
		vec4 depth_moments = texelFetch(depthImage, sampleCoords, 0);
		float d = depth_moments.x > 0.5f ? (depth_moments.y / depth_moments.x) : 0.0f;
		out_Color = vec4(vec3(d * 0.2f), 1.0f);
	}else if(displayMode == DEPTH_LOSS){
		vec4 depth_moments = texelFetch(depthImage, sampleCoords, 0);
		const float M0 = depth_moments.x, M1 = depth_moments.y, M2 = depth_moments.z;
		const float loss = (M1/M0) * (M1/M0) * M0 - 2.0f * (M1/M0) * M1 + M2;
		// float d = depth_moments.x > 0.5f ? (depth_moments.y / depth_moments.x) : 0.0f;
		out_Color = vec4(vec3(loss), 1.0f);
	}else{
		out_Color = vec4(1, 1, 1, 1);
	}
	
	out_Color.a = 1.0;
}
