//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable
//-- #extension GL_ARB_bindless_texture : enable
//-- #extension GL_NV_shader_thread_group : require
//-- #extension GL_KHR_shader_subgroup_shuffle_relative : enable
//-- #extension GL_NV_shader_atomic_fp16_vector : enable
//-- #extension GL_ARB_shader_clock : enable
//-- #extension GL_KHR_shader_subgroup_shuffle : enable
//-- #extension GL_KHR_shader_subgroup_clustered : enable
//-- #extension GL_KHR_shader_subgroup_arithmetic : enable
//-- #extension GL_NV_shader_atomic_float : 		enable
//-- #extension GL_NV_shader_subgroup_partitioned : enable
//-- #extension GL_KHR_shader_subgroup_ballot : enable
//-- #extension GL_KHR_shader_subgroup_vote : enable
//-- #extension GL_NV_shader_atomic_int64 : enable

#include "common/GL_GPUData.h"

___in vec2 tex_coords;
___out vec4 out_Color;

___in vec3 world_pos;

uniform int PlanarCutType;
uniform int PlanarCutMode;
uniform int PlanarCutSelectedSHCoeff;
uniform ivec2 mousePos;

// PlaneCutType
const int DENSITY = 0;
const int SH = 1;
const int COLOR = 2;

// PlaneCutMode
const int VALUES = 0;
const int GRADIENTS = 1;
const int ADAM_G1 = 2;
const int ADAM_G2 = 3;

/*-- layout(origin_upper_left, pixel_center_integer) in --*/ vec4 gl_FragCoord;
//-- layout(binding = 0, std430) restrict writeonly buffer Block{
	vec4 mouseData;
//-- };

int coil3D(ivec3 v, int S){
	return v.x + v.y * S + v.z * S * S;
}

void main(void){
	out_Color = vec4(0);
	
	const int R = sceneUniforms.resolution;
	const int N = R*R*R;
	const int K = (sceneUniforms.SH_ORDER + 1) * (sceneUniforms.SH_ORDER + 1);

	const ivec3 texel = clamp(ivec3((world_pos * 0.5f + 0.5f) * float(R)), ivec3(0), ivec3(R-1));
	const int n = coil3D(texel/4, R/4) * 64 + coil3D(texel%4, 4);

	const uint64_t mask = ((uint64_t*)sceneUniforms.occupancy.ptr)[coil3D(texel/4, R/4)];
	const uint i = coil3D(texel%4, 4);
	const bool valid = (uint(mask >> i) & 1) != 0;

	vec4 v = vec4(0.0f);
	if(PlanarCutType == DENSITY){
		float f = 0.0f;

		if(PlanarCutMode == VALUES){
			f = ((float*)sceneUniforms.density.ptr)[n];
		}else if(PlanarCutMode == GRADIENTS){
			f = ((float*)sceneUniforms.density_grad.ptr)[n];
		}else if(PlanarCutMode == ADAM_G1){
			f = ((float*)sceneUniforms.density_adam1.ptr)[n];
		}else if(PlanarCutMode == ADAM_G2){
			f = ((float*)sceneUniforms.density_adam2.ptr)[n];
		}
		v = vec4(max(f, 0.0f), 0, max(-f, 0.0f), 0);

		if(mousePos == ivec2(gl_FragCoord)) {
			mouseData = vec4(f, 0, 0, 0);
		}

		if(PlanarCutMode != VALUES){
			v *= 100.0f;
		}else{
			v *= 0.25f;
		}
		out_Color = v;

		if(!valid){
			out_Color.y += 0.1f;
		}


	}else if(PlanarCutType == SH){
		const int k = PlanarCutSelectedSHCoeff;

		for(int c = 0; c < 3; c++){

			if(PlanarCutMode == VALUES){
				v[c] = ((float16_t*)sceneUniforms.sh_coeffs.ptr)[c * K * N + k * N + n];
			}else if(PlanarCutMode == GRADIENTS){
				v[c] = ((float16_t*)sceneUniforms.sh_coeffs_grad.ptr)[c * K * N + k * N + n];
			}else if(PlanarCutMode == ADAM_G1){
				v[c] = ((float16_t*)sceneUniforms.sh_coeffs_adam1.ptr)[c * K * N + k * N + n];
			}else if(PlanarCutMode == ADAM_G2){
				v[c] = ((float16_t*)sceneUniforms.sh_coeffs_adam2.ptr)[c * K * N + k * N + n];
			}

		}

		if(mousePos == ivec2(gl_FragCoord)) {
			mouseData = v;
		}

		
		if(PlanarCutMode != VALUES){
			v *= 100.0f;
		}
		out_Color = v;
		
	}else if(PlanarCutType == COLOR){
		if(PlanarCutMode == VALUES){
			v = ((f16vec4*)sceneUniforms.voxels.ptr)[n];
		}else if(PlanarCutMode == GRADIENTS){
			v = ((f16vec4*)sceneUniforms.voxels_grads.ptr)[n];
		}else{
			v = vec4(1, 0, 1, 0);
		}

		if(mousePos == ivec2(gl_FragCoord)) {
			mouseData = v;
		}

		out_Color = v;
	}


	if(any(isnan(out_Color)) || any(isinf(out_Color))){
		out_Color = vec4(0, 1, 1, 1);
	}

	out_Color = abs(out_Color);

}



