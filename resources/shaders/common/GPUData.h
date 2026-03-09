#ifndef RESOURCES_SHADERS_COMMON_GPUDATA_H_
#define RESOURCES_SHADERS_COMMON_GPUDATA_H_

#include "HandleTypes.h"

#ifdef __cplusplus
#include "../../../src/glm/glm.hpp"
#endif

const int MAX_CAMERAS = 128; // max number of cameras

// The values are packed according to glsl's layout for uniforms.
// basically 16 bytes alignment for everything except consecutive scalars
// some arrays have size MAX_CAMERAS + 1,
struct SceneUniforms{
	// 2D textures
	texture_handle images[MAX_CAMERAS];            // ground truth images
	texture_handle backgrounds[MAX_CAMERAS];       // ground truth backgrounds
	texture_handle render_images[MAX_CAMERAS]; 	   // result of the ray marching forward pass
	texture_handle loss_images[MAX_CAMERAS];       // per pixel loss
	texture_handle gradient_images[MAX_CAMERAS];   // per pixel gradient of the loss with respect to the rendered color and transmittance
	texture_handle depth_images[MAX_CAMERAS];      // per pixel depth

	glm::mat4 K[MAX_CAMERAS]; // 3x3 intrinsic camera matrices, opencv convention
	glm::mat4 R[MAX_CAMERAS]; // 3x3 rotation matrix of the cameras
	glm::vec4 T[MAX_CAMERAS]; // translation vector of the cameras

	// 3D textures
	buffer_handle density;
	buffer_handle density_grad;
	buffer_handle density_adam1;
	buffer_handle density_adam2;

	buffer_handle sh_coeffs;
	buffer_handle sh_coeffs_grad;
	buffer_handle sh_coeffs_adam1;
	buffer_handle sh_coeffs_adam2;

	buffer_handle voxels;
	buffer_handle voxels_grads;

	buffer_handle occupancy;

	int resolution;
	int SH_ORDER;
	int padding0;
	int padding1;
};

#ifdef __cplusplus
static const SceneUniforms sceneUniforms = {};
#else
//-- layout(std140, binding = 0) uniform CommonUniformsBlock
//-- {
SceneUniforms sceneUniforms;
//-- };
#endif

#endif /* RESOURCES_SHADERS_COMMON_GPUDATA_H_ */
