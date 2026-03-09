//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable
//-- #extension GL_NV_shader_buffer_load : enable

#include "./common/GLSLDefines.h"

/*-- layout(location = 0) in --*/ vec3 position;
/*-- layout(location = 1) in --*/ int cameraIndex;

___flat ___out int camID;

uniform mat4 projectionView;
uniform mat4 transform;
uniform int selectedCamera;

void main(void) {
	vec4 p = vec4(position, 1.0);
	gl_Position = projectionView * transform * p;
	camID = cameraIndex;
}


