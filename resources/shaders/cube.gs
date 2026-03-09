//-- #version 460 core
//-- #extension GL_ARB_shading_language_include :   require
//-- #extension GL_NV_gpu_shader5 : enable

//-- layout(points) in;
//-- layout(line_strip, max_vertices=24) out;

#include "./common/GLSLDefines.h"

uniform mat4 projectionView;

vec4 project2D3D(vec4 ws_pos){
	return projectionView * ws_pos;
}

void buildEdges(vec4 corners[8], int indices[24]){
	for(int i=0; i<12; i++){
		gl_Position = corners[indices[2*i+0]];
		EmitVertex();
		gl_Position = corners[indices[2*i+1]];
		EmitVertex();
		EndPrimitive();
	}
}

void main(void){
	vec3 minCorner = vec3(-1.0f);
	vec3 maxCorner = vec3(+1.0f);

	vec4 corners[8];
	corners[0] = project2D3D(vec4(minCorner.x, minCorner.y, minCorner.z, 1.0f));
	corners[1] = project2D3D(vec4(maxCorner.x, minCorner.y, minCorner.z, 1.0f));
	corners[2] = project2D3D(vec4(minCorner.x, maxCorner.y, minCorner.z, 1.0f));
	corners[3] = project2D3D(vec4(maxCorner.x, maxCorner.y, minCorner.z, 1.0f));
	corners[4] = project2D3D(vec4(minCorner.x, minCorner.y, maxCorner.z, 1.0f));
	corners[5] = project2D3D(vec4(maxCorner.x, minCorner.y, maxCorner.z, 1.0f));
	corners[6] = project2D3D(vec4(minCorner.x, maxCorner.y, maxCorner.z, 1.0f));
	corners[7] = project2D3D(vec4(maxCorner.x, maxCorner.y, maxCorner.z, 1.0f));
	int indices[24] = {
		0,1,	2,3,	4,5,	6,7,
		0,2,	1,3,	4,6,	5,7,
		0,4,	1,5,	3,7,	2,6
	};
	buildEdges(corners, indices);
}
