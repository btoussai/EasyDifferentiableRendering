/*
 * Scene.h
 *
 *  Created on: 10 août 2023
 *      Author: Briac
 */

#ifndef SRC_SCENE_H_
#define SRC_SCENE_H_

#include "CPUData.h"
#include "RenderingBase/Camera.h"
#include "RenderingBase/Shader.h"
#include "RenderingBase/Texture3D.h"
#include "RenderingBase/VAO.h"
#include "RenderingBase/GLShaderLoader.h"
#include "RenderingBase/Shader.h"
#include "RenderingBase/CudaTimer.cuh"
#include "CudaGrid.cuh"

class Scene {
public:
	Scene(SceneInfo&& info);
	virtual ~Scene();
	void memUsage(bool gui);
	void updateGUI(Camera& camera);
	void render(Camera& camera);
private:
	void prepareCameraFrustumsVAO(float frustumsLength);
	void renderFrustums(Camera& camera);
	void renderImages(Camera& camera);
	void renderVolume(Camera& camera);
	void prepareUniforms();


	void initVolume(int resolution, int bands);
	void step(int batchsize);

	SceneInfo info;

	VAO frustumVAO;
	VAO quad;

	GLBuffer sceneUniformsBuffer;

	Shader frustumsShader = GLShaderLoader::load(
			"cameraFrustums.vs", "cameraFrustums.fs");
	Shader quadShader = GLShaderLoader::load(
			"quad.vs", "quad.fs");
	Shader cubeShader = GLShaderLoader::load(
			"cube.vs", "cube.gs", "cube.fs");
	Shader planarCutShader = GLShaderLoader::load(
			"planarCut.vs", "planarCut.fs");
	Shader drawVolumeShader = GLShaderLoader::load(
			"drawVolume.vs", "drawVolume.fs");

	bool RepeatStep = false;

	bool DrawVolume = false;
	int DrawVolumeType = 0;

	bool DrawPlanarCut = false;
	int PlanarCutAxisSelection = 1;
	float PlanarCutOffset = 0.0f;
	bool FlipPlanarCut = 0;
	int PlanarCutMode = 0;
	int PlanarCutType = 0;
	int PlanarCutSelectedSHCoeff = 0;
	glm::vec4 PlanarCutValueUnderCursor = glm::vec4(0.0f);

	int ImageDisplayMode = 1;

	glm::uvec4 lastBatch = glm::uvec4(-1); // nth bit set if nth camera was used in the last batch

	struct Volume{
		int resolution;
    	int SH_ORDER;

		GLBuffer density;
		GLBuffer density_grad;
		GLBuffer density_adam1;
		GLBuffer density_adam2;

		GLBuffer sh_coeffs;
		GLBuffer sh_coeffs_grad;
		GLBuffer sh_coeffs_adam1;
		GLBuffer sh_coeffs_adam2;

		GLBuffer voxels;
		GLBuffer voxels_grads;

		GLBuffer occupancy;

		CudaGridData cudaData;
	};

	std::vector<float> losses;

	Volume volume;
	TexturePtr offscreen_render;
	int iteration = 0;
	glm::vec2 adamBeta = glm::vec2(0.9f, 0.99f);
	float learningRate = 0.01f;
	float SmoothReg = 0.0005f;
	float DepthReg = 0.0f;
	int BatchSize = 1;

	int SH_ORDER = 1;
	int VolumeResolution = 128;

	float frustumsLength = 1.0f;

	std::vector<CudaTimer> timers;
};

#endif /* SRC_SCENE_H_ */
