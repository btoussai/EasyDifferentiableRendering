/*
 * Scene.cpp
 *
 *  Created on: 10 août 2023
 *      Author: Briac
 */

#include "Scene.cuh"
#include "imgui/imgui.h"

#include <numbers>
#include <numeric>
#include <algorithm>
#include <random>

#include "RenderingBase/GLIntrospection.h"
#include "VolumeRendering.cuh"
#include "SphericalHarmonics.cuh"
#include "Adam.cuh"
#include "Smoothing.cuh"
#include "PhotometricLoss.cuh"
#include "InitVolume.cuh"


#include "glm/glm.hpp"
#include "glm/gtx/rotate_vector.hpp"
using namespace glm;

enum OPS{
	INIT,
	ZERO_GRADS,
	SPHERICAL_HARMONICS_FWD,
	RAYMARCHING_FORWARD,
	PIXEL_DERIVATIVES,
	RAYMARCHING_BACKWARD,
	SPHERICAL_HARMONICS_BWD,
	VOXEL_DERIVATIVES,
	ADAM,
	OPS_COUNT
};

void allocate_img(TexturePtr& ptr, int width, int height, GLenum internalFormat){
	vec4 zero = vec4(0.0f);
	Texture2D::TextureData data = Texture2D::TextureData("", width, height,
			internalFormat,
			GL_RGBA, GL_FLOAT, (void*)&zero.x, [](void* p){});

	ptr = std::make_unique<Texture2D>(data, true, true, true);
}

Scene::Scene(SceneInfo&& info2) : info(std::move(info2)) {

	frustumsShader.init_uniforms({"projectionView", "transform", "batch"});
	quadShader.init_uniforms({"displayMode", "viewpoint", "transform"});
	cubeShader.init_uniforms({"projectionView"});
	planarCutShader.init_uniforms({"projectionView", "transform", "PlanarCutMode", "PlanarCutType", "PlanarCutSelectedSHCoeff", "mousePos"});
	drawVolumeShader.init_uniforms({"DrawVolumeType", "TexHandle"});

	quad.bind();
	std::vector<float> positions = { -1.0f, 1.0f, -1.0f, -1.0f, 1.0f, 1.0f, 1.0f, -1.0f };
	quad.createContiguousFloatAttribute(0, positions, 2);
	quad.unbind();

	for(int camIndex=0; camIndex<info.nbCameras; camIndex++){

		auto &camData = info.cameras.at(camIndex);
		std::string path_color = camData.path + "/r_" + std::to_string(camIndex) + ".png";
		std::string path_background = camData.path + "/../Backgrounds/cam-" + std::to_string(camIndex) + ".png";

		Texture2D::TextureData data1 = Texture2D::readTextureFromDisk(path_color, false, 4);
		Texture2D::TextureData data2 = Texture2D::readTextureFromDisk(path_background, false, 4);

		std::cout <<"Loading image: " <<path_color <<std::endl;

		camData.texture = std::make_unique<Texture2D>(data1, false, true, true);
		camData.background = std::make_unique<Texture2D>(data2, false, true, true);
		allocate_img(camData.render, camData.width, camData.height, GL_RGBA32F);
		allocate_img(camData.loss, camData.width, camData.height, GL_R32F);
		allocate_img(camData.gradients, camData.width, camData.height, GL_RGBA32F);
		allocate_img(camData.depth, camData.width, camData.height, GL_RGBA32F);
	}

	prepareCameraFrustumsVAO(frustumsLength);

	timers.reserve(OPS_COUNT);
	for(int i=0; i<OPS_COUNT; i++){
		timers.emplace_back();
	}

	if(VolumeResolution < 32){
		VolumeResolution = 32;
	}
	if(SH_ORDER<0)SH_ORDER=0;
	initVolume(VolumeResolution, SH_ORDER);
}

Scene::~Scene() {

}

void Scene::memUsage(bool gui){

	size_t s1=0, s2=0, s3=0, s5=0, s6=0, s7=0;
	for(int k=0; k<info.nbCameras; k++){
		s1 += info.cameras.at(k).texture ? info.cameras.at(k).texture->memUsage() : 0;
		s2 += info.cameras.at(k).background ? info.cameras.at(k).background->memUsage() : 0;
		s3 += info.cameras.at(k).depth ? info.cameras.at(k).depth->memUsage() : 0;
		s5 += info.cameras.at(k).render ? info.cameras.at(k).render->memUsage() : 0;
		s6 += info.cameras.at(k).loss ? info.cameras.at(k).loss->memUsage() : 0;
		s7 += info.cameras.at(k).gradients ? info.cameras.at(k).gradients->memUsage() : 0;
	}

	size_t s8=0, s9=0, s10=0, s11=0;
	s8 = volume.density.getSizeInBytes();
	s9 = volume.density_grad.getSizeInBytes();
	s10 = volume.density_adam1.getSizeInBytes();
	s11 = volume.density_adam2.getSizeInBytes();

	s8 += volume.sh_coeffs.getSizeInBytes();
	s9 += volume.sh_coeffs_grad.getSizeInBytes();
	s10 += volume.sh_coeffs_adam1.getSizeInBytes();
	s11 += volume.sh_coeffs_adam2.getSizeInBytes();

	size_t s12, s13;
	s12 = volume.voxels.getSizeInBytes();
	s13 = volume.voxels_grads.getSizeInBytes();

	if(gui){
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Images: %s", GLIntrospection::prettyPrintMem(s1).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Backgrounds: %s", GLIntrospection::prettyPrintMem(s2).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Depth: %s", GLIntrospection::prettyPrintMem(s3).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Render images: %s", GLIntrospection::prettyPrintMem(s5).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Loss images: %s", GLIntrospection::prettyPrintMem(s6).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Gradient images: %s", GLIntrospection::prettyPrintMem(s7).c_str());

		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Voxels: %s", GLIntrospection::prettyPrintMem(s8).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Gradients: %s", GLIntrospection::prettyPrintMem(s9).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Adam G1: %s", GLIntrospection::prettyPrintMem(s10).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Adam G2: %s", GLIntrospection::prettyPrintMem(s11).c_str());
		
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Colors: %s", GLIntrospection::prettyPrintMem(s12).c_str());
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Colors Grads: %s", GLIntrospection::prettyPrintMem(s13).c_str());
	}
}

void Scene::updateGUI(Camera& camera){

	const auto& testkey = [&camera](int key){
		static std::unordered_map<int, int> prev_state;
		int new_state = glfwGetKey(camera.getWindow(), key);
		bool pressed = new_state == GLFW_PRESS && prev_state[key] == GLFW_RELEASE;
		prev_state[key] = new_state;
		return pressed;
	};

	if(ImGui::SliderFloat("Frustums Length", &frustumsLength, 0.0f, 1.0f)){
		prepareCameraFrustumsVAO(frustumsLength);
	}

	const char* modes[] = {
			"NOTHING",
			"ORIGINAL IMAGE",
			"BACKGROUND",
			"RENDER RGB",
			"RENDER TRANSMITTANCE",
			"LOSS",
			"GRADIENTS",
			"DEPTH",
			"DEPTH_LOSS",
	};
	ImGui::Combo("Display Mode (keys 0-7)", &ImageDisplayMode, modes, 9, -1);
	for(int i=0; i<9; i++){
		if(testkey(GLFW_KEY_0+i)){
			ImageDisplayMode = i;
		}
	}

	ImGui::Separator();
	ImGui::SliderInt("Volume Resolution", &VolumeResolution, 32, 256);
	ImGui::SliderInt("SH Order", &SH_ORDER, 0, 3);

	VolumeResolution = VolumeResolution / 4 * 4;

	if(ImGui::Button("Initialize Volume")){
		initVolume(VolumeResolution, SH_ORDER);
	}

	ImGui::Separator();

	ImGui::Checkbox("Draw planar cut (P)", &DrawPlanarCut);
	if(testkey(GLFW_KEY_P)){
		DrawPlanarCut = !DrawPlanarCut;
	}
	if(DrawPlanarCut){
		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Planar Cut:");
		ImGui::SameLine();
		ImGui::RadioButton("x", &PlanarCutAxisSelection, 0);
		ImGui::SameLine();
		ImGui::RadioButton("y", &PlanarCutAxisSelection, 1);
		ImGui::SameLine();
		ImGui::RadioButton("z", &PlanarCutAxisSelection, 2);
		ImGui::SliderFloat("Planar cut offset", &PlanarCutOffset, -1.0f, +1.0f);

		ImGui::Separator();

		ImGui::Text("Visualization:");

		ImGui::RadioButton("Density", &PlanarCutType, 0);
		ImGui::SameLine();
		ImGui::RadioButton("SH", &PlanarCutType, 1);
		ImGui::SameLine();
		ImGui::RadioButton("Color", &PlanarCutType, 2);

		ImGui::RadioButton("Values", &PlanarCutMode, 0);
		ImGui::SameLine();
		ImGui::RadioButton("Gradients", &PlanarCutMode, 1);
		ImGui::SameLine();
		ImGui::RadioButton("ADAM G1", &PlanarCutMode, 2);
		ImGui::SameLine();
		ImGui::RadioButton("ADAM G2", &PlanarCutMode, 3);

		const int K = (volume.SH_ORDER + 1) * (volume.SH_ORDER + 1);
		ImGui::SliderInt("Selected SH Coeff", &PlanarCutSelectedSHCoeff, 0, K-1, "%d", ImGuiSliderFlags_AlwaysClamp);

		ImGui::TextColored(ImVec4(0, 1, 0, 1), "Value under cursor: %.6f %.6f %.6f %.6f",
				PlanarCutValueUnderCursor.x,
				PlanarCutValueUnderCursor.y,
				PlanarCutValueUnderCursor.z,
				PlanarCutValueUnderCursor.w);

		ImGui::Separator();
	}

	ImGui::SliderFloat("Learning Rate", &learningRate, 0.0f, 1.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
	ImGui::SliderFloat2("ADAM Beta", &adamBeta.x, 0.0f, 1.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
	ImGui::SliderFloat("Smoothness Regularization", &SmoothReg, 0.0f, 1.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
	ImGui::SliderFloat("Depth Regularization", &DepthReg, 0.0f, 1.0f, "%.4f", ImGuiSliderFlags_Logarithmic);
	ImGui::SliderInt("Batch Size", &BatchSize, 1, info.nbCameras, "%d", ImGuiSliderFlags_AlwaysClamp);
	ImGui::Separator();

	if(ImGui::Button("Step") || RepeatStep){
		checkCudaErrors(cudaGraphicsMapResources(1, &volume.density.getCudaResource()));
		step(BatchSize);
		checkCudaErrors(cudaGraphicsUnmapResources(1, &volume.density.getCudaResource()));
	}
	ImGui::SameLine();
	ImGui::Checkbox("Repeat (R)", &RepeatStep);
	if(testkey(GLFW_KEY_R)){
		RepeatStep = !RepeatStep;
	}

	ImGui::Checkbox("Render Volume (V)", &DrawVolume);
	if(testkey(GLFW_KEY_V)){
		DrawVolume = !DrawVolume;
	}
	if(DrawVolume){
		ImGui::RadioButton("Color##DrawVolumeType", &DrawVolumeType, 0);
		ImGui::SameLine();
		ImGui::RadioButton("Alpha##DrawVolumeType", &DrawVolumeType, 1);
	}

	ImGui::Separator();
	ImGui::Text("INIT: %.3f ms", timers[INIT].getTimeMs());
	ImGui::Text("ZERO GRADS: %.3f ms", timers[ZERO_GRADS].getTimeMs());
	ImGui::Text("SPHERICAL_HARMONICS_FWD: %.3f ms", timers[SPHERICAL_HARMONICS_FWD].getTimeMs());
	ImGui::Text("RAYMARCHING_FORWARD: %.3f ms", timers[RAYMARCHING_FORWARD].getTimeMs());
	ImGui::Text("PIXEL_DERIVATIVES: %.3f ms", timers[PIXEL_DERIVATIVES].getTimeMs());
	ImGui::Text("RAYMARCHING_BACKWARD: %.3f ms", timers[RAYMARCHING_BACKWARD].getTimeMs());
	ImGui::Text("SPHERICAL_HARMONICS_BWD: %.3f ms", timers[SPHERICAL_HARMONICS_BWD].getTimeMs());
	ImGui::Text("VOXEL_DERIVATIVES: %.3f ms", timers[VOXEL_DERIVATIVES].getTimeMs());
	ImGui::Text("ADAM: %.3f ms", timers[ADAM].getTimeMs());

	float loss = 0;
	for(int i=0; i <info.nbCameras; i++){
		if(losses[i] != 0.0f){
			loss += losses[i];
		}
	}

	const float rms = sqrt(loss / (info.nbCameras * info.cameras[0].width * info.cameras[0].height * 3.0f));
	const float psnr = 20.0f * log10(1.0f / rms);

	ImGui::Separator();
	ImGui::TextColored(ImVec4(0, 1, 0, 1), "Loss RMS: %.3f", rms);
	ImGui::TextColored(ImVec4(0, 1, 0, 1), "PSNR: %.3f", psnr);
	ImGui::TextColored(ImVec4(0, 1, 0, 1), "Iteration: %d", iteration);

}

void Scene::render(Camera& camera){


	prepareUniforms();
	renderFrustums(camera);
	renderImages(camera);

	VAO cube;
	cube.bind();
	cubeShader.start();
	cubeShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
	glLineWidth(1.0f);
	glDrawArrays(GL_POINTS, 0, 1);
	cubeShader.stop();
	cube.unbind();

	if(DrawPlanarCut){
		const vec3 half_extent = vec3(1.0f);
		const vec3 center = vec3(0.0f);
		const float offset = (center + PlanarCutOffset * half_extent)[PlanarCutAxisSelection];

		mat4 transform = mat4();
		transform[0][0] = half_extent.x;
		transform[1][1] = half_extent.y;
		transform[2][2] = half_extent.z;
		transform[3] = vec4(center, 1.0);
		transform[3][PlanarCutAxisSelection] = offset;

		if(PlanarCutAxisSelection == 0){
			transform = transform * rotate(mat4(1.0f), (float)std::numbers::pi / 2.0f, vec3(0, 1, 0));
		}else if(PlanarCutAxisSelection == 1){
			transform = transform * rotate(mat4(1.0f), (float)std::numbers::pi / 2.0f, vec3(1, 0, 0));
		}

		planarCutShader.start();
		planarCutShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
		planarCutShader.loadMat4("transform", transform);
		planarCutShader.loadInt("PlanarCutMode", PlanarCutMode);
		planarCutShader.loadInt("PlanarCutType", PlanarCutType);
		planarCutShader.loadInt("PlanarCutSelectedSHCoeff", PlanarCutSelectedSHCoeff);

		planarCutShader.loadiVec2("mousePos", ivec2(camera.getMouseFramebufferCoords()));

		GLBuffer buffer;
		buffer.storeData(&PlanarCutValueUnderCursor, 1, sizeof(vec4), GL_MAP_READ_BIT);
		glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffer.getID());

		quad.bind();
		quad.bindAttributes({0});
		glDisable(GL_CULL_FACE);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glEnable(GL_CULL_FACE);
		quad.unbindAttributes({0});
		quad.unbind();

		glMemoryBarrier(GL_ALL_BARRIER_BITS);
		glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, 0);

		planarCutShader.stop();
		PlanarCutValueUnderCursor = *(vec4*)glMapNamedBuffer(buffer.getID(), GL_READ_ONLY);
		glUnmapNamedBuffer(buffer.getID());

	}

	if(DrawVolume){
		renderVolume(camera);
	}
}

void Scene::prepareCameraFrustumsVAO(float frustumsLength){
	frustumVAO = VAO();
	frustumVAO.bind();

	std::vector<float> camera_frustum_points;
	std::vector<unsigned int> camera_base_indices = {
			0, 1, 1, 2, 2, 3, 3, 0, 4,
			0, 4, 1, 4, 2, 4, 3 };

	std::vector<int> camera_indices;
	std::vector<int> camera_ids;
	camera_indices.reserve(info.nbCameras * (int) camera_base_indices.size());
	camera_frustum_points.clear();
	camera_frustum_points.reserve(info.nbCameras * 5 * 3);
	camera_ids.reserve(info.nbCameras * 5);
	for (int i = 0; i < info.nbCameras; i++) {
		//we invert the coordinates of the corners of the image to directly obtain 3D points
		std::vector<vec3> uvs;
		const auto &camData = info.cameras[i];
		const auto &K = camData.K;
		const auto &R = camData.R;
		const auto &T = camData.T;
		const auto &images_size = ivec2(camData.width, camData.height);

		uvs.push_back(vec3(0, 0, 1));
		uvs.push_back(vec3(images_size.x, 0, 1));
		uvs.push_back(vec3(images_size.x, images_size.y, 1));
		uvs.push_back(vec3(0, images_size.y, 1));
		uvs.push_back(vec3(0, 0, 0));

		for (int index : camera_base_indices) {
			camera_indices.push_back(
					index + (int) camera_frustum_points.size() / 3);
		}
		for (const vec3 &p : uvs) {
			// p = K (RX  + T)
			vec3 X = inverse(K * R) * (p * frustumsLength - K * T);
			camera_frustum_points.push_back(X.x);
			camera_frustum_points.push_back(X.y);
			camera_frustum_points.push_back(X.z);
			camera_ids.push_back(i);
		}

	}

	frustumVAO.createIndexBuffer(camera_indices);
	frustumVAO.createContiguousFloatAttribute(0, camera_frustum_points, 3, 0);
	frustumVAO.createContiguousIntAttribute(1, camera_ids, 1, 0);
	frustumVAO.unbind();

}

void Scene::renderFrustums(Camera& camera){
	frustumsShader.start();
	frustumsShader.loadMat4("projectionView", camera.getProjectionViewMatrix());
	frustumsShader.loadMat4("transform", mat4(1.0));
	frustumsShader.loaduVec4("batch", lastBatch);
	frustumVAO.bind();
	frustumVAO.bindAttributes( { 0, 1 });
	glLineWidth(1.0f);
	glDrawElements(GL_LINES, frustumVAO.getIndexCount(), GL_UNSIGNED_INT, 0);
	frustumVAO.unbindAttributes( { 0, 1 });
	frustumVAO.unbind();
	frustumsShader.stop();
}

void Scene::renderImages(Camera& camera){
	if(ImageDisplayMode == 0){
		return;
	}

	const auto &make_transform = [&](const CameraInfo &camData) {
		mat4 transform = mat4(1.0f);
		const auto &K = camData.K;
		const auto &R = camData.R;
		const auto &T = camData.T;

		mat3 KRinv = inverse(K * R);

		vec3 t = KRinv
				* (vec3(0, 0, frustumsLength) - K * T);
		transform = mat4(KRinv * frustumsLength);
		transform[3] = vec4(t, 1.0f);

		mat4 toPixelCoords = mat4(1.0f);
		toPixelCoords[0][0] = camData.width * 0.5f;
		toPixelCoords[1][1] = -camData.height * 0.5f;
		toPixelCoords[3][0] = camData.width * 0.5f;
		toPixelCoords[3][1] = camData.height * 0.5f;
		transform *= toPixelCoords;
		return camera.getProjectionViewMatrix() * transform;
	};

	glEnable(GL_DEPTH_TEST);

	quad.bind();
	quad.bindAttributes({0});
	quadShader.start();
	quadShader.loadInt("displayMode", ImageDisplayMode - 1);

	for (int i = 0; i < info.nbCameras; i++) {
		const auto &camData = info.cameras.at(i);
		const mat4 transform = make_transform(camData);
		quadShader.loadInt("viewpoint", i);
		quadShader.loadMat4("transform", transform);
		glDisable(GL_CULL_FACE);
		glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
		glEnable(GL_CULL_FACE);
	}

	quadShader.stop();

	quad.unbindAttributes({0});
	quad.unbind();

}

void Scene::renderVolume(Camera& camera){

	const ivec2 screen_size = camera.getFramebufferSize();
	if(!offscreen_render || offscreen_render->getWidth() != screen_size.x || offscreen_render->getHeight() != screen_size.y){
		allocate_img(offscreen_render, screen_size.x, screen_size.y, GL_RGBA32F);
	}
	const mat4 P = camera.getProjectionMatrix();
	const mat4 V = camera.getViewMatrix();

	const mat3 K = transpose(mat3(
			P[0][0]*screen_size.x/2, 					   0, screen_size.x/2,
									0, P[1][1]*screen_size.y/2, screen_size.y/2,
									0,                       0,       	    1));

	const mat3 GL_TO_CV = mat3(
			1, 0, 0,
			0, -1, 0,
			0, 0, -1);

	const mat3 R = GL_TO_CV * mat3(V);
	const vec3 T = GL_TO_CV * vec3(V[3]);

	ViewpointData viewpointData = {};
	viewpointData.K = K;
	viewpointData.R = R;
	viewpointData.T = T;
	viewpointData.width = screen_size.x;
	viewpointData.height = screen_size.y;
	viewpointData.dst = offscreen_render->getCudaSurfObj();
	viewpointData.mousePos = ivec2(camera.getMouseFramebufferCoords());
	std::random_device rd;
	viewpointData.seed = rd();

	checkCudaErrors(cudaGraphicsMapResources(1, &volume.density.getCudaResource()));
	timers[SPHERICAL_HARMONICS_FWD].start();
	SphericalHarmonics::PredictColors(viewpointData, volume.cudaData);
	timers[SPHERICAL_HARMONICS_FWD].stop();
	timers[RAYMARCHING_FORWARD].start();
	VolumeRendering::Render(viewpointData, volume.cudaData);
	timers[RAYMARCHING_FORWARD].stop();
	checkCudaErrors(cudaGraphicsUnmapResources(1, &volume.density.getCudaResource()));

	drawVolumeShader.start();
	drawVolumeShader.loadInt("DrawVolumeType", DrawVolumeType);
	drawVolumeShader.loadHandle("TexHandle", offscreen_render->getTextureHandle());
	quad.bind();
	quad.bindAttributes({0});
	glDisable(GL_CULL_FACE);
	glDisable(GL_DEPTH_TEST);
	glDepthMask(GL_FALSE);
	glDrawArrays(GL_TRIANGLE_STRIP, 0, 4);
	glDepthMask(GL_TRUE);
	glEnable(GL_CULL_FACE);
	glEnable(GL_DEPTH_TEST);
	quad.unbindAttributes({0});
	quad.unbind();
	drawVolumeShader.stop();
}

void Scene::initVolume(int resolution, int sh_order){

	losses = std::vector<float>(MAX_CAMERAS);
	iteration = 0;

	volume = Volume();
	volume.resolution = resolution;
	volume.SH_ORDER = SH_ORDER;

	const int N = resolution * resolution * resolution;
	const int K = (SH_ORDER + 1) * (SH_ORDER + 1);

	volume.density.storeData(nullptr, N, sizeof(float), 0, true, true, true);
	volume.density_grad.storeData(nullptr, N, sizeof(float), 0, true, true, true);
	volume.density_adam1.storeData(nullptr, N, sizeof(float), 0, true, true, true);
	volume.density_adam2.storeData(nullptr, N, sizeof(float), 0, true, true, true);
	
	volume.sh_coeffs.storeData(nullptr, 3*K*N, sizeof(__half), 0, true, true, true);
	volume.sh_coeffs_grad.storeData(nullptr, 3*K*N, sizeof(__half), 0, true, true, true);
	volume.sh_coeffs_adam1.storeData(nullptr, 3*K*N, sizeof(__half), 0, true, true, true);
	volume.sh_coeffs_adam2.storeData(nullptr, 3*K*N, sizeof(__half), 0, true, true, true);
	
	volume.voxels.storeData(nullptr, N, sizeof(Half4), 0, true, true, true);
	volume.voxels_grads.storeData(nullptr, N, sizeof(Half4), 0, true, true, true);

	volume.occupancy.storeData(nullptr, N / 64, sizeof(uint64_t), 0, true, true, true);

	volume.cudaData.density = CudaBuffer<float>::fromGLBuffer(volume.density);
	volume.cudaData.density_grad = CudaBuffer<float>::fromGLBuffer(volume.density_grad);
	volume.cudaData.density_adam1 = CudaBuffer<float>::fromGLBuffer(volume.density_adam1);
	volume.cudaData.density_adam2 = CudaBuffer<float>::fromGLBuffer(volume.density_adam2);

	volume.cudaData.sh_coeffs = CudaBuffer<__half>::fromGLBuffer(volume.sh_coeffs);
	volume.cudaData.sh_coeffs_grad = CudaBuffer<__half>::fromGLBuffer(volume.sh_coeffs_grad);
	volume.cudaData.sh_coeffs_adam1 = CudaBuffer<__half>::fromGLBuffer(volume.sh_coeffs_adam1);
	volume.cudaData.sh_coeffs_adam2 = CudaBuffer<__half>::fromGLBuffer(volume.sh_coeffs_adam2);
	
	volume.cudaData.voxels = CudaBuffer<Half4>::fromGLBuffer(volume.voxels);
	volume.cudaData.voxels_grads = CudaBuffer<Half4>::fromGLBuffer(volume.voxels_grads);

	volume.cudaData.occupancy = CudaBuffer<uint64_t>::fromGLBuffer(volume.occupancy);

	volume.cudaData.resolution = resolution;
	volume.cudaData.SH_ORDER = sh_order;

	for(int i=0; i<info.nbCameras; i++){
		auto& camData = info.cameras[i];
		const vec4 zero = vec4(0.0f);
		glClearTexImage(camData.render->getID(), 0, GL_RGBA, GL_FLOAT, &zero);
		glClearTexImage(camData.loss->getID(), 0, GL_RGBA, GL_FLOAT, &zero);
		glClearTexImage(camData.gradients->getID(), 0, GL_RGBA, GL_FLOAT, &zero);
		glClearTexImage(camData.depth->getID(), 0, GL_RGBA, GL_FLOAT, &zero);
	}

	checkCudaErrors(cudaGraphicsMapResources(1, &volume.density.getCudaResource()));
	timers[INIT].start();
	InitVolume::init(volume.cudaData);
	timers[INIT].stop();
	checkCudaErrors(cudaGraphicsUnmapResources(1, &volume.density.getCudaResource()));


}

void Scene::step(int batchsize){
	std::vector<int> cameras(info.nbCameras);
	std::iota(cameras.begin(), cameras.end(), 0);
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(cameras.begin(), cameras.end(), g);

    lastBatch = uvec4(0);
    for(int i=0; i<batchsize; i++){
    	lastBatch[cameras[i]/32] |= 1u << (cameras[i]%32);
	}
    std::vector<int> batch(cameras.begin(), cameras.begin()+batchsize);

	CudaBuffer<float> gpu_photo_losses = CudaBuffer<float>::allocate(BatchSize, "gpu_photo_losses");

	timers[ZERO_GRADS].start();
	volume.cudaData.density_grad.zero();
	volume.cudaData.sh_coeffs_grad.zero();
	volume.cudaData.voxels_grads.zero();
	timers[ZERO_GRADS].stop();
	
	CudaBufferSetupBoundsCheck();

	for(int i=0; i<batchsize; i++){
		const auto& camData = info.cameras.at(batch[i]);
		ViewpointData viewpointData = {};
		viewpointData.K = camData.K;
		viewpointData.R = camData.R;
		viewpointData.T = camData.T;
		viewpointData.width = camData.width;
		viewpointData.height = camData.height;
		viewpointData.dst = camData.render->getCudaSurfObj();
		viewpointData.loss_img = camData.loss->getCudaSurfObj();
		viewpointData.grad_img = camData.gradients->getCudaSurfObj();
		viewpointData.ground_truth = camData.texture->getCudaSurfObj();
		viewpointData.background = camData.background->getCudaSurfObj();
		viewpointData.depth_img = camData.depth->getCudaSurfObj();
		viewpointData.loss_accumulator = gpu_photo_losses.ptr + i;
		viewpointData.mousePos = ivec2(-1);
		viewpointData.seed = rd();

		timers[SPHERICAL_HARMONICS_FWD].start();
		SphericalHarmonics::PredictColors(viewpointData, volume.cudaData);
		timers[SPHERICAL_HARMONICS_FWD].stop();

		timers[RAYMARCHING_FORWARD].start();
		VolumeRendering::Render(viewpointData, volume.cudaData);
		timers[RAYMARCHING_FORWARD].stop();

		timers[PIXEL_DERIVATIVES].start();
		PhotometricLoss::compute(viewpointData, 1.0f, batchsize);
		timers[PIXEL_DERIVATIVES].stop();

		timers[RAYMARCHING_BACKWARD].start();
		VolumeRendering::Render_BWD(viewpointData, volume.cudaData, DepthReg);
		timers[RAYMARCHING_BACKWARD].stop();
		
		timers[SPHERICAL_HARMONICS_BWD].start();
		SphericalHarmonics::PredictColors_BWD(viewpointData, volume.cudaData);
		timers[SPHERICAL_HARMONICS_BWD].stop();
	}

	timers[VOXEL_DERIVATIVES].start();
	Smoothing::compute(volume.cudaData, SmoothReg);
	timers[VOXEL_DERIVATIVES].stop();

	timers[ADAM].start();
	ADAM::update(volume.cudaData, learningRate, adamBeta, iteration);
	timers[ADAM].stop();

	iteration++;

	const auto cpu_photo_losses = gpu_photo_losses.cpu();

	for(int i=0; i<batchsize; i++){
		losses.at(batch[i]) = cpu_photo_losses[i];
	}

}

void Scene::prepareUniforms(){
	const auto prepare_handle = [](texture_handle& handle, auto& ptr){
		handle = ptr ? texture_handle{ptr->getTextureHandle(), ptr->getImageHandle()} : texture_handle{};
	};
	const auto prepare_buff_handle = [](buffer_handle& handle, auto& buff){
		handle = buffer_handle{buff.getGLptr(), buff.getNumElements()};
	};

	SceneUniforms sceneUniforms = {};
	for(int i=0; i<info.nbCameras; i++){
		prepare_handle(sceneUniforms.images[i], info.cameras[i].texture);
		prepare_handle(sceneUniforms.backgrounds[i], info.cameras[i].background);
		prepare_handle(sceneUniforms.render_images[i], info.cameras[i].render);
		prepare_handle(sceneUniforms.loss_images[i], info.cameras[i].loss);
		prepare_handle(sceneUniforms.gradient_images[i], info.cameras[i].gradients);
		prepare_handle(sceneUniforms.depth_images[i], info.cameras[i].depth);

		const auto& camData = info.cameras.at(i);
		sceneUniforms.K[i] = mat4(camData.K);
		sceneUniforms.R[i] = mat4(camData.R);
		sceneUniforms.T[i] = vec4(camData.T, 1.0f);
	}

	prepare_buff_handle(sceneUniforms.density, volume.density);
	prepare_buff_handle(sceneUniforms.density_grad, volume.density_grad);
	prepare_buff_handle(sceneUniforms.density_adam1, volume.density_adam1);
	prepare_buff_handle(sceneUniforms.density_adam2, volume.density_adam2);

	prepare_buff_handle(sceneUniforms.sh_coeffs, volume.sh_coeffs);
	prepare_buff_handle(sceneUniforms.sh_coeffs_grad, volume.sh_coeffs_grad);
	prepare_buff_handle(sceneUniforms.sh_coeffs_adam1, volume.sh_coeffs_adam1);
	prepare_buff_handle(sceneUniforms.sh_coeffs_adam2, volume.sh_coeffs_adam2);

	prepare_buff_handle(sceneUniforms.voxels, volume.voxels);
	prepare_buff_handle(sceneUniforms.voxels_grads, volume.voxels_grads);

	prepare_buff_handle(sceneUniforms.occupancy, volume.occupancy);

	sceneUniforms.resolution = volume.resolution;
	sceneUniforms.SH_ORDER = volume.SH_ORDER;
	sceneUniforms.padding0 = 0;
	sceneUniforms.padding1 = 0;

	sceneUniformsBuffer.storeData(&sceneUniforms, 1, sizeof(SceneUniforms), 0);
	glBindBufferBase(GL_UNIFORM_BUFFER, 0, sceneUniformsBuffer.getID());
}
