/*
 * CPUData.h
 *
 *  Created on: 10 août 2023
 *      Author: Briac
 */

#ifndef SRC_CPUDATA_H_
#define SRC_CPUDATA_H_

#include <string>
#include <vector>

#include "glm/glm.hpp"
#include "RenderingBase/Texture2D.h"
#include "../resources/shaders/common/GPUData.h"

typedef std::unique_ptr<Texture2D> TexturePtr;

struct CameraInfo{
	int ID = 0;
	std::string path;
	std::string fileformat;
	int width = 0;
	int height = 0;
	glm::mat3 K;
	glm::mat3 R;
	glm::vec3 T;

	TexturePtr texture;            // ground truth image
	TexturePtr background;         // ground truth background

	TexturePtr render;             // tuple (rgb, transmittance) of the volumetric rendering
	TexturePtr loss;               // per pixel loss value
	TexturePtr gradients;          // per pixel gradients
	TexturePtr depth;			   // per pixel expected depth

	CameraInfo() = default;
	CameraInfo(int id, std::string path, std::string fileNameFormat);
	virtual ~CameraInfo();

	CameraInfo(const CameraInfo&);
	CameraInfo& operator=(const CameraInfo&);

	glm::vec2 getImageSize() const;

};

struct SceneInfo{
	std::vector<CameraInfo> cameras;
	int nbCameras;
	std::string sceneDir;
};

#endif /* SRC_CPUDATA_H_ */
