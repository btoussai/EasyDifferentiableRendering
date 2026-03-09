/*
 * SceneLoader.cpp
 *
 *  Created on: 10 août 2023
 *      Author: Briac
 */

#include "SceneLoader.h"

#include "tinyxml2/tinyxml2.h"
using namespace tinyxml2;

#include <regex>
#include <fstream>
#include <cstring>
#include <iostream>
#include <sstream>
#include <filesystem>

#include "glm/glm.hpp"
#include "RenderingBase/GLShaderLoader.h"

using namespace glm;

inline std::string writeVec3(vec3 v) {
	std::stringstream ss;
	ss <<v.x <<" " <<v.y <<" " <<v.z;
	return ss.str();
}
inline std::string writeMat3(mat3 m) {
	std::stringstream ss;
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			ss << m[j][i] <<" ";
		}
	}
	return ss.str();
}
inline glm::vec3 readVec3(const char *str) {
	std::stringstream ss(str);
	glm::vec3 v;
	ss >> v.x >> v.y >> v.z;
	return v;
}
static inline glm::mat3 readMat3(const char *str) {
	std::stringstream ss(str);
	glm::mat3 m;
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			ss >> m[j][i];
		}
	}
	return m;
}

SceneInfo SceneLoader::load(
		const std::string &sceneConfigFilepath,
		std::string sequencefilepath,
		std::string calibrationfilepath){

	SceneInfo sequenceInfo;

	const auto folder = std::filesystem::path(sceneConfigFilepath).parent_path();

	sequencefilepath = folder.string() + "/" + sequencefilepath;
	calibrationfilepath = folder.string() + "/" + calibrationfilepath;

	{
		XMLDocument doc;
		doc.LoadFile(sequencefilepath.c_str());

		const XMLElement *video = doc.RootElement();

		if (!video) {
			throw "Couldn't read " + sequencefilepath;
		}

		const XMLElement *information = video->FirstChildElement("Information");

		sequenceInfo.nbCameras = std::atoi(information->Attribute("nbCamera"));
		sequenceInfo.cameras.reserve(sequenceInfo.nbCameras);

		const XMLElement *camera = information->NextSiblingElement("Camera");
		while (camera) {
			int id = std::atoi(camera->Attribute("id"));
			std::string path = folder.string() + "/" + camera->Attribute("path");
			std::string fileNameFormat = camera->Attribute("fileNameFormat");
			sequenceInfo.cameras.emplace_back(CameraInfo{id, path, fileNameFormat});
			camera = camera->NextSiblingElement("Camera");
		}

		std::cout << "Read scene file " << sequencefilepath << " with "
				<< sequenceInfo.nbCameras << " cameras." << std::endl;

		if(sequenceInfo.nbCameras > MAX_CAMERAS){
			throw "Error, at most " + std::to_string(MAX_CAMERAS) + " are supported.";
		}

		sequenceInfo.sceneDir =
				std::filesystem::path(sequencefilepath).parent_path().string();
	}

	{
		XMLDocument doc;
		doc.LoadFile(calibrationfilepath.c_str());
		const XMLElement *CalibrationResult = doc.RootElement();
		if (!CalibrationResult) {
			throw "Couldn't read " + calibrationfilepath;
		}

		const XMLElement *information = CalibrationResult->FirstChildElement(
				"Information");

		bool error = false;
		error |= sequenceInfo.nbCameras != std::atoi(information->Attribute("nbCamera"));
//		if (information->FindAttribute("units") != nullptr) {
//			error |= std::string("mm") != information->Attribute("units");
//		} else {
//			std::cout << "No units were specified, assuming mm" << std::endl;
//		}
//		if (information->FindAttribute("up") != nullptr) {
//			error |= std::string("+z") != information->Attribute("up");
//		} else {
//			std::cout << "No up vector given, assuming up == +z." << std::endl;
//		}
		if (error) {
			throw std::string("Error while reading ") + sequencefilepath;
		}
		const XMLElement *camera = information->NextSiblingElement("Camera");
		int n = 0;
		while (camera) {
			CameraInfo &camInfo = sequenceInfo.cameras.at(n);

			int id = std::atoi(camera->Attribute("id"));
			if (id != camInfo.ID) {
				throw std::string("Error while reading ") + sequencefilepath;
			}

			camInfo.width = std::atoi(camera->Attribute("width"));
			camInfo.height = std::atoi(camera->Attribute("height"));

			const XMLElement *eK = camera->FirstChildElement("K");
			const XMLElement *eDistortion = camera->FirstChildElement(
					"Distortion");
			const XMLElement *eR = camera->FirstChildElement("R");
			const XMLElement *eT = camera->FirstChildElement("T");

			const XMLAttribute* attribModel = eDistortion->FindAttribute("model");

			camInfo.K = readMat3(eK->GetText());
			camInfo.R = readMat3(eR->GetText());
			camInfo.T = readVec3(eT->GetText());

			const mat3 rot = mat3(vec3(1, 0, 0), vec3(0, 0, +1), vec3(0, -1, 0));

			camInfo.R *= rot;

			camera = camera->NextSiblingElement("Camera");
			n++;
		}

		std::cout << "Read calibration file " << calibrationfilepath << " with "
				<< sequenceInfo.nbCameras << " cameras." << std::endl;
	}

	return sequenceInfo;
}

bool SceneLoader::loadHeaders(
		const std::function<void(std::unordered_map<std::string, std::string>&)>& replacements){

	std::unordered_map<std::string, std::string> m;
	replacements(m);

	// glsl syntax hacks
	m["___flat"] = "flat";
	m["___out"] = "out";
	m["___in"] = "in";
	m["___inout"] = "inout";
	m["___discard"] = "discard";
	m["//--"] = "";
	m["/\\*--"] = "";
	m["--\\*/"] = "";

	m["#include"] = "";
	m["\\bstatic\\b"] = "";
	m["\\binline\\b"] = "";
	m["__UNKOWN_SIZE"] = "";


	std::string regex_str = "";
	for(const auto& [s, d] : m){
		if(regex_str.size() > 0){
			regex_str += "|" + s;
		}else{
			regex_str += s;
		}
	}

	std::regex re = std::regex(regex_str);

	std::vector<std::string> headers;

	headers.push_back("resources/shaders/common/GLSLDefines.h");
	headers.push_back("resources/shaders/common/HandleTypes.h");
	headers.push_back("resources/shaders/common/GL_GPUData.h");

	GLShaderLoader::instance->loadHeaders(headers, m, re);

	return true;
}
