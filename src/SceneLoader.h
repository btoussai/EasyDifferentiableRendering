/*
 * SceneLoader.h
 *
 *  Created on: 10 août 2023
 *      Author: Briac
 */

#ifndef SRC_SCENELOADER_H_
#define SRC_SCENELOADER_H_

#include <string>
#include <unordered_map>
#include <functional>

#include "CPUData.h"

class SceneLoader {
public:
	static SceneInfo load(
			const std::string &sceneConfigFilepath,
			const std::string sequencefilepath,
			const std::string calibrationfilepath);
	static bool loadHeaders(
			const std::function<void(std::unordered_map<std::string, std::string>&)>& replacements);
};

#endif /* SRC_SCENELOADER_H_ */
