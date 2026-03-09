/*
 * CPUData.cpp
 *
 *  Created on: 10 août 2023
 *      Author: Briac
 */

#include "CPUData.h"

CameraInfo::CameraInfo(int id, std::string path, std::string fileNameFormat) :
	ID(id),
	path(path),
	fileformat(fileNameFormat)
{
}

CameraInfo::~CameraInfo(){

}


CameraInfo::CameraInfo(const CameraInfo& other) :
	ID(other.ID),
	path(other.path),
	fileformat(other.fileformat),
	width(other.width),
	height(other.height),
	K(other.K),
	R(other.R),
	T(other.T),
	texture(nullptr),
	background(nullptr)

{

}

CameraInfo& CameraInfo::operator=(const CameraInfo& other) {
	this->ID=other.ID;
	this->path=other.path;
	this->fileformat=other.fileformat;
	this->width=other.width;
	this->height=other.height;
	this->K=other.K;
	this->R=other.R;
	this->T=other.T;
	this->texture=nullptr;
	this->background=nullptr;

	return *this;
}

glm::vec2 CameraInfo::getImageSize() const{
	return glm::vec2(width, height);
}
