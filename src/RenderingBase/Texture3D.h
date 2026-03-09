#ifndef SPARSEVOXRECON_Texture3D_H
#define SPARSEVOXRECON_Texture3D_H

#include "../opengl_loader/glad/glad.h"
#include <cuda_gl_interop.h>
#include <cstdint>
#include <string>
#include <functional>
#include <memory>

#include "GLIntrospection.h"
#include "CudaIntrospection.cuh"
#include "CudaGLinterop.h"
#include "helper_cuda.h"

#include "../glm/vec3.hpp"

class Texture3D {
public:

    explicit Texture3D(
            int width,
            int height,
            int depth,
            GLenum internalFormat,
            GLenum format,
            GLenum type, 
            void* ptr,
            bool clear=false, 
            bool useCudaGLinterop=false, 
            bool makeResident=true) 
        {

            this->width = width;
            this->height = height;
            this->depth = depth;
            this->internalFormat = internalFormat;

            glCreateTextures(GL_TEXTURE_3D, 1, &ID);
            GLIntrospection::addTexture(ID);
            glTextureStorage3D(ID, 1, internalFormat, width, height, depth);
            if (clear) {
                glClearTexImage(ID, 0, format, type, ptr);
            } else if (ptr) {
                glTextureSubImage3D(ID, 0, 0, 0, 0, width, height, depth, format, type, ptr);
            }

            // setFilter(GL_NEAREST, GL_NEAREST);
            // setWrapMode(GL_CLAMP_TO_EDGE);

            if (useCudaGLinterop) {
                cuda_handle = CudaGLInterop::registerImage(ID, GL_TEXTURE_3D);
                checkCudaErrors(cudaGraphicsMapResources(1, &cuda_handle));
                cudaResourceDesc resDesc;
                memset(&resDesc, 0, sizeof(resDesc));
                resDesc.resType = cudaResourceTypeArray;
                cudaArray_t array = nullptr;
                checkCudaErrors(cudaGraphicsSubResourceGetMappedArray(&array, cuda_handle, 0, 0));
                resDesc.res.array.array = array;
                checkCudaErrors(cudaCreateSurfaceObject(&surfObj, &resDesc));
                checkCudaErrors(cudaGraphicsUnmapResources(1, &cuda_handle));
            } else {
                cuda_handle = nullptr;
            }

            makeBindless();
            if (makeResident) {
                makeHandlesResident(true);
            }
        }


    virtual ~Texture3D(){}

    Texture3D(Texture3D&&) = delete;
    Texture3D& operator=(Texture3D&&) = delete;

    Texture3D(const Texture3D&) = delete;
    Texture3D& operator=(const Texture3D&) = delete;

    GLuint getID() const{ return ID; }
    cudaSurfaceObject_t getCudaSurfObj() const{ return surfObj; }
    cudaTextureObject_t getCudaTexObj() const{ return texObj; }
    
    uint64_t getImageHandle() const{ return image_handle; }
    uint64_t getTextureHandle() const{ return tex_handle; }

    void makeBindless() {
        tex_handle = glGetTextureHandleARB(ID);
        image_handle = glGetImageHandleARB(ID, 0, false, 0, internalFormat);
    }

    void makeHandlesResident(bool resident) {
        makeTextureHandleResident(resident);
        makeImageHandleResident(resident, GL_READ_WRITE);
    }

    void makeTextureHandleResident(bool resident) {
        if (resident) {
            glMakeTextureHandleResidentARB(tex_handle);
        } else {
            glMakeTextureHandleNonResidentARB(tex_handle);
        }
    }

    void makeImageHandleResident(bool resident, GLenum access) {
        if (resident) {
            glMakeImageHandleResidentARB(image_handle, access);
        } else {
            glMakeImageHandleNonResidentARB(image_handle);
        }
    }


    int getWidth() const{ return width; }
    int getHeight() const{ return height; }
    int getDepth() const{ return depth; }

    glm::ivec3 getDims() const { return glm::ivec3(width, height, depth); }

    size_t memUsage() const{
        return size_t(width * height * depth) * GLIntrospection::getBytesPerTexel(internalFormat);;
    }

private:
    GLuint ID = 0;
    int width=0;
    int height=0;
    int depth=0;
    GLenum wrapMode = GL_CLAMP_TO_EDGE;
    GLenum minFilter = GL_NEAREST;
    GLenum magFilter = GL_NEAREST;
    GLenum internalFormat = 0;

    uint64_t tex_handle = 0;
    uint64_t image_handle = 0;

    bool useCudaGLinterop = false;
    cudaGraphicsResource_t cuda_handle = nullptr;
    cudaSurfaceObject_t surfObj = 0;
    cudaTextureObject_t texObj = 0;

};


#endif //SPARSEVOXRECON_Texture3D_H
