#ifndef SRC_CUDAGRID_CUH
#define SRC_CUDAGRID_CUH

#include "RenderingBase/Texture2D.h"
#include "RenderingBase/CudaBuffer.cuh"

#include "glm/vec2.hpp"
#include "glm/vec3.hpp"
#include "glm/mat3x3.hpp"

const int MAX_SH_COEFFS = 16;
struct CudaGridData{
    // Cubic 3D grid with given resolution
    int resolution;
    int SH_ORDER; // 0, 1, 2 or 3

    // Tensors with shape [N], with N = resolution^3.
    CudaBuffer<float> density;
    CudaBuffer<float> density_grad;
    CudaBuffer<float> density_adam1;
    CudaBuffer<float> density_adam2;

    // Tensors with shape [3][K][N], with K = (SH_ORDER+1)² the number of SH coeffs
    CudaBuffer<__half> sh_coeffs;
    CudaBuffer<__half> sh_coeffs_grad;
    CudaBuffer<__half> sh_coeffs_adam1;
    CudaBuffer<__half> sh_coeffs_adam2;

    // Tensors with shape [N][4]
    CudaBuffer<Half4> voxels; // 3D array containing tuples (r, g, b, density).
    CudaBuffer<Half4> voxels_grads; // 3D array containing gradients.

    CudaBuffer<uint64_t> occupancy;
};

struct ViewpointData{
    glm::mat3 K; 
    glm::mat3 R; 
    glm::vec3 T;
    int width; 
    int height; 
    cudaSurfaceObject_t dst; // (r, g, b, transmittance)
    
    cudaSurfaceObject_t ground_truth;
    cudaSurfaceObject_t background;
    cudaSurfaceObject_t loss_img;
    cudaSurfaceObject_t grad_img;
    cudaSurfaceObject_t depth_img;

    float* loss_accumulator;
    glm::ivec2 mousePos;
    uint64_t seed;
};

__device__ inline float sigmoid(float x){
    return __expf(x) / (__expf(x) + 1.0f);
}
__device__ inline float d_sigmoid(float y){
    return y * (1.0f - y);
}
__device__ inline float softplus(float x){
    return __logf(__expf(x) + 1.0f);
}
__device__ inline float d_softplus(float y){
    return 1.0f - __expf(-y);
}


#endif // SRC_CUDAGRID_CUH