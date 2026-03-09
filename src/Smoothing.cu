#include "Smoothing.cuh"
#include "Common.cuh"

using namespace glm;

__device__ inline float getDensity(CudaBuffer<float>& densities, ivec3 coords, int R){
	coords = clamp(coords, ivec3(0), ivec3(R-1));
    return densities.load(getVoxelIndex(coords, R));
}

__device__ inline float getSHCoeff(CudaBuffer<__half>& sh_coeffs, ivec3 coords, int k, int c, int R, int K, int N){
	coords = clamp(coords, ivec3(0), ivec3(R-1));
    return sh_coeffs.load(c * K * N + k * N + getVoxelIndex(coords, R));
}

__global__ void smoothing_densities_kernel(CudaGridData gridData, float SmoothingStrength){

    const int x = threadIdx.x + blockIdx.x * blockDim.x;
    const int y = threadIdx.y + blockIdx.y * blockDim.y;
    const int z = threadIdx.z + blockIdx.z * blockDim.z;
    const ivec3 coord = ivec3(x, y, z);

    const int R = gridData.resolution;
    if(any(greaterThanEqual(coord, ivec3(R)))){
        return;
    }

    const float v = getDensity(gridData.density, coord, R);
	const vec3 a = vec3(
            getDensity(gridData.density, coord + ivec3(+1,0,0), R),
            getDensity(gridData.density, coord + ivec3(0,+1,0), R),
            getDensity(gridData.density, coord + ivec3(0,0,+1), R)
        );
    const vec3 b = vec3(
            getDensity(gridData.density, coord + ivec3(-1,0,0), R),
            getDensity(gridData.density, coord + ivec3(0,-1,0), R),
            getDensity(gridData.density, coord + ivec3(0,0,-1), R)
        );

    const vec3 d2 = a + b - 2.0f * v; // Second order derivatives
	const float laplacian = d2.x+d2.y+d2.z;

    float grad = gridData.density_grad.load(getVoxelIndex(coord, R));
    grad += -laplacian * SmoothingStrength;
    gridData.density_grad.store(getVoxelIndex(coord, R), grad);

}

__global__ void smoothing_sh_coeffs_kernel(CudaGridData gridData, float SmoothingStrength, int k, int c, int K, int N){

    const int x = threadIdx.x + blockIdx.x * blockDim.x;
    const int y = threadIdx.y + blockIdx.y * blockDim.y;
    const int z = threadIdx.z + blockIdx.z * blockDim.z;
    const ivec3 coord = ivec3(x, y, z);

    const int R = gridData.resolution;
    if(any(greaterThanEqual(coord, ivec3(R)))){
        return;
    }

    const bool valid = testVoxelOccupancy(gridData, coord);
	if(!valid) return;

    const float v = getSHCoeff(gridData.sh_coeffs, coord, k, c, R, K, N);
	const vec3 a = vec3(
            getSHCoeff(gridData.sh_coeffs, coord + ivec3(+1,0,0), k, c, R, K, N),
            getSHCoeff(gridData.sh_coeffs, coord + ivec3(0,+1,0), k, c, R, K, N),
            getSHCoeff(gridData.sh_coeffs, coord + ivec3(0,0,+1), k, c, R, K, N)
        );
    const vec3 b = vec3(
            getSHCoeff(gridData.sh_coeffs, coord + ivec3(-1,0,0), k, c, R, K, N),
            getSHCoeff(gridData.sh_coeffs, coord + ivec3(0,-1,0), k, c, R, K, N),
            getSHCoeff(gridData.sh_coeffs, coord + ivec3(0,0,-1), k, c, R, K, N)
        );

    const vec3 d2 = a + b - 2.0f * v; // Second order derivatives
	const float laplacian = d2.x+d2.y+d2.z;

    float grad = gridData.sh_coeffs_grad.load(c * K * N + k * N + getVoxelIndex(coord, R));
    grad += -laplacian * SmoothingStrength;
    gridData.sh_coeffs_grad.store(c * K * N + k * N + getVoxelIndex(coord, R), grad);

}


void Smoothing::compute(CudaGridData& gridData, float SmoothingStrength){

    const int groups = (gridData.resolution + 3) / 4; 
    smoothing_densities_kernel<<<dim3(groups, groups, groups), dim3(4, 4, 4)>>>(gridData, SmoothingStrength);
    CudaBufferProcessBoundsCheckErrors();
        
    const int K = (gridData.SH_ORDER+1) * (gridData.SH_ORDER+1);
    const int N = gridData.density.numElements;
    for(int c = 0; c < 3; c++){
        for(int k = 0; k < K; k++){
            smoothing_sh_coeffs_kernel<<<dim3(groups, groups, groups), dim3(4, 4, 4)>>>(gridData, SmoothingStrength, k, c, K, N);
            CudaBufferProcessBoundsCheckErrors();
        }
    }

}