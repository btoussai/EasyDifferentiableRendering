#include "SphericalHarmonics.cuh"
#include "Common.cuh"

using namespace glm;

__global__ void sh_kernel_fwd(ViewpointData viewpointData, CudaGridData gridData){

    const int n = threadIdx.x + blockIdx.x * blockDim.x;
    
    if(n >= gridData.density.numElements){
        return;
    }

    const bool valid = testVoxelOccupancy(gridData, n);
    if(!valid){
        return;
    }

    const int R = gridData.resolution;
    const ivec3 uvw = getVoxelCoordFromIndex(n, R);
    const float invRes = 1.0f / float(R);
    const vec3 camPos = -(transpose(viewpointData.R) * viewpointData.T);
    const vec3 voxel_pos = (vec3(uvw) + 0.5f) * invRes * 2.0f - 1.0f;

    const vec3 toCam = normalize(camPos - voxel_pos);
    const float x = toCam.x, y = toCam.y, z = toCam.z;

    const int K = (gridData.SH_ORDER + 1) * (gridData.SH_ORDER + 1);
    const int N = R * R * R;

    vec3 color = vec3(0.0f);

    #pragma unroll
    for(int c = 0; c < 3; c++){

        float val = gridData.sh_coeffs.load(c * K * N + 0 * N + n);

        if(gridData.SH_ORDER >= 1){
            val += (float)gridData.sh_coeffs.load(c * K * N + 1 * N + n) * x;
            val += (float)gridData.sh_coeffs.load(c * K * N + 2 * N + n) * y;
            val += (float)gridData.sh_coeffs.load(c * K * N + 3 * N + n) * z;
        }

        if(gridData.SH_ORDER >= 2){
            val += (float)gridData.sh_coeffs.load(c * K * N + 4 * N + n) * (x*y);
            val += (float)gridData.sh_coeffs.load(c * K * N + 5 * N + n) * (y*z);
            val += (float)gridData.sh_coeffs.load(c * K * N + 6 * N + n) * (3.0f*z*z - 1.0f);
            val += (float)gridData.sh_coeffs.load(c * K * N + 7 * N + n) * (x*z);
            val += (float)gridData.sh_coeffs.load(c * K * N + 8 * N + n) * (x*x-y*y);
        }

        if(gridData.SH_ORDER >= 3){
            val += (float)gridData.sh_coeffs.load(c * K * N + 9 * N + n) * y * (3.0f * x*x - y*y);
            val += (float)gridData.sh_coeffs.load(c * K * N + 10 * N + n) * (x*y*z);
            val += (float)gridData.sh_coeffs.load(c * K * N + 11 * N + n) * y * (5.0f*z*z - 1.0f);
            val += (float)gridData.sh_coeffs.load(c * K * N + 12 * N + n) * z * (5.0f*z*z - 3.0f);
            val += (float)gridData.sh_coeffs.load(c * K * N + 13 * N + n) * x * (5.0f*z*z - 1.0f);
            val += (float)gridData.sh_coeffs.load(c * K * N + 14 * N + n) * z * (x*x - y*y);
            val += (float)gridData.sh_coeffs.load(c * K * N + 15 * N + n) * x * (x*x - 3.0f*y*y);
        }

        color[c] = sigmoid(val);
    }

    const float density = gridData.density.load(n);
    gridData.voxels.store(n, Half4(vec4(color, density)));

}

__device__ inline void BufferAdd(CudaBuffer<float>& buffer, const int n, float v){
    v += buffer.load(n);
    buffer.store(n, v);
}

__device__ inline void BufferAdd(CudaBuffer<__half>& buffer, const int n, float v){
    v += (float)buffer.load(n);
    buffer.store(n, v);
}

__global__ void sh_kernel_bwd(ViewpointData viewpointData, CudaGridData gridData){

    const int n = threadIdx.x + blockIdx.x * blockDim.x;
    
    if(n >= gridData.density.numElements){
        return;
    }

    const bool valid = testVoxelOccupancy(gridData, n);
    if(!valid){
        return;
    }
    
    const int R = gridData.resolution;
    const ivec3 uvw = getVoxelCoordFromIndex(n, R);
    const float invRes = 1.0f / float(R);
    const vec3 camPos = -(transpose(viewpointData.R) * viewpointData.T);
    const vec3 voxel_pos = (vec3(uvw) + 0.5f) * invRes * 2.0f - 1.0f;

    const vec3 toCam = normalize(camPos - voxel_pos);
    const float x = toCam.x, y = toCam.y, z = toCam.z;

    const int K = (gridData.SH_ORDER + 1) * (gridData.SH_ORDER + 1);
    const int N = R * R * R;
    
    const vec4 grad = gridData.voxels_grads.load(n).toVec4();
    const vec4 val = gridData.voxels.load(n).toVec4();
    BufferAdd(gridData.density_grad, n, grad.w);

    vec3 color = vec3(0.0f);

    #pragma unroll
    for(int c = 0; c < 3; c++){
        const float d_val = grad[c] * d_sigmoid(val[c]);

        BufferAdd(gridData.sh_coeffs_grad, c * K * N + 0 * N + n, d_val);

        if(gridData.SH_ORDER >= 1){
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 1 * N + n, d_val * x);
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 2 * N + n, d_val * y);
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 3 * N + n, d_val * z);
        }

        if(gridData.SH_ORDER >= 2){
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 4 * N + n, d_val * (x*y));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 5 * N + n, d_val * (y*z));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 6 * N + n, d_val * (3.0f*z*z - 1.0f));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 7 * N + n, d_val * (x*z));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 8 * N + n, d_val * (x*x-y*y));
        }

        if(gridData.SH_ORDER >= 3){
            BufferAdd(gridData.sh_coeffs_grad, c * K * N +  9 * N + n, d_val * y * (3.0f * x*x - y*y));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 10 * N + n, d_val * (x*y*z));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 11 * N + n, d_val * y * (5.0f*z*z - 1.0f));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 12 * N + n, d_val * z * (5.0f*z*z - 3.0f));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 13 * N + n, d_val * x * (5.0f*z*z - 1.0f));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 14 * N + n, d_val * z * (x*x - y*y));
            BufferAdd(gridData.sh_coeffs_grad, c * K * N + 15 * N + n, d_val * x * (x*x - 3.0f*y*y));
        }
    }

}

void SphericalHarmonics::PredictColors(ViewpointData& viewpointData, CudaGridData& gridData){

    sh_kernel_fwd<<<(gridData.density.numElements + 255) / 256, 256>>>(viewpointData, gridData);
    CudaBufferProcessBoundsCheckErrors();

}

void SphericalHarmonics::PredictColors_BWD(ViewpointData& viewpointData, CudaGridData& gridData){

    sh_kernel_bwd<<<(gridData.density.numElements + 255) / 256, 256>>>(viewpointData, gridData);
    CudaBufferProcessBoundsCheckErrors();
        
}