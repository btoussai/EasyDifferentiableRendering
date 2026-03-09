#include "PhotometricLoss.cuh"
#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

using namespace glm;
namespace cg = cooperative_groups;

__device__ inline vec4 toVec4(float4 v){
    return vec4(v.x, v.y, v.z, v.w);
}

__device__ inline float4 toFloat4(vec4 v){
    return make_float4(v.x, v.y, v.z, v.w);
}
__device__ inline vec4 toVec4(uchar4 v){
    return vec4(v.x, v.y, v.z, v.w) / 255.0f;
}

__global__ void photometric_loss_kernel(ViewpointData viewpointData, float LossStrength, int BatchSize){

    const int x = threadIdx.x + blockIdx.x * blockDim.x;
    const int y = threadIdx.y + blockIdx.y * blockDim.y;
    const ivec2 coord = ivec2(x, y);

    float loss = 0.0f;

    if(x < viewpointData.width && y < viewpointData.height){
        
        const vec4 pixel = toVec4(surf2Dread<float4>(viewpointData.dst, x*sizeof(float4), y));
        const vec3 gt_color = vec3(toVec4(surf2Dread<uchar4>(viewpointData.ground_truth, x*sizeof(uchar4), y)));
        const vec3 bg_color = vec3(toVec4(surf2Dread<uchar4>(viewpointData.background, x*sizeof(uchar4), y)));
        
        const float Tinf = pixel.w; // transmittance
        const vec3 Cinf = vec3(pixel);
        const vec3 rendered_color = Cinf + Tinf * bg_color;
        
        const float L2Loss = dot(rendered_color - gt_color, rendered_color - gt_color); // l2 photometric loss
        // const vec3 dLoss_dCinf = 10.0f * (rendered_color - gt_color) * inversesqrt(dot(gt_color, gt_color) + 1.0E-4f);
        const vec3 dLoss_dCinf = 10.0f * (rendered_color - gt_color);
        const float dLoss_dTinf = dot(dLoss_dCinf, bg_color);
        
        loss = L2Loss;
        
        // normalize by the batch size
        const vec4 grad = vec4(dLoss_dCinf, dLoss_dTinf) / float(BatchSize);
        
        // write the per-pixel loss and gradient
        surf2Dwrite<float>(L2Loss, viewpointData.loss_img, x*sizeof(float), y);
        surf2Dwrite<float4>(toFloat4(grad), viewpointData.grad_img, x*sizeof(float4), y);
    }

    cg::thread_block block = cg::this_thread_block();
    auto tile = cg::tiled_partition<32>(block);
    const float sum = cg::reduce(tile, loss, cg::plus<float>());

    if(tile.thread_rank() == 0){
        atomicAdd(viewpointData.loss_accumulator, sum);
    }

}

void PhotometricLoss::compute(ViewpointData& viewpointData, float LossStrength, int BatchSize){

    const ivec2 groups = ivec2(viewpointData.width + 15, viewpointData.height + 15) / 16;
    photometric_loss_kernel<<<dim3(groups.x, groups.y), dim3(16,16)>>>(viewpointData, LossStrength, BatchSize);
    CudaBufferProcessBoundsCheckErrors();
    
}