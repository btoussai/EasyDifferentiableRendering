#include "Adam.cuh"
#include "Common.cuh"

using namespace glm;

__global__ void density_adam_kernel(CudaGridData gridData, float learningRate, glm::vec2 beta, glm::vec2 bias){
    const int N = threadIdx.x + blockIdx.x * blockDim.x;

    if(N >= gridData.density.numElements){
        return;
    }

	float voxel  = gridData.density.load(N);
	float grad   = gridData.density_grad.load(N);
	float adam_g1 = gridData.density_adam1.load(N);
	float adam_g2 = gridData.density_adam2.load(N);

	// update the gradients' history
	adam_g1 = lerp(grad, adam_g1, beta.x);
	// we apply a square root so that g2's magnitude isn't too small
	adam_g2 = sqrt(lerp(grad*grad, adam_g2*adam_g2, beta.y));

	adam_g1 = clamp(adam_g1, -1.0f, 1.0f);
	adam_g2 = clamp(adam_g2, 0.0f, 1.0f);

	float delta = learningRate * adam_g1 * bias.x * rsqrt(adam_g2 * adam_g2 * bias.y + 1.0E-8f); // square g2 since we took the square root above
	// delta = clamp(delta, -0.01f, +0.01f); // clip the gradients

	voxel -= delta; // update the voxels
	voxel = clamp(voxel, -10.0f, +10.0f); // clamp the voxel values to a sane range.

    gridData.density.store(N, voxel);
    gridData.density_adam1.store(N, adam_g1);
    gridData.density_adam2.store(N, adam_g2);
}

__global__ void eval_occupancy_kernel(CudaGridData gridData){

	const int B = (threadIdx.x + blockIdx.x * blockDim.x) / 64;
	const int R = gridData.resolution;
	const ivec3 uvw = uncoil3D(threadIdx.x % 64, 4) + uncoil3D(B, R/4) * 4;

	if(B >= gridData.density.numElements / 64){
		return;
	}
	
	if(any(greaterThanEqual(uvw, ivec3(R)))){
		return;
	}

	const float threshold = -4.0f;
	int valid = 0;
	for(int i=0; i<8; i++){
		const ivec3 offset = uncoil3D(i, 2);
		const ivec3 lookup = min(uvw + offset, ivec3(R-1));
		valid += gridData.density.load(getVoxelIndex(lookup, R)) > threshold;
	}

	const uint m = __ballot_sync(0xFFFFFFFFu, valid > 0);

	if(threadIdx.x % 32 == 0)
		convertCudaBuffer<uint64_t, uint>(gridData.occupancy).store(2*B+(threadIdx.x/32)%2, m);

}

__global__ void sh_coeffs_adam_kernel(CudaGridData gridData, float learningRate, glm::vec2 beta, glm::vec2 bias){
    const int n = threadIdx.x + blockIdx.x * blockDim.x;

    if(n >= gridData.sh_coeffs.numElements){
        return;
    }

	const int N = gridData.density.numElements;
	const int K = (gridData.SH_ORDER + 1) * (gridData.SH_ORDER + 1);
	const bool valid = testVoxelOccupancy(gridData, n % N);
	if(!valid){
		gridData.sh_coeffs.store(n, 0.0f);
		gridData.sh_coeffs_adam1.store(n, 0.0f);
		gridData.sh_coeffs_adam2.store(n, 0.0f);
	}

	float voxel   = gridData.sh_coeffs.load(n);
	float grad    = gridData.sh_coeffs_grad.load(n);
	float adam_g1 = gridData.sh_coeffs_adam1.load(n);
	float adam_g2 = gridData.sh_coeffs_adam2.load(n);

	// update the gradients' history
	adam_g1 = lerp(grad, adam_g1, beta.x);
	// we apply a square root so that g2's magnitude isn't too small
	adam_g2 = sqrt(lerp(grad*grad, adam_g2*adam_g2, beta.y));

	adam_g1 = clamp(adam_g1, -1.0f, 1.0f);
	adam_g2 = clamp(adam_g2, 0.0f, 1.0f);

	float delta = learningRate * adam_g1 * bias.x * rsqrt(adam_g2 * adam_g2 * bias.y + 1.0E-8f); // square g2 since we took the square root above
	// delta = clamp(delta, -0.01f, +0.01f); // clip the gradients

	voxel -= delta; // update the voxels
	voxel = clamp(voxel, -10.0f, +10.0f); // clamp the voxel values to a sane range.

    gridData.sh_coeffs.store(n, voxel);
    gridData.sh_coeffs_adam1.store(n, adam_g1);
    gridData.sh_coeffs_adam2.store(n, adam_g2);
}

void ADAM::update(CudaGridData& gridData, float learningRate, glm::vec2 beta, int iteration){

	const vec2 bias = 1.0f / (1.0f - vec2(pow(beta.x, float(iteration+1)), pow(beta.y, float(iteration+1))));

    density_adam_kernel<<<(gridData.density.numElements + 255) / 256, 256>>>(gridData, learningRate, beta, bias);
	CudaBufferProcessBoundsCheckErrors();

	eval_occupancy_kernel<<<(gridData.density.numElements + 255) / 256, 256>>>(gridData);
	CudaBufferProcessBoundsCheckErrors();
	
    sh_coeffs_adam_kernel<<<(gridData.sh_coeffs.numElements + 255) / 256, 256>>>(gridData, learningRate, beta, bias);
	CudaBufferProcessBoundsCheckErrors();
        

}