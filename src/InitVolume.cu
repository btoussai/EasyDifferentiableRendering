#include "InitVolume.cuh"

__global__ void init_volume_kernel(CudaGridData gridData){

    const int n = threadIdx.x + blockIdx.x * blockDim.x;

    if(n >= gridData.density.numElements){
        return;
    }

    gridData.density.store(n, -3.0f);

    // const int N = gridData.density.numElements;
    // const int K = (gridData.SH_ORDER+1) * (gridData.SH_ORDER+1);

    // gridData.sh_coeffs.store(0*K*N + n, -4.0f);
    // gridData.sh_coeffs.store(1*K*N + n, -4.0f);
    // gridData.sh_coeffs.store(2*K*N + n, -4.0f);

}

void InitVolume::init(CudaGridData& gridData){

    const int groups = (gridData.density.numElements + 255) / 256;
    init_volume_kernel<<<groups, 256>>>(gridData);

}