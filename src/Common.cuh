#ifndef SRC_COMMON_CUH
#define SRC_COMMON_CUH

#include "CudaGrid.cuh"

__device__ inline int getVoxelIndex(glm::ivec3 lookup, const int R){
    return coil3D(lookup / 4, R / 4) * 64 + coil3D(lookup % 4, 4);
}

__device__ inline glm::ivec3 getVoxelCoordFromIndex(const int n, const int R){
    return uncoil3D(n / 64, R/4) * 4 + uncoil3D(n % 64, 4);
}

__device__ inline bool testVoxelOccupancy(CudaGridData& gridData, glm::ivec3 lookup){
    const int R = gridData.resolution;
    uint64_t mask = gridData.occupancy.load(coil3D(lookup / 4, R / 4));
    return ((mask >> coil3D(lookup % 4, 4)) & 1) != 0;
}

__device__ inline bool testVoxelOccupancy(CudaGridData& gridData, const int n){
    const int R = gridData.resolution;
    uint64_t mask = gridData.occupancy.load(n / 64);
    return ((mask >> (n % 64)) & 1) != 0;
}

#endif // SRC_COMMON_CUH