#ifndef SRC_SPHERICALHARMONICS_CUH
#define SRC_SPHERICALHARMONICS_CUH

#include "CudaGrid.cuh"

class SphericalHarmonics{
public:
    static void PredictColors(ViewpointData& viewpointData, CudaGridData& gridData);
    static void PredictColors_BWD(ViewpointData& viewpointData, CudaGridData& gridData);
};

#endif // SRC_SPHERICALHARMONICS_CUH