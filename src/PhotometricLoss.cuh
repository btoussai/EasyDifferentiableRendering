#ifndef SRC_PHOTOMETRICLOSS_CUH
#define SRC_PHOTOMETRICLOSS_CUH

#include "CudaGrid.cuh"

class PhotometricLoss{
public:
    static void compute(ViewpointData& viewpointData, float LossStrength, int BatchSize);
};

#endif // SRC_PHOTOMETRICLOSS_CUH