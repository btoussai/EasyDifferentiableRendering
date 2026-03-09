#ifndef SRC_SMOOTHING_CUH
#define SRC_SMOOTHING_CUH

#include "CudaGrid.cuh"

class Smoothing{
public:
    static void compute(CudaGridData& gridData, float SmoothingStrength);
};

#endif // SRC_SMOOTHING_CUH