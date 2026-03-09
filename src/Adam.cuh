#ifndef SRC_ADAM_CUH
#define SRC_ADAM_CUH

#include "CudaGrid.cuh"

class ADAM{
public:
    static void update(CudaGridData& gridData, float learningRate, glm::vec2 beta, int iteration);
};

#endif // SRC_ADAM_CUH