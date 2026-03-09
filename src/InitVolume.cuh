#ifndef SRC_INITVOLUME_CUH
#define SRC_INITVOLUME_CUH

#include "CudaGrid.cuh"

class InitVolume{
public:
    static void init(CudaGridData& gridData);
};

#endif // SRC_INITVOLUME_CUH