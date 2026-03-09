#ifndef SRC_VOLUMERENDERING_CUH_
#define SRC_VOLUMERENDERING_CUH_

#include "RenderingBase/Texture2D.h"
#include "RenderingBase/CudaBuffer.cuh"
#include "CudaGrid.cuh"

class VolumeRendering{
public:
    static void Render(ViewpointData& viewpointData, CudaGridData& gridData);
    static void Render_BWD(ViewpointData& viewpointData, CudaGridData& gridData, float DepthReg);
};

#endif // SRC_VOLUMERENDERING_CUH_