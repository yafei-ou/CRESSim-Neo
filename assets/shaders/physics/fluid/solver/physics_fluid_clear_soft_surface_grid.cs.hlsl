#include "physics_particle_dispatch_constants.hlsli"
#include "physics_base.hlsli"

CRESSIM_RW_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketCounts);
CRESSIM_RW_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketWriteCounts);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint bucketIndex = dispatchThreadID.x;
    if (bucketIndex >= particleCellRangeCapacity)
    {
        return;
    }

    CRESSIM_SB_STORE(g_FluidSurfaceGridBucketCounts, bucketIndex, 0u);
    CRESSIM_SB_STORE(g_FluidSurfaceGridBucketWriteCounts, bucketIndex, 0u);
}
