#include "physics_atomic_float.hlsli"
#include "physics_particle_dispatch_constants.hlsli"

CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_FluidSoftSurfaceReactions);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint triangleIndex = dispatchThreadID.x;
    if (triangleIndex >= fluidSurfaceTriangleCount)
    {
        return;
    }

    CRESSIM_CLEAR_ATOMIC_FLOAT4_ENTRY(g_FluidSoftSurfaceReactions, triangleIndex);
}
