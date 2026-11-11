#include "physics_soft_surface_material.hlsli"
#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_grid.hlsli"
#include "physics_base.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSurfaceTriangles);
CRESSIM_STRUCTURED_BUFFER(GpuFluidSurfaceBodyParams, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketOffsets);
CRESSIM_RW_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketWriteCounts);
CRESSIM_RW_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridTriangleIndices);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint triangleIndex = dispatchThreadID.x;
    if (triangleIndex >= fluidSurfaceTriangleCount || particleCellRangeCapacity == 0u)
    {
        return;
    }

    const uint4 surfaceTriangle = CRESSIM_SB_LOAD(g_FluidSurfaceTriangles, triangleIndex);
    if (surfaceTriangle.x >= particleCount || surfaceTriangle.y >= particleCount ||
        surfaceTriangle.z >= particleCount)
    {
        return;
    }

    const uint softBodyIndex =
        CRESSIM_SB_LOAD(g_ParticleOwningSoftBodyIndices, surfaceTriangle.x);
    if (softBodyIndex == 0xffffffffu ||
        CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex).collision.x <= 0.5)
    {
        return;
    }

    const float3 a = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.x).xyz;
    const float3 b = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.y).xyz;
    const float3 c = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.z).xyz;
    const float3 center = (a + b + c) / 3.0;
    const float invCellSize = 1.0 / max(fluidSurfaceGridCellSize, 1.0e-4);
    const int3 cell = int3(floor(center * invCellSize));
    const uint bucketIndex =
        ComputeParticleGridCellKey(cell.x, cell.y, cell.z) & (particleCellRangeCapacity - 1u);

    uint localIndex = 0u;
    InterlockedAdd(CRESSIM_SB_REF(g_FluidSurfaceGridBucketWriteCounts, bucketIndex), 1u,
                   localIndex);
    const uint destination =
        CRESSIM_SB_LOAD(g_FluidSurfaceGridBucketOffsets, bucketIndex) + localIndex;
    if (destination < fluidSurfaceTriangleCount)
    {
        CRESSIM_SB_STORE(g_FluidSurfaceGridTriangleIndices, destination, triangleIndex);
    }
}
