#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_grid.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_soft_surface_common.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidMaterialIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidMaterial, g_FluidMaterials);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(uint4, g_ParticleBroadPhaseMetadata);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSurfaceTriangles);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketCounts);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketOffsets);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridTriangleIndices);
CRESSIM_RW_STRUCTURED_BUFFER(uint4, g_FluidSoftSurfaceSampleRefs);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint fluidIndex = dispatchThreadID.x;
    if (fluidIndex >= particleCount)
    {
        return;
    }

    const uint4 invalidSample =
        uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    const uint sampleBase = fluidIndex * kMaxFluidSoftSamplesPerParticle;
    uint4 selectedSamples[kMaxFluidSoftSamplesPerParticle];
    float selectedDistanceSq[kMaxFluidSoftSamplesPerParticle];
    [unroll]
    for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
    {
        selectedSamples[slot] = invalidSample;
        selectedDistanceSq[slot] = 3.402823466e+38;
    }

    if (fluidSurfaceTriangleCount == 0u || particleCellRangeCapacity == 0u ||
        CRESSIM_SB_LOAD(g_ParticleKinds, fluidIndex) != kParticleKindFluid)
    {
        [unroll]
        for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
        {
            CRESSIM_SB_STORE(g_FluidSoftSurfaceSampleRefs, sampleBase + slot, invalidSample);
        }
        return;
    }

    const float3 fluidPosition =
        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, fluidIndex).xyz;
    const uint fluidMaterialIndex = CRESSIM_SB_LOAD(g_FluidMaterialIndices, fluidIndex);
    const float smoothingRadius = max(
        CRESSIM_SB_LOAD(g_FluidMaterials, fluidMaterialIndex).smoothingRadius, 1.0e-4);
    const float smoothingRadiusSq = smoothingRadius * smoothingRadius;
    const uint4 fluidMetadata = CRESSIM_SB_LOAD(g_ParticleBroadPhaseMetadata, fluidIndex);
    const float invCellSize = 1.0 / max(fluidSurfaceGridCellSize, 1.0e-4);
    const int3 fluidCell = int3(floor(fluidPosition * invCellSize));
    uint selectedCount = 0u;

    [loop]
    for (int dz = -1; dz <= 1; ++dz)
    {
        [loop]
        for (int dy = -1; dy <= 1; ++dy)
        {
            [loop]
            for (int dx = -1; dx <= 1; ++dx)
            {
                const int3 targetCell = fluidCell + int3(dx, dy, dz);
                const uint targetKey =
                    ComputeParticleGridCellKey(targetCell.x, targetCell.y, targetCell.z);
                const uint bucketIndex = targetKey & (particleCellRangeCapacity - 1u);
                const uint bucketStart =
                    CRESSIM_SB_LOAD(g_FluidSurfaceGridBucketOffsets, bucketIndex);
                const uint bucketCount =
                    CRESSIM_SB_LOAD(g_FluidSurfaceGridBucketCounts, bucketIndex);

                [loop]
                for (uint bucketOffset = 0u; bucketOffset < bucketCount; ++bucketOffset)
                {
                    const uint triangleIndex = CRESSIM_SB_LOAD(
                        g_FluidSurfaceGridTriangleIndices, bucketStart + bucketOffset);
                    if (triangleIndex >= fluidSurfaceTriangleCount)
                    {
                        continue;
                    }
                    const uint4 surfaceTriangle =
                        CRESSIM_SB_LOAD(g_FluidSurfaceTriangles, triangleIndex);
                    if (surfaceTriangle.x >= particleCount ||
                        surfaceTriangle.y >= particleCount ||
                        surfaceTriangle.z >= particleCount)
                    {
                        continue;
                    }
                    const uint4 surfaceMetadata =
                        CRESSIM_SB_LOAD(g_ParticleBroadPhaseMetadata, surfaceTriangle.x);
                    if (surfaceMetadata.x != fluidMetadata.x ||
                        (fluidMetadata.w & surfaceMetadata.z) == 0u ||
                        (surfaceMetadata.w & fluidMetadata.z) == 0u)
                    {
                        continue;
                    }
                    const uint softBodyIndex =
                        CRESSIM_SB_LOAD(g_ParticleOwningSoftBodyIndices, surfaceTriangle.x);
                    if (softBodyIndex == 0xffffffffu ||
                        CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex).x <= 0.5)
                    {
                        continue;
                    }

                    const float3 a =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.x).xyz;
                    const float3 b =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.y).xyz;
                    const float3 c =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.z).xyz;

                    [unroll]
                    for (uint localSample = 0u;
                         localSample < kFluidSoftSamplesPerTriangle; ++localSample)
                    {
                        const float3 samplePosition = FluidSoftSurfaceSamplePosition(
                            a, b, c, localSample);
                        const float3 separation = fluidPosition - samplePosition;
                        const float distanceSq = dot(separation, separation);
                        if (distanceSq >= smoothingRadiusSq)
                        {
                            continue;
                        }

                        const uint4 candidate = uint4(
                            surfaceTriangle.xyz,
                            PackFluidSoftSurfaceSample(softBodyIndex, localSample));
                        bool duplicate = false;
                        [unroll]
                        for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
                        {
                            duplicate = duplicate || all(selectedSamples[slot] == candidate);
                        }
                        if (duplicate)
                        {
                            continue;
                        }

                        if (selectedCount < kMaxFluidSoftSamplesPerParticle)
                        {
                            selectedSamples[selectedCount] = candidate;
                            selectedDistanceSq[selectedCount] = distanceSq;
                            ++selectedCount;
                            continue;
                        }

                        uint farthestSlot = 0u;
                        float farthestDistanceSq = selectedDistanceSq[0];
                        [unroll]
                        for (uint slot = 1u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
                        {
                            if (selectedDistanceSq[slot] > farthestDistanceSq)
                            {
                                farthestDistanceSq = selectedDistanceSq[slot];
                                farthestSlot = slot;
                            }
                        }
                        if (distanceSq < farthestDistanceSq)
                        {
                            selectedSamples[farthestSlot] = candidate;
                            selectedDistanceSq[farthestSlot] = distanceSq;
                        }
                    }
                }
            }
        }
    }

    [unroll]
    for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
    {
        CRESSIM_SB_STORE(g_FluidSoftSurfaceSampleRefs, sampleBase + slot,
                         selectedSamples[slot]);
    }
}
