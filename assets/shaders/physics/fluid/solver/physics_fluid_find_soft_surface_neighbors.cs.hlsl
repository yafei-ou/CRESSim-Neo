#include "physics_soft_surface_material.hlsli"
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
CRESSIM_STRUCTURED_BUFFER(GpuFluidSurfaceBodyParams, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketCounts);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketOffsets);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridTriangleIndices);
CRESSIM_RW_STRUCTURED_BUFFER(uint4, g_FluidSoftSurfaceSampleRefs);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidClothContactSupport);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint fluidIndex = dispatchThreadID.x;
    if (fluidIndex >= particleCount)
    {
        return;
    }

    // This neighbor pass runs once per substep, before any position correction.
    CRESSIM_SB_STORE(g_FluidClothContactSupport, fluidIndex, float4(0.0, 0.0, 0.0, 0.0));
    const uint4 invalidSample =
        uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
    const uint sampleBase = fluidIndex * kMaxFluidSoftSamplesPerParticle;
    // Keep only the unique packed sample ID while selecting. Triangle vertices
    // are recovered once at the end, instead of carrying four words per slot.
    uint selectedSamples[kMaxFluidSoftSamplesPerParticle];
    float selectedDistanceSq[kMaxFluidSoftSamplesPerParticle];
    [unroll]
    for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
    {
        selectedSamples[slot] = 0xffffffffu;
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
    uint farthestSlot = 0u;
    float farthestDistanceSq = 3.402823466e+38;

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
                        CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex).collision.x <= 0.5)
                    {
                        continue;
                    }

                    const float3 a =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.x).xyz;
                    const float3 b =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.y).xyz;
                    const float3 c =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.z).xyz;

                    // Large organ triangles enlarge grid cells. Reject distant
                    // triangle boxes before pressure samples or closest-point work.
                    const float3 boxMin = min(a, min(b, c));
                    const float3 boxMax = max(a, max(b, c));
                    const float3 boxSeparation = max(max(boxMin - fluidPosition,
                                                         fluidPosition - boxMax), 0.0);
                    if (dot(boxSeparation, boxSeparation) >= min(smoothingRadiusSq, farthestDistanceSq))
                        continue;

                    const bool contactOnly =
                        (uint(CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex).collision.w) & 1u) != 0u;
                    const uint firstSample = contactOnly ? kFluidSoftContactOnlySample : 0u;
                    const uint endSample = contactOnly ? firstSample + 1u : kFluidSoftSamplesPerTriangle;
                    [loop]
                    for (uint localSample = firstSample; localSample < endSample; ++localSample)
                    {
                        float3 closestWeights = 0.0;
                        const float3 samplePosition = contactOnly
                            ? ClosestPointOnSoftTriangle(fluidPosition, a, b, c, closestWeights)
                            : FluidSoftSurfaceSamplePosition(a, b, c, localSample);
                        const float3 separation = fluidPosition - samplePosition;
                        const float distanceSq = dot(separation, separation);
                        // Once full, most candidates cannot enter the nearest-16
                        // set. Reject them before scanning the private arrays.
                        if (distanceSq >= smoothingRadiusSq || distanceSq >= farthestDistanceSq)
                        {
                            continue;
                        }

                        const uint candidate = PackFluidSoftSurfaceSample(triangleIndex, localSample);
                        bool duplicate = false;
                        [unroll]
                        for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
                        {
                            duplicate = duplicate || selectedSamples[slot] == candidate;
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
                            if (selectedCount < kMaxFluidSoftSamplesPerParticle) continue;
                        }
                        else
                        {
                            selectedSamples[farthestSlot] = candidate;
                            selectedDistanceSq[farthestSlot] = distanceSq;
                        }

                        // Update only when the selected set changes, rather
                        // than rescanning all 16 slots for every nearby sample.
                        farthestSlot = 0u;
                        farthestDistanceSq = selectedDistanceSq[0];
                        [unroll]
                        for (uint slot = 1u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
                        {
                            if (selectedDistanceSq[slot] > farthestDistanceSq)
                            {
                                farthestDistanceSq = selectedDistanceSq[slot];
                                farthestSlot = slot;
                            }
                        }
                    }
                }
            }
        }
    }

    [unroll]
    for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
    {
        const uint sampleId = selectedSamples[slot];
        uint4 sampleRef = invalidSample;
        if (sampleId != 0xffffffffu)
        {
            const uint4 selectedTriangle = CRESSIM_SB_LOAD(g_FluidSurfaceTriangles, sampleId >> 3u);
            sampleRef = uint4(selectedTriangle.xyz, sampleId);
        }
        CRESSIM_SB_STORE(g_FluidSoftSurfaceSampleRefs, sampleBase + slot, sampleRef);
    }
}
