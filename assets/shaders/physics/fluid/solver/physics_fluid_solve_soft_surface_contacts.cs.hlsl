#include "physics_atomic_float.hlsli"
#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_grid.hlsli"
#include "physics_particle_types.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(float, g_ParticleRadii);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(uint4, g_ParticleBroadPhaseMetadata);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSurfaceTriangles);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketCounts);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridBucketOffsets);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidSurfaceGridTriangleIndices);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidIterationDelta);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_ParticlePositionCorrections);

float3 ClosestPointOnTriangle(float3 queryPoint, float3 a, float3 b, float3 c,
                              out float3 weights)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = queryPoint - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0)
    {
        weights = float3(1.0, 0.0, 0.0);
        return a;
    }

    const float3 bp = queryPoint - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3)
    {
        weights = float3(0.0, 1.0, 0.0);
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
    {
        const float v = d1 / max(d1 - d3, 1.0e-8);
        weights = float3(1.0 - v, v, 0.0);
        return a + v * ab;
    }

    const float3 cp = queryPoint - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6)
    {
        weights = float3(0.0, 0.0, 1.0);
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
    {
        const float w = d2 / max(d2 - d6, 1.0e-8);
        weights = float3(1.0 - w, 0.0, w);
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
    {
        const float edgeDenom = max((d4 - d3) + (d5 - d6), 1.0e-8);
        const float w = (d4 - d3) / edgeDenom;
        weights = float3(0.0, 1.0 - w, w);
        return b + w * (c - b);
    }

    const float denom = max(va + vb + vc, 1.0e-8);
    const float v = vb / denom;
    const float w = vc / denom;
    weights = float3(1.0 - v - w, v, w);
    return a + ab * v + ac * w;
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint fluidIndex = dispatchThreadID.x;
    if (fluidIndex >= particleCount || fluidSurfaceTriangleCount == 0u ||
        particleCellRangeCapacity == 0u ||
        CRESSIM_SB_LOAD(g_ParticleKinds, fluidIndex) != kParticleKindFluid)
    {
        return;
    }

    const float4 fluidState = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, fluidIndex);
    if (fluidState.w <= 1.0e-8)
    {
        return;
    }

    const float3 accumulatedDelta = CRESSIM_SB_LOAD(g_FluidIterationDelta, fluidIndex).xyz;
    const float3 fluidPosition = fluidState.xyz + accumulatedDelta;
    const float fluidRadius = max(CRESSIM_SB_LOAD(g_ParticleRadii, fluidIndex), 0.0);
    const uint4 fluidMetadata = CRESSIM_SB_LOAD(g_ParticleBroadPhaseMetadata, fluidIndex);
    const float invCellSize = 1.0 / max(fluidSurfaceGridCellSize, 1.0e-4);
    const int3 fluidCell = int3(floor(fluidPosition * invCellSize));

    float bestPenetration = 0.0;
    float3 bestNormal = float3(0.0, 1.0, 0.0);
    float3 bestWeights = 0.0;
    uint4 bestTriangle = 0u;
    float bestReactionScale = 0.0;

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
                        surfaceTriangle.z >= particleCount ||
                        surfaceTriangle.x == surfaceTriangle.y ||
                        surfaceTriangle.x == surfaceTriangle.z ||
                        surfaceTriangle.y == surfaceTriangle.z)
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
                    const uint softBodyIndex = CRESSIM_SB_LOAD(
                        g_ParticleOwningSoftBodyIndices, surfaceTriangle.x);
                    if (softBodyIndex == 0xffffffffu)
                    {
                        continue;
                    }
                    const float4 bodyParams =
                        CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex);
                    if (bodyParams.x <= 0.5)
                    {
                        continue;
                    }

                    const float4 stateA =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.x);
                    const float4 stateB =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.y);
                    const float4 stateC =
                        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.z);
                    const float3 faceNormalRaw =
                        cross(stateB.xyz - stateA.xyz, stateC.xyz - stateA.xyz);
                    const float faceNormalLengthSq = dot(faceNormalRaw, faceNormalRaw);
                    if (faceNormalLengthSq <= 1.0e-12)
                    {
                        continue;
                    }

                    float3 weights = 0.0;
                    const float3 closest = ClosestPointOnTriangle(
                        fluidPosition, stateA.xyz, stateB.xyz, stateC.xyz, weights);
                    const float3 separation = fluidPosition - closest;
                    const float distanceSq = dot(separation, separation);
                    const float distance = sqrt(max(distanceSq, 0.0));
                    const float3 faceNormal = faceNormalRaw * rsqrt(faceNormalLengthSq);
                    const float3 contactNormal =
                        distance > 1.0e-6
                            ? separation / distance
                            : (dot(fluidPosition - stateA.xyz, faceNormal) >= 0.0
                                   ? faceNormal
                                   : -faceNormal);

                    if (distanceSq >= fluidRadius * fluidRadius)
                    {
                        continue;
                    }

                    const float penetration = fluidRadius - distance;
                    if (penetration <= bestPenetration)
                    {
                        continue;
                    }

                    bestNormal = contactNormal;
                    bestPenetration = penetration;
                    bestWeights = weights;
                    bestTriangle = surfaceTriangle;
                    bestReactionScale = saturate(bodyParams.y);
                }
            }
        }
    }

    float3 fluidCorrection = 0.0;
    if (bestPenetration > 0.0)
    {
        const float4 stateA = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bestTriangle.x);
        const float4 stateB = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bestTriangle.y);
        const float4 stateC = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bestTriangle.z);
        const float softWeight = bestReactionScale *
                                 (stateA.w * bestWeights.x * bestWeights.x +
                                  stateB.w * bestWeights.y * bestWeights.y +
                                  stateC.w * bestWeights.z * bestWeights.z);
        const float denominator = fluidState.w + softWeight;
        if (denominator > 1.0e-8)
        {
            const float lambda = bestPenetration / denominator;
            fluidCorrection += bestNormal * (fluidState.w * lambda);

            if (bestReactionScale > 0.0)
            {
                CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
                    g_ParticlePositionCorrections, bestTriangle.x,
                    -bestNormal * (bestReactionScale * stateA.w * bestWeights.x * lambda));
                CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
                    g_ParticlePositionCorrections, bestTriangle.y,
                    -bestNormal * (bestReactionScale * stateB.w * bestWeights.y * lambda));
                CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
                    g_ParticlePositionCorrections, bestTriangle.z,
                    -bestNormal * (bestReactionScale * stateC.w * bestWeights.z * lambda));
            }
        }
    }

    if (dot(fluidCorrection, fluidCorrection) > 0.0)
    {
        CRESSIM_SB_STORE(g_FluidIterationDelta, fluidIndex,
                         float4(accumulatedDelta + fluidCorrection, 0.0));
    }
}
