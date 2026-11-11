#include "physics_soft_surface_material.hlsli"
#include "physics_atomic_float.hlsli"
#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_solver_config.hlsli"
#include "physics_soft_surface_common.hlsli"

CRESSIM_RW_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(float, g_ParticleRadii);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidSurfaceBodyParams, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSoftSurfaceSampleRefs);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidIterationDelta);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidClothContactSupport);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_FluidSoftSurfaceReactions);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint fluidIndex = dispatchThreadID.x;
    if (fluidIndex >= particleCount || fluidSurfaceTriangleCount == 0u ||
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
    const uint sampleBase = fluidIndex * kMaxFluidSoftSamplesPerParticle;

    float bestPenetration = 0.0;
    float3 bestNormal = float3(0.0, 1.0, 0.0);
    float3 bestWeights = 0.0;
    uint4 bestTriangle = 0xffffffffu;
    uint bestTriangleIndex = 0xffffffffu;
    float bestReactionScale = 0.0;

    [unroll]
    for (uint sampleSlot = 0u; sampleSlot < kMaxFluidSoftSamplesPerParticle; ++sampleSlot)
    {
        const uint4 candidate =
            CRESSIM_SB_LOAD(g_FluidSoftSurfaceSampleRefs, sampleBase + sampleSlot);
        if (candidate.x == 0xffffffffu || candidate.x >= particleCount ||
            candidate.y >= particleCount || candidate.z >= particleCount ||
            candidate.x == candidate.y || candidate.x == candidate.z ||
            candidate.y == candidate.z)
        {
            continue;
        }

        const uint triangleIndex = FluidSoftSurfaceSampleTriangleIndex(candidate.w);
        if (triangleIndex >= fluidSurfaceTriangleCount)
        {
            continue;
        }

        bool duplicateTriangle = false;
        [unroll]
        for (uint previousSlot = 0u; previousSlot < sampleSlot; ++previousSlot)
        {
            const uint4 previous =
                CRESSIM_SB_LOAD(g_FluidSoftSurfaceSampleRefs, sampleBase + previousSlot);
            duplicateTriangle = duplicateTriangle ||
                (previous.x != 0xffffffffu &&
                 FluidSoftSurfaceSampleTriangleIndex(previous.w) == triangleIndex);
        }
        if (duplicateTriangle)
        {
            continue;
        }

        const uint softBodyIndex =
            CRESSIM_SB_LOAD(g_ParticleOwningSoftBodyIndices, candidate.x);
        if (softBodyIndex == 0xffffffffu)
        {
            continue;
        }
        const float4 bodyParams =
            CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex).collision;
        if (bodyParams.x <= 0.5)
        {
            continue;
        }

        const float4 stateA = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, candidate.x);
        const float4 stateB = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, candidate.y);
        const float4 stateC = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, candidate.z);
        // These triangles come from the clockwise render surface. Match its
        // outward normal, including the inward-facing wall of a hollow tube.
        const float3 faceNormalRaw = cross(stateC.xyz - stateA.xyz, stateB.xyz - stateA.xyz);
        const float faceNormalLengthSq = dot(faceNormalRaw, faceNormalRaw);
        if (faceNormalLengthSq <= 1.0e-12)
        {
            continue;
        }

        float3 weights = 0.0;
        const float3 closest = ClosestPointOnSoftTriangle(
            fluidPosition, stateA.xyz, stateB.xyz, stateC.xyz, weights);
        const float distance = length(fluidPosition - closest);
        const float penetration = fluidRadius - distance;
        if (penetration <= bestPenetration)
        {
            continue;
        }

        bestNormal = faceNormalRaw * rsqrt(faceNormalLengthSq);
        // Open cloth has no solid interior: separate from either side.
        if ((uint(bodyParams.w) & 2u) != 0u && distance > 1e-8)
            bestNormal = (fluidPosition - closest) / distance;
        bestPenetration = penetration;
        bestWeights = weights;
        bestTriangle = candidate;
        bestTriangleIndex = triangleIndex;
        bestReactionScale = surfaceStabilizationMode == 2u ? 0.0 : saturate(bodyParams.y);
    }

    if (bestTriangleIndex == 0xffffffffu)
    {
        return;
    }

    const float4 stateA = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bestTriangle.x);
    const float4 stateB = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bestTriangle.y);
    const float4 stateC = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bestTriangle.z);
    const float softWeight = bestReactionScale *
        (stateA.w * bestWeights.x * bestWeights.x +
         stateB.w * bestWeights.y * bestWeights.y +
         stateC.w * bestWeights.z * bestWeights.z);
    const float denominator = fluidState.w + softWeight;
    if (denominator <= 1.0e-8)
    {
        return;
    }

    const float lambda = bestPenetration / denominator;
    float3 fluidCorrection = bestNormal * (fluidState.w * lambda);
    const float maxCorrection = max(kFluidMaxPositionCorrection, 0.0);
    const float correctionLengthSq = dot(fluidCorrection, fluidCorrection);
    float correctionScale = 1.0;
    if (maxCorrection > 0.0 && correctionLengthSq > maxCorrection * maxCorrection)
    {
        correctionScale = maxCorrection * rsqrt(correctionLengthSq);
        fluidCorrection *= correctionScale;
    }
    if (surfaceStabilizationMode == 2u)
    {
        // Velocity has already been reconstructed. Repair residual overlap
        // against the accepted wall without creating separation velocity or
        // moving the wall again. Normal two-way pressure/contact remain above.
        CRESSIM_SB_STORE(g_ParticlePositionsInvMass, fluidIndex,
                         float4(fluidState.xyz + fluidCorrection, fluidState.w));
    }
    else
        CRESSIM_SB_STORE(g_FluidIterationDelta, fluidIndex,
                         float4(accumulatedDelta + fluidCorrection, 0.0));

    const uint body = CRESSIM_SB_LOAD(g_ParticleOwningSoftBodyIndices, bestTriangle.x);
    const uint flags = uint(CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, body).collision.w);
    if ((flags & 3u) == 3u)
    {
        float4 support = CRESSIM_SB_LOAD(g_FluidClothContactSupport, fluidIndex);
        // The body id prevents support at one surface causing friction at another.
        if (uint(support.w) != body + 1u) support.xyz = 0.0;
        support.xyz += fluidCorrection;
        support.w = float(body + 1u);
        CRESSIM_SB_STORE(g_FluidClothContactSupport, fluidIndex, support);
    }

    if (bestReactionScale > 0.0)
    {
        const float movableWeight = stateA.w * bestWeights.x +
                                    stateB.w * bestWeights.y +
                                    stateC.w * bestWeights.z;
        const float3 tissueReaction =
            -bestNormal * (bestReactionScale * movableWeight * lambda * correctionScale);
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
            g_FluidSoftSurfaceReactions, bestTriangleIndex, tissueReaction);
    }
}
