#include "physics_soft_surface_material.hlsli"
#include "physics_particle_dispatch_constants.hlsli"
#include "physics_solver_config.hlsli"
#include "physics_base.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_atomic_float.hlsli"
#include "physics_soft_surface_common.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidMaterialIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidMaterial, g_FluidMaterials);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidSurfaceNormalConstraints);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSoftSurfaceSampleRefs);
CRESSIM_STRUCTURED_BUFFER(GpuFluidSurfaceBodyParams, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidDeltaPositions);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidIterationDelta);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_FluidSoftSurfaceReactions);

#define CRESSIM_FLUID_COMMON_HAS_MATERIAL_INDICES 1
#include "physics_fluid_common.hlsli"

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint particleIndex = dispatchThreadID.x;
    if (particleIndex >= particleCount ||
        CRESSIM_SB_LOAD(g_ParticleKinds, particleIndex) != kParticleKindFluid)
    {
        return;
    }

    const float4 deltaAndWeight = CRESSIM_SB_LOAD(g_FluidDeltaPositions, particleIndex);
    const float weight = max(deltaAndWeight.w * kFluidRelaxationFactor, 1.0);
    const float4 previousAccumulatedDeltaAndWeight =
        CRESSIM_SB_LOAD(g_FluidIterationDelta, particleIndex);
    const float3 previousAccumulatedDelta =
        (iterationIndex > 0u) ? previousAccumulatedDeltaAndWeight.xyz : float3(0.0, 0.0, 0.0);
    float3 delta = deltaAndWeight.xyz / weight;

    const float4 fluidState = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, particleIndex);
    const float3 fluidPosition = fluidState.xyz + previousAccumulatedDelta;
    const uint fluidMaterialIndex = CRESSIM_SB_LOAD(g_FluidMaterialIndices, particleIndex);
    const float smoothingRadius = max(
        CRESSIM_SB_LOAD(g_FluidMaterials, fluidMaterialIndex).smoothingRadius, 1.0e-4);
    const float pressureConstraint = max(
        CRESSIM_SB_LOAD(g_FluidSurfaceNormalConstraints, particleIndex).w, 0.0);
    const uint softSampleBase = particleIndex * kMaxFluidSoftSamplesPerParticle;
    float3 staticBoundaryDelta = 0.0;
    float closestDistance = smoothingRadius;
    uint4 reactionSample =
        uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);

    [unroll]
    for (uint sampleSlot = 0u; sampleSlot < kMaxFluidSoftSamplesPerParticle; ++sampleSlot)
    {
        const uint4 softSample =
            CRESSIM_SB_LOAD(g_FluidSoftSurfaceSampleRefs, softSampleBase + sampleSlot);
        if (FluidSoftSurfaceSampleLocalIndex(softSample.w) == kFluidSoftContactOnlySample ||
            softSample.x == 0xffffffffu || softSample.x >= particleCount ||
            softSample.y >= particleCount || softSample.z >= particleCount)
        {
            continue;
        }
        const float3 a = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, softSample.x).xyz;
        const float3 b = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, softSample.y).xyz;
        const float3 c = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, softSample.z).xyz;
        const uint localSample = FluidSoftSurfaceSampleLocalIndex(softSample.w);
        const float3 samplePosition =
            FluidSoftSurfaceSamplePosition(a, b, c, localSample);
        const float3 separation = fluidPosition - samplePosition;
        const float distance = length(separation);
        if (distance <= kEpsilon || distance >= smoothingRadius)
        {
            continue;
        }
        const float sampleWeight =
            FluidSoftSurfaceSampleWeight(a, b, c, smoothingRadius);
        staticBoundaryDelta +=
            ComputeBoundaryDeltaContribution(separation, smoothingRadius,
                                             pressureConstraint) *
            (sampleWeight * kFluidBoundaryDeltaScale);
        if (distance < closestDistance)
        {
            closestDistance = distance;
            reactionSample = softSample;
        }
    }

    if (reactionSample.x != 0xffffffffu)
    {
        const float4 stateA = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, reactionSample.x);
        const float4 stateB = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, reactionSample.y);
        const float4 stateC = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, reactionSample.z);
        const float3 triangleWeights = FluidSoftSurfaceSampleWeights(
            FluidSoftSurfaceSampleLocalIndex(reactionSample.w));
        const uint triangleIndex =
            FluidSoftSurfaceSampleTriangleIndex(reactionSample.w);
        const uint softBodyIndex = CRESSIM_SB_LOAD(
            g_ParticleOwningSoftBodyIndices, reactionSample.x);
        const float pressureReactionScale = max(
            CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, softBodyIndex).collision.z, 0.0);
        const float softWeight =
            pressureReactionScale *
            (stateA.w * triangleWeights.x * triangleWeights.x +
             stateB.w * triangleWeights.y * triangleWeights.y +
             stateC.w * triangleWeights.z * triangleWeights.z);
        const float denominator = fluidState.w + softWeight;
        if (denominator > kEpsilon)
        {
            const float3 appliedStaticDelta = staticBoundaryDelta / weight;
            delta += appliedStaticDelta * (fluidState.w / denominator);
            if (pressureReactionScale > 0.0)
            {
                const float movableWeight = stateA.w * triangleWeights.x +
                                            stateB.w * triangleWeights.y +
                                            stateC.w * triangleWeights.z;
                const float3 tissueReaction = -appliedStaticDelta *
                    (pressureReactionScale * movableWeight / denominator);
                CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
                    g_FluidSoftSurfaceReactions, triangleIndex, tissueReaction);
            }
        }
    }

    float3 accumulatedDelta = previousAccumulatedDelta + delta;
    const float maxCorrection = max(kFluidMaxPositionCorrection, 0.0);
    const float correctionLengthSq = dot(accumulatedDelta, accumulatedDelta);
    if (maxCorrection > kEpsilon &&
        correctionLengthSq > maxCorrection * maxCorrection)
    {
        accumulatedDelta *= maxCorrection * rsqrt(correctionLengthSq);
    }
    CRESSIM_SB_STORE(g_FluidIterationDelta, particleIndex,
                     float4(accumulatedDelta, 0.0));
}
