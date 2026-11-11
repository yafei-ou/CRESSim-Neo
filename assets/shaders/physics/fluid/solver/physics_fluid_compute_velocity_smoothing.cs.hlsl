#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_base.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticleVelocities);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidMaterialIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidMaterial, g_FluidMaterials);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidNeighborCounts);
CRESSIM_STRUCTURED_BUFFER(GpuParticleCandidatePair, g_FluidNeighborPairs);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidVelocityState);

// Snapshot velocities and the total neighboring kernel weight. Reuses the
// fluid position-delta scratch buffer after the position solve has finished.
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint index = dispatchThreadID.x;
    if (index >= particleCount) return;
    const float3 velocity = CRESSIM_SB_LOAD(g_ParticleVelocities, index).xyz;
    CRESSIM_SB_STORE(g_FluidVelocityState, index, float4(velocity, 0.0));
    if (CRESSIM_SB_LOAD(g_ParticleKinds, index) != kParticleKindFluid) return;
    const float4 self = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, index);
    if (self.w <= kEpsilon) return;
    const uint materialIndex = CRESSIM_SB_LOAD(g_FluidMaterialIndices, index);
    const GpuFluidMaterial material = CRESSIM_SB_LOAD(g_FluidMaterials, materialIndex);
    if (material.viscosityDerived <= 0.0) return;
    const float h = max(material.smoothingRadius, 1.0e-4);
    const uint count = min(CRESSIM_SB_LOAD(g_FluidNeighborCounts, index), maxFluidNeighborhood);
    float weightSum = 0.0;
    [loop]
    for (uint slot = 0u; slot < count; ++slot)
    {
        const uint other = CRESSIM_SB_LOAD(
            g_FluidNeighborPairs, index * maxFluidNeighborhood + slot).indexB;
        if (other >= particleCount || other == index ||
            CRESSIM_SB_LOAD(g_ParticleKinds, other) != kParticleKindFluid ||
            CRESSIM_SB_LOAD(g_FluidMaterialIndices, other) != materialIndex)
            continue;
        const float4 neighbor = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, other);
        if (neighbor.w <= kEpsilon) continue;
        const float q = length(self.xyz - neighbor.xyz) / h;
        if (q < 1.0) weightSum += (1.0 - q) * (1.0 - q);
    }
    CRESSIM_SB_STORE(g_FluidVelocityState, index, float4(velocity, weightSum));
}
