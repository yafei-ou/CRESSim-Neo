#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_base.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidMaterialIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidMaterial, g_FluidMaterials);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidNeighborCounts);
CRESSIM_STRUCTURED_BUFFER(GpuParticleCandidatePair, g_FluidNeighborPairs);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidVelocityState);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_ParticleVelocities);

// Read only snapshotted velocities: no thread reads another thread's new value.
[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint index = dispatchThreadID.x;
    if (index >= particleCount ||
        CRESSIM_SB_LOAD(g_ParticleKinds, index) != kParticleKindFluid || dt <= 0.0)
        return;
    const float4 self = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, index);
    if (self.w <= kEpsilon) return;
    const uint materialIndex = CRESSIM_SB_LOAD(g_FluidMaterialIndices, index);
    const GpuFluidMaterial material = CRESSIM_SB_LOAD(g_FluidMaterials, materialIndex);
    const float nu = max(material.viscosityDerived * material.restDensity, 0.0);
    if (nu <= 0.0) return;
    const float h = max(material.smoothingRadius, 1.0e-4);
    const float relaxation = 1.0 - exp(-2.0 * nu * dt / (h * h));
    const float4 state = CRESSIM_SB_LOAD(g_FluidVelocityState, index);
    const uint count = min(CRESSIM_SB_LOAD(g_FluidNeighborCounts, index), maxFluidNeighborhood);
    float3 correction = 0.0;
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
        if (q >= 1.0) continue;
        const float4 otherState = CRESSIM_SB_LOAD(g_FluidVelocityState, other);
        // Using the larger weight sum makes the coefficient symmetric. With
        // reciprocal lists each pair conserves momentum, including unequal
        // masses. Each particle's total blend is <= 1 even with truncated lists.
        const float pairWeight = relaxation * (1.0 - q) * (1.0 - q) /
            max(max(state.w, otherState.w), 1.0e-12);
        correction += pairWeight * (self.w / (self.w + neighbor.w)) *
                      (otherState.xyz - state.xyz);
    }
    CRESSIM_SB_STORE(g_ParticleVelocities, index, float4(state.xyz + correction, 0.0));
}
