#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"

CRESSIM_RW_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(GpuSoftConstraintRange, g_ParticleTetRanges);
CRESSIM_STRUCTURED_BUFFER(GpuSoftIncidentTet, g_ParticleIncidentTets);
CRESSIM_STRUCTURED_BUFFER(GpuSoftTetCorrection, g_SoftTetCorrections);
CRESSIM_RW_STRUCTURED_BUFFER(uint, g_SoftMotionLimits);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint particleIndex = dispatchThreadID.x;
    if (particleIndex >= particleCount)
    {
        return;
    }

    // Independent scratch reset, fused into the last barrier gather. Do this
    // BEFORE fixed/cloth/fluid vertex early exits: every particle needs its
    // own initialized fraction, including vertices with no active barriers.
    if (clearSoftMotionLimits != 0u)
        CRESSIM_SB_STORE(g_SoftMotionLimits, particleIndex, asuint(1.0));

    const float4 positionInvMass = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, particleIndex);
    if (positionInvMass.w <= kEpsilon)
    {
        return;
    }

    const GpuSoftConstraintRange range = CRESSIM_SB_LOAD(g_ParticleTetRanges, particleIndex);
    float3 totalCorrection = float3(0.0, 0.0, 0.0);
    float activeBarriers = 0.0;
    for (uint offset = 0u; offset < range.count; ++offset)
    {
        const GpuSoftIncidentTet ref = CRESSIM_SB_LOAD(g_ParticleIncidentTets, range.start + offset);
        const GpuSoftTetCorrection correction = CRESSIM_SB_LOAD(g_SoftTetCorrections, ref.tetIndex);
        activeBarriers += correction.correction0.w;
        if (ref.slot == 0u)
        {
            totalCorrection += correction.correction0.xyz;
        }
        else if (ref.slot == 1u)
        {
            totalCorrection += correction.correction1.xyz;
        }
        else if (ref.slot == 2u)
        {
            totalCorrection += correction.correction2.xyz;
        }
        else
        {
            totalCorrection += correction.correction3.xyz;
        }
    }

    // Average only active barriers at shared vertices, not all incident tets.
    // This avoids valence-dependent overshoot without weakening isolated repairs.
    if (surfaceStabilizationMode == 1u)
        totalCorrection /= max(activeBarriers, 1.0);
    CRESSIM_SB_STORE(g_ParticlePositionsInvMass, particleIndex,
                     float4(positionInvMass.xyz + totalCorrection, positionInvMass.w));
}
