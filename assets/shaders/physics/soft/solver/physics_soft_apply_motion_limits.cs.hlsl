#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePreviousPositions);
CRESSIM_STRUCTURED_BUFFER(uint, g_SoftMotionLimits);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= particleCount) return;
    const float fraction = asfloat(CRESSIM_SB_LOAD(g_SoftMotionLimits, id.x));
    if (fraction >= 1.0) return;
    const float4 p = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, id.x);
    if (p.w <= 0.0) return;
    const float3 previous = CRESSIM_SB_LOAD(g_ParticlePreviousPositions, id.x).xyz;
    CRESSIM_SB_STORE(g_ParticlePositionsInvMass, id.x,
        float4(fraction <= 0.0 ? previous : lerp(previous, p.xyz, fraction), p.w));
}
