#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePreviousPositions);
CRESSIM_STRUCTURED_BUFFER(GpuSoftTet, g_SoftTets);
CRESSIM_RW_STRUCTURED_BUFFER(uint, g_SoftMotionLimits);

float Volume(float3 a, float3 b, float3 c, float3 d)
{
    return dot(cross(b - a, c - a), d - a) / 6.0;
}

// Volume is affine in each vertex separately. Its extrema for independent
// vertex fractions in [0,t] therefore occur at these 16 corners. Certifying
// every corner protects the entire path even when an adjacent tet subsequently
// gives a shared vertex a smaller fraction. A common body-wide fraction is
// unnecessary: an unsafe element only limits its own four vertices.
bool SafeVertexBox(float3 previous[4], float3 motion[4], float t, float floorVolume)
{
    for (uint mask = 1u; mask < 16u; ++mask)
    {
        float3 a = previous[0] + ((mask & 1u) ? t * motion[0] : 0.0);
        float3 b = previous[1] + ((mask & 2u) ? t * motion[1] : 0.0);
        float3 c = previous[2] + ((mask & 4u) ? t * motion[2] : 0.0);
        float3 d = previous[3] + ((mask & 8u) ? t * motion[3] : 0.0);
        float volume = Volume(a, b, c, d);
        if (!isfinite(volume) || volume < floorVolume) return false;
    }
    return true;
}

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID)
{
    if (id.x >= softTetCount) return;
    const GpuSoftTet tet = CRESSIM_SB_LOAD(g_SoftTets, id.x);
    const uint4 ids = tet.particleIndices;
    float3 previous[4], motion[4];
    for (uint i = 0u; i < 4u; ++i)
    {
        previous[i] = CRESSIM_SB_LOAD(g_ParticlePreviousPositions, ids[i]).xyz;
        motion[i] = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, ids[i]).xyz - previous[i];
    }
    const float startVolume = Volume(previous[0], previous[1], previous[2], previous[3]);
    // External teleports into an invalid shape have no valid start to preserve.
    // Leave those to signed-volume recovery; normal authored states start valid.
    if (startVolume <= 0.0) return;
    const float floorVolume = min(.01 * tet.restVolume, .99999 * startVolume);
    if (SafeVertexBox(previous, motion, 1.0, floorVolume)) return;
    float lo = 0.0, hi = 1.0;
    for (uint i = 0; i < 16; ++i)
    {
        const float mid = .5 * (lo + hi);
        if (SafeVertexBox(previous, motion, mid, floorVolume)) lo = mid;
        else hi = mid;
    }
    for (uint vertex = 0u; vertex < 4u; ++vertex)
    {
        uint ignored;
        InterlockedMin(CRESSIM_SB_REF(g_SoftMotionLimits, ids[vertex]), asuint(lo * .99), ignored);
    }
}
