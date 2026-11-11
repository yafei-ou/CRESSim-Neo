#include "physics_atomic_float.hlsli"
#include "physics_particle_dispatch_constants.hlsli"
#include "structured_buffer_compat.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSurfaceTriangles);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_FluidSoftSurfaceReactions);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_ParticlePositionCorrections);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint triangleIndex = dispatchThreadID.x;
    if (triangleIndex >= fluidSurfaceTriangleCount)
    {
        return;
    }

    const float3 triangleReaction =
        CRESSIM_LOAD_ATOMIC_FLOAT3_ENTRY(g_FluidSoftSurfaceReactions, triangleIndex);
    CRESSIM_CLEAR_ATOMIC_FLOAT4_ENTRY(g_FluidSoftSurfaceReactions, triangleIndex);
    if (dot(triangleReaction, triangleReaction) <= 1.0e-16)
    {
        return;
    }

    const uint4 surfaceTriangle = CRESSIM_SB_LOAD(g_FluidSurfaceTriangles, triangleIndex);
    if (surfaceTriangle.x >= particleCount || surfaceTriangle.y >= particleCount ||
        surfaceTriangle.z >= particleCount)
    {
        return;
    }

    const float inverseMassA =
        max(CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.x).w, 0.0);
    const float inverseMassB =
        max(CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.y).w, 0.0);
    const float inverseMassC =
        max(CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, surfaceTriangle.z).w, 0.0);
    const float movableWeight = inverseMassA + inverseMassB + inverseMassC;
    if (movableWeight <= 1.0e-8)
    {
        return;
    }

    // Apply one combined triangle response. Shared triangle corners naturally
    // spread it across the connected tissue surface without another search.
    CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
        g_ParticlePositionCorrections, surfaceTriangle.x,
        triangleReaction * (inverseMassA / movableWeight));
    CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
        g_ParticlePositionCorrections, surfaceTriangle.y,
        triangleReaction * (inverseMassB / movableWeight));
    CRESSIM_ATOMIC_ADD_FLOAT3_CAS(
        g_ParticlePositionCorrections, surfaceTriangle.z,
        triangleReaction * (inverseMassC / movableWeight));
}
