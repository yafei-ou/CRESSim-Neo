#include "physics_particle_dispatch_constants.hlsli"
#include "physics_solver_config.hlsli"
#include "physics_particle_types.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(GpuSoftTet, g_SoftTets);
CRESSIM_RW_STRUCTURED_BUFFER(float, g_SoftTetLambdas);
CRESSIM_RW_STRUCTURED_BUFFER(GpuSoftTetCorrection, g_SoftTetCorrections);

float SignedTetVolume(float3 p0, float3 p1, float3 p2, float3 p3)
{
    return dot(cross(p1 - p0, p2 - p0), p3 - p0) / 6.0;
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint tetIndex = dispatchThreadID.x;
    if (tetIndex >= softTetCount)
    {
        return;
    }
    // Always clear inactive constraints; a later gather must not reuse an old correction.
    GpuSoftTetCorrection emptyCorrection;
    emptyCorrection.correction0 = 0.0;
    emptyCorrection.correction1 = 0.0;
    emptyCorrection.correction2 = 0.0;
    emptyCorrection.correction3 = 0.0;
    CRESSIM_SB_STORE(g_SoftTetCorrections, tetIndex, emptyCorrection);

    const GpuSoftTet tet = CRESSIM_SB_LOAD(g_SoftTets, tetIndex);
    const uint i0 = tet.particleIndices.x;
    const uint i1 = tet.particleIndices.y;
    const uint i2 = tet.particleIndices.z;
    const uint i3 = tet.particleIndices.w;

    const float4 p0Inv = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, i0);
    const float4 p1Inv = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, i1);
    const float4 p2Inv = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, i2);
    const float4 p3Inv = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, i3);

    const float w0 = p0Inv.w;
    const float w1 = p1Inv.w;
    const float w2 = p2Inv.w;
    const float w3 = p3Inv.w;
    if ((w0 + w1 + w2 + w3) <= kEpsilon)
    {
        return;
    }

    const float3 p0 = p0Inv.xyz;
    const float3 p1 = p1Inv.xyz;
    const float3 p2 = p2Inv.xyz;
    const float3 p3 = p3Inv.xyz;

    const float signedVolume = SignedTetVolume(p0, p1, p2, p3);
    const float restVolume = max(tet.restVolume, 0.0);
    const float constraint = signedVolume - restVolume;
    const float deficit = .10 * restVolume - signedVolume;
    // Healthy elements have zero barrier correction. Avoid computing its four
    // gradients/effective mass, retaining the cleared correction above.
    if (surfaceStabilizationMode == 1u && deficit <= 0.0) return;

    const float3 gradient0 = cross(p3 - p1, p2 - p1) / 6.0;
    const float3 gradient1 = cross(p2 - p0, p3 - p0) / 6.0;
    const float3 gradient2 = cross(p3 - p0, p1 - p0) / 6.0;
    const float3 gradient3 = cross(p1 - p0, p2 - p0) / 6.0;

    const float sumGradSq = w0 * dot(gradient0, gradient0) +
                            w1 * dot(gradient1, gradient1) +
                            w2 * dot(gradient2, gradient2) +
                            w3 * dot(gradient3, gradient3);
    if (surfaceStabilizationMode == 1u)
    {
        // Unilateral, zero-compliance constraint. Run AFTER attachment/contact
        // corrections, independently of elastic lambdas and material relaxation.
        if (sumGradSq <= 1.0e-20) return;
        const float scale = deficit / sumGradSq;
        GpuSoftTetCorrection barrier;
        barrier.correction0 = float4(w0 * scale * gradient0, 1.0);
        barrier.correction1 = float4(w1 * scale * gradient1, 1.0);
        barrier.correction2 = float4(w2 * scale * gradient2, 1.0);
        barrier.correction3 = float4(w3 * scale * gradient3, 1.0);
        CRESSIM_SB_STORE(g_SoftTetCorrections, tetIndex, barrier);
        return;
    }
    const float compliance = max(tet.compliance, 0.0);
    const float alpha = compliance / max(dt * dt, kEpsilon);
    const float lambda = CRESSIM_SB_LOAD(g_SoftTetLambdas, tetIndex);
    const float denominator = sumGradSq + alpha;
    if (denominator <= kEpsilon)
    {
        return;
    }

    const float deltaLambda = -(constraint + alpha * lambda) / denominator;
    CRESSIM_SB_STORE(g_SoftTetLambdas, tetIndex, lambda + deltaLambda);

    const float appliedLambda = deltaLambda;
    const float3 correction0 = w0 * appliedLambda * gradient0 * kSoftInternalRelaxation;
    const float3 correction1 = w1 * appliedLambda * gradient1 * kSoftInternalRelaxation;
    const float3 correction2 = w2 * appliedLambda * gradient2 * kSoftInternalRelaxation;
    const float3 correction3 = w3 * appliedLambda * gradient3 * kSoftInternalRelaxation;

    GpuSoftTetCorrection tetCorrection;
    tetCorrection.correction0 = float4(correction0, 0.0);
    tetCorrection.correction1 = float4(correction1, 0.0);
    tetCorrection.correction2 = float4(correction2, 0.0);
    tetCorrection.correction3 = float4(correction3, 0.0);
    CRESSIM_SB_STORE(g_SoftTetCorrections, tetIndex, tetCorrection);
}
