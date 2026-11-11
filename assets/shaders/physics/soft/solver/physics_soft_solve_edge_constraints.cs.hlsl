#include "physics_particle_dispatch_constants.hlsli"
#include "physics_solver_config.hlsli"
#include "physics_particle_types.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(GpuSoftEdge, g_SoftEdges);
CRESSIM_STRUCTURED_BUFFER(GpuSoftConstraintRange, g_ParticleEdgeRanges);
CRESSIM_STRUCTURED_BUFFER(GpuSoftIncidentEdge, g_ParticleIncidentEdges);
CRESSIM_RW_STRUCTURED_BUFFER(float, g_SoftEdgeLambdas);
CRESSIM_RW_STRUCTURED_BUFFER(GpuSoftEdgeCorrection, g_SoftEdgeCorrections);

uint PointAttachmentDegree(uint particle)
{
    const GpuSoftConstraintRange range=CRESSIM_SB_LOAD(g_ParticleEdgeRanges,particle);
    uint count=0u;
    for(uint i=0u;i<range.count;++i) {
        const uint index=CRESSIM_SB_LOAD(g_ParticleIncidentEdges,range.start+i).edgeIndex;
        const GpuSoftEdge e=CRESSIM_SB_LOAD(g_SoftEdges,index);
        if(e.enabled!=0u && e.oneWay==0u && e.restLength<=1e-8)++count;
    }
    return count;
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint edgeIndex = dispatchThreadID.x;
    if (edgeIndex >= softEdgeCount)
    {
        return;
    }

    const GpuSoftEdge edge = CRESSIM_SB_LOAD(g_SoftEdges, edgeIndex);
    GpuSoftEdgeCorrection edgeCorrection;
    edgeCorrection.correctionA = float4(0.0, 0.0, 0.0, 0.0);
    edgeCorrection.correctionB = float4(0.0, 0.0, 0.0, 0.0);

    const bool pointPass=surfaceStabilizationMode==2u;
    if (edge.enabled == 0u || (pointPass && (edge.oneWay!=0u || edge.restLength>1e-8)))
    {
        CRESSIM_SB_STORE(g_SoftEdgeCorrections, edgeIndex, edgeCorrection);
        return;
    }

    const uint particleA = edge.particleA;
    const uint particleB = edge.particleB;

    const float4 positionInvMassA = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, particleA);
    const float4 positionInvMassB = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, particleB);
    const float wA = positionInvMassA.w;
    // Treat B as an externally moving anchor for this constraint only. Its
    // actual inverse mass remains unchanged for its own tissue simulation.
    const float wB = edge.oneWay != 0u ? 0.0 : positionInvMassB.w;
    const float wSum = wA + wB;
    if (wSum <= kEpsilon)
    {
        CRESSIM_SB_STORE(g_SoftEdgeCorrections, edgeIndex, edgeCorrection);
        return;
    }

    const float3 delta = positionInvMassB.xyz - positionInvMassA.xyz;
    const float lengthSq = dot(delta, delta);
    if (lengthSq <= kEpsilon && edge.minimumDistance == 0u)
    {
        CRESSIM_SB_STORE(g_SoftEdgeCorrections, edgeIndex, edgeCorrection);
        return;
    }

    const float length = sqrt(lengthSq);
    const float3 initialDirection=float3(edge.separationDirection&1023u,
        (edge.separationDirection>>10u)&1023u,(edge.separationDirection>>20u)&1023u)-511.0;
    const bool normalSeparation=edge.minimumDistance==2u;
    const float3 direction=normalSeparation || length<=1e-8 ? normalize(initialDirection):delta/length;
    const float3 gradientA = -direction;
    const float3 gradientB = -gradientA;
    const float compliance = max(edge.compliance, 0.0);
    const float alpha = compliance / max(dt * dt, kEpsilon);
    const float constraint = (normalSeparation ? dot(delta,direction):length) - edge.restLength;
    const float lambda = CRESSIM_SB_LOAD(g_SoftEdgeLambdas, edgeIndex);
    const float denominator = wSum + alpha;
    if (denominator <= kEpsilon)
    {
        CRESSIM_SB_STORE(g_SoftEdgeCorrections, edgeIndex, edgeCorrection);
        return;
    }

    const float unrestrictedDelta=-(constraint + alpha * lambda)/denominator;
    const float candidateLambda=lambda+unrestrictedDelta;
    const float nextLambda=edge.minimumDistance!=0u ? max(candidateLambda,0.0):candidateLambda;
    const float deltaLambda=edge.minimumDistance!=0u ? nextLambda-lambda:unrestrictedDelta;
    CRESSIM_SB_STORE(g_SoftEdgeLambdas, edgeIndex, nextLambda);

    float relaxation=kSoftInternalRelaxation;
    if(pointPass) {
        // Independent point pairs have an exact mass-weighted projection. Keep
        // shared-point networks relaxed; simultaneous full projections there
        // would sum incompatible corrections at a common vertex.
        const uint degree=max(PointAttachmentDegree(particleA),PointAttachmentDegree(particleB));
        relaxation=degree<=1u ? 1.0:min(kSoftInternalRelaxation,1.0/degree);
    }
    const float3 correctionA = wA * deltaLambda * gradientA * relaxation;
    const float3 correctionB = wB * deltaLambda * gradientB * relaxation;
    edgeCorrection.correctionA = float4(correctionA, 0.0);
    edgeCorrection.correctionB = float4(correctionB, 0.0);
    CRESSIM_SB_STORE(g_SoftEdgeCorrections, edgeIndex, edgeCorrection);
}
