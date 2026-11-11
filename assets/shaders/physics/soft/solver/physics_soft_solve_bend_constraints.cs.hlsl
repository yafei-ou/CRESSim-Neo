#include "physics_particle_dispatch_constants.hlsli"
#include "physics_solver_config.hlsli"
#include "physics_particle_types.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(GpuSoftBend, g_SoftBends);
CRESSIM_RW_STRUCTURED_BUFFER(float, g_SoftBendLambdas);
CRESSIM_RW_STRUCTURED_BUFFER(GpuSoftBendCorrection, g_SoftBendCorrections);

static void StoreZeroCorrection(uint bendIndex)
{
    GpuSoftBendCorrection bendCorrection;
    bendCorrection.correction0 = float4(0.0, 0.0, 0.0, 0.0);
    bendCorrection.correction1 = float4(0.0, 0.0, 0.0, 0.0);
    bendCorrection.correction2 = float4(0.0, 0.0, 0.0, 0.0);
    bendCorrection.correction3 = float4(0.0, 0.0, 0.0, 0.0);
    CRESSIM_SB_STORE(g_SoftBendCorrections, bendIndex, bendCorrection);
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint bendIndex = dispatchThreadID.x;
    if (bendIndex >= softBendCount)
    {
        return;
    }

    const GpuSoftBend bend = CRESSIM_SB_LOAD(g_SoftBends, bendIndex);
    const float4 positionInvMass0 = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bend.particle0);
    const float4 positionInvMass1 = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bend.particle1);
    const float4 positionInvMass2 = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bend.particle2);

    // Cloth: signed angle between the triangles sharing edge (0,1).
    // Opposite vertices are 2 and 3. atan2 remains well behaved at a flat rest shape.
    if (bend.particle3 != 0xffffffffu)
    {
        const float4 p3 = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, bend.particle3);
        const float3 edge = positionInvMass1.xyz - positionInvMass0.xyz;
        const float3 d2 = positionInvMass2.xyz - positionInvMass0.xyz;
        const float3 d3 = p3.xyz - positionInvMass0.xyz;
        const float3 n0 = cross(edge, d2);
        const float3 n1 = cross(d3, edge);
        const float edgeSq = dot(edge, edge);
        const float n0Sq = dot(n0, n0), n1Sq = dot(n1, n1);
        if (edgeSq <= 1e-12 || n0Sq <= 1e-16 || n1Sq <= 1e-16)
        {
            StoreZeroCorrection(bendIndex);
            return;
        }
        const float edgeLength = sqrt(edgeSq);
        const float3 normal0 = n0 * rsqrt(n0Sq), normal1 = n1 * rsqrt(n1Sq);
        const float angle = atan2(dot(edge / edgeLength, cross(normal0, normal1)),
                                  dot(normal0, normal1));
        float constraint = angle - bend.restAngle;
        if (constraint > 3.14159265) constraint -= 6.28318531;
        if (constraint < -3.14159265) constraint += 6.28318531;
        const float3 g2 = -edgeLength * n0 / n0Sq;
        const float3 g3 = -edgeLength * n1 / n1Sq;
        const float t2 = dot(d2, edge) / edgeSq, t3 = dot(d3, edge) / edgeSq;
        const float3 g0 = (t2 - 1.0) * g2 + (t3 - 1.0) * g3;
        const float3 g1 = -t2 * g2 - t3 * g3;
        const float alpha = max(bend.compliance, 0.0) / max(dt * dt, kEpsilon);
        const float denominator = positionInvMass0.w * dot(g0, g0) +
            positionInvMass1.w * dot(g1, g1) + positionInvMass2.w * dot(g2, g2) +
            p3.w * dot(g3, g3) + alpha;
        if (denominator <= kEpsilon)
        {
            StoreZeroCorrection(bendIndex);
            return;
        }
        const float lambda = CRESSIM_SB_LOAD(g_SoftBendLambdas, bendIndex);
        const float deltaLambda = -(constraint + alpha * lambda) / denominator;
        CRESSIM_SB_STORE(g_SoftBendLambdas, bendIndex, lambda + deltaLambda);
        GpuSoftBendCorrection correction;
        correction.correction0 = float4(positionInvMass0.w * deltaLambda * g0 * kSoftInternalRelaxation, 0.0);
        correction.correction1 = float4(positionInvMass1.w * deltaLambda * g1 * kSoftInternalRelaxation, 0.0);
        correction.correction2 = float4(positionInvMass2.w * deltaLambda * g2 * kSoftInternalRelaxation, 0.0);
        correction.correction3 = float4(p3.w * deltaLambda * g3 * kSoftInternalRelaxation, 0.0);
        CRESSIM_SB_STORE(g_SoftBendCorrections, bendIndex, correction);
        return;
    }

    const float w0 = positionInvMass0.w;
    const float w1 = positionInvMass1.w;
    const float w2 = positionInvMass2.w;
    if (w0 + w1 + w2 <= kEpsilon)
    {
        StoreZeroCorrection(bendIndex);
        return;
    }

    const float3 edge0 = positionInvMass0.xyz - positionInvMass1.xyz;
    const float3 edge1 = positionInvMass2.xyz - positionInvMass1.xyz;
    const float length0Sq = dot(edge0, edge0);
    const float length1Sq = dot(edge1, edge1);
    if (length0Sq <= kEpsilon || length1Sq <= kEpsilon)
    {
        StoreZeroCorrection(bendIndex);
        return;
    }

    const float length0 = sqrt(length0Sq);
    const float length1 = sqrt(length1Sq);
    const float3 dir0 = edge0 / length0;
    const float3 dir1 = edge1 / length1;
    const float cosTheta = clamp(dot(dir0, dir1), -1.0 + 1.0e-4, 1.0 - 1.0e-4);
    const float sinThetaSq = max(1.0 - cosTheta * cosTheta, 1.0e-8);
    const float sinTheta = sqrt(sinThetaSq);
    const float theta = acos(cosTheta);

    const float3 gradient0 = -(dir1 - cosTheta * dir0) / max(length0 * sinTheta, kEpsilon);
    const float3 gradient2 = -(dir0 - cosTheta * dir1) / max(length1 * sinTheta, kEpsilon);
    const float3 gradient1 = -(gradient0 + gradient2);

    const float denominator =
        w0 * dot(gradient0, gradient0) + w1 * dot(gradient1, gradient1) +
        w2 * dot(gradient2, gradient2);
    const float compliance = max(bend.compliance, 0.0);
    const float alpha = compliance / max(dt * dt, kEpsilon);
    if (denominator + alpha <= kEpsilon)
    {
        StoreZeroCorrection(bendIndex);
        return;
    }

    const float constraint = theta - bend.restAngle;
    const float lambda = CRESSIM_SB_LOAD(g_SoftBendLambdas, bendIndex);
    const float deltaLambda = -(constraint + alpha * lambda) / (denominator + alpha);
    CRESSIM_SB_STORE(g_SoftBendLambdas, bendIndex, lambda + deltaLambda);

    GpuSoftBendCorrection bendCorrection;
    bendCorrection.correction0 = float4(w0 * deltaLambda * gradient0 * kSoftInternalRelaxation, 0.0);
    bendCorrection.correction1 = float4(w1 * deltaLambda * gradient1 * kSoftInternalRelaxation, 0.0);
    bendCorrection.correction2 = float4(w2 * deltaLambda * gradient2 * kSoftInternalRelaxation, 0.0);
    bendCorrection.correction3 = float4(0.0, 0.0, 0.0, 0.0);
    CRESSIM_SB_STORE(g_SoftBendCorrections, bendIndex, bendCorrection);
}
