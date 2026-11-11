#include "physics_soft_surface_material.hlsli"
#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_solver_config.hlsli"
#include "physics_soft_surface_common.hlsli"
#include "physics_atomic_float.hlsli"
#include "physics_base.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticleVelocities);
CRESSIM_STRUCTURED_BUFFER(float, g_ParticleRadii);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleMaterialIndices);
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticleContactMaterials);
CRESSIM_STRUCTURED_BUFFER(GpuFluidSurfaceBodyParams, g_FluidSurfaceBodyParams);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSoftSurfaceSampleRefs);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidClothContactSupport);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_ParticleVelocityCorrections);

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint index = dispatchThreadID.x;
    if (index >= particleCount || fluidSurfaceTriangleCount == 0u ||
        CRESSIM_SB_LOAD(g_ParticleKinds, index) != kParticleKindFluid)
        return;
    const float4 self = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, index);
    if (self.w <= kEpsilon) return;
    const float radius = max(CRESSIM_SB_LOAD(g_ParticleRadii, index), 0.0);
    float bestDistance = 2.0 * radius + 2.0 * kContactSlop;
    uint4 best = 0xffffffffu;
    float3 bestWeights = 0.0;
    float3 normal = 0.0;
    float reactionScale = 0.0;
    float4 interaction = 0.0;
    uint bestBody = 0xffffffffu;
    bool oneWayCloth = false;
    [unroll]
    for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
    {
        const uint4 candidate = CRESSIM_SB_LOAD(
            g_FluidSoftSurfaceSampleRefs, index * kMaxFluidSoftSamplesPerParticle + slot);
        if (candidate.x >= particleCount || candidate.y >= particleCount ||
            candidate.z >= particleCount ||
            FluidSoftSurfaceSampleTriangleIndex(candidate.w) >= fluidSurfaceTriangleCount)
            continue;
        const uint body = CRESSIM_SB_LOAD(g_ParticleOwningSoftBodyIndices, candidate.x);
        if (body == 0xffffffffu) continue;
        const float4 params = CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, body).collision;
        if (params.x <= 0.5) continue;
        const float3 a = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, candidate.x).xyz;
        const float3 b = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, candidate.y).xyz;
        const float3 c = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, candidate.z).xyz;
        // Same clockwise surface convention as rendering and position contact.
        const float3 face = cross(c - a, b - a);
        const float faceLengthSq = dot(face, face);
        if (faceLengthSq <= 1.0e-12) continue;
        float3 weights;
        const float3 closest = ClosestPointOnSoftTriangle(self.xyz, a, b, c, weights);
        const float distance = length(self.xyz - closest);
        const bool cloth = (uint(params.w) & 3u) == 3u;
        const float4 candidateInteraction =
            CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, body).interaction;
        const float reach = candidateInteraction.y > 0.0
            ? radius * candidateInteraction.z : 0.0;
        if (distance > radius + max(2.0 * kContactSlop, reach) ||
            distance >= bestDistance) continue;
        bestDistance = distance;
        best = candidate;
        bestWeights = weights;
        normal = face * rsqrt(faceLengthSq);
        if ((uint(params.w) & 2u) != 0u && distance > 1e-8)
            normal = (self.xyz - closest) / distance;
        reactionScale = saturate(params.y);
        interaction = candidateInteraction;
        bestBody = body;
        oneWayCloth = cloth;
    }
    if (best.x == 0xffffffffu) return;

    const float3 wallVelocity =
        CRESSIM_SB_LOAD(g_ParticleVelocities, best.x).xyz * bestWeights.x +
        CRESSIM_SB_LOAD(g_ParticleVelocities, best.y).xyz * bestWeights.y +
        CRESSIM_SB_LOAD(g_ParticleVelocities, best.z).xyz * bestWeights.z;
    const float3 relativeVelocity =
        CRESSIM_SB_LOAD(g_ParticleVelocities, index).xyz - wallVelocity;
    const float normalVelocity = dot(relativeVelocity, normal);
    if (oneWayCloth)
    {
        const float step = max(dt, 1e-8);
        const float gap = max(bestDistance - radius, 0.0);
        const bool touching = bestDistance <= radius + 2.0 * kContactSlop;
        const float4 fluidMaterial = CRESSIM_SB_LOAD(g_ParticleContactMaterials,
            CRESSIM_SB_LOAD(g_ParticleMaterialIndices, index));
        const float4 wallMaterial =
            CRESSIM_SB_LOAD(g_ParticleContactMaterials,
                CRESSIM_SB_LOAD(g_ParticleMaterialIndices, best.x)) * bestWeights.x +
            CRESSIM_SB_LOAD(g_ParticleContactMaterials,
                CRESSIM_SB_LOAD(g_ParticleMaterialIndices, best.y)) * bestWeights.y +
            CRESSIM_SB_LOAD(g_ParticleContactMaterials,
                CRESSIM_SB_LOAD(g_ParticleMaterialIndices, best.z)) * bestWeights.z;
        const float restitution = (-normalVelocity > kRestitutionVelocityThreshold)
            ? saturate(max(fluidMaterial.y, wallMaterial.y)) : 0.0;
        const float impactSpeed = touching ? max(-normalVelocity, 0.0) * (1.0 + restitution) : 0.0;

        // Short-range wetting potential: attraction fades smoothly to zero.
        // This is adhesion, not an enforced/calibrated equilibrium contact angle.
        const float reach = interaction.z * radius;
        const float falloff = reach > 1e-8 ? saturate(1.0 - gap / reach) : 0.0;
        const float adhesionSpeed = interaction.y * falloff * falloff * step;
        // Never pull the center past its contact distance during the next step.
        // Outgoing drops can escape: we subtract only a bounded attraction.
        const float pull = min(adhesionSpeed,
            max(normalVelocity + impactSpeed + gap / step, 0.0));
        float3 deltaVelocity = normal * (impactSpeed - pull);

        if (touching)
        {
            const float4 support = CRESSIM_SB_LOAD(g_FluidClothContactSupport, index);
            const float supportSpeed = uint(support.w) == bestBody + 1u
                ? max(dot(support.xyz, normal), 0.0) / step : 0.0;
            // Position correction has already supported the particle, so retain
            // its load for Coulomb friction even when inward velocity is zero.
            // max avoids counting the same normal correction twice.
            const float loadSpeed = max(supportSpeed, impactSpeed) + adhesionSpeed;
            const float3 tangent = relativeVelocity - normalVelocity * normal;
            const float tangentSpeed = length(tangent);
            if (tangentSpeed > 1e-8)
            {
                const float friction = sqrt(max(fluidMaterial.x, 0.0) * max(wallMaterial.x, 0.0));
                const float staticFriction = sqrt(max(fluidMaterial.w, 0.0) * max(wallMaterial.w, 0.0));
                const float frictionSpeed = tangentSpeed <= staticFriction * loadSpeed
                    ? tangentSpeed : min(tangentSpeed, friction * loadSpeed);
                // Exact exponential relaxation: independent of substep count,
                // bounded, and applied to sliding relative to the moving cloth.
                const float remainingSpeed = (tangentSpeed - frictionSpeed) *
                    exp(-interaction.x * step);
                deltaVelocity -= tangent * (1.0 - remainingSpeed / tangentSpeed);
            }
        }
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_ParticleVelocityCorrections, index, deltaVelocity);
        return; // Deliberately no reaction written to cloth.
    }

    // Volumetric surfaces: drag only at contact; weak adhesion can act across
    // a short gap. Neither creates a solid barrier outside the contact radius.
    const float step = max(dt, 1e-8);
    const bool touching = bestDistance <= radius + 2.0 * kContactSlop;
    const float gap = max(bestDistance - radius, 0.0);
    const float reach = interaction.z * radius;
    const float falloff = reach > 1e-8 ? saturate(1.0 - gap / reach) : 0.0;
    const float adhesionSpeed = max(interaction.y, 0.0) * falloff * falloff * step;
    const float dragFraction = touching
        ? 1.0 - exp(-max(interaction.x, 0.0) * max(dt, 0.0)) : 0.0;
    if ((!touching || normalVelocity >= 0.0) && dragFraction <= 0.0 && adhesionSpeed <= 0.0) return;

    const float3 inverseMass = float3(
        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, best.x).w,
        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, best.y).w,
        CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, best.z).w);
    const float denominator = self.w +
        reactionScale * dot(inverseMass, bestWeights * bestWeights);
    if (denominator <= kEpsilon) return;
    const float4 fluidMaterial = CRESSIM_SB_LOAD(g_ParticleContactMaterials,
        CRESSIM_SB_LOAD(g_ParticleMaterialIndices, index));
    const float4 wallMaterial =
        CRESSIM_SB_LOAD(g_ParticleContactMaterials,
            CRESSIM_SB_LOAD(g_ParticleMaterialIndices, best.x)) * bestWeights.x +
        CRESSIM_SB_LOAD(g_ParticleContactMaterials,
            CRESSIM_SB_LOAD(g_ParticleMaterialIndices, best.y)) * bestWeights.y +
        CRESSIM_SB_LOAD(g_ParticleContactMaterials,
            CRESSIM_SB_LOAD(g_ParticleMaterialIndices, best.z)) * bestWeights.z;
    const float restitution = (-normalVelocity > kRestitutionVelocityThreshold)
        ? saturate(max(fluidMaterial.y, wallMaterial.y)) : 0.0;
    const float impactSpeed = touching ? (1.0 + restitution) * max(-normalVelocity, 0.0) : 0.0;
    const float normalImpulse = impactSpeed / denominator;
    // Bound the change in relative speed so attraction alone cannot close more
    // than the remaining gap in the next step. A fast departing drop can escape.
    const float pullSpeed = min(adhesionSpeed, max(normalVelocity + impactSpeed + gap / step, 0.0));
    float3 impulse = normal * (normalImpulse - pullSpeed / denominator);
    const float3 tangent = relativeVelocity - normalVelocity * normal;
    const float tangentSpeed = length(tangent);
    if (tangentSpeed > kEpsilon)
    {
        const float friction = sqrt(max(fluidMaterial.x, 0.0) * max(wallMaterial.x, 0.0));
        const float staticFriction = sqrt(max(fluidMaterial.w, 0.0) * max(wallMaterial.w, 0.0));
        const float stoppingImpulse = tangentSpeed / denominator;
        const float frictionImpulse = (stoppingImpulse <= staticFriction * normalImpulse)
            ? stoppingImpulse : min(stoppingImpulse, friction * normalImpulse);
        // Apply drag to the sliding left after friction, without overshooting
        // the wall's velocity. The same effective mass and opposite reaction
        // below conserve momentum when reactionScale is one.
        const float dragImpulse = max(stoppingImpulse - frictionImpulse, 0.0) * dragFraction;
        impulse -= tangent * ((frictionImpulse + dragImpulse) / tangentSpeed);
    }
    CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_ParticleVelocityCorrections, index, self.w * impulse);
    // Use the same barycentric weights in the effective mass and the reaction.
    // At reactionScale=1 this exchanges equal and opposite momentum.
    if (reactionScale > 0.0)
    {
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_ParticleVelocityCorrections, best.x,
            -reactionScale * inverseMass.x * bestWeights.x * impulse);
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_ParticleVelocityCorrections, best.y,
            -reactionScale * inverseMass.y * bestWeights.y * impulse);
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_ParticleVelocityCorrections, best.z,
            -reactionScale * inverseMass.z * bestWeights.z * impulse);
    }
}
