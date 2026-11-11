#include "physics_particle_dispatch_constants.hlsli"
#include "physics_particle_types.hlsli"
#include "physics_fluid_anisotropy_common.hlsli"
#include "physics_soft_surface_common.hlsli"
#include "physics_soft_surface_material.hlsli"

CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(float, g_ParticleRadii);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidMaterialIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidMaterial, g_FluidMaterials);
CRESSIM_STRUCTURED_BUFFER(uint, g_FluidNeighborCounts);
CRESSIM_STRUCTURED_BUFFER(GpuParticleCandidatePair, g_FluidNeighborPairs);
CRESSIM_STRUCTURED_BUFFER(uint4, g_FluidSoftSurfaceSampleRefs);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleOwningSoftBodyIndices);
CRESSIM_STRUCTURED_BUFFER(GpuFluidSurfaceBodyParams, g_FluidSurfaceBodyParams);

CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidAnisotropy1RW);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidAnisotropy2RW);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidAnisotropy3RW);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_FluidRenderOffsetsRW);

// PhysX-inspired visual axes. Our covariance has world-length units, so these
// limits are relative to render radius, not a literal copy of SDK parameters.
static const float kFluidRenderAnisotropyScale = 2.0;
static const float kFluidRenderAnisotropyMin = 0.2;
static const float kFluidRenderAnisotropyMax = 2.0;
// Visual-only spreading: an isolated resting drop becomes wider, not a sphere.
// Pool interiors keep their neighbor-derived surface. No collision radius changes.
static const float kIsolatedSurfaceSpread = 1.65;
static const float kSurfaceDetachRadius = 1.8;
static const float kPoolNeighborWeight = 6.0;

float3x3 AxisTensor(float3 axis, float squaredLength)
{
    return float3x3(axis * axis.x, axis * axis.y, axis * axis.z) * squaredLength;
}

void WriteSurfaceShape(uint index, float radius, float neighborhood,
                       float3 axis1, float3 axis2, float3 axis3, float3 lengths)
{
    float3 offset = 0.0;
    // Only contact-only cloth is wetted here. Preserve volumetric tube rendering.
    // Cached references are produced by physics; this is not a new scene search.
    float bestDistance = kSurfaceDetachRadius * radius;
    float3 normal = 0.0;
    const float3 position = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, index).xyz;
    if (fluidSurfaceTriangleCount > 0u && neighborhood < 1.0)
    {
        [loop]
        for (uint slot = 0u; slot < kMaxFluidSoftSamplesPerParticle; ++slot)
        {
            const uint4 ref = CRESSIM_SB_LOAD(g_FluidSoftSurfaceSampleRefs,
                index * kMaxFluidSoftSamplesPerParticle + slot);
            if (ref.x >= particleCount || ref.y >= particleCount || ref.z >= particleCount ||
                FluidSoftSurfaceSampleTriangleIndex(ref.w) >= fluidSurfaceTriangleCount) continue;
            const uint owner = CRESSIM_SB_LOAD(g_ParticleOwningSoftBodyIndices, ref.x);
            if (owner == 0xffffffffu) continue;
            const float4 params = CRESSIM_SB_LOAD(g_FluidSurfaceBodyParams, owner).collision;
            if (params.x <= 0.5 || (uint(params.w) & 3u) != 3u) continue;
            const float3 a = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, ref.x).xyz;
            const float3 b = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, ref.y).xyz;
            const float3 c = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, ref.z).xyz;
            const float3 face = cross(b - a, c - a);
            if (dot(face, face) < 1e-12) continue;
            float3 weights;
            const float3 closest = ClosestPointOnSoftTriangle(position, a, b, c, weights);
            const float distance = length(position - closest);
            if (distance >= bestDistance) continue;
            bestDistance = distance;
            normal = normalize(face);
            if (dot(normal, position - closest) < 0) normal = -normal;
        }
    }
    const float contact = 1.0 - smoothstep(radius, kSurfaceDetachRadius * radius, bestDistance);
    const float blend = contact * (1.0 - neighborhood);
    if (blend > 0.0 && dot(normal, normal) > 0.5)
    {
        const float spread = kIsolatedSurfaceSpread;
        const float height = radius / (spread * spread);
        // Mix shape tensors, not rotated axis vectors: axes remain perpendicular,
        // with no flip when a drop moves between round and flattened shapes.
        float3x3 shape = AxisTensor(axis1, lengths.x * lengths.x) +
                        AxisTensor(axis2, lengths.y * lengths.y) +
                        AxisTensor(axis3, lengths.z * lengths.z);
        const float tangentSquared = radius * radius * spread * spread;
        const float3x3 resting = FluidAnisotropyIdentity() * tangentSquared +
            AxisTensor(normal, height * height - tangentSquared);
        shape = shape * (1.0 - blend) + resting * blend;
        float3x3 basis;
        float3 squaredLengths;
        FluidAnisotropyEigenDecomposition(shape, basis, squaredLengths);
        axis1 = normalize(float3(basis[0][0], basis[1][0], basis[2][0]));
        axis2 = normalize(float3(basis[0][1], basis[1][1], basis[2][1]));
        axis3 = normalize(float3(basis[0][2], basis[1][2], basis[2][2]));
        FluidAnisotropySortDescending(squaredLengths, axis1, axis2, axis3);
        const float volume = lerp(lengths.x * lengths.y * lengths.z,
                                 radius * radius * radius, blend);
        lengths = sqrt(max(squaredLengths, radius * radius * 1e-6));
        lengths *= pow(volume / max(lengths.x * lengths.y * lengths.z, 1e-20), 1.0 / 3.0);
        const float3 projections = float3(dot(axis1, normal), dot(axis2, normal), dot(axis3, normal));
        const float normalExtent = length(projections * lengths);
        // Lower only the displayed center so the flattened drop stays supported.
        offset = -normal * max(bestDistance - normalExtent, 0.0) * blend;
    }
    CRESSIM_SB_STORE(g_FluidAnisotropy1RW, index, float4(axis1, lengths.x));
    CRESSIM_SB_STORE(g_FluidAnisotropy2RW, index, float4(axis2, lengths.y));
    CRESSIM_SB_STORE(g_FluidAnisotropy3RW, index, float4(axis3, lengths.z));
    CRESSIM_SB_STORE(g_FluidRenderOffsetsRW, index, float4(offset, blend));
}

float3 SafeNormalize(float3 value, float3 fallback)
{
    const float lenSq = dot(value, value);
    return lenSq > 1.0e-8 ? value * rsqrt(lenSq) : fallback;
}

void WriteIsotropicAnisotropy(uint particleIndex, float scale)
{
    CRESSIM_SB_STORE(g_FluidAnisotropy1RW, particleIndex, float4(1.0, 0.0, 0.0, scale));
    CRESSIM_SB_STORE(g_FluidAnisotropy2RW, particleIndex, float4(0.0, 1.0, 0.0, scale));
    CRESSIM_SB_STORE(g_FluidAnisotropy3RW, particleIndex, float4(0.0, 0.0, 1.0, scale));
    CRESSIM_SB_STORE(g_FluidRenderOffsetsRW, particleIndex, float4(0, 0, 0, 0));
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint particleIndex = dispatchThreadID.x;
    if (particleIndex >= particleCount)
    {
        return;
    }

    const float radius = max(CRESSIM_SB_LOAD(g_ParticleRadii, particleIndex), 1.0e-4);
    if (CRESSIM_SB_LOAD(g_ParticleKinds, particleIndex) != kParticleKindFluid)
    {
        WriteIsotropicAnisotropy(particleIndex, radius);
        return;
    }

    const uint fluidMaterialIndex = CRESSIM_SB_LOAD(g_FluidMaterialIndices, particleIndex);
    const GpuFluidMaterial fluidMaterial = CRESSIM_SB_LOAD(g_FluidMaterials, fluidMaterialIndex);
    const float supportRadius = max(fluidMaterial.smoothingRadius, radius);
    const float inverseSupportRadius = rcp(supportRadius);
    const float renderRadius = radius;
    const float isotropicScale = max(kFluidRenderAnisotropyMin * renderRadius, radius);
    const float3 selfPosition = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, particleIndex).xyz;
    const uint neighborCount = CRESSIM_SB_LOAD(g_FluidNeighborCounts, particleIndex);
    const uint neighborOffset = particleIndex * maxFluidNeighborhood;

    float3 weightedMean = float3(0.0, 0.0, 0.0);
    float weightSum = 0.0;

    [loop]
    for (uint i = 0u; i < neighborCount; ++i)
    {
        const GpuParticleCandidatePair pair =
            CRESSIM_SB_LOAD(g_FluidNeighborPairs, neighborOffset + i);
        const uint neighborIndex = pair.indexB;
        if (CRESSIM_SB_LOAD(g_ParticleKinds, neighborIndex) != kParticleKindFluid)
        {
            continue;
        }

        const float3 neighborPosition =
            CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, neighborIndex).xyz;
        const float3 delta = selfPosition - neighborPosition;
        const float distanceSq = dot(delta, delta);
        if (distanceSq <= 0.0)
        {
            continue;
        }

        const float distance = sqrt(distanceSq);
        if (distance >= supportRadius)
        {
            continue;
        }

        const float weight = FluidAnisotropyWeight(distance, inverseSupportRadius);
        weightSum += weight;
        weightedMean += neighborPosition * weight;
    }

    const float neighborhood = smoothstep(0.0, kPoolNeighborWeight, weightSum);
    if (weightSum <= 1e-6)
    {
        WriteSurfaceShape(particleIndex, radius, 0.0,
            float3(1, 0, 0), float3(0, 1, 0), float3(0, 0, 1), isotropicScale.xxx);
        return;
    }

    weightedMean /= weightSum;

    float3x3 covariance = float3x3(0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0);

    [loop]
    for (uint i = 0u; i < neighborCount; ++i)
    {
        const GpuParticleCandidatePair pair =
            CRESSIM_SB_LOAD(g_FluidNeighborPairs, neighborOffset + i);
        const uint neighborIndex = pair.indexB;
        if (CRESSIM_SB_LOAD(g_ParticleKinds, neighborIndex) != kParticleKindFluid)
        {
            continue;
        }

        const float3 neighborPosition =
            CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, neighborIndex).xyz;
        const float3 delta = selfPosition - neighborPosition;
        const float distanceSq = dot(delta, delta);
        if (distanceSq <= 0.0)
        {
            continue;
        }

        const float distance = sqrt(distanceSq);
        if (distance >= supportRadius)
        {
            continue;
        }

        const float weight = FluidAnisotropyWeight(distance, inverseSupportRadius);
        const float3 centered = neighborPosition - weightedMean;
        covariance += float3x3(weight * centered.x * centered.x,
                               weight * centered.x * centered.y,
                               weight * centered.x * centered.z,
                               weight * centered.y * centered.x,
                               weight * centered.y * centered.y,
                               weight * centered.y * centered.z,
                               weight * centered.z * centered.x,
                               weight * centered.z * centered.y,
                               weight * centered.z * centered.z);
    }

    covariance /= weightSum;
    covariance[0][1] = covariance[1][0] = 0.5 * (covariance[0][1] + covariance[1][0]);
    covariance[0][2] = covariance[2][0] = 0.5 * (covariance[0][2] + covariance[2][0]);
    covariance[1][2] = covariance[2][1] = 0.5 * (covariance[1][2] + covariance[2][1]);

    float3x3 basis;
    float3 eigenValues;
    FluidAnisotropyEigenDecomposition(covariance, basis, eigenValues);

    float3 axis1 = SafeNormalize(float3(basis[0][0], basis[1][0], basis[2][0]),
                                 float3(1.0, 0.0, 0.0));
    float3 axis2 = SafeNormalize(float3(basis[0][1], basis[1][1], basis[2][1]),
                                 float3(0.0, 1.0, 0.0));
    float3 axis3 = SafeNormalize(float3(basis[0][2], basis[1][2], basis[2][2]),
                                 float3(0.0, 0.0, 1.0));
    FluidAnisotropySortDescending(eigenValues, axis1, axis2, axis3);

    float3 lambda = sqrt(eigenValues);
    lambda *= kFluidRenderAnisotropyScale;
    lambda = FluidAnisotropyClamp(lambda,
                                  kFluidRenderAnisotropyMin * renderRadius,
                                  kFluidRenderAnisotropyMax * renderRadius);
    // Distance-weighted influence vanishes smoothly at the neighbor-search edge.
    // There is no longer a four-neighbor sphere/ellipsoid switch.
    lambda = lerp(float3(radius, radius, radius), lambda, neighborhood);
    WriteSurfaceShape(particleIndex, radius, neighborhood, axis1, axis2, axis3, lambda);
}
