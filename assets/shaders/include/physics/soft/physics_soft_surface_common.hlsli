#ifndef CRESSIM_NEO_PHYSICS_SOFT_SURFACE_COMMON_HLSLI
#define CRESSIM_NEO_PHYSICS_SOFT_SURFACE_COMMON_HLSLI

// Seven points cover the interior of every deforming surface triangle.  Each
// fluid particle retains only its sixteen closest points, which bounds both
// memory use and per-iteration work.
// Local sample 7 retains a whole contact triangle without a density sample.
static const uint kFluidSoftContactOnlySample = 7u;
static const uint kFluidSoftSamplesPerTriangle = 7u;
static const uint kMaxFluidSoftSamplesPerParticle = 16u;

float3 FluidSoftSurfaceSampleWeights(uint sampleIndex)
{
    switch (sampleIndex)
    {
    case 0u:
        return float3(1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    case 1u:
        return float3(0.6, 0.2, 0.2);
    case 2u:
        return float3(0.2, 0.6, 0.2);
    case 3u:
        return float3(0.2, 0.2, 0.6);
    case 4u:
        return float3(0.45, 0.45, 0.10);
    case 5u:
        return float3(0.45, 0.10, 0.45);
    default:
        return float3(0.10, 0.45, 0.45);
    }
}

float3 FluidSoftSurfaceSamplePosition(float3 a, float3 b, float3 c, uint sampleIndex)
{
    const float3 weights = FluidSoftSurfaceSampleWeights(sampleIndex);
    return a * weights.x + b * weights.y + c * weights.z;
}

// The low three bits identify one of the seven samples. The remaining bits keep
// the source triangle so later fluid passes can reuse this lookup instead of
// searching the complete deforming surface again.
uint PackFluidSoftSurfaceSample(uint triangleIndex, uint sampleIndex)
{
    return (triangleIndex << 3u) | (sampleIndex & 0x7u);
}

uint FluidSoftSurfaceSampleTriangleIndex(uint packedSample)
{
    return packedSample >> 3u;
}

uint FluidSoftSurfaceSampleLocalIndex(uint packedSample)
{
    return packedSample & 0x7u;
}

float FluidSoftSurfaceSampleWeight(float3 a, float3 b, float3 c, float smoothingRadius)
{
    const float triangleArea = 0.5 * length(cross(b - a, c - a));
    const float restDistance = max(0.6 * smoothingRadius, 1.0e-4);
    const float sampleArea = triangleArea / float(kFluidSoftSamplesPerTriangle);
    return clamp(sampleArea / (restDistance * restDistance), 0.0, 4.0);
}

float3 ClosestPointOnSoftTriangle(float3 queryPoint, float3 a, float3 b, float3 c,
                                  out float3 weights)
{
    const float3 ab = b - a;
    const float3 ac = c - a;
    const float3 ap = queryPoint - a;
    const float d1 = dot(ab, ap);
    const float d2 = dot(ac, ap);
    if (d1 <= 0.0 && d2 <= 0.0)
    {
        weights = float3(1.0, 0.0, 0.0);
        return a;
    }

    const float3 bp = queryPoint - b;
    const float d3 = dot(ab, bp);
    const float d4 = dot(ac, bp);
    if (d3 >= 0.0 && d4 <= d3)
    {
        weights = float3(0.0, 1.0, 0.0);
        return b;
    }

    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
    {
        const float v = d1 / max(d1 - d3, 1.0e-8);
        weights = float3(1.0 - v, v, 0.0);
        return a + v * ab;
    }

    const float3 cp = queryPoint - c;
    const float d5 = dot(ab, cp);
    const float d6 = dot(ac, cp);
    if (d6 >= 0.0 && d5 <= d6)
    {
        weights = float3(0.0, 0.0, 1.0);
        return c;
    }

    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
    {
        const float w = d2 / max(d2 - d6, 1.0e-8);
        weights = float3(1.0 - w, 0.0, w);
        return a + w * ac;
    }

    const float va = d3 * d6 - d5 * d4;
    if (va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0)
    {
        const float edgeDenom = max((d4 - d3) + (d5 - d6), 1.0e-8);
        const float w = (d4 - d3) / edgeDenom;
        weights = float3(0.0, 1.0 - w, w);
        return b + w * (c - b);
    }

    const float denom = max(va + vb + vc, 1.0e-8);
    const float v = vb / denom;
    const float w = vc / denom;
    weights = float3(1.0 - v - w, v, w);
    return a + ab * v + ac * w;
}

#endif // CRESSIM_NEO_PHYSICS_SOFT_SURFACE_COMMON_HLSLI
