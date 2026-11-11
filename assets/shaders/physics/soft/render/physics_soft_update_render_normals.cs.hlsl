#include "physics_soft_render_dispatch_constants.hlsli"
#include "physics_base.hlsli"

struct GpuSoftRenderVertexTriangleRange
{
    uint start;
    uint count;
    uint reserved0;
    uint reserved1;
};

CRESSIM_STRUCTURED_BUFFER(float4, g_SoftRenderTriangleNormals);
CRESSIM_STRUCTURED_BUFFER(GpuSoftRenderVertexTriangleRange, g_SoftRenderVertexTriangleRanges);
CRESSIM_STRUCTURED_BUFFER(uint, g_SoftRenderVertexTriangleIndices);
CRESSIM_STRUCTURED_BUFFER(float4, g_SoftRenderFallbackNormals);
CRESSIM_RW_STRUCTURED_BUFFER(float4, g_SoftBodyRenderNormalsRW);

struct SoftRenderVertexBinding { uint4 particles; float4 weights; };
struct SoftRenderTriangleRestFrame { float4 edge1Angle0; float4 edge2Angle1; float4 normalArea; };
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint4, g_SoftRenderTriangleParticleIndices);
CRESSIM_STRUCTURED_BUFFER(SoftRenderVertexBinding, g_SoftRenderVertexBindings);
CRESSIM_STRUCTURED_BUFFER(SoftRenderTriangleRestFrame, g_SoftRenderTriangleRestFrames);

float3 TransportSmoothNormal(uint faceIndex, uint particle, float3 reference)
{
    const uint3 ids=CRESSIM_SB_LOAD(g_SoftRenderTriangleParticleIndices,faceIndex).xyz;
    const float3 p=CRESSIM_SB_LOAD(g_ParticlePositionsInvMass,ids.x).xyz;
    const float3 u=CRESSIM_SB_LOAD(g_ParticlePositionsInvMass,ids.y).xyz-p;
    const float3 v=CRESSIM_SB_LOAD(g_ParticlePositionsInvMass,ids.z).xyz-p;
    const float3 face=cross(u,v);
    const float area=length(face);
    const SoftRenderTriangleRestFrame rest=CRESSIM_SB_LOAD(g_SoftRenderTriangleRestFrames,faceIndex);
    if(area<=1e-12 || rest.normalArea.w<=1e-12) return 0.0;
    const float3 n=face/area;
    // Inverse-transpose of the surface deformation. Normal stretch follows
    // local volume preservation, so the smooth field rotates and stretches
    // with the tissue, rather than snapping to each small triangle's normal.
    const float3 q=float3(dot(reference,rest.edge1Angle0.xyz),
                         dot(reference,rest.edge2Angle1.xyz),
                         dot(reference,rest.normalArea.xyz)*area/rest.normalArea.w);
    const float3 transported=(cross(v,n)*q.x+cross(n,u)*q.y+face*q.z)/area;
    const float angle=particle==ids.x ? rest.edge1Angle0.w : particle==ids.y ?
        rest.edge2Angle1.w : max(3.14159265359-rest.edge1Angle0.w-rest.edge2Angle1.w,0.0);
    return transported*angle;
}

[numthreads(64, 1, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    const uint vertexIndex = dispatchThreadID.x;
    if (vertexIndex >= renderVertexCount)
    {
        return;
    }

    const GpuSoftRenderVertexTriangleRange range =
        CRESSIM_SB_LOAD(g_SoftRenderVertexTriangleRanges, vertexIndex);
    const float4 reference=CRESSIM_SB_LOAD(g_SoftRenderFallbackNormals,vertexIndex);
    uint particle=0u;
    if(reference.w>0.5)
        particle=CRESSIM_SB_LOAD(g_SoftRenderVertexBindings,vertexIndex).particles.x;
    float3 accumulated = float3(0.0, 0.0, 0.0);
    for (uint i = 0u; i < range.count; ++i)
    {
        const uint triangleIndex = CRESSIM_SB_LOAD(g_SoftRenderVertexTriangleIndices, range.start + i);
        accumulated += reference.w>0.5 ? TransportSmoothNormal(triangleIndex,particle,reference.xyz) :
            CRESSIM_SB_LOAD(g_SoftRenderTriangleNormals, triangleIndex).xyz;
    }

    float3 normal = accumulated;
    const float lenSq = dot(normal, normal);
    if (lenSq <= 1.0e-12)
    {
        normal = CRESSIM_SB_LOAD(g_SoftRenderFallbackNormals, vertexIndex).xyz;
    }
    else
    {
        normal *= rsqrt(lenSq);
    }

    CRESSIM_SB_STORE(g_SoftBodyRenderNormalsRW, vertexIndex, float4(normal, 0.0));
}
