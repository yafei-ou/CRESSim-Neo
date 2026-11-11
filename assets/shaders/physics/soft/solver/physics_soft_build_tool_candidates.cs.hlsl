#include "physics_particle_dispatch_constants.hlsli"
#include "physics_math.hlsli"
#include "physics_shape_common.hlsli"
#include "physics_rigid_broad_phase_types.hlsli"
#include "physics_rigid_types.hlsli"

cbuffer ToolCandidatePadding { float candidatePadding; float3 unusedPadding; };
CRESSIM_STRUCTURED_BUFFER(float4,g_Positions);
CRESSIM_STRUCTURED_BUFFER(float4,g_Previous);
CRESSIM_STRUCTURED_BUFFER(uint4,g_Metadata);
CRESSIM_STRUCTURED_BUFFER(uint4,g_Triangles);
CRESSIM_STRUCTURED_BUFFER(GpuColliderBroadPhaseData,g_Colliders);
CRESSIM_STRUCTURED_BUFFER(GpuColliderGeometryData,g_Geometry);
CRESSIM_STRUCTURED_BUFFER(float4,g_RigidPositions);
CRESSIM_STRUCTURED_BUFFER(float4,g_RigidRotations);
CRESSIM_STRUCTURED_BUFFER(float4,g_OldRigidPositions);
CRESSIM_STRUCTURED_BUFFER(float4,g_OldRigidRotations);
CRESSIM_STRUCTURED_BUFFER(float4,g_Scales);
// Element zero stores (count, capacity). Remaining elements are pair IDs.
CRESSIM_RW_STRUCTURED_BUFFER(uint2,g_ToolCandidates);

void bounds(uint body,GpuColliderGeometryData geometry,uint shape,bool previous,
            out float3 low,out float3 high,out float radius)
{
    float3 origin=previous ? CRESSIM_SB_LOAD(g_OldRigidPositions,body).xyz:CRESSIM_SB_LOAD(g_RigidPositions,body).xyz;
    float4 rotation=previous ? CRESSIM_SB_LOAD(g_OldRigidRotations,body):CRESSIM_SB_LOAD(g_RigidRotations,body);
    origin+=QuaternionRotate(rotation,geometry.localPosition.xyz);
    rotation=QuaternionMul(rotation,geometry.localOrientation);
    float3 p,q;
    if(shape==0u) { p=q=origin;radius=SphereRadius(geometry.shapeParams,CRESSIM_SB_LOAD(g_Scales,body)); }
    else CapsuleSegment(origin,rotation,geometry.shapeParams,CRESSIM_SB_LOAD(g_Scales,body),p,q,radius);
    low=min(p,q);high=max(p,q);
}

[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    const uint triangleIndex=id.x,collider=id.y;
    if(triangleIndex>=fluidSurfaceTriangleCount || collider>=rigidColliderCount)return;
    GpuColliderBroadPhaseData info=CRESSIM_SB_LOAD(g_Colliders,collider);
    if(info.enabledFlag==0 || info.reserved1==0 || info.shapeType==kColliderBox ||
       CRESSIM_SB_LOAD(g_RigidPositions,info.ownerBody).w>0)return;
    uint3 indices=CRESSIM_SB_LOAD(g_Triangles,triangleIndex).xyz;
    if(any(indices>=particleCount))return;
    uint4 meta=CRESSIM_SB_LOAD(g_Metadata,indices.x);
    if(meta.x!=info.environmentIndex || (meta.w&info.collisionLayer)==0 ||
       (meta.z&info.collisionMask)==0)return;
    float3 a=CRESSIM_SB_LOAD(g_Positions,indices.x).xyz;
    float3 b=CRESSIM_SB_LOAD(g_Positions,indices.y).xyz;
    float3 c=CRESSIM_SB_LOAD(g_Positions,indices.z).xyz;
    float3 ap=CRESSIM_SB_LOAD(g_Previous,indices.x).xyz;
    float3 bp=CRESSIM_SB_LOAD(g_Previous,indices.y).xyz;
    float3 cp=CRESSIM_SB_LOAD(g_Previous,indices.z).xyz;
    float3 triangleLow=min(min(min(a,b),c),min(min(ap,bp),cp));
    float3 triangleHigh=max(max(max(a,b),c),max(max(ap,bp),cp));
    GpuColliderGeometryData geometry=CRESSIM_SB_LOAD(g_Geometry,collider);
    float3 low,high,oldLow,oldHigh;float radius,oldRadius;
    bounds(info.ownerBody,geometry,info.shapeType,false,low,high,radius);
    bounds(info.ownerBody,geometry,info.shapeType,true,oldLow,oldHigh,oldRadius);
    low=min(low,oldLow)-max(radius,oldRadius)-candidatePadding;
    high=max(high,oldHigh)+max(radius,oldRadius)+candidatePadding;
    if(any(high<triangleLow) || any(low>triangleHigh))return;
    uint slot;
    InterlockedAdd(CRESSIM_SB_REF(g_ToolCandidates,0).x,1u,slot);
    if(slot>=CRESSIM_SB_LOAD(g_ToolCandidates,0).y)return;
    CRESSIM_SB_STORE(g_ToolCandidates,slot+1u,uint2(triangleIndex,collider));
}
