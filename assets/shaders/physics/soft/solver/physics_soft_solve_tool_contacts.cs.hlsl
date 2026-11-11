#include "physics_particle_dispatch_constants.hlsli"
#include "physics_atomic_float.hlsli"
#include "physics_math.hlsli"
#include "physics_shape_common.hlsli"
#include "physics_rigid_broad_phase_types.hlsli"
#include "physics_rigid_types.hlsli"
#include "physics_tool_triangle.hlsli"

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
CRESSIM_STRUCTURED_BUFFER(float4,g_Materials);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_Corrections);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_Counts);
#ifdef CRESSIM_TOOL_CANDIDATES
CRESSIM_STRUCTURED_BUFFER(uint2,g_ToolCandidates);
#endif

void segment(uint body,GpuColliderGeometryData geometry,uint shape,bool previous,
             out float3 p,out float3 q,out float radius)
{
    float3 origin=previous ? CRESSIM_SB_LOAD(g_OldRigidPositions,body).xyz:CRESSIM_SB_LOAD(g_RigidPositions,body).xyz;
    float4 rotation=previous ? CRESSIM_SB_LOAD(g_OldRigidRotations,body):CRESSIM_SB_LOAD(g_RigidRotations,body);
    origin+=QuaternionRotate(rotation,geometry.localPosition.xyz);
    rotation=QuaternionMul(rotation,geometry.localOrientation);
    if(shape==0u) { p=q=origin;radius=SphereRadius(geometry.shapeParams,CRESSIM_SB_LOAD(g_Scales,body)); }
    else CapsuleSegment(origin,rotation,geometry.shapeParams,CRESSIM_SB_LOAD(g_Scales,body),p,q,radius);
}
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
#ifdef CRESSIM_TOOL_CANDIDATES
    const uint2 header=CRESSIM_SB_LOAD(g_ToolCandidates,0);
    if(id.x>=min(header.x,header.y))return;
    const uint2 pair=CRESSIM_SB_LOAD(g_ToolCandidates,id.x+1u);
    uint triangleIndex=pair.x,collider=pair.y;
#else
    uint triangleIndex=id.x,collider=id.y;
#endif
    if(triangleIndex>=fluidSurfaceTriangleCount || collider>=rigidColliderCount) return;
    GpuColliderBroadPhaseData info=CRESSIM_SB_LOAD(g_Colliders,collider);
    if(info.enabledFlag==0 || info.reserved1==0 || info.shapeType==kColliderBox ||
       CRESSIM_SB_LOAD(g_RigidPositions,info.ownerBody).w>0) return;
    const uint4 triangleData=CRESSIM_SB_LOAD(g_Triangles,triangleIndex);
    uint3 indices=triangleData.xyz;
    const bool cutFace=(triangleData.w&1u)!=0u;
    if(any(indices>=particleCount)) return;
    uint4 meta=CRESSIM_SB_LOAD(g_Metadata,indices.x);
    if(meta.x!=info.environmentIndex || (meta.w&info.collisionLayer)==0 || (meta.z&info.collisionMask)==0) return;
    float4 a=CRESSIM_SB_LOAD(g_Positions,indices.x),b=CRESSIM_SB_LOAD(g_Positions,indices.y),c=CRESSIM_SB_LOAD(g_Positions,indices.z);
    if(dot(cross(b.xyz-a.xyz,c.xyz-a.xyz),cross(b.xyz-a.xyz,c.xyz-a.xyz))<1e-16) return;
    GpuColliderGeometryData geometry=CRESSIM_SB_LOAD(g_Geometry,collider);
    float3 p,q;float radius;segment(info.ownerBody,geometry,info.shapeType,false,p,q,radius);
    radius+=0.0005;
    if(!ToolTriangleBounds(p,q,radius,a.xyz,b.xyz,c.xyz)) return;
    float3 tool,w,surface;ToolTriangleClosest(p,q,a.xyz,b.xyz,c.xyz,tool,w,surface);
    float distance=length(surface-tool);
    if(distance>=radius) return;
    float3 ap=CRESSIM_SB_LOAD(g_Previous,indices.x).xyz,bp=CRESSIM_SB_LOAD(g_Previous,indices.y).xyz,cp=CRESSIM_SB_LOAD(g_Previous,indices.z).xyz;
    float3 oldP,oldQ;float oldRadius;segment(info.ownerBody,geometry,info.shapeType,true,oldP,oldQ,oldRadius);
    float3 oldTool,oldW,oldSurface;ToolTriangleClosest(oldP,oldQ,ap,bp,cp,oldTool,oldW,oldSurface);
    float3 normal=distance>1e-7 ? (surface-tool)/distance:SafeNormalize(oldSurface-oldTool,SafeNormalize(cross(b.xyz-a.xyz,c.xyz-a.xyz),float3(0,1,0)));
    // The two new sides initially occupy the same place. A closest-point
    // direction would push BOTH copies to the same side of the blade. Their
    // oriented material sides instead open the wound around its thickness.
    if(cutFace)normal=SafeNormalize(cross(b.xyz-a.xyz,c.xyz-a.xyz),float3(0,1,0));
    float3 oldDelta=oldSurface-oldTool;
    if(!cutFace && dot(normal,oldDelta)<0 && length(oldDelta)>1e-6) normal=-normal;
    float depth=radius-dot(surface-tool,normal);
    if(depth<=0)return;
    float3 inverseMass=float3(a.w,b.w,c.w);
    float denominator=dot(inverseMass,w*w);
    if(denominator<1e-12) return;
    float3 previousSurface=ap*w.x+bp*w.y+cp*w.z;
    float along=dot(q-p,q-p)>1e-12 ? saturate(dot(tool-p,q-p)/dot(q-p,q-p)):0;
    float3 relative=(surface-previousSurface)-(tool-lerp(oldP,oldQ,along));
    float3 tangent=relative-normal*dot(relative,normal);
    float tangentLength=length(tangent);
    float friction=max(CRESSIM_SB_LOAD(g_Materials,collider).x,0);
    float3 correction=normal*depth;
    if(tangentLength>1e-8) correction-=tangent*min(1.0,friction*depth/tangentLength);
    float3 vertex[3]={a.xyz,b.xyz,c.xyz};
    float3 oldVertex[3]={ap,bp,cp};
    float3 nearest[3];float fraction[3];bool vertexInside[3];
    bool hasVertexContact=false;
    for(uint j=0;j<3;++j) {
        fraction[j]=dot(q-p,q-p)>1e-12 ? saturate(dot(vertex[j]-p,q-p)/dot(q-p,q-p)):0;
        nearest[j]=lerp(p,q,fraction[j]);
        vertexInside[j]=length(vertex[j]-nearest[j])<radius;
        hasVertexContact=hasVertexContact || vertexInside[j];
    }
    float area=length(cross(b.xyz-a.xyz,c.xyz-a.xyz));
    for(uint slot=0;slot<3;++slot) {
        if(inverseMass[slot]<=0) continue;
        float3 delta;float weight;
        if(hasVertexContact) {
            if(!vertexInside[slot])continue;
            // At resolved vertices the kinematic-tool projection depends on
            // distance to the tool, not vertex mass, valence or triangle size.
            float3 d=vertex[slot]-nearest[slot];
            float3 oldNearest=lerp(oldP,oldQ,fraction[slot]);
            float3 vertexNormal=cutFace ? normal:SafeNormalize(d,normal);
            float3 oldD=oldVertex[slot]-oldNearest;
            if(!cutFace && dot(vertexNormal,oldD)<0 && length(oldD)>1e-6)vertexNormal=-vertexNormal;
            float vertexDepth=radius-dot(d,vertexNormal);
            if(vertexDepth<=0)continue;
            float3 motion=(vertex[slot]-oldVertex[slot])-(nearest[slot]-oldNearest);
            float3 sliding=motion-vertexNormal*dot(motion,vertexNormal);
            delta=vertexNormal*vertexDepth;
            if(length(sliding)>1e-8)delta-=sliding*min(1.0,friction*vertexDepth/length(sliding));
            delta*=0.8;
            weight=area;
        } else {
            // A tool may touch the interior of a coarse triangle without
            // touching any corner. Keep the complete-triangle constraint.
            if(w[slot]<1e-6)continue;
            delta=correction*(0.8*inverseMass[slot]*w[slot]/denominator);
            weight=area*w[slot];
        }
        float limit=max(radius*.5,0.001);
        delta*=min(1.0,limit/max(length(delta),1e-8));
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_Corrections,indices[slot],delta*weight);
        CRESSIM_ATOMIC_ADD_FLOAT3_CAS(g_Counts,indices[slot],float3(weight,0,0));
    }
}
