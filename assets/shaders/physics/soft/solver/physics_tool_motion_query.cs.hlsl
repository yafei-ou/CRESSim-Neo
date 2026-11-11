#include "structured_buffer_compat.hlsli"
#include "physics_tool_triangle.hlsli"
#include "physics_math.hlsli"
struct ToolProposal { float4 oldA;float4 oldB;float4 newA;float4 newB;uint4 filter; };
struct TissueSupport { float4 anchorLimit;uint4 body; };
struct TubeNeighbor { uint particle;float restLength;uint pad0;uint pad1; };
cbuffer ToolQueryConstants {
    uint triangleCount;uint particleCount;uint proposalCount;float clothContactAllowance;
    float tubeContactAllowance;float tubeMaxStretchRatio;uint pad0;uint pad1;
};
CRESSIM_STRUCTURED_BUFFER(float4,g_Positions);
CRESSIM_STRUCTURED_BUFFER(uint4,g_Triangles);
CRESSIM_STRUCTURED_BUFFER(uint,g_Layers);
CRESSIM_STRUCTURED_BUFFER(uint,g_Masks);
CRESSIM_STRUCTURED_BUFFER(uint,g_Environments);
CRESSIM_STRUCTURED_BUFFER(ToolProposal,g_Proposals);
CRESSIM_STRUCTURED_BUFFER(TissueSupport,g_TissueSupports);
CRESSIM_STRUCTURED_BUFFER(TubeNeighbor,g_TubeNeighbors);
CRESSIM_STRUCTURED_BUFFER(float4,g_SupportPositions);
CRESSIM_STRUCTURED_BUFFER(float4,g_SupportRotations);
CRESSIM_RW_STRUCTURED_BUFFER(uint,g_Fraction);

float contactEpsilon(ToolProposal proposal)
{
    const float3 magnitude=max(max(abs(proposal.oldA.xyz),abs(proposal.oldB.xyz)),
                               max(abs(proposal.newA.xyz),abs(proposal.newB.xyz)));
    return max(proposal.newA.w*1e-4,1e-6*max(1.0,max(magnitude.x,max(magnitude.y,magnitude.z))));
}

float4 supportAnchor(uint index)
{
    TissueSupport support=CRESSIM_SB_LOAD(g_TissueSupports,index);
    if(support.anchorLimit.w<=0)return 0;
    return float4(CRESSIM_SB_LOAD(g_SupportPositions,support.body.x).xyz+
        QuaternionRotate(CRESSIM_SB_LOAD(g_SupportRotations,support.body.x),support.anchorLimit.xyz),support.anchorLimit.w);
}
float3 projectTubeVertex(float4 vertex,ToolProposal proposal,float t,float3 oldNormal)
{
    if(vertex.w<=1e-12)return vertex.xyz;
    float3 p=lerp(proposal.oldA.xyz,proposal.newA.xyz,t);
    float3 q=lerp(proposal.oldB.xyz,proposal.newB.xyz,t);
    float3 edge=q-p;
    float along=dot(edge,edge)>1e-12 ? saturate(dot(vertex.xyz-p,edge)/dot(edge,edge)):0;
    float3 delta=vertex.xyz-lerp(p,q,along);
    float distance=length(delta),radius=proposal.newA.w+0.0005;
    if(distance>=radius)return vertex.xyz;
    const float epsilon=contactEpsilon(proposal);
    const bool cutFace=(proposal.filter.w&1u)!=0u;
    float3 normal=cutFace ? oldNormal:distance>epsilon ? delta/distance:oldNormal;
    float3 oldEdge=proposal.oldB.xyz-proposal.oldA.xyz;
    float oldAlong=dot(oldEdge,oldEdge)>1e-12 ? saturate(dot(vertex.xyz-proposal.oldA.xyz,oldEdge)/dot(oldEdge,oldEdge)):0;
    float3 oldDelta=vertex.xyz-lerp(proposal.oldA.xyz,proposal.oldB.xyz,oldAlong);
    if(!cutFace && dot(normal,oldDelta)<0 && length(oldDelta)>epsilon)normal=-normal;
    return vertex.xyz+normal*max(radius-dot(delta,normal),0.0);
}

// Predict the contact projection on both ends of each local tube edge. Moving
// a free piece together is allowed; only additional excessive stretch stops it.
float tubeStretchMargin(ToolProposal proposal,float t,uint3 indices,float3 weights,
                        float3 surface,float3 tool,float3 oldNormal)
{
    if(tubeMaxStretchRatio<1 || CRESSIM_SB_LOAD(g_TissueSupports,indices.x).body.w==0u)return 1e9;
    float radius=proposal.newA.w+0.0005;
    float distance=length(surface-tool);
    if(distance>radius)return 1e9;
    float3 p=lerp(proposal.oldA.xyz,proposal.newA.xyz,t),q=lerp(proposal.oldB.xyz,proposal.newB.xyz,t);
    float4 vertices[3];float3 projected[3],oldProjected[3];
    bool anyVertexInside=false,anyOldVertexInside=false;
    for(uint i=0;i<3;++i) {
        vertices[i]=CRESSIM_SB_LOAD(g_Positions,indices[i]);
        float along=dot(q-p,q-p)>1e-12 ? saturate(dot(vertices[i].xyz-p,q-p)/dot(q-p,q-p)):0;
        anyVertexInside=anyVertexInside || length(vertices[i].xyz-lerp(p,q,along))<radius;
        projected[i]=projectTubeVertex(vertices[i],proposal,t,oldNormal);
        oldProjected[i]=projectTubeVertex(vertices[i],proposal,0,oldNormal);
        const float3 oldEdge=proposal.oldB.xyz-proposal.oldA.xyz;
        const float oldAlong=dot(oldEdge,oldEdge)>1e-12 ?
            saturate(dot(vertices[i].xyz-proposal.oldA.xyz,oldEdge)/dot(oldEdge,oldEdge)):0;
        anyOldVertexInside=anyOldVertexInside ||
            length(vertices[i].xyz-lerp(proposal.oldA.xyz,proposal.oldB.xyz,oldAlong))<radius;
    }
    if(!anyOldVertexInside) {
        float3 oldTool,oldWeights,oldSurface;
        ToolTriangleClosest(proposal.oldA.xyz,proposal.oldB.xyz,
            vertices[0].xyz,vertices[1].xyz,vertices[2].xyz,oldTool,oldWeights,oldSurface);
        const float oldDistance=length(oldSurface-oldTool);
        const float3 inverseMass=float3(vertices[0].w,vertices[1].w,vertices[2].w);
        const float denominator=dot(inverseMass,oldWeights*oldWeights);
        const float3 normal=(proposal.filter.w&1u)!=0u ? oldNormal:
            oldDistance>contactEpsilon(proposal) ? (oldSurface-oldTool)/oldDistance:oldNormal;
        if(denominator>1e-12)
            for(uint i=0;i<3;++i)oldProjected[i]=vertices[i].xyz+
                normal*max(radius-oldDistance,0.0)*(inverseMass[i]*oldWeights[i]/denominator);
    }
    if(!anyVertexInside) {
        // The real contact solver also moves triangle corners when the tool
        // touches between them. Include that case in the stretch prediction.
        float3 inverseMass=float3(vertices[0].w,vertices[1].w,vertices[2].w);
        float denominator=dot(inverseMass,weights*weights);
        float3 normal=(proposal.filter.w&1u)!=0u ? oldNormal:
            distance>contactEpsilon(proposal) ? (surface-tool)/distance:oldNormal;
        float3 correction=normal*max(radius-distance,0.0);
        if(denominator>1e-12)
            for(uint i=0;i<3;++i)
                projected[i]=vertices[i].xyz+correction*(inverseMass[i]*weights[i]/denominator);
    }
    float margin=1e9;
    for(uint i=0;i<3;++i) {
        TissueSupport support=CRESSIM_SB_LOAD(g_TissueSupports,indices[i]);
        for(uint slot=0;slot<support.body.z;++slot) {
            TubeNeighbor neighbor=CRESSIM_SB_LOAD(g_TubeNeighbors,support.body.y+slot);
            if(neighbor.particle>=particleCount || neighbor.restLength<=1e-8)continue;
            float4 other=CRESSIM_SB_LOAD(g_Positions,neighbor.particle);
            float3 predictedOther=projectTubeVertex(other,proposal,t,oldNormal);
            float3 oldPredictedOther=projectTubeVertex(other,proposal,0,oldNormal);
            for(uint j=0;j<3;++j)if(neighbor.particle==indices[j]) {
                predictedOther=projected[j];oldPredictedOther=oldProjected[j];
            }
            float oldLength=length(vertices[i].xyz-other.xyz);
            float allowed=max(max(neighbor.restLength*tubeMaxStretchRatio,oldLength),
                              length(oldProjected[i]-oldPredictedOther));
            margin=min(margin,allowed-length(projected[i]-predictedOther));
        }
    }
    return margin;
}

float2 clearances(ToolProposal proposal,float t,uint3 indices,float3 a,float3 b,float3 c,
                  float4 restA,float4 restB,float4 restC,float3 oldNormal,float oldDistance)
{
    float3 tool,w,surface;
    ToolTriangleClosest(lerp(proposal.oldA.xyz,proposal.newA.xyz,t),
                        lerp(proposal.oldB.xyz,proposal.newB.xyz,t),a,b,c,tool,w,surface);
    float distance=length(surface-tool);
    // Limits protect against additional pushing. Separating or sliding without
    // increasing overlap does not impose new indentation/stretch. Re-evaluating
    // a different closest point against its anchor can otherwise reject retreat
    // from an already deformed surface, including the background cloth.
    const float inward=max(dot(proposal.newA.xyz-proposal.oldA.xyz,oldNormal),
                           dot(proposal.newB.xyz-proposal.oldB.xyz,oldNormal));
    const float epsilon=contactEpsilon(proposal);
    if(inward<=epsilon && distance>=oldDistance-epsilon) return float2(distance,1e9);
    float margin=1e9;
    // A deformed triangle elsewhere in the broad bounding box must not limit
    // free-air motion. Enforce backing travel only for actual surface contact.
    if(distance<=proposal.newA.w+0.0005 && min(restA.w,min(restB.w,restC.w))>0) {
        float4 rest=restA*w.x+restB*w.y+restC*w.z;
        // Compare both tool poses at THIS SAME material point. Comparing the
        // new closest point to the old closest point's limit falsely reports
        // extra indentation as the contact slides across a deformed sheet.
        const float3 required=projectTubeVertex(float4(surface,1),proposal,t,oldNormal);
        const float3 oldRequired=projectTubeVertex(float4(surface,1),proposal,0,oldNormal);
        const float allowed=max(rest.w,max(length(surface-rest.xyz),length(oldRequired-rest.xyz)));
        margin=allowed-length(required-rest.xyz);
    }
    margin=min(margin,tubeStretchMargin(proposal,t,indices,w,surface,tool,oldNormal));
    return float2(distance,margin);
}
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=triangleCount || id.y>=proposalCount) return;
    const uint4 faceData=CRESSIM_SB_LOAD(g_Triangles,id.x);
    uint3 indices=faceData.xyz;
    if(any(indices>=particleCount)) return;
    ToolProposal proposal=CRESSIM_SB_LOAD(g_Proposals,id.y);
    const bool cutFace=(faceData.w&1u)!=0u;
    const bool cutRim=(faceData.w&2u)!=0u;
    proposal.filter.w=cutFace ? 1u:0u;
    if(CRESSIM_SB_LOAD(g_Environments,indices.x)!=proposal.filter.z ||
       (CRESSIM_SB_LOAD(g_Layers,indices.x)&proposal.filter.y)==0 ||
       (CRESSIM_SB_LOAD(g_Masks,indices.x)&proposal.filter.x)==0) return;
    float4 a=CRESSIM_SB_LOAD(g_Positions,indices.x),b=CRESSIM_SB_LOAD(g_Positions,indices.y),c=CRESSIM_SB_LOAD(g_Positions,indices.z);
    if(dot(cross(b.xyz-a.xyz,c.xyz-a.xyz),cross(b.xyz-a.xyz,c.xyz-a.xyz))<1e-16) return;
    float radius=proposal.newA.w+0.0005;
    float3 low=min(min(proposal.oldA.xyz,proposal.oldB.xyz),min(proposal.newA.xyz,proposal.newB.xyz))-radius;
    float3 high=max(max(proposal.oldA.xyz,proposal.oldB.xyz),max(proposal.newA.xyz,proposal.newB.xyz))+radius;
    if(any(high<min(a.xyz,min(b.xyz,c.xyz))) || any(low>max(a.xyz,max(b.xyz,c.xyz)))) return;
    float3 tool,w,surface;ToolTriangleClosest(proposal.oldA.xyz,proposal.oldB.xyz,a.xyz,b.xyz,c.xyz,tool,w,surface);
    float oldDistance=length(surface-tool);
    float mobility=dot(float3(a.w,b.w,c.w),w*w);
    const float epsilon=contactEpsilon(proposal);
    if(oldDistance<=epsilon && mobility<=1e-12) {
        uint ignored;InterlockedMin(CRESSIM_SB_REF(g_Fraction,0),0u,ignored);return;
    }
    // A capsule center line can intersect a movable triangle while the solver
    // is resolving contact. Zero distance supplies no normal; it must not lock
    // every direction, including retreat. Choose the side of the proximal end.
    float3 planeNormal=normalize(cross(b.xyz-a.xyz,c.xyz-a.xyz));
    if(!cutFace && dot(surface-proposal.oldA.xyz,planeNormal)<0)planeNormal=-planeNormal;
    // Line/triangle intersection can leave a few float-rounding bits of
    // separation. Normalizing those bits gives a random direction and traps
    // an otherwise separating tool. Use the stable face side at that scale.
    float3 oldNormal=cutFace ? planeNormal:oldDistance>epsilon ? (surface-tool)/oldDistance:planeNormal;
    float4 restA=supportAnchor(indices.x),restB=supportAnchor(indices.y),restC=supportAnchor(indices.z);
    bool supportedCloth=min(restA.w,min(restB.w,restC.w))>0;
    // A small, bounded indentation lets movable triangles yield in the solver.
    // No indentation is allowed at an immovable contact point. Existing overlap
    // may be escaped but must not grow with repeated controller commands.
    float allowance=mobility>1e-12 ? min(proposal.newA.w*.08,0.002):0;
    if(supportedCloth && mobility>1e-12) allowance=min(proposal.newA.w*.25,clothContactAllowance);
    if(tubeMaxStretchRatio>=1 && CRESSIM_SB_LOAD(g_TissueSupports,indices.x).body.w!=0u && mobility>1e-12)
        allowance=min(proposal.newA.w*.80,tubeContactAllowance);
    float2 threshold=float2(min(oldDistance,radius-allowance),
        min(clearances(proposal,0,indices,a.xyz,b.xyz,c.xyz,restA,restB,restC,oldNormal,oldDistance).y,0.0));
    // Movable, supported cloth is limited by its permitted deformation, not
    // by a clearance against its OLD, stationary surface. That clearance could
    // reject every capsule direction in a curved contact, including retreat.
    // The physics solver supplies contact response after the accepted command;
    // fixed points and unsupported surfaces retain the geometric crossing guard.
    // Keep the bounded geometric guard for ordinary tube contact. Cutting can
    // expose a face already crossing a blade; demanding greater distance from
    // every such old face traps withdrawal. Those existing deep overlaps use
    // the contact/stretch projection while the physical solver separates them.
    // Fixed vertices always retain the crossing guard.
    const bool supportedTube=tubeMaxStretchRatio>=1 &&
        CRESSIM_SB_LOAD(g_TissueSupports,indices.x).body.w!=0u;
    const bool recoveringTube=supportedTube && (cutFace || cutRim);
    if(mobility>1e-12 && (supportedCloth || recoveringTube))threshold.x=-1e9;
    const float2 tolerance=float2(epsilon,(supportedCloth || cutFace || cutRim) ? epsilon:1e-7);
    float accepted=0;
    for(uint sample=1;sample<=8;++sample) {
        float t=float(sample)/8;
        if(any(clearances(proposal,t,indices,a.xyz,b.xyz,c.xyz,restA,restB,restC,oldNormal,oldDistance)<threshold-tolerance)) {
            float lo=accepted,hi=t;
            for(uint step=0;step<10;++step) {
                float middle=(lo+hi)*.5;
                if(all(clearances(proposal,middle,indices,a.xyz,b.xyz,c.xyz,restA,restB,restC,oldNormal,oldDistance)>=threshold-tolerance)) lo=middle;else hi=middle;
            }
            uint ignored;InterlockedMin(CRESSIM_SB_REF(g_Fraction,0),asuint(max(lo-0.001,0.0)),ignored);
            return;
        }
        accepted=t;
    }
}
