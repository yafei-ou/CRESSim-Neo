#ifndef CRESSIM_TOOL_TRIANGLE_HLSLI
#define CRESSIM_TOOL_TRIANGLE_HLSLI
#include "physics_soft_surface_common.hlsli"

// Exact closest pair: segment against the whole filled triangle, not samples.
void ToolSegmentEdge(float3 p,float3 q,float3 a,float3 b,out float s,out float t)
{
    float3 u=q-p,v=b-a,w=p-a;
    float uu=dot(u,u),vv=dot(v,v),uv=dot(u,v),uw=dot(u,w),vw=dot(v,w);
    if(uu<1e-12) { s=0;t=vv<1e-12 ? 0:saturate(vw/vv);return; }
    if(vv<1e-12) { t=0;s=saturate(-uw/uu);return; }
    float denominator=uu*vv-uv*uv;
    s=denominator>1e-12 ? saturate((uv*vw-vv*uw)/denominator):0;
    t=(uv*s+vw)/vv;
    if(t<0) { t=0;s=saturate(-uw/uu); }
    if(t>1) { t=1;s=saturate((uv-uw)/uu); }
}
void ToolTriangleClosest(float3 p,float3 q,float3 a,float3 b,float3 c,
                         out float3 toolPoint,out float3 weights,out float3 tissuePoint)
{
    float3 normal=cross(b-a,c-a),direction=q-p;
    float denominator=dot(normal,direction);
    if(abs(denominator)>1e-12) {
        float s=dot(normal,a-p)/denominator;
        if(s>=0 && s<=1) {
            float3 hit=p+s*direction,checkWeights;
            float3 check=ClosestPointOnSoftTriangle(hit,a,b,c,checkWeights);
            if(dot(hit-check,hit-check)<1e-12) { toolPoint=hit;weights=checkWeights;tissuePoint=check;return; }
        }
    }
    toolPoint=p; tissuePoint=ClosestPointOnSoftTriangle(p,a,b,c,weights);
    float best=dot(toolPoint-tissuePoint,toolPoint-tissuePoint);
    float3 w; float3 end=ClosestPointOnSoftTriangle(q,a,b,c,w);
    float d=dot(q-end,q-end);
    if(d<best) {best=d;toolPoint=q;tissuePoint=end;weights=w;}
    for(uint i=0;i<3;++i) {
        float3 e0=i==0 ? a:i==1 ? b:c;
        float3 e1=i==0 ? b:i==1 ? c:a;
        float s,t;ToolSegmentEdge(p,q,e0,e1,s,t);
        float3 segmentPoint=lerp(p,q,s),edgePoint=lerp(e0,e1,t);
        d=dot(segmentPoint-edgePoint,segmentPoint-edgePoint);
        if(d<best) { best=d;toolPoint=segmentPoint;tissuePoint=edgePoint;
            weights=i==0 ? float3(1-t,t,0):i==1 ? float3(0,1-t,t):float3(t,0,1-t); }
    }
}
bool ToolTriangleBounds(float3 p,float3 q,float radius,float3 a,float3 b,float3 c)
{
    return all(max(p,q)+radius>=min(a,min(b,c))) && all(min(p,q)-radius<=max(a,max(b,c)));
}
#endif
