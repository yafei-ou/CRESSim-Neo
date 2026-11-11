#include "physics_particle_dispatch_constants.hlsli"
#include "physics_atomic_float.hlsli"
CRESSIM_RW_STRUCTURED_BUFFER(float4,g_Positions);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_Corrections);
CRESSIM_RW_ATOMIC_FLOAT_BUFFER(g_Counts);
[numthreads(64,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    if(id.x>=particleCount) return;
    if(surfaceStabilizationMode==0) {
        float3 delta=CRESSIM_LOAD_ATOMIC_FLOAT3_ENTRY(g_Corrections,id.x);
        float count=CRESSIM_LOAD_ATOMIC_FLOAT3_ENTRY(g_Counts,id.x).x;
        float4 position=CRESSIM_SB_LOAD(g_Positions,id.x);
        if(position.w>0 && count>1e-20) position.xyz+=delta/count;
        CRESSIM_SB_STORE(g_Positions,id.x,position);
    }
    CRESSIM_CLEAR_ATOMIC_FLOAT4_ENTRY(g_Corrections,id.x);
    CRESSIM_CLEAR_ATOMIC_FLOAT4_ENTRY(g_Counts,id.x);
}
