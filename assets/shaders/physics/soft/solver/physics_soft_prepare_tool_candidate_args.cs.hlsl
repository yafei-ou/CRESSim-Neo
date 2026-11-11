#include "structured_buffer_compat.hlsli"
CRESSIM_STRUCTURED_BUFFER(uint2,g_ToolCandidates);
CRESSIM_RW_STRUCTURED_BUFFER(uint3,g_ToolCandidateArgs);
[numthreads(1,1,1)]
void main(uint3 id:SV_DispatchThreadID)
{
    const uint2 header=CRESSIM_SB_LOAD(g_ToolCandidates,0);
    uint count=min(header.x,header.y);
    CRESSIM_SB_STORE(g_ToolCandidateArgs,0,uint3(max(1u,(count+63u)/64u),1u,1u));
}
