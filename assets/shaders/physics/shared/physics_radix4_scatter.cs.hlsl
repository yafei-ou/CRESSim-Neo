#include "physics_radix_constants.hlsli"
#include "physics_rigid_broad_phase_types.hlsli"
#include "physics_radix4_group.hlsli"

CRESSIM_STRUCTURED_BUFFER(GpuMortonCodeElement, g_MortonCodesIn);
CRESSIM_STRUCTURED_BUFFER(uint, g_RadixBitOffsets);
CRESSIM_RW_STRUCTURED_BUFFER(GpuMortonCodeElement, g_MortonCodesOut);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 tid : SV_GroupThreadID,
          uint3 group : SV_GroupID)
{
    GpuMortonCodeElement key = (GpuMortonCodeElement)0;
    uint digit = 0u;
    if (id.x < elementCount)
    {
        key = CRESSIM_SB_LOAD(g_MortonCodesIn, id.x);
        digit = (key.mortonCode >> bitIndex) & 15u;
    }
    BuildRadix4Masks(tid.x, digit, id.x < elementCount);
    // Even inactive lanes in the last group must reach both barriers above.
    if (id.x >= elementCount) return;

    const uint groups = (elementCount + 63u) / 64u;
    const uint start = CRESSIM_SB_LOAD(g_RadixBitOffsets, digit * groups + group.x);
    CRESSIM_SB_STORE(g_MortonCodesOut, start + Radix4LocalRank(tid.x, digit), key);
}
