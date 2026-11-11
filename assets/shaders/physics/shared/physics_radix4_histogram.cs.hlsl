#include "physics_radix_constants.hlsli"
#include "physics_rigid_broad_phase_types.hlsli"
#include "physics_radix4_group.hlsli"

CRESSIM_STRUCTURED_BUFFER(GpuMortonCodeElement, g_MortonCodesIn);
CRESSIM_RW_STRUCTURED_BUFFER(uint, g_RadixBitFlags);

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID, uint3 tid : SV_GroupThreadID,
          uint3 group : SV_GroupID)
{
    uint digit = 0u;
    if (id.x < elementCount)
        digit = (CRESSIM_SB_LOAD(g_MortonCodesIn, id.x).mortonCode >> bitIndex) & 15u;
    BuildRadix4Masks(tid.x, digit, id.x < elementCount);

    if (tid.x < 16u)
    {
        const uint groups = (elementCount + 63u) / 64u;
        // Digit-major order lets one ordinary exclusive scan compute both the
        // start of each digit and the contribution of all preceding groups.
        const uint total = countbits(g_DigitMasks[tid.x * 2u]) +
                           countbits(g_DigitMasks[tid.x * 2u + 1u]);
        CRESSIM_SB_STORE(g_RadixBitFlags, tid.x * groups + group.x, total);
    }
}
