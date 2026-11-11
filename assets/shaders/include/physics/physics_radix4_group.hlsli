#ifndef CRESSIM_NEO_PHYSICS_RADIX4_GROUP_HLSLI
#define CRESSIM_NEO_PHYSICS_RADIX4_GROUP_HLSLI

// Two 32-bit membership masks for each of the 16 digits in a 64-thread group.
// Integer OR is order-independent; ranking by lane below keeps equal keys stable.
// No subgroup/wave-size assumption or device-wide atomic counter is needed.
groupshared uint g_DigitMasks[32];

void BuildRadix4Masks(uint lane, uint digit, bool valid)
{
    if (lane < 32u) g_DigitMasks[lane] = 0u;
    GroupMemoryBarrierWithGroupSync();
    if (valid)
    {
        InterlockedOr(g_DigitMasks[digit * 2u + lane / 32u], 1u << (lane % 32u));
    }
    GroupMemoryBarrierWithGroupSync();
}

uint Radix4LocalRank(uint lane, uint digit)
{
    const uint lowerLanes = (1u << (lane % 32u)) - 1u;
    uint rank = countbits(g_DigitMasks[digit * 2u + lane / 32u] & lowerLanes);
    if (lane >= 32u) rank += countbits(g_DigitMasks[digit * 2u]);
    return rank;
}

#endif
