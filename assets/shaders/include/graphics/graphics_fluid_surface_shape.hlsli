#ifndef CRESSIM_NEO_GRAPHICS_FLUID_SURFACE_SHAPE_HLSLI
#define CRESSIM_NEO_GRAPHICS_FLUID_SURFACE_SHAPE_HLSLI

// The physics render-data pass already orders axes from longest to shortest.
// Expand only the two surface directions; leave thickness unchanged. Round,
// isolated droplets retain their original size. No simulation buffers are changed.
void ApplyFluidSurfaceOverlap(inout float4 axis1, inout float4 axis2,
                              inout float4 axis3, float overlap)
{
    const float thickness = max(axis3.w, 1.0e-4);
    const float clustered = saturate((axis1.w / thickness - 1.0) * 4.0);
    const float scale = lerp(1.0, clamp(overlap, 1.0, 1.5), clustered);
    axis1.w *= scale;
    axis2.w *= scale;
}

float FluidSurfaceBillboardRadius(float4 axis1, float4 axis2, float4 axis3)
{
    // Shared by depth and color so a stretched surface never loses its color
    // merely because the old round color billboard was too small.
    return max(max(max(axis1.w, axis2.w), axis3.w), 1.0e-4) * 1.5;
}
#endif
