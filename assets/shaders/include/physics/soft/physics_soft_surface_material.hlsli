#ifndef CRESSIM_NEO_PHYSICS_SOFT_SURFACE_MATERIAL_HLSLI
#define CRESSIM_NEO_PHYSICS_SOFT_SURFACE_MATERIAL_HLSLI
struct GpuFluidSurfaceBodyParams
{
    float4 collision; // enabled, contact reaction, pressure reaction, flags
    float4 interaction; // drag rate (/s), adhesion (world units/s^2), range/radius, reserved
};
#endif
