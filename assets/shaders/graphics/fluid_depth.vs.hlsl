#include "graphics_scene_buffers.hlsli"
#include "graphics_camera_input.hlsli"
#include "graphics_fluid_surface_shape.hlsli"

cbuffer GraphicsFluidDepth
{
    uint4 g_FluidDepthParams;
    float4 g_FluidDepthMisc;
};

#define g_FluidDepthCameraIndex g_FluidDepthParams.x
#define g_FluidDepthSceneDepthLayer g_FluidDepthParams.y
#define g_FluidDepthEnvIndex g_FluidDepthParams.z
#define g_FluidSurfaceOverlap g_FluidDepthMisc.z

CRESSIM_STRUCTURED_BUFFER(CameraInput, g_CameraInputs);
CRESSIM_STRUCTURED_BUFFER(float4, g_ParticlePositionsInvMass);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleEnvironmentIndices);
CRESSIM_STRUCTURED_BUFFER(uint, g_ParticleKinds);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidAnisotropy1);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidAnisotropy2);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidAnisotropy3);
CRESSIM_STRUCTURED_BUFFER(float4, g_FluidRenderOffsets);

struct VSOutput
{
    float4 Position : SV_Position;
    float3 ViewPos : TEXCOORD0;
    float2 Uv : TEXCOORD1;
    float4 Ani1 : TEXCOORD2;
    float4 Ani2 : TEXCOORD3;
    float4 Ani3 : TEXCOORD4;
    float AniScale : TEXCOORD5;
    nointerpolation uint SceneDepthLayer : TEXCOORD6;
};

float degreesToRadians(float degrees)
{
    return degrees * 0.017453292519943295f;
}

float computeEffectiveViewportAspect(float4 viewportAndOutputSize)
{
    const float viewportWidth = clamp(viewportAndOutputSize.x, 0.0, 1.0);
    const float viewportHeight = clamp(viewportAndOutputSize.y, 0.0, 1.0);
    const float outputWidth = max(viewportAndOutputSize.z, 1.0);
    const float outputHeight = max(viewportAndOutputSize.w, 1.0);
    const float effectiveWidth = outputWidth * max(viewportWidth, 1.0e-5);
    const float effectiveHeight = outputHeight * max(viewportHeight, 1.0e-5);
    return max(effectiveWidth / max(effectiveHeight, 1.0e-5), 1.0e-5);
}

float4x4 buildProjectionMatrix(float verticalFovDegrees, float aspect, float nearClip, float farClip)
{
    const float fovRadians = max(degreesToRadians(verticalFovDegrees), degreesToRadians(1.0));
    const float yScale = 1.0 / tan(0.5 * fovRadians);
    const float xScale = yScale / max(aspect, 1e-5);
    const float zScale = farClip / max(farClip - nearClip, 1e-5);
    const float zTranslate = -nearClip * farClip / max(farClip - nearClip, 1e-5);

    return float4x4(
        xScale, 0.0,    0.0,       0.0,
        0.0,    yScale, 0.0,       0.0,
        0.0,    0.0,    zScale,    1.0,
        0.0,    0.0,    zTranslate, 0.0);
}

float2 quadCornerForVertex(uint triangleVertexIndex)
{
    if (triangleVertexIndex == 0u) return float2(-1.0, -1.0);
    if (triangleVertexIndex == 1u) return float2(1.0, -1.0);
    if (triangleVertexIndex == 2u) return float2(-1.0, 1.0);
    if (triangleVertexIndex == 3u) return float2(-1.0, 1.0);
    if (triangleVertexIndex == 4u) return float2(1.0, -1.0);
    return float2(1.0, 1.0);
}

void main(uint vertexId : SV_VertexID, out VSOutput Out)
{
    const uint particleIndex = vertexId / 6u;
    const uint triangleVertexIndex = vertexId % 6u;
    const PreparedCamera preparedCamera = CRESSIM_SB_LOAD(g_PreparedCameras, g_FluidDepthCameraIndex);
    const CameraInput cameraInput = CRESSIM_SB_LOAD(g_CameraInputs, g_FluidDepthCameraIndex);
    const float4 particlePositionInvMass = CRESSIM_SB_LOAD(g_ParticlePositionsInvMass, particleIndex);
    const uint particleEnvIndex = CRESSIM_SB_LOAD(g_ParticleEnvironmentIndices, particleIndex);
    const uint particleKind = CRESSIM_SB_LOAD(g_ParticleKinds, particleIndex);

    if (preparedCamera.active == 0u || cameraInput.active == 0u ||
        particleEnvIndex != g_FluidDepthEnvIndex || particleKind != 1u)
    {
        Out.Position = float4(2.0, 2.0, 2.0, 1.0);
        Out.ViewPos = float3(0.0, 0.0, 1.0);
        Out.Uv = float2(0.0, 0.0);
        Out.Ani1 = float4(1.0, 0.0, 0.0, 1.0);
        Out.Ani2 = float4(0.0, 1.0, 0.0, 1.0);
        Out.Ani3 = float4(0.0, 0.0, 1.0, 1.0);
        Out.AniScale = 1.0;
        Out.SceneDepthLayer = g_FluidDepthSceneDepthLayer;
        return;
    }

    float3 renderPosition = particlePositionInvMass.xyz;
    renderPosition += CRESSIM_SB_LOAD(g_FluidRenderOffsets, particleIndex).xyz;
    const float3x3 viewRotation = (float3x3)preparedCamera.viewMatrix;
    float4 ani1 = CRESSIM_SB_LOAD(g_FluidAnisotropy1, particleIndex);
    float4 ani2 = CRESSIM_SB_LOAD(g_FluidAnisotropy2, particleIndex);
    float4 ani3 = CRESSIM_SB_LOAD(g_FluidAnisotropy3, particleIndex);
    const float3 particleViewPos = mul(float4(renderPosition,1), preparedCamera.viewMatrix).xyz;

    ApplyFluidSurfaceOverlap(ani1, ani2, ani3, g_FluidSurfaceOverlap);
    ani1 = float4(mul(ani1.xyz, viewRotation), max(ani1.w, 1.0e-4));
    ani2 = float4(mul(ani2.xyz, viewRotation), max(ani2.w, 1.0e-4));
    ani3 = float4(mul(ani3.xyz, viewRotation), max(ani3.w, 1.0e-4));
    const float scale = FluidSurfaceBillboardRadius(ani1, ani2, ani3);
    ani1.w /= scale;
    ani2.w /= scale;
    ani3.w /= scale;

    const float2 quadCoord = quadCornerForVertex(triangleVertexIndex);
    const float3 viewPos = particleViewPos + float3(quadCoord * scale, 0.0);
    const float aspect = computeEffectiveViewportAspect(cameraInput.viewportAndOutputSize);
    const float4x4 projectionMatrix =
        buildProjectionMatrix(cameraInput.projectionParams.x, aspect,
                              cameraInput.projectionParams.y, cameraInput.projectionParams.z);

    Out.Position = mul(float4(viewPos, 1.0), projectionMatrix);
    Out.ViewPos = viewPos;
    Out.Uv = quadCoord * 0.5 + 0.5;
    Out.Ani1 = ani1;
    Out.Ani2 = ani2;
    Out.Ani3 = ani3;
    Out.AniScale = scale;
    Out.SceneDepthLayer = g_FluidDepthSceneDepthLayer;
}
