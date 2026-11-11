#include "structured_buffer_compat.hlsli"
#include "graphics_camera_input.hlsli"

cbuffer GraphicsFluidDepthFilter
{
    uint g_FilterLayer;
    uint g_FilterCameraIndex;
    uint g_FilterMaxRadius;
    uint g_FilterStage;
    float g_FilterWorldRadius;
    float g_FilterDepthThreshold;
    float g_FilterSurfaceOverlap;
    float g_FilterClampRatio;
    uint4 g_FilterViewportRect;
};

CRESSIM_STRUCTURED_BUFFER(CameraInput, g_CameraInputs);
Texture2DArray<float> g_SourceDepth;
RWTexture2DArray<float> g_FilteredDepthRW;

static const float kInvalidFluidDepth = 999999.0f;

float degreesToRadians(float degrees)
{
    return degrees * 0.01745329252;
}

uint computeFilterRadius(float centerDepth, CameraInput cameraInput)
{
    const float fovRadians =
        max(degreesToRadians(cameraInput.projectionParams.x), degreesToRadians(1.0f));
    const float projectionPixelsPerUnit =
        0.5f * max(cameraInput.viewportAndOutputSize.w, 1.0f) / tan(0.5f * fovRadians);
    const float pixelRadius =
        max(g_FilterWorldRadius, 1.0e-4f) * projectionPixelsPerUnit / max(centerDepth, 1.0e-4f);
    return clamp((uint)ceil(pixelRadius), 1u, max(g_FilterMaxRadius, 1u));
}

float computeSpatialWeight(float2 offset, float sigma)
{
    const float safeSigma = max(sigma, 1.0e-4f);
    return exp(-dot(offset, offset) / (2.0f * safeSigma * safeSigma));
}

bool readDepth(int2 pixel, out float depth)
{
    depth = 0;
    if (any(pixel < int2(g_FilterViewportRect.xy)) ||
        any(pixel >= int2(g_FilterViewportRect.xy+g_FilterViewportRect.zw))) return false;
    depth = g_SourceDepth.Load(int4(pixel,g_FilterLayer,0));
    return isfinite(depth) && depth > 0 && depth < kInvalidFluidDepth;
}

// Adapted to positive camera distances. A much nearer surface is not part of
// this sheet. A farther sample's influence is clamped, instead of dragging the
// visible liquid backwards toward the bottom of the pool/background.
bool narrowSample(inout float depth, float center, float threshold,
                  inout float nearLimit, inout float farLimit)
{
    if (depth < nearLimit) return false;
    if (depth > farLimit)
        depth = center + threshold*g_FilterClampRatio;
    else
    {
        nearLimit = min(nearLimit,depth-threshold);
        farLimit = max(farLimit,depth+threshold);
    }
    return true;
}

float narrowFilter(int2 pixel, float center, uint radius)
{
    float threshold = max(g_FilterDepthThreshold,1e-5);
    float sigma = max(float(radius)/3.0,0.5);
    float sum = center, total = 1;
    if (g_FilterStage == 1 || g_FilterStage == 2)
    {
        int2 direction = g_FilterStage == 1 ? int2(1,0) : int2(0,1);
        float2 nearLimit = center-threshold, farLimit = center+threshold;
        for (int step=1; step<=int(radius); ++step)
        {
            float a,b;
            bool validA=readDepth(pixel+direction*step,a);
            bool validB=readDepth(pixel-direction*step,b);
            // Symmetric rejection avoids pulling silhouettes toward only one side.
            bool nearerA=validA && a<nearLimit.x;
            bool nearerB=validB && b<nearLimit.y;
            if (nearerA || nearerB) continue;
            float weight=computeSpatialWeight(float2(step,0),sigma);
            if (validA && narrowSample(a,center,threshold,nearLimit.x,farLimit.x))
            { sum+=a*weight; total+=weight; }
            if (validB && narrowSample(b,center,threshold,nearLimit.y,farLimit.y))
            { sum+=b*weight; total+=weight; }
        }
    }
    else
    {
        // Small, symmetric 2D cleanup removes the directional bias of two 1D passes.
        // Keep this radius fixed at three pixels regardless of the wide filter radius.
        for (int y=-3; y<=3; ++y)
            for (int x=-3; x<=3; ++x)
            {
                if (x==0 && y==0) continue;
                float depth;
                if (!readDepth(pixel+int2(x,y),depth)) continue;
                float nearLimit=center-threshold, farLimit=center+threshold;
                if (!narrowSample(depth,center,threshold,nearLimit,farLimit)) continue;
                float weight=computeSpatialWeight(float2(x,y),1.0);
                sum+=depth*weight; total+=weight;
            }
    }
    return sum/total;
}

[numthreads(8, 8, 1)]
void main(uint3 dispatchThreadID : SV_DispatchThreadID)
{
    uint textureWidth = 0u;
    uint textureHeight = 0u;
    uint textureLayers = 0u;
    g_SourceDepth.GetDimensions(textureWidth, textureHeight, textureLayers);

    const uint2 viewportSize = max(g_FilterViewportRect.zw, uint2(1u, 1u));
    const uint2 localPixel = dispatchThreadID.xy;
    if (localPixel.x >= viewportSize.x || localPixel.y >= viewportSize.y)
    {
        return;
    }

    const uint2 pixel = g_FilterViewportRect.xy + localPixel;
    const int3 coord = int3(pixel, g_FilterLayer);
    const float centerDepth = g_SourceDepth.Load(int4(coord, 0));
    if (!isfinite(centerDepth) || centerDepth <= 0 || centerDepth >= kInvalidFluidDepth)
    {
        g_FilteredDepthRW[coord] = centerDepth;
        return;
    }

    const CameraInput cameraInput = CRESSIM_SB_LOAD(g_CameraInputs, g_FilterCameraIndex);
    const uint filterRadius = computeFilterRadius(centerDepth, cameraInput);
    if (g_FilterStage != 0)
    {
        g_FilteredDepthRW[coord] = narrowFilter(int2(pixel),centerDepth,filterRadius);
        return;
    }
    // Increase influence of existing nearby samples, not the number of samples.
    const float sigma = max(float(filterRadius) / 3.0f *
                            clamp(g_FilterSurfaceOverlap, 1.0f, 1.5f), 0.5f);
    const float depthThreshold = max(g_FilterDepthThreshold, 1.0e-4f);

    float weightedDepth = centerDepth;
    float totalWeight = 1.0f;

    [loop]
    for (int y = -int(filterRadius); y <= int(filterRadius); ++y)
    {
        [loop]
        for (int x = -int(filterRadius); x <= int(filterRadius); ++x)
        {
            if (x == 0 && y == 0)
            {
                continue;
            }

            const int2 samplePixel = int2(pixel) + int2(x, y);
            if (samplePixel.x < int(g_FilterViewportRect.x) ||
                samplePixel.y < int(g_FilterViewportRect.y) ||
                samplePixel.x >= int(g_FilterViewportRect.x + viewportSize.x) ||
                samplePixel.y >= int(g_FilterViewportRect.y + viewportSize.y) ||
                samplePixel.x >= int(textureWidth) || samplePixel.y >= int(textureHeight))
            {
                continue;
            }

            float sampleDepth = g_SourceDepth.Load(int4(int3(samplePixel, g_FilterLayer), 0));
            if (sampleDepth > kInvalidFluidDepth)
            {
                continue;
            }

            const float2 offset = float2((float)x, (float)y);
            const float spatialWeight = computeSpatialWeight(offset, sigma);
            const float depthDelta = sampleDepth - centerDepth;
            const float rangeWeight =
                exp(-(depthDelta * depthDelta) / (2.0f * depthThreshold * depthThreshold));
            const float weight = spatialWeight * rangeWeight;
            weightedDepth += sampleDepth * weight;
            totalWeight += weight;
        }
    }

    g_FilteredDepthRW[coord] = weightedDepth / max(totalWeight, 1.0e-4f);
}
