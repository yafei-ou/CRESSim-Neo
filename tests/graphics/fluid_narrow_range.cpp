#include "engine/runtime.h"
#include "common/logger.h"
#include "graphics/gpu_scene.h"
#include "graphics/passes/fluid_depth_filter_pass.h"
#include <array>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <vector>

using namespace cressim::neo;
using namespace Diligent;
namespace
{
void check(bool ok,const char *message) { if (!ok) throw std::runtime_error(message); }
}

int main()
{
    try
    {
        engine::Runtime runtime;
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation=true;
        check(runtime.initialize(config),"Runtime initialization failed");
        auto &device=*runtime.getGpuDevice();
        gpu::GpuGraphicsBackendContext backend{};
        check(device.tryGetGraphicsBackendContext(backend),"Missing graphics context");
        auto *ctx=backend.graphicsContext;
        constexpr unsigned W=32,H=16;
        constexpr float empty=1000000;
        std::vector<float> input(W*H,empty), second(W*H,7);
        // Two depths in contact on screen, plus actual empty pixels on the right.
        for (unsigned y=0;y<H;++y)
            for (unsigned x=0;x<26;++x)
                input[y*W+x]=x<16 ? 2.0f+(((x+y)%2) ? .03f : -.03f) : 5.0f;
        TextureDesc desc{};
        desc.Name="NarrowRange.DepthFixture";
        desc.Type=RESOURCE_DIM_TEX_2D_ARRAY;
        desc.Width=W; desc.Height=H; desc.ArraySize=2;
        desc.Format=TEX_FORMAT_R32_FLOAT;
        desc.BindFlags=BIND_SHADER_RESOURCE|BIND_UNORDERED_ACCESS;
        desc.ImmediateContextMask=gpu::contextMaskForId(backend.contextId);
        std::array<TextureSubResData,2> subresources{};
        subresources[0].pData=input.data(); subresources[0].Stride=W*sizeof(float);
        subresources[1].pData=second.data(); subresources[1].Stride=W*sizeof(float);
        TextureData initial{subresources.data(),2};
        RefCntAutoPtr<ITexture> a,b;
        backend.renderDevice->CreateTexture(desc,&initial,&a);
        backend.renderDevice->CreateTexture(desc,&initial,&b);
        check(a && b,"Texture allocation failed");
        graphics::GpuCameraInput camera{};
        camera.viewportAndOutputSize={1,1,W,H};
        BufferDesc bd{};
        bd.Name="NarrowRange.Camera"; bd.Size=sizeof(camera);
        bd.ElementByteStride=sizeof(camera); bd.Mode=BUFFER_MODE_STRUCTURED;
        bd.BindFlags=BIND_SHADER_RESOURCE;
        bd.ImmediateContextMask=desc.ImmediateContextMask;
        BufferData data{}; data.pData=&camera; data.DataSize=sizeof(camera);
        RefCntAutoPtr<IBuffer> cameraBuffer;
        backend.renderDevice->CreateBuffer(bd,&data,&cameraBuffer);
        check(cameraBuffer != nullptr,"Camera allocation failed");
        graphics::GpuEntitySceneView scene{}; scene.cameraInputsBuffer=cameraBuffer;
        graphics::ResolvedCameraView view{};
        view.outputTargetDesc.width=W; view.outputTargetDesc.height=H;
        graphics::EnvironmentFluidDesc settings{};
        settings.useNarrowRangeFilter=true;
        settings.filterRadiusPixels=5;
        settings.filterWorldRadius=1;
        settings.filterDepthThreshold=.1f;
        settings.narrowRangeClampRatio=.25f;
        graphics::detail::FluidDepthFilterPass pass(device);
        check(pass.initialize(),"Filter initialization failed");
        auto run=[&](ITexture *from,ITexture *to,unsigned stage) {
            check(pass.filter(scene,from->GetDefaultView(TEXTURE_VIEW_SHADER_RESOURCE),
                to->GetDefaultView(TEXTURE_VIEW_UNORDERED_ACCESS),view,0,settings,stage),"Filter failed");
        };
        run(a,b,1); run(b,a,2); run(a,b,3);
        desc.Type=RESOURCE_DIM_TEX_2D; desc.ArraySize=1;
        desc.BindFlags=BIND_NONE; desc.Usage=USAGE_STAGING; desc.CPUAccessFlags=CPU_ACCESS_READ;
        RefCntAutoPtr<ITexture> staging;
        backend.renderDevice->CreateTexture(desc,nullptr,&staging);
        check(staging != nullptr,"Staging allocation failed");
        auto read=[&](unsigned layer) {
            CopyTextureAttribs copy{b,RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                staging,RESOURCE_STATE_TRANSITION_MODE_TRANSITION};
            copy.SrcSlice=layer;
            ctx->CopyTexture(copy); ctx->Flush(); ctx->WaitForIdle();
            MappedTextureSubresource mapped{};
            ctx->MapTextureSubresource(staging,0,0,MAP_READ,MAP_FLAG_DO_NOT_WAIT,nullptr,mapped);
            check(mapped.pData != nullptr,"Readback failed");
            std::vector<float> result(W*H);
            for (unsigned y=0;y<H;++y)
                std::memcpy(result.data()+y*W,static_cast<const char *>(mapped.pData)+y*mapped.Stride,W*sizeof(float));
            ctx->UnmapTextureSubresource(staging,0,0);
            return result;
        };
        auto result=read(0);
        double before=0,after=0;
        for (unsigned y=4;y<12;++y)
            for (unsigned x=4;x<12;++x)
            {
                before+=std::abs(input[y*W+x]-2);
                after+=std::abs(result[y*W+x]-2);
            }
        check(after<before*.4,"Particle-scale depth ripples were not smoothed");
        for (unsigned y=0;y<H;++y)
            for (unsigned x=0;x<W;++x)
            {
                float depth=result[y*W+x];
                check(std::isfinite(depth),"Nonfinite filtered depth");
                if (x<16) check(depth<2.1f && depth>1.9f,"Near sheet was pulled into distant liquid");
                else if (x<26) check(std::abs(depth-5)<1e-4f,"Distant sheet was joined to near liquid");
                else check(depth==empty,"Filter invented liquid in empty pixels");
            }
        for (float value:read(1)) check(value==7,"Filter wrote another camera layer");
        CRESSIM_LOG_INFO("Narrow-range ripple error before/after=",before,"/",after,"\n");
    }
    catch(const std::exception &e) { CRESSIM_LOG_ERROR(e.what(),"\n"); return 1; }
    return 0;
}
