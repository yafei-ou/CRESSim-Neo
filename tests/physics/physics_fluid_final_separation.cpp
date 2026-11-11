#include "common/logger.h"
#include "engine/runtime.h"
#include "gpu/gpu_compute_pass.h"
#include "gpu/shader_source_provider.h"
#include "physics/physics_pass_definitions.h"
#include "physics/rigid_body_common.h"
#include <array>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>

using namespace cressim::neo;
using namespace cressim::neo::physics;
using namespace Diligent;
namespace {
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
}

// Exercise the actual GPU separation pass: it must repair position without
// modifying the accumulated pressure displacement or writing another wall reaction.
int main()
{
    try {
        engine::Runtime runtime;
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &device = *runtime.getGpuDevice();
        gpu::GpuGraphicsBackendContext backend{};
        check(device.tryGetGraphicsBackendContext(backend), "Graphics context unavailable");
        auto *ctx = backend.graphicsContext;
        const auto mask = gpu::contextMaskForId(backend.contextId);
        std::map<std::string, RefCntAutoPtr<IBuffer>> buffers;
        auto make = [&](const char *name, const void *data, unsigned stride, unsigned count,
                        bool uniform = false) {
            BufferDesc desc{};
            desc.Name = name; desc.Size = Uint64(stride) * count;
            desc.ImmediateContextMask = mask;
            desc.BindFlags = uniform ? BIND_UNIFORM_BUFFER : BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS;
            if (!uniform) { desc.Mode = BUFFER_MODE_STRUCTURED; desc.ElementByteStride = stride; }
            BufferData initial{}; initial.pData = data; initial.DataSize = desc.Size;
            backend.renderDevice->CreateBuffer(desc, &initial, &buffers[name]);
            check(buffers[name] != nullptr, "Buffer allocation failed");
        };
        auto update = [&](const char *name, const auto &data) {
            ctx->UpdateBuffer(buffers.at(name), 0, sizeof(data), &data,
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        };
        auto read = [&](const char *name, auto &data) {
            BufferDesc desc{};
            desc.Name = "SeparationTest.Readback"; desc.Size = sizeof(data);
            desc.Usage = USAGE_STAGING; desc.CPUAccessFlags = CPU_ACCESS_READ;
            desc.ImmediateContextMask = mask;
            RefCntAutoPtr<IBuffer> staging;
            backend.renderDevice->CreateBuffer(desc, nullptr, &staging);
            check(staging != nullptr, "Readback allocation failed");
            ctx->CopyBuffer(buffers.at(name), 0, RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                staging, 0, sizeof(data), RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->Flush(); ctx->WaitForIdle();
            void *mapped = nullptr;
            ctx->MapBuffer(staging, MAP_READ, MAP_FLAG_DO_NOT_WAIT, mapped);
            check(mapped != nullptr, "Readback failed");
            std::memcpy(&data, mapped, sizeof(data));
            ctx->UnmapBuffer(staging, MAP_READ);
        };
        std::array<float4,4> positions{{{0,.04f,0,1},{-1,0,-1,1},{0,0,1,1},{1,0,-1,1}}};
        const auto initialPositions = positions;
        std::array<float,4> radii{.05f,.01f,.01f,.01f};
        std::array<unsigned,4> kinds{1,0,0,0}, owners{0xffffffffu,0,0,0};
        std::array<uint4,64> refs;
        // Clockwise render winding: cross(C-A,B-A) points up, out of the solid.
        refs.fill({0xffffffffu,0xffffffffu,0xffffffffu,0xffffffffu}); refs[0]={3,2,1,0};
        std::array<float4,4> zeros{};
        GpuFluidSurfaceBodyParams material{}; material.collision = {1,1,1,0};
        GpuParticleDispatchConstants constants{};
        constants.particleCount=4; constants.fluidSurfaceTriangleCount=1;
        constants.surfaceStabilizationMode=2; constants.dt=1.f/240;
        GpuPhysicsSolverConfig solver{}; solver.fluid1.z=.1f;
        make("PhysicsParticleDispatchConstantsBuffer", &constants, sizeof(constants),1,true);
        make("PhysicsSolverConfigBuffer", &solver,sizeof(solver),1,true);
        make("g_ParticlePositionsInvMass",positions.data(),16,4);
        make("g_ParticleRadii",radii.data(),4,4);
        make("g_ParticleKinds",kinds.data(),4,4);
        make("g_ParticleOwningSoftBodyIndices",owners.data(),4,4);
        make("g_FluidSoftSurfaceSampleRefs",refs.data(),16,64);
        make("g_FluidSurfaceBodyParams",&material,sizeof(material),1);
        make("g_FluidIterationDelta",zeros.data(),16,4);
        make("g_FluidClothContactSupport",zeros.data(),16,4);
        make("g_FluidSoftSurfaceReactions",zeros.data(),16,1);
        gpu::ShaderSourceProvider sources(device.shaderSourceConfig());
        gpu::GpuComputePass pass;
        const auto &def=passdefs::kSolveFluidSoftSurfaceContacts;
        check(pass.initialize(device,sources.streamFactory(),mask,def),"Pass initialization failed");
        std::array<gpu::GpuBufferBinding,11> bindings;
        check(def.variableCount == 10, "Update test bindings for changed contact resources");
        for (unsigned i=0;i<10;++i) {
            const std::string name=def.variables[i].Name;
            const bool writable=name=="g_ParticlePositionsInvMass" || name=="g_FluidIterationDelta" ||
                name=="g_FluidClothContactSupport" || name=="g_FluidSoftSurfaceReactions";
            bindings[i]={def.variables[i].Name,buffers.at(name),writable?BUFFER_VIEW_UNORDERED_ACCESS:BUFFER_VIEW_SHADER_RESOURCE};
        }
        bindings[10]={"PhysicsSolverConfigBuffer",buffers.at("PhysicsSolverConfigBuffer"),BUFFER_VIEW_SHADER_RESOURCE};
        auto dispatch = [&] { check(pass.dispatch(ctx,0,bindings,1),"Contact dispatch failed"); };
        dispatch(); read("g_ParticlePositionsInvMass",positions);
        check(std::abs(positions[0].y-.05f)<1e-6f,"Final repair did not remove overlap");
        for(unsigned i=1;i<4;++i)
            check(std::memcmp(&positions[i],&initialPositions[i],16)==0,"Final repair moved the accepted wall");
        std::array<float4,4> delta;
        read("g_FluidIterationDelta",delta);
        check(std::memcmp(delta.data(),zeros.data(),sizeof(delta))==0,"Final repair created velocity displacement");
        float4 reaction{}; read("g_FluidSoftSurfaceReactions",reaction);
        check(reaction.x==0 && reaction.y==0 && reaction.z==0,"Final repair generated a new wall reaction");
        positions[0].y=.08f; update("g_ParticlePositionsInvMass",positions); dispatch();
        read("g_ParticlePositionsInvMass",positions);
        check(std::abs(positions[0].y-.08f)<1e-6f,"Final repair pulled back a separating drop");
        positions=initialPositions; update("g_ParticlePositionsInvMass",positions);
        constants.surfaceStabilizationMode=0; update("PhysicsParticleDispatchConstantsBuffer",constants);
        dispatch(); read("g_FluidIterationDelta",delta); read("g_FluidSoftSurfaceReactions",reaction);
        check(delta[0].y>0 && reaction.y<0,"Ordinary two-way contact was disabled");
        CRESSIM_LOG_INFO("Final separation: no velocity kick, no wall reaction, ordinary two-way contact retained.\n");
        return 0;
    } catch(const std::exception &e) { CRESSIM_LOG_ERROR(e.what()); return 1; }
}
