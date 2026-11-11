#include "engine/runtime.h"
#include "gpu/gpu_compute_pass.h"
#include "gpu/shader_source_provider.h"
#include "physics/physics_pass_definitions.h"
#include "physics/rigid_body_common.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#if CRESSIM_TEST_CUDA_BOUNDARY
#include "gpu/cuda_interop.h"
#include "physics/experimental/cuda_boundary_types.h"
#endif

using namespace cressim::neo;
using namespace cressim::neo::physics;
using namespace Diligent;

namespace
{
void check(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}
}

// Verify nearest-16 selection on the actual GPU. A one-bucket grid deliberately
// visits every triangle 27 times: duplicate candidates must not consume slots.
// Cover full/partial/empty selections, ties, mixed cloth/volume surfaces and filters.
int main()
{
    try
    {
        engine::Runtime runtime;
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &device = *runtime.getGpuDevice();
        gpu::GpuGraphicsBackendContext backend{};
        check(device.tryGetGraphicsBackendContext(backend), "Missing GPU context");
        auto *ctx = backend.graphicsContext;
        const auto mask = gpu::contextMaskForId(backend.contextId);
        std::map<std::string, RefCntAutoPtr<IBuffer>> buffers;
#if CRESSIM_TEST_CUDA_BOUNDARY
        using namespace cressim::neo::physics::experimental;
        std::map<std::string, std::unique_ptr<gpu::SharedExportBuffer>> shared;
#endif
        auto make = [&](const char *name, const void *data, unsigned stride, unsigned count,
                        BIND_FLAGS flags = BIND_SHADER_RESOURCE | BIND_UNORDERED_ACCESS) {
#if CRESSIM_TEST_CUDA_BOUNDARY
            const std::string key=name;
            if(key=="g_ParticlePositionsInvMass" || key=="g_FluidSoftSurfaceSampleRefs" ||
               key=="g_FluidClothContactSupport")
            {
                auto &exported=shared[key];exported=std::make_unique<gpu::SharedExportBuffer>();
                const std::uint32_t queue=ctx->GetDesc().QueueId;
                check(exported->ensureStructuredBuffer(backend.renderDevice,name,stride,count,count,
                    flags,USAGE_DEFAULT,CPU_ACCESS_NONE,mask,&queue,1),"Shared allocation failed");
                buffers[name]=exported->bufferRef();
                if(data)ctx->UpdateBuffer(buffers[name],0,Uint64(stride)*count,data,
                    RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
                return;
            }
#endif
            BufferDesc desc{};
            desc.Name = name;
            desc.Size = Uint64(stride) * count;
            desc.BindFlags = flags;
            desc.ImmediateContextMask = mask;
            if (flags != BIND_UNIFORM_BUFFER)
            {
                desc.Mode = BUFFER_MODE_STRUCTURED;
                desc.ElementByteStride = stride;
            }
            BufferData initial{};
            initial.pData = data;
            initial.DataSize = desc.Size;
            backend.renderDevice->CreateBuffer(desc, data ? &initial : nullptr, &buffers[name]);
            check(buffers[name] != nullptr, "Buffer allocation failed");
        };
        constexpr unsigned T = 32, N = 1 + 3 * T, K = 16;
        std::array<float4, N> positions{};
        std::array<unsigned, N> kinds{}, owners{}, materials{};
        std::array<uint4, N> metadata;
        std::array<uint4, T> triangles{};
        std::array<unsigned, T> order{};
        std::array<GpuFluidSurfaceBodyParams, 3> surfaces{};
        surfaces[0].collision.x = 1;
        surfaces[1].collision = {1, 0, 0, 1}; // Cloth: closest point, not seven samples.
        metadata.fill({0, 0, 1, 1});
        kinds[0] = 1;
        owners[0] = 0xffffffffu;
        for (unsigned t = 0; t < T; ++t)
        {
            const unsigned a = 1 + 3 * t;
            const float x = .025f + float(t) * .025f;
            positions[a] = {x, 0, 0, 1};
            positions[a + 1] = {x + .02f, .01f, 0, 1};
            positions[a + 2] = {x + .02f, -.01f, 0, 1};
            triangles[t] = {a, a + 1, a + 2, 0};
            for (unsigned v = a; v < a + 3; ++v) owners[v] = t >= 28 ? 2 : t % 2;
            order[t] = T - 1 - t; // Farthest first forces repeated replacements.
        }
        metadata[1].x = 1; // Different environment.
        metadata[4].w = 0; // Collision disabled by mask.
        FluidMaterialGpu material{};
        material.smoothingRadius = 1;
        GpuParticleDispatchConstants constants{};
        constants.particleCount = N;
        constants.fluidSurfaceTriangleCount = T;
        constants.particleCellRangeCapacity = 1;
        constants.fluidSurfaceGridCellSize = 2;
        const unsigned count = T, zero = 0;
        make("PhysicsParticleDispatchConstantsBuffer", &constants, sizeof(constants), 1, BIND_UNIFORM_BUFFER);
        make("g_ParticlePositionsInvMass", positions.data(), sizeof(float4), N);
        make("g_ParticleKinds", kinds.data(), sizeof(unsigned), N);
        make("g_FluidMaterialIndices", materials.data(), sizeof(unsigned), N);
        make("g_FluidMaterials", &material, sizeof(material), 1);
        make("g_ParticleOwningSoftBodyIndices", owners.data(), sizeof(unsigned), N);
        make("g_ParticleBroadPhaseMetadata", metadata.data(), sizeof(uint4), N);
        make("g_FluidSurfaceTriangles", triangles.data(), sizeof(uint4), T);
        make("g_FluidSurfaceBodyParams", surfaces.data(), sizeof(surfaces[0]), surfaces.size());
        make("g_FluidSurfaceGridBucketCounts", &count, sizeof(unsigned), 1);
        make("g_FluidSurfaceGridBucketOffsets", &zero, sizeof(unsigned), 1);
        make("g_FluidSurfaceGridTriangleIndices", order.data(), sizeof(unsigned), T);
        make("g_FluidSoftSurfaceSampleRefs", nullptr, sizeof(uint4), N * K);
        make("g_FluidClothContactSupport", nullptr, sizeof(float4), N);
        gpu::ShaderSourceProvider sources(device.shaderSourceConfig());
        gpu::GpuComputePass pass;
        const auto &definition = passdefs::kFindFluidSoftSurfaceNeighbors;
        check(pass.initialize(device, sources.streamFactory(), mask, definition) && pass.createVariants(1),
              "Surface shader initialization failed");
        std::array<gpu::GpuBufferBinding, 14> bindings{};
        check(definition.variableCount == bindings.size(), "Unexpected binding count");
        for (unsigned i = 0; i < bindings.size(); ++i)
        {
            const char *name = definition.variables[i].Name;
            const bool writable = std::string(name) == "g_FluidSoftSurfaceSampleRefs" ||
                                  std::string(name) == "g_FluidClothContactSupport";
            bindings[i] = {name, buffers.at(name), writable ? BUFFER_VIEW_UNORDERED_ACCESS : BUFFER_VIEW_SHADER_RESOURCE};
        }
        std::array<uint4, N * K> result{};
        BufferDesc readDesc{};
        readDesc.Size = sizeof(result);
        readDesc.Usage = USAGE_STAGING;
        readDesc.CPUAccessFlags = CPU_ACCESS_READ;
        readDesc.ImmediateContextMask = mask;
        RefCntAutoPtr<IBuffer> staging;
        backend.renderDevice->CreateBuffer(readDesc, nullptr, &staging);
        const std::array<float3, 7> weights{{{1.f/3,1.f/3,1.f/3}, {.6f,.2f,.2f},
            {.2f,.6f,.2f}, {.2f,.2f,.6f}, {.45f,.45f,.1f}, {.45f,.1f,.45f}, {.1f,.45f,.45f}}};
#if CRESSIM_TEST_CUDA_BOUNDARY
        gpu::CudaSharedBuffer cudaPositions,cudaRefs,cudaSupport;
        check(cudaPositions.importFromSharedExportBuffer(*shared.at("g_ParticlePositionsInvMass")) &&
            cudaRefs.importFromSharedExportBuffer(*shared.at("g_FluidSoftSurfaceSampleRefs")) &&
            cudaSupport.importFromSharedExportBuffer(*shared.at("g_FluidClothContactSupport")),"CUDA import failed");
        gpu::CudaStream stream;
        gpu::CudaExternalTimelineSemaphore fromVk,toVk;
        check(stream.initialize() && fromVk.initialize(backend.renderDevice,"Test.CudaReady") &&
            toVk.initialize(backend.renderDevice,"Test.VkReady") && fromVk.importIntoCuda() &&
            toVk.importIntoCuda(),"CUDA synchronization initialization failed");
        std::vector<BoundaryTriangle> descriptors;
        for(unsigned t=0;t<T;++t) {
            const auto tri=triangles[t];const auto meta=metadata[tri.x];const auto body=owners[tri.x];
            descriptors.push_back({tri.x,tri.y,tri.z,unsigned(surfaces[body].collision.w)&1u,
                meta.x,meta.z,meta.w,unsigned(surfaces[body].collision.x>0.5f)});
        }
        CudaBoundaryGraph *graph=nullptr;
        unsigned timeline=0;
        float previousRadius=-1;
#endif
        unsigned iteration=0;
        for (float radius : {1.f, 1.f, .12f, .01f})
        {
            // Move the actual GPU surface while reusing the graph and static
            // metadata. Boundary samples must follow these live positions.
            if(iteration++==1) {
                for(unsigned p=1;p<N;++p)positions[p].x+=.004f;
                ctx->UpdateBuffer(buffers.at("g_ParticlePositionsInvMass"),0,sizeof(positions),
                    positions.data(),RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            }
            material.smoothingRadius = radius;
            ctx->UpdateBuffer(buffers.at("g_FluidMaterials"), 0, sizeof(material), &material,
                              RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
#if CRESSIM_TEST_CUDA_BOUNDARY
            if(radius!=previousRadius) {
                destroyBoundaryGraph(graph);
                const BoundaryQuery query{0,metadata[0].x,metadata[0].z,metadata[0].w,radius};
                graph=createBoundaryGraph(descriptors.data(),T,&query,1,N,cudaPositions.devicePointer(),
                    cudaRefs.devicePointer(),cudaSupport.devicePointer(),stream.handle());
                check(graph!=nullptr,boundaryCudaError());previousRadius=radius;
            }
            StateTransitionDesc barriers[] = {
                {buffers.at("g_ParticlePositionsInvMass"),RESOURCE_STATE_UNKNOWN,RESOURCE_STATE_UNORDERED_ACCESS,STATE_TRANSITION_FLAG_UPDATE_STATE},
                {buffers.at("g_FluidSoftSurfaceSampleRefs"),RESOURCE_STATE_UNKNOWN,RESOURCE_STATE_UNORDERED_ACCESS,STATE_TRANSITION_FLAG_UPDATE_STATE},
                {buffers.at("g_FluidClothContactSupport"),RESOURCE_STATE_UNKNOWN,RESOURCE_STATE_UNORDERED_ACCESS,STATE_TRANSITION_FLAG_UPDATE_STATE}};
            ctx->TransitionResourceStates(3,barriers);
            check(fromVk.signalOnDeviceContext(ctx,++timeline),"Vulkan signal failed");ctx->Flush();
            check(fromVk.waitOnCudaStream(stream.handle(),timeline) && launchBoundaryGraph(graph,stream.handle()) &&
                toVk.signalOnCudaStream(stream.handle(),timeline) && toVk.waitOnDeviceContext(ctx,timeline),"Graph launch/synchronization failed");
#else
            check(pass.dispatch(ctx, 0, bindings, (N + 63) / 64), "Surface dispatch failed");
#endif
            ctx->CopyBuffer(buffers.at("g_FluidSoftSurfaceSampleRefs"), 0,
                            RESOURCE_STATE_TRANSITION_MODE_TRANSITION, staging, 0, sizeof(result),
                            RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            ctx->Flush();
            ctx->WaitForIdle();
            void *mapped = nullptr;
            ctx->MapBuffer(staging, MAP_READ, MAP_FLAG_DO_NOT_WAIT, mapped);
            check(mapped != nullptr, "Readback failed");
            std::memcpy(result.data(), mapped, sizeof(result));
            ctx->UnmapBuffer(staging, MAP_READ);
            std::map<unsigned, float> candidates;
            for (unsigned t = 2; t < 28; ++t)
            {
                const auto tri = triangles[t];
                for (unsigned s = t % 2 ? 7 : 0; s < (t % 2 ? 8 : 7); ++s)
                {
                    const auto a = positions[tri.x], b = positions[tri.y], c = positions[tri.z];
                    // For this fixture A is the cloth triangle's closest point.
                    const auto w = s == 7 ? float3{1,0,0} : weights[s];
                    const float x = a.x*w.x + b.x*w.y + c.x*w.z;
                    const float y = a.y*w.x + b.y*w.y + c.y*w.z;
                    const float d = x*x + y*y;
                    if (d < radius*radius) candidates[(t << 3) | s] = d;
                }
            }
            std::set<unsigned> selected;
            float farthest = 0;
            for (unsigned i = 0; i < K; ++i)
            {
                const auto r = result[i];
                if (r.w == 0xffffffffu) continue;
                check(candidates.count(r.w) != 0, "Selected an invalid, filtered or distant sample");
                check(selected.insert(r.w).second, "Duplicate sample selected");
                const auto tri = triangles[r.w >> 3];
                check(r.x == tri.x && r.y == tri.y && r.z == tri.z, "Incorrect reconstructed triangle");
                farthest = std::max(farthest, candidates.at(r.w));
            }
            check(selected.size() == std::min<size_t>(K, candidates.size()), "Wrong sample count");
            for (const auto &[id, distance] : candidates)
                check(selected.count(id) || distance + 1.e-6f >= farthest, "Omitted a nearer surface sample");
            for (unsigned i = K; i < result.size(); ++i)
                check(result[i].w == 0xffffffffu, "Non-fluid particle received samples");
        }
#if CRESSIM_TEST_CUDA_BOUNDARY
        destroyBoundaryGraph(graph);
#endif
        std::cout << "Surface nearest-neighbor selection passed\n";
        return 0;
    }
    catch (const std::exception &e)
    {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
