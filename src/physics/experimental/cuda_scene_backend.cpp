#include "cuda_scene_backend.h"
#include "common/logger.h"
#include "gpu/cuda_interop.h"
#include "physics/physics_scene_gpu_state.h"

#if CRESSIM_NEO_EXPERIMENTAL_CUDA_PHYSICS
#include "cuda_boundary_types.h"
#include <algorithm>
#include <vector>
#endif

namespace cressim::neo::physics::experimental
{
struct CudaSceneBackend::Impl
{
#if CRESSIM_NEO_EXPERIMENTAL_CUDA_PHYSICS
    gpu::SharedExportBuffer refs, support;
    gpu::CudaSharedBuffer positionsCuda, refsCuda, supportCuda;
    gpu::CudaStream stream;
    gpu::CudaExternalTimelineSemaphore fromGraphics, toGraphics;
    Diligent::RefCntAutoPtr<Diligent::IDeviceContext> context;
    CudaBoundaryGraph *graph = nullptr;
    Diligent::IBuffer *boundPositions = nullptr;
    std::uint64_t signature = 0, timeline = 0;
    unsigned particleCount = 0;
    ~Impl()
    {
        if (stream.isInitialized())
            stream.synchronize();
        if (context)
        {
            context->Flush();
            context->WaitForIdle();
        }
        destroyBoundaryGraph(graph);
    }
#endif
};
CudaSceneBackend::CudaSceneBackend() : mImpl(std::make_unique<Impl>()) {}
CudaSceneBackend::~CudaSceneBackend() = default;
bool CudaSceneBackend::isSupportedBuild() { return CRESSIM_NEO_EXPERIMENTAL_CUDA_PHYSICS != 0; }

bool CudaSceneBackend::prepare(gpu::GpuDevice &device, PhysicsSceneGpuState &state,
                               const PhysicsWorld &world)
{
#if !CRESSIM_NEO_EXPERIMENTAL_CUDA_PHYSICS
    (void)device;
    (void)state;
    (void)world;
    CRESSIM_LOG_ERROR("Experimental CUDA physics was not built. Configure with "
                      "-DCRESSIM_NEO_ENABLE_EXPERIMENTAL_CUDA_PHYSICS=ON.");
    return false;
#else
    auto &s = *mImpl;
    gpu::GpuComputeBackendContext backend{};
    if (!device.tryGetPhysicsBackendContext(backend))
        return false;
    s.context = backend.computeContext;
    const auto &p = world.particles();
    const auto &bodies = world.softBodySnapshot();
    const auto &materials = world.fluidMaterials();
    const auto &triangles = world.softRenderData().triangleParticleIndices;
    // Hash only boundary inputs. Robot pose updates do not upload this data.
    // Include filter/material edits and topology changes, including same-size cuts.
    std::uint64_t signature = 14695981039346656037ull;
    auto hash = [&](const void *data, std::size_t size) {
        auto bytes = static_cast<const unsigned char *>(data);
        for (std::size_t i = 0; i < size; ++i)
            signature = (signature ^ bytes[i]) * 1099511628211ull;
    };
    const auto particleCount = static_cast<unsigned>(p.size());
    hash(&particleCount, sizeof(particleCount));
    for (const auto *values :
         {&p.particleKinds, &p.environmentIndices, &p.collisionLayers, &p.collisionMasks,
          &p.owningSoftBodyIndices, &p.fluidMaterialIndices})
        hash(values->data(), values->size() * sizeof(unsigned));
    hash(triangles.data(), triangles.size() * sizeof(Diligent::uint4));
    for (const auto &body : bodies)
    {
        hash(&body.fluidSurfaceCollisionEnabled, sizeof(bool));
        hash(&body.fluidSurfaceContactOnly, sizeof(bool));
    }
    for (const auto &material : materials)
        hash(&material.smoothingRadius, sizeof(float));
    if (s.graph && s.signature == signature &&
        s.boundPositions == state.softPositionsInvMassSharedBuffer().buffer())
        return true;

    // Capacity/topology edits are rare. Drain outstanding readers before releasing
    // a graph or an imported buffer; no such wait happens during normal steps.
    backend.computeContext->Flush();
    backend.computeContext->WaitForIdle();
    if (s.stream.isInitialized() && !s.stream.synchronize())
        return false;
    destroyBoundaryGraph(s.graph);
    s.graph = nullptr;
    s.positionsCuda.reset();
    s.refsCuda.reset();
    s.supportCuda.reset();
    if (!s.positionsCuda.importFromSharedExportBuffer(state.softPositionsInvMassSharedBuffer()))
    {
        CRESSIM_LOG_ERROR(
            "Experimental CUDA backend cannot import particle positions on this GPU.");
        return false;
    }
    if (!s.stream.isInitialized() &&
        (!s.stream.initialize() ||
         !s.fromGraphics.initialize(backend.renderDevice, "Experimental.Cuda.InputReady") ||
         !s.toGraphics.initialize(backend.renderDevice, "Experimental.Cuda.OutputReady") ||
         !s.fromGraphics.importIntoCuda() || !s.toGraphics.importIntoCuda()))
        return false;

    const auto mask = gpu::contextMaskForId(backend.contextId);
    const std::uint32_t queue = backend.computeContext->GetDesc().QueueId;
    if (!s.refs.ensureStructuredBuffer(
            backend.renderDevice, "Experimental.Cuda.SampleRefs", sizeof(Diligent::uint4),
            particleCount * 16u, 1,
            Diligent::BIND_SHADER_RESOURCE | Diligent::BIND_UNORDERED_ACCESS,
            Diligent::USAGE_DEFAULT, Diligent::CPU_ACCESS_NONE, mask, &queue, 1) ||
        !s.support.ensureStructuredBuffer(
            backend.renderDevice, "Experimental.Cuda.ContactSupport", sizeof(Diligent::float4),
            particleCount, 1, Diligent::BIND_SHADER_RESOURCE | Diligent::BIND_UNORDERED_ACCESS,
            Diligent::USAGE_DEFAULT, Diligent::CPU_ACCESS_NONE, mask, &queue, 1) ||
        !s.refsCuda.importFromSharedExportBuffer(s.refs) ||
        !s.supportCuda.importFromSharedExportBuffer(s.support))
        return false;

    std::vector<BoundaryTriangle> descriptors;
    descriptors.reserve(triangles.size());
    for (const auto &tri : triangles)
    {
        // Preserve source triangle indices, even for disabled surfaces.
        BoundaryTriangle d{};
        if (tri.x < p.size() && tri.y < p.size() && tri.z < p.size())
        {
            d.a = tri.x;
            d.b = tri.y;
            d.c = tri.z;
            d.environment = p.environmentIndices[tri.x];
            d.layer = p.collisionLayers[tri.x];
            d.mask = p.collisionMasks[tri.x];
            const auto owner = p.owningSoftBodyIndices[tri.x];
            if (owner < bodies.size())
            {
                d.enabled = bodies[owner].fluidSurfaceCollisionEnabled;
                d.contactOnly = bodies[owner].fluidSurfaceContactOnly;
            }
        }
        descriptors.push_back(d);
    }
    std::vector<BoundaryQuery> queries;
    for (unsigned i = 0; i < p.size(); ++i)
        if (p.particleKinds[i] == static_cast<unsigned>(ParticleKind::Fluid))
        {
            const auto material = p.fluidMaterialIndices[i];
            if (material >= materials.size())
                return false;
            queries.push_back({i, p.environmentIndices[i], p.collisionLayers[i],
                               p.collisionMasks[i],
                               std::max(materials[material].smoothingRadius, 1e-4f)});
        }
    if (descriptors.empty() || queries.empty())
        return true;
    s.graph = createBoundaryGraph(descriptors.data(), descriptors.size(), queries.data(),
                                  queries.size(), particleCount, s.positionsCuda.devicePointer(),
                                  s.refsCuda.devicePointer(), s.supportCuda.devicePointer(),
                                  s.stream.handle());
    if (!s.graph)
    {
        CRESSIM_LOG_ERROR("Experimental CUDA graph creation failed: ", boundaryCudaError());
        return false;
    }
    s.signature = signature;
    s.particleCount = particleCount;
    s.boundPositions = state.softPositionsInvMassSharedBuffer().buffer();
    CRESSIM_LOG_INFO("Experimental CUDA boundary graph ready: ", queries.size(),
                     " blood particles, ", descriptors.size(),
                     " surface triangles. XPBD/PBF response remains Vulkan.");
    return true;
#endif
}

bool CudaSceneBackend::findSurfaceNeighbors(Diligent::IDeviceContext *context,
                                            PhysicsSceneGpuState &state)
{
#if !CRESSIM_NEO_EXPERIMENTAL_CUDA_PHYSICS
    (void)context;
    (void)state;
    return false;
#else
    auto &s = *mImpl;
    if (!s.graph)
        return false;
    // Flush the preceding Vulkan writes, then order both APIs with GPU timeline
    // semaphores. No particle readback or host synchronization in this path.
    Diligent::StateTransitionDesc barriers[] = {
        {state.persistentParticles().positionsInvMassBuffer, Diligent::RESOURCE_STATE_UNKNOWN,
         Diligent::RESOURCE_STATE_UNORDERED_ACCESS, Diligent::STATE_TRANSITION_FLAG_UPDATE_STATE},
        {s.refs.buffer(), Diligent::RESOURCE_STATE_UNKNOWN,
         Diligent::RESOURCE_STATE_UNORDERED_ACCESS, Diligent::STATE_TRANSITION_FLAG_UPDATE_STATE},
        {s.support.buffer(), Diligent::RESOURCE_STATE_UNKNOWN,
         Diligent::RESOURCE_STATE_UNORDERED_ACCESS, Diligent::STATE_TRANSITION_FLAG_UPDATE_STATE}};
    context->TransitionResourceStates(3, barriers);
    const auto value = ++s.timeline;
    if (!s.fromGraphics.signalOnDeviceContext(context, value))
        return false;
    context->Flush();
    if (!s.fromGraphics.waitOnCudaStream(s.stream.handle(), value) ||
        !launchBoundaryGraph(s.graph, s.stream.handle()) ||
        !s.toGraphics.signalOnCudaStream(s.stream.handle(), value) ||
        !s.toGraphics.waitOnDeviceContext(context, value))
        return false;
    const auto &transient = state.transientBuffers();
    context->CopyBuffer(s.refs.buffer(), 0, Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                        transient.fluidSoftSurfaceSampleRefsBuffer, 0,
                        std::uint64_t(s.particleCount) * 16 * sizeof(Diligent::uint4),
                        Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    context->CopyBuffer(s.support.buffer(), 0, Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                        transient.fluidClothContactSupportBuffer, 0,
                        std::uint64_t(s.particleCount) * sizeof(Diligent::float4),
                        Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    return true;
#endif
}
} // namespace cressim::neo::physics::experimental
