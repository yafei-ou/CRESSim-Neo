#pragma once
#include "engine/runtime.h"
#include "tube_stretch_stencil.h"
#include "gpu/gpu_compute_pass.h"
#include "gpu/shader_source_provider.h"
#include "DiligentEngine/DiligentCore/Graphics/GraphicsEngine/interface/Fence.h"
#include "DiligentEngine/DiligentCore/Graphics/GraphicsEngine/interface/RenderDevice.h"
#include <cstring>
#include <cmath>
#include <filesystem>
#include <vector>
#include <array>
#include <stdexcept>
#include <unordered_map>

namespace cressim::neo::examples::psm
{
struct ToolProposal
{
    Diligent::float4 oldA,oldB,newA,newB;
    Diligent::uint4 filter{8,7,0,0};
};
// One outstanding request, one four-byte answer. Never waits for the GPU or
// copies the tissue to the CPU. While an answer is pending, the robot holds.
class SurfaceGuard
{
    struct TissueSupport { Diligent::float4 anchorLimit{0,0,0,0}; Diligent::uint4 body{0,0,0,0}; };
    using TubeNeighbor=TubeStretchNeighbor;
    struct TubeReference {std::vector<Diligent::float3> points;float span=0;};
    std::unordered_map<common::EntityId,TubeReference> tubeReferences;
    static_assert(sizeof(TissueSupport)==32);
    static_assert(sizeof(TubeNeighbor)==16);
    gpu::GpuComputePass pass;
    gpu::GpuComputeBackendContext backend{};
    Diligent::RefCntAutoPtr<Diligent::IBuffer> proposals,result,staging,constants;
    Diligent::RefCntAutoPtr<Diligent::IBuffer> tissueSupports;
    Diligent::RefCntAutoPtr<Diligent::IBuffer> tubeNeighbors;
    Diligent::RefCntAutoPtr<Diligent::IFence> fence;
    std::uint64_t ticket=0;
    bool initialized=false,pending=false;
    float maxClothIndentation=0,clothContactAllowance=.002f;
    float maxTubeStretchRatio=0,tubeContactAllowance=.002f;
    unsigned tubeReferenceSegments=0;
    std::uint64_t supportRevision=~0ull,topologyRevision=~0ull;
    std::uint32_t supportCapacity=0;
    std::uint32_t neighborCapacity=0;
    std::array<Diligent::IBuffer *,9> boundSceneBuffers{};
public:
    explicit SurfaceGuard(float indentation=0,float allowance=.002f,
                          float tubeStretchRatio=0,float tubeAllowance=.002f,unsigned referenceSegments=0)
        : maxClothIndentation(indentation),clothContactAllowance(allowance),
          maxTubeStretchRatio(tubeStretchRatio),tubeContactAllowance(tubeAllowance),tubeReferenceSegments(referenceSegments)
    {
        if(!std::isfinite(indentation) || indentation<0 || !std::isfinite(allowance) || allowance<0)
            throw std::invalid_argument("Tool cloth limits must be finite and nonnegative");
        if(!std::isfinite(tubeStretchRatio) || tubeStretchRatio<0 ||
           (tubeStretchRatio>0 && tubeStretchRatio<1) || !std::isfinite(tubeAllowance) || tubeAllowance<0)
            throw std::invalid_argument("Tube tool limits require a nonnegative allowance and a stretch ratio of zero or at least one");
    }
    bool waiting() const { return pending; }
    bool poll(float &fraction)
    {
        if(!pending || fence->GetCompletedValue()<ticket) return false;
        void *data=nullptr;
        backend.computeContext->MapBuffer(staging,Diligent::MAP_READ,Diligent::MAP_FLAG_DO_NOT_WAIT,data);
        if(!data) return false;
        std::memcpy(&fraction,data,4);
        backend.computeContext->UnmapBuffer(staging,Diligent::MAP_READ);
        pending=false;
        if(!std::isfinite(fraction) || fraction<0 || fraction>1) throw std::runtime_error("Invalid tool surface query answer");
        return true;
    }
    void submit(engine::Runtime &runtime,const std::vector<ToolProposal> &items,const std::filesystem::path &shaders)
    {
        if(pending) throw std::runtime_error("Tool query already pending");
        // prepare/upload also makes the first frame's surface bindings available.
        runtime.prepare();
        if(!runtime.uploadWorld()) throw std::runtime_error("Tool query world upload failed");
        auto *device=runtime.getGpuDevice();
        if(!initialized) {
            if(!device->tryGetPhysicsBackendContext(backend)) throw std::runtime_error("No tool query backend");
            auto buffer=[&](Diligent::RefCntAutoPtr<Diligent::IBuffer> &out,unsigned bytes,unsigned stride,Diligent::BIND_FLAGS flags) {
                Diligent::BufferDesc d;d.Name="PSM.SurfaceGuard";d.Size=bytes;d.Usage=Diligent::USAGE_DEFAULT;
                d.BindFlags=flags;d.ImmediateContextMask=1ull<<backend.contextId;
                if(stride) {d.Mode=Diligent::BUFFER_MODE_STRUCTURED;d.ElementByteStride=stride;}
                backend.renderDevice->CreateBuffer(d,nullptr,&out);
                if(!out) throw std::runtime_error("Tool query buffer allocation failed");
            };
            buffer(proposals,32*sizeof(ToolProposal),sizeof(ToolProposal),Diligent::BIND_SHADER_RESOURCE);
            buffer(result,4,4,Diligent::BIND_UNORDERED_ACCESS);
            buffer(constants,32,0,Diligent::BIND_UNIFORM_BUFFER);
            Diligent::BufferDesc d;d.Name="PSM.SurfaceGuard.Answer";d.Size=4;d.Usage=Diligent::USAGE_STAGING;
            d.CPUAccessFlags=Diligent::CPU_ACCESS_READ;d.ImmediateContextMask=1ull<<backend.contextId;
            backend.renderDevice->CreateBuffer(d,nullptr,&staging);
            Diligent::FenceDesc fd;fd.Name="PSM.SurfaceGuard.Fence";backend.renderDevice->CreateFence(fd,&fence);
            if(!staging || !fence) throw std::runtime_error("Tool query readback allocation failed");
            const Diligent::ShaderResourceVariableDesc vars[]{
                {Diligent::SHADER_TYPE_COMPUTE,"ToolQueryConstants",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Positions",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Triangles",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Layers",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Masks",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Environments",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Proposals",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_TissueSupports",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_TubeNeighbors",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_SupportPositions",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_SupportRotations",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
                {Diligent::SHADER_TYPE_COMPUTE,"g_Fraction",Diligent::SHADER_RESOURCE_VARIABLE_TYPE_MUTABLE},
            };
            gpu::ShaderSourceProvider sources(shaders.string());
            gpu::GpuComputePassDefinition definition{"physics/soft/solver/physics_tool_motion_query.cs.hlsl",
                "PSM.SurfaceGuard.CS","PSM.SurfaceGuard.PSO",vars,std::size(vars)};
            if(!pass.initialize(*device,sources.streamFactory(),1ull<<backend.contextId,definition))
                throw std::runtime_error("Tool motion query compilation failed");
            initialized=true;
        }
        if(items.empty() || items.size()>32) throw std::runtime_error("Invalid tool proposal count");
        const auto scene=runtime.getPhysicsSolver()->gpuSceneView();
        auto &physics=runtime.getWorld().physicsWorld();
        const unsigned capacity=std::max(scene.soft.particles.count,1u);
        const bool resize=capacity>supportCapacity;
        if(resize) {
            tissueSupports.Release();
            Diligent::BufferDesc d;d.Name="PSM.SurfaceGuard.TissueSupports";d.Size=capacity*sizeof(TissueSupport);
            d.Usage=Diligent::USAGE_DEFAULT;d.BindFlags=Diligent::BIND_SHADER_RESOURCE;
            d.Mode=Diligent::BUFFER_MODE_STRUCTURED;d.ElementByteStride=sizeof(TissueSupport);d.ImmediateContextMask=1ull<<backend.contextId;
            backend.renderDevice->CreateBuffer(d,nullptr,&tissueSupports);
            if(!tissueSupports)throw std::runtime_error("Tool support allocation failed");
            supportCapacity=capacity;
        }
        if(resize || supportRevision!=physics.rigidParticleAttachmentResolvedRevision() || topologyRevision!=physics.softTopologyRevision()) {
            std::vector<TissueSupport> supports(capacity);
            const auto &particles=physics.particles();
            const auto &bodies=physics.softBodySnapshot();
            std::vector<std::vector<TubeNeighbor>> neighbors(capacity);
            if(maxTubeStretchRatio>0)
                for(const auto &body:bodies)
                {
                    if(body.source.kind!=physics::SoftBodySourceKind::TetMesh)continue;
                    const auto &rest=body.source.tetMesh.objectSpaceRestPositions;
                    Diligent::float3 low{1e30f,1e30f,1e30f},high{-1e30f,-1e30f,-1e30f};
                    for(const auto &p:rest)for(unsigned axis=0;axis<3;++axis) {
                        low[axis]=std::min(low[axis],p[axis]);high[axis]=std::max(high[axis],p[axis]);
                    }
                    const auto extent=high-low;unsigned longitudinal=0;
                    if(extent.y>extent[longitudinal])longitudinal=1;
                    if(extent.z>extent[longitudinal])longitudinal=2;
                    const bool elongated=extent[longitudinal]>
                        2*std::max(extent[(longitudinal+1)%3],extent[(longitudinal+2)%3]);
                    for(unsigned i=body.particleOffset;i<body.particleOffset+body.particleCount;++i)
                        supports[i].body.w=1u;
                    const auto &edges=physics.distanceConstraints();
                    float minimumSpan=1e30f;
                    for(unsigned i=body.edgeOffset;i<body.edgeOffset+body.edgeCount;++i)
                    {
                        const auto &edge=edges.at(i);
                        if(!edge.enabled || edge.oneWay || edge.restLength<=1e-8f)continue;
                        if(edge.particleA<body.particleOffset || edge.particleA>=body.particleOffset+body.particleCount ||
                           edge.particleB<body.particleOffset || edge.particleB>=body.particleOffset+body.particleCount)continue;
                        // Limit elongation ALONG a vein. Its much shorter wall-
                        // thickness edges can change greatly during ordinary
                        // bending/contact without an elongated tube. Volume
                        // constraints and the local inversion guard protect them.
                        if(elongated) {
                            const auto delta=rest.at(edge.particleB-body.particleOffset)-
                                rest.at(edge.particleA-body.particleOffset);
                            if(std::abs(delta[longitudinal])<.5f*Diligent::length(delta))continue;
                        }
                        neighbors[edge.particleA].push_back({edge.particleB,edge.restLength});
                        neighbors[edge.particleB].push_back({edge.particleA,edge.restLength});
                        minimumSpan=std::min(minimumSpan,std::abs(rest[edge.particleA-body.particleOffset][longitudinal]-
                            rest[edge.particleB-body.particleOffset][longitudinal]));
                    }
                    if(elongated && minimumSpan<1e30f) {
                        auto &reference=tubeReferences[body.entityId];
                        // Finer contact triangles must not shorten the physical
                        // span over which the controller measures elongation.
                        // A zero override keeps the mesh's original spacing.
                        if(reference.points.empty() || reference.points.size()>rest.size() ||
                           !std::equal(reference.points.begin(),reference.points.end(),rest.begin()))
                            reference={rest,tubeReferenceSegments ?
                                std::max(minimumSpan,extent[longitudinal]/tubeReferenceSegments):minimumSpan};
                        buildTubeStretchStencil(neighbors,rest,body.particleOffset,longitudinal,
                            reference.span,body.restTransform.scale);
                    }
                }
            if(maxClothIndentation>0)
                for(const auto &attachment:physics.rigidParticleAttachments()) {
                    const auto index=attachment.particleIndex;
                    if(!attachment.enabled || index>=particles.size() ||
                       particles.ownerTypes[index]!=static_cast<unsigned>(physics::ParticleOwnerType::SoftBody))continue;
                    const auto owner=particles.ownerIndices[index];
                    if(owner>=bodies.size() || bodies[owner].source.kind!=physics::SoftBodySourceKind::ClothMesh)continue;
                    supports[index].anchorLimit=attachment.localAnchor;
                    supports[index].anchorLimit.w=maxClothIndentation;
                    supports[index].body.x=attachment.rigidBodyIndex;
                }
            std::vector<TubeNeighbor> flatNeighbors;
            for(unsigned i=0;i<capacity;++i)
            {
                supports[i].body.y=static_cast<unsigned>(flatNeighbors.size());
                supports[i].body.z=static_cast<unsigned>(neighbors[i].size());
                flatNeighbors.insert(flatNeighbors.end(),neighbors[i].begin(),neighbors[i].end());
            }
            if(flatNeighbors.empty())flatNeighbors.push_back({0,0});
            if(flatNeighbors.size()>neighborCapacity)
            {
                tubeNeighbors.Release();
                Diligent::BufferDesc d;d.Name="PSM.SurfaceGuard.TubeNeighbors";
                d.Size=flatNeighbors.size()*sizeof(TubeNeighbor);d.Usage=Diligent::USAGE_DEFAULT;
                d.BindFlags=Diligent::BIND_SHADER_RESOURCE;d.Mode=Diligent::BUFFER_MODE_STRUCTURED;
                d.ElementByteStride=sizeof(TubeNeighbor);d.ImmediateContextMask=1ull<<backend.contextId;
                backend.renderDevice->CreateBuffer(d,nullptr,&tubeNeighbors);
                if(!tubeNeighbors)throw std::runtime_error("Tool tube-neighbor allocation failed");
                neighborCapacity=static_cast<unsigned>(flatNeighbors.size());
            }
            backend.computeContext->UpdateBuffer(tubeNeighbors,0,flatNeighbors.size()*sizeof(TubeNeighbor),
                flatNeighbors.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            backend.computeContext->UpdateBuffer(tissueSupports,0,supports.size()*sizeof(TissueSupport),supports.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            supportRevision=physics.rigidParticleAttachmentResolvedRevision();topologyRevision=physics.softTopologyRevision();
        }
        struct Counts {std::uint32_t triangles,particles,proposals;float allowance;
            float tubeAllowance,tubeStretch;std::uint32_t pad0,pad1;};
        const Counts counts{scene.soft.surfaceTriangleCount,scene.soft.particles.count,
            static_cast<unsigned>(items.size()),clothContactAllowance,tubeContactAllowance,maxTubeStretchRatio,0,0};
        const float one=1;
        auto *context=backend.computeContext;
        context->UpdateBuffer(constants,0,sizeof(counts),&counts,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        context->UpdateBuffer(proposals,0,items.size()*sizeof(ToolProposal),items.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        context->UpdateBuffer(result,0,4,&one,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        const auto read=Diligent::BUFFER_VIEW_SHADER_RESOURCE;
        const std::array<Diligent::IBuffer *,9> sceneBuffers{
            scene.soft.particles.positionsInvMassBuffer,scene.soft.fluidSurfaceTrianglesBuffer,
            scene.soft.particles.collisionLayersBuffer,scene.soft.particles.collisionMasksBuffer,
            scene.soft.particles.environmentIndicesBuffer,tissueSupports.RawPtr(),
            scene.rigid.statePositionsBuffer,scene.rigid.stateOrientationsBuffer,tubeNeighbors.RawPtr()};
        // Refinement can replace these allocations. MUTABLE shader resources
        // require a fresh binding set, just as the main physics passes do.
        if(sceneBuffers!=boundSceneBuffers)
        {
            if(!pass.forceRecreateAllVariants())throw std::runtime_error("Could not refresh tool query after tissue growth");
            boundSceneBuffers=sceneBuffers;
        }
        const std::array bindings{
            gpu::GpuBufferBinding{"ToolQueryConstants",constants,read},
            gpu::GpuBufferBinding{"g_Positions",scene.soft.particles.positionsInvMassBuffer,read},
            gpu::GpuBufferBinding{"g_Triangles",scene.soft.fluidSurfaceTrianglesBuffer,read},
            gpu::GpuBufferBinding{"g_Layers",scene.soft.particles.collisionLayersBuffer,read},
            gpu::GpuBufferBinding{"g_Masks",scene.soft.particles.collisionMasksBuffer,read},
            gpu::GpuBufferBinding{"g_Environments",scene.soft.particles.environmentIndicesBuffer,read},
            gpu::GpuBufferBinding{"g_Proposals",proposals,read},
            gpu::GpuBufferBinding{"g_TissueSupports",tissueSupports,read},
            gpu::GpuBufferBinding{"g_TubeNeighbors",tubeNeighbors,read},
            gpu::GpuBufferBinding{"g_SupportPositions",scene.rigid.statePositionsBuffer,read},
            gpu::GpuBufferBinding{"g_SupportRotations",scene.rigid.stateOrientationsBuffer,read},
            gpu::GpuBufferBinding{"g_Fraction",result,Diligent::BUFFER_VIEW_UNORDERED_ACCESS},
        };
        if(counts.triangles && !pass.dispatch(context,0,bindings,(counts.triangles+63)/64,counts.proposals)) throw std::runtime_error("Tool query dispatch failed");
        context->CopyBuffer(result,0,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION,staging,0,4,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        context->EnqueueSignal(fence,++ticket);context->Flush();pending=true;
    }
};
}
