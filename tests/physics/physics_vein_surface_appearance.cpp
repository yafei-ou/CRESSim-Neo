#include "../../examples/helpers/vein_scissors_geometry.h"
#include "../../examples/helpers/vein_surface_appearance.h"
#include "../../examples/helpers/vein_cut_runtime.h"
#include "engine/runtime.h"
#include <cstring>
#include <iostream>

using namespace cressim::neo;
using namespace examples::helpers;
namespace {
void check(bool value,const char *message) {if(!value)throw std::runtime_error(message);}
}
int main()
{
    try {
        VeinIncisionGeometry base;
        base.positions={{-1,0,-1},{1,0,-1},{-1,.25f,-1},{1,.25f,-1},
                        {-1,0,1},{1,0,1},{-1,.25f,1},{1,.25f,1}};
        base.tets={0,1,3,7,0,3,2,7,0,2,6,7,0,6,4,7,0,4,5,7,0,5,1,7};
        lumpVeinPointMasses(base,4);buildPreparedVeinSurface(base);
        // Six separate face groups, with a smooth non-flat normal field on
        // top. This models a shaded curved wall adjoining sharp end rims.
        graphics::MeshResourceDesc original;original.softBodyDeformationNormals=true;
        std::map<std::pair<unsigned,unsigned>,unsigned> corners;
        for(unsigned i=0;i<base.surface.indices.size();i+=3) {
            std::array<unsigned,3> ids;
            for(unsigned j=0;j<3;++j)ids[j]=base.surface.softBodyParticleIndices[base.surface.indices[i+j]];
            auto n=Diligent::normalize(Diligent::cross(base.positions[ids[2]]-base.positions[ids[0]],
                                                      base.positions[ids[1]]-base.positions[ids[0]]));
            const unsigned group=n.x>.5f ? 0:n.x<-.5f ? 1:n.y>.5f ? 2:n.y<-.5f ? 3:n.z>.5f ? 4:5;
            for(auto id:ids) {
                auto found=corners.find({id,group});
                if(found==corners.end()) {
                    graphics::MeshResourceDesc::Vertex v;v.position=base.positions[id];
                    v.normal=group==2 ? Diligent::float3{.25f*v.position.x,1,.25f*v.position.z}:n;
                    v.texCoordU=(v.position.x+1)*.5f;v.texCoordV=(v.position.z+1)*.5f;
                    const auto index=unsigned(original.vertices.size());original.vertices.push_back(v);
                    original.softBodyParticleIndices.push_back(id);found=corners.emplace(std::pair{id,group},index).first;
                }
                original.indices.push_back(found->second);
            }
        }
        base.surface=original;
        auto fine=prepareVeinNearBladeTips(base.positions,base.tets,base.positions,base.particleMasses,
            {{0,.25f,0}},.1f,.45f);
        check(fine.positions.size()>base.positions.size(),"Fixture was not subdivided");
        const auto positions=fine.positions;
        const auto tets=fine.tets;
        preserveVeinSurfaceAppearance(fine,base.positions,base.surface);
        check(positions==fine.positions && tets==fine.tets,"Appearance transfer changed physics");
        check(fine.surface.softBodyDeformationNormals,"Subdivision lost smooth-normal mode");
        std::array<unsigned,8> oldGroups{},newGroups{};
        for(auto id:original.softBodyParticleIndices)++oldGroups[id];
        for(unsigned i=0;i<fine.surface.vertices.size();++i) {
            const auto &v=fine.surface.vertices[i];const auto id=fine.surface.softBodyParticleIndices[i];
            if(id<8)++newGroups[id];
            check(std::abs(v.texCoordU-(v.position.x+1)*.5f)<1e-5f &&
                  std::abs(v.texCoordV-(v.position.z+1)*.5f)<1e-5f,"Subdivision changed surface UVs");
            if(v.normal.y>.5f)check(Diligent::length(v.normal-Diligent::float3{.25f*v.position.x,1,.25f*v.position.z})<1e-5f,
                                    "Inserted point lost the original smooth field");
        }
        check(oldGroups==newGroups,"Subdivision merged sharp rims");

        VeinCutPlane plane;plane.center={0,.125f,0};plane.halfLength=2;plane.halfWidth=1;
        auto cut=makeVeinIncisionGeometry(base.positions,base.tets,plane,base.particleMasses);
        preserveVeinSurfaceAppearance(cut,base.positions,base.surface);
        unsigned woundFaces=0;
        for(unsigned i=0;i<cut.surface.indices.size();i+=3) {
            const auto &a=cut.surface.vertices[cut.surface.indices[i]];
            const auto &b=cut.surface.vertices[cut.surface.indices[i+1]];
            const auto &c=cut.surface.vertices[cut.surface.indices[i+2]];
            if(std::abs(std::abs(a.position.z)-1)<1e-6 &&
               std::abs(a.position.z-b.position.z)<1e-6 && std::abs(a.position.z-c.position.z)<1e-6)
                check(cut.surface.softBodyTriangleFlags.at(i/3)==0,"Cut recovery spread onto the untouched wall");
            if(std::abs(a.position.z)>1e-6 || std::abs(b.position.z)>1e-6 || std::abs(c.position.z)>1e-6)continue;
            const auto normal=Diligent::normalize(Diligent::cross(c.position-a.position,b.position-a.position));
            check((cut.surface.softBodyTriangleFlags.at(i/3)&graphics::MeshResourceDesc::kSoftBodyCutFace)!=0,
                "New wound lost its oriented material-side contact flag");
            for(const auto *v:{&a,&b,&c})check(Diligent::length(v->normal-normal)<1e-5f,
                "New wound face inherited the uncut wall's smooth normal");
            ++woundFaces;
        }
        check(woundFaces>0,"Wound appearance fixture did not cut material");
        auto refinedCut=prepareVeinNearBladeTips(cut.positions,cut.tets,cut.positions,cut.particleMasses,
            {{0,.125f,0}},.2f,.25f);
        preserveVeinSurfaceAppearance(refinedCut,cut.positions,cut.surface);
        unsigned inheritedWounds=0;
        for(auto flag:refinedCut.surface.softBodyTriangleFlags)
            if(flag&graphics::MeshResourceDesc::kSoftBodyCutFace)++inheritedWounds;
        check(inheritedWounds>=woundFaces,"Refinement lost previous wound contact sides");

        engine::RuntimeConfig config;config.physicsDesc.gravity={0,0,0};
        config.physicsDesc.enableBlockingReadback=true;
        engine::Runtime runtime;check(runtime.initialize(config),"Runtime failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
        std::array<common::EntityId,2> entities;
        for(unsigned variant=0;variant<2;++variant) {
            const auto &mesh=variant ? fine:base;const auto entity=world.createEntity();
            entities[variant]=entity;
            engine::TransformComponent transform;transform.worldTransform.position={4.f*variant,0,0};
            world.setTransform(entity,transform);
            world.setMeshRenderer(entity,{runtime.getResources().registerMesh(mesh.surface),
                runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::TetMesh;
            body.source.tetMesh.objectSpaceRestPositions=mesh.positions;body.source.tetMesh.tetVertexIndices=mesh.tets;
            for(unsigned i=0;i<mesh.positions.size();++i)body.source.tetMesh.staticParticleIndices.push_back(i);
            body.collisionMask=0;body.selfCollisionEnabled=false;
            check(world.setSoftBody(entity,body),"Fixture authoring failed");
        }
        runtime.prepare();check(runtime.uploadWorld(),"Upload failed");
        gpu::GpuComputeBackendContext backend;check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No GPU context");
        const auto readNormals=[&] {
            const auto scene=runtime.getPhysicsSolver()->gpuSceneView();
            std::vector<Diligent::float4> values(physics.softRenderData().vertexBindings.size());
            Diligent::BufferDesc desc;desc.Name="NormalTransfer.Readback";desc.Size=values.size()*sizeof(values[0]);
            desc.Usage=Diligent::USAGE_STAGING;desc.CPUAccessFlags=Diligent::CPU_ACCESS_READ;
            desc.ImmediateContextMask=gpu::contextMaskForId(backend.contextId);
            Diligent::RefCntAutoPtr<Diligent::IBuffer> buffer;backend.renderDevice->CreateBuffer(desc,nullptr,&buffer);
            check(buffer!=nullptr,"Readback allocation failed");
            backend.computeContext->CopyBuffer(scene.soft.renderNormalsBuffer,0,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                buffer,0,desc.Size,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            backend.computeContext->Flush();backend.computeContext->WaitForIdle();void *mapped=nullptr;
            backend.computeContext->MapBuffer(buffer,Diligent::MAP_READ,Diligent::MAP_FLAG_DO_NOT_WAIT,mapped);
            check(mapped!=nullptr,"Readback failed");std::memcpy(values.data(),mapped,desc.Size);
            backend.computeContext->UnmapBuffer(buffer,Diligent::MAP_READ);return values;
        };
        float maximumError=0;
        for(unsigned phase=0;phase<2;++phase) {
            if(phase==1) {
                auto live=physics.particles().positionsInvMass;
                for(const auto &body:physics.softBodySnapshot())for(unsigned i=0;i<body.particleCount;++i) {
                    const auto p=body.source.tetMesh.objectSpaceRestPositions[i];
                    const auto offset=body.restTransform.position;
                    const Diligent::float3 scaled{1.2f*p.x,p.y/.96f,.8f*p.z};
                    const Diligent::float3 rotated{scaled.x,scaled.y*std::cos(.35f)-scaled.z*std::sin(.35f),
                                                          scaled.y*std::sin(.35f)+scaled.z*std::cos(.35f)};
                    live[body.particleOffset+i]={rotated.x+offset.x,rotated.y+offset.y,rotated.z+offset.z,0};
                }
                const auto particles=runtime.getPhysicsSolver()->gpuSceneView().soft.particles;
                for(auto *buffer:{particles.positionsInvMassBuffer,particles.previousPositionsBuffer})
                    backend.computeContext->UpdateBuffer(buffer,0,live.size()*sizeof(live[0]),live.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            }
            common::FrameContext frame;frame.frameIndex=phase;frame.deltaSeconds=1.f/60;
            check(runtime.stepPhysics(frame),"Normal transport simulation failed");
            const auto normals=readNormals();
            const auto &reference=physics.softRenderData().fallbackNormals;
            for(unsigned i=0;i<normals.size();++i) {
                Diligent::float3 expected{reference[i].x,reference[i].y,reference[i].z};
                if(phase==1) {
                    expected={expected.x/1.2f,expected.y*.96f,expected.z/.8f};
                    expected={expected.x,expected.y*std::cos(.35f)-expected.z*std::sin(.35f),
                                        expected.y*std::sin(.35f)+expected.z*std::cos(.35f)};
                }
                expected=Diligent::normalize(expected);
                const auto n=normals[i];const auto error=Diligent::length(Diligent::float3{n.x,n.y,n.z}-expected);
                check(std::isfinite(error) && error<3e-4f,"Refinement changed smooth shading under deformation");
                maximumError=std::max(maximumError,error);
            }
            runtime.endFrame(frame);
        }
        // Merely approaching must not publish new physical or visual geometry.
        const auto source=*world.tryGetSoftBody(entities[0]);
        const auto oldRenderer=*world.tryGetMeshRenderer(entities[0]);
        const auto *coarse=physics.tryGetSoftBody(entities[0]);
        Diligent::float3 center{};
        for(auto i:{2u,3u,6u,7u}) {
            const auto p=physics.particles().positionsInvMass[coarse->particleOffset+i];
            center+=Diligent::float3{p.x,p.y,p.z}*.25f;
        }
        BladeEdges blades{center+Diligent::float3{-.1f,0,-.025f},center+Diligent::float3{.1f,0,-.025f},
                         center+Diligent::float3{-.1f,0,.025f},center+Diligent::float3{.1f,0,.025f}};
        VeinScissorsPreparation preparation;
        const auto liveBeforePreparation=physics.particles().positionsInvMass;
        const auto prepared=editVeinWithScissors(runtime,entities[0],blades,{},true,&preparation);
        check(prepared.ready && prepared.prepared && prepared.cutUpdates==0,"Cutting preparation fixture did not prepare");
        check(preparation.geometry.positions.size()>base.positions.size(),"Cutting cache has no smaller pieces");
        check(world.tryGetSoftBody(entities[0])->source.tetMesh.tetVertexIndices==source.source.tetMesh.tetVertexIndices &&
              physics.tryGetSoftBody(entities[0])->particleCount==base.positions.size(),"Preparation changed the live mechanical mesh");
        check(world.tryGetMeshRenderer(entities[0])->mesh.id==oldRenderer.mesh.id,"Preparation replaced the visible surface");
        check(physics.particles().positionsInvMass==liveBeforePreparation,"Preparation moved live material points");
        for(auto &p:blades)p.z+=.05f;
        const auto repeated=editVeinWithScissors(runtime,entities[0],blades,{},true,&preparation);
        check(repeated.ready && repeated.cutUpdates==0,"Repeated preparation unexpectedly cut material");
        check(physics.tryGetSoftBody(entities[0])->particleCount==base.positions.size() &&
              world.tryGetMeshRenderer(entities[0])->mesh.id==oldRenderer.mesh.id,"Repeated preparation changed the live tube");
        check(physics.particles().positionsInvMass==liveBeforePreparation,"Repeated preparation moved live material points");
        const auto ancestry=interpolateVeinCutState(preparation.geometry,base.positions);
        check(ancestry==preparation.geometry.positions,"Cached pieces lost their live-point ancestry");
        std::cout<<"Surface transfer: sharp rims, UVs, new wound faces, GPU rest/deformed normals, and inactive cutting preparation; max error="<<maximumError<<'\n';
        runtime.shutdown();return 0;
    } catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
