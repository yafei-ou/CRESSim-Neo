#include "../../examples/helpers/psm_scene_tool.h"
#include "../../examples/helpers/vein_cut_runtime.h"
#include <iostream>

using namespace cressim::neo;
namespace
{
void check(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
}
int main(int argc, char **argv)
{
    try {
        engine::RuntimeConfig config;
        config.physicsDesc.experimentalCudaBackend=argc>1 && std::string(argv[1])=="--experimental-cuda";
        config.physicsDesc.gravity={0,0,0};
        config.physicsDesc.substeps=4;
        config.physicsDesc.enableBlockingReadback=true;
        config.physicsDesc.reserveSoftTopologyGrowth=true;
        config.physicsDesc.toolSurfaceCandidatePadding=.1f;
        engine::Runtime runtime;
        check(runtime.initialize(config),"Runtime failed");
        auto &world=runtime.getWorld(); auto &physics=world.physicsWorld();
        const auto root=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
        examples::psm::SceneTool tool(runtime,root/"extern/dvrk_description",1);
        physics.ensureDerivedStateUpToDate();
        check(physics.colliderSnapshot().size()==11,"Expected five wrist/shaft shapes and six blade rails");
        check(std::count_if(physics.colliderSnapshot().begin(),physics.colliderSnapshot().end(),
            [](const auto &shape){return std::abs(shape.shapeParams.x-.012f)<1e-6f;})==6,
            "Blade contact no longer follows the thin blade plates");
        const auto collider=physics.colliderSnapshot().front();
        check(collider.collisionLayer==8 && collider.collisionMask==7,"Tool contact mask incorrect");
        const auto rigid=*physics.tryGetRigidBody(collider.entityId);
        const auto rotation=rigid.rotation*collider.localRotation;
        const auto center=rigid.position+rigid.rotation.RotateVector(collider.localPosition);
        // Small test patches intentionally intersect the shaft. This checks the
        // complete-triangle path for the actual tool, tube, and both cloths.
        const auto start=center+rotation.RotateVector({collider.shapeParams.x-.02f,0,0});
        std::array<common::EntityId,4> entities;
        for(unsigned fixture=0;fixture<4;++fixture) {
            const std::vector<Diligent::float3> points{{0,0,0},{0,.03f,0},{0,0,.03f},{-.03f,0,0}};
            graphics::MeshResourceDesc mesh;
            for(unsigned n=0;n<(fixture==0 ? 4u:3u);++n) {
                graphics::MeshResourceDesc::Vertex v{};v.position=points[n];v.normal={1,0,0};mesh.vertices.push_back(v);
            }
            mesh.indices=fixture==0 ? std::vector<std::uint32_t>{0,1,2,0,3,1,0,2,3,1,3,2} : std::vector<std::uint32_t>{0,1,2};
            const auto entity=world.createEntity(); entities[fixture]=entity;
            engine::TransformComponent transform;transform.worldTransform.position=start;
            transform.worldTransform.rotation=rotation;world.setTransform(entity,transform);
            world.setMeshRenderer(entity,{runtime.getResources().registerMesh(mesh),
                runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;
            if(fixture==0) {
                body.source.kind=physics::SoftBodySourceKind::TetMesh;
                body.source.tetMesh.objectSpaceRestPositions=points;
                body.source.tetMesh.tetVertexIndices={0,2,1,3};
            } else {
                body.source.kind=physics::SoftBodySourceKind::ClothMesh;
                body.source.clothMesh.objectSpaceRestPositions={points[0],points[1],points[2]};
                body.source.clothMesh.triangles={{0,1,2}};
                body.fluidSurfaceCollisionEnabled=true;
                body.fluidSurfaceContactOnly=true;
                body.fluidReactionScale=0;body.fluidPressureReactionScale=0;
            }
            body.edgeCompliance=.001f;body.volumeCompliance=.001f;
            body.particleRadius=.02f;body.particleMass=1;
            body.selfCollisionEnabled=false;
            body.collisionLayer=fixture==0 ? 1:4;
            body.collisionMask=fixture==3 ? 0:8;
            check(world.setSoftBody(entity,body),"Test tissue authoring failed");
        }
        physics.ensureDerivedStateUpToDate();
        const auto initial=physics.particles().positionsInvMass;
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        for(unsigned step=0;step<8;++step) {
            frame.frameIndex=step;frame.timeSeconds=step/60.;runtime.prepare();
            check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Physics failed");runtime.endFrame(frame);
        }
        for(unsigned i=0;i<4;++i) {
            const auto *body=physics.tryGetSoftBody(entities[i]);double distance=0;
            for(unsigned n=0;n<body->particleCount;++n) {
                const auto p=body->particleOffset+n;
                const auto delta=physics.particles().positionsInvMass[p]-initial[p];
                distance+=std::sqrt(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z);
            }
            distance/=body->particleCount;
            std::cout<<"Tool contact fixture "<<i<<" displacement="<<distance<<"\n";
            check(std::isfinite(distance) && (i==3 ? distance<1e-4:distance>.005),"Surface contact or mask regression");
        }
        tool.closeBladesForTest(runtime);
        physics.ensureDerivedStateUpToDate();
        for(const auto &shape:physics.colliderSnapshot())
            check((shape.collisionMask & 1u)!=0u,
                  "Closing scissors must not disable contact with the tube");
        // Grow only the contact list, staying inside the scene's reserved
        // triangle buffers, as a real local cut does. Newly enabled triangles
        // must be found after growth instead of using the old GPU allocation.
        auto renderer=*world.tryGetMeshRenderer(entities[3]);
        auto mesh=*runtime.getResources().tryGetMesh(renderer.mesh);
        mesh.indices.insert(mesh.indices.end(),{0,1,2});
        renderer.mesh=runtime.getResources().registerMesh(mesh);
        world.setMeshRenderer(entities[3],renderer);
        for(unsigned step=8;step<28;++step)
        {
            const auto *reset=physics.tryGetSoftBody(entities[0]);
            for(unsigned i=0;i<reset->particleCount;++i)
            {
                const auto id=reset->particleOffset+i;
                auto previous=initial[id];previous.w=0;
                check(physics.syncParticleStateFromSimulation(id,initial[id],previous,{0,0,0,0}),
                      "Could not reset the persistent tool-contact fixture");
            }
            physics.finalizeParticleWriteback();
            frame.frameIndex=step;runtime.prepare();
            check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Contact solve failed after list growth");
            runtime.endFrame(frame);
        }
        auto body=*world.tryGetSoftBody(entities[3]);body.collisionMask=8;
        check(world.setSoftBody(entities[3],body),"Could not enable the new contact region");
        frame.frameIndex=28;runtime.prepare();
        check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Physics failed after contact-list growth");
        runtime.endFrame(frame);
        const auto *added=physics.tryGetSoftBody(entities[3]);
        float displacement=0;
        for(unsigned i=0;i<added->particleCount;++i)
        {
            const auto id=added->particleOffset+i;
            const auto delta=physics.particles().positionsInvMass[id]-initial[id];
            displacement+=std::sqrt(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z);
        }
        displacement/=added->particleCount;
        check(displacement>.005f,"Contact-list growth kept the stale GPU resource");
        std::cout<<"New contact after list growth displacement="<<displacement<<"\n";
        // Preparation/cutting must keep live state through render-binding
        // rebuilding and GPU allocation growth, including unrelated tissues.
        const auto target=*physics.tryGetSoftBody(entities[0]);
        const auto source=*world.tryGetSoftBody(entities[0]);
        const auto beforePoints=physics.particles().positionsInvMass;
        const auto beforePrevious=physics.particles().previousPositions;
        const auto beforeVelocity=physics.particles().velocities;
        std::vector<Diligent::float3> live;
        std::vector<Diligent::float4> p,v,previous;
        for(unsigned i=0;i<target.particleCount;++i)
        {
            const auto id=target.particleOffset+i;const auto x=beforePoints[id];
            live.push_back({x.x,x.y,x.z});p.push_back(x);previous.push_back(beforePrevious[id]);
            v.push_back({.1f,.2f,.3f,0});
        }
        using namespace examples::helpers;
        const auto refined=prepareVeinNearBlades(source.source.tetMesh.objectSpaceRestPositions,
            source.source.tetMesh.tetVertexIndices,live,std::vector<float>(live.size(),source.particleMass),
            live[0],.2f,.006f);
        check(refined.positions.size()>p.size(),"Runtime fixture was not locally refined");
        check(refined.surface.vertices.size()>64,"Fixture did not grow the rendered-position allocation");
        const auto expected=interpolateVeinCutState(refined,p);
        applyVeinGeometryEdit(runtime,entities[0],refined,expected,
            interpolateVeinCutState(refined,previous),interpolateVeinCutState(refined,v));
        runtime.prepare();check(runtime.uploadWorld(),"Prepared scene upload failed");
        check(runtime.getPhysicsSolver()->readbackParticleStateBlocking(physics),"Prepared state readback failed");
        const auto *prepared=physics.tryGetSoftBody(entities[0]);
        for(unsigned i=0;i<prepared->particleCount;++i)
        {
            const auto actual=physics.particles().positionsInvMass[prepared->particleOffset+i];
            const auto error=Diligent::float3{actual.x-expected[i].x,actual.y-expected[i].y,actual.z-expected[i].z};
            check(Diligent::dot(error,error)<1e-10f,"Mesh preparation reset a moving tissue to its rest shape");
            const auto velocity=physics.particles().velocities[prepared->particleOffset+i];
            check(std::abs(velocity.y-.2f)<1e-6f,"Mesh preparation lost live velocity");
        }
        // CPU physics can be correct while every tissue disappears: the GPU
        // pass that copies simulation points into drawing positions must also
        // refresh its bindings when the mesh allocations grow.
        const auto checkRenderedPositions=[&]()
        {
        const auto view=runtime.getPhysicsSolver()->gpuSceneView();
        const auto &bindings=physics.softRenderData().vertexBindings;
        gpu::GpuComputeBackendContext backend{};
        check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No rendering-position test backend");
        Diligent::BufferDesc desc;desc.Name="Test.PreparedRenderPositions";
        desc.Size=bindings.size()*sizeof(Diligent::float4);desc.Usage=Diligent::USAGE_STAGING;
        desc.CPUAccessFlags=Diligent::CPU_ACCESS_READ;desc.ImmediateContextMask=1ull<<backend.contextId;
        Diligent::RefCntAutoPtr<Diligent::IBuffer> readback;
        backend.renderDevice->CreateBuffer(desc,nullptr,&readback);
        check(readback!=nullptr,"Could not allocate rendered-position test readback");
        backend.computeContext->CopyBuffer(view.soft.renderPositionsBuffer,0,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
            readback,0,desc.Size,Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        backend.computeContext->Flush();backend.computeContext->WaitForIdle();
        void *mapped=nullptr;backend.computeContext->MapBuffer(readback,Diligent::MAP_READ,Diligent::MAP_FLAG_DO_NOT_WAIT,mapped);
        check(mapped!=nullptr,"Could not read prepared rendering positions");
        bool matched=true;
        for(unsigned i=0;i<bindings.size();++i)
        {
            const auto &b=bindings[i];const auto &points=physics.particles().positionsInvMass;
            const auto expected=points[b.particleIndices.x]*b.weights.x+points[b.particleIndices.y]*b.weights.y+
                points[b.particleIndices.z]*b.weights.z+points[b.particleIndices.w]*b.weights.w;
            const auto actual=static_cast<const Diligent::float4 *>(mapped)[i];
            const auto error=Diligent::float3{actual.x-expected.x,actual.y-expected.y,actual.z-expected.z};
            matched=matched && Diligent::dot(error,error)<1e-8f;
        }
        backend.computeContext->UnmapBuffer(readback,Diligent::MAP_READ);
        check(matched,"Refinement left drawing positions on stale GPU buffers; tissues disappear");
        };
        checkRenderedPositions(); // Valid even before the next physics step.
        frame.frameIndex=29;
        check(runtime.stepPhysics(frame),"Physics could not continue after preparation");runtime.endFrame(frame);
        float liveSpeed=0;
        for(unsigned i=0;i<prepared->particleCount;++i)
        {
            const auto velocity=physics.particles().velocities[prepared->particleOffset+i];
            liveSpeed=std::max(liveSpeed,std::abs(velocity.y));
        }
        check(liveSpeed>.01f,"Prepared particles stopped simulating after GPU growth");
        checkRenderedPositions();
        // Splitting a contacted surface must not change the projection of a
        // shared point solely because more triangles now meet at that point.
        std::array<common::EntityId,2> contactResolution;
        for(unsigned variant=0;variant<2;++variant)
        {
            contactResolution[variant]=world.createEntity();
            engine::TransformComponent transform;transform.worldTransform.position=start;
            transform.worldTransform.rotation=rotation;world.setTransform(contactResolution[variant],transform);
            std::vector<Diligent::float3> points{{0,0,0},{0,.03f,0},{0,0,.03f}};
            if(variant)points.insert(points.end(),{{0,.015f,0},{0,.015f,.015f},{0,0,.015f}});
            graphics::MeshResourceDesc mesh;
            for(auto p:points){graphics::MeshResourceDesc::Vertex vertex;vertex.position=p;vertex.normal={1,0,0};mesh.vertices.push_back(vertex);}
            mesh.indices=variant ? std::vector<unsigned>{0,3,5,3,1,4,5,4,2,3,4,5}:std::vector<unsigned>{0,1,2};
            world.setMeshRenderer(contactResolution[variant],{runtime.getResources().registerMesh(mesh),
                runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent surface;surface.source.kind=physics::SoftBodySourceKind::ClothMesh;
            surface.source.clothMesh.objectSpaceRestPositions=points;
            for(unsigned i=0;i<mesh.indices.size();i+=3)surface.source.clothMesh.triangles.push_back({mesh.indices[i],mesh.indices[i+1],mesh.indices[i+2]});
            surface.edgeCompliance=1e6f;surface.source.clothMesh.bendCompliance=1e6f;
            surface.particleRadius=.001f;surface.selfCollisionEnabled=false;surface.collisionLayer=4;surface.collisionMask=8;
            check(world.setSoftBody(contactResolution[variant],surface),"Contact resolution fixture failed");
        }
        frame.frameIndex=30;runtime.prepare();check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Contact resolution solve failed");runtime.endFrame(frame);
        const auto *coarse=physics.tryGetSoftBody(contactResolution[0]),*fine=physics.tryGetSoftBody(contactResolution[1]);
        float error=0,movement=0;
        for(unsigned i=0;i<3;++i)
        {
            const auto a=physics.particles().positionsInvMass[coarse->particleOffset+i];
            const auto b=physics.particles().positionsInvMass[fine->particleOffset+i];
            const Diligent::float3 delta{a.x-b.x,a.y-b.y,a.z-b.z};
            error=std::max(error,Diligent::length(delta));
            const auto origin=start+rotation.RotateVector({0,i==1 ? .03f:0.f,i==2 ? .03f:0.f});
            const Diligent::float3 moved{a.x-origin.x,a.y-origin.y,a.z-origin.z};movement=std::max(movement,Diligent::length(moved));
        }
        std::cout<<"Subdivision contact difference="<<error<<" movement="<<movement<<"\n";
        check(movement>.005f,"Contact resolution fixture did not touch the PSM");
        check(error<.002f,"Triangle subdivision changed shared-point tool contact");
        runtime.shutdown();
        return 0;
    } catch(const std::exception &e) { std::cerr<<e.what()<<"\n";return 1; }
}
