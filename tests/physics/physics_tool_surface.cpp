#include "../../examples/helpers/psm_surface_guard.h"
#include "engine/runtime.h"
#include <array>
#include <cmath>
#include <iostream>

using namespace cressim::neo;
namespace {
void check(bool value,const char *message) { if(!value) throw std::runtime_error(message); }
}
int main()
{
    try {
        engine::Runtime runtime;engine::RuntimeConfig config;
        config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=2;
        config.physicsDesc.enableBlockingReadback=true;
        check(runtime.initialize(config),"Runtime initialization failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
        std::array<common::EntityId,7> bodies;
        const std::vector<Diligent::float3> positions{{-1,0,-1},{1,0,-1},{0,0,1},{0,-1,0}};
        for(unsigned i=0;i<bodies.size();++i) {
            const bool tet=i==1;
            const auto entity=world.createEntity();bodies[i]=entity;
            engine::TransformComponent transform;transform.worldTransform.position={4.f*i,0,0};world.setTransform(entity,transform);
            graphics::MeshResourceDesc mesh;
            for(unsigned j=0;j<(tet ? 4:3);++j) {graphics::MeshResourceDesc::Vertex v{};v.position=positions[j];v.normal={0,1,0};mesh.vertices.push_back(v);}
            mesh.indices=tet ? std::vector<std::uint32_t>{0,2,1,0,1,3,1,2,3,2,0,3}:std::vector<std::uint32_t>{0,2,1};
            if(i!=6)world.setMeshRenderer(entity,{runtime.getResources().registerMesh(mesh),runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;body.particleRadius=.02f;body.particleMass=1;
            body.edgeCompliance=.001f;body.volumeCompliance=.001f;body.selfCollisionEnabled=false;
            body.collisionLayer=tet ? 1:4;body.collisionMask=i==3 ? 0:8;
            if(i==6) {body.source.kind=physics::SoftBodySourceKind::MeshfreeParticles;body.source.meshfreeParticles.particleRestPositions={{0,0,0},{.02f,0,0},{0,0,.02f}};}
            else if(tet) {body.source.kind=physics::SoftBodySourceKind::TetMesh;body.source.tetMesh.objectSpaceRestPositions=positions;body.source.tetMesh.tetVertexIndices={0,1,2,3};}
            else {body.source.kind=physics::SoftBodySourceKind::ClothMesh;body.source.clothMesh.objectSpaceRestPositions={positions[0],positions[1],positions[2]};body.source.clothMesh.triangles={{0,2,1}};if(i==4)body.source.clothMesh.staticParticleIndices={0,1,2};}
            check(world.setSoftBody(entity,body),"Surface fixture authoring failed");
            if(i==4)continue;
            const auto tool=world.createEntity();transform.worldTransform.position={4.f*i,i==5 ? -.03f:.03f,0};world.setTransform(tool,transform);
            engine::RigidBodyComponent rigid;rigid.bodyType=physics::RigidBodyType::Kinematic;rigid.inverseMass=0;rigid.inverseInertiaLocal={0,0,0};world.setRigidBody(tool,rigid);
            engine::ColliderComponent collider;collider.shapeType=physics::ColliderShapeType::Capsule;
            collider.shapeParams={.05f,.2f,0,0};collider.localRotation=Diligent::QuaternionF::RotationFromAxisAngle({0,0,1},1.5707963f);
            collider.softSurfaceCollision=i!=2;collider.collisionLayer=8;collider.collisionMask=1|4;
            check(world.addCollider(tool,collider).isValid(),"Capsule authoring failed");
        }
        physics.ensureDerivedStateUpToDate();
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        for(unsigned n=0;n<5;++n) {frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Surface physics failed");runtime.endFrame(frame);}
        for(unsigned i=0;i<bodies.size();++i) {
            const auto *body=physics.tryGetSoftBody(bodies[i]);float height=0;
            for(unsigned n=0;n<3;++n)height+=physics.particles().positionsInvMass[body->particleOffset+n].y/3;
            std::cout<<"Surface fixture "<<i<<" mean face height="<<height<<"\n";
            if(i<2)check(height<-.008f,"Tool missed triangle interior");
            else if(i==6)check(height<-.008f,"Surface tool disabled point contacts on a body without triangles");
            else if(i==5)check(height>.008f,"Two-sided triangle contact failed");
            else check(std::abs(height)<1e-5,"Legacy/masked/fixed fixture unexpectedly moved");
        }
        {
            examples::psm::SurfaceGuard guard;
            examples::psm::ToolProposal proposal{{15.8f,.2f,0,.05f},{16.2f,.2f,0,0},{15.8f,-.2f,0,.05f},{16.2f,-.2f,0,0},{8,7,0,0}};
            const auto root=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
            guard.submit(runtime,{proposal},root/"assets/shaders");
            gpu::GpuComputeBackendContext backend;check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No backend");
            // Blocking only in this test; production polls the fence next frame.
            backend.computeContext->WaitForIdle();float fraction=-1;
            check(guard.poll(fraction),"Query did not finish");
            std::cout<<"Fixed triangle allowed fraction="<<fraction<<"\n";
            check(fraction>.35f && fraction<.38f,"Tool did not stop before the fixed triangle");
            proposal.filter.y=0;guard.submit(runtime,{proposal},root/"assets/shaders");backend.computeContext->WaitForIdle();
            check(guard.poll(fraction) && fraction==1,"Motion guard ignored masks");
            proposal.filter.y=7;
            proposal.oldA.y=proposal.oldB.y=.049f;
            proposal.newA.y=proposal.newB.y=.08f;
            guard.submit(runtime,{proposal},root/"assets/shaders");backend.computeContext->WaitForIdle();
            check(guard.poll(fraction) && fraction==1,"Guard prevented retreat from overlap");
            proposal.newA.y=proposal.newB.y=.04f;
            guard.submit(runtime,{proposal},root/"assets/shaders");backend.computeContext->WaitForIdle();
            check(guard.poll(fraction) && fraction<.01f,"Guard allowed an existing overlap to grow");
            proposal.oldA.y=proposal.oldB.y=proposal.newA.y=proposal.newB.y=.0505f;
            proposal.newA.x+=.1f;proposal.newB.x+=.1f;
            guard.submit(runtime,{proposal},root/"assets/shaders");backend.computeContext->WaitForIdle();
            check(guard.poll(fraction) && fraction==1,"Guard prevented sliding along a fixed triangle");
        }
        {
            // The closest contact slides into a deeper part of an already
            // deformed sheet while the tool moves AWAY from that sheet. Its
            // backing limit must stop further pushing, not trap withdrawal.
            const auto entity=world.createEntity(),support=world.createEntity();
            engine::TransformComponent transform;transform.worldTransform.position={40,0,0};
            world.setTransform(entity,transform);world.setTransform(support,transform);
            engine::RigidBodyComponent backing;backing.bodyType=physics::RigidBodyType::Static;
            backing.inverseMass=0;world.setRigidBody(support,backing);
            const std::vector<Diligent::float3> rest{{0,0,0},{2,0,0},{0,0,2}};
            graphics::MeshResourceDesc mesh;mesh.indices={0,2,1};
            for(auto p:rest){graphics::MeshResourceDesc::Vertex v;v.position=p;v.normal={0,1,0};mesh.vertices.push_back(v);}
            world.setMeshRenderer(entity,{runtime.getResources().registerMesh(mesh),
                runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent cloth;cloth.source.kind=physics::SoftBodySourceKind::ClothMesh;
            cloth.source.clothMesh.objectSpaceRestPositions=rest;cloth.source.clothMesh.triangles={{0,2,1}};
            cloth.particleMass=1;cloth.collisionLayer=4;cloth.collisionMask=8;
            check(world.setSoftBody(entity,cloth),"Retreat fixture authoring failed");
            for(unsigned i=0;i<3;++i) {
                physics::AuthoredRigidParticleAttachmentConstraintState attachment;
                attachment.particle={entity,physics::AuthoredParticleReferenceType::SoftBodyParticle,i};
                attachment.rigidBodyEntityId=support;attachment.localAnchor=rest[i];attachment.compliance=.01f;
                check(world.upsertRigidParticleAttachmentConstraint(attachment),"Retreat attachment failed");
            }
            runtime.prepare();check(runtime.uploadWorld(),"Retreat fixture upload failed");
            auto live=physics.particles().positionsInvMass;
            const auto offset=physics.tryGetSoftBody(entity)->particleOffset;
            for(unsigned i=0;i<3;++i)live[offset+i].y=-.6f-.3f*rest[i].x;
            gpu::GpuComputeBackendContext backend;check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No backend");
            backend.computeContext->UpdateBuffer(runtime.getPhysicsSolver()->gpuSceneView().soft.particles.positionsInvMassBuffer,
                0,live.size()*sizeof(live[0]),live.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            examples::psm::SurfaceGuard guard(.55f,.002f);
            const auto shaders=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()/"assets/shaders";
            examples::psm::ToolProposal proposal{{40.5f,-.68f,.5f,.1f},{40.5f,-.68f,.5f,0},
                {40.52f,-.682f,.5f,.1f},{40.52f,-.682f,.5f,0},{8,4,0,0}};
            guard.submit(runtime,{proposal},shaders);backend.computeContext->WaitForIdle();float fraction;
            check(guard.poll(fraction) && fraction>.99f,"Deformed backing trapped separating tool contact");
            proposal.newA={40.494f,-.70f,.5f,.1f};proposal.newB={40.494f,-.70f,.5f,0};
            guard.submit(runtime,{proposal},shaders);backend.computeContext->WaitForIdle();
            check(guard.poll(fraction) && fraction<.01f,"Retreat handling disabled the backing's push limit");
            // A line crossing a triangle may leave only float-rounding bits
            // of closest-point separation. Those bits are not a usable normal.
            proposal.oldA={40.50003f,-.65f,.50001f,.1f};
            proposal.oldB={40.49997f,-.90f,.49999f,0};
            proposal.newA=proposal.oldA;proposal.newB=proposal.oldB;
            proposal.newA.y+=.02f;proposal.newB.y+=.02f;
            guard.submit(runtime,{proposal},shaders);backend.computeContext->WaitForIdle();
            check(guard.poll(fraction) && fraction>.99f,"Roundoff at an intersecting face trapped retreat");
        }
        {
            // Both wound copies start coincident. Distance-only contact sends
            // them both to the same side; oriented material contact opens the
            // two sides around a blade while retaining collision on both.
            std::array<common::EntityId,4> sides;
            for(unsigned i=0;i<4;++i) {
                const unsigned pair=i/2;
                const auto entity=world.createEntity();sides[i]=entity;
                engine::TransformComponent transform;transform.worldTransform.position={50.f+pair*4,0,0};
                world.setTransform(entity,transform);
                graphics::MeshResourceDesc mesh;
                const std::vector<Diligent::float3> points{{0,-.2f,0},{.4f,-.2f,0},{.2f,.2f,0}};
                for(auto p:points){graphics::MeshResourceDesc::Vertex v;v.position=p;v.normal={0,0,1};mesh.vertices.push_back(v);}
                mesh.indices=i%2 ? std::vector<unsigned>{0,2,1}:std::vector<unsigned>{0,1,2};
                if(pair)mesh.softBodyTriangleFlags={graphics::MeshResourceDesc::kSoftBodyCutFace};
                world.setMeshRenderer(entity,{runtime.getResources().registerMesh(mesh),
                    runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
                engine::SoftBodyComponent cloth;cloth.source.kind=physics::SoftBodySourceKind::ClothMesh;
                cloth.source.clothMesh.objectSpaceRestPositions=points;
                cloth.source.clothMesh.triangles={{mesh.indices[0],mesh.indices[1],mesh.indices[2]}};
                cloth.edgeCompliance=1e6f;cloth.source.clothMesh.bendCompliance=1e6f;
                cloth.particleMass=1;cloth.selfCollisionEnabled=false;cloth.collisionLayer=4;cloth.collisionMask=8;
                check(world.setSoftBody(entity,cloth),"Wound contact fixture failed");
                if(i%2==0) {
                    const auto tool=world.createEntity();transform.worldTransform.position+={.2f,0,.02f};
                    world.setTransform(tool,transform);
                    engine::RigidBodyComponent rigid;rigid.bodyType=physics::RigidBodyType::Kinematic;
                    rigid.inverseMass=0;world.setRigidBody(tool,rigid);
                    engine::ColliderComponent collider;collider.shapeType=physics::ColliderShapeType::Sphere;
                    collider.shapeParams={.08f,0,0,0};collider.softSurfaceCollision=true;
                    collider.collisionLayer=8;collider.collisionMask=4;world.addCollider(tool,collider);
                }
            }
            for(unsigned n=0;n<12;++n) {
                frame.frameIndex++;runtime.prepare();
                check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Wound contact solve failed");
                runtime.endFrame(frame);
            }
            float height[4]{};
            for(unsigned i=0;i<4;++i) {
                const auto *body=physics.tryGetSoftBody(sides[i]);
                for(unsigned j=0;j<3;++j)height[i]+=physics.particles().positionsInvMass[body->particleOffset+j].z/3;
            }
            std::cout<<"Wound sides z="<<height[2]<<","<<height[3]<<"; distance-only z="<<height[0]<<","<<height[1]<<'\n';
            check(std::abs(height[0]-height[1])<.001f,"Distance-only control fixture did not coincide");
            check(height[2]>.03f && height[3]<-.03f,"Coincident wound sides did not separate around the blade");
        }
        runtime.shutdown();return 0;
    } catch(const std::exception &error) {std::cerr<<error.what()<<"\n";return 1;}
}
