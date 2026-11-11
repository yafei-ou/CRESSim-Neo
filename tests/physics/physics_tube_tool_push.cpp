#include "../../examples/helpers/psm_surface_guard.h"
#include "../../examples/helpers/surgical_cloth_response.h"
#include "../../examples/helpers/vein_scissors_geometry.h"

#include <iostream>

using namespace cressim::neo;
namespace
{
void check(bool value,const char *message) {if(!value)throw std::runtime_error(message);}
constexpr unsigned axialSegments=8,radialSegments=8;
examples::helpers::VeinIncisionGeometry makeTube()
{
    examples::helpers::VeinIncisionGeometry mesh;
    for(unsigned a=0;a<=axialSegments;++a)
        for(unsigned layer=0;layer<2;++layer)
            for(unsigned r=0;r<radialSegments;++r)
            {
                const float angle=6.28318530718f*r/radialSegments,radius=.18f+.07f*layer;
                mesh.positions.push_back({-1.f+2.f*a/axialSegments,radius*std::cos(angle),radius*std::sin(angle)});
            }
    auto tet=[&](unsigned a,unsigned b,unsigned c,unsigned d)
    {
        const auto &p=mesh.positions;
        if(Diligent::dot(Diligent::cross(p[b]-p[a],p[c]-p[a]),p[d]-p[a])<0)std::swap(b,c);
        mesh.tets.insert(mesh.tets.end(),{a,b,c,d});
    };
    for(unsigned a=0;a<axialSegments;++a)for(unsigned r=0;r<radialSegments;++r)
    {
        const auto n=(r+1)%radialSegments,lo=a*16,hi=(a+1)*16;
        tet(lo+r,hi+r,hi+n,hi+8+n);tet(lo+r,hi+n,lo+n,hi+8+n);
        tet(lo+r,lo+n,lo+8+n,hi+8+n);tet(lo+r,lo+8+n,lo+8+r,hi+8+n);
        tet(lo+r,lo+8+r,hi+8+r,hi+8+n);tet(lo+r,hi+8+r,hi+r,hi+8+n);
    }
    examples::helpers::buildPreparedVeinSurface(mesh);
    return mesh;
}
}
int main(int argc,char **argv)
{
    try
    {
        // Refinement changes element size, not the physical length over which
        // the controller measures vein elongation. Neither stencil may connect
        // across an actual separation in the material graph.
        {
            using examples::psm::TubeStretchNeighbor;
            const std::vector<Diligent::float3> rest{{0,0,0},{.01f,0,0},{.1f,0,0},
                {.5f,0,0},{1,0,0},{1.5f,0,0},{2,0,0}};
            std::vector<std::vector<TubeStretchNeighbor>> graph(rest.size());
            for(unsigned i=1;i<rest.size();++i) {
                graph[i-1].push_back({i,rest[i].x-rest[i-1].x});
                graph[i].push_back({i-1,rest[i].x-rest[i-1].x});
            }
            const auto connected=graph;
            examples::psm::buildTubeStretchStencil(graph,rest,0,0,1,{2,2,2});
            check(graph[0].size()==1 && graph[0][0].particle==4 && graph[0][0].restLength==2,
                "Refined strain stencil measured microscopic edges instead of material spacing");
            check(graph[3].size()==1 && graph[3][0].particle==5,"New material point lost longitudinal support");
            graph=connected;graph[3].pop_back();graph[4].erase(graph[4].begin());
            examples::psm::buildTubeStretchStencil(graph,rest,0,0,1,{1,1,1});
            check(graph[0].empty() && graph[3].empty(),"Stretch guard bridged the two sides of a cut");
        }
        bool vertical=false,cuda=false;
        for(int i=1;i<argc;++i) {
            vertical=vertical || std::string(argv[i])=="--vertical";
            cuda=cuda || std::string(argv[i])=="--experimental-cuda";
        }
        engine::RuntimeConfig config;
        config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=4;
        config.physicsDesc.defaultIterations=6;config.physicsDesc.enableBlockingReadback=true;
        config.physicsDesc.toolSurfaceCandidatePadding=.9f;
        config.physicsDesc.experimentalCudaBackend=cuda;
        engine::Runtime runtime;check(runtime.initialize(config),"Runtime failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
        const auto mesh=makeTube();
        std::array<common::EntityId,2> bodies,tools;
        std::array<Diligent::float3,2> toolPositions;
        for(unsigned i=0;i<2;++i)
        {
            const Diligent::float3 offset{4.f*i,0,0};
            bodies[i]=world.createEntity();engine::TransformComponent transform;
            transform.worldTransform.position=offset;world.setTransform(bodies[i],transform);
            world.setMeshRenderer(bodies[i],{runtime.getResources().registerMesh(mesh.surface),
                runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::TetMesh;
            body.source.tetMesh.objectSpaceRestPositions=mesh.positions;
            body.source.tetMesh.tetVertexIndices=mesh.tets;
            for(unsigned p=0;p<mesh.positions.size();++p)
                if(p<16 || p>=axialSegments*16)body.source.tetMesh.staticParticleIndices.push_back(p);
            body.particleMass=.03f;body.particleRadius=.02f;
            body.edgeCompliance=.0005f;body.volumeCompliance=0;
            body.selfCollisionEnabled=false;body.collisionLayer=1;body.collisionMask=8;
            check(world.setSoftBody(bodies[i],body),"Tube fixture failed");
            tools[i]=world.createEntity();toolPositions[i]=offset+Diligent::float3{0,0,-.355f};
            if(vertical)toolPositions[i]=offset+Diligent::float3{0,i ? -.43f:.43f,0};
            transform.worldTransform.position=toolPositions[i];world.setTransform(tools[i],transform);
            engine::RigidBodyComponent rigid;rigid.bodyType=physics::RigidBodyType::Kinematic;
            rigid.inverseMass=0;rigid.kinematicTargetEnabled=true;rigid.kinematicTargetPosition=toolPositions[i];
            world.setRigidBody(tools[i],rigid);
            engine::ColliderComponent collider;collider.shapeType=physics::ColliderShapeType::Sphere;
            collider.shapeParams={.08f,0,0,0};
            if(vertical) {
                collider.shapeType=physics::ColliderShapeType::Capsule;
                collider.shapeParams={.14f,.18f,0,0};
                collider.localRotation=Diligent::QuaternionF::RotationFromAxisAngle({0,0,1},1.57079632679f);
            }
            collider.collisionLayer=8;collider.collisionMask=1;
            collider.softSurfaceCollision=true;world.addCollider(tools[i],collider);
        }
        physics.ensureDerivedStateUpToDate();
        const auto shaders=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()/"assets/shaders";
        gpu::GpuComputeBackendContext backend;
        check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No GPU context");
        gpu::GpuGraphicsBackendContext graphics;
        check(runtime.getGpuDevice()->tryGetGraphicsBackendContext(graphics),"No graphics context");
        auto waitForQueries=[&] {
            // uploadWorld also records render metadata on the other queue.
            // Submit it before this test's blocking compute wait. The viewer
            // normally submits both queues as part of its regular frame.
            graphics.graphicsContext->Flush();
            backend.computeContext->WaitForIdle();
        };
        examples::psm::SurfaceGuard guards[2]{examples::psm::SurfaceGuard{0,.002f,
                vertical ? examples::helpers::kTubeMaxStretchRatio:0,examples::helpers::kTubeToolContactAllowance},
            examples::psm::SurfaceGuard{0,.002f,examples::helpers::kTubeMaxStretchRatio,examples::helpers::kTubeToolContactAllowance}};
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        float early[2]{},deformation[2]{},retreatStart[2]{};
        for(unsigned n=0;n<180;++n)
        {
            for(unsigned i=0;i<2;++i)
            {
                auto from=toolPositions[i];
                const Diligent::float3 movement=vertical ? Diligent::float3{0,(i ? 1.f:-1.f)*(n<120 ? .008f:-.008f),0}:
                    Diligent::float3{0,0,.012f};
                const auto to=from+movement;
                const Diligent::float3 half=vertical ? Diligent::float3{.18f,0,0}:Diligent::float3{};
                const float radius=vertical ? .14f:.08f;
                examples::psm::ToolProposal proposal{{from-half,radius},{from+half,0},{to-half,radius},{to+half,0},{8,1,0,0}};
                guards[i].submit(runtime,{proposal},shaders);
            }
            waitForQueries(); // Deterministic test only.
            for(unsigned i=0;i<2;++i)
            {
                float fraction;check(guards[i].poll(fraction),"Missing query answer");
                if(vertical)toolPositions[i].y+=(i ? 1.f:-1.f)*(n<120 ? .008f:-.008f)*fraction;
                else toolPositions[i].z+=.012f*fraction;
                auto rigid=*world.tryGetRigidBody(tools[i]);rigid.kinematicTargetPosition=toolPositions[i];
                world.setRigidBody(tools[i],rigid);
                if(n==89)early[i]=vertical ? std::abs(toolPositions[i].y-(i ? -.43f:.43f)):
                    toolPositions[i].z+.355f;
                if(n==119)retreatStart[i]=toolPositions[i].y;
            }
            frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Push failed");
            runtime.endFrame(frame);
            if(vertical && n==89)for(unsigned i=0;i<2;++i) {
                const auto *body=physics.tryGetSoftBody(bodies[i]);float center=0;
                for(unsigned j=0;j<16;++j)center+=physics.particles().positionsInvMass[
                    body->particleOffset+4*16+j].y/16;
                deformation[i]=center*(i ? 1.f:-1.f);
            }
        }
        std::cout<<"Tube travel after 90 steps: previous="<<early[0]<<" new="<<early[1]<<'\n';
        if(vertical) {
            std::cout<<"Vertical tube movement down="<<deformation[0]<<" up="<<deformation[1]<<'\n';
            for(unsigned i=0;i<2;++i) {
                check(early[i]>.12f && deformation[i]>.04f,"Wrist-sized capsule did not move the tube in the pushing direction");
                check((toolPositions[i].y-retreatStart[i])*(i ? -1.f:1.f)>.15f,"Tool could not retreat after a vertical push");
            }
        } else check(early[1]>early[0]+.025f && early[1]>early[0]*1.5f,"Tube did not allow a substantially deeper push");
        for(unsigned i=0;i<2;++i)
        {
            const auto *body=physics.tryGetSoftBody(bodies[i]);
            const auto authored=*world.tryGetSoftBody(bodies[i]);
            for(auto p:authored.source.tetMesh.staticParticleIndices)
            {
                const auto v=physics.particles().positionsInvMass[body->particleOffset+p];
                check(Diligent::length(Diligent::float3{v.x-4.f*i,v.y,v.z}-mesh.positions[p])<1e-5f,
                    "Tube push moved its pinned ends");
            }
            for(unsigned j=body->tetOffset;j<body->tetOffset+body->tetCount;++j)
            {
                const auto ids=physics.volumeConstraints()[j].particleIndices;
                const auto &p=physics.particles().positionsInvMass;
                auto xyz=[&](unsigned k){return Diligent::float3{p[k].x,p[k].y,p[k].z};};
                const float volume=Diligent::dot(Diligent::cross(xyz(ids.y)-xyz(ids.x),xyz(ids.z)-xyz(ids.x)),xyz(ids.w)-xyz(ids.x))/6;
                check(std::isfinite(volume) && volume>0,"Deeper pushing inverted a tube element");
            }
        }

        // Probe a known stretch state without a physics solve changing it.
        const auto fixture=world.createEntity();engine::TransformComponent transform;
        transform.worldTransform.position={10,0,0};world.setTransform(fixture,transform);
        engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::TetMesh;
        body.source.tetMesh.objectSpaceRestPositions={{-1,0,-1},{1,0,-1},{0,0,1},{0,-1,0}};
        body.source.tetMesh.tetVertexIndices={0,1,2,3};body.collisionLayer=1;body.collisionMask=8;
        graphics::MeshResourceDesc surface;
        for(auto p:body.source.tetMesh.objectSpaceRestPositions)
        {graphics::MeshResourceDesc::Vertex v{};v.position=p;surface.vertices.push_back(v);}
        surface.indices={0,2,1,0,1,3,1,2,3,2,0,3};
        world.setMeshRenderer(fixture,{runtime.getResources().registerMesh(surface),
            runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
        check(world.setSoftBody(fixture,body),"Stretch probe failed");
        runtime.prepare();check(runtime.uploadWorld(),"Probe upload failed");
        const auto offset=physics.tryGetSoftBody(fixture)->particleOffset;
        auto positions=physics.particles().positionsInvMass;
        auto probe=[&](float scale,float shift,bool retreat)
        {
            for(unsigned i=0;i<4;++i)
            {
                const auto p=body.source.tetMesh.objectSpaceRestPositions[i];
                positions[offset+i]={10+p.x*scale,p.y+shift,p.z,1};
            }
            backend.computeContext->UpdateBuffer(runtime.getPhysicsSolver()->gpuSceneView().soft.particles.positionsInvMassBuffer,
                0,positions.size()*sizeof(Diligent::float4),positions.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            const Diligent::float3 from{10-scale,shift+.0805f,-1};
            const auto to=from+Diligent::float3{0,retreat ? .02f:-.02f,0};
            examples::psm::ToolProposal proposal{{from,.08f},{from,0},{to,.08f},{to,0},{8,1,0,0}};
            guards[1].submit(runtime,{proposal},shaders);waitForQueries();
            float fraction;check(guards[1].poll(fraction),"Missing stretch answer");return fraction;
        };
        const auto healthy=probe(1.25f,0,false),extreme=probe(2.f,0,false);
        const auto retreat=probe(2.f,0,true),translated=probe(1.25f,3,false);
        std::cout<<"Guard fractions healthy="<<healthy<<" extreme="<<extreme<<" retreat="<<retreat
            <<" translated="<<translated<<'\n';
        check(healthy>.99f && translated>.99f,"Guard blocked normal yielding or free translation");
        check(extreme<.2f,"Guard allowed further excessive tube stretch");
        check(retreat>.99f,"Stretch limit blocked retreat");
        // A capsule can temporarily intersect a movable triangle's plane while
        // contact resolves. This used to return zero for EVERY direction.
        auto overlapProbe=[&](Diligent::float3 movement)
        {
            const Diligent::float3 a{9.9f,3,-1.f/3},b{10.1f,3,-1.f/3};
            examples::psm::ToolProposal proposal{{a,.08f},{b,0},{a+movement,.08f},{b+movement,0},{8,1,0,0}};
            guards[1].submit(runtime,{proposal},shaders);waitForQueries();
            float fraction;check(guards[1].poll(fraction),"Missing overlap answer");return fraction;
        };
        check(overlapProbe({0,.02f,0})>.99f,"Tool was trapped while retreating from an intersecting movable face");
        check(overlapProbe({.02f,0,0})>.99f,"Intersecting movable face blocked sideways movement");
        {
            const Diligent::float3 a{9.9f,3.001f,-1.f/3},b{10.1f,3.001f,-1.f/3};
            examples::psm::ToolProposal proposal{{a,.08f},{b,0},
                {a+Diligent::float3{0,-.005f,0},.08f},{b+Diligent::float3{0,-.005f,0},0},{8,1,0,0}};
            guards[1].submit(runtime,{proposal},shaders);waitForQueries();float fraction;
            check(guards[1].poll(fraction) && fraction<.01f,"Intact wall lost its bounded overlap check");
            auto renderer=*world.tryGetMeshRenderer(fixture);
            auto rim=*runtime.getResources().tryGetMesh(renderer.mesh);
            rim.softBodyTriangleFlags.assign(rim.indices.size()/3,graphics::MeshResourceDesc::kSoftBodyCutRim);
            renderer.mesh=runtime.getResources().registerMesh(rim);world.setMeshRenderer(fixture,renderer);
            runtime.prepare();check(runtime.uploadWorld(),"Cut-rim metadata upload failed");
            backend.computeContext->UpdateBuffer(runtime.getPhysicsSolver()->gpuSceneView().soft.particles.positionsInvMassBuffer,
                0,positions.size()*sizeof(positions[0]),positions.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
            guards[1].submit(runtime,{proposal},shaders);waitForQueries();
            check(guards[1].poll(fraction) && fraction>.99f,"Cut rim trapped a blade at the old intact-wall clearance");
        }
        // The query-only fixture uploaded render metadata without starting a
        // physics/render frame. Submit those uploads before runtime teardown.
        graphics.graphicsContext->WaitForIdle();
        return 0;
    }
    catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
