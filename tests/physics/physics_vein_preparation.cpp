#include "../../examples/helpers/vein_scissors_geometry.h"
#include "physics/tet_elasticity.h"
#include "engine/runtime.h"
#include <chrono>
#include <iostream>

using namespace cressim::neo;
using namespace examples::helpers;
namespace
{
void check(bool value,const char *message){if(!value)throw std::runtime_error(message);}
}
int main()
{
    try
    {
        VeinIncisionGeometry base;
        constexpr unsigned nx=8,ny=2,nz=2;
        const auto index=[](unsigned x,unsigned y,unsigned z){return (x*(ny+1)+y)*(nz+1)+z;};
        for(unsigned x=0;x<=nx;++x)for(unsigned y=0;y<=ny;++y)for(unsigned z=0;z<=nz;++z)
            base.positions.push_back({-1+x*.25f,y*.15f,-.15f+z*.15f});
        const auto add=[&](unsigned a,unsigned b,unsigned c,unsigned d)
        {
            if(Diligent::dot(Diligent::cross(base.positions[b]-base.positions[a],base.positions[c]-base.positions[a]),
                base.positions[d]-base.positions[a])<0)std::swap(b,c);
            base.tets.insert(base.tets.end(),{a,b,c,d});
        };
        for(unsigned x=0;x<nx;++x)for(unsigned y=0;y<ny;++y)for(unsigned z=0;z<nz;++z)
        {
            const auto a=index(x,y,z),b=index(x+1,y,z),c=index(x,y+1,z),d=index(x+1,y+1,z),
                e=index(x,y,z+1),f=index(x+1,y,z+1),g=index(x,y+1,z+1),h=index(x+1,y+1,z+1);
            add(a,b,d,h);add(a,d,c,h);add(a,c,g,h);add(a,g,e,h);add(a,e,f,h);add(a,f,b,h);
        }
        lumpVeinPointMasses(base,18);
        buildPreparedVeinSurface(base);
        const std::vector<Diligent::float3> tips{{.11f,.3f,-.035f},{.11f,.3f,.035f}};
        const auto start=std::chrono::steady_clock::now();
        const auto fine=prepareVeinNearBladeTips(base.positions,base.tets,base.positions,base.particleMasses,
            tips,kScissorTipPreparationRadius);
        const double prepareMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        const auto wide=prepareVeinNearBlades(base.positions,base.tets,base.positions,base.particleMasses,{.11f,.3f,0},.3f);
        check(fine.positions.size()>base.positions.size(),"Blade-tip preparation did not refine tissue");
        check(fine.positions.size()<wide.positions.size(),"Separate tip regions did not reduce the prepared region");
        auto stretched=fine.positions;for(auto &p:stretched)p*=1.2f;
        const auto repeated=prepareVeinNearBladeTips(fine.positions,fine.tets,stretched,fine.particleMasses,
            {{.132f,.36f,-.042f},{.132f,.36f,.042f}},kScissorTipPreparationRadius*.5f);
        check(repeated.positions.size()==fine.positions.size(),"Stretching a prepared region caused repeated division");
        std::cout<<"Tip preparation "<<base.tets.size()/4<<" -> "<<fine.tets.size()/4
            <<" tets, broad region "<<wide.tets.size()/4<<", preparation_ms="<<prepareMs<<"\n";

        engine::Runtime runtime;engine::RuntimeConfig config;
        config.gpuDeviceDesc.enableValidation=false;
        config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=4;
        config.physicsDesc.softInternalIterations=6;config.physicsDesc.enableBlockingReadback=true;
        config.physicsDesc.reserveSoftTopologyGrowth=true;
        config.physicsDesc.toolSurfaceCandidatePadding=.1f;
        check(runtime.initialize(config),"Preparation test runtime failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
        const auto reference=physics::makeTetElasticReference(base.positions,base.tets);
        std::array<common::EntityId,4> bodies;
        for(unsigned variant=0;variant<4;++variant)
        {
            const auto &mesh=(variant%2) ? fine:base;
            const Diligent::float3 offset{4.f*variant,0,0};
            bodies[variant]=world.createEntity();engine::TransformComponent transform;
            transform.worldTransform.position=offset;world.setTransform(bodies[variant],transform);
            world.setMeshRenderer(bodies[variant],{runtime.getResources().registerMesh(mesh.surface),
                runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::TetMesh;
            body.source.tetMesh.objectSpaceRestPositions=mesh.positions;body.source.tetMesh.tetVertexIndices=mesh.tets;
            body.source.tetMesh.particleMasses=mesh.particleMasses;body.source.tetMesh.elasticReference=reference;
            for(unsigned i=0;i<mesh.positions.size();++i)if(mesh.positions[i].y<1e-6f)body.source.tetMesh.staticParticleIndices.push_back(i);
            body.particleRadius=.01f;body.selfCollisionEnabled=false;body.collisionLayer=1;body.collisionMask=8;
            body.edgeCompliance=variant<2 ? .005f:1e6f;body.volumeCompliance=variant<2 ? .001f:1e6f;
            body.material.contact.damping=2;
            check(world.setSoftBody(bodies[variant],body),"Prepared fixture authoring failed");
        }
        physics.ensureDerivedStateUpToDate();
        const auto energy=[&](unsigned variant)
        {
            const auto &b=*physics.tryGetSoftBody(bodies[variant]);double edgeEnergy=0,bulkEnergy=0;
            for(unsigned i=0;i<b.edgeCount;++i)
            {
                const auto &edge=physics.softEdges()[b.edgeOffset+i];
                edgeEnergy+=double(edge.restLength)*edge.restLength/edge.compliance;
            }
            for(unsigned i=0;i<b.tetCount;++i)
            {
                const auto &tet=physics.softTets()[b.tetOffset+i];
                bulkEnergy+=double(tet.restVolume)*tet.restVolume/tet.compliance;
            }
            return std::array<double,2>{edgeEnergy,bulkEnergy};
        };
        const auto oldEnergy=energy(0),newEnergy=energy(1);
        for(unsigned i=0;i<2;++i)
            check(std::abs(newEnergy[i]/oldEnergy[i]-1)<1e-4,"Subdivision changed uniform-dilation material stiffness");
        auto updated=*world.tryGetSoftBody(bodies[1]);updated.edgeCompliance*=2;updated.volumeCompliance*=2;
        check(world.setSoftBody(bodies[1],updated),"Material runtime update failed");
        const auto changed=energy(1);
        for(unsigned i=0;i<2;++i)check(std::abs(changed[i]/newEnergy[i]-.5)<1e-4,"Runtime material update lost element weights");
        updated.edgeCompliance*=.5f;updated.volumeCompliance*=.5f;world.setSoftBody(bodies[1],updated);
        const auto initial=physics.particles().positionsInvMass;
        const auto step=[&](unsigned n)
        {
            common::FrameContext frame;frame.frameIndex=n;frame.deltaSeconds=1.f/60;frame.timeSeconds=n/60.;
            runtime.prepare();check(runtime.uploadWorld(),"Prepared tissue upload failed");
            if(n==0)
            {
                check(runtime.getPhysicsSolver()->readbackParticleStateBlocking(physics),"Initial prepared GPU readback failed");
                for(unsigned i=0;i<initial.size();++i)
                {
                    const auto d=physics.particles().positionsInvMass[i]-initial[i];
                    check(d.x*d.x+d.y*d.y+d.z*d.z<1e-10,"Initial prepared upload moved a tissue point");
                    check(std::abs(d.w)<1e-5f,"Prepared upload lost inverse mass");
                }
            }
            check(runtime.stepPhysics(frame),"Prepared tissue simulation failed");runtime.endFrame(frame);
        };
        for(unsigned n=0;n<8;++n)step(n);
        for(unsigned variant=0;variant<4;++variant)
        {
            const auto *body=physics.tryGetSoftBody(bodies[variant]);float maximum=0;
            for(unsigned j=0;j<body->particleCount;++j)
            {
                const auto i=body->particleOffset+j;
                const auto d=physics.particles().positionsInvMass[i]-initial[i];
                maximum=std::max(maximum,std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z));
            }
            std::cout<<"No contact variant="<<variant<<" maximum_movement="<<maximum<<std::endl;
            check(maximum<3e-5f,"Preparation deformed tissue before the tool touched it");
        }
        for(unsigned variant=0;variant<4;++variant)
        {
            // Give each represented volume the same initial velocity. Both
            // meshes receive the same impulse per mass, including added points.
            const auto *body=physics.tryGetSoftBody(bodies[variant]);
            for(unsigned i=0;i<body->particleCount;++i)
            {
                const auto id=body->particleOffset+i;const auto p=physics.particles().positionsInvMass[id];
                check(physics.syncParticleStateFromSimulation(id,p,p,{0,p.w>0 ? -.3f:0.f,0,0}),"Load initialization failed");
            }
        }
        physics.finalizeParticleWriteback();
        // Simulation readback deliberately does not request a host-to-GPU
        // upload. Apply this test's external impulse to the live GPU velocity
        // buffer explicitly instead of mistaking a CPU-only write for a load.
        gpu::GpuComputeBackendContext backend;
        check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No impulse test backend");
        const auto &velocities=physics.particles().velocities;
        backend.computeContext->UpdateBuffer(runtime.getPhysicsSolver()->gpuSceneView().soft.particles.velocitiesBuffer,
            0,velocities.size()*sizeof(Diligent::float4),velocities.data(),Diligent::RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
        for(unsigned n=8;n<24;++n)step(n);
        for(unsigned pair=0;pair<2;++pair)
        {
            double difference=0,movement=0;unsigned count=0;
            const auto *coarse=physics.tryGetSoftBody(bodies[pair*2]),*refined=physics.tryGetSoftBody(bodies[pair*2+1]);
            for(unsigned i=0;i<base.positions.size();++i)
            {
                if(base.positions[i].y<.299f || std::abs(base.positions[i].x-.11f)>.4f)continue;
                const auto a=physics.particles().positionsInvMass[coarse->particleOffset+i];
                const auto b=physics.particles().positionsInvMass[refined->particleOffset+i];
                difference+=std::abs(a.y-b.y);movement+=std::abs(a.y-base.positions[i].y);++count;
            }
            difference/=count;movement/=count;
            std::cout<<"Impulse response pair="<<pair<<" mean_displacement="<<movement<<" subdivision_difference="<<difference<<"\n";
            check(movement>.001,"Tissue did not respond to a physical impulse");
            check(difference<.005+movement*.2,"Subdivision substantially changed the tissue's elastic response");
        }
        runtime.shutdown();return 0;
    }
    catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
