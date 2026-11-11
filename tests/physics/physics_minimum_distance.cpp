#include "engine/runtime.h"
#include <iostream>
#include <stdexcept>

using namespace cressim::neo;
namespace {
void check(bool value,const char *message){if(!value)throw std::runtime_error(message);}
}
int main()
{
    try {
        engine::Runtime runtime;engine::RuntimeConfig config;
        config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=1;
        config.physicsDesc.softInternalIterations=32;config.physicsDesc.enableBlockingReadback=true;
        check(runtime.initialize(config),"Runtime initialization failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
        std::array<std::array<common::EntityId,2>,7> entities;
        const Diligent::float3 direction=Diligent::normalize(Diligent::float3{1,2,-.5f});
        const Diligent::float3 tangent=Diligent::normalize(Diligent::cross(direction,Diligent::float3{0,0,1}));
        for(unsigned c=0;c<7;++c)for(unsigned side=0;side<2;++side) {
            const auto entity=world.createEntity();entities[c][side]=entity;
            engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::MeshfreeParticles;
            body.source.meshfreeParticles.particleRestPositions={{0,0,0}};
            if(c==2 && side==0)body.source.meshfreeParticles.staticParticleIndices={0};
            body.particleMass=c==0 && side==1 ? 3.f:1.f;
            body.collisionMask=0;body.material.contact.damping=0;
            engine::TransformComponent transform;
            transform.worldTransform.position={10.f*c,0,0};
            if((c==1 || c==3 || c==5) && side==1)transform.worldTransform.position+=direction*.4f;
            if(c==6 && side==1)transform.worldTransform.position+=tangent*.3f;
            world.setTransform(entity,transform);check(world.setSoftBody(entity,body),"Point authoring failed");
        }
        for(unsigned c=0;c<7;++c) {
            if(c==5)continue;
            physics::AuthoredParticleDistanceConstraintState response;
            response.particleA={entities[c][0],physics::AuthoredParticleReferenceType::SoftBodyParticle,0};
            response.particleB={entities[c][1],physics::AuthoredParticleReferenceType::SoftBodyParticle,0};
            response.minimumDistance=c!=3;response.restLength=.2f;response.separationDirection=direction;
            response.normalSeparation=c==6;
            response.compliance=c==4 ? .02f:0.f;
            world.upsertParticleDistanceConstraint(response);
        }
        physics.ensureDerivedStateUpToDate();
        std::array<std::array<unsigned,2>,7> index;
        for(unsigned c=0;c<7;++c)for(unsigned side=0;side<2;++side) {
            const unsigned id=index[c][side]=physics.tryGetSoftBody(entities[c][side])->particleOffset;
            auto p=physics.particles().positionsInvMass[id];
            const auto v=(c==1 || c==5) ? direction*(side ? .1f:-.1f):Diligent::float3{};
            check(physics.syncParticleStateFromSimulation(id,p,{p.x,p.y,p.z,0},{v.x,v.y,v.z,0}),"State setup failed");
        }
        physics.finalizeParticleWriteback();
        auto point=[&](unsigned c,unsigned side) {
            const auto p=physics.particles().positionsInvMass[index[c][side]];return Diligent::float3{p.x,p.y,p.z};
        };
        auto gap=[&](unsigned c){return Diligent::length(point(c,1)-point(c,0));};
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        for(unsigned n=0;n<10;++n) {
            frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld() && runtime.stepPhysics(frame),"Physics step failed");runtime.endFrame(frame);
            if(n==0) {
                std::cout<<"Initial gaps: "<<gap(0)<<", "<<gap(1)<<", "<<gap(2)<<", "<<gap(3)<<", "<<gap(4)<<'\n';
                check(gap(0)>.195f,"Coincident cut copies did not separate");
                check(Diligent::dot(point(0,1)-point(0,0),direction)>.195f,"Separation used the wrong blade-plane direction");
                check(Diligent::length(point(0,0)+point(0,1)*3.f)<1e-5f,"Separation failed to conserve the mass-weighted center");
                check(Diligent::length(point(2,0)-Diligent::float3{20,0,0})<1e-6f && gap(2)>.195f,"Separation moved a fixed point or failed to yield");
                check(gap(3)<.205f,"Ordinary distance constraints no longer pull together");
                check(gap(4)>.001f && gap(4)<.15f,"Wound compliance does not permit compression");
                const auto normalGap=point(6,1)-point(6,0);
                check(Diligent::dot(normalGap,direction)>.195f,"Sliding satisfied a cut's normal-opening requirement");
                check(std::abs(Diligent::dot(normalGap,tangent)-.3f)<1e-4f,"Normal opening resisted tangential movement");
            }
            for(unsigned side=0;side<2;++side)
                check(Diligent::length(point(1,side)-point(5,side)+Diligent::float3{40,0,0})<1e-4f,
                    "An open wound pulled its separated sides back together");
        }
        std::cout<<"Minimum-distance coincidence, compliance, fixed-point and free separation checks passed\n";
        return 0;
    }catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
