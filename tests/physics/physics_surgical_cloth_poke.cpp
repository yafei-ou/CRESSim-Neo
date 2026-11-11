#include "../../examples/helpers/surgical_cloth_response.h"
#include "../../examples/helpers/surgical_reference_geometry.h"
#include "../../examples/helpers/vein_groove_geometry.h"
#include "engine/runtime.h"
#include <iostream>
#include <cmath>
#include <chrono>

using namespace cressim::neo;
namespace {
void check(bool ok,const char *message) {if(!ok)throw std::runtime_error(message);}
}
int main(int argc,char **argv)
{
    try {
        engine::Runtime runtime;engine::RuntimeConfig config;
        const bool cached=argc>2 && std::string(argv[2])=="--cached";
        if(cached)config.physicsDesc.toolSurfaceCandidatePadding=.9f;
        config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=4;
        config.physicsDesc.softInternalIterations=6;config.physicsDesc.softContactIterations=2;
        config.physicsDesc.enableBlockingReadback=true;
        check(runtime.initialize(config),"Runtime failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
        const bool groove=argc>1 && std::string(argv[1])=="--groove";
        const bool background=argc>1 && std::string(argv[1])=="--background";
        const auto geometry=groove ? examples::helpers::makeVeinGroove(6,.3f,16,12,{0,3.65f,0}).cloth :
            examples::helpers::makeSurgicalReferenceCloth(!background,1);
        const unsigned center=groove ? 8*19+9 : background ? 4*9+4 : 5*13+6;
        const auto point=geometry.source.objectSpaceRestPositions[center];
        const auto normal=geometry.mesh.vertices[center].normal;
        common::EntityId sheets[2],tools[2];
        for(unsigned variant=0;variant<2;++variant) {
            const Diligent::float3 offset{30.f*variant,0,0};
            sheets[variant]=world.createEntity();engine::TransformComponent transform;
            transform.worldTransform.position=offset;world.setTransform(sheets[variant],transform);
            world.setMeshRenderer(sheets[variant],{runtime.getResources().registerMesh(geometry.mesh),runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::ClothMesh;
            body.source.clothMesh=geometry.source;
            body.source.clothMesh.bendCompliance=variant ? examples::helpers::kTissueBendCompliance:2e-6f;
            body.edgeCompliance=variant ? examples::helpers::kTissueStretchCompliance:2e-7f;
            body.particleMass=55*.08f*geometry.area/geometry.source.objectSpaceRestPositions.size();
            body.material.contact.damping=2;body.particleRadius=.1f;body.selfCollisionEnabled=false;
            body.collisionLayer=4;body.collisionMask=8;
            check(world.setSoftBody(sheets[variant],body),"Cloth authoring failed");
            const auto support=world.createEntity();world.setTransform(support,transform);
            engine::RigidBodyComponent rigid;rigid.bodyType=physics::RigidBodyType::Static;rigid.inverseMass=0;
            world.setRigidBody(support,rigid);
            for(unsigned index=0;index<geometry.source.objectSpaceRestPositions.size();++index) {
                const bool perimeter=std::find(geometry.attachmentIndices.begin(),geometry.attachmentIndices.end(),index)!=geometry.attachmentIndices.end();
                if(!perimeter && variant==0)continue;
                physics::AuthoredRigidParticleAttachmentConstraintState attachment;
                attachment.particle={sheets[variant],physics::AuthoredParticleReferenceType::SoftBodyParticle,index};
                attachment.rigidBodyEntityId=support;attachment.localAnchor=geometry.source.objectSpaceRestPositions[index];
                attachment.compliance=perimeter ? examples::helpers::kTissueEdgeAttachmentCompliance:examples::helpers::kTissueInteriorAttachmentCompliance;
                check(world.upsertRigidParticleAttachmentConstraint(attachment),"Attachment failed");
            }
            tools[variant]=world.createEntity();transform.worldTransform.position=offset+point+normal*.22f;
            world.setTransform(tools[variant],transform);rigid.bodyType=physics::RigidBodyType::Kinematic;
            rigid.kinematicTargetEnabled=true;rigid.kinematicTargetPosition=transform.worldTransform.position;world.setRigidBody(tools[variant],rigid);
            engine::ColliderComponent collider;collider.shapeType=physics::ColliderShapeType::Sphere;
            collider.shapeParams={.16f,0,0,0};collider.softSurfaceCollision=true;collider.collisionLayer=8;collider.collisionMask=4;
            world.addCollider(tools[variant],collider);
        }
        physics.ensureDerivedStateUpToDate();const auto initial=physics.particles().positionsInvMass;
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        const auto start=std::chrono::steady_clock::now();
        for(unsigned n=0;n<90;++n) {
            for(unsigned variant=0;variant<2;++variant) {
                auto rigid=*world.tryGetRigidBody(tools[variant]);
                rigid.kinematicTargetPosition=Diligent::float3{30.f*variant,0,0}+point+normal*(.22f-.30f*std::min(n/60.f,1.f));
                world.setRigidBody(tools[variant],rigid);
            }
            frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Poke simulation failed");runtime.endFrame(frame);
        }
        const double milliseconds=std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now()-start).count();
        std::cout<<(cached ? "Cached" : "Uncached")<<" 90-step poke: "<<milliseconds<<" ms\n";
        float nearMean[2]{},farMean[2]{},anchorMax[2]{};
        for(unsigned variant=0;variant<2;++variant) {
            const auto *body=physics.tryGetSoftBody(sheets[variant]);unsigned nearCount=0,farCount=0;
            for(unsigned i=0;i<body->particleCount;++i) {
                const auto delta=physics.particles().positionsInvMass[body->particleOffset+i]-initial[body->particleOffset+i];
                const float movement=std::sqrt(delta.x*delta.x+delta.y*delta.y+delta.z*delta.z);
                check(std::isfinite(movement),"Nonfinite cloth displacement");
                const float distance=Diligent::length(geometry.source.objectSpaceRestPositions[i]-point);
                if(distance<1.2f){nearMean[variant]+=movement;++nearCount;}
                if(distance>3){farMean[variant]+=movement;++farCount;}
                if(std::find(geometry.attachmentIndices.begin(),geometry.attachmentIndices.end(),i)!=geometry.attachmentIndices.end())anchorMax[variant]=std::max(anchorMax[variant],movement);
            }
            nearMean[variant]/=nearCount;farMean[variant]/=farCount;
            std::cout<<(variant ? "Local":"Previous")<<" response: near="<<nearMean[variant]<<" far="<<farMean[variant]<<" anchorMax="<<anchorMax[variant]<<"\n";
        }
        check(nearMean[1]>.05f,"Tissue did not indent");
        check(farMean[1]<nearMean[1]*.3f,"Push still moved the whole sheet");
        check(farMean[1]<farMean[0]*.3f,"Backing did not sufficiently reduce distant movement");
        check(anchorMax[1]<.002f,"Tissue edge drifted");
        runtime.shutdown();return 0;
    } catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
