#include "../../examples/helpers/surgical_cloth_response.h"
#include "../../examples/helpers/surgical_reference_geometry.h"
#include "../../examples/helpers/vein_groove_geometry.h"
#include "../../examples/helpers/psm_surface_guard.h"
#include <iostream>

using namespace cressim::neo;
namespace {
void check(bool ok,const char *message) {if(!ok)throw std::runtime_error(message);}
Diligent::float3 closestPoint(Diligent::float3 p,Diligent::float3 a,Diligent::float3 b,Diligent::float3 c,Diligent::float3 &weights)
{
    const Diligent::float3 vertices[]{a,b,c};
    Diligent::float3 result=a;weights={1,0,0};float best=Diligent::dot(p-a,p-a);
    for(unsigned i=0;i<3;++i) {
        const unsigned j=(i+1)%3;const auto edge=vertices[j]-vertices[i];
        const float t=std::clamp(Diligent::dot(p-vertices[i],edge)/std::max(Diligent::dot(edge,edge),1e-12f),0.f,1.f);
        const auto q=vertices[i]+edge*t;const float d=Diligent::dot(p-q,p-q);
        if(d<best){result=q;best=d;weights={0,0,0};weights[i]=1-t;weights[j]=t;}
    }
    const auto u=b-a,v=c-a,r=p-a;
    const float uu=Diligent::dot(u,u),vv=Diligent::dot(v,v),uv=Diligent::dot(u,v),ur=Diligent::dot(u,r),vr=Diligent::dot(v,r);
    const float denominator=uu*vv-uv*uv;
    if(denominator>1e-12f) {
        const float y=(vv*ur-uv*vr)/denominator,z=(uu*vr-uv*ur)/denominator;
        if(y>=0 && z>=0 && y+z<=1){weights={1-y-z,y,z};result=a+u*y+v*z;}
    }
    return result;
}
}
int main(int argc,char **argv)
{
    try {
        engine::Runtime runtime;engine::RuntimeConfig config;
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
        Diligent::float3 toolPositions[2];
        for(unsigned variant=0;variant<2;++variant) {
            const Diligent::float3 offset{30.f*variant,0,0};
            sheets[variant]=world.createEntity();engine::TransformComponent transform;
            transform.worldTransform.position=offset;world.setTransform(sheets[variant],transform);
            world.setMeshRenderer(sheets[variant],{runtime.getResources().registerMesh(geometry.mesh),runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::ClothMesh;
            body.source.clothMesh=geometry.source;
            body.source.clothMesh.bendCompliance=examples::helpers::kTissueBendCompliance;
            body.edgeCompliance=examples::helpers::kTissueStretchCompliance;
            body.particleMass=55*.08f*geometry.area/geometry.source.objectSpaceRestPositions.size();
            body.material.contact.damping=2;body.particleRadius=.1f;body.selfCollisionEnabled=false;
            body.collisionLayer=4;body.collisionMask=8;
            check(world.setSoftBody(sheets[variant],body),"Cloth authoring failed");
            const auto support=world.createEntity();world.setTransform(support,transform);
            engine::RigidBodyComponent rigid;rigid.bodyType=physics::RigidBodyType::Static;rigid.inverseMass=0;
            world.setRigidBody(support,rigid);
            for(unsigned index=0;index<geometry.source.objectSpaceRestPositions.size();++index) {
                const bool perimeter=std::find(geometry.attachmentIndices.begin(),geometry.attachmentIndices.end(),index)!=geometry.attachmentIndices.end();
                physics::AuthoredRigidParticleAttachmentConstraintState attachment;
                attachment.particle={sheets[variant],physics::AuthoredParticleReferenceType::SoftBodyParticle,index};
                attachment.rigidBodyEntityId=support;attachment.localAnchor=geometry.source.objectSpaceRestPositions[index];
                attachment.compliance=perimeter ? examples::helpers::kTissueEdgeAttachmentCompliance :
                    variant ? examples::helpers::kTissueInteriorAttachmentCompliance : .0005f;
                check(world.upsertRigidParticleAttachmentConstraint(attachment),"Attachment failed");
            }
            tools[variant]=world.createEntity();toolPositions[variant]=offset+point+normal*.22f;
            transform.worldTransform.position=toolPositions[variant];world.setTransform(tools[variant],transform);
            rigid.bodyType=physics::RigidBodyType::Kinematic;rigid.kinematicTargetEnabled=true;
            rigid.kinematicTargetPosition=toolPositions[variant];world.setRigidBody(tools[variant],rigid);
            engine::ColliderComponent collider;collider.shapeType=physics::ColliderShapeType::Sphere;
            collider.shapeParams={.16f,0,0,0};collider.softSurfaceCollision=true;collider.collisionLayer=8;collider.collisionMask=4;
            world.addCollider(tools[variant],collider);
        }
        float halfway[2]{},depth[2]{},early[2]{},contactDisplacement=0;
        {
            examples::psm::SurfaceGuard guards[2]{examples::psm::SurfaceGuard{},
                examples::psm::SurfaceGuard{examples::helpers::kTissueMaxIndentation,examples::helpers::kTissueToolContactAllowance}};
            const auto shaders=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()/"assets/shaders";
            gpu::GpuComputeBackendContext backend;check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No backend");
            common::FrameContext frame;frame.deltaSeconds=1.f/60;
            for(unsigned n=0;n<480;++n) {
                for(unsigned variant=0;variant<2;++variant) {
                    const auto from=toolPositions[variant],to=from-normal*.013f;
                    examples::psm::ToolProposal proposal{{from,.16f},{from,0},{to,.16f},{to,0},{8,4,0,0}};
                    guards[variant].submit(runtime,{proposal},shaders);
                }
                // Tests alone wait for deterministic measurements. The viewer
                // uses the same guard without blocking the CPU.
                backend.computeContext->WaitForIdle();
                for(unsigned variant=0;variant<2;++variant) {
                    float fraction;check(guards[variant].poll(fraction),"No movement answer");
                    toolPositions[variant]-=normal*(.013f*fraction);
                    auto rigid=*world.tryGetRigidBody(tools[variant]);rigid.kinematicTargetPosition=toolPositions[variant];world.setRigidBody(tools[variant],rigid);
                    depth[variant]=Diligent::dot(point+Diligent::float3{30.f*variant,0,0}-toolPositions[variant],normal)+.16f;
                    if(n==359)halfway[variant]=depth[variant];
                    if(n==119)early[variant]=depth[variant];
                }
                frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Push simulation failed");runtime.endFrame(frame);
            }
            const auto *cloth=physics.tryGetSoftBody(sheets[1]);float maxDisplacement=0;
            for(unsigned i=0;i<cloth->particleCount;++i) {
                const auto p=physics.particles().positionsInvMass[cloth->particleOffset+i];
                const auto rest=geometry.source.objectSpaceRestPositions[i]+Diligent::float3{30,0,0};
                maxDisplacement=std::max(maxDisplacement,Diligent::length(Diligent::float3{p.x,p.y,p.z}-rest));
            }
            std::cout<<"Maximum cloth point displacement="<<maxDisplacement<<"\n";
            for(const auto &tri:geometry.source.triangles) {
                const auto read=[&](unsigned index){const auto p=physics.particles().positionsInvMass[cloth->particleOffset+index];return Diligent::float3{p.x,p.y,p.z};};
                Diligent::float3 weights;
                const auto surface=closestPoint(toolPositions[1],read(tri.x),read(tri.y),read(tri.z),weights);
                const float distance=Diligent::length(surface-toolPositions[1]);
                if(distance>.1625f || distance<1e-8f)continue;
                const auto rest=geometry.source.objectSpaceRestPositions[tri.x]*weights.x+
                    geometry.source.objectSpaceRestPositions[tri.y]*weights.y+geometry.source.objectSpaceRestPositions[tri.z]*weights.z+Diligent::float3{30,0,0};
                const auto required=surface+(surface-toolPositions[1])*(std::max(.1605f-distance,0.f)/distance);
                contactDisplacement=std::max(contactDisplacement,Diligent::length(required-rest));
            }
            std::cout<<"Maximum supported contact displacement="<<contactDisplacement<<"\n";
            for(unsigned n=0;n<60;++n) {
                const auto from=toolPositions[1],to=from+normal*.013f;
                examples::psm::ToolProposal proposal{{from,.16f},{from,0},{to,.16f},{to,0},{8,4,0,0}};
                guards[1].submit(runtime,{proposal},shaders);backend.computeContext->WaitForIdle();
                float fraction;check(guards[1].poll(fraction),"No retreat answer");
                toolPositions[1]+=normal*(.013f*fraction);
                auto rigid=*world.tryGetRigidBody(tools[1]);rigid.kinematicTargetPosition=toolPositions[1];world.setRigidBody(tools[1],rigid);
                frame.frameIndex++;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Retreat simulation failed");runtime.endFrame(frame);
            }
            const float retreatDepth=Diligent::dot(point+Diligent::float3{30,0,0}-toolPositions[1],normal)+.16f;
            check(retreatDepth<-.05f,"Robot could not retreat from the cloth deformation limit");
        }
        for(unsigned variant=0;variant<2;++variant)
            std::cout<<(variant ? "Deeper":"Previous")<<" push depth="<<depth[variant]<<" after 120 frames="<<early[variant]<<" last 120 frames advance="<<depth[variant]-halfway[variant]<<"\n";
        check(early[1]>early[0]*1.5f,"Cloth did not allow a meaningfully deeper push");
        // Tool travel from the initial touch point is not the same as local
        // indentation on a curved sheet: the closest triangle/weights can change.
        check(depth[1]>.4f && contactDisplacement>.4f && contactDisplacement<examples::helpers::kTissueMaxIndentation+.005f,"Cloth indentation limit was not respected");
        check(depth[1]-halfway[1]<.01f,"Robot did not settle at a stopping limit");
        runtime.shutdown();return 0;
    } catch(const std::exception &e){std::cerr<<e.what()<<"\n";return 1;}
}
