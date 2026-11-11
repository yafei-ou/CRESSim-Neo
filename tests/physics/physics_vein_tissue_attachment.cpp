#include "../../examples/helpers/vein_tissue_attachment.h"
#include "../../examples/helpers/vein_scissors_geometry.h"
#include "../../examples/helpers/psm_surface_guard.h"
#include "../../examples/helpers/blood_settings.h"
#include "physics/tet_elasticity.h"
#include <iostream>

using namespace cressim::neo;
namespace
{
void check(bool ok,const char *message) {if(!ok)throw std::runtime_error(message);}
constexpr unsigned supportAxial=examples::helpers::kVeinSupportAxialSegments;
constexpr unsigned axial=supportAxial*examples::helpers::kVeinAxialResolutionMultiplier,radial=12,layers=2;
constexpr float radius=.27f,inner=.85f*radius;
constexpr Diligent::float3 center{0,3.65f,0};
unsigned index(unsigned a,unsigned layer,unsigned r) {return (a*3+layer)*radial+r;}
examples::helpers::VeinIncisionGeometry makeTube(unsigned segments=axial)
{
    examples::helpers::VeinIncisionGeometry mesh;
    for(unsigned a=0;a<=segments;++a)for(unsigned layer=0;layer<=layers;++layer)for(unsigned r=0;r<radial;++r) {
        const float angle=6.28318530718f*r/radial,rr=inner+(radius-inner)*layer/layers;
        mesh.positions.push_back({-3.f+6.f*a/segments,rr*std::cos(angle),rr*std::sin(angle)});
    }
    auto tet=[&](unsigned a,unsigned b,unsigned c,unsigned d) {
        const auto &p=mesh.positions;
        if(Diligent::dot(Diligent::cross(p[b]-p[a],p[c]-p[a]),p[d]-p[a])<0)std::swap(b,c);
        mesh.tets.insert(mesh.tets.end(),{a,b,c,d});
    };
    double volume=0;
    for(unsigned a=0;a<segments;++a)for(unsigned layer=0;layer<layers;++layer)for(unsigned r=0;r<radial;++r) {
        const auto n=(r+1)%radial;
        const auto v=index(a,layer,r),x=index(a+1,layer,r),y=index(a,layer,n),xy=index(a+1,layer,n);
        const auto z=index(a,layer+1,r),xz=index(a+1,layer+1,r),yz=index(a,layer+1,n),xyz=index(a+1,layer+1,n);
        tet(v,x,xy,xyz);tet(v,xy,y,xyz);tet(v,y,yz,xyz);
        tet(v,yz,z,xyz);tet(v,z,xz,xyz);tet(v,xz,x,xyz);
    }
    for(unsigned t=0;t<mesh.tets.size();t+=4) {
        const auto &p=mesh.positions;const auto a=p[mesh.tets[t]];
        volume+=Diligent::dot(Diligent::cross(p[mesh.tets[t+1]]-a,p[mesh.tets[t+2]]-a),p[mesh.tets[t+3]]-a)/6;
    }
    examples::helpers::lumpVeinPointMasses(mesh,volume*examples::helpers::kBloodReferenceDensity);
    examples::helpers::buildPreparedVeinSurface(mesh);
    return mesh;
}
}
int main(int argc,char **argv)
{
    try {
        using namespace examples::helpers;
        engine::RuntimeConfig config;config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=4;
        config.physicsDesc.softInternalIterations=6;config.physicsDesc.softContactIterations=2;
        config.physicsDesc.defaultIterations=6;config.physicsDesc.enableBlockingReadback=true;
        config.physicsDesc.toolSurfaceCandidatePadding=.9f;
        config.physicsDesc.experimentalCudaBackend=argc>1 && std::string(argv[1])=="--experimental-cuda";
        engine::Runtime runtime;check(runtime.initialize(config),"Runtime failed");
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();auto &resources=runtime.getResources();
        const auto groove=makeVeinGroove(6,radius,supportAxial,radial,center);
        const auto mesh=makeTube();
        const auto coarse=makeTube(supportAxial);
        const auto reference=physics::makeTetElasticReference(coarse.positions,coarse.tets);
        double referenceMass=0;for(auto m:coarse.particleMasses)referenceMass+=m;
        double fineMass=0;for(auto m:mesh.particleMasses)fineMass+=m;
        check(std::abs(fineMass/referenceMass-1)<1e-4,"Finer tube changed total material mass");
        std::array<common::EntityId,3> tissues,veins,tools;
        std::array<Diligent::float3,3> positions,spawn;
        for(unsigned scenario=0;scenario<3;++scenario) {
            const Diligent::float3 offset{20.f*scenario,0,0};
            engine::TransformComponent transform;transform.worldTransform.position=offset;
            tissues[scenario]=world.createEntity();world.setTransform(tissues[scenario],transform);
            world.setMeshRenderer(tissues[scenario],{resources.registerMesh(groove.cloth.mesh),resources.registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent cloth;cloth.source.kind=physics::SoftBodySourceKind::ClothMesh;
            cloth.source.clothMesh=groove.cloth.source;cloth.source.clothMesh.bendCompliance=kTissueBendCompliance;
            cloth.edgeCompliance=kVeinBackgroundStretchCompliance;cloth.particleRadius=.1f;
            cloth.particleMass=kBloodReferenceDensity*.08f*groove.cloth.area/groove.cloth.source.objectSpaceRestPositions.size();
            cloth.material.contact.damping=2;cloth.collisionLayer=4;cloth.collisionMask=10;
            check(world.setSoftBody(tissues[scenario],cloth),"Cloth authoring failed");
            const auto support=world.createEntity();world.setTransform(support,transform);
            engine::RigidBodyComponent rigid;rigid.bodyType=physics::RigidBodyType::Static;rigid.inverseMass=0;
            world.setRigidBody(support,rigid);
            for(unsigned i=0;i<groove.cloth.source.objectSpaceRestPositions.size();++i) {
                const bool edge=std::find(groove.cloth.attachmentIndices.begin(),groove.cloth.attachmentIndices.end(),i)!=groove.cloth.attachmentIndices.end();
                physics::AuthoredRigidParticleAttachmentConstraintState a;
                a.particle={tissues[scenario],physics::AuthoredParticleReferenceType::SoftBodyParticle,i};
                a.rigidBodyEntityId=support;a.localAnchor=groove.cloth.source.objectSpaceRestPositions[i];
                a.compliance=edge ? kTissueEdgeAttachmentCompliance:kVeinBackgroundInteriorAttachmentCompliance;
                check(world.upsertRigidParticleAttachmentConstraint(a),"Cloth backing failed");
            }
            veins[scenario]=world.createEntity();transform.worldTransform.position=offset+center;
            world.setTransform(veins[scenario],transform);
            world.setMeshRenderer(veins[scenario],{resources.registerMesh(mesh.surface),resources.registerMaterial(graphics::MaterialResourceDesc{}),true});
            engine::SoftBodyComponent vein;vein.source.kind=physics::SoftBodySourceKind::TetMesh;
            vein.source.tetMesh.objectSpaceRestPositions=mesh.positions;vein.source.tetMesh.tetVertexIndices=mesh.tets;
            vein.source.tetMesh.particleMasses=mesh.particleMasses;
            vein.source.tetMesh.elasticReference=reference;
            double mass=0;for(auto m:mesh.particleMasses)mass+=m;
            vein.particleMass=mass/mesh.positions.size();vein.particleRadius=.06f;
            const float massScale=.02f/(referenceMass/coarse.positions.size());
            vein.edgeCompliance=.0006f*massScale*kVeinWallStretchComplianceScale*(radius/.5f)*(radius/.5f);
            vein.volumeCompliance=0;
            vein.material.contact.damping=kVeinWallVelocityDamping;vein.collisionLayer=1;vein.collisionMask=8;
            check(world.setSoftBody(veins[scenario],vein),"Vein authoring failed");
            attachVeinToTissue(world,veins[scenario],tissues[scenario],groove,layers,radial);
            tools[scenario]=world.createEntity();
            positions[scenario]=offset+center+(scenario==0 ? Diligent::float3{0,0,-radius-.13f}:
                Diligent::float3{0,scenario==1 ? radius+.17f:-radius-.17f,.8f*radius});
            spawn[scenario]=positions[scenario];transform.worldTransform.position=positions[scenario];
            world.setTransform(tools[scenario],transform);rigid.bodyType=physics::RigidBodyType::Kinematic;
            rigid.kinematicTargetEnabled=true;rigid.kinematicTargetPosition=positions[scenario];world.setRigidBody(tools[scenario],rigid);
            engine::ColliderComponent collider;collider.shapeType=scenario==0 ? physics::ColliderShapeType::Sphere:physics::ColliderShapeType::Capsule;
            collider.shapeParams=scenario==0 ? Diligent::float4{.10f,0,0,0}:Diligent::float4{.14f,.18f,0,0};
            collider.localRotation=Diligent::QuaternionF::RotationFromAxisAngle({0,0,1},1.57079632679f);
            collider.softSurfaceCollision=true;collider.collisionLayer=8;collider.collisionMask=1;
            // The tool cannot touch cloth in this fixture. Any cloth movement
            // must come through the actual rear-strip attachments.
            world.addCollider(tools[scenario],collider);
        }
        physics.ensureDerivedStateUpToDate();
        for(const auto &edge:physics.distanceConstraints())
            if(edge.restLength<=1e-8f && edge.oneWay==0u) {
                const auto a=physics.particles().positionsInvMass[edge.particleA],b=physics.particles().positionsInvMass[edge.particleB];
                check(Diligent::length(Diligent::float3{a.x-b.x,a.y-b.y,a.z-b.z})<1e-5f,
                    "Finer tube attachments connected the wrong axial rings");
            }
        for(auto id:veins) {
            const auto *body=physics.tryGetSoftBody(id);double energy=0;
            for(unsigned i=body->edgeOffset;i<body->edgeOffset+body->edgeCount;++i) {
                const auto &edge=physics.distanceConstraints()[i];energy+=double(edge.restLength)*edge.restLength/edge.compliance;
            }
            const double expected=reference.edgeLengthSquaredPerVolume*(referenceMass/kBloodReferenceDensity)/body->edgeCompliance;
            check(std::abs(energy/expected-1)<1e-4,"Finer tube changed uniform-strain stiffness");
        }
        check(physics.particleDistanceConstraintSnapshot().size()==3*(groove.attachments.size()+groove.rearClearances.size()),"Attachment strip is incomplete");
        for(const auto &a:physics.particleDistanceConstraintSnapshot())check(!a.oneWay,"Vein still cannot move its tissue");
        examples::psm::SurfaceGuard guards[3]{
            examples::psm::SurfaceGuard{kTissueMaxIndentation,kTissueToolContactAllowance,kTubeMaxStretchRatio,kTubeToolContactAllowance,supportAxial},
            examples::psm::SurfaceGuard{kTissueMaxIndentation,kTissueToolContactAllowance,kTubeMaxStretchRatio,kTubeToolContactAllowance,supportAxial},
            examples::psm::SurfaceGuard{kTissueMaxIndentation,kTissueToolContactAllowance,kTubeMaxStretchRatio,kTubeToolContactAllowance,supportAxial}};
        const auto shaders=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path()/"assets/shaders";
        gpu::GpuComputeBackendContext backend;gpu::GpuGraphicsBackendContext graphics;
        check(runtime.getGpuDevice()->tryGetPhysicsBackendContext(backend),"No compute context");
        check(runtime.getGpuDevice()->tryGetGraphicsBackendContext(graphics),"No graphics context");
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        // Hold contact for four seconds so the finer wall can transmit the
        // up/down load into the supported rear strip before measuring it.
        for(unsigned n=0;n<240;++n) {
            std::array<Diligent::float3,3> next;
            for(unsigned i=0;i<3;++i) {
                const auto direction=i==0 ? Diligent::float3{0,0,1}:Diligent::float3{0,i==1 ? -1.f:1.f,0};
                const float target=i==0 ? .12f:.55f;
                const float travel=Diligent::dot(positions[i]-spawn[i],direction);
                next[i]=positions[i]+direction*std::clamp(target-travel,0.f,.004f);
                const Diligent::float3 half=i==0 ? Diligent::float3{}:Diligent::float3{.18f,0,0};
                const float r=i==0 ? .10f:.14f;
                examples::psm::ToolProposal proposal{{positions[i]-half,r},{positions[i]+half,0},{next[i]-half,r},{next[i]+half,0},{8,1,0,0}};
                guards[i].submit(runtime,{proposal},shaders);
            }
            graphics.graphicsContext->Flush();backend.computeContext->WaitForIdle();
            for(unsigned i=0;i<3;++i) {
                float fraction;check(guards[i].poll(fraction),"No contact answer");positions[i]+=(next[i]-positions[i])*fraction;
                auto rigid=*world.tryGetRigidBody(tools[i]);rigid.kinematicTargetPosition=positions[i];world.setRigidBody(tools[i],rigid);
            }
            frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Contact step failed");runtime.endFrame(frame);
        }
        const auto &p=physics.particles().positionsInvMass;
        auto point=[&](unsigned i){const auto v=p[i];return Diligent::float3{v.x,v.y,v.z};};
        bool frontGood=true,couplingGood=true,perimeterGood=true,positive=true;
        for(unsigned i=0;i<3;++i) {
            const auto *vein=physics.tryGetSoftBody(veins[i]),*cloth=physics.tryGetSoftBody(tissues[i]);
            Diligent::float3 tubeRear{},tissueRear{};float gap=0;
            for(const auto &a:groove.attachments)if(a.y==supportAxial/2) {
                const auto v=point(vein->particleOffset+index(a.y*(axial/supportAxial),layers,a.z));
                const auto c=point(cloth->particleOffset+a.x);
                // Keep the original central rear-strip measurement even as
                // the outer groove corners gain contact-following attachments.
                if(a.z>=2 && a.z<=4){tubeRear+=v/3.f;tissueRear+=c/3.f;}
                gap=std::max(gap,Diligent::length(v-c));
            }
            Diligent::float3 rest{};
            for(const auto &a:groove.attachments)if(a.y==supportAxial/2 && a.z>=2 && a.z<=4)rest+=groove.cloth.source.objectSpaceRestPositions[a.x]/3.f;
            rest.x+=20.f*i;tubeRear-=rest;tissueRear-=rest;
            float perimeter=0;
            for(auto v:groove.cloth.attachmentIndices)perimeter=std::max(perimeter,
                Diligent::length(point(cloth->particleOffset+v)-(groove.cloth.source.objectSpaceRestPositions[v]+Diligent::float3{20.f*i,0,0})));
            const auto front=point(vein->particleOffset+index(axial/2,layers,9));
            const float frontDent=front.z+radius;
            std::cout<<"case="<<i<<" tool="<<Diligent::length(positions[i]-spawn[i])<<" front dent="<<frontDent<<" rear tube="<<tubeRear.y<<","<<tubeRear.z
                <<" rear tissue="<<tissueRear.y<<","<<tissueRear.z<<" gap="<<gap<<" perimeter="<<perimeter<<'\n';
            perimeterGood=perimeterGood && perimeter<.01f;
            if(i==0) {
                frontGood=frontDent>.015f && std::abs(tissueRear.z)<.15f*frontDent+.001f;
            } else {
                const float sign=i==1 ? -1.f:1.f;
                couplingGood=couplingGood && sign*tubeRear.y>.02f && sign*tissueRear.y>.015f &&
                    gap<.01f && sign*tissueRear.y>.90f*sign*tubeRear.y;
            }
            for(unsigned t=vein->tetOffset;t<vein->tetOffset+vein->tetCount;++t) {
                const auto ids=physics.volumeConstraints()[t].particleIndices;const auto a=point(ids.x);
                positive=positive && Diligent::dot(Diligent::cross(point(ids.y)-a,point(ids.z)-a),point(ids.w)-a)>0;
            }
        }
        check(frontGood,"Front push did not stay a local indentation");
        check(couplingGood,"Up/down pushes did not carry the attached tissue closely with the vein");
        check(perimeterGood,"Coupling moved the outer tissue boundary");
        check(positive,"Coupling inverted a vein element");
        return 0;
    } catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}
}
