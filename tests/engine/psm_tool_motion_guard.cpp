#include "../../examples/helpers/psm_scene_tool.h"
#include <iostream>
#include <memory>

using namespace cressim::neo;
namespace {
void check(bool ok,const char *message) { if(!ok) throw std::runtime_error(message); }
float minimumToolZ(const physics::PhysicsWorld &physics)
{
    float minimum=1e9f;
    for(const auto &collider:physics.colliderSnapshot()) {
        const auto *body=physics.tryGetRigidBody(collider.entityId);
        const auto rotation=body->rotation*collider.localRotation;
        const auto center=body->position+body->rotation.RotateVector(collider.localPosition);
        const auto axis=rotation.RotateVector({0,collider.shapeParams.y,0});
        minimum=std::min(minimum,center.z-std::abs(axis.z)-collider.shapeParams.x);
    }
    return minimum;
}
}
int main(int argc,char **argv)
{
    try {
        engine::Runtime runtime;engine::RuntimeConfig config;
        config.physicsDesc.gravity={0,0,0};config.physicsDesc.substeps=2;
        if(argc>1 && std::string(argv[1])=="--cached")
            config.physicsDesc.toolSurfaceCandidatePadding=.9f;
        config.physicsDesc.enableBlockingReadback=true;
        check(runtime.initialize(config),"Runtime failed");
        const auto root=std::filesystem::path(__FILE__).parent_path().parent_path().parent_path();
        auto tool=std::make_unique<examples::psm::SceneTool>(runtime,root/"extern/dvrk_description",1);
        auto &world=runtime.getWorld();auto &physics=world.physicsWorld();physics.ensureDerivedStateUpToDate();
        const float initialMinimum=minimumToolZ(physics),wall=initialMinimum-.08f;
        // Large fixed tissue triangle across the whole robot's proposed path.
        const std::vector<Diligent::float3> vertices{{-100,-100,wall},{100,-100,wall},{0,100,wall}};
        graphics::MeshResourceDesc mesh;
        for(const auto &p:vertices) {graphics::MeshResourceDesc::Vertex v{};v.position=p;v.normal={0,0,1};mesh.vertices.push_back(v);}
        mesh.indices={0,1,2};const auto entity=world.createEntity();
        world.setTransform(entity,engine::TransformComponent{});
        world.setMeshRenderer(entity,{runtime.getResources().registerMesh(mesh),runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}),true});
        engine::SoftBodyComponent body;body.source.kind=physics::SoftBodySourceKind::ClothMesh;
        body.source.clothMesh.objectSpaceRestPositions=vertices;body.source.clothMesh.triangles={{0,1,2}};
        body.source.clothMesh.staticParticleIndices={0,1,2};body.collisionLayer=4;body.collisionMask=8;
        check(world.setSoftBody(entity,body),"Fixed tissue authoring failed");
        common::FrameContext frame;frame.deltaSeconds=1.f/60;
        viewer::ToolMotion motion;motion.z=-1;
        const auto initialTip=tool->pose().position();
        for(unsigned n=0;n<90;++n) {
            tool->updateMotion(runtime,motion,{0,0,0,1},1./60);
            frame.frameIndex=n;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Physics failed");runtime.endFrame(frame);
            check(minimumToolZ(physics)>wall-.0003f,"Commanded robot crossed fixed tissue");
        }
        const auto stoppedTip=tool->pose().position();
        std::cout<<"Tool approach="<<initialMinimum-minimumToolZ(physics)<<", remaining gap="<<minimumToolZ(physics)-wall<<"\n";
        check(initialTip.z-stoppedTip.z>.01,"Tool never advanced");
        check(minimumToolZ(physics)-wall<.005,"Tool stopped too far from tissue");
        for(unsigned n=0;n<4;++n) {
            tool->updateMotion(runtime,{},{0,0,0,1},1./60);
            frame.frameIndex++;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Release physics failed");runtime.endFrame(frame);
            check(examples::psm::length(tool->pose().position()-stoppedTip)<1e-10,"Robot moved after releasing controls");
        }
        // Reverse input must escape the surface instead of becoming stuck there.
        motion.z=1;
        for(unsigned n=0;n<12;++n) {
            tool->updateMotion(runtime,motion,{0,0,0,1},1./60);
            frame.frameIndex++;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Retreat physics failed");runtime.endFrame(frame);
        }
        const auto fastTip=tool->pose().position();
        const double fastTravel=fastTip.z-stoppedTip.z;
        std::cout<<"Normal-speed retreat in 12 frames="<<fastTravel<<"\n";
        check(fastTravel>.08,"Increased translation speed is still capped too low");
        // Cancel the outstanding normal-speed request before measuring precision.
        tool->updateMotion(runtime,{},{0,0,0,1},1./60);
        motion.speedScale=.2f;
        for(unsigned n=0;n<12;++n) {
            tool->updateMotion(runtime,motion,{0,0,0,1},1./60);
            frame.frameIndex++;runtime.prepare();check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Precision physics failed");runtime.endFrame(frame);
        }
        const double preciseTravel=tool->pose().position().z-fastTip.z;
        std::cout<<"Precision retreat in 12 frames="<<preciseTravel<<"\n";
        check(preciseTravel>.01 && preciseTravel<fastTravel*.3,"Precision mode did not remain slower");
        viewer::ToolMotion close;close.jaw=-1;
        unsigned snips=0;
        for(unsigned n=0;n<60;++n) {
            tool->updateMotion(runtime,close,{0,0,0,1},1./60);
            if(const auto cut=tool->consumeCutCommand()) {
                ++snips;
                // Fully open blades straddle the closed-tip control point.
                // Compare against the actual blade capsules, rather than a
                // distance bound that only held for partly closed jaws.
                const auto middle=(cut->bladeEnds[0]+cut->bladeEnds[1]+
                    cut->bladeEnds[2]+cut->bladeEnds[3])*.25;
                check(examples::psm::length(cut->center-middle)<.07,
                    "Scissor cut probe is not on the visible blades");
                check(examples::psm::length(cut->bladeEnds[1]-cut->bladeEnds[0])>.25,
                    "Scissor cut segment lost the full blade length");
                for(const auto point:cut->bladeEnds) {
                    float nearest=1e9f;
                    for(const auto &shape:physics.colliderSnapshot()) {
                        if(shape.shapeParams.x>.04f)continue; // Blade capsules only.
                        const auto body=world.tryGetRigidBody(shape.entityId);
                        const auto rotation=body->kinematicTargetRotation*shape.localRotation;
                        const auto center=body->kinematicTargetPosition+
                            body->kinematicTargetRotation.RotateVector(shape.localPosition);
                        const auto axis=rotation.RotateVector({0,shape.shapeParams.y,0});
                        const auto a=center-axis,b=center+axis;
                        const Diligent::float3 p{float(point.x),float(point.y),float(point.z)};
                        const auto along=std::clamp(Diligent::dot(p-a,b-a)/Diligent::dot(b-a,b-a),0.f,1.f);
                        nearest=std::min(nearest,Diligent::length(p-(a+(b-a)*along)));
                    }
                    check(nearest<.065f,"Cut edge does not follow the actual blade geometry");
                }
                const auto n=examples::psm::cross(cut->bladeDirection,cut->closingDirection);
                check(examples::psm::length(n)>.99,"Closed blades lost their cutting direction");
                for(const auto &ends:{cut->bladeEnds,cut->openBladeEnds})
                    for(const auto p:ends)
                        check(std::abs(examples::psm::dot(p-cut->center,n))<1e-6,
                              "Cut plane does not match the actual closing blades");
                check(examples::psm::length(cut->openBladeEnds[1]-cut->openBladeEnds[3])>.05,
                      "Cut command lost the open-to-closed motion");
                check(cut->edgePath.size()>=2,"Progressive closure did not include the previous complete edges");
            }
            frame.frameIndex++;runtime.prepare();
            check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Scissor closure physics failed");
            runtime.endFrame(frame);
        }
        check(snips>1,"Closing scissors did not produce progressive cutting updates");
        viewer::ToolMotion open;open.jaw=1;
        for(unsigned n=0;n<5;++n)
        {
            tool->updateMotion(runtime,open,{0,0,0,1},1./60);
            check(!tool->consumeCutCommand(),"Opening scissors requested a cut");
            frame.frameIndex++;runtime.prepare();
            check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Scissor opening physics failed");runtime.endFrame(frame);
        }
        // Refinement replaces GPU buffers. Move the fixed wall and grow its
        // point pool: a query using the former buffers would stop at the old
        // wall and let the instrument pass through the new one.
        const float grownWall=wall+.04f;
        auto grown=*world.tryGetSoftBody(entity);
        auto &points=grown.source.clothMesh.objectSpaceRestPositions;
        for(auto &p:points)p.z=grownWall;
        while(points.size()<2300)points.push_back({0,0,grownWall});
        auto &fixed=grown.source.clothMesh.staticParticleIndices;
        fixed.clear();for(unsigned i=0;i<points.size();++i)fixed.push_back(i);
        graphics::MeshResourceDesc grownMesh;grownMesh.indices={0,1,2};
        for(unsigned i=0;i<points.size();++i)
        {
            graphics::MeshResourceDesc::Vertex v{};v.position=points[i];v.normal={0,0,1};
            grownMesh.vertices.push_back(v);grownMesh.softBodyParticleIndices.push_back(i);
        }
        auto render=*world.tryGetMeshRenderer(entity);render.mesh=runtime.getResources().registerMesh(grownMesh);
        world.setMeshRenderer(entity,render);check(world.setSoftBody(entity,grown),"Could not grow the motion-query fixture");
        motion={};motion.z=-1;
        for(unsigned n=0;n<60;++n)
        {
            tool->updateMotion(runtime,motion,{0,0,0,1},1./60);
            frame.frameIndex++;runtime.prepare();
            check(runtime.uploadWorld()&&runtime.stepPhysics(frame),"Physics failed after motion-query growth");runtime.endFrame(frame);
            check(minimumToolZ(physics)>grownWall-.0003f,"Tool query kept stale geometry buffers after refinement");
        }
        check(minimumToolZ(physics)-grownWall<.006f,"Refined wall blocked the tool too far from contact");
        tool.reset();runtime.shutdown();return 0;
    } catch(const std::exception &e) {std::cerr<<e.what()<<"\n";return 1;}
}
