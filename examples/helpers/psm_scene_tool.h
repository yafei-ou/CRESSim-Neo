#pragma once
#include "psm_kinematics.h"
#include "scissor_cut_progress.h"
#include "psm_surface_guard.h"
#include "surgical_cloth_response.h"
#include "surgical_cutting_settings.h"
#include "engine/runtime.h"
#include "viewer/debug_viewer_app.h"
#include <filesystem>
#include <fstream>
#include <cstring>
#include <vector>
#include <optional>

namespace cressim::neo::examples::psm
{
// Tip commands in robot metres/radians, before scaling into scene units.
inline constexpr double kTranslationSpeedMetersPerSecond = .020;
inline constexpr double kRotationSpeedRadiansPerSecond = .60;
// The guard checks eight samples along a bounded step. Two radii keep samples
// within a quarter-radius and let the thinner blade proxies retain control speed.
inline constexpr double kMaxEndpointTravelInRadii = 2.0;
inline Diligent::float3 gpuVec(Vec p) { return {float(p.x),float(p.y),float(p.z)}; }
inline Diligent::QuaternionF quaternion(Pose p)
{
    double x,y,z,w;
    const double trace=p.at(0,0)+p.at(1,1)+p.at(2,2);
    if(trace>0) {
        const double s=2*std::sqrt(trace+1); w=.25*s;
        x=(p.at(2,1)-p.at(1,2))/s; y=(p.at(0,2)-p.at(2,0))/s; z=(p.at(1,0)-p.at(0,1))/s;
    } else {
        int i=0; if(p.at(1,1)>p.at(i,i))i=1; if(p.at(2,2)>p.at(i,i))i=2;
        const int j=(i+1)%3,k=(i+2)%3;
        const double s=2*std::sqrt(1+p.at(i,i)-p.at(j,j)-p.at(k,k));
        double v[3]{}; v[i]=.25*s; v[j]=(p.at(j,i)+p.at(i,j))/s; v[k]=(p.at(k,i)+p.at(i,k))/s;
        x=v[0];y=v[1];z=v[2];w=(p.at(k,j)-p.at(j,k))/s;
    }
    return {float(x),float(y),float(z),float(w)};
}

// Binary STL from the checked-out dVRK assets. Bake the URDF visual offset and
// handedness once; per-frame work only updates the link transform.
inline graphics::MeshResourceDesc loadMesh(const std::filesystem::path &path,const Visual &visual,double scale)
{
    std::ifstream file(path,std::ios::binary);
    if(!file) throw std::runtime_error("Missing robot mesh: "+path.string());
    char header[80]; std::uint32_t count=0;
    file.read(header,80); file.read(reinterpret_cast<char*>(&count),4);
    if(!file || count>2000000 || std::filesystem::file_size(path)!=84ull+50ull*count)
        throw std::runtime_error("Expected binary STL: "+path.string());
    graphics::MeshResourceDesc mesh; mesh.debugName=path.filename().string();
    mesh.vertices.reserve(count*3); mesh.indices.reserve(count*3);
    for(std::uint32_t triangle=0;triangle<count;++triangle) {
        float values[12]; std::uint16_t attribute;
        file.read(reinterpret_cast<char*>(values),48); file.read(reinterpret_cast<char*>(&attribute),2);
        Vec points[3];
        for(int i=0;i<3;++i) {
            const Vec v{values[3+i*3]*visual.scale.x,values[4+i*3]*visual.scale.y,values[5+i*3]*visual.scale.z};
            points[i]=engineAxes(visual.origin.point(v))*scale;
        }
        // Reflection reverses winding. Engine meshes use clockwise front faces.
        Vec normal=cross(points[2]-points[0],points[1]-points[0]);
        if(length(normal)<1e-15) continue;
        normal=normal*(1/length(normal));
        const Vec tangent=(points[1]-points[0])*(1/length(points[1]-points[0]));
        for(int i=0;i<3;++i) {
            mesh.indices.push_back(static_cast<std::uint32_t>(mesh.vertices.size()));
            mesh.vertices.push_back({gpuVec(points[i]),gpuVec(normal),0,0,
                {float(tangent.x),float(tangent.y),float(tangent.z),1}});
        }
    }
    if(!file) throw std::runtime_error("Truncated robot STL");
    return mesh;
}

class SceneTool
{
public:
    struct CutCommand {
        Vec center;
        Vec bladeDirection;
        // Two blade segments, from hinge-side contact to tip. The scene checks
        // their actual reach, not only one point between the jaws.
        std::array<Vec,4> bladeEnds{};
        // A stable hinge-motion axis, including when the closed edges coincide.
        Vec closingDirection{};
        std::array<Vec,4> openBladeEnds{};
        // Pairs of previous/attempted complete edges during closing, including
        // attempted movement when contact prevents the jaws from advancing.
        std::vector<std::array<Vec,4>> edgePath;
    };
    SceneTool(engine::Runtime &runtime,const std::filesystem::path &packageRoot,float sceneScale,
              double baseYawRadians=0)
        : scale(40.0*sceneScale), shaderDirectory(packageRoot.parent_path().parent_path()/"assets/shaders"),
          guard(helpers::kTissueMaxIndentation*sceneScale, helpers::kTissueToolContactAllowance*sceneScale,
                helpers::kTubeMaxStretchRatio,helpers::kTubeToolContactAllowance*sceneScale,
                helpers::kVeinSupportAxialSegments),
          cutProgress(helpers::kScissorEdgeContactTolerance/(2*scale))
    {
        auto &world=runtime.getWorld(); auto &resources=runtime.getResources();
        // Roll the wrist 90 degrees: blades open vertically, above and below
        // the vein, rather than side by side across the surgical view.
        q={0,0,.10,std::acos(-1.)*.5,0,0,helpers::kScissorInitialOpening};
        // Keep the instrument facing the vein without a sideways tilt.
        base=rotate({0,1,0},baseYawRadians)*rotate({0,0,1},-.7);
        // Keep the same initial tip position in clear space in front of the vein.
        auto initial=engineAxes(tip(q)); initial.position(initial.position()*scale);
        base.position(Vec{1.0,3.4,-1.0}*sceneScale-base.vector(initial.position()));
        const auto frames=forward(q);
        for(const auto &visual:visuals) {
            const std::string name=nodes[visual.link].name;
            if(name=="tool_mount_link" || name=="tool_base_link") continue; // Outside the surgical field.
            const auto entity=world.createEntity();
            engine::TransformComponent transform; const auto pose=worldPose(frames[visual.link]);
            transform.worldTransform.position=gpuVec(pose.position());
            transform.worldTransform.rotation=quaternion(pose); world.setTransform(entity,transform);
            graphics::MaterialResourceDesc material;
            material.debugName="PSM."+name; material.roughness=.32f;
            material.baseColor={float(visual.color[0]),float(visual.color[1]),float(visual.color[2])};
            material.pipeline.featureFlags=graphics::MaterialFeatureFlags::DoubleSided;
            world.setMeshRenderer(entity,{resources.registerMesh(loadMesh(packageRoot/visual.path,visual,scale)),
                resources.registerMaterial(material),0u,true});
            engine::RigidBodyComponent body;
            body.bodyType=physics::RigidBodyType::Kinematic; body.inverseMass=0;
            body.inverseInertiaLocal={0,0,0}; body.kinematicTargetEnabled=true;
            body.kinematicTargetPosition=transform.worldTransform.position;
            body.kinematicTargetRotation=transform.worldTransform.rotation;
            world.setRigidBody(entity,body);
            links.push_back({visual.link,entity});
            // Local endpoints in URDF metres. Distal shaft, wrist, and both blades.
            // Only the distal 4 cm enters this local surgical field. The full
            // 36.75 cm shaft reached through the cropped tissue's pinned outer
            // boundary and could stop every end-effector command off camera.
            if(name=="tool_shaft_link") capsule(world,entity,{0,0,.3275},{0,0,.3675},.004);
            else if(name=="tool_wrist_roll_link") capsule(world,entity,{0,0,0},{0,0,.009},.004);
            else if(name=="tool_wrist_pitch_shaft_link") capsule(world,entity,{0,0,0},{0,0,0},.0035);
            else if(name=="tool_wrist_pitch_link") capsule(world,entity,{0,0,0},{.0087,0,0},.0035);
            else if(name=="tool_wrist_yaw_link") capsule(world,entity,{0,0,0},{0,0,0},.0025);
            else if(name=="tool_gripper1_link" || name=="tool_gripper2_link") {
                // The STL blade occupies z>=0 in this link (the other jaw
                // mirrors it). A round collider centered on z=0 protruded
                // through the cutting plane into tissue the edge never touched.
                // Three adjoining thin rails follow the tapered plate instead.
                for(unsigned rail=0;rail<3;++rail)
                    capsule(world,entity,{-.0005+.0006*rail,-.001,.0003},
                        {-.0004+.0003*rail,-.0091,.0003},.0003);
            }
        }
    }

    Pose pose() const { return worldPose(tip(q)); }
    double jawOpening() const { return q[6]; }
    bool isClosing() const { return closingRequested; }
    void rollBladesForTest(engine::Runtime &runtime,double radians)
    {
        const auto p=pose();
        const auto pivot=p.position();
        base=translate(pivot)*rotate(p.vector(engineAxes(Vec{0,-1,0})),radians)*translate(pivot*-1)*base;
        cutProgress.reset();
        publish(runtime);
    }
    // Deterministic placement for the scene's automatic contact-cut test.
    void placeBladesForTest(engine::Runtime &runtime, Vec target)
    {
        const auto frames=forward(q);
        const Vec bladeOffset=engineAxes(Vec{0,-.0065,0})*scale;
        const auto a=worldPose(frames[19]),b=worldPose(frames[20]);
        const Vec current=(a.point(bladeOffset)+b.point(bladeOffset))*.5;
        base.position(base.position()+target-current);
        cutProgress.reset();
        publish(runtime);
    }
    void closeBladesForTest(engine::Runtime &runtime,double opening=0)
    {
        const auto old=q;
        const auto previous=q[6];q[6]=std::clamp(opening,0.,1.);
        if(q[6]<previous)queueCut(old,q);else if(q[6]>previous)cutProgress.reset();
        publish(runtime);
    }
    CutCommand bladeCommand() const { return describeBlades(forward(q)); }
    std::optional<CutCommand> consumeCutCommand()
    {
        auto command=pendingCut;
        pendingCut.reset();
        return command;
    }
    void update(engine::Runtime &runtime,viewer::DebugViewerApp &viewer,common::EntityId camera,double dt)
    {
        auto input=filter.update(viewer.toolGamepadState());
        const auto key=[&](int positive,int negative) { return float(viewer.isKeyHeld(positive))-float(viewer.isKeyHeld(negative)); };
        input.x+=key(262,263); input.y+=key(265,264); input.z+=key(267,266);
        input.pitch+=key(73,75); input.yaw+=key(76,74); input.jaw+=key(88,90);
        if(viewer.isKeyHeld(341))input.speedScale=.2f;
        const auto cameraTransform=runtime.getWorld().tryGetTransform(camera);
        if(!cameraTransform) return;
        updateMotion(runtime,input,cameraTransform->worldTransform.rotation,dt);
    }

    // Shared by the viewer and deterministic contact/control tests.
    void updateMotion(engine::Runtime &runtime,const viewer::ToolMotion &input,
                      const Diligent::QuaternionF &cameraRotation,double dt)
    {
        if(!std::isfinite(dt) || dt<=0)return;
        dt=std::min(dt,.05);
        closingRequested=input.jaw<0;
        const double jawGoal=jawIntent.update(q[6],input.jaw,dt*input.speedScale);
        if(input.jaw>0)cutProgress.reset();
        const auto requestCut=[&] {
            if(input.jaw<0 && jawGoal<q[6]) {
                auto intended=q;intended[6]=jawGoal;
                queueCut(q,intended);
            }
        };
        const bool active=input.x || input.y || input.z || input.pitch || input.yaw || input.jaw;
        if(guard.waiting()) {
            float fraction;
            if(!guard.poll(fraction)){requestCut();return;}
            // Do not finish an old command after release, focus loss, or reversal.
            const auto continues=[](float old,float next){return old==0 || old*next>0;};
            if(active && continues(pendingInput.x,input.x) && continues(pendingInput.y,input.y) &&
               continues(pendingInput.z,input.z) && continues(pendingInput.pitch,input.pitch) &&
               continues(pendingInput.yaw,input.yaw) && continues(pendingInput.jaw,input.jaw)) {
                for(unsigned i=0;i<q.size();++i)q[i]+=(pendingQ[i]-q[i])*fraction;
                publish(runtime);
            }
        }
        requestCut();
        if(!active) return;
        const auto old=q;
        const bool poseInput=input.x || input.y || input.z || input.pitch || input.yaw;
        const bool jawInput=input.jaw!=0 && std::abs(jawGoal-q[6])>1e-10;
        // A blocked wrist must not lock the independent jaw motor. Alternate
        // bounded pose and jaw requests when both are commanded, checking each
        // at the accepted pose before applying it. Their collision checks and
        // all physical contacts remain active.
        const bool movePose=poseInput && (!jawInput || lastRequestWasJaw);
        lastRequestWasJaw=!movePose;
        if(movePose) {
            Vec local{input.x,input.y,input.z}; const auto n=length(local); if(n>1)local=local*(1/n);
            const auto delta=cameraRotation.RotateVector(gpuVec(local));
            Pose goal=pose(); goal.position(goal.position()+Vec{delta.x,delta.y,delta.z}*(kTranslationSpeedMetersPerSecond*scale*dt*input.speedScale));
            auto axis=cameraRotation.RotateVector({input.pitch,input.yaw,0});
            Vec rotation{axis.x,axis.y,axis.z}; const auto position=goal.position();
            goal=rotate(rotation,length(rotation)*kRotationSpeedRadiansPerSecond*dt*input.speedScale)*goal; goal.position(position);
            auto source=base.inverse()*goal; source.position(source.position()*(1/scale));
            q=moveTip(engineAxes(source),q,dt);
        }
        else if(input.jaw<0)q[6]=std::min(q[6],jawGoal);
        else if(input.jaw>0)q[6]=std::max(q[6],jawGoal);
        if(q==old) return;
        // Bound endpoint travel before querying. This also bounds the difference
        // between short interpolated capsules and the joint-driven curved path.
        auto proposals=motionProposals(old,q);
        if(proposals.empty()) { publish(runtime); return; }
        double travelScale=1;
        for(const auto &proposal:proposals) {
            const auto length4=[](Diligent::float4 a,Diligent::float4 b) {const auto d=a-b;return std::sqrt(d.x*d.x+d.y*d.y+d.z*d.z);};
            const double travel=std::max(length4(proposal.oldA,proposal.newA),length4(proposal.oldB,proposal.newB));
            travelScale=std::min(travelScale,double(proposal.newA.w)*kMaxEndpointTravelInRadii/std::max(travel,1e-12));
        }
        if(travelScale<1) { for(unsigned i=0;i<q.size();++i)q[i]=old[i]+(q[i]-old[i])*travelScale;proposals=motionProposals(old,q); }
        if(proposals.empty()) { publish(runtime); return; }
        pendingQ=q;pendingInput=input;
        if(movePose)pendingInput.jaw=0;
        else pendingInput.x=pendingInput.y=pendingInput.z=pendingInput.pitch=pendingInput.yaw=0;
        q=old;
        guard.submit(runtime,proposals,shaderDirectory);
    }
private:
    void publish(engine::Runtime &runtime)
    {
        const auto frames=forward(q);
        for(const auto &link:links) {
            auto body=runtime.getWorld().tryGetRigidBody(link.entity); if(!body) continue;
            const auto p=worldPose(frames[link.index]);
            const auto position=gpuVec(p.position());
            const auto rotation=quaternion(p);
            // A jaw-only move does not move the shaft or wrist. Updating those
            // bodies anyway dirties the whole rigid/render mapping each time.
            if(body->kinematicTargetPosition==position && body->kinematicTargetRotation==rotation)
                continue;
            body->kinematicTargetPosition=position; body->kinematicTargetRotation=rotation;
            runtime.getWorld().setRigidBody(link.entity,*body);
        }
    }
    struct Link { int index; common::EntityId entity; };
    struct Capsule { int link;Vec a,b;double radius; };
    Commands q{}; Pose base; double scale;
    std::filesystem::path shaderDirectory;
    std::vector<Link> links;
    std::vector<Capsule> capsules;
    Commands pendingQ{};
    viewer::ToolMotion pendingInput{};
    SurfaceGuard guard;
    viewer::ToolGamepadFilter filter;
    std::optional<CutCommand> pendingCut;
    ScissorCutProgress cutProgress;
    ScissorJawIntent jawIntent;
    bool lastRequestWasJaw=true;
    bool closingRequested=false;
    CutCommand describeBlades(const Frames &frames) const
    {
        const auto a=worldPose(frames[19]);
        const auto b=worldPose(frames[20]);
        // point() receives offsets in scene units and engine axes. Match the
        // same conversion used by the blade collision capsules below.
        const Vec bladeOffset=engineAxes(Vec{0,-.0065,0})*scale;
        const double heel=helpers::kScissorSharpEdgeEnd-
            (helpers::kScissorSharpEdgeEnd-helpers::kScissorSharpEdgeStart)*std::clamp(helpers::kScissorActiveEdgeFraction,0.,1.);
        // Track the inward sharp edge, not the capsule centerline. Otherwise
        // collision stops the capsule before its centerline can reach tissue,
        // and a correct full-edge intersection test would never start cutting.
        const Vec bladeStart=engineAxes(Vec{helpers::kScissorSharpEdgeLocalX,-heel,0})*scale;
        const Vec bladeTip=engineAxes(Vec{helpers::kScissorSharpEdgeLocalX,-helpers::kScissorSharpEdgeEnd,0})*scale;
        auto openQ=q;openQ[6]=1;
        const auto open=forward(openQ);
        const auto openA=worldPose(open[19]),openB=worldPose(open[20]);
        return CutCommand{(a.point(bladeOffset)+b.point(bladeOffset))*.5,
                              worldPose(frames[18]).vector(engineAxes(Vec{0,-1,0})),
                              {a.point(bladeStart),a.point(bladeTip),
                               b.point(bladeStart),b.point(bladeTip)},
                              worldPose(frames[18]).vector(engineAxes(Vec{1,0,0})),
                              {openA.point(bladeStart),openA.point(bladeTip),
                               openB.point(bladeStart),openB.point(bladeTip)}};
    }
    void queueCut(Commands from,Commands to)
    {
        // A blocked jaw command can be retried indefinitely. Its sharp edge
        // has already covered that area: do not cut the same tissue again just
        // because contact has not yet allowed the physical jaw to follow it.
        if(!cutProgress.advance(from,to))return;
        auto command=describeBlades(forward(to));
        command.edgePath={describeBlades(forward(from)).bladeEnds,command.bladeEnds};
        if(pendingCut)
        {
            command.edgePath.insert(command.edgePath.begin(),pendingCut->edgePath.begin(),pendingCut->edgePath.end());
        }
        pendingCut=std::move(command);
    }
    Pose worldPose(Pose p) const { p=engineAxes(p); p.position(p.position()*scale); return base*p; }
    std::vector<ToolProposal> motionProposals(const Commands &from,const Commands &to) const
    {
        const auto old=forward(from),next=forward(to);std::vector<ToolProposal> result;
        const auto vec=[](Vec p,double w) {return Diligent::float4{float(p.x),float(p.y),float(p.z),float(w)};};
        for(const auto &capsule:capsules) {
            const auto a=worldPose(old[capsule.link]),b=worldPose(next[capsule.link]);
            const Vec oldA=a.point(capsule.a),oldB=a.point(capsule.b);
            const Vec newA=b.point(capsule.a),newB=b.point(capsule.b);
            // Closing the jaws leaves the shaft and wrist stationary. Sending
            // those unchanged capsules through every tissue triangle costs a
            // full collision query and can also block an unrelated jaw move.
            if(length(newA-oldA)<1e-7 && length(newB-oldB)<1e-7) continue;
            result.push_back({vec(oldA,capsule.radius),vec(oldB,0),
                vec(newA,capsule.radius),vec(newB,0),{8,7,0,0}});
        }
        return result;
    }
    void capsule(engine::World &world,common::EntityId entity,Vec a,Vec b,double radius)
    {
        a=engineAxes(a)*scale; b=engineAxes(b)*scale;
        capsules.push_back({links.back().index,a,b,radius*scale});
        const Vec delta=b-a; const double distance=length(delta);
        engine::ColliderComponent c; c.shapeType=physics::ColliderShapeType::Capsule;
        c.softSurfaceCollision=true;
        c.shapeParams={float(radius*scale),float(distance*.5),0,0};
        c.localPosition=gpuVec((a+b)*.5);
        if(distance>1e-12) {
            const auto direction=delta*(1/distance); const auto axis=cross({0,1,0},direction);
            c.localRotation=quaternion(rotate(length(axis)>1e-12 ? axis : Vec{1,0,0},std::acos(std::clamp(direction.y,-1.,1.))));
        }
        c.friction=.25f; c.staticFriction=.35f; c.restitution=0;
        c.collisionLayer=0x8u; c.collisionMask=0x1u|0x2u|0x4u;
        if(!world.addCollider(entity,c).isValid()) throw std::runtime_error("Cannot create scissor collider");
    }
};
}
