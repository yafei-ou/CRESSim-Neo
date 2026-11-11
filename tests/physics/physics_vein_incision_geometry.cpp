#include "../../examples/helpers/vein_incision_geometry.h"
#include "../../examples/helpers/vein_scissors_geometry.h"
#include "engine/world.h"

#include <cmath>
#include <iostream>
#include <numeric>
#include <set>

using namespace cressim::neo::examples::helpers;
namespace
{
void check(bool value,const char *message) {if(!value)throw std::runtime_error(message);}
double volume(const std::vector<Diligent::float3> &points,const std::vector<std::uint32_t> &tets)
{
    double result=0;
    for(std::size_t i=0;i<tets.size();i+=4)
    {
        const auto a=points.at(tets[i]),b=points.at(tets[i+1]),c=points.at(tets[i+2]),d=points.at(tets[i+3]);
        const float v=Diligent::dot(Diligent::cross(b-a,c-a),d-a)/6;
        check(std::isfinite(v) && v>1e-12f,"Invalid tetrahedron");
        result+=v;
    }
    return result;
}
}
int main()
{
    try
    {
        const BladeTriangle thin{{{0,0,0},{1,0,0},{1,.0001f,0}}};
        check(inBladeContactFootprint({.5f,.02f,0},thin),"Finite blade contact missed its edge width");
        check(!inBladeContactFootprint({-.5f,0,0},thin),"Thin closing strip produced an unbounded cutting corner");
        check(!inBladeContactFootprint({1.04f,0,0},thin),"Cutting exceeded its existing contact tolerance");
        {
            cressim::neo::engine::World world;const auto tiny=world.createEntity();
            cressim::neo::engine::SoftBodyComponent body;
            body.source.kind=cressim::neo::physics::SoftBodySourceKind::TetMesh;
            body.source.tetMesh.objectSpaceRestPositions={{0,0,0},{.001f,0,0},{0,.001f,0},{0,0,.001f}};
            body.source.tetMesh.tetVertexIndices={0,1,2,3};
            check(world.setSoftBody(tiny,body),"A small well-shaped tetrahedron was rejected by an absolute volume limit");
            body.source.tetMesh.objectSpaceRestPositions[3].z=1e-13f;
            check(!world.setSoftBody(tiny,body),"A flattened tetrahedron passed the relative quality check");
        }
        constexpr unsigned axial=16,radial=12,thickness=2;
        constexpr float length=6,inner=.204f,outer=.3f,pi=3.14159265358979323846f;
        std::vector<Diligent::float3> old,velocities;
        for(unsigned a=0;a<=axial;++a)
            for(unsigned t=0;t<=thickness;++t)
                for(unsigned r=0;r<radial;++r)
                {
                    const float x=-length*.5f+length*a/axial;
                    const float radius=inner+(outer-inner)*t/thickness;
                    const float angle=2*pi*r/radial;
                    old.emplace_back(x,radius*std::cos(angle),radius*std::sin(angle));
                    velocities.emplace_back(std::sin(float(old.size())),x*.2f,radius);
                }
        const auto index=[](unsigned a,unsigned t,unsigned r){return (a*(thickness+1)+t)*radial+r%radial;};
        std::vector<std::uint32_t> originalTets;
        const auto add=[&](unsigned a,unsigned b,unsigned c,unsigned d){
            if(Diligent::dot(Diligent::cross(old[b]-old[a],old[c]-old[a]),old[d]-old[a])<0)std::swap(b,c);
            originalTets.insert(originalTets.end(),{a,b,c,d});
        };
        for(unsigned a=0;a<axial;++a)
            for(unsigned t=0;t<thickness;++t)
                for(unsigned r=0;r<radial;++r)
                {
                    const auto n=(r+1)%radial;
                    const auto v000=index(a,t,r),v100=index(a+1,t,r),v010=index(a,t,n),v110=index(a+1,t,n);
                    const auto v001=index(a,t+1,r),v101=index(a+1,t+1,r),v011=index(a,t+1,n),v111=index(a+1,t+1,n);
                    add(v000,v100,v110,v111);add(v000,v110,v010,v111);add(v000,v010,v011,v111);
                    add(v000,v011,v001,v111);add(v000,v001,v101,v111);add(v000,v101,v100,v111);
                }
        const double originalVolume=volume(old,originalTets);
        std::set<std::array<unsigned,4>> originals;
        for(std::size_t i=0;i<originalTets.size();i+=4)
            originals.insert({originalTets[i],originalTets[i+1],originalTets[i+2],originalTets[i+3]});

        for(const auto angle:{.41f,0.f,pi*.5f,-pi*.5f,pi-.01f})
            for(const auto x:{.13f,0.f,-1.14f,.001f,.01f})
            {
                const auto cut=makeVeinIncisionGeometry(old,originalTets,x,angle,.35f);
                check(cut.positions.size()>old.size() && cut.cutFaces>=4,"Cut did not create two exposed sides");
                check(cut.changedOriginalTets<originalTets.size()/4/10,"Cut changed more than the local region");
                check(std::abs(volume(cut.positions,cut.tets)-originalVolume)<originalVolume*1e-5,"Cut changed material volume");
                for(std::size_t i=0;i<old.size();++i)check(cut.positions[i]==old[i],"Cut moved an original point");
                unsigned unchanged=0;
                std::vector<unsigned> parent(cut.positions.size());std::iota(parent.begin(),parent.end(),0);
                const auto root=[&](unsigned v){while(parent[v]!=v)v=parent[v]=parent[parent[v]];return v;};
                for(std::size_t i=0;i<cut.tets.size();i+=4)
                {
                    const std::array<unsigned,4> tet{cut.tets[i],cut.tets[i+1],cut.tets[i+2],cut.tets[i+3]};
                    if(originals.count(tet))++unchanged;
                    for(unsigned j=1;j<4;++j)parent[root(tet[j])]=root(tet[0]);
                }
                check(unchanged+cut.changedOriginalTets==originalTets.size()/4,"Untouched tetrahedra were rebuilt");
                for(unsigned i=1;i<parent.size();++i)check(root(i)==root(0),"Partial cut disconnected the whole tube");

                const auto newVelocities=interpolateVeinCutState(cut,velocities);
                double mass=0;Diligent::float3 momentum{0,0,0},oldMomentum{0,0,0};
                for(auto velocity:velocities)oldMomentum+=velocity;
                for(std::size_t i=0;i<cut.positions.size();++i)
                {
                    check(cut.particleMasses[i]>0 && std::isfinite(cut.particleMasses[i]),"Invalid transferred mass");
                    mass+=cut.particleMasses[i];momentum+=newVelocities[i]*cut.particleMasses[i];
                    if(i<old.size() && std::abs(old[i].x-x)>length/axial+1e-5f)
                        check(cut.particleMasses[i]==1,"Cut changed mass far from the blades");
                }
                check(std::abs(mass-old.size())<1e-4,"Cut changed total mass");
                const auto error=momentum-oldMomentum;
                check(Diligent::dot(error,error)<1e-6,"Cut changed total momentum");
                const auto reproduced=interpolateVeinCutState(cut,old);
                check(reproduced==cut.positions,"Current state and rest geometry use different subdivisions");
                check(cut.surface.softBodyParticleIndices.size()==cut.surface.vertices.size(),"Missing exact surface-point IDs");
                for(std::size_t i=0;i<cut.surface.vertices.size();++i)
                    check(cut.surface.vertices[i].position==cut.positions.at(cut.surface.softBodyParticleIndices[i]),"Wrong surface-point ID");
                for(auto id:cut.surface.indices)check(id<cut.surface.vertices.size(),"Invalid surface index");
                // Exercise the real authoring/render bridge: coincident cut
                // points must remain distinct in rendering and tool contacts.
                cressim::neo::engine::World world;
                cressim::neo::graphics::RenderResourceManager resources;
                const auto entity=world.createEntity();
                world.setMeshRenderer(entity,{resources.registerMesh(cut.surface),
                    resources.registerMaterial(cressim::neo::graphics::MaterialResourceDesc{}),0u,true});
                cressim::neo::engine::SoftBodyComponent body;
                body.source.kind=cressim::neo::physics::SoftBodySourceKind::TetMesh;
                body.source.tetMesh.objectSpaceRestPositions=cut.positions;
                body.source.tetMesh.tetVertexIndices=cut.tets;
                body.source.tetMesh.particleMasses=cut.particleMasses;
                body.source.tetMesh.staticParticleIndices={0};
                check(world.setSoftBody(entity,body),"Engine rejected the locally cut tube");
                world.ensureRenderStateUpToDate(resources);
                const auto &physics=world.physicsWorld();
                const auto *state=physics.tryGetSoftBody(entity);
                const auto &render=physics.softRenderData();
                check(render.vertexBindings.size()==cut.surface.vertices.size(),"Engine lost cut surface vertices");
                for(std::size_t i=0;i<render.vertexBindings.size();++i)
                    check(render.vertexBindings[i].particleIndices.x==state->particleOffset+cut.surface.softBodyParticleIndices[i],
                          "Engine welded distinct cut points together");
                check(render.triangleParticleIndices.size()==state->boundaryFaces.size(),"Visible and collision faces disagree");
                body.material.contact.friction=.3f;
                check(world.setSoftBody(entity,body),"Runtime cut-body material update failed");
                const auto &positions=physics.particles().positionsInvMass;
                check(positions[state->particleOffset].w==0,"Runtime update released a fixed point");
                for(unsigned i=1;i<state->particleCount;++i)
                    check(std::abs(positions[state->particleOffset+i].w-1.f/cut.particleMasses[i])<1e-4f,
                          "Engine lost local point masses");
                std::cout<<"Local cut x="<<x<<" angle="<<angle<<": changed "<<cut.changedOriginalTets<<"/"<<originalTets.size()/4
                         <<" tetrahedra, added "<<cut.positions.size()-old.size()<<" points, cut faces="<<cut.cutFaces<<"\n";
            }
        // The visible cut must rotate with the blades, including when the tube
        // has moved/deformed away from its rest coordinates.
        for(const bool bent:{false,true})
            for(const float angle:{0.f,pi*.25f,pi*.5f})
            {
                const auto deform=[&](Diligent::float3 p){
                    if(!bent)return p;
                    const float y=p.y+.04f*p.x*p.x;
                    return Diligent::float3{2+std::cos(.4f)*p.x-std::sin(.4f)*y,
                        3+std::sin(.4f)*p.x+std::cos(.4f)*y,p.z-1};
                };
                const auto vector=[&](Diligent::float3 v){
                    if(!bent)return v;
                    const float y=v.y+.08f*.13f*v.x;
                    return Diligent::float3{std::cos(.4f)*v.x-std::sin(.4f)*y,
                        std::sin(.4f)*v.x+std::cos(.4f)*y,v.z};
                };
                std::vector<Diligent::float3> current;
                for(auto p:old)current.push_back(deform(p));
                VeinCutPlane plane;
                plane.center=deform({.13f,0,-.252f});
                plane.bladeDirection=vector({std::sin(angle),std::cos(angle),0});
                plane.closingDirection={0,0,1};plane.halfLength=.2f;plane.halfWidth=.105f;
                auto normal=Diligent::cross(plane.bladeDirection,plane.closingDirection);
                normal/=std::sqrt(Diligent::dot(normal,normal));
                const auto cut=makeVeinIncisionGeometry(old,originalTets,plane,{},current);
                check(cut.cutFaces>=4 && cut.changedOriginalTets<originalTets.size()/4/10,
                      "Oriented cut did not stay local");
                check(std::abs(volume(cut.positions,cut.tets)-originalVolume)<originalVolume*1e-5,
                      "Oriented cut changed material volume");
                const auto live=interpolateVeinCutState(cut,current);
                std::vector<unsigned> parent(cut.positions.size());std::iota(parent.begin(),parent.end(),0);
                const auto root=[&](unsigned v){while(parent[v]!=v)v=parent[v]=parent[parent[v]];return v;};
                for(std::size_t i=0;i<cut.tets.size();i+=4)
                    for(unsigned j=1;j<4;++j)parent[root(cut.tets[i+j])]=root(cut.tets[i]);
                for(unsigned i=1;i<parent.size();++i)
                    check(root(i)==root(0),"Oriented cut created loose points or separated the whole tube");
                double alignment=0,area=0;
                for(const auto face:cut.cutTriangles)
                {
                    const auto a=live[face[0]],b=live[face[1]],c=live[face[2]];
                    const auto n=Diligent::cross(b-a,c-a);
                    alignment+=std::abs(Diligent::dot(n,normal));area+=std::sqrt(Diligent::dot(n,n));
                    for(const auto p:{a,b,c})
                        check(std::abs(Diligent::dot(p-plane.center,normal))<.035f,
                              "Cut surface left the blade plane");
                }
                check(area>0 && alignment/area>.94,"Cut direction did not follow the blades");
                cressim::neo::engine::World world;
                const auto entity=world.createEntity();
                cressim::neo::engine::SoftBodyComponent body;
                body.source.kind=cressim::neo::physics::SoftBodySourceKind::TetMesh;
                body.source.tetMesh.objectSpaceRestPositions=cut.positions;
                body.source.tetMesh.tetVertexIndices=cut.tets;
                body.source.tetMesh.particleMasses=cut.particleMasses;
                check(world.setSoftBody(entity,body),"Engine rejected an oriented cut");
                std::cout<<"Blade-directed cut angle="<<angle<<" bent="<<bent
                         <<" alignment="<<alignment/area<<" changed="<<cut.changedOriginalTets<<"\n";
            }
        // A fully closed tool still has a well-defined plane from its hinge
        // motion; deriving the plane only from the two closed edges would fail.
        const std::array<Diligent::float3,4> closed{{{-.15f,0,0},{.15f,0,0},{-.15f,0,0},{.15f,0,0}}};
        const std::array<Diligent::float3,4> opened{{{-.15f,0,0},{.14f,.10f,0},{-.15f,0,0},{.14f,-.10f,0}}};
        const auto plane=veinCutPlaneFromBlades(closed,opened,{1,0,0},{0,1,0},.005f);
        check(plane.halfLength>.15f && plane.halfWidth>.10f,"Closing blade area was lost");
        // Proximity preparation alone must preserve material, state and the
        // original attachment IDs. A second pass must not refine indefinitely.
        const Diligent::float3 prepareCenter{.13f,0,-.252f};
        VeinIncisionGeometry originalMassMesh;originalMassMesh.positions=old;originalMassMesh.tets=originalTets;
        lumpVeinPointMasses(originalMassMesh,old.size());
        const auto prepared=prepareVeinNearBlades(old,originalTets,old,originalMassMesh.particleMasses,prepareCenter,.27f);
        check(prepared.positions.size()>old.size(),"Scissors proximity did not refine the wall");
        check(prepared.cutFaces==0,"Open scissors disconnected tissue during preparation");
        check(std::abs(volume(prepared.positions,prepared.tets)-originalVolume)<originalVolume*1e-5,
            "Preparation removed tissue volume");
        check(interpolateVeinCutState(prepared,old)==prepared.positions,"Preparation changed current shape");
        double preparedMass=0;for(const auto mass:prepared.particleMasses){check(mass>0,"Preparation lost a point mass");preparedMass+=mass;}
        check(std::abs(preparedMass-old.size())<1e-4,"Preparation changed mass");
        auto preparedVelocity=interpolateVeinCutState(prepared,velocities);
        const auto momentum=[](const auto &v,const auto &m){
            Diligent::float3 p{0,0,0};for(unsigned i=0;i<v.size();++i)p+=v[i]*m[i];return p;};
        const auto originalMomentum=momentum(velocities,originalMassMesh.particleMasses);
        const auto preparedMomentum=momentum(preparedVelocity,prepared.particleMasses);
        check(Diligent::dot(preparedMomentum-originalMomentum,preparedMomentum-originalMomentum)<1e-6f,
            "Preparation changed momentum instead of only resolution");
        const auto minimumMass=*std::min_element(prepared.particleMasses.begin(),prepared.particleMasses.end());
        check(minimumMass>1e-5f,"Repeated refinement created an almost massless shared corner");
        for(unsigned i=0;i<old.size();++i)check(prepared.positions[i]==old[i],"Preparation moved an attachment ID");
        const auto again=prepareVeinNearBlades(prepared.positions,prepared.tets,prepared.positions,prepared.particleMasses,prepareCenter,.27f);
        check(again.positions.size()==prepared.positions.size(),"Stationary open scissors kept refining");
        check(bladeMovementTriangles({}).empty(),"No blade movement produced a cut");
        const std::vector<BladeTriangle> rectangle{{{{0,0,0},{1,0,0},{1,1,0}}},{{{0,0,0},{1,1,0},{0,1,0}}}};
        check(bladeFootprintBoundary(rectangle).size()==4,"Blade footprint kept its internal diagonal");
        auto duplicate=rectangle;duplicate.insert(duplicate.end(),rectangle.begin(),rectangle.end());
        check(bladeFootprintBoundary(duplicate).size()==4,"Repeated closing footprints lost the outer cutting boundary");
        auto progressive=prepared;
        for(const auto span:{std::array<float,2>{.14f,.05f},{.05f,-.06f}})
        {
            const BladeEdges from{{{-.04f,span[0],-.252f},{.30f,span[0],-.252f},
                {-.04f,-.14f,-.252f},{.30f,-.14f,-.252f}}};
            auto to=from;to[0].y=to[1].y=span[1];
            const auto footprints=bladeMovementTriangles({from,to});
            check(!footprints.empty(),"Whole closing edges lost their traveled area");
            std::vector<float> distances;for(auto p:progressive.positions)distances.push_back(p.z+.252f);
            auto partition=safeVeinPartition(progressive.positions,progressive.tets,progressive.positions,
                progressive.particleMasses,distances,[&](Diligent::float3 p){return std::any_of(footprints.begin(),footprints.end(),
                    [&](const auto &triangle){return inBladeTriangle(p,triangle);});},true);
            check(partition.has_value(),"Progressive blade cut could not produce valid pieces");
            auto next=std::move(*partition);
            auto nextVelocity=interpolateVeinCutState(next,preparedVelocity);
            const auto beforeMomentum=momentum(preparedVelocity,progressive.particleMasses);
            const auto afterMomentum=momentum(nextVelocity,next.particleMasses);
            check(Diligent::dot(afterMomentum-beforeMomentum,afterMomentum-beforeMomentum)<1e-6f,
                "Progressive cut added momentum");
            check(next.cutFaces>0 && next.positions.size()>progressive.positions.size(),"Closing did not extend the opening");
            check(std::abs(volume(next.positions,next.tets)-originalVolume)<originalVolume*1e-5,"Progressive cut removed tissue");
            for(auto f:next.cutTriangles)for(auto id:f)
                check(std::abs(next.positions[id].z+.252f)<=kScissorEdgeContactTolerance,
                    "Progressive opening left the sharp edge's physical thickness");
            progressive=std::move(next);
            preparedVelocity=std::move(nextVelocity);
        }
        std::cout<<"Prepared and progressively cut tube: "<<progressive.positions.size()<<" points, "
            <<progressive.tets.size()/4<<" tetrahedra.\n";
        std::vector<unsigned> connected(progressive.positions.size());std::iota(connected.begin(),connected.end(),0);
        const auto root=[&](unsigned p){while(connected[p]!=p)p=connected[p]=connected[connected[p]];return p;};
        for(std::size_t i=0;i<progressive.tets.size();i+=4)
            for(unsigned j=1;j<4;++j)connected[root(progressive.tets[i+j])]=root(progressive.tets[i]);
        for(unsigned i=1;i<connected.size();++i)
            check(root(i)==root(0),"A short progressive opening separated the entire tube");
        cressim::neo::engine::World preparedWorld;const auto preparedEntity=preparedWorld.createEntity();
        cressim::neo::engine::SoftBodyComponent preparedBody;
        preparedBody.source.kind=cressim::neo::physics::SoftBodySourceKind::TetMesh;
        preparedBody.source.tetMesh.objectSpaceRestPositions=progressive.positions;
        preparedBody.source.tetMesh.tetVertexIndices=progressive.tets;
        preparedBody.source.tetMesh.particleMasses=progressive.particleMasses;
        check(preparedWorld.setSoftBody(preparedEntity,preparedBody),"Engine rejected the progressively cut prepared wall");
        return 0;
    }
    catch(const std::exception &error){std::cerr<<error.what()<<"\n";return 1;}
}
