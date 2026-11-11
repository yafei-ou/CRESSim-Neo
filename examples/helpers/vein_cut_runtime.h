#pragma once
#include "vein_scissors_geometry.h"
#include "vein_surface_appearance.h"
#include "engine/runtime.h"
#include <unordered_map>

namespace cressim::neo::examples::helpers
{
struct VeinWoundOpening
{
    std::array<unsigned,2> points;
    Diligent::float3 direction;
    float distance;
};
// A topology edit can move the shared particle ranges. Restore every body's
// live state by entity, not by its former GPU offset. All render/collision
// surfaces are updated together, with exact point IDs on both cut sides.
inline void applyVeinGeometryEdit(engine::Runtime &runtime,common::EntityId vein,
    const VeinIncisionGeometry &edit,const std::vector<Diligent::float4> &positions,
    const std::vector<Diligent::float4> &previous,const std::vector<Diligent::float4> &velocities,
    const std::vector<VeinWoundOpening> &openings={})
{
    auto &world=runtime.getWorld();auto &physics=world.physicsWorld();
    if(positions.size()!=edit.positions.size() || previous.size()!=positions.size() || velocities.size()!=positions.size())
        throw std::invalid_argument("Vein edit state size mismatch");
    const auto oldBodies=physics.softBodySnapshot();const auto oldFluids=physics.fluidSnapshot();
    const auto oldPositions=physics.particles().positionsInvMass;
    const auto oldPrevious=physics.particles().previousPositions;const auto oldVelocities=physics.particles().velocities;
    auto body=*world.tryGetSoftBody(vein);auto renderer=*world.tryGetMeshRenderer(vein);
    body.source.tetMesh.objectSpaceRestPositions=edit.positions;
    body.source.tetMesh.tetVertexIndices=edit.tets;body.source.tetMesh.particleMasses=edit.particleMasses;
    gpu::GpuGraphicsBackendContext graphics{};
    if(runtime.getGpuDevice()->tryGetGraphicsBackendContext(graphics) && graphics.graphicsContext)
    {graphics.graphicsContext->Flush();graphics.graphicsContext->WaitForIdle();}
    if(!world.setSoftBody(vein,body))throw std::runtime_error("Could not accept prepared/cut vein");
    renderer.mesh=runtime.getResources().registerMesh(edit.surface);world.setMeshRenderer(vein,renderer);
    for(const auto &opening:openings)
    {
        physics::AuthoredParticleDistanceConstraintState response;
        response.particleA={vein,physics::AuthoredParticleReferenceType::SoftBodyParticle,opening.points[0]};
        response.particleB={vein,physics::AuthoredParticleReferenceType::SoftBodyParticle,opening.points[1]};
        response.restLength=opening.distance;response.compliance=kVeinWoundOpeningCompliance;
        response.minimumDistance=true;response.normalSeparation=true;response.separationDirection=opening.direction;
        world.upsertParticleDistanceConstraint(response);
    }
    world.ensureRenderStateUpToDate(runtime.getResources());
    physics.ensureDerivedStateUpToDate();
    std::unordered_map<common::EntityId,std::pair<unsigned,unsigned>> ranges;
    for(const auto &old:oldBodies)ranges.emplace(old.entityId,std::pair{old.particleOffset,old.particleCount});
    for(const auto &old:oldFluids)ranges.emplace(old.entityId,std::pair{old.particleOffset,old.particleCount});
    const auto restore=[&](const auto &current)
    {
        const auto found=ranges.find(current.entityId);if(found==ranges.end())return;
        for(unsigned i=0;i<current.particleCount;++i)
        {
            if(current.entityId!=vein && i>=found->second.second)break;
            const auto old=found->second.first+i;
            auto p=current.entityId==vein ? positions[i]:oldPositions[old];
            p.w=physics.particles().positionsInvMass[current.particleOffset+i].w;
            if(!physics.syncParticleStateFromSimulation(current.particleOffset+i,p,
                current.entityId==vein ? previous[i]:oldPrevious[old],
                current.entityId==vein ? velocities[i]:oldVelocities[old]))
                throw std::runtime_error("Could not restore state after vein edit");
        }
    };
    for(const auto &current:physics.softBodySnapshot())restore(current);
    for(const auto &current:physics.fluidSnapshot())restore(current);
    physics.finalizeParticleWriteback();
}

struct VeinScissorsEditResult
{
    bool ready=false,prepared=false,cutBudgetReached=false,touchedMaterial=false;
    unsigned cutUpdates=0,addedPoints=0,openedFaces=0,preparedPoints=0,preparedTets=0;
};

// CPU cutting geometry, separate from the live mechanical mesh. Its ancestry
// always refers back to the current live particles, so waiting pieces follow
// the latest tube deformation without becoming new physical degrees of freedom.
struct VeinScissorsPreparation
{
    VeinIncisionGeometry geometry;
    std::vector<Diligent::float3> sourceRest;
    std::vector<unsigned> sourceTets;
    std::vector<float> sourceMasses;
    std::array<Diligent::float3,2> tipAnchors{};
    common::EntityId entityId=common::kInvalidEntityId;
    common::ResourceId renderMeshId=common::kInvalidResourceId;
    bool valid=false;
    bool covers(const BladeEdges &edges) const
    {
        return valid && veinLength(edges[1]-tipAnchors[0])<=4*kScissorTipPreparationRadius &&
                        veinLength(edges[3]-tipAnchors[1])<=4*kScissorTipPreparationRadius;
    }
    bool hasCapacity(const BladeEdges &edges) const
    {
        return !covers(edges) || (geometry.positions.size()<kScissorMaxPreparedPoints &&
                         geometry.tets.size()/4<kScissorMaxPreparedTets);
    }
    void clear() { *this={}; }
};

inline VeinScissorsEditResult editVeinWithScissors(engine::Runtime &runtime,common::EntityId vein,
    const BladeEdges &bladeEdges,const std::vector<BladeEdges> &closingPath,bool prepare,
    VeinScissorsPreparation *preparationCache=nullptr,float openingDistance=0)
{
    auto &physics=runtime.getWorld().physicsWorld();
    // Read the accepted GPU state BEFORE uploading authored changes. Uploading
    // first can replace moving particles with newly rebuilt rest-state arrays.
    // On the first viewer frame the particle buffers do not exist yet.
    if(!runtime.getPhysicsSolver()->readbackParticleStateBlocking(physics))
        return {};
    const auto *state=physics.tryGetSoftBody(vein);const auto component=runtime.getWorld().tryGetSoftBody(vein);
    if(!state || !component || component->source.kind!=physics::SoftBodySourceKind::TetMesh)
        throw std::invalid_argument("Scissors need a volumetric vein");
    VeinScissorsPreparation localPreparation;
    auto &cache=preparationCache ? *preparationCache:localPreparation;
    const auto &source=component->source.tetMesh;
    auto masses=source.particleMasses;
    if(masses.empty())masses.assign(source.objectSpaceRestPositions.size(),component->particleMass);
    const auto renderer=runtime.getWorld().tryGetMeshRenderer(vein);
    const auto *surface=renderer ? runtime.getResources().tryGetMesh(renderer->mesh):nullptr;
    const auto renderMeshId=renderer ? renderer->mesh.id:common::kInvalidResourceId;
    // Keep preparation local to the current instrument region. Moving away
    // discards unused CPU pieces instead of installing them at a later cut.
    if(cache.valid && !cache.covers(bladeEdges))cache.clear();
    if(!cache.valid || cache.entityId!=vein || cache.renderMeshId!=renderMeshId ||
       cache.sourceRest!=source.objectSpaceRestPositions ||
       cache.sourceTets!=source.tetVertexIndices || cache.sourceMasses!=masses)
    {
        cache.clear();cache.sourceRest=source.objectSpaceRestPositions;
        cache.sourceTets=source.tetVertexIndices;cache.sourceMasses=masses;
        cache.entityId=vein;cache.renderMeshId=renderMeshId;
        cache.tipAnchors={bladeEdges[1],bladeEdges[3]};
        auto &initial=cache.geometry;
        initial.positions=cache.sourceRest;initial.tets=cache.sourceTets;initial.particleMasses=masses;
        if(surface)initial.surface=*surface;
        initial.originalParticleCount=static_cast<unsigned>(initial.positions.size());
        for(unsigned i=0;i<initial.positions.size();++i)initial.interpolation.push_back({i,i,0});
        cache.valid=true;
    }
    VeinIncisionGeometry mesh=cache.geometry;
    const unsigned activeCount=state->particleCount;
    std::vector<Diligent::float4> positions,previous,velocities;
    for(unsigned i=0;i<state->particleCount;++i)
    {
        const auto p=state->particleOffset+i;
        positions.push_back(physics.particles().positionsInvMass[p]);
        previous.push_back(physics.particles().previousPositions[p]);velocities.push_back(physics.particles().velocities[p]);
    }
    positions=interpolateVeinCutState(mesh,positions);
    previous=interpolateVeinCutState(mesh,previous);
    velocities=interpolateVeinCutState(mesh,velocities);
    const auto coordinates=[&] {std::vector<Diligent::float3> p;for(auto v:positions)p.push_back({v.x,v.y,v.z});return p;};
    const auto accept=[&](VeinIncisionGeometry next)
    {
        preserveVeinSurfaceAppearance(next,mesh.positions,mesh.surface);
        positions=interpolateVeinCutState(next,positions);previous=interpolateVeinCutState(next,previous);
        velocities=interpolateVeinCutState(next,velocities);
        auto ancestry=mesh.interpolation;
        ancestry.insert(ancestry.end(),next.interpolation.begin()+mesh.positions.size(),next.interpolation.end());
        next.interpolation=std::move(ancestry);next.originalParticleCount=activeCount;
        mesh=std::move(next);
    };
    VeinScissorsEditResult result;result.ready=true;const auto oldCount=mesh.positions.size();
    std::vector<VeinWoundOpening> openings;
    // The conforming plane/edge cutter creates its required intersections
    // directly. A scene can request a separate preview refinement, but a cut
    // must not install a whole tip neighborhood merely for contact accuracy.
    if(prepare)
    {
        auto refined=prepareVeinNearBladeTips(mesh.positions,mesh.tets,coordinates(),mesh.particleMasses,
            {bladeEdges[1],bladeEdges[3]},kScissorTipPreparationRadius);
        if(refined.positions.size()!=mesh.positions.size()){accept(std::move(refined));result.prepared=true;}
    }
    // Adjacent frames usually lie in the same blade plane. Combine their
    // footprints before splitting, so a narrow per-frame strip cannot fall
    // entirely between mesh points. Only the area actually covered is opened.
    const auto triangles=bladeMovementTriangles(closingPath);
    std::vector<bool> consumed(triangles.size(),false);
    for(std::size_t i=0;i<triangles.size();++i)
    {
        if(consumed[i])continue;
        auto n=Diligent::cross(triangles[i][1]-triangles[i][0],triangles[i][2]-triangles[i][0]);n/=veinLength(n);
        std::vector<BladeTriangle> footprint;
        for(std::size_t j=i;j<triangles.size();++j)
        {
            if(consumed[j])continue;
            bool samePlane=true;for(auto p:triangles[j])samePlane=samePlane && std::abs(Diligent::dot(p-triangles[i][0],n))<1e-5f;
            if(samePlane){footprint.push_back(triangles[j]);consumed[j]=true;}
        }
        const auto disconnect=[&]()
        {
            const auto live=coordinates();std::vector<float> distances;
            for(auto p:live)distances.push_back(Diligent::dot(p-triangles[i][0],n));
            auto cut=safeVeinPartition(mesh.positions,mesh.tets,live,mesh.particleMasses,distances,
                [&](Diligent::float3 p){return std::any_of(footprint.begin(),footprint.end(),
                    [&](const auto &t){return inBladeContactFootprint(p,t);});},true);
            if(!cut || cut->cutFaces==0)return false;
            result.touchedMaterial=true;
            if(cut->positions.size()>kScissorMaxCutPoints || cut->tets.size()/4>kScissorMaxCutTets)
            {result.cutBudgetReached=true;return false;}
            result.openedFaces+=cut->cutFaces;
            if(openingDistance>0)for(const auto &pair:cut->cutPointPairs)
                openings.push_back({pair,n,openingDistance});
            accept(std::move(*cut));++result.cutUpdates;return true;
        };
        if(!disconnect())
        {
            if(result.cutBudgetReached)continue;
            // A small traveled strip can lie inside a tetrahedron without
            // containing any of its plane/edge intersections. Insert the strip
            // boundaries first, without disconnecting anything, then retry.
            if(!std::any_of(footprint.begin(),footprint.end(),[&](const auto &triangle)
                {return bladeTriangleTouchesVolume(triangle,coordinates(),mesh.tets);}))continue;
            result.touchedMaterial=true;
            for(const auto &edge:bladeFootprintBoundary(footprint))
            {
                auto origin=edge[0];
                auto boundNormal=Diligent::cross(n,edge[1]-origin);
                const auto len=veinLength(boundNormal);if(len<1e-9f)continue;boundNormal/=len;
                const auto middle=(edge[0]+edge[1])*.5f;
                for(const auto &face:footprint)if(inBladeTriangle(middle,face,1e-5f)) {
                    const auto center=(face[0]+face[1]+face[2])/3.f;
                    if(Diligent::dot(center-origin,boundNormal)<0)boundNormal=-boundNormal;
                    break;
                }
                origin-=boundNormal*kScissorEdgeContactTolerance;
                const auto live=coordinates();std::vector<float> bounds;
                for(auto p:live)bounds.push_back(Diligent::dot(p-origin,boundNormal));
                auto fitted=safeVeinPartition(mesh.positions,mesh.tets,live,mesh.particleMasses,bounds,
                    [&](Diligent::float3 p){return std::abs(Diligent::dot(p-footprint[0][0],n))<kScissorPreparedEdgeLength &&
                        std::any_of(footprint.begin(),footprint.end(),[&](const auto &triangle)
                            {return inBladeContactFootprint(p,triangle);});},false);
                if(!fitted)continue;
                if(fitted->positions.size()>kScissorMaxCutPoints || fitted->tets.size()/4>kScissorMaxCutTets)
                {result.cutBudgetReached=true;break;}
                if(fitted->positions.size()>mesh.positions.size()){accept(std::move(*fitted));result.prepared=true;}
            }
            disconnect();
        }
    }
    result.preparedPoints=static_cast<unsigned>(mesh.positions.size());
    result.preparedTets=static_cast<unsigned>(mesh.tets.size()/4);
    if(result.cutUpdates)
    {
        result.addedPoints=static_cast<unsigned>(mesh.positions.size()-activeCount);
        applyVeinGeometryEdit(runtime,vein,mesh,positions,previous,velocities,openings);
        cache.clear();
    }
    else if(result.prepared)
    {
        result.addedPoints=static_cast<unsigned>(mesh.positions.size()-oldCount);
        cache.geometry=std::move(mesh);
    }
    return result;
}
}
