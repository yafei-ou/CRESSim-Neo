#include "common/logger.h"
#include "engine/runtime.h"
#include <cmath>
#include <stdexcept>

using namespace cressim::neo;
namespace {
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
float volume(const std::vector<Diligent::float4> &p, const physics::SoftTet &tet)
{
    auto xyz = [&](unsigned i) { return Diligent::float3{p[i].x,p[i].y,p[i].z}; };
    const auto a = xyz(tet.particleIndices.x), b = xyz(tet.particleIndices.y);
    const auto c = xyz(tet.particleIndices.z), d = xyz(tet.particleIndices.w);
    return Diligent::dot(Diligent::cross(b-a, c-a), d-a) / 6;
}
}
int main()
{
    try {
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        config.physicsDesc.enableBlockingReadback = true;
        config.physicsDesc.gravity = {0,0,0};
        config.physicsDesc.substeps = 1;
        config.physicsDesc.softInternalIterations = 1;
        engine::Runtime runtime;
        check(runtime.initialize(config), "Runtime failed");
        auto &world = runtime.getWorld();
        auto &physics = world.physicsWorld();
        auto create = [&](float x, bool reversed, bool fixedBase, float compliance) {
            const auto id = world.createEntity();
            engine::TransformComponent transform{};
            transform.worldTransform.position = {x,0,0};
            world.setTransform(id, transform);
            engine::SoftBodyComponent body{};
            body.source.kind = physics::SoftBodySourceKind::TetMesh;
            body.source.tetMesh.objectSpaceRestPositions = {{0,0,0},{1,0,0},{0,1,0},{0,0,1}};
            body.source.tetMesh.tetVertexIndices = reversed
                ? std::vector<std::uint32_t>{0,2,1,3} : std::vector<std::uint32_t>{0,1,2,3};
            if (fixedBase) body.source.tetMesh.staticParticleIndices = {0,1,2};
            body.edgeCompliance = 1e6f;
            body.volumeCompliance = compliance;
            body.material.contact.damping = 0;
            body.collisionMask = 0;
            check(world.setSoftBody(id,body), "Tet authoring failed");
            return id;
        };
        const auto crossing = create(0,true,true,1e6f);
        const auto doubleCrossing = create(4,false,false,1e6f);
        const auto translation = create(8,false,false,1e6f);
        const auto recovery = create(12,true,true,0);
        const auto compressed = create(16,false,true,1e6f);
        const auto pulledFlat = create(20,false,true,1e6f);
        // Two tets share the moving apex. Limiting that vertex alone while
        // accepting the other tet's full translation would invert its neighbor.
        // A separate region in the SAME body must keep its valid translation.
        const auto local = world.createEntity();
        engine::TransformComponent localTransform{};
        localTransform.worldTransform.position={24,0,0};world.setTransform(local,localTransform);
        engine::SoftBodyComponent localBody{};
        localBody.source.kind=physics::SoftBodySourceKind::TetMesh;
        localBody.source.tetMesh.objectSpaceRestPositions={
            {0,0,0},{1,0,0},{0,1,0},{0,0,1},{1,0,1},{0,1,1},{0,0,2},
            {4,0,0},{5,0,0},{4,1,0},{4,0,1}};
        localBody.source.tetMesh.tetVertexIndices={0,1,2,3,3,4,5,6,7,8,9,10};
        localBody.source.tetMesh.staticParticleIndices={0,1,2};
        localBody.edgeCompliance=1e6f;localBody.volumeCompliance=1e6f;
        localBody.material.contact.damping=0;localBody.collisionMask=0;
        check(world.setSoftBody(local,localBody),"Local motion fixture failed");
        // An intentionally incompatible attachment must not flatten a soft tet
        // after its elastic solve. The local barrier has to run after attachments.
        physics::AuthoredParticleDistanceConstraintState pin{};
        pin.particleA = {pulledFlat, physics::AuthoredParticleReferenceType::SoftBodyParticle, 3};
        pin.particleB = {pulledFlat, physics::AuthoredParticleReferenceType::SoftBodyParticle, 0};
        pin.restLength = 0; pin.compliance = 0; pin.oneWay = true;
        world.upsertParticleDistanceConstraint(pin);
        physics.ensureDerivedStateUpToDate();
        auto offset = [&](auto id) { return physics.tryGetSoftBody(id)->particleOffset; };
        const auto a=offset(crossing), b=offset(doubleCrossing), c=offset(translation), d=offset(recovery);
        auto set = [&](unsigned i, Diligent::float3 velocity, bool invert=false) {
            auto p=physics.particles().positionsInvMass[i];
            if(invert) p.z=-1;
            check(physics.syncParticleStateFromSimulation(i,p,p,{velocity.x,velocity.y,velocity.z,0}),
                  "Particle write failed");
        };
        set(a+3,{0,0,-180}); // Tip crosses the base in one step.
        set(b+1,{-180,0,0}); set(b+2,{0,-90,0}); // Positive end volume, inverted in between.
        for(unsigned i=0;i<4;++i) set(c+i,{.6f,.3f,.2f});
        const auto localOffset=offset(local);
        for(unsigned i=3;i<7;++i)set(localOffset+i,{0,0,-180});
        for(unsigned i=7;i<11;++i)set(localOffset+i,{.6f,.3f,.2f});
        set(d+3,{0,0,0},true); // No valid previous state: signed solver must recover it.
        const auto e = offset(compressed);
        auto flattened = physics.particles().positionsInvMass[e+3];
        flattened.z = .02f;
        check(physics.syncParticleStateFromSimulation(e+3, flattened, flattened, {0,0,0,0}),
              "Compressed tet initialization failed");
        physics.finalizeParticleWriteback();
        auto step = [&](unsigned i) {
            common::FrameContext f{}; f.deltaSeconds=1.f/60; f.frameIndex=i; f.timeSeconds=i/60.;
            runtime.prepare();
            check(runtime.uploadWorld() && runtime.stepPhysics(f), "Step failed");
            runtime.endFrame(f);
        };
        step(0);
        const auto &p=physics.particles().positionsInvMass;
        check(p[a+3].z>.009f && p[a+3].z<.99f, "Crossing was not safely shortened");
        check(p[b+1].x>4 && p[b+2].y>0, "Positive endpoint hid an intermediate inversion");
        check(std::abs(p[c].x-8.01f)<1e-4f, "Limiter affected an unrelated valid body");
        check(std::abs(p[localOffset+7].x-28.01f)<1e-4f,
              "A compressed element froze an unrelated region of the same body");
        for(const auto &tet:physics.softTets())
            if(tet.particleIndices.x>=localOffset)
                check(volume(p,tet)>0,"Independent limits inverted a shared-vertex neighbor");
        for(unsigned i=1;i<12;++i) step(i);
        check(p[d+3].z>0, "Signed-volume solver did not recover an inverted tet");
        check(p[e+3].z >= .099f,
              "Local barrier did not recover a near-flat compliant tet independently of stiffness");
        check(p[offset(pulledFlat)+3].z >= .099f,
              "An attachment overrode the final minimum-volume repair");
        for(const auto &tet:physics.softTets())
            check(volume(p,tet)>0, "Final tet inverted");
        CRESSIM_LOG_INFO("Signed-volume recovery and swept tetrahedron motion checks passed.\n");
        return 0;
    } catch(const std::exception &e) { CRESSIM_LOG_ERROR(e.what()); return 1; }
}
