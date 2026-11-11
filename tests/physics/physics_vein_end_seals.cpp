#include "../../examples/helpers/vein_end_seals.h"
#include "../../examples/helpers/blood_settings.h"
#include "engine/runtime.h"
#include "common/logger.h"
#include <cmath>
#include <numeric>
#include <stdexcept>

using namespace cressim::neo;
int main()
{
    auto check = [](bool ok, const char *message) { if (!ok) throw std::runtime_error(message); };
    try
    {
        engine::RuntimeConfig config{};
        config.physicsDesc.gravity = {0, 0, 0};
        config.physicsDesc.substeps = 4;
        config.physicsDesc.enableBlockingReadback = true;
        config.physicsDesc.fluid.constraintRelaxation = 0;
        config.physicsDesc.fluid.boundaryDeltaScale = 0;
        engine::Runtime runtime;
        check(runtime.initialize(config), "Seal test initialization failed");
        auto &world = runtime.getWorld();
        const auto vein = world.createEntity();
        world.setTransform(vein, engine::TransformComponent{});
        engine::SoftBodyComponent body{};
        body.source.kind = physics::SoftBodySourceKind::TetMesh;
        auto &mesh = body.source.tetMesh;
        for (unsigned a = 0; a < 2; ++a)
            for (unsigned layer = 0; layer < 2; ++layer)
                for (unsigned r = 0; r < 12; ++r)
                {
                    const float angle = 6.28318530718f * r / 12;
                    const float radius = .2f + .1f * layer;
                    mesh.objectSpaceRestPositions.push_back({a ? .5f : -.5f,
                        radius * std::cos(angle), radius * std::sin(angle)});
                }
        auto tet = [&](unsigned a, unsigned b, unsigned c, unsigned d) {
            const auto &p = mesh.objectSpaceRestPositions;
            if (Diligent::dot(Diligent::cross(p[b]-p[a], p[c]-p[a]), p[d]-p[a]) < 0)
                std::swap(b,c);
            mesh.tetVertexIndices.insert(mesh.tetVertexIndices.end(), {a,b,c,d});
        };
        for (unsigned r=0; r<12; ++r)
        {
            const unsigned n=(r+1)%12;
            tet(r,24+r,24+n,36+n); tet(r,24+n,n,36+n);
            tet(r,n,12+n,36+n); tet(r,12+n,12+r,36+n);
            tet(r,12+r,36+r,36+n); tet(r,36+r,24+r,36+n);
        }
        mesh.staticParticleIndices.resize(48);
        std::iota(mesh.staticParticleIndices.begin(), mesh.staticParticleIndices.end(), 0);
        check(world.setSoftBody(vein, body), "Seal tube authoring failed");
        const auto seals = examples::helpers::authorVeinEndSeals(world, runtime.getResources(), vein, 1, 1, 12);
        for (auto entity : seals)
        {
            const auto seal = world.tryGetSoftBody(entity);
            check(seal && seal->source.clothMesh.objectSpaceRestPositions.size()==13 &&
                  seal->source.clothMesh.triangles.size()==12, "Incorrect seal topology");
            check(seal->fluidSurfaceContactOnly && seal->fluidReactionScale==0,
                  "Blood must not open the clamp-effect seal");
        }
        std::array<common::EntityId, 2> fluids;
        for (unsigned i=0; i<2; ++i)
        {
            fluids[i]=world.createEntity();
            engine::TransformComponent transform{};
            transform.worldTransform.position={i ? .3f : -.3f,0,0};
            world.setTransform(fluids[i], transform);
            auto fluid=examples::helpers::makeBloodGrid({.09f,.09f,.09f});
            fluid.material.viscosity=0; fluid.material.cohesion=0; fluid.material.surfaceTension=0;
            check(world.setFluid(fluids[i],fluid), "Seal blood authoring failed");
        }
        auto &physics=world.physicsWorld();
        physics.ensureDerivedStateUpToDate();
        check(physics.particleDistanceConstraintSnapshot().size()==24, "Seal rim pins missing");
        for (unsigned i=0;i<2;++i)
        {
            const auto index=physics.tryGetFluid(fluids[i])->particleOffset;
            const auto p=physics.particles().positionsInvMass[index];
            check(physics.syncParticleStateFromSimulation(index,p,p,{i ? 1.f : -1.f,0,0,0}),
                  "Seal launch velocity failed");
        }
        physics.finalizeParticleWriteback();
        common::FrameContext frame{};
        frame.deltaSeconds=1.f/60;
        for (unsigned step=0;step<60;++step)
        {
            frame.frameIndex=step; frame.timeSeconds=step/60.;
            runtime.prepare();
            check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Seal physics failed");
            runtime.endFrame(frame);
            for (unsigned i=0;i<2;++i)
            {
                const auto index=physics.tryGetFluid(fluids[i])->particleOffset;
                const auto p=physics.particles().positionsInvMass[index];
                check(std::isfinite(p.x) && std::abs(p.x)<.49f, "Blood escaped sealed tube end");
            }
        }
        for (auto entity : fluids)
        {
            const auto index=physics.tryGetFluid(entity)->particleOffset;
            check(std::abs(physics.particles().positionsInvMass[index].x)>.43f,
                  "Test particle did not reach the end seal");
            check(std::abs(physics.particles().velocities[index].x)<.01f,
                  "Seal did not stop outward blood motion");
        }
        runtime.shutdown();
    }
    catch(const std::exception &e) { CRESSIM_LOG_ERROR(e.what()); return 1; }
    return 0;
}
