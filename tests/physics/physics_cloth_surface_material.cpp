#include "../../examples/helpers/cloth_patch_geometry.h"
#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace cressim::neo;
namespace
{
void check(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}

struct Result
{
    std::array<Diligent::float4, 9> positions, velocities;
};

Result run(unsigned substeps)
{
    engine::RuntimeConfig config{};
    config.gpuDeviceDesc.enableValidation              = true;
    config.physicsDesc.gravity                         = {0, -2, 0};
    config.physicsDesc.substeps                        = substeps;
    config.physicsDesc.enableBlockingReadback          = true;
    config.physicsDesc.fluidSurfaceCollisionIterations = 4;
    engine::Runtime runtime;
    check(runtime.initialize(config), "Surface material test initialization failed");
    auto &world                        = runtime.getWorld();
    auto patch                         = examples::helpers::makeClothPatch(1, 1, 0, 2, 2);
    patch.source.staticParticleIndices = {0, 1, 2, 3};
    const auto mesh                    = runtime.getResources().registerMesh(patch.mesh);
    const auto material = runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{});
    std::array<common::EntityId, 9> fluids;
    for (unsigned i = 0; i < fluids.size(); ++i)
    {
        const auto cloth = world.createEntity();
        engine::TransformComponent transform{};
        // Separate fixtures along Z, not the sliding X axis. This avoids
        // float-position rounding dominating tiny final X velocities far from zero.
        transform.worldTransform.position = {0, 0, 4.0f * i};
        world.setTransform(cloth, transform);
        world.setMeshRenderer(cloth, engine::MeshRendererComponent{mesh, material, true});
        engine::SoftBodyComponent body{};
        body.source.kind                     = physics::SoftBodySourceKind::ClothMesh;
        body.source.clothMesh                = patch.source;
        body.fluidSurfaceCollisionEnabled    = true;
        body.fluidSurfaceContactOnly         = true;
        body.fluidReactionScale              = 1; // Must still be overridden.
        body.fluidPressureReactionScale      = 5;
        body.fluidSurfaceDrag                = i == 3 ? 6 : 0;
        body.fluidSurfaceAdhesion            = i >= 5 ? 3 : 0;
        body.fluidSurfaceAdhesionRange       = .5f;
        body.material.contact.friction       = i == 1 ? .5f : 0;
        body.material.contact.staticFriction = i == 1 ? .6f : 0;
        body.material.contact.restitution    = 0;
        body.material.contact.damping        = 0;
        check(world.setSoftBody(cloth, body), "Could not create surface test cloth");
        const auto roundTrip = world.tryGetSoftBody(cloth);
        check(roundTrip && roundTrip->fluidSurfaceDrag == body.fluidSurfaceDrag &&
                  roundTrip->fluidSurfaceAdhesion == body.fluidSurfaceAdhesion &&
                  roundTrip->fluidSurfaceAdhesionRange == .5f,
              "Surface settings lost in round-trip");

        fluids[i]                           = world.createEntity();
        transform.worldTransform.position.y = i < 4 ? .05f : .06f;
        if (i == 7) transform.worldTransform.position.y = .2f;
        if (i == 8) transform.worldTransform.position.y = -.06f;
        world.setTransform(fluids[i], transform);
        engine::FluidComponent fluid{};
        fluid.source.regularGrid.size                  = {.1f, .1f, .1f};
        fluid.source.regularGrid.targetParticleSpacing = .1f;
        fluid.particleRadius                           = .05f;
        fluid.particleMass                             = .05f;
        fluid.material.contact.friction                = .5f;
        fluid.material.contact.staticFriction          = .6f;
        fluid.material.contact.restitution             = 0;
        fluid.material.contact.damping                 = 0;
        fluid.material.viscosity                       = 0;
        fluid.material.cohesion                        = 0;
        fluid.material.surfaceTension                  = 0;
        fluid.material.vorticityConfinement            = 0;
        fluid.material.gravityScale                    = i < 2 ? 1 : 0;
        check(world.setFluid(fluids[i], fluid), "Could not create surface test blood");
    }
    auto &physics = world.physicsWorld();
    physics.ensureDerivedStateUpToDate();
    for (unsigned i = 0; i < fluids.size(); ++i)
    {
        const auto index = physics.tryGetFluid(fluids[i])->particleOffset;
        const auto p     = physics.particles().positionsInvMass[index];
        Diligent::float4 velocity{0, 0, 0, 0};
        if (i < 4) velocity.x = .3f;
        if (i == 4 || i == 5) velocity.y = .05f;
        if (i == 6) velocity.y = 1;
        if (i == 8) velocity.y = -.05f;
        check(physics.syncParticleStateFromSimulation(index, p, p, velocity),
              "Initial velocity failed");
    }
    physics.finalizeParticleWriteback();
    common::FrameContext frame{};
    frame.deltaSeconds = 1.0f / 60;
    for (unsigned step = 0; step < 60; ++step)
    {
        frame.frameIndex  = step;
        frame.timeSeconds = step / 60.0;
        runtime.prepare();
        check(runtime.uploadWorld() && runtime.stepPhysics(frame),
              "Surface material physics failed");
        runtime.endFrame(frame);
    }
    Result result{};
    for (unsigned i = 0; i < fluids.size(); ++i)
    {
        const auto index     = physics.tryGetFluid(fluids[i])->particleOffset;
        result.positions[i]  = physics.particles().positionsInvMass[index];
        result.velocities[i] = physics.particles().velocities[index];
        check(std::isfinite(result.positions[i].y) && std::isfinite(result.velocities[i].x),
              "Nonfinite cloth-fluid response");
    }
    CRESSIM_LOG_INFO("Surface test substeps=", substeps,
                     ": free/friction vx=", result.velocities[0].x, "/", result.velocities[1].x,
                     "; free/drag vx=", result.velocities[2].x, "/", result.velocities[3].x,
                     "; dry/wet y=", result.positions[4].y, "/", result.positions[5].y,
                     "; splash y=", result.positions[6].y, "; far y=", result.positions[7].y,
                     "; underside y=", result.positions[8].y, "\n");
    check(result.velocities[0].x > .25f && std::abs(result.velocities[1].x) < .02f,
          "Resting contact friction did not consume the position support load");
    check(result.velocities[2].x > .25f && std::abs(result.velocities[3].x) < .01f,
          "Surface drag did not slow unloaded sliding");
    check(result.positions[4].y > .095f && result.positions[5].y >= .048f &&
              result.positions[5].y < .06f,
          "Wetting did not retain a gently departing drop without penetrating cloth");
    check(result.positions[6].y > .5f, "Wetting prevented a genuine splash escaping");
    check(std::abs(result.positions[7].y - .2f) < .001f, "Wetting attracted distant blood");
    check(std::abs(result.positions[5].y + result.positions[8].y) < .001f,
          "Cloth wetting must work symmetrically on both sides");
    runtime.shutdown();
    return result;
}
} // namespace

int main()
{
    try
    {
        engine::World authoring;
        const auto entity = authoring.createEntity();
        engine::SoftBodyComponent body{};
        body.source.kind      = physics::SoftBodySourceKind::ClothMesh;
        body.source.clothMesh = examples::helpers::makeClothPatch(1, 1, 0, 2, 2).source;
        check(body.fluidSurfaceDrag == 0 && body.fluidSurfaceAdhesion == 0,
              "Surface interactions must be opt-in");
        body.fluidSurfaceDrag          = -1;
        body.fluidSurfaceAdhesion      = std::numeric_limits<float>::quiet_NaN();
        body.fluidSurfaceAdhesionRange = 100;
        check(authoring.setSoftBody(entity, body), "Parameter validation authoring failed");
        const auto normalized = authoring.tryGetSoftBody(entity);
        check(normalized && normalized->fluidSurfaceDrag == 0 &&
                  normalized->fluidSurfaceAdhesion == 0 &&
                  normalized->fluidSurfaceAdhesionRange == 1,
              "Invalid surface parameters were not normalized");
        const auto two                   = run(2);
        const auto four                  = run(4);
        const float expectedDragVelocity = .3f * std::exp(-6.0f);
        check(std::abs(two.velocities[3].x - expectedDragVelocity) < .0001f &&
                  std::abs(four.velocities[3].x - expectedDragVelocity) < .0001f,
              "Surface drag does not match its per-second relaxation rate");
        check(std::abs(two.velocities[3].x - four.velocities[3].x) < .0001f,
              "Surface drag changed materially with substep count");
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what());
        return 1;
    }
    CRESSIM_LOG_INFO("Cloth surface friction, drag and wetting checks passed.\n");
    return 0;
}
