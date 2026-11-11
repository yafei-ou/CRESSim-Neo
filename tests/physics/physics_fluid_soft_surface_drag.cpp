#include "common/logger.h"
#include "engine/runtime.h"
#include <array>
#include <cmath>
#include <stdexcept>

using namespace cressim::neo;
namespace
{
bool experimentalCuda = false;
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

std::array<Diligent::float4, 16> run(unsigned substeps, unsigned steps)
{
    engine::RuntimeConfig config{};
    config.gpuDeviceDesc.enableValidation = true;
    config.physicsDesc.gravity = {0, 0, 0};
    config.physicsDesc.substeps = substeps;
    config.physicsDesc.enableBlockingReadback = true;
    config.physicsDesc.experimentalCudaBackend = experimentalCuda;
    // Isolate contact velocity, without liquid-pressure or drop-shape forces.
    config.physicsDesc.fluid.constraintRelaxation = 0;
    config.physicsDesc.fluid.boundaryDeltaScale = 0;
    engine::Runtime runtime;
    check(runtime.initialize(config), "Drag runtime initialization failed");
    auto &world = runtime.getWorld();
    // Put the top face's centroid at the fluid start. Volumetric contact reuses
    // the pressure-sample search, so keep its samples within the fluid's reach.
    const std::vector<Diligent::float3> points{{-1, 0, -1}, {0, 0, 2}, {1, 0, -1}, {0, -1, 0}};
    graphics::MeshResourceDesc mesh;
    for (auto p : points)
    {
        graphics::MeshResourceDesc::Vertex vertex{};
        vertex.position = p;
        vertex.normal = {0, 1, 0};
        mesh.vertices.push_back(vertex);
    }
    mesh.indices = {0, 1, 2, 0, 3, 1, 1, 3, 2, 2, 3, 0};
    // Render surfaces use clockwise outward winding, also used for fluid contact.
    for (unsigned i = 0; i < mesh.indices.size(); i += 3)
        std::swap(mesh.indices[i + 1], mesh.indices[i + 2]);
    const auto meshId = runtime.getResources().registerMesh(mesh);
    const auto materialId = runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{});
    std::array<common::EntityId, 16> bodies, fluids;
    for (unsigned i = 0; i < bodies.size(); ++i)
    {
        bodies[i] = world.createEntity();
        engine::TransformComponent transform{};
        transform.worldTransform.position = {0, 0, 6.f * i};
        world.setTransform(bodies[i], transform);
        world.setMeshRenderer(bodies[i], engine::MeshRendererComponent{meshId, materialId, true});
        engine::SoftBodyComponent body{};
        body.source.kind = physics::SoftBodySourceKind::TetMesh;
        body.source.tetMesh.objectSpaceRestPositions = points;
        body.source.tetMesh.tetVertexIndices = {0, 2, 1, 3};
        if (i != 4 && i != 5 && i != 12 && i != 13)
            body.source.tetMesh.staticParticleIndices = {0, 1, 2, 3};
        body.particleMass = .2f;
        body.particleRadius = .02f;
        body.fluidSurfaceCollisionEnabled = true;
        body.fluidReactionScale = i == 5 || i == 13 ? 0 : 1;
        body.fluidPressureReactionScale = 0;
        body.fluidSurfaceDrag = i == 0 || (i >= 7 && i != 15) ? 0 : (i == 6 ? 100000.f : 6.f);
        body.fluidSurfaceAdhesion = i >= 8 ? (i == 14 ? 100000.f : 1.f) : 0;
        body.fluidSurfaceAdhesionRange = i == 11 ? 0 : .5f;
        body.material.contact.friction = 0;
        body.material.contact.staticFriction = 0;
        body.material.contact.restitution = 0;
        body.material.contact.damping = 0;
        check(world.setSoftBody(bodies[i], body), "Drag body authoring failed");
        fluids[i] = world.createEntity();
        transform.worldTransform.position.y = i == 2 ? .15f : .05f;
        if (i >= 7) transform.worldTransform.position.y = i == 10 ? .15f : .06f;
        world.setTransform(fluids[i], transform);
        engine::FluidComponent fluid{};
        fluid.source.regularGrid.size = {.1f, .1f, .1f};
        fluid.source.regularGrid.targetParticleSpacing = .1f;
        fluid.particleRadius = .05f;
        fluid.particleMass = .05f;
        fluid.material.contact.friction = 0;
        fluid.material.contact.staticFriction = 0;
        fluid.material.contact.restitution = 0;
        fluid.material.contact.damping = 0;
        fluid.material.viscosity = 0;
        fluid.material.cohesion = 0;
        fluid.material.surfaceTension = 0;
        check(world.setFluid(fluids[i], fluid), "Drag fluid authoring failed");
    }
    auto &physics = world.physicsWorld();
    physics.ensureDerivedStateUpToDate();
    auto velocity = [&](unsigned id, Diligent::float4 v) {
        const auto p = physics.particles().positionsInvMass[id];
        check(physics.syncParticleStateFromSimulation(id, p, p, v), "Drag velocity initialization failed");
    };
    for (unsigned i = 0; i < bodies.size(); ++i)
    {
        velocity(physics.tryGetFluid(fluids[i])->particleOffset,
                 {i == 4 || i == 5 ? .5f : .3f, i == 3 ? 1.f : 0.f, 0, 0});
        if (i >= 7)
            velocity(physics.tryGetFluid(fluids[i])->particleOffset,
                     {i == 15 ? .3f : 0.f,
                      i == 9 ? 1.f : (i == 7 || i == 8 || i == 11 ? .05f : 0.f), 0, 0});
        if (i == 4 || i == 5)
        {
            const auto *body = physics.tryGetSoftBody(bodies[i]);
            for (unsigned j = 0; j < body->particleCount; ++j)
                velocity(body->particleOffset + j, {.2f, 0, 0, 0});
        }
    }
    physics.finalizeParticleWriteback();
    common::FrameContext frame{};
    frame.deltaSeconds = 1.f / 60;
    for (unsigned step = 0; step < steps; ++step)
    {
        frame.frameIndex = step;
        frame.timeSeconds = step / 60.;
        runtime.prepare();
        check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Drag physics failed");
        runtime.endFrame(frame);
    }
    std::array<Diligent::float4, 16> result;
    std::array<float, 16> heights;
    for (unsigned i = 0; i < result.size(); ++i)
    {
        result[i] = physics.particles().velocities[physics.tryGetFluid(fluids[i])->particleOffset];
        heights[i] = physics.particles().positionsInvMass[physics.tryGetFluid(fluids[i])->particleOffset].y;
    }
    const float expected = .3f * std::exp(-6.f * steps / 60.f);
    CRESSIM_LOG_INFO("Drag diagnostics: free=", result[0].x, ", drag=", result[1].x,
                     ", expected=", expected, ", moving=", result[5].x,
                     ", large=", result[6].x, "\n");
    check(std::abs(result[0].x - .3f) < .0002f, "Zero drag changed old sliding");
    check(std::abs(result[1].x - expected) < .0002f, "Resting volumetric drag rate incorrect");
    check(std::abs(result[2].x - .3f) < .0002f, "Drag affected distant blood");
    check(std::abs(result[3].y - 1) < .0002f, "Drag cancelled outward normal motion");
    check(std::abs(result[5].x - (.2f + expected)) < .001f, "Drag not relative to moving surface");
    check(std::abs(result[6].x) < .0002f, "Large drag overshot or failed to stop sliding");
    check(std::abs(heights[10] - .15f) < .0001f && std::abs(result[10].y) < .0001f,
          "Wetting attracted distant blood");
    check(std::abs(heights[11] - heights[7]) < .0001f,
          "Zero adhesion range did not disable wetting");
    check(heights[14] >= .0499f, "Strong wetting pulled blood through the surface");
    if (steps > 1)
    {
        check(heights[8] >= .049f && heights[8] < heights[7] - .005f,
              "Weak wetting failed to retain a gently departing drop");
        check(heights[9] > .5f, "Wetting stopped a fast splash escaping");
    }
    if (steps == 1)
    {
        check(std::abs(result[15].x - .3f) < .0001f && result[15].y < 0,
              "Wetting reach incorrectly applied sliding drag without contact");
        float momentum = .05f * result[12].y;
        float wallMomentum = 0;
        for (unsigned fixture : {12u, 13u})
        {
            const auto *body = physics.tryGetSoftBody(bodies[fixture]);
            for (unsigned j = 0; j < body->particleCount; ++j)
            {
                const float vy = physics.particles().velocities[body->particleOffset + j].y;
                if (fixture == 12) wallMomentum += .2f * vy;
                else check(std::abs(vy) < .0001f, "Zero wetting reaction moved tissue");
            }
        }
        check(result[12].y < 0 && wallMomentum > 0 && std::abs(momentum + wallMomentum) < .00001f,
              "Wetting did not exchange equal and opposite momentum");
    }
    for (unsigned fixture : {4u, 5u})
    {
        const auto *body = physics.tryGetSoftBody(bodies[fixture]);
        float momentum = .05f * result[fixture].x;
        for (unsigned j = 0; j < body->particleCount; ++j)
        {
            const auto v = physics.particles().velocities[body->particleOffset + j];
            momentum += .2f * v.x;
            if (fixture == 5) check(std::abs(v.x - .2f) < .0002f, "Zero reaction moved the wall");
        }
        if (fixture == 4 && steps == 1)
        {
            check(std::abs(momentum - (.05f * .5f + .8f * .2f)) < .0001f,
                  "Two-way drag did not conserve momentum");
            check(result[4].x < .5f && result[4].x > .2f, "Two-way drag did not resist sliding");
        }
    }
    CRESSIM_LOG_INFO("Volumetric drag: substeps=", substeps, ", steps=", steps,
                     ", stationary vx=", result[1].x, ", moving vx=", result[5].x, "\n");
    runtime.shutdown();
    return result;
}
}
int main(int argc, char **argv)
{
    experimentalCuda=argc>1 && std::string(argv[1])=="--experimental-cuda";
    try
    {
        run(1, 1);
        const auto a = run(2, 30), b = run(4, 30);
        check(std::abs(a[1].x - b[1].x) < .0002f, "Substeps changed the drag rate");
    }
    catch (const std::exception &e) { CRESSIM_LOG_ERROR(e.what()); return 1; }
    return 0;
}
