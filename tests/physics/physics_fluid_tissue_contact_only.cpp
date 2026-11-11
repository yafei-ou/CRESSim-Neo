#include "../../examples/helpers/surgical_tissue_geometry.h"
#include "../../examples/helpers/blood_settings.h"
#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include <cmath>
#include <map>
#include <stdexcept>

int main()
{
    using namespace cressim::neo;
    auto check = [](bool ok, const char *message) {
        if (!ok) throw std::runtime_error(message);
    };
    try
    {
        const auto tubeBlood = examples::helpers::makeBloodGrid({3.6f, .2f, .1f});
        const auto poolBlood = examples::helpers::makeBloodGrid({2, .2f, 1.5f});
        check(tubeBlood.particleRadius == poolBlood.particleRadius &&
              tubeBlood.source.regularGrid.targetParticleSpacing == poolBlood.source.regularGrid.targetParticleSpacing &&
              tubeBlood.material.viscosity == .02f && poolBlood.material.viscosity == .02f &&
              tubeBlood.material.contact.damping == 0 && poolBlood.material.contact.damping == 0 &&
              tubeBlood.material.contact.friction == 0 && poolBlood.material.contact.friction == 0,
              "Tube and open pool must share blood settings");
        check(std::abs(tubeBlood.particleMass * 80 - 55 * 3.6f * .2f * .1f) < 1e-5f &&
              std::abs(poolBlood.particleMass * 748 - 33) < 1e-5f,
              "Shared blood preset changed requested volume mass");
        check((tubeBlood.collisionMask & 0x5u) == 0x5u && tubeBlood.collisionLayer == 0x2u,
              "Blood must collide with both vein and background tissue");
        const auto geometry =
            examples::helpers::makeSurgicalTissue({1, 0.3f, 1}, 0, "ContactOnlyTest");
        check(geometry.positions.size() == 27 && geometry.tetrahedra.size() == 48 * 4,
              "Unexpected tissue simulation resolution");
        check(geometry.fixed.size() == 9 && geometry.volume > 0, "Invalid tissue support/volume");
        std::map<std::pair<unsigned, unsigned>, unsigned> edges;
        for (unsigned i = 0; i < geometry.mesh.indices.size(); i += 3)
            for (unsigned j = 0; j < 3; ++j)
            {
                auto a = geometry.mesh.indices[i + j], b = geometry.mesh.indices[i + (j + 1) % 3];
                if (b < a) std::swap(a, b);
                ++edges[{a, b}];
            }
        for (const auto &edge : edges)
            check(edge.second == 2, "Tissue surface is not closed");

        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        config.physicsDesc.gravity = {0, 0, 0}; // Isolate blood contact from tissue's own weight.
        config.physicsDesc.enableBlockingReadback          = true;
        config.physicsDesc.substeps                        = 4;
        config.physicsDesc.fluidSurfaceCollisionIterations = 4;
        engine::Runtime runtime;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &world       = runtime.getWorld();
        const auto tissue = world.createEntity();
        world.setTransform(tissue, engine::TransformComponent{});
        // Surface contact uses the same triangle binding as the visible soft mesh.
        world.setMeshRenderer(tissue, engine::MeshRendererComponent{
            runtime.getResources().registerMesh(geometry.mesh),
            runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}), true});
        engine::SoftBodyComponent body{};
        check(!body.fluidSurfaceContactOnly,
              "Existing soft bodies must retain their original coupling");
        body.source.kind                             = physics::SoftBodySourceKind::TetMesh;
        body.source.tetMesh.objectSpaceRestPositions = geometry.positions;
        body.source.tetMesh.tetVertexIndices         = geometry.tetrahedra;
        body.source.tetMesh.staticParticleIndices    = geometry.fixed;
        body.particleRadius                          = .05f;
        body.particleMass                            = 1;
        body.edgeCompliance                          = .000008f;
        body.volumeCompliance                        = .000002f;
        body.fluidSurfaceCollisionEnabled            = true;
        body.fluidSurfaceContactOnly                 = true;
        body.collisionLayer = 0x4u;
        body.collisionMask = 0x2u | 0x8u;
        // Contact-only must override even these nonzero reaction settings.
        body.fluidReactionScale         = 1;
        body.fluidPressureReactionScale = 5;
        check(world.setSoftBody(tissue, body), "Tissue authoring failed");
        check(world.tryGetSoftBody(tissue)->fluidSurfaceContactOnly,
              "Contact-only flag did not round-trip");
        const auto blood = world.createEntity();
        engine::TransformComponent transform{};
        transform.worldTransform.position = {0, .32f, 0}; // Slightly overlaps the top at y=.3.
        world.setTransform(blood, transform);
        auto fluid = examples::helpers::makeBloodGrid({.09f, .09f, .09f});
        check(world.setFluid(blood, fluid), "Blood authoring failed");
        world.physicsWorld().ensureDerivedStateUpToDate();
        const auto initial = world.physicsWorld().particles().positionsInvMass;
        common::FrameContext frame{};
        frame.deltaSeconds = 1.0f / 60;
        for (unsigned i = 0; i < 24; ++i)
        {
            frame.frameIndex  = i;
            frame.timeSeconds = i / 60.0;
            runtime.prepare();
            check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Physics step failed");
            runtime.endFrame(frame);
        }
        const auto &particles = world.physicsWorld().particles();
        const auto *state     = world.physicsWorld().tryGetSoftBody(tissue);
        const auto *liquid    = world.physicsWorld().tryGetFluid(blood);
        check(state && liquid, "Missing final body state");
        float maximumMotion = 0;
        for (unsigned i = state->particleOffset; i < state->particleOffset + state->particleCount;
             ++i)
        {
            const auto &a = initial[i], &b = particles.positionsInvMass[i];
            const float d = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) +
                                      (a.z - b.z) * (a.z - b.z));
            check(std::isfinite(d), "Nonfinite tissue position");
            maximumMotion = std::max(maximumMotion, d);
        }
        const float bloodY = particles.positionsInvMass[liquid->particleOffset].y;
        CRESSIM_LOG_INFO("Contact-only test: blood y=", bloodY, ", tissue motion=", maximumMotion,
                         "\n");
        check(bloodY >= .340f, "Blood was not kept outside the tissue surface");
        check(maximumMotion < .0001f, "Blood moved contact-only tissue");
        runtime.shutdown();
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what());
        return 1;
    }
    CRESSIM_LOG_INFO("Contact-only tissue geometry, authoring and GPU collision checks passed.\n");
    return 0;
}
