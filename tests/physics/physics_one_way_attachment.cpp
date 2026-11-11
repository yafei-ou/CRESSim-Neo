#include "../../examples/helpers/vein_groove_geometry.h"
#include "common/logger.h"
#include "engine/runtime.h"
#include <cmath>
#include <stdexcept>

using namespace cressim::neo;
namespace
{
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
}

int main()
{
    try
    {
        const Diligent::float3 center{0, 3.65f, 0};
        const auto groove = examples::helpers::makeVeinGroove(6, .5f, 16, 12, center);
        check(groove.attachments.size() == 85, "Must attach the complete five-row rear curve along the vein");
        check(groove.rearClearances.size()==51,"Groove transition clearance is incomplete");
        unsigned endAttachments = 0;
        for (const auto &a : groove.attachments)
        {
            const float angle = 6.28318530718f * a.z / 12;
            const auto expected = center + Diligent::float3{-3 + 6.0f * a.y / 16,
                .5f * std::cos(angle), .5f * std::sin(angle)};
            check(Diligent::length(expected - groove.cloth.source.objectSpaceRestPositions[a.x]) < 1e-5f,
                  "Cloth/vein rest anchors disagree");
            if (a.y == 0 || a.y == 16) ++endAttachments;
        }
        check(endAttachments == 10, "Both vein ends must follow cloth");
        // Check the actual straight collision edges, not just their vertices.
        // The groove must stay outside the lumen plus one blood particle radius.
        constexpr unsigned columns = 19;
        check(groove.cloth.source.objectSpaceRestPositions[columns+9].z>center.z+.5f,
              "Lower background panel still ramps forward underneath the vein");
        for (unsigned row = 2; row < 10; ++row)
            for (unsigned sample = 0; sample <= 40; ++sample)
            {
                const auto a = groove.cloth.source.objectSpaceRestPositions[row * columns + 9] - center;
                const auto b = groove.cloth.source.objectSpaceRestPositions[(row + 1) * columns + 9] - center;
                const auto p = a + (b - a) * (sample / 40.0f);
                check(std::sqrt(p.y * p.y + p.z * p.z) > .39f,
                      "Background collision surface crosses the vein lumen");
            }
        for (const auto &v : groove.cloth.mesh.vertices)
            check(std::isfinite(v.normal.x) && std::isfinite(v.normal.y) && std::isfinite(v.normal.z),
                  "Invalid groove mesh normal");

        // Resizing must preserve the embedded fraction, not bury the tube.
        for (const float radius : {.15f, .30f, .50f})
        {
            const auto scaled = examples::helpers::makeVeinGroove(6, radius, 16, 12, center);
            check(scaled.attachments.size() == 85, "Scaled vein lost attachments");
            const float planeZ = scaled.cloth.source.objectSpaceRestPositions[3 * columns].z;
            check(std::abs((center.z + radius - planeZ) / (2 * radius) - .33f) < 1e-5f,
                  "Resizing changed the embedded diameter fraction");
            for (const auto &a : scaled.attachments)
            {
                const float angle = 6.28318530718f * a.z / 12;
                const auto expected = center + Diligent::float3{-3 + 6.0f * a.y / 16,
                    radius * std::cos(angle), radius * std::sin(angle)};
                check(Diligent::length(expected - scaled.cloth.source.objectSpaceRestPositions[a.x]) < 1e-5f,
                      "Scaled vein anchors disagree");
            }
        }
        check(.05f + .05f < (.30f * .34f / .50f) * std::cos(3.14159265359f / 12),
              "Blood spawn intersects the narrow vein wall");

        engine::Runtime runtime;
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.enableValidation = true;
        config.physicsDesc.gravity = {0, 0, 0};
        config.physicsDesc.substeps = 4;
        config.physicsDesc.softInternalIterations = 6;
        config.physicsDesc.enableBlockingReadback = true;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &world = runtime.getWorld();
        auto &physics = world.physicsWorld();
        auto create = [&](float z) {
            auto id = world.createEntity();
            engine::TransformComponent transform{};
            transform.worldTransform.position = {0, 0, z};
            world.setTransform(id, transform);
            engine::SoftBodyComponent body{};
            body.source.kind = physics::SoftBodySourceKind::ClothMesh;
            body.source.clothMesh = examples::helpers::makeClothPatch(.2f, .2f, 0, 2, 2).source;
            body.collisionMask = 0;
            body.material.contact.damping = 0;
            check(world.setSoftBody(id, body), "Could not create attachment fixture");
            return id;
        };
        const auto follower = create(0), driver = create(0), control = create(4);
        for (unsigned i = 0; i < 4; ++i)
        {
            physics::AuthoredParticleDistanceConstraintState link{};
            link.particleA = {follower, physics::AuthoredParticleReferenceType::SoftBodyParticle, i};
            link.particleB = {driver, physics::AuthoredParticleReferenceType::SoftBodyParticle, i};
            link.compliance = .00002f;
            link.oneWay = true;
            world.upsertParticleDistanceConstraint(link);
        }
        physics.ensureDerivedStateUpToDate();
        unsigned resolvedCount = 0;
        for (const auto &edge : physics.distanceConstraints()) if (edge.oneWay) ++resolvedCount;
        check(resolvedCount == 4, "One-way setting was lost during authoring");
        auto toggle = physics.particleDistanceConstraintSnapshot().front();
        toggle.oneWay = false;
        world.upsertParticleDistanceConstraint(toggle);
        physics.ensureDerivedStateUpToDate();
        resolvedCount = 0;
        for (const auto &edge : physics.distanceConstraints()) if (edge.oneWay) ++resolvedCount;
        check(resolvedCount == 3, "Incremental authoring did not update one-way flag");
        toggle.oneWay = true;
        world.upsertParticleDistanceConstraint(toggle);
        physics.ensureDerivedStateUpToDate();
        const auto aOffset = physics.tryGetSoftBody(follower)->particleOffset;
        const auto bOffset = physics.tryGetSoftBody(driver)->particleOffset;
        const auto cOffset = physics.tryGetSoftBody(control)->particleOffset;
        for (auto offset : {aOffset, bOffset, cOffset})
            for (unsigned i = 0; i < 4; ++i)
            {
                const auto p = physics.particles().positionsInvMass[offset + i];
                check(p.w > 0, "Attachment must not freeze either body");
                check(physics.syncParticleStateFromSimulation(offset + i, p, p,
                    {offset == aOffset ? -.5f : .4f, .1f, 0, 0}), "Could not initialize velocity");
            }
        physics.finalizeParticleWriteback();
        common::FrameContext frame{};
        frame.deltaSeconds = 1.0f / 60;
        for (unsigned i = 0; i < 30; ++i)
        {
            frame.frameIndex = i;
            frame.timeSeconds = i / 60.0;
            runtime.prepare();
            check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Attachment physics failed");
            runtime.endFrame(frame);
        }
        const auto &p = physics.particles().positionsInvMass;
        check(p[bOffset].x > -.1f, "Driver fixture did not actually move");
        for (unsigned i = 0; i < 4; ++i)
        {
            check(std::abs(p[bOffset + i].x - p[cOffset + i].x) < 1e-4f &&
                  std::abs(p[bOffset + i].y - p[cOffset + i].y) < 1e-4f,
                  "Follower sent a reaction back into driver");
            check(std::abs(p[aOffset + i].x - p[bOffset + i].x) < .02f,
                  "Follower did not track the moving cloth");
            check(p[aOffset + i].w > 0, "Follower became a fixed particle");
        }
        CRESSIM_LOG_INFO("Vein groove and GPU one-way attachment checks passed.");
        return 0;
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR("One-way attachment test: ", error.what());
        return 1;
    }
}
