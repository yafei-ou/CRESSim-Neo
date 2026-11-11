#include "engine/runtime.h"
#include "physics/particle_contact_eligibility.h"

#include <cmath>
#include <random>
#include <stdexcept>
#include <string>

using namespace cressim::neo::physics;
int main(int argc, char **argv)
{
    if (argc > 1 && std::string(argv[1]) == "--gpu")
    {
        using namespace cressim::neo;
        for (bool enabled : {false, true})
        {
            engine::RuntimeConfig config;
            config.physicsDesc.experimentalCudaBackend = true;
            config.physicsDesc.enableBlockingReadback = true;
            config.physicsDesc.gravity = {0, 0, 0};
            config.physicsDesc.defaultIterations = 4;
            engine::Runtime runtime;
            if (!runtime.initialize(config))
                throw std::runtime_error("Fallback runtime failed");
            auto &world = runtime.getWorld();
            for (unsigned i = 0; i < 2; ++i)
            {
                const auto entity = world.createEntity();
                engine::TransformComponent pose;
                pose.worldTransform.position = {i * .03f, 0, 0};
                world.setTransform(entity, pose);
                engine::SoftBodyComponent body;
                body.source.kind = SoftBodySourceKind::TetMesh;
                body.source.tetMesh.objectSpaceRestPositions = {
                    {0, 0, 0}, {.2f, 0, 0}, {0, .2f, 0}, {0, 0, .2f}};
                body.source.tetMesh.tetVertexIndices = {0, 1, 2, 3};
                body.particleRadius = .08f;
                body.selfCollisionEnabled = false;
                body.edgeCompliance = 1e6f;
                body.volumeCompliance = 1e6f;
                body.collisionMask = enabled ? ~0u : 0u;
                if (!world.setSoftBody(entity, body))
                    throw std::runtime_error("Fallback fixture failed");
            }
            auto &physics = world.physicsWorld();
            physics.ensureDerivedStateUpToDate();
            const auto initial = physics.particles().positionsInvMass;
            common::FrameContext frame;
            frame.deltaSeconds = 1.f / 60;
            for (unsigned i = 0; i < 6; ++i)
            {
                frame.frameIndex = i;
                runtime.prepare();
                if (!runtime.uploadWorld() || !runtime.stepPhysics(frame))
                    throw std::runtime_error("Fallback step failed");
                runtime.endFrame(frame);
            }
            double movement = 0;
            const auto &final = physics.particles().positionsInvMass;
            for (unsigned i = 0; i < initial.size(); ++i)
            {
                const auto d = final[i] - initial[i];
                movement += std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
            }
            if (!std::isfinite(movement) || (enabled ? movement < .005 : movement > 1e-5))
                throw std::runtime_error("Eligibility changed actual particle collision behavior");
        }
        return 0;
    }
    ParticleSoAHost p;
    constexpr unsigned count = 12;
    p.positionsInvMass.resize(count);
    p.environmentIndices.resize(count);
    p.phases.resize(count);
    p.collisionLayers.resize(count);
    p.collisionMasks.resize(count);
    p.particleKinds.resize(count);
    p.owningSoftBodyIndices.resize(count);
    std::vector<SoftBodyState> bodies(3);
    std::mt19937 rng(19);
    bool observedEmpty = false, observedContact = false;
    for (unsigned scenario = 0; scenario < 10000; ++scenario)
    {
        for (auto &b : bodies)
            b.fluidSurfaceCollisionEnabled = rng() % 2;
        for (unsigned i = 0; i < count; ++i)
        {
            p.environmentIndices[i] = rng() % 3;
            p.phases[i] = (rng() % 4) | ((rng() % 2) * 0x80000000u);
            p.collisionLayers[i] = 1u << (rng() % 4);
            p.collisionMasks[i] = rng() % 16;
            p.particleKinds[i] = rng() % 2;
            p.owningSoftBodyIndices[i] = p.particleKinds[i] ? ~0u : rng() % 4;
        }
        bool explicitPair = false;
        for (unsigned i = 0; i < count; ++i)
            for (unsigned j = i + 1; j < count; ++j)
            {
                if (p.environmentIndices[i] != p.environmentIndices[j] ||
                    !(p.collisionLayers[i] & p.collisionMasks[j]) ||
                    !(p.collisionLayers[j] & p.collisionMasks[i]))
                    continue;
                const bool fi = p.particleKinds[i] == 1, fj = p.particleKinds[j] == 1;
                if (fi && fj)
                    continue;
                const auto owner =
                    fi ? p.owningSoftBodyIndices[j] : (fj ? p.owningSoftBodyIndices[i] : ~0u);
                if (owner < bodies.size() && bodies[owner].fluidSurfaceCollisionEnabled)
                    continue;
                if (!fi && !fj && (p.phases[i] & 0x7fffffffu) == (p.phases[j] & 0x7fffffffu) &&
                    (!(p.phases[i] & 0x80000000u) || !(p.phases[j] & 0x80000000u)))
                    continue;
                explicitPair = true;
            }
        const bool possible = hasPotentialParticleContacts(p, bodies);
        if (explicitPair && !possible)
            throw std::runtime_error("A valid particle collision was culled");
        observedEmpty |= !possible;
        observedContact |= possible;
    }
    if (!observedEmpty || !observedContact)
        throw std::runtime_error("Missing eligibility coverage");
}
