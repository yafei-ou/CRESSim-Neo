#include "../../examples/helpers/cloth_patch_geometry.h"
#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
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

void testAuthoring()
{
    physics::PhysicsWorld world;
    const auto patch = examples::helpers::makeClothPatch(1, 1, .15f);
    physics::SoftBodyState body{};
    body.entityId         = 1;
    body.source.kind      = physics::SoftBodySourceKind::ClothMesh;
    body.source.clothMesh = patch.source;
    body.edgeCompliance   = .0001f;
    check(world.upsertSoftBody(body), "Cloth authoring failed");
    world.ensureDerivedStateUpToDate();
    check(world.particles().size() == 45, "Unexpected cloth point count");
    check(world.softEdges().size() == 108, "Cloth edges must be unique");
    check(world.softBends().size() == 84, "Expected a bend at each shared triangle edge");
    check(world.softTets().empty(), "Cloth must not have volume constraints");
    check(world.tryGetSoftBody(1)->boundaryFaces.size() == 64, "Missing cloth contact triangles");
    for (const auto &bend : world.softBends())
        check(bend.particle3 < 45 && std::isfinite(bend.restAngle), "Invalid cloth hinge");
    body.edgeCompliance = .0002f; // Constraint-only rebuild must retain all hinges.
    check(world.upsertSoftBody(body), "Cloth property update failed");
    check(world.softBends().size() == 84 && world.softEdges()[0].compliance == .0002f,
          "Runtime constraint rebuild lost cloth constraints");
    auto invalid = body;
    invalid.source.clothMesh.triangles.push_back(invalid.source.clothMesh.triangles[0]);
    check(!world.upsertSoftBody(invalid), "Duplicate cloth triangles accepted");
    invalid = body;
    std::swap(invalid.source.clothMesh.triangles[0].x, invalid.source.clothMesh.triangles[0].y);
    check(!world.upsertSoftBody(invalid), "Inconsistent cloth winding accepted");
    invalid                                 = body;
    invalid.source.clothMesh.triangles[0].x = 9999;
    check(!world.upsertSoftBody(invalid), "Out-of-range cloth vertex accepted");
    invalid                                 = body;
    invalid.source.clothMesh.bendCompliance = std::numeric_limits<float>::quiet_NaN();
    check(!world.upsertSoftBody(invalid), "Nonfinite bend compliance accepted");
    invalid = body;
    invalid.source.clothMesh.objectSpaceRestPositions[0] =
        invalid.source.clothMesh.objectSpaceRestPositions[1];
    check(!world.upsertSoftBody(invalid), "Degenerate cloth triangle accepted");
    check(world.softBends().size() == 84, "Invalid authoring damaged existing cloth");
}

common::EntityId addCloth(engine::Runtime &runtime, float x, unsigned resolution = 2)
{
    auto &world       = runtime.getWorld();
    const auto patch  = examples::helpers::makeClothPatch(.5f, .5f, 0, resolution, resolution);
    const auto entity = world.createEntity();
    engine::TransformComponent transform{};
    transform.worldTransform.position = {x, 0, 0};
    world.setTransform(entity, transform);
    world.setMeshRenderer(
        entity,
        engine::MeshRendererComponent{
            runtime.getResources().registerMesh(patch.mesh),
            runtime.getResources().registerMaterial(graphics::MaterialResourceDesc{}), true});
    engine::SoftBodyComponent body{};
    body.source.kind                     = physics::SoftBodySourceKind::ClothMesh;
    body.source.clothMesh                = patch.source;
    body.source.clothMesh.bendCompliance = .001f;
    body.edgeCompliance                  = .00001f;
    body.particleMass                    = 1;
    body.particleRadius                  = .05f;
    body.selfCollisionEnabled            = false;
    body.fluidSurfaceCollisionEnabled    = true;
    body.fluidSurfaceContactOnly         = true;
    // Nonzero scales must still be overridden by the one-way mode.
    body.fluidReactionScale         = 1;
    body.fluidPressureReactionScale = 5;
    body.fluidSurfaceDrag = 6;
    body.fluidSurfaceAdhesion = 3;
    check(world.setSoftBody(entity, body), "GPU cloth authoring failed");
    return entity;
}

common::EntityId addBlood(engine::World &world, float x, float y)
{
    const auto entity = world.createEntity();
    engine::TransformComponent transform{};
    transform.worldTransform.position = {x, y, 0};
    world.setTransform(entity, transform);
    engine::FluidComponent fluid{};
    fluid.source.regularGrid.size                  = {.1f, .1f, .1f};
    fluid.source.regularGrid.targetParticleSpacing = .1f;
    fluid.particleRadius                           = .05f;
    fluid.particleMass                             = .05f;
    fluid.material.viscosity                       = 0;
    check(world.setFluid(entity, fluid), "Blood authoring failed");
    return entity;
}

void testGpu()
{
    engine::RuntimeConfig config{};
    config.gpuDeviceDesc.enableValidation              = true;
    config.physicsDesc.gravity                         = {0, 0, 0};
    config.physicsDesc.enableBlockingReadback          = true;
    config.physicsDesc.substeps                        = 4;
    config.physicsDesc.softInternalIterations          = 12;
    config.physicsDesc.fluidSurfaceCollisionIterations = 4;
    engine::Runtime runtime;
    check(runtime.initialize(config), "Runtime initialization failed");
    auto &world              = runtime.getWorld();
    const auto aboveCloth    = addCloth(runtime, 0);
    const auto belowCloth    = addCloth(runtime, 4);
    const auto aboveBlood    = addBlood(world, 0, .12f);
    const auto belowBlood    = addBlood(world, 4, -.12f);
    const auto attachedCloth = addCloth(runtime, 8, 3);
    const auto support       = world.createEntity();
    engine::TransformComponent supportTransform{};
    supportTransform.worldTransform.position = {8, 0, 0};
    world.setTransform(support, supportTransform);
    engine::RigidBodyComponent supportBody{};
    supportBody.bodyType    = physics::RigidBodyType::Static;
    supportBody.inverseMass = 0;
    world.setRigidBody(support, supportBody);
    const auto patch = examples::helpers::makeClothPatch(.5f, .5f, 0, 3, 3);
    for (const auto index : patch.attachmentIndices)
    {
        physics::AuthoredRigidParticleAttachmentConstraintState attachment{};
        attachment.particle.entityId = attachedCloth;
        attachment.particle.type     = physics::AuthoredParticleReferenceType::SoftBodyParticle;
        attachment.particle.localParticleIndex = index;
        attachment.rigidBodyEntityId           = support;
        attachment.localAnchor                 = patch.source.objectSpaceRestPositions[index];
        attachment.compliance                  = 1e-7f;
        check(world.upsertRigidParticleAttachmentConstraint(attachment), "Cloth attachment failed");
    }

    // Identical hinges: three fixed vertices and a fourth initially folded up.
    // Edge lengths alone cannot unfold this configuration.
    common::EntityId hinges[2];
    for (unsigned h = 0; h < 2; ++h)
    {
        hinges[h] = world.createEntity();
        engine::TransformComponent transform{};
        transform.worldTransform.position = {12.0f + 4 * h, 0, 0};
        world.setTransform(hinges[h], transform);
        engine::SoftBodyComponent body{};
        body.source.kind                               = physics::SoftBodySourceKind::ClothMesh;
        body.source.clothMesh.objectSpaceRestPositions = {
            {-.5f, 0, 0}, {.5f, 0, 0}, {0, 0, 1}, {0, 0, -1}};
        body.source.clothMesh.triangles             = {{0, 2, 1}, {0, 1, 3}};
        body.source.clothMesh.staticParticleIndices = {0, 1, 2};
        body.source.clothMesh.bendCompliance        = h == 0 ? 0.000001f : 100.0f;
        body.edgeCompliance                         = .000001f;
        body.selfCollisionEnabled                   = false;
        body.material.contact.damping               = 10;
        check(world.setSoftBody(hinges[h], body), "Hinge authoring failed");
    }
    auto &physics = world.physicsWorld();
    physics.ensureDerivedStateUpToDate();
    const auto initial = physics.particles().positionsInvMass;
    for (const auto hinge : hinges)
    {
        const auto index = physics.tryGetSoftBody(hinge)->particleOffset + 3;
        auto p           = initial[index];
        p.y              = .4f;
        p.z              = -std::sqrt(1.0f - p.y * p.y);
        check(physics.syncParticleStateFromSimulation(index, p, p, {0, 0, 0, 0}),
              "Could not initialize folded hinge");
    }
    for (const auto fluid : {aboveBlood, belowBlood})
    {
        const auto index = physics.tryGetFluid(fluid)->particleOffset;
        const auto p     = initial[index];
        check(physics.syncParticleStateFromSimulation(index, p, p,
                                                      {0, fluid == aboveBlood ? -.2f : .2f, 0, 0}),
              "Could not initialize approaching blood");
    }
    physics.finalizeParticleWriteback();
    common::FrameContext frame{};
    frame.deltaSeconds = 1.0f / 60;
    for (unsigned step = 0; step < 120; ++step)
    {
        // Move the support smoothly during the first second, then hold it.
        supportTransform.worldTransform.position.x = 8 + .2f * std::min(step, 60u) / 60.0f;
        world.setTransform(support, supportTransform);
        frame.frameIndex  = step;
        frame.timeSeconds = step / 60.0;
        runtime.prepare();
        check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Cloth GPU step failed");
        runtime.endFrame(frame);
    }
    const auto &positions = physics.particles().positionsInvMass;
    for (const auto &p : positions)
        check(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z),
              "Nonfinite GPU result");
    const auto upperY = positions[physics.tryGetFluid(aboveBlood)->particleOffset].y;
    const auto lowerY = positions[physics.tryGetFluid(belowBlood)->particleOffset].y;
    check(upperY >= .045f && upperY < .15f && lowerY <= -.045f && lowerY > -.15f,
          "Cloth must stop approaching blood on both sides without launching it");
    for (const auto entity : {aboveCloth, belowCloth})
    {
        const auto *body = physics.tryGetSoftBody(entity);
        for (unsigned i = body->particleOffset; i < body->particleOffset + body->particleCount; ++i)
            check(Diligent::length(positions[i] - initial[i]) < .0001f,
                  "Blood deformed one-way cloth");
    }
    const auto attachedOffset = physics.tryGetSoftBody(attachedCloth)->particleOffset;
    for (const auto index : patch.attachmentIndices)
        check(std::abs(positions[attachedOffset + index].x - initial[attachedOffset + index].x -
                       .2f) < .02f,
              "Attachment did not follow its moved support");
    check(positions[attachedOffset + 4].x > initial[attachedOffset + 4].x + .15f,
          "Stretch constraints did not pull the free cloth center");
    const auto stiffY = positions[physics.tryGetSoftBody(hinges[0])->particleOffset + 3].y;
    const auto weakY  = positions[physics.tryGetSoftBody(hinges[1])->particleOffset + 3].y;
    CRESSIM_LOG_INFO("Cloth GPU: blood y=", upperY, "/", lowerY, "; stiff/weak hinge y=", stiffY,
                     "/", weakY, "\n");
    check(std::abs(stiffY) < .03f && weakY > .30f,
          "Dihedral bending did not unfold the stiff hinge");
    // A rigid robot-like sphere must still deform the free cloth center.
    const auto pusher = world.createEntity();
    engine::TransformComponent pusherTransform{};
    pusherTransform.worldTransform.position = {8.2f, .12f, 0};
    world.setTransform(pusher, pusherTransform);
    engine::RigidBodyComponent pusherBody{};
    pusherBody.bodyType    = physics::RigidBodyType::Static;
    pusherBody.inverseMass = 0;
    world.setRigidBody(pusher, pusherBody);
    engine::ColliderComponent collider{};
    collider.shapeType   = physics::ColliderShapeType::Sphere;
    collider.shapeParams = {.20f, 0, 0, 0};
    world.addCollider(pusher, collider);
    for (unsigned step = 120; step < 180; ++step)
    {
        frame.frameIndex  = step;
        frame.timeSeconds = step / 60.0;
        runtime.prepare();
        check(runtime.uploadWorld() && runtime.stepPhysics(frame), "Rigid-cloth step failed");
        runtime.endFrame(frame);
    }
    const auto center = physics.tryGetSoftBody(attachedCloth)->particleOffset + 4;
    CRESSIM_LOG_INFO("Rigid pusher cloth center y=", physics.particles().positionsInvMass[center].y,
                     "\n");
    check(physics.particles().positionsInvMass[center].y < -.02f,
          "Rigid contact did not deform cloth");
    runtime.shutdown();
}
} // namespace

int main()
{
    try
    {
        testAuthoring();
        testGpu();
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what());
        return 1;
    }
    CRESSIM_LOG_INFO("Cloth topology, bending, attachments and one-way blood contact passed.\n");
    return 0;
}
