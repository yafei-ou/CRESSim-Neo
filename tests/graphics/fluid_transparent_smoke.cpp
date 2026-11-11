#include "common/frame_context.h"
#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include "helpers/readback.h"
#include <vector>

int main()
{
    using namespace cressim::neo;

    engine::RuntimeConfig config{};
    config.gpuDeviceDesc.preferredBackend = gpu::GpuBackend::Vulkan;
    config.gpuDeviceDesc.enableValidation = false;

    engine::Runtime runtime;
    if (!runtime.initialize(config))
    {
        CRESSIM_LOG_WARNING(
            "Skipping fluid transparent smoke because runtime initialization failed.\n");
        return 0;
    }

    auto &world = runtime.getWorld();
    graphics::EnvironmentFluidDesc fluidVisuals{};
    if (fluidVisuals.surfaceOverlap != 1.0f) return 1;
    fluidVisuals.surfaceOverlap = 1.3f;
    if (!world.setEnvironmentFluid(0u, fluidVisuals) ||
        world.tryGetEnvironmentFluid(0u)->surfaceOverlap != 1.3f)
    {
        CRESSIM_LOG_ERROR("Fluid surface overlap did not round-trip.");
        runtime.shutdown();
        return 1;
    }

    auto *device = runtime.getGpuDevice();
    gpu::GpuRenderTargetDesc targetDesc{};
    targetDesc.width  = 640;
    targetDesc.height = 360;
    targetDesc.color  = true;
    targetDesc.depth  = true;
    const auto target = device->renderTargetSystem().createRenderTarget(targetDesc);
    if (!device->renderTargetSystem().isValidRenderTarget(target)) return 1;
    std::vector<gpu::GpuRenderTargetReadbackRequest> requests;

    const common::EntityId cameraEntity = world.createEntity();
    engine::TransformComponent cameraTransform{};
    cameraTransform.worldTransform.position = {0.0f, 0.8f, -3.0f};
    world.setTransform(cameraEntity, cameraTransform);
    engine::CameraComponent camera{};
    camera.nearClip        = 0.1f;
    camera.farClip         = 100.0f;
    camera.outputWidth     = 640u;
    camera.outputHeight    = 360u;
    camera.output.mode     = gpu::RenderOutputMode::ExplicitSurface;
    camera.output.binding  = gpu::GpuRenderTargetBinding{target, 0u, 1u};
    camera.clearColorValue = {0.02f, 0.02f, 0.03f, 1.0f};
    world.setCamera(cameraEntity, camera);
    const auto lightEntity = world.createEntity();
    engine::DirectionalLightComponent light{};
    light.direction = {-0.35f, -0.45f, 1.0f};
    light.intensity = 4.0f;
    world.setDirectionalLight(lightEntity, light);

    const common::EntityId floorEntity = world.createEntity();
    engine::TransformComponent floorTransform{};
    floorTransform.worldTransform.position = {0.0f, -0.15f, 0.0f};
    floorTransform.worldTransform.scale    = {2.0f, 0.1f, 2.0f};
    world.setTransform(floorEntity, floorTransform);

    engine::RigidBodyComponent floorBody{};
    floorBody.bodyType            = physics::RigidBodyType::Static;
    floorBody.inverseMass         = 0.0f;
    floorBody.inverseInertiaLocal = {0.0f, 0.0f, 0.0f};
    world.setRigidBody(floorEntity, floorBody);

    engine::ColliderComponent floorCollider{};
    floorCollider.shapeType   = physics::ColliderShapeType::Box;
    floorCollider.shapeParams = {2.0f, 1.0f, 2.0f, 0.0f};
    world.addCollider(floorEntity, floorCollider);

    const common::EntityId fluidEntity = world.createEntity();
    engine::TransformComponent fluidTransform{};
    fluidTransform.worldTransform.position = {0.0f, 0.55f, 0.0f};
    world.setTransform(fluidEntity, fluidTransform);

    engine::FluidComponent fluid{};
    fluid.source.kind                              = physics::FluidSourceKind::RegularGrid;
    fluid.source.regularGrid.size                  = {0.45f, 0.45f, 0.45f};
    fluid.source.regularGrid.targetParticleSpacing = 0.15f;
    fluid.particleMass                             = 0.4f;
    fluid.particleRadius                           = 0.08f;
    fluid.visualColor                              = {0.86f, 0.05f, 0.06f, 1.0f};
    fluid.material.viscosity                       = 0.04f;
    fluid.material.surfaceTension                  = 0.15f;
    fluid.material.vorticityConfinement            = 0.05f;
    if (!world.setFluid(fluidEntity, fluid))
    {
        CRESSIM_LOG_ERROR("Failed to author fluid for transparent smoke.\n");
        runtime.shutdown();
        return 1;
    }

    common::FrameContext frame{};
    frame.deltaSeconds = 1.0f / 60.0f;
    for (std::uint32_t i = 0u; i < 10u; ++i)
    {
        frame.frameIndex  = i;
        frame.timeSeconds = static_cast<double>(i) * static_cast<double>(frame.deltaSeconds);
        runtime.prepare();
        const bool physicsStepSucceeded = runtime.uploadWorld() && runtime.stepPhysics(frame);
        if (!physicsStepSucceeded)
        {
            CRESSIM_LOG_ERROR("Fluid transparent smoke physics step failed.");
            runtime.shutdown();
            return 1;
        }
        (void)runtime.stepSimulationSensors(frame);
        runtime.stepVisualSensors(frame);
        // Request after all fluid passes; requesting before rendering captures
        // the opaque pass before fluid has been composited.
        requests.push_back(device->renderTargetSystem().requestRenderTargetReadback(
            gpu::GpuRenderTargetBinding{target, 0u, 1u}));
        runtime.endFrame(frame);
    }

    bool sawVisibleFluid = false;
    for (const auto request : requests)
    {
        gpu::GpuRenderTargetReadbackEvent event{};
        if (!device->renderTargetSystem().tryGetRenderTargetReadback(request, event) ||
            !tests::helpers::isValidReadback(event))
            continue;
        const auto corner   = tests::helpers::decodePixel(event, 0, 0);
        std::size_t visible = 0;
        for (std::uint32_t y = 0; y < event.height; ++y)
            for (std::uint32_t x = 0; x < event.width; ++x)
            {
                const auto pixel = tests::helpers::decodePixel(event, x, y);
                if (!std::isfinite(pixel.r) || !std::isfinite(pixel.g) || !std::isfinite(pixel.b))
                    return 1;
                visible += std::abs(pixel.r - corner.r) + std::abs(pixel.g - corner.g) +
                               std::abs(pixel.b - corner.b) >
                           0.05f;
            }
        if (visible < 30) continue;
        sawVisibleFluid = true;
    }
    runtime.shutdown();
    if (!sawVisibleFluid)
    {
        CRESSIM_LOG_ERROR("Missing visible fluid in the rendered image.");
        return 1;
    }
    CRESSIM_LOG_INFO(
        "Fluid transparent smoke checks passed, including image readback.\n");
    return 0;
}
