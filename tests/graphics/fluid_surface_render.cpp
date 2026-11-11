#include "../../examples/helpers/cloth_patch_geometry.h"
#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include "helpers/readback.h"
#include <stdexcept>
#include <string>

using namespace cressim::neo;
namespace
{
void check(bool value, const char *message)
{
    if (!value) throw std::runtime_error(message);
}
} // namespace

int main(int argc, char **argv)
{
    try
    {
        engine::RuntimeConfig config{};
        config.gpuDeviceDesc.preferredBackend = gpu::GpuBackend::Vulkan;
        config.gpuDeviceDesc.enableValidation = true;
        config.physicsDesc.gravity = {0, 0, 0};
        config.physicsDesc.enableBlockingReadback = true;
        engine::Runtime runtime;
        check(runtime.initialize(config), "Runtime initialization failed");
        auto &world = runtime.getWorld();
        auto *device = runtime.getGpuDevice();
        auto patch = examples::helpers::makeClothPatch(1.4f, 1.4f, 0, 7, 7);
        auto cloth = world.createEntity();
        world.setTransform(cloth, engine::TransformComponent{});
        graphics::MaterialResourceDesc material{};
        material.baseColor = {.4f, .4f, .4f};
        material.pipeline.featureFlags = graphics::MaterialFeatureFlags::DoubleSided;
        world.setMeshRenderer(cloth, engine::MeshRendererComponent{
                                         runtime.getResources().registerMesh(patch.mesh),
                                         runtime.getResources().registerMaterial(material), true});
        engine::SoftBodyComponent body{};
        body.source.kind = physics::SoftBodySourceKind::ClothMesh;
        body.source.clothMesh = patch.source;
        for (unsigned i = 0; i < patch.source.objectSpaceRestPositions.size(); ++i)
            body.source.clothMesh.staticParticleIndices.push_back(i);
        body.fluidSurfaceCollisionEnabled = true;
        body.fluidSurfaceContactOnly = true;
        body.selfCollisionEnabled = false;
        check(world.setSoftBody(cloth, body), "Cloth authoring failed");
        auto drop = [&](Diligent::float3 p) {
            auto entity = world.createEntity();
            engine::TransformComponent t{};
            t.worldTransform.position = p;
            world.setTransform(entity, t);
            engine::FluidComponent f{};
            f.source.regularGrid.size = {.16f, .16f, .16f};
            f.source.regularGrid.targetParticleSpacing = .16f;
            f.particleRadius = .08f;
            f.particleMass = .2f;
            f.visualColor = {.8f, .01f, .01f, 1};
            f.material.gravityScale = 0;
            f.material.cohesion = 0;
            f.material.surfaceTension = 0;
            check(world.setFluid(entity, f), "Droplet authoring failed");
        };
        drop({-.65f, .082f, 0}); // Isolated resting droplet.
        drop({.65f, .6f, 0});    // Airborne drop remains visible.
        drop({-.10f, .082f, .65f});
        drop({.10f, .082f, .65f});    // Neighbouring resting drops should join visually.
        drop({-.65f, -.082f, -.65f}); // Far side of opaque cloth: must remain hidden.

        gpu::GpuRenderTargetDesc targetDesc{};
        targetDesc.width = 384;
        targetDesc.height = 384;
        targetDesc.color = true;
        targetDesc.depth = true;
        bool layered=false, narrow=false;
        for (int i=1;i<argc;++i)
        {
            layered |= std::string(argv[i]) == "--layered";
            narrow |= std::string(argv[i]) == "--narrow";
        }
        targetDesc.arraySize = layered ? 2u : 1u;
        targetDesc.layeredRendering = layered;
        auto target = device->renderTargetSystem().createRenderTarget(targetDesc);
        check(device->renderTargetSystem().isValidRenderTarget(target), "Target creation failed");
        auto cameraEntity = world.createEntity();
        engine::TransformComponent cameraTransform{};
        cameraTransform.worldTransform.position = {0, 2.8f, 0};
        cameraTransform.worldTransform.rotation =
            Diligent::QuaternionF::RotationFromAxisAngle({1, 0, 0}, 1.5707963268f);
        world.setTransform(cameraEntity, cameraTransform);
        engine::CameraComponent camera{};
        camera.verticalFovDegrees = 55;
        camera.outputWidth = 384;
        camera.outputHeight = 384;
        camera.output.mode = gpu::RenderOutputMode::ExplicitSurface;
        camera.output.binding = {target, layered ? 1u : 0u, 1};
        world.setCamera(cameraEntity, camera);
        auto lightEntity = world.createEntity();
        engine::DirectionalLightComponent light{};
        light.direction = {0, -1, .2f};
        light.intensity = 3;
        world.setDirectionalLight(lightEntity, light);

        graphics::EnvironmentFluidDesc settings{};
        settings.useNarrowRangeFilter=narrow;
        settings.enableBackgroundRefraction = true;
        settings.depthEdgeThreshold = .2f;
        world.setEnvironmentFluid(0, settings);
        common::FrameContext frame{};
        frame.deltaSeconds = 1.0f / 60;
        gpu::GpuGraphicsBackendContext backend{};
        check(device->tryGetGraphicsBackendContext(backend), "Missing graphics backend");

        auto render = [&](bool step) {
            check(world.setEnvironmentFluid(0, settings), "Settings failed");
            runtime.prepare();
            check(runtime.uploadWorld(), "World upload failed");
            if (step) check(runtime.stepPhysics(frame), "Physics step failed");
            runtime.stepVisualSensors(frame);
            auto request =
                device->renderTargetSystem().requestRenderTargetReadback(camera.output.binding);
            runtime.endFrame(frame);
            backend.graphicsContext->WaitForIdle();
            gpu::GpuRenderTargetReadbackEvent event{};
            check(device->renderTargetSystem().tryGetRenderTargetReadback(request, event) &&
                      tests::helpers::isValidReadback(event),
                  "Missing rendered image");
            ++frame.frameIndex;
            return event;
        };
        auto original = render(true);
        const auto positions = world.physicsWorld().particles().positionsInvMass;
        unsigned restingPixels = 0, airbornePixels = 0;
        for (unsigned y = 160; y < 225; ++y)
            for (unsigned x = 65; x < 320; ++x)
            {
                const auto p = tests::helpers::decodePixel(original, x, y);
                check(std::isfinite(p.r) && std::isfinite(p.g) && std::isfinite(p.b),
                      "Nonfinite fluid pixels");
                if (p.r > p.g * 1.8f && p.r > .04f)
                {
                    if (x < 150) ++restingPixels;
                    if (x > 240) ++airbornePixels;
                }
            }
        check(restingPixels > 10 && airbornePixels > 10, "Resting or airborne drop missing");
        for (unsigned y = 255; y < 310; ++y)
            for (unsigned x = 70; x < 135; ++x)
            {
                const auto p = tests::helpers::decodePixel(original, x, y);
                check(!(p.r > p.g * 1.8f && p.r > .04f),
                      "Backside blood appeared through opaque tissue");
            }
        for (unsigned i = 0; i < 4; ++i)
            check(render(false).colorBytes == original.colorBytes,
                  "Frozen tissue/droplets changed appearance across frames");
        check(positions == world.physicsWorld().particles().positionsInvMass,
              "Rendering changed physical particle positions");
        CRESSIM_LOG_INFO("Normal fluid rendering: resting/airborne drop pixels=",
                        restingPixels, "/", airbornePixels, "\n");
        runtime.shutdown();
    }
    catch (const std::exception &e)
    {
        CRESSIM_LOG_ERROR(e.what(), "\n");
        return 1;
    }
    return 0;
}
