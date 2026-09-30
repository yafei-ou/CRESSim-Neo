#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include "helpers/asset_paths.h"
#include "helpers/example_cli.h"
#include "helpers/shape_meshes.h"
#include "helpers/viewer_example.h"
#include "physics/load_surface_mesh.h"
#include "viewer/debug_viewer_app.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using cressim::neo::engine::CameraComponent;
using cressim::neo::engine::ColliderComponent;
using cressim::neo::engine::DirectionalLightComponent;
using cressim::neo::engine::FluidComponent;
using cressim::neo::engine::MeshRendererComponent;
using cressim::neo::engine::RigidBodyComponent;
using cressim::neo::engine::Runtime;
using cressim::neo::engine::SoftBodyComponent;
using cressim::neo::engine::TransformComponent;
using cressim::neo::examples::helpers::CommonExampleOptions;
using cressim::neo::examples::helpers::ViewerExampleDefaults;
using cressim::neo::graphics::EnvironmentFluidDesc;
using cressim::neo::graphics::MaterialHandle;
using cressim::neo::graphics::MaterialResourceDesc;
using cressim::neo::graphics::MeshHandle;
using cressim::neo::graphics::MeshResourceDesc;
using cressim::neo::physics::ColliderShapeType;
using cressim::neo::physics::FluidSourceKind;
using cressim::neo::physics::RigidBodyType;
using cressim::neo::physics::SoftBodySourceKind;
using cressim::neo::physics::SurfaceMeshData;
using cressim::neo::viewer::DebugViewerApp;
using cressim::neo::viewer::DebugViewerCameraBinding;

constexpr float kSceneScale                    = 2.5f;
constexpr float kContainerOpeningCenterXLocal = -0.105369f;
constexpr float kContainerOpeningCenterZLocal = -0.174073f;
constexpr float kContainerOpeningTopYLocal    = -0.0141311111f;
constexpr float kContainerBottomYLocal        = -0.569843f;
constexpr float kContainerTopY                = 1.10f;
constexpr float kContainerStaticBandHeight    = 0.06f;
constexpr float kContainerParticleMass        = 0.12f;
constexpr float kContainerParticleRadius      = 0.30f;
constexpr float kContainerEdgeCompliance      = 0.001f;  // controls soft tissue edges
constexpr float kContainerVolumeCompliance    = 0.001f;
constexpr float kFluidParticleRadius          = 0.09f;
constexpr float kFluidParticleSpacing         = 0.18f;
constexpr float kFluidDropGapY                = 0.10f;
constexpr Diligent::float3 kFluidSize{1.98f, 0.72f, 1.98f};
constexpr Diligent::float3 kGroundHalf{5.6f * kSceneScale, 0.08f * kSceneScale,
                                       2.4f * kSceneScale};
constexpr float kGroundClearance = 0.01f * kSceneScale;

struct SceneOptions
{
    CommonExampleOptions common{};
    bool debugParticles = false;
};

void printUsage(const char *appName)
{
    cressim::neo::examples::helpers::printUsage(appName, " [--debug-particles]", false);
}

std::string trim(const std::string &value)
{
    const auto begin = std::find_if_not(value.begin(), value.end(),
                                        [](unsigned char ch) { return std::isspace(ch) != 0; });
    const auto end = std::find_if_not(value.rbegin(), value.rend(),
                                      [](unsigned char ch) { return std::isspace(ch) != 0; })
                         .base();
    if (begin >= end)
    {
        return {};
    }
    return std::string(begin, end);
}

bool nextMeaningfulLine(std::ifstream &stream, std::string &line)
{
    while (std::getline(stream, line))
    {
        if (const std::size_t comment = line.find('#'); comment != std::string::npos)
        {
            line.erase(comment);
        }
        line = trim(line);
        if (!line.empty())
        {
            return true;
        }
    }
    return false;
}

std::filesystem::path resolveAsset(const std::filesystem::path &relativePath)
{
    const std::filesystem::path installedPath =
        cressim::neo::examples::helpers::assetPath(relativePath);
    if (std::filesystem::exists(installedPath))
    {
        return installedPath;
    }

#ifdef CRESSIM_NEO_SOURCE_ASSET_DIR
    const std::filesystem::path sourceAssetDirectory{CRESSIM_NEO_SOURCE_ASSET_DIR};
#else
    const std::filesystem::path sourceAssetDirectory =
        std::filesystem::path{__FILE__}.parent_path().parent_path().parent_path() / "assets";
#endif
    const std::filesystem::path sourcePath = sourceAssetDirectory / relativePath;
    if (std::filesystem::exists(sourcePath))
    {
        return sourcePath;
    }

    throw std::runtime_error("Missing example asset: " + relativePath.string());
}

std::vector<std::uint32_t> bottomStaticParticleIndices(const std::filesystem::path &nodePath,
                                                       float bandHeight)
{
    std::ifstream stream(nodePath);
    if (!stream)
    {
        throw std::runtime_error("Failed to open TetGen node file: " + nodePath.string());
    }

    std::string line;
    if (!nextMeaningfulLine(stream, line))
    {
        throw std::runtime_error("TetGen node file is empty: " + nodePath.string());
    }

    std::uint32_t nodeCount = 0u;
    int dimension           = 0;
    int attributes          = 0;
    int boundaryMarkers     = 0;
    std::istringstream header(line);
    if (!(header >> nodeCount >> dimension >> attributes >> boundaryMarkers) || dimension != 3)
    {
        throw std::runtime_error("Invalid TetGen node header: " + nodePath.string());
    }

    std::vector<float> yCoordinates;
    yCoordinates.reserve(nodeCount);
    float minimumY = std::numeric_limits<float>::max();
    for (std::uint32_t denseIndex = 0u; denseIndex < nodeCount; ++denseIndex)
    {
        if (!nextMeaningfulLine(stream, line))
        {
            throw std::runtime_error("TetGen node file ended early: " + nodePath.string());
        }

        std::int64_t nodeId = 0;
        Diligent::float3 position{};
        std::istringstream entry(line);
        if (!(entry >> nodeId >> position.x >> position.y >> position.z))
        {
            throw std::runtime_error("Invalid TetGen node row: " + nodePath.string());
        }
        (void)nodeId;
        yCoordinates.push_back(position.y);
        minimumY = std::min(minimumY, position.y);
    }

    const float threshold = minimumY + bandHeight;
    std::vector<std::uint32_t> indices;
    for (std::uint32_t index = 0u; index < nodeCount; ++index)
    {
        if (yCoordinates[index] <= threshold)
        {
            indices.push_back(index);
        }
    }
    return indices;
}

MeshResourceDesc makeSurfaceMeshResource(const SurfaceMeshData &surface)
{
    MeshResourceDesc mesh{};
    mesh.debugName = "FluidSoftContainer.SurfaceMesh";
    mesh.vertices.reserve(surface.surfaceRestPositions.size());
    for (std::size_t index = 0u; index < surface.surfaceRestPositions.size(); ++index)
    {
        MeshResourceDesc::Vertex vertex{};
        vertex.position = surface.surfaceRestPositions[index];
        if (index < surface.surfaceNormals.size())
        {
            vertex.normal = surface.surfaceNormals[index];
        }
        mesh.vertices.push_back(vertex);
    }

    mesh.indices.reserve(surface.surfaceTriangles.size() * 3u);
    for (const Diligent::uint3 &triangle : surface.surfaceTriangles)
    {
        mesh.indices.push_back(triangle.x);
        mesh.indices.push_back(triangle.y);
        mesh.indices.push_back(triangle.z);
    }
    return mesh;
}

MaterialHandle registerMaterial(cressim::neo::graphics::RenderResourceManager &resources,
                                const char *name, const Diligent::float3 &baseColor,
                                float roughness)
{
    MaterialResourceDesc desc{};
    desc.debugName = name;
    desc.baseColor = baseColor;
    desc.metallic  = 0.0f;
    desc.roughness = roughness;
    return resources.registerMaterial(desc);
}

Diligent::float3 containerPosition()
{
    return {-kContainerOpeningCenterXLocal * kSceneScale,
            kContainerTopY * kSceneScale - kContainerOpeningTopYLocal * kSceneScale,
            -kContainerOpeningCenterZLocal * kSceneScale};
}

float containerBottomWorldY()
{
    return kContainerTopY * kSceneScale - kContainerOpeningTopYLocal * kSceneScale +
           kContainerBottomYLocal * kSceneScale;
}

void authorGround(cressim::neo::engine::World &world, MeshHandle mesh, MaterialHandle material)
{
    const auto entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position =
        {0.0f, containerBottomWorldY() - kGroundHalf.y - kGroundClearance, 0.0f};
    transform.worldTransform.scale = kGroundHalf;
    world.setTransform(entity, transform);
    world.setMeshRenderer(entity, MeshRendererComponent{mesh, material, true});

    RigidBodyComponent body{};
    body.bodyType    = RigidBodyType::Static;
    body.inverseMass = 0.0f;
    world.setRigidBody(entity, body);

    ColliderComponent collider{};
    collider.shapeType   = ColliderShapeType::Box;
    collider.shapeParams = {1.0f, 1.0f, 1.0f, 0.0f};
    world.addCollider(entity, collider);
}

bool authorContainer(cressim::neo::engine::World &world, MeshHandle mesh,
                     MaterialHandle material, const std::filesystem::path &nodePath,
                     const std::filesystem::path &elePath)
{
    const auto entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position = containerPosition();
    transform.worldTransform.scale    = {kSceneScale, kSceneScale, kSceneScale};
    world.setTransform(entity, transform);
    world.setMeshRenderer(entity, MeshRendererComponent{mesh, material, true});

    SoftBodyComponent softBody{};
    softBody.source.kind            = SoftBodySourceKind::TetGenFiles;
    softBody.source.tetGen.nodeFile = nodePath.string();
    softBody.source.tetGen.eleFile  = elePath.string();
    softBody.source.tetGen.staticParticleIndices =
        bottomStaticParticleIndices(nodePath, kContainerStaticBandHeight * kSceneScale);
    softBody.particleMass                    = kContainerParticleMass;
    softBody.particleRadius                  = kContainerParticleRadius;
    softBody.edgeCompliance                  = kContainerEdgeCompliance;
    softBody.volumeCompliance                = kContainerVolumeCompliance;
    softBody.selfCollisionEnabled            = false;
    softBody.fluidSurfaceCollisionEnabled    = true;
    softBody.fluidReactionScale              = 0.2f;
    softBody.fluidPressureReactionScale      = 10.0f; // 0-10
    softBody.supportsSuturing                = false;
    softBody.collisionLayer                  = 0x1u;
    softBody.collisionMask                   = 0xffffffffu;
    softBody.material.contact.friction       = 0.55f;
    softBody.material.contact.staticFriction = 0.75f;
    softBody.material.contact.restitution    = 0.05f;
    softBody.material.contact.damping        = 0.8f;
    return world.setSoftBody(entity, softBody);
}

bool authorFluid(cressim::neo::engine::World &world)
{
    const Diligent::float3 center = containerPosition();
    const auto entity             = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position =
        {center.x,
         kContainerTopY * kSceneScale + kFluidDropGapY * kSceneScale + 0.5f * kFluidSize.y,
         center.z};
    world.setTransform(entity, transform);

    FluidComponent fluid{};
    fluid.source.kind                              = FluidSourceKind::RegularGrid;
    fluid.source.regularGrid.size                  = kFluidSize;
    fluid.source.regularGrid.targetParticleSpacing = kFluidParticleSpacing;
    fluid.particleRadius                           = kFluidParticleRadius;
    const float diameter                           = 2.0f * fluid.particleRadius;
    fluid.particleMass                             = diameter * diameter * diameter * 10.0f;
    fluid.material.contact.friction                = 0.04f;
    fluid.material.contact.staticFriction          = 0.06f;
    fluid.material.contact.restitution             = 0.0f;
    fluid.material.contact.damping                 = 0.2f;
    fluid.material.viscosity                       = 1.5f;
    fluid.material.cohesion                        = 0.2f;
    fluid.material.gravityScale                    = 0.75f;
    fluid.material.cflCoefficient                  = 1.0f;
    fluid.material.vorticityConfinement            = 0.25f;
    fluid.material.surfaceTension                  = 1.5f;
    fluid.visualColor                              = {0.90f, 0.16f, 0.16f, 0.80f};
    fluid.collisionLayer                           = 0x1u;
    fluid.collisionMask                            = 0xffffffffu;
    return world.setFluid(entity, fluid);
}

} // namespace

int main(int argc, char **argv)
{
    SceneOptions options{};
    try
    {
        for (int index = 1; index < argc; ++index)
        {
            if (cressim::neo::examples::helpers::tryParseCommonArgument(
                    argc, argv, index, options.common, false))
            {
                continue;
            }
            if (std::string{argv[index]} == "--debug-particles")
            {
                options.debugParticles = true;
                continue;
            }
            printUsage(argv[0]);
            return 2;
        }
    }
    catch (const std::invalid_argument &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
        printUsage(argv[0]);
        return 2;
    }

    std::filesystem::path nodePath;
    std::filesystem::path elePath;
    std::filesystem::path surfacePath;
    SurfaceMeshData surface;
    try
    {
        nodePath    = resolveAsset("models/container.node");
        elePath     = resolveAsset("models/container.ele");
        surfacePath = resolveAsset("models/container_surface.obj");
        surface     = cressim::neo::physics::loadObjSurfaceMesh(surfacePath);
        if (surface.surfaceRestPositions.empty() || surface.surfaceTriangles.empty())
        {
            throw std::runtime_error("Failed to load the soft-container surface mesh.");
        }
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
        return 1;
    }

    auto config = cressim::neo::examples::helpers::makeRuntimeConfig(options.common);
    config.physicsDesc.substeps          = 4u;
    config.physicsDesc.defaultIterations = 10u;
    config.physicsDesc.fluidIterations   = 10u;
    config.physicsDesc.fluidSurfaceCollisionIterations = 3u;
    config.physicsDesc.softInternalIterations = 10u;
    config.physicsDesc.softContactIterations  = 10u;

    DebugViewerApp viewer;
    ViewerExampleDefaults defaults{};
    defaults.windowTitle = "CRESSim Neo Blood and Soft Container";
    defaults.width       = 1280u;
    defaults.height      = 720u;
    defaults.showStats   = true;
    defaults.vSync       = false;
    auto viewerDesc = cressim::neo::examples::helpers::makeViewerDesc(options.common, defaults);
    viewerDesc.useFixedTimestep      = true;
    viewerDesc.enableDebugParticles = options.debugParticles;
    if (!viewer.initialize(viewerDesc, config))
    {
        CRESSIM_LOG_ERROR("Viewer initialization failed.\n");
        return 1;
    }

    Runtime runtime;
    if (!runtime.initialize(config))
    {
        viewer.shutdown();
        CRESSIM_LOG_ERROR("Runtime initialization failed.\n");
        return 1;
    }

    bool authored = false;
    cressim::neo::common::EntityId cameraEntity = cressim::neo::common::kInvalidEntityId;
    try
    {
        auto &world     = runtime.getWorld();
        auto &resources = runtime.getResources();

        const MeshHandle groundMesh = resources.registerMesh(
            cressim::neo::examples::helpers::makeCubeMesh(1.0f,
                                                           "FluidSoftContainer.GroundMesh"));
        const MeshHandle containerMesh = resources.registerMesh(makeSurfaceMeshResource(surface));
        const MaterialHandle groundMaterial =
            registerMaterial(resources, "FluidSoftContainer.GroundMaterial",
                             {0.62f, 0.64f, 0.68f}, 0.92f);
        const MaterialHandle containerMaterial =
            registerMaterial(resources, "FluidSoftContainer.ContainerMaterial",
                             {0.76f, 0.47f, 0.32f}, 0.88f);

        authorGround(world, groundMesh, groundMaterial);
        if (!authorContainer(world, containerMesh, containerMaterial, nodePath, elePath))
        {
            throw std::runtime_error("Failed to author the TetGen soft container.");
        }
        if (!authorFluid(world))
        {
            throw std::runtime_error("Failed to author the blood-like fluid.");
        }

        EnvironmentFluidDesc fluidVisuals{};
        fluidVisuals.smoothness                = 0.95f;
        fluidVisuals.specular                  = {0.38f, 0.44f, 0.50f};
        fluidVisuals.fresnel                   = 0.84f;
        fluidVisuals.depthEdgeThreshold        = 0.18f;
        fluidVisuals.filterRadiusPixels        = 4.0f;
        fluidVisuals.filterWorldRadius         = 0.18f;
        fluidVisuals.filterDepthThreshold      = 0.11f;
        fluidVisuals.enableBackgroundRefraction = true;
        fluidVisuals.refractionIor             = 1.33f;
        fluidVisuals.refractionViewThickness   = 0.40f;
        world.setEnvironmentFluid(0u, fluidVisuals);

        const auto lightEntity = world.createEntity();
        DirectionalLightComponent light{};
        light.direction    = {-0.45f, -1.0f, 0.35f};
        light.color        = {1.0f, 1.0f, 1.0f};
        light.intensity    = 7.5f;
        light.castsShadows = false;
        world.setDirectionalLight(lightEntity, light);

        cameraEntity = world.createEntity();
        TransformComponent cameraTransform{};
        cameraTransform.worldTransform.position = {0.0f, 5.5f, -10.5f};
        cameraTransform.worldTransform.rotation =
            Diligent::QuaternionF::RotationFromAxisAngle({1.0f, 0.0f, 0.0f}, 0.22f);
        world.setTransform(cameraEntity, cameraTransform);
        CameraComponent camera{};
        camera.verticalFovDegrees = 42.0f;
        camera.clearColorValue    = {0.03f, 0.04f, 0.06f, 1.0f};
        world.setCamera(cameraEntity, camera);

        world.physicsWorld().ensureDerivedStateUpToDate();
        CRESSIM_LOG_INFO("Blood/soft-container scene authored ",
                         world.physicsWorld().particles().size(),
                         " particles (2503 soft-container particles plus fluid).\n");
        authored = true;
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
    }

    bool ran = false;
    if (authored)
    {
        ran = viewer.run(runtime, DebugViewerCameraBinding{cameraEntity}, {});
    }
    runtime.shutdown();
    viewer.shutdown();
    return authored && ran ? 0 : 1;
}
