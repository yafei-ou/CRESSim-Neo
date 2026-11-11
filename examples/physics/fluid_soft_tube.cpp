#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include "helpers/example_cli.h"
#include "helpers/blood_settings.h"
#include "helpers/vein_end_seals.h"
#include "helpers/shape_meshes.h"
#include "helpers/viewer_example.h"
#include "viewer/debug_viewer_app.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{

using cressim::neo::common::EntityId;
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
using cressim::neo::graphics::MaterialRenderMode;
using cressim::neo::graphics::MaterialResourceDesc;
using cressim::neo::graphics::MeshHandle;
using cressim::neo::graphics::MeshResourceDesc;
using cressim::neo::physics::ColliderShapeType;
using cressim::neo::physics::FluidSourceKind;
using cressim::neo::physics::RigidBodyType;
using cressim::neo::physics::SoftBodySourceKind;
using cressim::neo::viewer::DebugViewerApp;
using cressim::neo::viewer::DebugViewerCallbacks;
using cressim::neo::viewer::DebugViewerCameraBinding;

constexpr float kPi                  = 3.14159265358979323846f;
constexpr float kTubeLength          = 6.0f;
constexpr float kTubeInnerRadius     = 0.34f;
constexpr float kTubeOuterRadius     = 0.50f;
constexpr float kTubeTiltRadians     = 0.0f;
constexpr std::uint32_t kAxialSegments    = 16u;
constexpr std::uint32_t kRadialSegments   = 12u;
constexpr std::uint32_t kThicknessSegments = 2u;
constexpr Diligent::float3 kTubeCenter{0.0f, 2.35f, 0.0f};

constexpr float kTubeParticleRadius   = 0.10f;
constexpr float kFluidParticleRadius  = cressim::neo::examples::helpers::kBloodRadius;
// Blood and soft tissue have nearly equal physical densities. The value stays
// in the solver's existing scale; the important part is deriving both masses
// from the same density and from the volume represented by each particle.
constexpr float kBloodAndTissueReferenceDensity = cressim::neo::examples::helpers::kBloodReferenceDensity;
constexpr float kOldTubeParticleMass     = 0.020f;
constexpr float kOldTubeEdgeCompliance   = 0.0006f;
constexpr float kOldTubeVolumeCompliance = 0.0002f;
constexpr Diligent::float3 kFluidSize{1.80f, 0.36f, 0.36f};
constexpr float kFluidCenterLocalX = -1.5f;
constexpr float kFluidCenterLocalY = -0.2f;
constexpr int kSpaceKey            = 32;
constexpr std::uint64_t kAutomaticReleaseFrame = 120u;

struct SceneOptions
{
    CommonExampleOptions common{};
    bool debugParticles = false;
    bool autoRelease    = false;
    bool tubeTransparent = false;
};

struct TubeGeometry
{
    std::vector<Diligent::float3> particlePositions;
    std::vector<std::uint32_t> tetIndices;
    std::vector<std::uint32_t> fixedParticleIndices;
    MeshResourceDesc renderMesh;
};

void printUsage(const char *appName)
{
    cressim::neo::examples::helpers::printUsage(
        appName, " [--tube-transparent] [--debug-particles] [--auto-release]", false);
}

Diligent::QuaternionF tubeRotation()
{
    return Diligent::QuaternionF::RotationFromAxisAngle({0.0f, 0.0f, 1.0f},
                                                         kTubeTiltRadians);
}

std::uint32_t tubeParticleIndex(std::uint32_t axial, std::uint32_t thickness,
                                std::uint32_t radial)
{
    return (axial * (kThicknessSegments + 1u) + thickness) * kRadialSegments +
           (radial % kRadialSegments);
}

void appendOrientedTet(TubeGeometry &tube, std::uint32_t i0, std::uint32_t i1,
                       std::uint32_t i2, std::uint32_t i3)
{
    const Diligent::float3 &a = tube.particlePositions[i0];
    const Diligent::float3 &b = tube.particlePositions[i1];
    const Diligent::float3 &c = tube.particlePositions[i2];
    const Diligent::float3 &d = tube.particlePositions[i3];
    const float signedSixVolume = Diligent::dot(Diligent::cross(b - a, c - a), d - a);
    if (std::abs(signedSixVolume) < 1.0e-8f)
    {
        throw std::runtime_error("Generated a zero-volume tube tetrahedron.");
    }
    if (signedSixVolume < 0.0f)
    {
        const std::uint32_t swap = i1;
        i1                       = i2;
        i2                       = swap;
    }
    tube.tetIndices.insert(tube.tetIndices.end(), {i0, i1, i2, i3});
}

std::uint32_t appendRenderVertex(MeshResourceDesc &mesh, const Diligent::float3 &position,
                                 const Diligent::float3 &normal, float u, float v)
{
    MeshResourceDesc::Vertex vertex{};
    vertex.position  = position;
    vertex.normal    = normal;
    vertex.texCoordU = u;
    vertex.texCoordV = v;
    mesh.vertices.push_back(vertex);
    return static_cast<std::uint32_t>(mesh.vertices.size() - 1u);
}

void appendQuad(MeshResourceDesc &mesh, std::uint32_t i0, std::uint32_t i1,
                std::uint32_t i2, std::uint32_t i3)
{
    mesh.indices.insert(mesh.indices.end(), {i0, i1, i2, i0, i2, i3});
}

TubeGeometry makeTubeGeometry()
{
    TubeGeometry tube{};
    tube.renderMesh.debugName = "FluidSoftTube.SurfaceMesh";
    tube.particlePositions.reserve((kAxialSegments + 1u) * (kThicknessSegments + 1u) *
                                   kRadialSegments);

    for (std::uint32_t axial = 0u; axial <= kAxialSegments; ++axial)
    {
        const float x = -0.5f * kTubeLength +
                        kTubeLength * static_cast<float>(axial) /
                            static_cast<float>(kAxialSegments);
        for (std::uint32_t thickness = 0u; thickness <= kThicknessSegments; ++thickness)
        {
            const float radius =
                kTubeInnerRadius + (kTubeOuterRadius - kTubeInnerRadius) *
                                       static_cast<float>(thickness) /
                                       static_cast<float>(kThicknessSegments);
            for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
            {
                const float angle = 2.0f * kPi * static_cast<float>(radial) /
                                    static_cast<float>(kRadialSegments);
                tube.particlePositions.push_back(
                    {x, radius * std::cos(angle), radius * std::sin(angle)});
            }
        }
    }

    for (std::uint32_t axial = 0u; axial < kAxialSegments; ++axial)
    {
        for (std::uint32_t thickness = 0u; thickness < kThicknessSegments; ++thickness)
        {
            for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
            {
                const std::uint32_t nextRadial = (radial + 1u) % kRadialSegments;
                const std::uint32_t v000 = tubeParticleIndex(axial, thickness, radial);
                const std::uint32_t v100 = tubeParticleIndex(axial + 1u, thickness, radial);
                const std::uint32_t v010 = tubeParticleIndex(axial, thickness, nextRadial);
                const std::uint32_t v110 =
                    tubeParticleIndex(axial + 1u, thickness, nextRadial);
                const std::uint32_t v001 = tubeParticleIndex(axial, thickness + 1u, radial);
                const std::uint32_t v101 =
                    tubeParticleIndex(axial + 1u, thickness + 1u, radial);
                const std::uint32_t v011 =
                    tubeParticleIndex(axial, thickness + 1u, nextRadial);
                const std::uint32_t v111 =
                    tubeParticleIndex(axial + 1u, thickness + 1u, nextRadial);

                appendOrientedTet(tube, v000, v100, v110, v111);
                appendOrientedTet(tube, v000, v110, v010, v111);
                appendOrientedTet(tube, v000, v010, v011, v111);
                appendOrientedTet(tube, v000, v011, v001, v111);
                appendOrientedTet(tube, v000, v001, v101, v111);
                appendOrientedTet(tube, v000, v101, v100, v111);
            }
        }
    }

    for (std::uint32_t axial : {0u, kAxialSegments})
    {
        for (std::uint32_t thickness = 0u; thickness <= kThicknessSegments; ++thickness)
        {
            for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
            {
                tube.fixedParticleIndices.push_back(
                    tubeParticleIndex(axial, thickness, radial));
            }
        }
    }

    std::vector<std::uint32_t> outerVertices((kAxialSegments + 1u) * kRadialSegments);
    std::vector<std::uint32_t> innerVertices((kAxialSegments + 1u) * kRadialSegments);
    const auto surfaceIndex = [](std::uint32_t axial, std::uint32_t radial)
    { return axial * kRadialSegments + radial; };

    for (std::uint32_t axial = 0u; axial <= kAxialSegments; ++axial)
    {
        const float u = static_cast<float>(axial) / static_cast<float>(kAxialSegments);
        for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
        {
            const float angle = 2.0f * kPi * static_cast<float>(radial) /
                                static_cast<float>(kRadialSegments);
            const Diligent::float3 outward{0.0f, std::cos(angle), std::sin(angle)};
            const float v = static_cast<float>(radial) / static_cast<float>(kRadialSegments);
            outerVertices[surfaceIndex(axial, radial)] = appendRenderVertex(
                tube.renderMesh,
                tube.particlePositions[tubeParticleIndex(axial, kThicknessSegments, radial)],
                outward, u, v);
            innerVertices[surfaceIndex(axial, radial)] = appendRenderVertex(
                tube.renderMesh, tube.particlePositions[tubeParticleIndex(axial, 0u, radial)],
                -outward, u, v);
        }
    }

    for (std::uint32_t axial = 0u; axial < kAxialSegments; ++axial)
    {
        for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
        {
            const std::uint32_t nextRadial = (radial + 1u) % kRadialSegments;
            appendQuad(tube.renderMesh, outerVertices[surfaceIndex(axial, radial)],
                       outerVertices[surfaceIndex(axial, nextRadial)],
                       outerVertices[surfaceIndex(axial + 1u, nextRadial)],
                       outerVertices[surfaceIndex(axial + 1u, radial)]);
            appendQuad(tube.renderMesh, innerVertices[surfaceIndex(axial, radial)],
                       innerVertices[surfaceIndex(axial + 1u, radial)],
                       innerVertices[surfaceIndex(axial + 1u, nextRadial)],
                       innerVertices[surfaceIndex(axial, nextRadial)]);
        }
    }

    for (std::uint32_t end = 0u; end < 2u; ++end)
    {
        const std::uint32_t axial = end == 0u ? 0u : kAxialSegments;
        const Diligent::float3 normal = end == 0u ? Diligent::float3{-1.0f, 0.0f, 0.0f}
                                                  : Diligent::float3{1.0f, 0.0f, 0.0f};
        std::vector<std::uint32_t> endInner(kRadialSegments);
        std::vector<std::uint32_t> endOuter(kRadialSegments);
        for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
        {
            endInner[radial] = appendRenderVertex(
                tube.renderMesh, tube.particlePositions[tubeParticleIndex(axial, 0u, radial)],
                normal, 0.0f, 0.0f);
            endOuter[radial] = appendRenderVertex(
                tube.renderMesh,
                tube.particlePositions[tubeParticleIndex(axial, kThicknessSegments, radial)],
                normal, 1.0f, 0.0f);
        }
        for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
        {
            const std::uint32_t nextRadial = (radial + 1u) % kRadialSegments;
            if (end == 0u)
            {
                appendQuad(tube.renderMesh, endInner[radial], endInner[nextRadial],
                           endOuter[nextRadial], endOuter[radial]);
            }
            else
            {
                appendQuad(tube.renderMesh, endInner[radial], endOuter[radial],
                           endOuter[nextRadial], endInner[nextRadial]);
            }
        }
    }

    // Match the renderer's winding: outward = cross(p2 - p0, p1 - p0). Without
    // this, the near outer wall is culled and blood is drawn against the inner
    // wall instead, allowing enlarged liquid surfaces to show through.
    for (std::size_t i = 0; i < tube.renderMesh.indices.size(); i += 3)
        std::swap(tube.renderMesh.indices[i + 1], tube.renderMesh.indices[i + 2]);
    return tube;
}

float tubeParticleMassFromMesh(const TubeGeometry &tube)
{
    float totalVolume = 0.0f;
    for (std::size_t index = 0u; index + 3u < tube.tetIndices.size(); index += 4u)
    {
        const Diligent::float3 &a = tube.particlePositions[tube.tetIndices[index]];
        const Diligent::float3 &b = tube.particlePositions[tube.tetIndices[index + 1u]];
        const Diligent::float3 &c = tube.particlePositions[tube.tetIndices[index + 2u]];
        const Diligent::float3 &d = tube.particlePositions[tube.tetIndices[index + 3u]];
        totalVolume +=
            std::abs(Diligent::dot(Diligent::cross(b - a, c - a), d - a)) / 6.0f;
    }
    return kBloodAndTissueReferenceDensity * totalVolume /
           static_cast<float>(tube.particlePositions.size());
}

MaterialHandle registerMaterial(cressim::neo::graphics::RenderResourceManager &resources,
                                const MaterialResourceDesc &description)
{
    return resources.registerMaterial(description);
}

void authorGround(cressim::neo::engine::World &world, MeshHandle mesh, MaterialHandle material)
{
    const EntityId entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position = {0.0f, -0.72f, 0.0f};
    transform.worldTransform.scale    = {5.0f, 0.10f, 2.2f};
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

EntityId authorTube(cressim::neo::engine::World &world, MeshHandle mesh, MaterialHandle material,
                const TubeGeometry &tube)
{
    const EntityId entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position = kTubeCenter;
    transform.worldTransform.rotation = tubeRotation();
    world.setTransform(entity, transform);
    world.setMeshRenderer(entity, MeshRendererComponent{mesh, material, true});

    SoftBodyComponent softBody{};
    softBody.source.kind = SoftBodySourceKind::TetMesh;
    softBody.source.tetMesh.objectSpaceRestPositions = tube.particlePositions;
    softBody.source.tetMesh.tetVertexIndices         = tube.tetIndices;
    softBody.source.tetMesh.staticParticleIndices    = tube.fixedParticleIndices;
    softBody.particleMass   = tubeParticleMassFromMesh(tube);
    softBody.particleRadius = kTubeParticleRadius;
    // Preserve the previous material stiffness after replacing the arbitrary
    // particle mass with a density-and-volume-derived mass.
    const float complianceMassScale = kOldTubeParticleMass / softBody.particleMass;
    softBody.edgeCompliance         = kOldTubeEdgeCompliance * complianceMassScale;
    softBody.volumeCompliance       = kOldTubeVolumeCompliance * complianceMassScale;
    softBody.selfCollisionEnabled = false;
    softBody.fluidSurfaceCollisionEnabled = true;
    softBody.fluidReactionScale           = 1.0f;
    softBody.fluidPressureReactionScale   = 1.0f;
    softBody.fluidSurfaceDrag             = 6.0f; // Sliding resistance per second; 0 disables.
    softBody.fluidSurfaceAdhesion         = 1.0f; // Weak wetting attraction; 0 disables.
    softBody.fluidSurfaceAdhesionRange    = 0.5f; // Reach beyond contact, in blood-particle radii.
    softBody.collisionLayer               = 0x1u;
    softBody.collisionMask                = 0xffffffffu;
    softBody.material.contact.friction       = 0.12f;
    softBody.material.contact.staticFriction = 0.16f;
    softBody.material.contact.restitution    = 0.0f;
    softBody.material.contact.damping        = 2.0f;
    if (!world.setSoftBody(entity, softBody))
        throw std::runtime_error("Failed to author the tetrahedral soft tube");
    return entity;
}

bool authorBlood(cressim::neo::engine::World &world)
{
    const EntityId entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.rotation = tubeRotation();
    transform.worldTransform.position =
        kTubeCenter + tubeRotation().RotateVector({kFluidCenterLocalX, kFluidCenterLocalY, 0.0f});
    world.setTransform(entity, transform);

    auto fluid = cressim::neo::examples::helpers::makeBloodGrid(kFluidSize);
    fluid.visualColor                              = cressim::neo::examples::helpers::kBloodVisualColor;
    fluid.collisionLayer                           = 0x2u;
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
            const std::string argument{argv[index]};
            if (argument == "--tube-transparent")
            {
                options.tubeTransparent = true;
                continue;
            }
            if (argument == "--debug-particles")
            {
                options.debugParticles = true;
                continue;
            }
            if (argument == "--auto-release")
            {
                options.autoRelease = true;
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

    TubeGeometry tube{};
    try
    {
        tube = makeTubeGeometry();
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
        return 1;
    }

    auto config = cressim::neo::examples::helpers::makeRuntimeConfig(options.common);
    config.physicsDesc.fluid.enabled                = false;
    config.physicsDesc.fluid.constraintRelaxation   = 0.30f;
    config.physicsDesc.fluid.positionRelaxation     = 2.0f;
    config.physicsDesc.fluid.boundaryDensityScale   = 0.01f;
    config.physicsDesc.fluid.boundaryDeltaScale     = 0.03f;
    config.physicsDesc.fluid.maxPositionCorrection  = 0.006f;
    config.physicsDesc.substeps                     = 4u;
    config.physicsDesc.defaultIterations            = 6u;
    config.physicsDesc.fluidIterations              = 6u;
    config.physicsDesc.fluidSurfaceCollisionIterations = 4u;
    config.physicsDesc.softInternalIterations       = 6u;
    config.physicsDesc.softContactIterations        = 2u;

    DebugViewerApp viewer;
    ViewerExampleDefaults defaults{};
    defaults.windowTitle = "CRESSim Neo Soft Vein - Press Space to activate blood";
    defaults.width       = 1280u;
    defaults.height      = 720u;
    defaults.showStats   = true;
    defaults.vSync       = true;
    auto viewerDesc = cressim::neo::examples::helpers::makeViewerDesc(options.common, defaults);
    viewerDesc.useFixedTimestep = false;
    viewerDesc.accumulateFixedPhysicsSteps = true;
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

    EntityId cameraEntity = cressim::neo::common::kInvalidEntityId;
    bool authored         = false;
    try
    {
        auto &world     = runtime.getWorld();
        auto &resources = runtime.getResources();

        const MeshHandle cubeMesh = resources.registerMesh(
            cressim::neo::examples::helpers::makeCubeMesh(1.0f, "FluidSoftTube.GroundMesh"));
        const MeshHandle tubeMesh = resources.registerMesh(tube.renderMesh);

        MaterialResourceDesc groundDescription{};
        groundDescription.debugName = "FluidSoftTube.GroundMaterial";
        groundDescription.baseColor = {0.55f, 0.58f, 0.62f};
        groundDescription.roughness = 0.92f;
        const MaterialHandle groundMaterial = registerMaterial(resources, groundDescription);

        MaterialResourceDesc tubeDescription{};
        tubeDescription.debugName   = "FluidSoftTube.TissueMaterial";
        tubeDescription.baseColor   = {0.86f, 0.38f, 0.42f};
        tubeDescription.roughness   = 0.62f;
        tubeDescription.opacity     = 0.44f;
        tubeDescription.renderMode  = MaterialRenderMode::Transparent;
        tubeDescription.castsShadows = false;
        if (!options.tubeTransparent)
        {
            // Opaque, muted pink-purple tissue with a moist surface highlight.
            // The transparent branch above retains the original inspection view.
            tubeDescription.baseColor = {0.48f, 0.20f, 0.27f};
            tubeDescription.roughness = 0.32f;
            tubeDescription.opacity = 1.0f;
            tubeDescription.renderMode = MaterialRenderMode::Opaque;
            tubeDescription.castsShadows = true;
        }
        const MaterialHandle tubeMaterial = registerMaterial(resources, tubeDescription);

        authorGround(world, cubeMesh, groundMaterial);
        const auto vein = authorTube(world, tubeMesh, tubeMaterial, tube);
        cressim::neo::examples::helpers::authorVeinEndSeals(
            world, resources, vein, kAxialSegments, kThicknessSegments, kRadialSegments);
        if (!authorBlood(world))
        {
            throw std::runtime_error("Failed to author the blood-like fluid.");
        }

        // Original image-based liquid renderer, without our added shape expansion.
        // Appearance only; particle sizes, motion and coupling stay unchanged.
        EnvironmentFluidDesc fluidVisuals{};
        fluidVisuals.smoothness                 = 0.75f;
        fluidVisuals.specular                   = {0.32f, 0.24f, 0.24f};
        fluidVisuals.fresnel                    = 0.76f;
        fluidVisuals.depthEdgeThreshold         = 0.20f;
        fluidVisuals.surfaceOverlap             = 1.0f;
        fluidVisuals.useNarrowRangeFilter       = true;
        fluidVisuals.filterRadiusPixels         = 20.0f;
        fluidVisuals.filterWorldRadius          = 0.3f * kFluidParticleRadius;
        fluidVisuals.filterDepthThreshold       = kFluidParticleRadius;
        fluidVisuals.narrowRangeClampRatio      = 0.25f;
        fluidVisuals.enableBackgroundRefraction = true;
        fluidVisuals.refractionIor              = 1.34f;
        fluidVisuals.refractionViewThickness    = 0.22f;
        world.setEnvironmentFluid(0u, fluidVisuals);

        const EntityId lightEntity = world.createEntity();
        DirectionalLightComponent light{};
        light.direction    = Diligent::normalize(Diligent::float3{0.10f, -.7f, 1.0f});
        light.color        = {1.0f, 0.97f, 0.94f};
        light.intensity    = 3.0f;
        light.castsShadows = false;
        world.setDirectionalLight(lightEntity, light);

        cameraEntity = world.createEntity();
        TransformComponent cameraTransform{};
        cameraTransform.worldTransform.position = {0.0f, 2.20f, -9.5f};
        world.setTransform(cameraEntity, cameraTransform);
        CameraComponent camera{};
        camera.verticalFovDegrees = 43.0f;
        camera.clearColorValue    = {0.025f, 0.03f, 0.045f, 1.0f};
        world.setCamera(cameraEntity, camera);

        world.physicsWorld().ensureDerivedStateUpToDate();
        CRESSIM_LOG_INFO("Soft vein authored with ", tube.particlePositions.size(),
                         " tissue particles and ", tube.tetIndices.size() / 4u,
                         " tetrahedra. Both ends are fixed and sealed. Press Space to activate blood.\n");
        authored = true;
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
    }

    bool ran = false;
    if (authored)
    {
        bool flowStarted = false;
        DebugViewerCallbacks callbacks{};
        callbacks.beforeTick = [&viewer, &flowStarted, autoRelease = options.autoRelease](
                                   const cressim::neo::common::FrameContext &frame,
                                   Runtime &callbackRuntime) mutable
        {
            const bool startRequested =
                !flowStarted &&
                (viewer.consumeKeyPress(kSpaceKey) ||
                 (autoRelease && frame.frameIndex >= kAutomaticReleaseFrame));
            if (startRequested)
            {
                callbackRuntime.setFluidSimulationEnabled(true);
                flowStarted = true;
                CRESSIM_LOG_INFO(
                    "Blood simulation enabled; the rest of the scene remained active.\n");
            }
        };
        ran = viewer.run(runtime, DebugViewerCameraBinding{cameraEntity}, callbacks);
    }

    runtime.shutdown();
    viewer.shutdown();
    return authored && ran ? 0 : 1;
}
