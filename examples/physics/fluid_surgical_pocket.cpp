// Separate stylized surgical scene, based on fluid_soft_tube.cpp.
// Blood settings are shared with the standalone tube; body responses differ.
#include "common/logger.h"
#include "engine/components.h"
#include "engine/runtime.h"
#include "helpers/example_cli.h"
#include "helpers/blood_settings.h"
#include "helpers/shape_meshes.h"
#include "helpers/cloth_bspline_geometry.h"
#include "helpers/surgical_reference_geometry.h"
#include "helpers/vein_groove_geometry.h"
#include "helpers/vein_tissue_attachment.h"
#include "helpers/vein_blood_spawn.h"
#include "helpers/vein_end_seals.h"
#include "helpers/vein_incision_geometry.h"
#include "helpers/vein_cut_runtime.h"
#include "helpers/surgical_reference_texture.h"
#include "helpers/viewer_example.h"
#include "helpers/psm_scene_tool.h"
#include "helpers/surgical_cloth_response.h"
#include "physics/tet_elasticity.h"
#include "viewer/debug_viewer_app.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef CRESSIM_NEO_SOURCE_ASSET_DIR
#define CRESSIM_NEO_SOURCE_ASSET_DIR "assets"
#endif
#ifndef CRESSIM_NEO_EXAMPLE_ASSET_DIR
#define CRESSIM_NEO_EXAMPLE_ASSET_DIR "assets"
#endif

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

constexpr float kPi                        = 3.14159265358979323846f;
constexpr float kFluidParticleRadius       = cressim::neo::examples::helpers::kBloodRadius;
constexpr float kTubeLength                = 6.0f;
// Fully open sharp blade tips are .598 scene units apart at the tool's 40x
// scale. A .54 diameter leaves clearance for placing the jaws around the vein.
constexpr float kTubeOuterRadius           = 0.27f;
// Keep the outer diameter matched to the scissors, with a thinner wall that
// bends under blood loading. Mass is recalculated from this actual geometry.
constexpr float kTubeRadiusScale           = kTubeOuterRadius / 0.50f;
constexpr float kTubeInnerRadius           = 0.85f * kTubeOuterRadius;
constexpr float kTubeTiltRadians           = 0.0f;
static_assert(cressim::neo::examples::helpers::kVeinAxialResolutionMultiplier>0);
constexpr std::uint32_t kAxialSegments =
    cressim::neo::examples::helpers::kVeinSupportAxialSegments *
    cressim::neo::examples::helpers::kVeinAxialResolutionMultiplier;
constexpr std::uint32_t kRadialSegments    = 12u;
constexpr std::uint32_t kThicknessSegments = 2u;
constexpr Diligent::float3 kTubeCenter{0.0f, 2.35f, 0.0f};
// --with-tube only: rear tissue is brought forward around this horizontal vein.
constexpr Diligent::float3 kAttachedTubeCenter{0.0f, 3.65f, 0.0f};
constexpr float kVeinEmbeddedDiameterFraction = 0.33f;

constexpr float kTubeParticleRadius   = 0.20f * kTubeOuterRadius;
// Blood and soft tissue have nearly equal physical densities. The value stays
// in the solver's existing scale; the important part is deriving both masses
// from the same density and from the volume represented by each particle.
constexpr float kBloodAndTissueReferenceDensity = cressim::neo::examples::helpers::kBloodReferenceDensity;
constexpr float kOldTubeParticleMass     = 0.020f;
constexpr float kOldTubeEdgeCompliance   = 0.0006f;
constexpr float kOldTubeVolumeCompliance = 0.0002f;
constexpr Diligent::float3 kFluidSize{1.80f, 0.36f, 0.36f};
// 40 x 2 x 2 particles at .09 spacing. The box fits the hollow channel without
// compressing particles; its mass follows its authored volume.
// The spawn stays clear of the left end seal and inside the 12-sided lumen.
// Keep the separate --simple-tissues spawn unchanged.
constexpr Diligent::float3 kVeinBloodSize{3.60f, 0.18f, 0.18f};
constexpr Diligent::float3 kVeinBloodCenterLocal{-1.0f, 0.0f, 0.0f};
constexpr float kFluidCenterLocalX             = -1.8f;
constexpr float kFluidCenterLocalY             = -0.18f;
constexpr int kSpaceKey                        = 32;
constexpr std::uint64_t kAutomaticReleaseFrame = 120u;

// Open-blood layout only: smaller tissue region with .045 particle radius.
// Keeping the camera framing the same makes the smaller physical region fill
// the view. One 22 x 2 x 17 block = 748 particles (previously 600).
// The original tube mode and --simple-tissues retain their previous scale.
constexpr float kOpenSceneScale = .55f;
constexpr Diligent::float3 kCentralBloodCenter{-.4f, 3.5f, -.45f}; // Before scene scaling.
constexpr Diligent::float3 kCentralBloodSize{2.0f, .20f, 1.5f}; // Actual simulation units.
// Before scene scaling: keep the open pool near the visible left pocket.
// The angled left wall follows x = intercept - slope*z, just beyond the view.
constexpr float kOpenBloodFrontLimit = -2.1f;
constexpr float kOpenBloodLeftIntercept = -3.3f;
constexpr float kOpenBloodLeftSlope = .44f;

struct SceneOptions
{
    CommonExampleOptions common{};
    bool debugParticles      = false;
    bool autoRelease         = false;
    bool withTube            = false;
    bool withScissors        = false;
    bool tubeTransparent     = false;
    bool experimentalCuda    = false;
    bool simpleTissues       = false;
    bool rectangularView     = false;
    bool validateScene       = false; // Optional blocking readback, never used in normal viewing.
    bool autoTestCut         = false; // Regression: controller-driven closure, then retreat.
    bool autoTestCutContact  = false; // Approach through contact, hold closed, then withdraw.
    bool autoTestDrainage    = false; // Also verify blood exits with all tissue collisions active.
    bool autoTestContact     = false; // Regression: push with open blades, without cutting.
    float autoTestCutRoll    = 0; // Degrees, only for repeating the automatic test at different angles.
};

struct TubeGeometry
{
    std::vector<Diligent::float3> particlePositions;
    std::vector<std::uint32_t> tetIndices;
    MeshResourceDesc renderMesh;
};

void printUsage(const char *appName)
{
    cressim::neo::examples::helpers::printUsage(
        appName, " [--with-tube] [--with-scissors] [--tube-transparent] [--experimental-cuda] [--simple-tissues] [--rectangular-view] [--debug-particles] [--auto-release] [--validate-scene] [--auto-test-contact] [--auto-test-cut] [--auto-test-cut-contact] [--auto-test-drainage] [--auto-test-cut-roll DEGREES]", false);
}

Diligent::QuaternionF tubeRotation()
{
    return Diligent::QuaternionF::RotationFromAxisAngle({0.0f, 0.0f, 1.0f}, kTubeTiltRadians);
}

std::uint32_t tubeParticleIndex(std::uint32_t axial, std::uint32_t thickness, std::uint32_t radial)
{
    return (axial * (kThicknessSegments + 1u) + thickness) * kRadialSegments +
           (radial % kRadialSegments);
}

void appendOrientedTet(TubeGeometry &tube, std::uint32_t i0, std::uint32_t i1, std::uint32_t i2,
                       std::uint32_t i3)
{
    const Diligent::float3 &a   = tube.particlePositions[i0];
    const Diligent::float3 &b   = tube.particlePositions[i1];
    const Diligent::float3 &c   = tube.particlePositions[i2];
    const Diligent::float3 &d   = tube.particlePositions[i3];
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

void appendQuad(MeshResourceDesc &mesh, std::uint32_t i0, std::uint32_t i1, std::uint32_t i2,
                std::uint32_t i3)
{
    mesh.indices.insert(mesh.indices.end(), {i0, i1, i2, i0, i2, i3});
}

TubeGeometry makeTubeGeometry(std::uint32_t axialSegments = kAxialSegments)
{
    TubeGeometry tube{};
    tube.renderMesh.debugName = "FluidSoftTube.SurfaceMesh";
    tube.renderMesh.softBodyDeformationNormals = true;
    tube.particlePositions.reserve((axialSegments + 1u) * (kThicknessSegments + 1u) *
                                   kRadialSegments);

    for (std::uint32_t axial = 0u; axial <= axialSegments; ++axial)
    {
        const float x = -0.5f * kTubeLength + kTubeLength * static_cast<float>(axial) /
                                                  static_cast<float>(axialSegments);
        for (std::uint32_t thickness = 0u; thickness <= kThicknessSegments; ++thickness)
        {
            const float radius = kTubeInnerRadius + (kTubeOuterRadius - kTubeInnerRadius) *
                                                        static_cast<float>(thickness) /
                                                        static_cast<float>(kThicknessSegments);
            for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
            {
                const float angle =
                    2.0f * kPi * static_cast<float>(radial) / static_cast<float>(kRadialSegments);
                tube.particlePositions.push_back(
                    {x, radius * std::cos(angle), radius * std::sin(angle)});
            }
        }
    }

    for (std::uint32_t axial = 0u; axial < axialSegments; ++axial)
    {
        for (std::uint32_t thickness = 0u; thickness < kThicknessSegments; ++thickness)
        {
            for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
            {
                const std::uint32_t nextRadial = (radial + 1u) % kRadialSegments;
                const std::uint32_t v000       = tubeParticleIndex(axial, thickness, radial);
                const std::uint32_t v100       = tubeParticleIndex(axial + 1u, thickness, radial);
                const std::uint32_t v010       = tubeParticleIndex(axial, thickness, nextRadial);
                const std::uint32_t v110 = tubeParticleIndex(axial + 1u, thickness, nextRadial);
                const std::uint32_t v001 = tubeParticleIndex(axial, thickness + 1u, radial);
                const std::uint32_t v101 = tubeParticleIndex(axial + 1u, thickness + 1u, radial);
                const std::uint32_t v011 = tubeParticleIndex(axial, thickness + 1u, nextRadial);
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

    std::vector<std::uint32_t> outerVertices((axialSegments + 1u) * kRadialSegments);
    std::vector<std::uint32_t> innerVertices((axialSegments + 1u) * kRadialSegments);
    const auto surfaceIndex = [](std::uint32_t axial, std::uint32_t radial) {
        return axial * kRadialSegments + radial;
    };

    for (std::uint32_t axial = 0u; axial <= axialSegments; ++axial)
    {
        const float u = static_cast<float>(axial) / static_cast<float>(axialSegments);
        for (std::uint32_t radial = 0u; radial < kRadialSegments; ++radial)
        {
            const float angle =
                2.0f * kPi * static_cast<float>(radial) / static_cast<float>(kRadialSegments);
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

    for (std::uint32_t axial = 0u; axial < axialSegments; ++axial)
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
        const std::uint32_t axial = end == 0u ? 0u : axialSegments;
        const Diligent::float3 normal =
            end == 0u ? Diligent::float3{-1.0f, 0.0f, 0.0f} : Diligent::float3{1.0f, 0.0f, 0.0f};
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
    double totalVolume = 0.0;
    for (std::size_t index = 0u; index + 3u < tube.tetIndices.size(); index += 4u)
    {
        const Diligent::float3 &a = tube.particlePositions[tube.tetIndices[index]];
        const Diligent::float3 &b = tube.particlePositions[tube.tetIndices[index + 1u]];
        const Diligent::float3 &c = tube.particlePositions[tube.tetIndices[index + 2u]];
        const Diligent::float3 &d = tube.particlePositions[tube.tetIndices[index + 3u]];
        totalVolume += std::abs(Diligent::dot(Diligent::cross(b - a, c - a), d - a)) / 6.0f;
    }
    return kBloodAndTissueReferenceDensity * totalVolume /
           static_cast<float>(tube.particlePositions.size());
}

MaterialHandle registerMaterial(cressim::neo::graphics::RenderResourceManager &resources,
                                const MaterialResourceDesc &description)
{
    return resources.registerMaterial(description);
}

void authorGround(cressim::neo::engine::World &world)
{
    const EntityId entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position = {0.0f, -0.72f, 0.0f};
    transform.worldTransform.scale    = {5.0f, 0.10f, 2.2f};
    world.setTransform(entity, transform);
    // Hidden safety floor: retain collision without a visible laboratory platform.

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
                    const TubeGeometry &tube, const Diligent::float3 &center)
{
    const EntityId entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.position = center;
    transform.worldTransform.rotation = tubeRotation();
    world.setTransform(entity, transform);
    world.setMeshRenderer(entity, MeshRendererComponent{mesh, material, true});

    SoftBodyComponent softBody{};
    softBody.source.kind                             = SoftBodySourceKind::TetMesh;
    softBody.source.tetMesh.objectSpaceRestPositions = tube.particlePositions;
    softBody.source.tetMesh.tetVertexIndices         = tube.tetIndices;
    // Use the original material calibration at every resolution. Recalibrating
    // per finer particle would unintentionally soften or harden the new mesh.
    const auto materialReference=makeTubeGeometry(cressim::neo::examples::helpers::kVeinSupportAxialSegments);
    softBody.source.tetMesh.elasticReference = cressim::neo::physics::makeTetElasticReference(
        materialReference.particlePositions,materialReference.tetIndices);
    // Both ends stay dynamic: their rear vertices follow the background cloth.
    softBody.particleMass                            = tubeParticleMassFromMesh(tube);
    // Use the same volume-based mass distribution before and after refinement.
    // Keeping a shared corner's arbitrary old mass would make subdivision alter
    // the effective density and can create almost massless solver points.
    cressim::neo::examples::helpers::VeinIncisionGeometry massMesh;
    massMesh.positions=tube.particlePositions;massMesh.tets=tube.tetIndices;
    cressim::neo::examples::helpers::lumpVeinPointMasses(massMesh,
        double(softBody.particleMass)*tube.particlePositions.size());
    softBody.source.tetMesh.particleMasses=std::move(massMesh.particleMasses);
    softBody.particleRadius                          = kTubeParticleRadius;
    // Preserve the previous material stiffness after replacing the arbitrary
    // particle mass with a density-and-volume-derived mass.
    const float complianceMassScale = kOldTubeParticleMass / tubeParticleMassFromMesh(materialReference);
    // The old absolute yielding distance lets a smaller cross-section fold
    // through its rear attachment strip. Scale the attached preset's compliance
    // too, not only its mass, so shrinking does not leave a floppy thin wall.
    const float crossSectionScale = kTubeRadiusScale * kTubeRadiusScale;
    softBody.edgeCompliance                  = kOldTubeEdgeCompliance * complianceMassScale *
        cressim::neo::examples::helpers::kVeinWallStretchComplianceScale * crossSectionScale;
    softBody.volumeCompliance                = kOldTubeVolumeCompliance * complianceMassScale *
        cressim::neo::examples::helpers::kVeinWallVolumeComplianceScale * crossSectionScale *
                                              crossSectionScale;
    softBody.selfCollisionEnabled            = false;
    softBody.fluidSurfaceCollisionEnabled    = true;
    softBody.fluidReactionScale              = 1.0f;
    softBody.fluidPressureReactionScale      = 1.0f;
    softBody.fluidSurfaceDrag                = 6.0f; // Sliding resistance per second; 0 disables.
    softBody.fluidSurfaceAdhesion            = 1.0f; // Weak wetting attraction; 0 disables.
    softBody.fluidSurfaceAdhesionRange       = 0.5f; // Reach beyond contact, in blood-particle radii.
    softBody.collisionLayer                  = 0x1u;
    softBody.collisionMask                   = 0xffffffffu;
    softBody.material.contact.friction       = 0.12f;
    softBody.material.contact.staticFriction = 0.16f;
    softBody.material.contact.restitution    = 0.0f;
    softBody.material.contact.damping        = cressim::neo::examples::helpers::kVeinWallVelocityDamping;
    if (!world.setSoftBody(entity, softBody))
        throw std::runtime_error("Failed to author the tetrahedral soft tube");
    return entity;
}

struct TrianglePoint
{
    float distanceSquared;
    Diligent::float3 weights;
};

TrianglePoint closestPointOnTriangle(const Diligent::float3 &p, const Diligent::float3 &a,
                                     const Diligent::float3 &b, const Diligent::float3 &c)
{
    const auto ab=b-a, ac=c-a, ap=p-a;
    const float d1=Diligent::dot(ab,ap), d2=Diligent::dot(ac,ap);
    if(d1<=0 && d2<=0)return {Diligent::dot(ap,ap),{1,0,0}};
    const auto bp=p-b;
    const float d3=Diligent::dot(ab,bp), d4=Diligent::dot(ac,bp);
    if(d3>=0 && d4<=d3)return {Diligent::dot(bp,bp),{0,1,0}};
    const float vc=d1*d4-d3*d2;
    if(vc<=0 && d1>=0 && d3<=0) {
        const float v=d1/(d1-d3);
        const auto delta=p-(a+ab*v);
        return {Diligent::dot(delta,delta),{1-v,v,0}};
    }
    const auto cp=p-c;
    const float d5=Diligent::dot(ab,cp), d6=Diligent::dot(ac,cp);
    if(d6>=0 && d5<=d6)return {Diligent::dot(cp,cp),{0,0,1}};
    const float vb=d5*d2-d1*d6;
    if(vb<=0 && d2>=0 && d6<=0) {
        const float w=d2/(d2-d6);
        const auto delta=p-(a+ac*w);
        return {Diligent::dot(delta,delta),{1-w,0,w}};
    }
    const float va=d3*d6-d5*d4;
    if(va<=0 && d4-d3>=0 && d5-d6>=0) {
        const float w=(d4-d3)/((d4-d3)+(d5-d6));
        const auto delta=p-(b+(c-b)*w);
        return {Diligent::dot(delta,delta),{0,1-w,w}};
    }
    const float denom=1.f/(va+vb+vc);
    const float v=vb*denom,w=vc*denom;
    const auto delta=p-(a+ab*v+ac*w);
    return {Diligent::dot(delta,delta),{1-v-w,v,w}};
}

// Geometry-only automatic regression. Interactive scissors use the complete
// moving sharp edges through editVeinWithScissors below.
bool cutVeinForGeometryTest(Runtime &runtime, EntityId vein,
                           const cressim::neo::examples::psm::SceneTool::CutCommand &command)
{
    using namespace cressim::neo::examples::helpers;
    auto &physics=runtime.getWorld().physicsWorld();
    if(!runtime.getPhysicsSolver()->readbackParticleStateBlocking(physics))return false;
    const auto *state=physics.tryGetSoftBody(vein);
    const auto body=runtime.getWorld().tryGetSoftBody(vein);
    if(!state || !body)return false;
    std::vector<Diligent::float4> positions,previous,velocity;
    std::vector<Diligent::float3> current;
    for(unsigned i=0;i<state->particleCount;++i)
    {
        const auto id=state->particleOffset+i;const auto p=physics.particles().positionsInvMass[id];
        positions.push_back(p);current.push_back({p.x,p.y,p.z});
        previous.push_back(physics.particles().previousPositions[id]);velocity.push_back(physics.particles().velocities[id]);
    }
    const Diligent::float3 requested{float(command.center.x),float(command.center.y),float(command.center.z)};
    float nearest=1e9f;Diligent::float3 contact{},normal{};
    for(auto face:state->boundaryFaces)
    {
        const auto a=current[face.x],b=current[face.y],c=current[face.z];
        const auto p=closestPointOnTriangle(requested,a,b,c);
        if(p.distanceSquared<nearest)
        {
            nearest=p.distanceSquared;contact=a*p.weights.x+b*p.weights.y+c*p.weights.z;
            normal=Diligent::cross(b-a,c-a);
        }
    }
    if(nearest>.05f*.05f)return false;
    VeinCutPlane plane;plane.center=contact;plane.closingDirection=normal;
    plane.bladeDirection={float(command.bladeDirection.x),float(command.bladeDirection.y),float(command.bladeDirection.z)};
    plane.halfLength=.18f;plane.halfWidth=kTubeOuterRadius-kTubeInnerRadius;
    auto masses=body->source.tetMesh.particleMasses;
    if(masses.empty())masses.assign(current.size(),body->particleMass);
    try
    {
        auto cut=makeVeinIncisionGeometry(body->source.tetMesh.objectSpaceRestPositions,
            body->source.tetMesh.tetVertexIndices,plane,masses,current);
        double mass=0;for(auto m:masses)mass+=m;lumpVeinPointMasses(cut,mass);
        applyVeinGeometryEdit(runtime,vein,cut,interpolateVeinCutState(cut,positions),
            interpolateVeinCutState(cut,previous),interpolateVeinCutState(cut,velocity));
        CRESSIM_LOG_INFO("Automatic geometry-only vein cut: faces=",cut.cutFaces,".\n");
        return true;
    }
    catch(const std::exception &error)
    {
        CRESSIM_LOG_ERROR("Automatic geometry cut rejected: ",error.what(),"\n");
        return false;
    }
}

bool authorBlood(cressim::neo::engine::World &world,
                 Diligent::float3 center = kTubeCenter + Diligent::float3{kFluidCenterLocalX, kFluidCenterLocalY, 0},
                 Diligent::float3 size = kFluidSize)
{
    const EntityId entity = world.createEntity();
    TransformComponent transform{};
    transform.worldTransform.rotation = tubeRotation();
    transform.worldTransform.position = center;
    world.setTransform(entity, transform);

    auto fluid = cressim::neo::examples::helpers::makeBloodGrid(size);
    // Temporary A/B experiments, available only when particle tracing is enabled.
    if (std::getenv("CRESSIM_FLUID_TRACE") != nullptr)
    {
        if (std::getenv("CRESSIM_FLUID_TRACE_NO_COHESION") != nullptr)
            fluid.material.cohesion = 0.0f;
        if (std::getenv("CRESSIM_FLUID_TRACE_NO_TENSION") != nullptr)
            fluid.material.surfaceTension = 0.0f;
    }
    fluid.visualColor    = cressim::neo::examples::helpers::kBloodVisualColor;
    fluid.collisionLayer = 0x2u;
    fluid.collisionMask  = 0xffffffffu;
    return world.setFluid(entity, fluid);
}

// One-time release preparation. Physics remains GPU-only during normal frames;
// this small readback is done only when Space requests a spawn inside the vein.
bool placeBloodInsideCurrentVein(Runtime &runtime, EntityId vein,
                                const std::vector<Diligent::float3> &localSpawn)
{
    using namespace Diligent;
    using namespace cressim::neo;
    using namespace cressim::neo::examples::helpers;
    runtime.prepare();
    if (!runtime.uploadWorld()) return false;
    auto &world = runtime.getWorld().physicsWorld();
    const auto *body = world.tryGetSoftBody(vein);
    const auto &fluids = world.fluidSnapshot();
    if (!body || fluids.size() != 1 || fluids[0].particleCount != localSpawn.size()) return false;
    const auto particles = runtime.getPhysicsSolver()->gpuSceneView().soft.particles;
    gpu::GpuComputeBackendContext compute{};
    gpu::GpuGraphicsBackendContext graphics{};
    auto *device = runtime.getGpuDevice();
    if (!device->tryGetPhysicsBackendContext(compute) ||
        !device->tryGetGraphicsBackendContext(graphics) || !particles.positionsInvMassBuffer)
        return false;
    // A release is rare; finish rendering before updating a shared particle buffer.
    graphics.graphicsContext->Flush();
    graphics.graphicsContext->WaitForIdle();
    auto *ctx = compute.computeContext;
    BufferDesc desc{};
    desc.Name = "SurgicalPocket.ReleasePositions";
    desc.Size = Uint64(particles.count) * sizeof(float4);
    desc.Usage = USAGE_STAGING;
    desc.CPUAccessFlags = CPU_ACCESS_READ;
    desc.ImmediateContextMask = gpu::contextMaskForId(compute.contextId);
    RefCntAutoPtr<IBuffer> staging;
    compute.renderDevice->CreateBuffer(desc, nullptr, &staging);
    if (!staging) return false;
    ctx->CopyBuffer(particles.positionsInvMassBuffer, 0, RESOURCE_STATE_TRANSITION_MODE_TRANSITION,
                    staging, 0, desc.Size, RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    ctx->Flush(); ctx->WaitForIdle();
    void *mapped = nullptr;
    ctx->MapBuffer(staging, MAP_READ, MAP_FLAG_DO_NOT_WAIT, mapped);
    if (!mapped) return false;
    std::vector<float4> positions(particles.count);
    std::memcpy(positions.data(), mapped, desc.Size);
    ctx->UnmapBuffer(staging, MAP_READ);
    const auto point = [&](unsigned i) {
        const auto &p = positions.at(i); return float3{p.x, p.y, p.z};
    };
    std::vector<VeinRing> rings(kAxialSegments + 1);
    for (unsigned a = 0; a <= kAxialSegments; ++a)
        for (unsigned r = 0; r < kRadialSegments; ++r)
            rings[a][r] = point(body->particleOffset + tubeParticleIndex(a, 0, r));
    std::vector<SpawnTriangle> walls;
    for (const auto &soft : world.softBodySnapshot())
        for (const auto &face : soft.boundaryFaces)
            walls.push_back({point(soft.particleOffset + face.x),
                             point(soft.particleOffset + face.y),
                             point(soft.particleOffset + face.z)});
    std::vector<float3> fitted;
    std::string failureReason;
    if (!fitBloodInsideVein(rings, kTubeLength, localSpawn,
                            kFluidParticleRadius, walls, fitted, &failureReason))
    {
        CRESSIM_LOG_WARNING("Blood remains paused: ", failureReason, ".\n");
        return false;
    }
    const auto &fluid = fluids[0];
    std::vector<float4> placed(fitted.size()), previous(fitted.size()), velocity(fitted.size());
    for (unsigned i = 0; i < fitted.size(); ++i)
    {
        placed[i] = {fitted[i].x, fitted[i].y, fitted[i].z, positions[fluid.particleOffset + i].w};
        previous[i] = {fitted[i].x, fitted[i].y, fitted[i].z, 0};
    }
    const Uint64 offset = Uint64(fluid.particleOffset) * sizeof(float4);
    const Uint32 bytes = static_cast<Uint32>(placed.size() * sizeof(float4));
    ctx->UpdateBuffer(particles.positionsInvMassBuffer, offset, bytes, placed.data(), RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    ctx->UpdateBuffer(particles.previousPositionsBuffer, offset, bytes, previous.data(), RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    ctx->UpdateBuffer(particles.velocitiesBuffer, offset, bytes, velocity.data(), RESOURCE_STATE_TRANSITION_MODE_TRANSITION);
    ctx->Flush(); ctx->WaitForIdle();
    CRESSIM_LOG_INFO("Placed ", placed.size(), " blood particles inside the current vein before release.\n");
    return true;
}

EntityId authorSurroundingTissues(cressim::neo::engine::World &world,
                              cressim::neo::graphics::RenderResourceManager &resources,
                              bool simpleTissues, float sceneScale,
                              const cressim::neo::examples::helpers::VeinGrooveGeometry *groove)
{
    // These are visual tissue sheets, not anatomically calibrated organs.
    using cressim::neo::examples::helpers::kTissueStretchCompliance;
    using cressim::neo::examples::helpers::kTissueBendCompliance;
    using cressim::neo::examples::helpers::kTissueEdgeAttachmentCompliance;
    using cressim::neo::examples::helpers::kTissueInteriorAttachmentCompliance;
    constexpr float kBloodClothSurfaceDrag = 6.0f; // /second: slows sliding relative to cloth; 0 off.
    constexpr float kBloodClothAdhesion = 3.0f; // World units/second squared: short-range wetting; 0 off.
    constexpr float kBloodClothAdhesionRange = 0.5f; // Extra reach in blood radii; allowed 0..1.
    // Reference foreground only: settle in the geometric pockets after the drop.
    // Rear tissue keeps its original response, allowing initial downhill runoff.
    // The curled rim retains the pool. Do not immobilize its bottom layer to
    // compensate for an open edge: the liquid must still be able to settle.
    constexpr float kForegroundSurfaceDrag = 6.0f;
    constexpr float kForegroundAdhesion = 4.5f;
    constexpr float kForegroundFriction = 0.10f;
    constexpr float kForegroundStaticFriction = 0.14f;
    constexpr float kClothMassThickness = 0.08f; // Used for mass only; no interior particles.
    constexpr unsigned kClothColumns = 7, kClothRows = 5; // 35 simulated points per sheet.

    // SHAPE CONTROLS: same seed + settings = same starting surface every launch.
    // Variations are in local scene units, before the sheet's tilt/position.
    // The spline blends the random bumps smoothly; no manual handles needed.
    // Outline variation is capped at 15% of the smaller half-size to avoid folds.
    // Set both variations to 0 to restore the plain bowl. Startup-only work;
    // kClothColumns/Rows still control the number of simulated points.
    constexpr cressim::neo::examples::helpers::ClothShapeSettings kDarkClothShape{
        /* seed */ 1u,
        /* heightVariation */ 0.90f,
        /* outlineVariation */ 0.55f};
    constexpr cressim::neo::examples::helpers::ClothShapeSettings kPinkClothShape{
        /* seed */ 2u,
        /* heightVariation */ 0.35f,
        /* outlineVariation */ 0.12f};
    struct Tissue
    {
        const char *name;
        Diligent::float3 center, color;
        float halfWidth, halfDepth, rise, tilt;
        cressim::neo::examples::helpers::ClothShapeSettings shape;
    };
    const Tissue simple[] = {
        {"SurgicalPocket.DarkCloth", {-0.4f, 0.8f, 0.0f}, {0.23f, 0.025f, 0.035f},
         3.8f, 1.5f, 0.35f, 0.0f, kDarkClothShape},
        {"SurgicalPocket.PinkCloth", {0.8f, 3.65f, 1.2f}, {0.72f, 0.25f, 0.28f},
         3.2f, 0.85f, 0.15f, 1.2f, kPinkClothShape}};
    const Tissue reference[] = {
        {"SurgicalPocket.ConcaveBackground", {0, 0, 0}, {.70f, .48f, .42f}, 0, 0, 0, 0, {}},
        {"SurgicalPocket.RoundedForeground", {0, 0, 0}, {1.0f, .91f, .91f}, 0, 0, 0, 0, {}}};
    const auto &tissues = simpleTissues ? simple : reference;
    cressim::neo::graphics::TextureHandle tissueTextures[2]{};
    if (!simpleTissues)
    {
        const char *files[] = {"fascia_background.png", "serosa_reference.png"};
        for (unsigned i = 0; i < 2; ++i)
        {
            const auto relative = std::filesystem::path("textures/surgical") / files[i];
            auto texturePath = std::filesystem::path(CRESSIM_NEO_SOURCE_ASSET_DIR) / relative;
            if (!std::filesystem::exists(texturePath))
                texturePath = std::filesystem::path(CRESSIM_NEO_EXAMPLE_ASSET_DIR) / relative;
            tissueTextures[i] = resources.registerTexture(
                cressim::neo::examples::helpers::loadSurgicalReferenceTexture(texturePath));
        }
    }
    unsigned tissueIndex = 0;
    EntityId backgroundEntity = cressim::neo::common::kInvalidEntityId;
    for (const auto &tissue : tissues)
    {
        const bool attachedBackground = groove != nullptr && tissueIndex == 0;
        const bool retainForegroundBlood = !simpleTissues && tissueIndex == 1;
        auto geometry = attachedBackground ? groove->cloth : simpleTissues
            ? cressim::neo::examples::helpers::makeBSplineClothPatch(
                  cressim::neo::examples::helpers::makeSeededBowlBSplineSurface(
                      tissue.halfWidth, tissue.halfDepth, tissue.rise, tissue.shape),
                  kClothColumns, kClothRows)
            : cressim::neo::examples::helpers::makeSurgicalReferenceCloth(tissueIndex == 1, sceneScale);
        geometry.source.bendCompliance = kTissueBendCompliance;
        MaterialResourceDesc material{};
        material.debugName    = tissue.name;
        material.baseColor    = tissue.color;
        material.baseColorTexture = tissueTextures[tissueIndex];
        material.roughness    = simpleTissues ? 0.58f : (tissueIndex == 0 ? .48f : .32f);
        ++tissueIndex;
        material.castsShadows = false;
        material.pipeline.featureFlags =
            cressim::neo::graphics::MaterialFeatureFlags::DoubleSided;
        const auto entity = world.createEntity();
        if (tissueIndex == 1) backgroundEntity = entity;
        TransformComponent transform{};
        transform.worldTransform.position = attachedBackground ? Diligent::float3{0, 0, 0} : tissue.center;
        transform.worldTransform.rotation =
            Diligent::QuaternionF::RotationFromAxisAngle({1, 0, 0}, attachedBackground ? 0 : tissue.tilt);
        world.setTransform(entity, transform);
        world.setMeshRenderer(entity,
                              MeshRendererComponent{resources.registerMesh(geometry.mesh),
                                                    resources.registerMaterial(material), true});
        SoftBodyComponent body{};
        body.source.kind = SoftBodySourceKind::ClothMesh;
        body.source.clothMesh = geometry.source;
        body.particleMass = kBloodAndTissueReferenceDensity * kClothMassThickness * sceneScale *
                            geometry.area / geometry.source.objectSpaceRestPositions.size();
        body.particleRadius = 0.10f * sceneScale; // Legacy point-contact radius; PSM uses full triangles.
        body.edgeCompliance = attachedBackground
            ? cressim::neo::examples::helpers::kVeinBackgroundStretchCompliance
            : kTissueStretchCompliance;
        body.selfCollisionEnabled = false;
        body.fluidSurfaceCollisionEnabled = true;
        body.fluidSurfaceContactOnly = true;
        body.fluidSurfaceDrag = retainForegroundBlood ? kForegroundSurfaceDrag : kBloodClothSurfaceDrag;
        body.fluidSurfaceAdhesion = retainForegroundBlood ? kForegroundAdhesion : kBloodClothAdhesion;
        body.fluidSurfaceAdhesionRange = kBloodClothAdhesionRange;
        body.fluidReactionScale = 0.0f;
        body.fluidPressureReactionScale = 0.0f;
        body.material.contact.friction = retainForegroundBlood ? kForegroundFriction : 0.10f;
        body.material.contact.staticFriction = retainForegroundBlood ? kForegroundStaticFriction : 0.14f;
        body.material.contact.restitution = 0.0f;
        body.material.contact.damping = 2.0f;
        body.collisionLayer = 0x4u;
        body.collisionMask = 0x2u | 0x8u; // Blood and future robot; no cloth/vein contacts.
        if (!world.setSoftBody(entity, body))
            throw std::runtime_error("Could not author surgical cloth");

        // Invisible backing with no collider. Firm perimeter attachments hold
        // the edge; flexible interior attachments represent underlying tissue,
        // allowing local indentation without dragging the entire sheet along.
        const auto support = world.createEntity();
        world.setTransform(support, transform);
        RigidBodyComponent anchor{};
        anchor.bodyType = RigidBodyType::Static;
        anchor.inverseMass = 0;
        world.setRigidBody(support, anchor);
        std::vector<bool> perimeter(geometry.source.objectSpaceRestPositions.size(), false);
        for (const auto index : geometry.attachmentIndices) perimeter[index] = true;
        const float interiorCompliance = attachedBackground
            ? cressim::neo::examples::helpers::kVeinBackgroundInteriorAttachmentCompliance
            : kTissueInteriorAttachmentCompliance;
        for (std::uint32_t index = 0; index < perimeter.size(); ++index)
        {
            if (!perimeter[index] && interiorCompliance < 0) continue;
            cressim::neo::physics::AuthoredRigidParticleAttachmentConstraintState attachment{};
            attachment.particle.entityId = entity;
            attachment.particle.type =
                cressim::neo::physics::AuthoredParticleReferenceType::SoftBodyParticle;
            attachment.particle.localParticleIndex = index;
            attachment.rigidBodyEntityId = support;
            attachment.localAnchor = geometry.source.objectSpaceRestPositions[index];
            // Scale the backing so shrinking the scene does not make it much
            // stiffer relative to the mass of the tissue that it supports.
            attachment.compliance = perimeter[index] ? kTissueEdgeAttachmentCompliance :
                interiorCompliance / (sceneScale * sceneScale);
            if (!world.upsertRigidParticleAttachmentConstraint(attachment))
                throw std::runtime_error("Could not attach surgical cloth support");
        }
        CRESSIM_LOG_INFO(tissue.name, ": ", geometry.source.objectSpaceRestPositions.size(),
                         " points, ", geometry.source.triangles.size(),
                         " triangles, no tetrahedra; one-way blood contact.\n");
    }

    if (!simpleTissues) return backgroundEntity;

    // Dark visual recess behind the organs. It is decorative, not simulated,
    // and has no collision shape. Exposed anatomy is represented by the bodies above.
    const auto recess = world.createEntity();
    TransformComponent recessTransform{};
    recessTransform.worldTransform.position = {0.0f, 2.0f, 3.0f};
    recessTransform.worldTransform.scale    = {9.5f, 7.0f, 0.35f};
    world.setTransform(recess, recessTransform);
    MaterialResourceDesc recessMaterial{};
    recessMaterial.baseColor = {0.028f, 0.004f, 0.008f};
    recessMaterial.roughness = 0.9f;
    world.setMeshRenderer(
        recess, MeshRendererComponent{
                    resources.registerMesh(cressim::neo::examples::helpers::makeSphereMesh(
                        1.0f, 24u, 12u, "SurgicalPocket.Recess")),
                    resources.registerMaterial(recessMaterial), true});
    return backgroundEntity;
}

// Invisible safety enclosure, tightened around the open-blood pocket. It
// only collides with blood: no extra forces on the cloth or optional vein.
void authorReferenceContainment(cressim::neo::engine::World &world, float sceneScale, bool withTube)
{
    auto wall = [&](Diligent::float3 position, Diligent::float3 halfSize, float angle = 0.0f) {
        const auto entity = world.createEntity();
        TransformComponent transform{};
        transform.worldTransform.position = position * sceneScale;
        transform.worldTransform.rotation =
            Diligent::QuaternionF::RotationFromAxisAngle({0, 1, 0}, angle);
        world.setTransform(entity, transform);
        RigidBodyComponent body{};
        body.bodyType = RigidBodyType::Static;
        body.inverseMass = 0;
        world.setRigidBody(entity, body);
        ColliderComponent collider{};
        collider.shapeType = ColliderShapeType::Box;
        collider.shapeParams = {halfSize.x * sceneScale, halfSize.y * sceneScale,
                                halfSize.z * sceneScale, 0};
        collider.collisionLayer = 0x10u;
        collider.collisionMask = 0x2u;
        collider.friction = .08f;
        collider.staticFriction = .12f;
        if (!world.addCollider(entity, collider).isValid())
            throw std::runtime_error("Cannot author invisible wall");
    };
    // The vein keeps its original enclosure. Open blood has less hidden floor
    // to spread over, so the same volume collects higher in the left pocket.
    const float front = withTube ? -4.5f : kOpenBloodFrontLimit;
    const float centerZ = .5f * (front + 5.0f);
    const float halfDepth = .5f * (5.0f - front) + .4f;
    if (withTube)
        wall({-6.2f, 3.75f, centerZ}, {.2f, 4.65f, halfDepth});
    else
    {
        const float angle = -std::atan(kOpenBloodLeftSlope);
        const Diligent::float3 normal{std::cos(angle), 0, -std::sin(angle)};
        const Diligent::float3 innerFace{
            kOpenBloodLeftIntercept - kOpenBloodLeftSlope * centerZ, 3.75f, centerZ};
        wall(innerFace - normal * .2f,
             {.2f, 4.65f, halfDepth / std::cos(angle)}, angle);
    }
    wall({ 6.2f, 3.75f, centerZ}, {.2f, 4.65f, halfDepth});
    wall({0, 3.75f, front - .2f}, {6.4f, 4.65f, .2f});
    wall({0, 3.75f,  5.2f}, {6.4f, 4.65f, .2f});
    wall({0, -.7f, centerZ}, {6.4f, .2f, halfDepth});
    wall({0, 8.2f, centerZ}, {6.4f, .2f, halfDepth});
}

EntityId authorScopeMask(cressim::neo::engine::World &world,
                         cressim::neo::graphics::RenderResourceManager &resources,
                         const TransformComponent &cameraTransform)
{
    // Camera-facing black annulus. Decorative only: no collider or simulation.
    MeshResourceDesc mesh;
    mesh.debugName = "SurgicalReference.ScopeMask";
    constexpr unsigned segments = 96;
    constexpr float distance = .35f;
    const float radius = std::tan(24.0f * kPi / 180) * distance * .98f;
    for (unsigned i = 0; i <= segments; ++i)
    {
        const float a = 2 * kPi * i / segments;
        for (const float r : {radius, 2.0f})
            appendRenderVertex(mesh, {r * std::cos(a), r * std::sin(a), distance}, {0, 0, -1}, 0, 0);
        if (i) appendQuad(mesh, 2 * i - 2, 2 * i - 1, 2 * i + 1, 2 * i);
    }
    MaterialResourceDesc material;
    material.baseColor = {0, 0, 0};
    material.metallic = 1;
    material.roughness = 1;
    material.castsShadows = false;
    material.pipeline.featureFlags = cressim::neo::graphics::MaterialFeatureFlags::DoubleSided;
    const auto entity = world.createEntity();
    world.setTransform(entity, cameraTransform);
    world.setMeshRenderer(entity, MeshRendererComponent{resources.registerMesh(mesh),
                                                       resources.registerMaterial(material), true});
    return entity;
}

} // namespace

int main(int argc, char **argv)
{
    SceneOptions options{};
    try
    {
        for (int index = 1; index < argc; ++index)
        {
            if (cressim::neo::examples::helpers::tryParseCommonArgument(argc, argv, index,
                                                                        options.common, false))
            {
                continue;
            }
            const std::string argument{argv[index]};
            if (argument == "--with-scissors") { options.withScissors = true; continue; }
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
            if (argument == "--with-tube")
            {
                options.withTube = true;
                continue;
            }
            if (argument == "--auto-release")
            {
                options.autoRelease = true;
                continue;
            }
            if (argument == "--simple-tissues") { options.simpleTissues = true; continue; }
            if (argument == "--experimental-cuda") { options.experimentalCuda = true; continue; }
            if (argument == "--rectangular-view") { options.rectangularView = true; continue; }
            if (argument == "--validate-scene") { options.validateScene = true; continue; }
            if (argument == "--auto-test-cut") { options.autoTestCut = true; continue; }
            if (argument == "--auto-test-cut-contact") { options.autoTestCut = true; options.autoTestCutContact=true; continue; }
            if (argument == "--auto-test-drainage") {
                options.autoTestDrainage=true;options.autoTestCut=true;options.autoTestCutContact=true;
                options.autoRelease=true;options.validateScene=true;continue;
            }
            if (argument == "--auto-test-contact") { options.autoTestContact = true; continue; }
            if (argument == "--auto-test-cut-roll")
            {
                if(++index>=argc)throw std::invalid_argument("--auto-test-cut-roll requires degrees");
                char *end=nullptr;options.autoTestCutRoll=std::strtof(argv[index],&end);
                if(end==argv[index] || *end!='\0' || !std::isfinite(options.autoTestCutRoll) || std::abs(options.autoTestCutRoll)>360)
                    throw std::invalid_argument("Cut test roll must be between -360 and 360 degrees");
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

    if (options.autoTestCut && (!options.withTube || (!options.autoRelease && !options.autoTestCutContact)))
    {
        CRESSIM_LOG_ERROR("--auto-test-cut requires --with-tube and --auto-release.\n");
        return 2;
    }
    if(options.autoTestCutContact && !options.withScissors)
    {
        CRESSIM_LOG_ERROR("--auto-test-cut-contact requires --with-scissors.\n");return 2;
    }
    if (options.autoTestContact && (!options.withTube || !options.withScissors ||
                                    !options.autoRelease || options.autoTestCut))
    {
        CRESSIM_LOG_ERROR("--auto-test-contact requires --with-tube --with-scissors --auto-release and cannot be combined with --auto-test-cut.\n");
        return 2;
    }
    if(options.autoTestCutRoll!=0 && (!options.autoTestCut || !options.withScissors))
    {
        CRESSIM_LOG_ERROR("--auto-test-cut-roll requires --auto-test-cut and --with-scissors.\n");
        return 2;
    }

    const float sceneScale = options.simpleTissues || options.withTube ? 1.0f : kOpenSceneScale;
    TubeGeometry tube{};
    try
    {
        if (options.withTube) tube = makeTubeGeometry();
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
        return 1;
    }

    auto config = cressim::neo::examples::helpers::makeRuntimeConfig(options.common);
    config.physicsDesc.fluid.enabled               = false;
    config.physicsDesc.fluid.constraintRelaxation  = 0.30f;
    config.physicsDesc.fluid.positionRelaxation    = 2.0f;
    config.physicsDesc.fluid.boundaryDensityScale  = 0.01f;
    config.physicsDesc.fluid.boundaryDeltaScale    = 0.03f;
    config.physicsDesc.fluid.maxPositionCorrection = 0.006f;
    if (std::getenv("CRESSIM_FLUID_TRACE") != nullptr &&
        std::getenv("CRESSIM_FLUID_TRACE_CONTACT_ONLY") != nullptr)
    {
        // Diagnostic isolation only: particles can overlap in this experiment.
        config.physicsDesc.fluid.constraintRelaxation = 0.0f;
        config.physicsDesc.fluid.boundaryDeltaScale   = 0.0f;
    }
    config.physicsDesc.substeps                        = 4u;
    config.physicsDesc.experimentalCudaBackend         = options.experimentalCuda;
    config.physicsDesc.defaultIterations               = 6u;
    config.physicsDesc.fluidIterations                 = 6u;
    config.physicsDesc.fluidSurfaceCollisionIterations = 4u;
    config.physicsDesc.softInternalIterations          = 6u;
    config.physicsDesc.softContactIterations           = 2u;
    config.physicsDesc.reserveSoftTopologyGrowth = options.withTube &&
        (options.withScissors || options.autoTestCut);
    // The cloth's allowed indentation is smaller than this margin. Build a
    // nearby tool/triangle shortlist once per substep, then recheck exact
    // contact against current positions in every solver round.
    config.physicsDesc.toolSurfaceCandidatePadding      =
        (cressim::neo::examples::helpers::kTissueMaxIndentation + 0.25f) * sceneScale;
    if (options.validateScene) config.physicsDesc.enableBlockingReadback = true;

    DebugViewerApp viewer;
    ViewerExampleDefaults defaults{};
    defaults.windowTitle = "CRESSim Neo Surgical Pocket - Space releases blood";
    defaults.width       = 1280u;
    defaults.height      = 720u;
    defaults.showStats   = true;
    defaults.vSync       = true;
    if(options.autoTestCut && !options.autoTestCutContact)defaults.vSync=false;
    auto viewerDesc = cressim::neo::examples::helpers::makeViewerDesc(options.common, defaults);
    // Temporary readbacks must not change the simulation's time step.
    viewerDesc.useFixedTimestep            = options.validateScene || std::getenv("CRESSIM_FLUID_TRACE") != nullptr;
    viewerDesc.accumulateFixedPhysicsSteps = true;
    viewerDesc.enableDebugParticles        = options.debugParticles;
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
    EntityId scopeEntity = cressim::neo::common::kInvalidEntityId;
    EntityId veinEntity = cressim::neo::common::kInvalidEntityId;
    std::vector<Diligent::float3> localBloodSpawn;
    std::unique_ptr<cressim::neo::examples::psm::SceneTool> scissors;
    bool authored         = false;
    try
    {
        auto &world     = runtime.getWorld();
        auto &resources = runtime.getResources();

        const MeshHandle tubeMesh = options.withTube ? resources.registerMesh(tube.renderMesh)
                                                     : MeshHandle{};

        MaterialResourceDesc tubeDescription{};
        tubeDescription.debugName         = "FluidSoftTube.TissueMaterial";
        tubeDescription.baseColor         = {0.86f, 0.38f, 0.42f};
        tubeDescription.roughness         = 0.62f;
        // Preserve the old inspection appearance with --tube-transparent.
        tubeDescription.opacity           = 0.65f;
        tubeDescription.renderMode        = MaterialRenderMode::Transparent;
        tubeDescription.castsShadows      = false;
        if (!options.tubeTransparent)
        {
            // Opaque, muted pink-purple tissue with a moist surface highlight.
            tubeDescription.baseColor = {0.48f, 0.20f, 0.27f};
            tubeDescription.roughness = 0.32f;
            tubeDescription.opacity = 1.0f;
            tubeDescription.renderMode = MaterialRenderMode::Opaque;
            tubeDescription.castsShadows = true;
        }
        const MaterialHandle tubeMaterial = registerMaterial(resources, tubeDescription);

        // The original safety floor remains below the view, without a visible laboratory platform.
        if (options.simpleTissues) authorGround(world);
        else authorReferenceContainment(world, sceneScale, options.withTube);
        const auto groove = options.withTube
            ? cressim::neo::examples::helpers::makeVeinGroove(kTubeLength, kTubeOuterRadius,
                cressim::neo::examples::helpers::kVeinSupportAxialSegments,
                kRadialSegments, kAttachedTubeCenter, kVeinEmbeddedDiameterFraction)
            : cressim::neo::examples::helpers::VeinGrooveGeometry{};
        const EntityId background = authorSurroundingTissues(
            world, resources, options.simpleTissues, sceneScale, options.withTube ? &groove : nullptr);
        const Diligent::float3 tubeCenter = options.withTube ? kAttachedTubeCenter : kTubeCenter;
        if (options.withTube)
        {
            const EntityId vein = authorTube(world, tubeMesh, tubeMaterial, tube, tubeCenter);
            veinEntity = vein;
            cressim::neo::examples::helpers::authorVeinEndSeals(
                world, resources, vein, kAxialSegments, kThicknessSegments, kRadialSegments);
            cressim::neo::examples::helpers::attachVeinToTissue(
                world, vein, background, groove, kThicknessSegments, kRadialSegments);
            CRESSIM_LOG_INFO("Vein groove: ", groove.attachments.size(),
                " two-way rear attachments; vein and background share movement.\n");
        }
        bool bloodAuthored = true;
        if (options.withTube)
        {
            // Conservative check of the whole spawn box plus particle radius,
            // including the flat faces of the 12-sided inner tube surface.
            const float yExtent = std::abs(kVeinBloodCenterLocal.y) + .5f * kVeinBloodSize.y;
            const float zExtent = std::abs(kVeinBloodCenterLocal.z) + .5f * kVeinBloodSize.z;
            if (std::abs(kVeinBloodCenterLocal.x) + .5f * kVeinBloodSize.x +
                    kFluidParticleRadius >= .5f * kTubeLength ||
                std::sqrt(yExtent * yExtent + zExtent * zExtent) + kFluidParticleRadius >=
                    kTubeInnerRadius * std::cos(kPi / kRadialSegments))
                throw std::runtime_error("Vein blood spawn must fit entirely inside the tube, including particle radii.");
            bloodAuthored = authorBlood(world, tubeCenter + tubeRotation().RotateVector(
                kVeinBloodCenterLocal), kVeinBloodSize);
        }
        else if (options.simpleTissues)
            bloodAuthored = authorBlood(world, tubeCenter + tubeRotation().RotateVector(
                {kFluidCenterLocalX, kFluidCenterLocalY, 0}));
        else
        {
            // One connected central block, released by Space. All smaller wet
            // regions must form through flow, never through separate spawns.
            bloodAuthored = authorBlood(world, kCentralBloodCenter * sceneScale,
                                       kCentralBloodSize);
        }
        if (!bloodAuthored)
        {
            throw std::runtime_error("Failed to author the blood-like fluid.");
        }

        // Match the tube example's original-renderer appearance preset.
        // Rendering only; particle sizes, motion and coupling stay unchanged.
        EnvironmentFluidDesc fluidVisuals{};
        fluidVisuals.smoothness                 = 0.75f;
        fluidVisuals.specular                   = {0.32f, 0.24f, 0.24f};
        fluidVisuals.fresnel                    = 0.76f;
        fluidVisuals.depthEdgeThreshold         = 0.20f;
        fluidVisuals.surfaceOverlap             = 1.0f;
        fluidVisuals.useNarrowRangeFilter       = true;
        fluidVisuals.filterRadiusPixels         = 20.0f; // Upper limit, not a fixed 20-pixel search.
        fluidVisuals.filterWorldRadius          = 0.3f * kFluidParticleRadius;
        fluidVisuals.filterDepthThreshold       = kFluidParticleRadius;
        fluidVisuals.narrowRangeClampRatio      = 0.25f;
        fluidVisuals.enableBackgroundRefraction = true;
        fluidVisuals.refractionIor              = 1.34f;
        fluidVisuals.refractionViewThickness    = 0.22f;
        world.setEnvironmentFluid(0u, fluidVisuals);

        const EntityId lightEntity = world.createEntity();
        DirectionalLightComponent light{};
        light.direction    = Diligent::normalize(Diligent::float3{0.10f, options.simpleTissues ? -.25f : -.7f, 1.0f});
        light.color        = {1.0f, 0.97f, 0.94f};
        light.intensity    = options.simpleTissues ? 4.0f : 3.0f;
        light.castsShadows = false;
        world.setDirectionalLight(lightEntity, light);

        cameraEntity = world.createEntity();
        TransformComponent cameraTransform{};
        cameraTransform.worldTransform.position = options.simpleTissues
            ? Diligent::float3{0.0f, 2.9f, -5.8f} : Diligent::float3{0, 4.5f, -6.7f} * sceneScale;
        cameraTransform.worldTransform.rotation =
            Diligent::QuaternionF::RotationFromAxisAngle({1, 0, 0}, options.simpleTissues ? .10f : .33f);
        world.setTransform(cameraEntity, cameraTransform);
        CameraComponent camera{};
        camera.verticalFovDegrees = options.simpleTissues ? 58.0f : 48.0f;
        camera.clearColorValue    = {0.008f, 0.002f, 0.003f, 1.0f};
        world.setCamera(cameraEntity, camera);
        if (options.withScissors)
        {
            const auto package = std::filesystem::path(CRESSIM_NEO_SOURCE_ASSET_DIR).parent_path() / "extern/dvrk_description";
            scissors = std::make_unique<cressim::neo::examples::psm::SceneTool>(
                runtime, package, sceneScale, kPi * .5);
            CRESSIM_LOG_INFO("Scissors: left stick moves across view; LT/RT toward/away; right stick aims; LB/RB closes/opens; hold A for precision.\n",
                            "Keyboard: arrows, Page Up/Down, I/K J/L, Z/X; Ctrl for precision. Press Space, then close the blades at the vein wall to snip.\n");
        }
        if (!options.simpleTissues && !options.rectangularView)
            scopeEntity = authorScopeMask(world, resources, cameraTransform);

        world.physicsWorld().ensureDerivedStateUpToDate();
        if (options.withTube)
            for (const auto &fluid : world.physicsWorld().fluidSnapshot())
                for (unsigned i = 0; i < fluid.particleCount; ++i)
                {
                    const auto &p = world.physicsWorld().particles().positionsInvMass[fluid.particleOffset + i];
                    localBloodSpawn.push_back(Diligent::float3{p.x, p.y, p.z} - kAttachedTubeCenter);
                }
        if (options.withTube)
            CRESSIM_LOG_INFO("Soft vein: ", tube.particlePositions.size(), " points, ",
                             tube.tetIndices.size() / 4u, " tetrahedra; sealed ends follow cloth.\n");
        CRESSIM_LOG_INFO(options.withTube ? "Press Space to release blood inside the vein.\n"
                                         : "No vein. Press Space to drop blood onto the cloth.\n");
        authored = true;
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what(), "\n");
    }

    bool ran = false;
    bool containmentPassed = true;
    bool releasePassed = true;
    bool cuttingPassed = true;
    bool drainagePassed = true,drainageChecked = false;
    bool veinIncised = false;
    bool cutBudgetNotice=false;
    std::vector<cressim::neo::examples::helpers::BladeEdges> closingBladePath;
    cressim::neo::examples::helpers::VeinScissorsPreparation scissorsPreparation;
    double nextScissorsEdit=0;
    std::uint64_t cutRequest=0,lastCutRequest=0;
    if (authored)
    {
        bool flowStarted = false;
        bool automaticReleaseAttempted = false;
        DebugViewerCallbacks callbacks{};
        callbacks.beforeTick = [&viewer, &scissors, &veinIncised, &cuttingPassed, &flowStarted, &automaticReleaseAttempted, &localBloodSpawn,
                                &closingBladePath,&scissorsPreparation,&nextScissorsEdit,&cutRequest,&lastCutRequest,
                                &cutBudgetNotice,
                                veinEntity, cameraEntity, scopeEntity, autoRelease = options.autoRelease,
                                autoTestCut = options.autoTestCut,autoTestCutRoll=options.autoTestCutRoll,
                                autoTestCutContact=options.autoTestCutContact,contactTargetZ=0.f,
                                autoTestContact = options.autoTestContact,
                                validateCut=options.validateScene,retreatStartZ=0.0](
                                   const cressim::neo::common::FrameContext &frame,
                                   Runtime &callbackRuntime) mutable {
            if (scissors)
            {
                using namespace cressim::neo::examples::helpers;
                if(autoTestCutContact)
                {
                    cressim::neo::viewer::ToolMotion motion;
                    const auto center=scissors->bladeCommand().center;
                    if(frame.frameIndex>=160u && frame.frameIndex<360u)
                        motion.z=std::clamp(float((contactTargetZ-center.z)*8),0.f,1.f);
                    else if(frame.frameIndex>=360u && frame.frameIndex<780u) {
                        motion.jaw=-1;
                        if(frame.frameIndex<600u)motion.z=std::clamp(float((contactTargetZ-center.z)*8),0.f,.25f);
                    }
                    else if(frame.frameIndex>=800u && frame.frameIndex<1000u) {
                        if(frame.frameIndex==800u)retreatStartZ=scissors->pose().position().z;
                        motion.z=-1;
                    }
                    scissors->updateMotion(callbackRuntime,motion,{0,0,0,1},frame.deltaSeconds);
                    if(frame.frameIndex==780u) {
                        CRESSIM_LOG_INFO("Contact cut test: final jaw opening=",scissors->jawOpening(),".\n");
                        if(validateCut && scissors->jawOpening()>.01) {
                            cuttingPassed=false;CRESSIM_LOG_ERROR("Contact cut test could not close the scissors.\n");
                        }
                    }
                    if(frame.frameIndex==1000u) {
                        const auto travel=retreatStartZ-scissors->pose().position().z;
                        CRESSIM_LOG_INFO("Contact cut test: withdrawal distance=",travel,".\n");
                        if(validateCut && travel<.75){cuttingPassed=false;CRESSIM_LOG_ERROR("Contact cut test could not withdraw.\n");}
                    }
                }
                else if(autoTestContact)
                {
                    cressim::neo::viewer::ToolMotion motion;
                    if(frame.frameIndex>=140u && frame.frameIndex<620u)
                    {
                        const auto phase=(frame.frameIndex-140u)%60u;
                        if(phase>=2u && phase<35u)motion.z=.4f;
                        else if(phase>=35u && phase<45u)motion.z=-.5f;
                    }
                    scissors->updateMotion(callbackRuntime,motion,{0,0,0,1},frame.deltaSeconds);
                }
                else if(autoTestCut && frame.frameIndex>=160u && frame.frameIndex<=240u)
                {
                    cressim::neo::viewer::ToolMotion motion;motion.jaw=-1;
                    scissors->updateMotion(callbackRuntime,motion,{0,0,0,1},frame.deltaSeconds);
                }
                else if(autoTestCut && frame.frameIndex>=250u && frame.frameIndex<370u)
                {
                    if(frame.frameIndex==250u)retreatStartZ=scissors->pose().position().z;
                    cressim::neo::viewer::ToolMotion motion;motion.z=-1;
                    scissors->updateMotion(callbackRuntime,motion,{0,0,0,1},frame.deltaSeconds);
                }
                else scissors->update(callbackRuntime, viewer, cameraEntity, frame.deltaSeconds);
                if(autoTestCut && !autoTestCutContact && validateCut && frame.frameIndex==370u) {
                    const auto travel=retreatStartZ-scissors->pose().position().z;
                    CRESSIM_LOG_INFO("Automatic cut: guarded withdrawal distance=",travel,".\n");
                    if(travel<.35){cuttingPassed=false;CRESSIM_LOG_ERROR("Scissors could not retreat after cutting the vein.\n");}
                }
                if (const auto cut = scissors->consumeCutCommand();
                    cut && veinEntity != cressim::neo::common::kInvalidEntityId)
                {
                    for(const auto &ends:cut->edgePath)
                    {
                        BladeEdges edge;
                        for(unsigned i=0;i<4;++i)edge[i]={float(ends[i].x),float(ends[i].y),float(ends[i].z)};
                        closingBladePath.push_back(edge);
                    }
                    ++cutRequest;
                }
                if(!scissors->isClosing())closingBladePath.clear();
                if(veinEntity!=cressim::neo::common::kInvalidEntityId && frame.timeSeconds>=nextScissorsEdit)
                {
                    const auto command=scissors->bladeCommand();BladeEdges edges;
                    Diligent::float3 center{};
                    for(unsigned i=0;i<4;++i)
                    {
                        const auto p=command.bladeEnds[i];edges[i]={float(p.x),float(p.y),float(p.z)};
                        center+=edges[i]*.25f;
                    }
                    const auto tubeCenter=callbackRuntime.getWorld().tryGetTransform(veinEntity)->worldTransform.position;
                    // Coarse rejection avoids GPU readback while operating far
                    // from the tube. The edit itself uses current deformed points.
                    const auto local=center-tubeCenter;
                    const bool nearby=std::abs(local.x)<kTubeLength*.5f+.5f &&
                        std::abs(local.y)<kTubeOuterRadius+1.f && std::abs(local.z)<kTubeOuterRadius+1.f;
                    const bool newCut=!closingBladePath.empty() && cutRequest!=lastCutRequest;
                    if(newCut && !nearby){closingBladePath.clear();lastCutRequest=cutRequest;}
                    if(newCut && nearby)
                    {
                        const auto edited=editVeinWithScissors(callbackRuntime,veinEntity,edges,
                            closingBladePath,false,&scissorsPreparation,
                            2*kFluidParticleRadius*kVeinWoundOpeningInBloodDiameters);
                        if(edited.ready)lastCutRequest=cutRequest;
                        if(edited.cutUpdates)
                        {
                            veinIncised=true;
                            CRESSIM_LOG_INFO("Scissors extended the vein opening along moving blade edges; local edits=",
                                edited.cutUpdates," new cut faces=",edited.openedFaces," added points=",edited.addedPoints,".\n");
                        }
                        if(edited.cutBudgetReached && !cutBudgetNotice)
                        {
                            CRESSIM_LOG_WARNING("Scissors reached this scene's mesh-growth budget; further cutting is limited. "
                                "Budgets are in examples/helpers/surgical_cutting_settings.h.\n");
                            cutBudgetNotice=true;
                        }
                        if(edited.ready && (edited.cutUpdates || !edited.touchedMaterial || edited.cutBudgetReached))closingBladePath.clear();
                        nextScissorsEdit=frame.timeSeconds+kScissorEditInterval;
                    }
                }
            }
            const bool placeContactTest=autoTestContact && frame.frameIndex>=140u &&
                frame.frameIndex<620u && (frame.frameIndex-140u)%60u==0u;
            if (((autoTestCut && frame.frameIndex==140u) || placeContactTest) && scissors &&
                veinEntity != cressim::neo::common::kInvalidEntityId)
            {
                auto &physics=callbackRuntime.getWorld().physicsWorld();
                if (!callbackRuntime.getPhysicsSolver()->readbackParticleStateBlocking(physics))
                    throw std::runtime_error("Diagnostic incision could not read the current vein");
                const auto *body=physics.tryGetSoftBody(veinEntity);
                const auto site=autoTestContact ? unsigned((frame.frameIndex-140u)/60u):0u;
                const auto axial=autoTestContact ? 2u+(site*3u)%(kAxialSegments-3u):kAxialSegments/2u;
                const auto radial=autoTestContact ? 3u*kRadialSegments/4u+site%3u-1u:3u*kRadialSegments/4u;
                const auto p=physics.particles().positionsInvMass[
                    body->particleOffset+tubeParticleIndex(axial,kThicknessSegments/2u,radial)];
                if(autoTestCutRoll!=0)scissors->rollBladesForTest(callbackRuntime,autoTestCutRoll*kPi/180.f);
                if(autoTestCutContact) {
                    contactTargetZ=p.z+kTubeOuterRadius*.75f;
                    scissors->placeBladesForTest(callbackRuntime,{p.x,p.y,p.z-.65f});
                }
                else scissors->placeBladesForTest(callbackRuntime,{p.x,p.y,p.z});
            }
            if (autoTestCut && !autoTestCutContact && scissors && frame.frameIndex==159u)
            {
                auto &physics=callbackRuntime.getWorld().physicsWorld();
                if(!callbackRuntime.getPhysicsSolver()->readbackParticleStateBlocking(physics))
                    throw std::runtime_error("Automatic scissors test could not read the current vein");
                const auto *body=physics.tryGetSoftBody(veinEntity);
                const auto p=physics.particles().positionsInvMass[
                    body->particleOffset+tubeParticleIndex(kAxialSegments/2u,
                        kThicknessSegments/2u,3u*kRadialSegments/4u)];
                // Put settled tissue between the open blades, then exercise
                // the same guarded movement and cut-command path as the gamepad.
                scissors->placeBladesForTest(callbackRuntime,{p.x,p.y,p.z});
            }
            if (autoTestCut && !scissors && frame.frameIndex == 140u &&
                veinEntity != cressim::neo::common::kInvalidEntityId)
            {
                auto &physics=callbackRuntime.getWorld().physicsWorld();
                if (!callbackRuntime.getPhysicsSolver()->readbackParticleStateBlocking(physics))
                    throw std::runtime_error("Diagnostic incision could not read the current vein");
                const auto *body=physics.tryGetSoftBody(veinEntity);
                const auto p=physics.particles().positionsInvMass[
                    body->particleOffset+tubeParticleIndex(kAxialSegments/2u,
                        kThicknessSegments,3u*kRadialSegments/4u)];
                veinIncised = cutVeinForGeometryTest(callbackRuntime, veinEntity,
                    {{p.x,p.y,p.z},{1.0,0.0,0.0}});
            }
            if (scopeEntity != cressim::neo::common::kInvalidEntityId)
            {
                if (const auto camera = callbackRuntime.getWorld().tryGetTransform(cameraEntity))
                {
                    const auto mask = callbackRuntime.getWorld().tryGetTransform(scopeEntity);
                    if (!mask || !(mask->worldTransform.position == camera->worldTransform.position) ||
                        !(mask->worldTransform.rotation == camera->worldTransform.rotation))
                        callbackRuntime.getWorld().setTransform(scopeEntity, *camera);
                }
            }
            const bool startRequested =
                !flowStarted && (viewer.consumeKeyPress(kSpaceKey) ||
                                 (autoRelease && !automaticReleaseAttempted &&
                                  frame.frameIndex >= kAutomaticReleaseFrame));
            if (startRequested)
            {
                automaticReleaseAttempted = true;
                if (veinEntity != cressim::neo::common::kInvalidEntityId &&
                    !placeBloodInsideCurrentVein(callbackRuntime, veinEntity, localBloodSpawn))
                    return;
                callbackRuntime.setFluidSimulationEnabled(true);
                flowStarted = true;
                CRESSIM_LOG_INFO(
                    "Blood simulation enabled; the rest of the scene remained active.\n");
            }
        };
        if (options.validateScene && !options.simpleTissues)
            callbacks.afterTick = [&containmentPassed, sceneScale, withTube = options.withTube](const cressim::neo::common::FrameContext &frame, Runtime &runtime) {
                const auto &physics = runtime.getWorld().physicsWorld();
                const auto &positions = physics.particles().positionsInvMass;
                unsigned count = 0, escaped = 0, left = 0, foreground = 0;
                for (const auto &fluid : physics.fluidSnapshot())
                    for (unsigned i = 0; i < fluid.particleCount; ++i)
                    {
                        const auto p = positions[fluid.particleOffset + i] / sceneScale;
                        ++count;
                        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
                            p.x < -6 || p.x > 6 || p.z < (withTube ? -4.5f : kOpenBloodFrontLimit) ||
                            p.z > 5 || p.y < -.5f || p.y > 8 ||
                            (!withTube && p.x + kOpenBloodLeftSlope * p.z < kOpenBloodLeftIntercept)) ++escaped;
                        if (p.x < -1.8f) ++left;
                        if (p.x > -.5f && p.y > 1.5f && p.z < 1.2f) ++foreground;
                    }
                containmentPassed = containmentPassed && escaped == 0;
                if (frame.frameIndex % 120 == 0)
                    CRESSIM_LOG_INFO("Reference containment frame=", frame.frameIndex, " blood=", count,
                                     " escaped=", escaped, " left=", left, " foreground=", foreground, "\n");
            };
        if(options.autoTestCutContact) {
            const auto previous=callbacks.afterTick;
            callbacks.afterTick=[previous,&scissors,&drainagePassed,&drainageChecked,
                testDrainage=options.autoTestDrainage,veinEntity,last=std::chrono::steady_clock::now(),seconds=0.0,frames=0u]
                (const cressim::neo::common::FrameContext &frame,Runtime &runtime) mutable {
                if(previous)previous(frame,runtime);
                if(testDrainage && (frame.frameIndex%120u==0u || frame.frameIndex==300u)) {
                    const auto &physics=runtime.getWorld().physicsWorld();
                    const auto *tube=physics.tryGetSoftBody(veinEntity);
                    const auto &p=physics.particles().positionsInvMass;
                    float bottom=std::numeric_limits<float>::max(),maxGap=0,minNormalGap=std::numeric_limits<float>::max();
                    for(unsigned i=0;i<tube->particleCount;++i)bottom=std::min(bottom,p[tube->particleOffset+i].y);
                    unsigned below=0,total=0;
                    for(const auto &fluid:physics.fluidSnapshot())for(unsigned i=0;i<fluid.particleCount;++i) {
                        ++total;if(p[fluid.particleOffset+i].y<bottom-fluid.particleRadius)++below;
                    }
                    for(const auto &edge:physics.distanceConstraints())if(edge.minimumDistance &&
                        edge.particleA>=tube->particleOffset && edge.particleA<tube->particleOffset+tube->particleCount &&
                        edge.particleB>=tube->particleOffset && edge.particleB<tube->particleOffset+tube->particleCount) {
                        const auto a=p[edge.particleA],b=p[edge.particleB];
                        maxGap=std::max(maxGap,Diligent::length(Diligent::float3{a.x-b.x,a.y-b.y,a.z-b.z}));
                        if(edge.minimumDistance==2u) {
                            const auto code=edge.separationDirection;
                            const auto normal=Diligent::normalize(Diligent::float3{
                                float(code&1023u)-511.f,float((code>>10u)&1023u)-511.f,
                                float((code>>20u)&1023u)-511.f});
                            minNormalGap=std::min(minNormalGap,Diligent::dot(
                                Diligent::float3{b.x-a.x,b.y-a.y,b.z-a.z},normal));
                        }
                    }
                    bool tissueCollisionsActive=true;
                    for(const auto &body:physics.softBodySnapshot())
                        if(body.source.kind==cressim::neo::physics::SoftBodySourceKind::ClothMesh &&
                           (!body.fluidSurfaceCollisionEnabled || (body.collisionMask&2u)==0u))tissueCollisionsActive=false;
                    drainagePassed=drainagePassed && tissueCollisionsActive;
                    for(unsigned i=tube->tetOffset;i<tube->tetOffset+tube->tetCount;++i) {
                        const auto ids=physics.volumeConstraints()[i].particleIndices;
                        const auto xyz=[&](unsigned id){const auto v=p[id];return Diligent::float3{v.x,v.y,v.z};};
                        const float volume=Diligent::dot(Diligent::cross(xyz(ids.y)-xyz(ids.x),xyz(ids.z)-xyz(ids.x)),xyz(ids.w)-xyz(ids.x));
                        if(!std::isfinite(volume) || volume<=0)drainagePassed=false;
                    }
                    CRESSIM_LOG_INFO("Drainage test: frame=",frame.frameIndex," blood_below_tube=",below,"/",total,
                        " maximum_cut_gap=",maxGap," minimum_normal_gap=",
                        std::isfinite(minNormalGap) && minNormalGap<std::numeric_limits<float>::max() ? minNormalGap:0.f,
                        " all_tissue_collisions_active=",tissueCollisionsActive ? "yes":"no",".\n");
                    if(frame.frameIndex==300u && below!=0u)drainagePassed=false;
                    if(frame.frameIndex==1800u) {drainageChecked=true;drainagePassed=drainagePassed && below>=16u;}
                }
                const auto now=std::chrono::steady_clock::now();
                seconds+=std::chrono::duration<double>(now-last).count();last=now;++frames;
                if(frames==60) {
                    CRESSIM_LOG_INFO("Contact cut wall timing: frame=",frame.frameIndex,
                        " mean_ms=",seconds*1000/frames," fps=",frames/seconds," jaw=",scissors->jawOpening(),
                        " tets=",runtime.getWorld().physicsWorld().tryGetSoftBody(veinEntity)->tetCount,".\n");
                    frames=0;seconds=0;
                }
            };
        }
        ran = viewer.run(runtime, DebugViewerCameraBinding{cameraEntity}, callbacks);
        if (options.autoRelease && automaticReleaseAttempted && !flowStarted)
        {
            releasePassed = false;
            CRESSIM_LOG_ERROR("Automatic blood release failed: no safe spawn in the current vein.\n");
        }
    }

    scissors.reset();
    runtime.shutdown();
    viewer.shutdown();
    if (!containmentPassed) CRESSIM_LOG_ERROR("Blood escaped the reference enclosure.\n");
    if (options.autoTestCut && !veinIncised)
        CRESSIM_LOG_ERROR("Automatic incision test did not cut the vein.\n");
    if(options.autoTestDrainage && (!drainagePassed || !drainageChecked))
        CRESSIM_LOG_ERROR("Drainage test failed or did not reach frame 1800.\n");
    return authored && ran && containmentPassed && releasePassed && cuttingPassed &&
        (!options.autoTestDrainage || (drainagePassed && drainageChecked)) &&
        (!options.autoTestCut || veinIncised) ? 0 : 1;
}
