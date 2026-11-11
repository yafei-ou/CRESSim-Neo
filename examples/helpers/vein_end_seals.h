#pragma once

#include "engine/world.h"
#include "graphics/render_resource_manager.h"
#include <array>
#include <stdexcept>

namespace cressim::neo::examples::helpers
{
// Cheap clamp-effect approximation, not a simulated surgical instrument:
// two stiff triangle disks follow the tube's end rings through one-way pins.
// Blood cannot deform these closures, while the volumetric wall stays unchanged.
inline std::array<common::EntityId, 2> authorVeinEndSeals(
    engine::World &world, graphics::RenderResourceManager &resources,
    common::EntityId vein, unsigned axialSegments, unsigned thicknessSegments,
    unsigned radialSegments)
{
    const auto tube = world.tryGetSoftBody(vein);
    const auto transform = world.tryGetTransform(vein);
    if (!tube || !transform || radialSegments < 3 || axialSegments < 1 ||
        tube->source.kind != physics::SoftBodySourceKind::TetMesh)
        throw std::invalid_argument("End seals require a procedural tetrahedral tube");
    std::array<common::EntityId, 2> result{};
    graphics::MaterialResourceDesc material{};
    material.debugName = "Vein.ClampEndSeal";
    material.baseColor = {.48f, .19f, .22f};
    material.roughness = .65f;
    material.pipeline.featureFlags = graphics::MaterialFeatureFlags::DoubleSided;
    const auto materialId = resources.registerMaterial(material);
    for (unsigned end = 0; end < 2; ++end)
    {
        const unsigned axial = end == 0 ? 0 : axialSegments;
        const unsigned first = axial * (thicknessSegments + 1) * radialSegments;
        engine::SoftBodyComponent seal{};
        seal.source.kind = physics::SoftBodySourceKind::ClothMesh;
        auto &source = seal.source.clothMesh;
        Diligent::float3 center{};
        for (unsigned r = 0; r < radialSegments; ++r)
        {
            const auto p = tube->source.tetMesh.objectSpaceRestPositions.at(first + r);
            source.objectSpaceRestPositions.push_back(p);
            center += p / float(radialSegments);
        }
        source.objectSpaceRestPositions.push_back(center);
        graphics::MeshResourceDesc mesh{};
        mesh.debugName = end == 0 ? "Vein.LeftEndSeal" : "Vein.RightEndSeal";
        for (const auto &p : source.objectSpaceRestPositions)
        {
            graphics::MeshResourceDesc::Vertex vertex{};
            vertex.position = p;
            vertex.normal = {end == 0 ? -1.f : 1.f, 0, 0};
            mesh.vertices.push_back(vertex);
        }
        for (unsigned r = 0; r < radialSegments; ++r)
        {
            const unsigned next = (r + 1) % radialSegments;
            const Diligent::uint3 t = end == 0 ? Diligent::uint3{radialSegments, next, r}
                                              : Diligent::uint3{radialSegments, r, next};
            source.triangles.push_back(t);
            mesh.indices.insert(mesh.indices.end(), {t.x, t.y, t.z});
        }
        source.bendCompliance = 0;
        seal.edgeCompliance = 0;
        seal.particleMass = tube->particleMass;
        seal.particleRadius = tube->particleRadius;
        seal.fluidSurfaceCollisionEnabled = true;
        seal.fluidSurfaceContactOnly = true;
        seal.fluidReactionScale = 0;
        seal.fluidPressureReactionScale = 0;
        seal.fluidSurfaceDrag = tube->fluidSurfaceDrag;
        seal.fluidSurfaceAdhesion = tube->fluidSurfaceAdhesion;
        seal.fluidSurfaceAdhesionRange = tube->fluidSurfaceAdhesionRange;
        seal.collisionLayer = tube->collisionLayer;
        seal.collisionMask = 0x2u; // Blood only; no fighting the supporting tube/cloth.
        seal.material.contact.restitution = 0;
        result[end] = world.createEntity();
        world.setTransform(result[end], *transform);
        world.setMeshRenderer(result[end], engine::MeshRendererComponent{
            resources.registerMesh(mesh), materialId, true});
        if (!world.setSoftBody(result[end], seal))
            throw std::runtime_error("Could not author vein end seal");
        for (unsigned r = 0; r < radialSegments; ++r)
        {
            physics::AuthoredParticleDistanceConstraintState pin{};
            pin.particleA = {result[end], physics::AuthoredParticleReferenceType::SoftBodyParticle, r};
            pin.particleB = {vein, physics::AuthoredParticleReferenceType::SoftBodyParticle, first + r};
            pin.restLength = 0;
            pin.compliance = 0;
            pin.oneWay = true;
            world.upsertParticleDistanceConstraint(pin);
        }
    }
    return result;
}
}
