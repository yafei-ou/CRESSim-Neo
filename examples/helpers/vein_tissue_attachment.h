#pragma once

#include "engine/world.h"
#include "surgical_cloth_response.h"
#include "vein_groove_geometry.h"
#include <stdexcept>

namespace cressim::neo::examples::helpers
{
// Attach only the buried rear strip. Exposed tube vertices stay free to dent;
// movement reaching the strip is shared with the surrounding tissue. These
// are ordinary two-way XPBD constraints, with no tool-dependent switching.
inline void attachVeinToTissue(engine::World &world, common::EntityId vein,
                               common::EntityId tissue, const VeinGrooveGeometry &groove,
                               unsigned thicknessSegments, unsigned radialSegments)
{
    const auto tube=world.tryGetSoftBody(vein);
    const unsigned ringSize=(thicknessSegments+1)*radialSegments;
    if(!tube || !groove.axialSegments || !ringSize ||
       tube->source.kind!=physics::SoftBodySourceKind::TetMesh ||
       tube->source.tetMesh.objectSpaceRestPositions.size()%ringSize!=0)
        throw std::invalid_argument("Vein attachment requires a compatible tube grid");
    const unsigned tubeSegments=static_cast<unsigned>(tube->source.tetMesh.objectSpaceRestPositions.size()/ringSize)-1;
    if(tubeSegments<groove.axialSegments || tubeSegments%groove.axialSegments!=0)
        throw std::invalid_argument("Vein axial resolution must be a multiple of its tissue support grid");
    // Keep the cloth's original stations when the tube has shorter sections.
    const unsigned stride=tubeSegments/groove.axialSegments;
    for (const auto &point : groove.attachments)
    {
        physics::AuthoredParticleDistanceConstraintState attachment{};
        attachment.particleA = {vein, physics::AuthoredParticleReferenceType::SoftBodyParticle,
            (point.y * stride * (thicknessSegments + 1) + thicknessSegments) * radialSegments + point.z};
        attachment.particleB = {tissue, physics::AuthoredParticleReferenceType::SoftBodyParticle, point.x};
        attachment.compliance = kVeinTissueAttachmentCompliance;
        attachment.oneWay = false;
        world.upsertParticleDistanceConstraint(attachment);
    }
    // Keep adjoining panels on the rear side of the vein as both bodies move.
    // This is a local signed contact plane, with a two-way response, rather
    // than removing cloth/blood collision inside the surgical field.
    for(const auto &point:groove.rearClearances)
    {
        physics::AuthoredParticleDistanceConstraintState clearance{};
        clearance.particleA={tissue,physics::AuthoredParticleReferenceType::SoftBodyParticle,point.x};
        clearance.particleB={vein,physics::AuthoredParticleReferenceType::SoftBodyParticle,
            (point.y*stride*(thicknessSegments+1)+thicknessSegments)*radialSegments+point.z};
        clearance.minimumDistance=true;clearance.normalSeparation=true;
        clearance.separationDirection={0,0,-1};clearance.restLength=groove.rearClearance;
        clearance.compliance=kVeinTissueAttachmentCompliance;
        world.upsertParticleDistanceConstraint(clearance);
    }
}
}
