#pragma once

#include "engine/components.h"
#include <algorithm>
#include <cmath>

namespace cressim::neo::examples::helpers
{
// Shared by the surgical pocket (with or without a vein) and standalone tube.
inline constexpr float kBloodRadius = .045f;
inline constexpr float kBloodSpacing = 2 * kBloodRadius;
inline constexpr float kBloodReferenceDensity = 55.0f;
inline constexpr Diligent::float4 kBloodVisualColor{.28f, .008f, .016f, .96f};

inline engine::FluidComponent makeBloodGrid(const Diligent::float3 &size)
{
    engine::FluidComponent fluid{};
    fluid.source.kind = physics::FluidSourceKind::RegularGrid;
    fluid.source.regularGrid.size = size;
    fluid.source.regularGrid.targetParticleSpacing = kBloodSpacing;
    fluid.particleRadius = kBloodRadius;
    // Match the engine's rounded grid dimensions. Preserve density and total
    // mass for the requested volume even when spacing changes.
    const auto count = [](float extent) {
        return std::max(1u, static_cast<unsigned>(std::floor(extent / kBloodSpacing + .5f)));
    };
    fluid.particleMass = kBloodReferenceDensity * size.x * size.y * size.z /
                        static_cast<float>(count(size.x) * count(size.y) * count(size.z));
    fluid.material.contact.friction = 0;
    fluid.material.contact.staticFriction = 0;
    fluid.material.contact.restitution = 0;
    fluid.material.contact.damping = 0;
    fluid.material.viscosity = .02f;
    fluid.material.cohesion = .03f;
    fluid.material.gravityScale = 1;
    fluid.material.cflCoefficient = .65f;
    fluid.material.vorticityConfinement = 0;
    fluid.material.surfaceTension = .05f;
    fluid.collisionLayer = 0x2u;
    fluid.collisionMask = 0xffffffffu; // Includes both vein (1) and cloth (4).
    return fluid;
}
} // namespace cressim::neo::examples::helpers
