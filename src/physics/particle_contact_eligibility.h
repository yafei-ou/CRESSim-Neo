#pragma once

#include "physics/physics_types.h"
#include <array>
#include <set>
#include <tuple>

namespace cressim::neo::physics
{
// Conservative equivalent of the metadata-only rejections in
// physics_particle_broad_phase_query.hlsli. Positions/adjacency can reject more
// pairs, but can never enable a pair rejected here. Whole-triangle contacts
// and fluid-fluid density solving are separate and remain active.
inline bool hasPotentialParticleContacts(const ParticleSoAHost &p,
                                         const std::vector<SoftBodyState> &bodies)
{
    struct Group
    {
        std::uint32_t environment, phase, layer, mask, kind;
        bool surfaceContact;
        bool operator<(const Group &other) const
        {
            return std::tie(environment, phase, layer, mask, kind, surfaceContact) <
                   std::tie(other.environment, other.phase, other.layer, other.mask, other.kind,
                            other.surfaceContact);
        }
    };
    std::set<Group> groups;
    for (std::size_t i = 0; i < p.size(); ++i)
    {
        const auto body = p.owningSoftBodyIndices[i];
        groups.insert({p.environmentIndices[i], p.phases[i], p.collisionLayers[i],
                       p.collisionMasks[i], p.particleKinds[i],
                       body < bodies.size() && bodies[body].fluidSurfaceCollisionEnabled});
        // This fast path targets a few bodies. Larger scenes conservatively
        // retain GPU collision searching instead of doing quadratic CPU work.
        if (groups.size() > 64u)
            return true;
    }
    constexpr unsigned fluid = static_cast<unsigned>(ParticleKind::Fluid);
    constexpr unsigned solid = static_cast<unsigned>(ParticleKind::SoftSolid);
    for (auto a = groups.begin(); a != groups.end(); ++a)
        for (auto b = a; b != groups.end(); ++b)
        {
            if (a->environment != b->environment || !(a->layer & b->mask) || !(a->mask & b->layer))
                continue;
            if (a->kind == fluid && b->kind == fluid)
                continue;
            if ((a->kind == fluid && b->surfaceContact) || (b->kind == fluid && a->surfaceContact))
                continue;
            if (a->kind == solid && b->kind == solid &&
                (a->phase & 0x7fffffffu) == (b->phase & 0x7fffffffu) &&
                (!(a->phase & 0x80000000u) || !(b->phase & 0x80000000u)))
                continue;
            return true;
        }
    return false;
}
} // namespace cressim::neo::physics
