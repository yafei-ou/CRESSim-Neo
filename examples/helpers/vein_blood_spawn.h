#pragma once

#include "DiligentEngine/DiligentCore/Common/interface/BasicMath.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace cressim::neo::examples::helpers
{
using VeinRing = std::array<Diligent::float3, 12>;
using SpawnTriangle = std::array<Diligent::float3, 3>;

inline float spawnTriangleDistanceSquared(const Diligent::float3 &p, const SpawnTriangle &t)
{
    using namespace Diligent;
    const auto n = cross(t[1] - t[0], t[2] - t[0]);
    const float nn = dot(n, n);
    if (nn > 1e-16f)
    {
        const float height = dot(p - t[0], n);
        const auto projected = p - n * (height / nn);
        if (dot(cross(t[1] - t[0], projected - t[0]), n) >= 0 &&
            dot(cross(t[2] - t[1], projected - t[1]), n) >= 0 &&
            dot(cross(t[0] - t[2], projected - t[2]), n) >= 0)
            return height * height / nn;
    }
    float distance = std::numeric_limits<float>::max();
    for (unsigned i = 0; i < 3; ++i)
    {
        const auto a = t[i], edge = t[(i + 1) % 3] - a;
        const float s = std::clamp(dot(p - a, edge) / std::max(dot(edge, edge), 1e-16f), 0.f, 1.f);
        const auto d = p - (a + edge * s);
        distance = std::min(distance, dot(d, d));
    }
    return distance;
}

inline bool insideVeinSection(const Diligent::float3 &p, const VeinRing &ring)
{
    // The example vein runs along X. Use its current YZ cross-section, including
    // concavities, rather than assuming the deformed lumen is still a circle.
    bool inside = false;
    for (unsigned i = 0, j = 11; i < 12; j = i++)
    {
        const auto &a = ring[i], &b = ring[j];
        if ((a.z > p.z) != (b.z > p.z) &&
            p.y < (b.y - a.y) * (p.z - a.z) / (b.z - a.z) + a.y)
            inside = !inside;
    }
    return inside;
}

// Only for the horizontal procedural vein example. Fits cross-section slices
// without shrinking particles or removing any. A squeezed lumen can require
// rearranging a rectangular slice into a staggered arrangement.
// All results are staged: on failure the caller must leave the old pool untouched.
inline bool fitBloodInsideVein(const std::vector<VeinRing> &rings, float restLength,
                              const std::vector<Diligent::float3> &localSpawn,
                              float radius, const std::vector<SpawnTriangle> &walls,
                              std::vector<Diligent::float3> &result, std::string *reason = nullptr)
{
    using namespace Diligent;
    if (rings.size() < 2 || restLength <= 0 || radius <= 0) return false;
    for (const auto &ring : rings)
        for (const auto &p : ring)
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) return false;
    const float clearance = radius * 1.10f;
    const float clearanceSquared = clearance * clearance;
    std::map<float, std::vector<unsigned>> slices;
    for (unsigned i = 0; i < localSpawn.size(); ++i)
    {
        const auto &p = localSpawn[i];
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
            std::abs(p.x) + clearance >= restLength * .5f) return false;
        slices[p.x].push_back(i);
    }
    std::vector<float3> fitted(localSpawn.size());
    float tubeCenterX = 0;
    for (unsigned r = 0; r < 12; ++r)
        tubeCenterX += (rings.front()[r].x + rings.back()[r].x) / 24.f;
    for (const auto &slice : slices)
    {
        const float x = slice.first;
        const auto &indices = slice.second;
        const float station = (x / restLength + .5f) * (rings.size() - 1);
        const unsigned a = std::min(static_cast<unsigned>(station), unsigned(rings.size() - 2));
        const float fraction = station - a;
        VeinRing ring{};
        float3 center{};
        for (unsigned i = 0; i < 12; ++i)
        {
            ring[i] = rings[a][i] * (1 - fraction) + rings[a + 1][i] * fraction;
            center += ring[i] / 12.f;
        }
        // Preserve axial spacing, rather than inheriting small axial compression.
        // Actual wall-distance tests below still validate the displaced cross-section.
        center.x = tubeCenterX + x;
        // A slice keeps its original internal spacing, but follows the current
        // tube location instead of the undeformed spawn's absolute Y/Z position.
        float3 offsetMean{};
        for (auto i : indices) offsetMean += localSpawn[i] / float(indices.size());
        float minY = ring[0].y, maxY = minY, minZ = ring[0].z, maxZ = minZ;
        for (const auto &p : ring)
        {
            minY = std::min(minY, p.y); maxY = std::max(maxY, p.y);
            minZ = std::min(minZ, p.z); maxZ = std::max(maxZ, p.z);
        }
        std::vector<float3> candidates{center};
        for (unsigned y = 0; y <= 20; ++y)
            for (unsigned z = 0; z <= 20; ++z)
                candidates.push_back({center.x, minY + (maxY - minY) * y / 20.f,
                                     minZ + (maxZ - minZ) * z / 20.f});
        std::stable_sort(candidates.begin(), candidates.end(), [&](const auto &p, const auto &q) {
            return dot(p - center, p - center) < dot(q - center, q - center);
        });
        bool found = false;
        for (const auto &candidate : candidates)
        {
            bool valid = true;
            for (auto i : indices)
            {
                const float3 p = candidate + float3{0, localSpawn[i].y - offsetMean.y,
                                                      localSpawn[i].z - offsetMean.z};
                if (!insideVeinSection(p, ring)) { valid = false; break; }
                // Test real current triangles: the tube wall AND surrounding cloth.
                for (const auto &wall : walls)
                    if (spawnTriangleDistanceSquared(p, wall) < clearanceSquared)
                    { valid = false; break; }
                if (!valid) break;
                fitted[i] = p;
            }
            if (valid) { found = true; break; }
        }
        if (!found)
        {
            // Cloth can occupy part of the deformed lumen. Try a staggered slice
            // in the remaining space instead of forcing the original 2-by-2 box.
            std::vector<float3> freePoints;
            for (const auto &p : candidates)
            {
                if (!insideVeinSection(p, ring)) continue;
                bool clear = true;
                for (const auto &wall : walls)
                    if (spawnTriangleDistanceSquared(p, wall) < clearanceSquared)
                    { clear = false; break; }
                if (clear) freePoints.push_back(p);
            }
            std::vector<float3> chosen;
            unsigned attempts = 0;
            std::function<bool(unsigned)> pack = [&](unsigned start) {
                if (chosen.size() == indices.size()) return true;
                if (++attempts > 20000) return false;
                for (unsigned c = start; c < freePoints.size(); ++c)
                {
                    if (attempts > 20000) return false;
                    if (freePoints.size() - c < indices.size() - chosen.size()) break;
                    bool separated = true;
                    for (const auto &q : chosen)
                        if (dot(freePoints[c] - q, freePoints[c] - q) < 4 * radius * radius)
                        { separated = false; break; }
                    if (!separated) continue;
                    chosen.push_back(freePoints[c]);
                    if (pack(c + 1)) return true;
                    chosen.pop_back();
                }
                return false;
            };
            if (!pack(0))
            {
                if (reason) *reason = "No wall clearance at axial position " + std::to_string(x);
                return false;
            }
            for (unsigned i = 0; i < indices.size(); ++i) fitted[indices[i]] = chosen[i];
        }
    }
    // Adjacent axial slices also must not introduce overlapping particles.
    for (unsigned i = 0; i < fitted.size(); ++i)
        for (unsigned j = 0; j < i; ++j)
        {
            const auto delta = fitted[i] - fitted[j];
            if (dot(delta, delta) < 4 * radius * radius * .999f)
            {
                if (reason) *reason = "Adjacent spawn particles are too close: " +
                    std::to_string(std::sqrt(dot(delta, delta)));
                return false;
            }
        }
    result = std::move(fitted);
    return true;
}
} // namespace cressim::neo::examples::helpers
