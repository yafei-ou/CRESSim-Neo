#pragma once

#include "graphics/render_resource_manager.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>
#include <vector>

namespace cressim::neo::examples::helpers
{
struct SurgicalTissueGeometry
{
    std::vector<Diligent::float3> positions;
    std::vector<std::uint32_t> tetrahedra;
    std::vector<std::uint32_t> fixed;
    graphics::MeshResourceDesc mesh;
    float volume = 0;
};

// A coarse, closed volumetric body: 27 nodes, 48 tetrahedra. This is stylized
// tissue, not an anatomical model. Cube-to-sphere mapping avoids a degenerate
// shared pole, and all six tetrahedra use the same cube diagonal.
inline SurgicalTissueGeometry makeSurgicalTissue(const Diligent::float3 &radii, float lobing,
                                                 const char *name)
{
    using Diligent::float3;
    constexpr unsigned n = 2, width = n + 1;
    SurgicalTissueGeometry result;
    result.mesh.debugName = name;
    auto id = [](unsigned x, unsigned y, unsigned z) { return x + width * (y + width * z); };
    for (unsigned z = 0; z <= n; ++z)
        for (unsigned y = 0; y <= n; ++y)
            for (unsigned x = 0; x <= n; ++x)
            {
                const float u = 2.0f * x / n - 1, v = 2.0f * y / n - 1, w = 2.0f * z / n - 1;
                float3 p{u * std::sqrt(1 - v * v / 2 - w * w / 2 + v * v * w * w / 3),
                         v * std::sqrt(1 - w * w / 2 - u * u / 2 + w * w * u * u / 3),
                         w * std::sqrt(1 - u * u / 2 - v * v / 2 + u * u * v * v / 3)};
                const float bulge = 1 + lobing * std::cos(5 * p.x) * std::cos(3 * p.y);
                p                 = {radii.x * p.x, radii.y * p.y * bulge, radii.z * p.z * bulge};
                result.positions.push_back(p);
                // Back cap is attached to surrounding anatomy; the visible front stays free.
                if (z == n) result.fixed.push_back(id(x, y, z));
            }
    auto tet = [&](unsigned a, unsigned b, unsigned c, unsigned d) {
        float sixVolume = Diligent::dot(Diligent::cross(result.positions[b] - result.positions[a],
                                                        result.positions[c] - result.positions[a]),
                                        result.positions[d] - result.positions[a]);
        if (std::abs(sixVolume) < 1e-7f)
            throw std::runtime_error("Degenerate surgical tissue cell");
        if (sixVolume < 0) std::swap(b, c);
        result.volume += std::abs(sixVolume) / 6;
        result.tetrahedra.insert(result.tetrahedra.end(), {a, b, c, d});
    };
    for (unsigned z = 0; z < n; ++z)
        for (unsigned y = 0; y < n; ++y)
            for (unsigned x = 0; x < n; ++x)
            {
                const unsigned a = id(x, y, z), b = id(x + 1, y, z), c = id(x, y + 1, z),
                               d = id(x + 1, y + 1, z);
                const unsigned e = id(x, y, z + 1), f = id(x + 1, y, z + 1),
                               g = id(x, y + 1, z + 1), h = id(x + 1, y + 1, z + 1);
                tet(a, b, d, h);
                tet(a, d, c, h);
                tet(a, c, g, h);
                tet(a, g, e, h);
                tet(a, e, f, h);
                tet(a, f, b, h);
            }
    struct Face
    {
        std::array<unsigned, 3> vertices{};
        unsigned count = 0;
    };
    std::map<std::array<unsigned, 3>, Face> faces;
    auto face = [&](unsigned a, unsigned b, unsigned c, unsigned opposite) {
        if (Diligent::dot(Diligent::cross(result.positions[b] - result.positions[a],
                                          result.positions[c] - result.positions[a]),
                          result.positions[opposite] - result.positions[a]) > 0)
            std::swap(b, c);
        std::array<unsigned, 3> key{a, b, c};
        std::sort(key.begin(), key.end());
        auto &f    = faces[key];
        f.vertices = {a, b, c};
        ++f.count;
    };
    for (unsigned i = 0; i < result.tetrahedra.size(); i += 4)
    {
        const auto *t = result.tetrahedra.data() + i;
        face(t[0], t[1], t[2], t[3]);
        face(t[0], t[1], t[3], t[2]);
        face(t[0], t[2], t[3], t[1]);
        face(t[1], t[2], t[3], t[0]);
    }
    std::map<unsigned, unsigned> renderIndices;
    for (const auto &entry : faces)
    {
        if (entry.second.count > 2) throw std::runtime_error("Non-manifold tissue mesh");
        if (entry.second.count != 1) continue;
        const auto &f       = entry.second.vertices;
        const float3 normal = Diligent::cross(result.positions[f[1]] - result.positions[f[0]],
                                              result.positions[f[2]] - result.positions[f[0]]);
        for (unsigned node : f)
        {
            auto found = renderIndices.find(node);
            if (found == renderIndices.end())
            {
                const unsigned index = static_cast<unsigned>(result.mesh.vertices.size());
                graphics::MeshResourceDesc::Vertex vertex{};
                vertex.position = result.positions[node];
                vertex.normal   = {0, 0, 0};
                result.mesh.vertices.push_back(vertex);
                found = renderIndices.emplace(node, index).first;
            }
            result.mesh.indices.push_back(found->second);
            result.mesh.vertices[found->second].normal += normal;
        }
    }
    for (auto &vertex : result.mesh.vertices)
        vertex.normal = Diligent::normalize(vertex.normal);
    return result;
}
} // namespace cressim::neo::examples::helpers
