#pragma once

#include "graphics/render_resource_manager.h"
#include "physics/physics_types.h"
#include <stdexcept>

namespace cressim::neo::examples::helpers
{
struct ClothPatchGeometry
{
    physics::SoftBodyClothMeshSource source;
    graphics::MeshResourceDesc mesh;
    std::vector<std::uint32_t> attachmentIndices;
    float area = 0.0f;
};

// A shallow curved sheet, not a closed volume. Its raised perimeter helps catch
// liquid. The perimeter remains dynamic and is held by explicit attachments.
inline ClothPatchGeometry makeClothPatch(float halfWidth, float halfDepth, float rise,
                                         unsigned columns = 9, unsigned rows = 5)
{
    if (columns < 2 || rows < 2 || halfWidth <= 0 || halfDepth <= 0)
        throw std::invalid_argument("Cloth patch needs positive extents and at least 2x2 vertices");
    ClothPatchGeometry result;
    result.mesh.debugName = "ClothPatch.Surface";
    for (unsigned z = 0; z < rows; ++z)
        for (unsigned x = 0; x < columns; ++x)
        {
            const float u = 2.0f * x / (columns - 1) - 1.0f;
            const float v = 2.0f * z / (rows - 1) - 1.0f;
            const Diligent::float3 p{halfWidth * u, rise * (u * u + v * v), halfDepth * v};
            result.source.objectSpaceRestPositions.push_back(p);
            graphics::MeshResourceDesc::Vertex vertex{};
            vertex.position = p;
            vertex.normal   = Diligent::normalize(
                Diligent::float3{-2 * rise * u / halfWidth, 1, -2 * rise * v / halfDepth});
            vertex.texCoordU = (u + 1) * .5f;
            vertex.texCoordV = (v + 1) * .5f;
            result.mesh.vertices.push_back(vertex);
            if (x == 0 || z == 0 || x + 1 == columns || z + 1 == rows)
                result.attachmentIndices.push_back(z * columns + x);
        }
    auto triangle = [&](unsigned a, unsigned b, unsigned c) {
        result.source.triangles.push_back({a, b, c});
        result.mesh.indices.insert(result.mesh.indices.end(), {a, b, c});
        const auto &p = result.source.objectSpaceRestPositions;
        const auto n  = Diligent::cross(p[b] - p[a], p[c] - p[a]);
        result.area += .5f * Diligent::length(n);
    };
    for (unsigned z = 0; z + 1 < rows; ++z)
        for (unsigned x = 0; x + 1 < columns; ++x)
        {
            const auto a = z * columns + x, b = a + 1, c = a + columns, d = c + 1;
            triangle(a, c, d);
            triangle(a, d, b);
        }
    return result;
}
} // namespace cressim::neo::examples::helpers
