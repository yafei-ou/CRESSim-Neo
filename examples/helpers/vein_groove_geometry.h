#pragma once

#include "cloth_patch_geometry.h"
#include <array>
#include <cmath>
#include <utility>

namespace cressim::neo::examples::helpers
{
struct VeinGrooveGeometry
{
    ClothPatchGeometry cloth;
    // Cloth index, axial station, radial station on the tube's outer layer.
    std::vector<Diligent::uint3> attachments;
    // Transition cloth index, axial station, rear outer-wall radial station.
    std::vector<Diligent::uint3> rearClearances;
    float rearClearance=0;
    unsigned axialSegments=0;
};

// A recessed background sheet wrapping behind a horizontal vein. Matching
// vertices let attachments reuse GPU distance constraints; no per-frame nearest
// triangle search, readback, or additional simulation pass is needed.
inline VeinGrooveGeometry makeVeinGroove(float length, float radius, unsigned axialSegments,
                                        unsigned radialSegments, Diligent::float3 center,
                                        float embeddedDiameterFraction = 0.33f)
{
    if (length <= 0 || radius <= 0 || axialSegments < 2 || radialSegments != 12 ||
        embeddedDiameterFraction <= 0 || embeddedDiameterFraction >= .5f)
        throw std::invalid_argument("Vein groove requires positive dimensions and a 12-sided tube");
    constexpr unsigned rows = 11;
    const unsigned columns = axialSegments + 3;
    VeinGrooveGeometry result;
    result.axialSegments=axialSegments;
    result.cloth = makeClothPatch(1, 1, 0, columns, rows);
    result.cloth.mesh.debugName = "SurgicalPocket.AttachedVeinGroove";
    const float planeZ = radius * (1 - 2 * embeddedDiameterFraction);
    result.rearClearance=.05f*radius;
    const float transitionZ=radius+result.rearClearance;
    // From the left-pocket floor, up the tissue, around the rear of the vein,
    // and onto the upper background. Coordinates below are relative to the vein.
    std::array<Diligent::float2, rows> profile{{
        {1.1f - center.y, -4.5f - center.z},
        // The lower panel recedes behind the vein. A front-facing ramp here
        // could pass underneath a sagging lumen and plug an otherwise open cut.
        {1.1f - center.y, planeZ + 2*radius},
        {-1.6f * radius, transitionZ}, {-1.2f * radius, transitionZ},
        {}, {}, {}, {}, {}, {1.2f * radius, transitionZ}, {2.2f, planeZ + .4f}}};
    for (unsigned row = 4; row <= 8; ++row)
    {
        const unsigned radial = 9 - row; // 150, 120, 90, 60, 30 degrees.
        const float angle = 6.28318530718f * radial / radialSegments;
        profile[row] = {radius * std::cos(angle), radius * std::sin(angle)};
    }
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned col = 0; col < columns; ++col)
        {
            const unsigned index = row * columns + col;
            const bool besideVein = col > 0 && col + 1 < columns;
            const float x = col == 0 ? -6.2f : col + 1 == columns ? 6.0f
                : -.5f * length + length * (col - 1) / axialSegments;
            float z = profile[row].y;
            if (!besideVein && row >= 3) z = planeZ; // Fade the groove outside its ends.
            const Diligent::float3 p = center + Diligent::float3{x, profile[row].x, z};
            result.cloth.source.objectSpaceRestPositions[index] = p;
            auto &vertex = result.cloth.mesh.vertices[index];
            vertex.position = p;
            vertex.normal = {0, 0, 0};
            vertex.texCoordU = (x + 6.2f) / 12.2f;
            vertex.texCoordV = static_cast<float>(row) / (rows - 1);
            if (besideVein && row >= 4 && row <= 8)
                result.attachments.push_back({index, col - 1, 9 - row});
            if(besideVein && (row==2 || row==3 || row==9))
                result.rearClearances.push_back({index,col-1,radialSegments/4});
        }
    result.cloth.area = 0;
    for (const auto &t : result.cloth.source.triangles)
    {
        const auto &p = result.cloth.source.objectSpaceRestPositions;
        const auto normal = Diligent::cross(p[t.y] - p[t.x], p[t.z] - p[t.x]);
        result.cloth.area += .5f * Diligent::length(normal);
        for (const auto index : {t.x, t.y, t.z}) result.cloth.mesh.vertices[index].normal += normal;
    }
    for (auto &vertex : result.cloth.mesh.vertices)
        vertex.normal = Diligent::normalize(vertex.normal);
    return result;
}
} // namespace cressim::neo::examples::helpers
