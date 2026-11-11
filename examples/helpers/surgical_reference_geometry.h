#pragma once

#include "cloth_patch_geometry.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace cressim::neo::examples::helpers
{
// A stylized camera composition, not a reconstruction of anatomical measurements.
// Height is world Y. All visible vertices are also collision vertices.
inline float surgicalReferenceHeight(bool foreground, float x, float z)
{
    if (!foreground)
    {
        const float back = std::max(0.0f, z - 1.8f);
        // The low region is on the LEFT, not underneath the foreground organ.
        // Flatten the hidden right-hand floor to avoid intersecting its pockets.
        const float side = std::min(x + 2.6f, 2.6f);
        const float frontLip = (z + 2.5f) / .8f;
        // A broad, shallow left pocket instead of a narrow drainage channel.
        // The front lip is beyond the visible pool and sampled at z=-2.5.
        // Blood arriving from the foreground can spread over this low floor.
        return 1.10f + .012f * side * side + .015f * (z - .6f) * (z - .6f) +
               .55f * back * back + .65f * std::exp(-frontLip * frontLip) +
               .015f * std::sin(1.7f * x + .6f * z) * std::sin(1.3f * z);
    }
    const float nx = (x - 3.3f) / 6.7f, nz = (z + 1.6f) / 5.0f;
    float y = .3f + 2.45f * std::sqrt(std::max(.02f, 1 - nx * nx - nz * nz));
    y += .10f * std::sin(1.5f * x + .5f) * std::cos(1.4f * z);
    // Real, broad depressions: liquid can collect here, unlike a painted stain.
    auto pocket = [&](float cx, float cz, float width, float depth) {
        const float dx = (x - cx) / width, dz = (z - cz) / width;
        return depth * std::exp(-2 * (dx * dx + dz * dz));
    };
    // Original depressions: retention is provided by the curled OUTER EDGE,
    // not by making these pockets deeper or wider.
    constexpr float kUpperPocketWidth = .95f, kUpperPocketDepth = .35f;
    constexpr float kLowerPocketWidth = .85f, kLowerPocketDepth = .50f;
    y -= pocket(.6f, -.5f, kUpperPocketWidth, kUpperPocketDepth) +
         pocket(1.5f, -2.0f, kLowerPocketWidth, kLowerPocketDepth);

    // Replace the narrow trough beside the left retaining edge with a broad,
    // gently curved collecting floor. This spans multiple existing columns,
    // so both the rendered sheet and its collision triangles get the change.
    // Fade out before the two authored pocket centers and the sheet perimeter.
    // Apply BEFORE the rim below: its height and crest remain unchanged.
    auto smoothRamp = [](float lo, float hi, float value) {
        const float t = std::clamp((value - lo) / (hi - lo), 0.0f, 1.0f);
        return t * t * (3.0f - 2.0f * t);
    };
    const float channelBlend =
        smoothRamp(-2.7f, -1.8f, x) * (1.0f - smoothRamp(-.3f, .6f, x)) *
        smoothRamp(-2.7f, -1.8f, z) * (1.0f - smoothRamp(.6f, 1.5f, z));
    constexpr float kChannelFloorHeight = 2.35f;
    const float channelX = x + 1.05f, channelZ = z + .6f;
    const float channelFloor = kChannelFloorHeight + .025f * channelX * channelX +
                               .02f * channelZ * channelZ;
    y += channelBlend * (channelFloor - y);

    // Curl the quarter-sphere's curved edge, including where it is cropped by
    // the cloth's rectangular ends. Leave the pocket centers unchanged.
    // Broad enough to survive sampling on the existing 13 x 11 collision mesh.
    constexpr float kForegroundRimHeight = 3.0f; // Absolute Y, before scene scaling.
    constexpr float kForegroundRimWidth = 1.35f;
    constexpr float kForegroundRimCrestWidth = .45f;
    const float curvedEdgeDistance = (1.0f - std::sqrt(nx * nx + nz * nz)) * 5.0f;
    const float edgeDistance = std::min({curvedEdgeDistance, x + 4.8f, 6.0f - x,
                                       z + 5.5f, 1.8f - z});
    const float t = std::clamp((std::abs(edgeDistance) - kForegroundRimCrestWidth) /
                               (kForegroundRimWidth - kForegroundRimCrestWidth), 0.0f, 1.0f);
    const float curl = 1.0f - t * t * (3.0f - 2.0f * t);
    return y + curl * std::max(kForegroundRimHeight - y, 0.0f);
}

inline ClothPatchGeometry makeSurgicalReferenceCloth(bool foreground, float scale = 1.0f)
{
    if (!std::isfinite(scale) || scale <= 0)
        throw std::invalid_argument("Reference scene scale must be finite and positive");
    // 143 + 81 points. Keep fine vessels in a texture, not the physics mesh.
    const unsigned columns = foreground ? 13 : 9, rows = foreground ? 11 : 9;
    const float xmin = foreground ? -4.8f : -6.2f;
    const float xmax = 6.0f, zmin = -4.5f, zmax = foreground ? 1.8f : 5.0f;
    auto result = makeClothPatch(1, 1, 0, columns, rows);
    result.mesh.debugName =
        foreground ? "SurgicalReference.BulgingSheet" : "SurgicalReference.Recess";
    for (unsigned row = 0; row < rows; ++row)
        for (unsigned column = 0; column < columns; ++column)
        {
            const unsigned i = row * columns + column;
            const float u    = static_cast<float>(column) / (columns - 1);
            const float v    = static_cast<float>(row) / (rows - 1);
            const float x = xmin + (xmax - xmin) * u;
            // Continue the front silhouette beyond the camera crop; otherwise
            // the rectangular cloth edge exposes a strip of the backing sheet.
            constexpr float rearRows[] = {-4.5f, -2.5f, -.5f, .8f, 1.5f, 2.0f, 2.6f, 3.6f, 5.0f};
            const float z = foreground ? (row == 0 ? -5.5f : zmin + (zmax - zmin) * v)
                                       : rearRows[row];
            const Diligent::float3 p =
                Diligent::float3{x, surgicalReferenceHeight(foreground, x, z), z} * scale;
            result.source.objectSpaceRestPositions[i] = p;
            auto &vertex                              = result.mesh.vertices[i];
            vertex.position                           = p;
            vertex.normal                             = {0, 0, 0};
            // Separate fascia texture on the rear; keep the painted crease on the front.
            vertex.texCoordU = foreground ? .28f + .72f * u : u;
            vertex.texCoordV = v;
        }
    result.area = 0;
    for (const auto &t : result.source.triangles)
    {
        const auto &p     = result.source.objectSpaceRestPositions;
        const auto normal = Diligent::cross(p[t.y] - p[t.x], p[t.z] - p[t.x]);
        result.area += .5f * Diligent::length(normal);
        for (const auto i : {t.x, t.y, t.z})
            result.mesh.vertices[i].normal += normal;
    }
    for (auto &vertex : result.mesh.vertices)
        vertex.normal = Diligent::normalize(vertex.normal);
    return result;
}
} // namespace cressim::neo::examples::helpers
