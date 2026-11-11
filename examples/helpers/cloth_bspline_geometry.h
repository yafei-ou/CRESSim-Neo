#pragma once

#include "cloth_patch_geometry.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace cressim::neo::examples::helpers
{
// Cubic in both directions, with uniformly spaced interior knots and clamped
// ends. A knot is a parameter value separating adjacent polynomial pieces.
// Four controls per direction give the single-span (Bezier) special case;
// larger grids give a multi-span B-spline. These controls are authoring handles,
// NOT extra simulated particles. Points are row-major: row * columns + column.
struct ClothBSplineSurface
{
    unsigned columns = 4;
    unsigned rows    = 4;
    std::vector<Diligent::float3> controlPoints;
};

inline std::vector<float> clothBSplineBasis(unsigned count, float t)
{
    if (count < 4 || !std::isfinite(t) || t < 0 || t > 1)
        throw std::invalid_argument("Cubic B-spline requires >=4 controls and parameter in [0,1]");
    // Open uniform knot vector: 0,0,0,0, interior knots, 1,1,1,1.
    std::vector<float> knots(static_cast<std::size_t>(count) + 4, 1.0f);
    for (unsigned i = 0; i < 4; ++i)
        knots[i] = 0;
    for (unsigned i = 4; i < count; ++i)
        knots[i] = static_cast<float>(i - 3) / (count - 3);
    std::vector<float> weights(static_cast<std::size_t>(count) + 3, 0.0f);
    if (t == 1.0f)
    {
        weights[count - 1] = 1;
        weights.resize(count);
        return weights;
    }
    for (std::size_t i = 0; i < weights.size(); ++i)
        weights[i] = knots[i] <= t && t < knots[i + 1] ? 1.0f : 0.0f;
    // Cox-de Boor recurrence. Increasing i preserves the old i+1 value.
    for (unsigned degree = 1; degree <= 3; ++degree)
        for (std::size_t i = 0; i < weights.size() - degree; ++i)
        {
            const float left  = knots[i + degree] - knots[i];
            const float right = knots[i + degree + 1] - knots[i + 1];
            weights[i]        = (left > 0 ? (t - knots[i]) / left * weights[i] : 0) +
                         (right > 0 ? (knots[i + degree + 1] - t) / right * weights[i + 1] : 0);
        }
    weights.resize(count);
    return weights;
}

// Start from the old bowl shape exactly, before applying optional variation.
// Cubic coefficients {1,-1/3,-1/3,1} reproduce the quadratic (2*t-1)^2.
inline ClothBSplineSurface makeBowlBSplineSurface(float halfWidth, float halfDepth, float rise)
{
    if (!std::isfinite(halfWidth) || !std::isfinite(halfDepth) || !std::isfinite(rise) ||
        halfWidth <= 0 || halfDepth <= 0)
        throw std::invalid_argument(
            "B-spline bowl requires finite positive extents and finite rise");
    ClothBSplineSurface surface;
    constexpr float height[4] = {1.0f, -1.0f / 3, -1.0f / 3, 1.0f};
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 4; ++column)
            surface.controlPoints.push_back({halfWidth * (2.0f * column / 3 - 1),
                                             rise * (height[column] + height[row]),
                                             halfDepth * (2.0f * row / 3 - 1)});
    return surface;
}

struct ClothShapeSettings
{
    std::uint32_t seed     = 1;
    float heightVariation  = 0; // Local units: maximum vertical handle offset.
    float outlineVariation = 0; // Local units: maximum perimeter X/Z offset.
};

// Generate shaping handles once at startup. An explicit integer generator and
// conversion avoid clock/global RNG state and library-specific distributions.
// Same seed and settings reproduce the same initial surface across launches.
inline ClothBSplineSurface makeSeededBowlBSplineSurface(float halfWidth, float halfDepth,
                                                        float rise, const ClothShapeSettings &shape)
{
    if (!std::isfinite(shape.heightVariation) || shape.heightVariation < 0 ||
        !std::isfinite(shape.outlineVariation) || shape.outlineVariation < 0)
        throw std::invalid_argument("Cloth shape variations must be finite and nonnegative");
    auto surface        = makeBowlBSplineSurface(halfWidth, halfDepth, rise);
    std::uint32_t state = shape.seed;
    auto randomSigned   = [&state]() {
        state = state * 1664525u + 1013904223u; // Defined uint32 wraparound; seed 0 works too.
        return static_cast<float>(state >> 8) * (2.0f / 16777216.0f) - 1.0f;
    };
    // Bound horizontal distortion to preserve the ordering of the sheet. For
    // this 4x4 patch, derivative perturbations are <=6*offset per axis; this
    // limit keeps the X/Z mapping strictly diagonally dominant (no folds).
    const float outline = std::min(shape.outlineVariation, 0.15f * std::min(halfWidth, halfDepth));
    for (unsigned row = 0; row < 4; ++row)
        for (unsigned column = 0; column < 4; ++column)
        {
            // Always consume all three values, including at zero amplitude, so
            // changing one variation does not reshuffle the other variation.
            const float x = randomSigned(), y = randomSigned(), z = randomSigned();
            auto &p = surface.controlPoints[row * 4 + column];
            p.y += y * shape.heightVariation;
            if (row == 0 || row == 3 || column == 0 || column == 3)
            {
                p.x += x * outline;
                p.z += z * outline;
            }
        }
    return surface;
}

// Evaluate only at startup. Rendering and physics share the same sampled
// vertices and triangles, so a smooth mathematical surface cannot introduce
// a mismatch between the visible cloth and blood collision geometry.
inline ClothPatchGeometry makeBSplineClothPatch(const ClothBSplineSurface &surface,
                                                unsigned columns = 7, unsigned rows = 5)
{
    if (surface.columns < 4 || surface.rows < 4 ||
        surface.controlPoints.size() / surface.columns != surface.rows ||
        surface.controlPoints.size() % surface.columns != 0)
        throw std::invalid_argument("B-spline control grid must match its >=4x4 dimensions");
    if (columns < 2 || rows < 2 || columns > std::numeric_limits<std::uint32_t>::max() / rows)
        throw std::invalid_argument("Invalid B-spline cloth sampling resolution");
    for (const auto &p : surface.controlPoints)
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z))
            throw std::invalid_argument("B-spline control points must be finite");
    std::vector<std::vector<float>> uWeights, vWeights;
    for (unsigned x = 0; x < columns; ++x)
        uWeights.push_back(
            clothBSplineBasis(surface.columns, static_cast<float>(x) / (columns - 1)));
    for (unsigned z = 0; z < rows; ++z)
        vWeights.push_back(clothBSplineBasis(surface.rows, static_cast<float>(z) / (rows - 1)));

    ClothPatchGeometry result;
    result.mesh.debugName = "ClothBSpline.Surface";
    for (unsigned z = 0; z < rows; ++z)
        for (unsigned x = 0; x < columns; ++x)
        {
            Diligent::float3 p{0, 0, 0};
            for (unsigned row = 0; row < surface.rows; ++row)
                for (unsigned column = 0; column < surface.columns; ++column)
                    p += surface.controlPoints[static_cast<std::size_t>(row) * surface.columns +
                                               column] *
                         (uWeights[x][column] * vWeights[z][row]);
            result.source.objectSpaceRestPositions.push_back(p);
            graphics::MeshResourceDesc::Vertex vertex{};
            vertex.position  = p;
            vertex.normal    = {0, 0, 0};
            vertex.texCoordU = static_cast<float>(x) / (columns - 1);
            vertex.texCoordV = static_cast<float>(z) / (rows - 1);
            result.mesh.vertices.push_back(vertex);
            if (x == 0 || z == 0 || x + 1 == columns || z + 1 == rows)
                result.attachmentIndices.push_back(z * columns + x);
        }
    auto triangle = [&](unsigned a, unsigned b, unsigned c) {
        const auto &p           = result.source.objectSpaceRestPositions;
        const auto n            = Diligent::cross(p[b] - p[a], p[c] - p[a]);
        const float areaSquared = Diligent::dot(n, n);
        if (!std::isfinite(areaSquared) || areaSquared <= 1e-16f)
            throw std::invalid_argument("B-spline controls produced a degenerate cloth triangle");
        result.source.triangles.push_back({a, b, c});
        result.mesh.indices.insert(result.mesh.indices.end(), {a, b, c});
        result.area += .5f * std::sqrt(areaSquared);
        result.mesh.vertices[a].normal += n;
        result.mesh.vertices[b].normal += n;
        result.mesh.vertices[c].normal += n;
    };
    for (unsigned z = 0; z + 1 < rows; ++z)
        for (unsigned x = 0; x + 1 < columns; ++x)
        {
            const auto a = z * columns + x, b = a + 1, c = a + columns, d = c + 1;
            triangle(a, c, d);
            triangle(a, d, b);
        }
    for (auto &vertex : result.mesh.vertices)
    {
        const float lengthSquared = Diligent::dot(vertex.normal, vertex.normal);
        if (!std::isfinite(lengthSquared) || lengthSquared <= 1e-16f)
            throw std::invalid_argument(
                "B-spline controls produced opposing/degenerate cloth faces");
        vertex.normal /= std::sqrt(lengthSquared);
    }
    return result;
}
} // namespace cressim::neo::examples::helpers
