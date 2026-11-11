#include "../../examples/helpers/cloth_bspline_geometry.h"
#include "common/logger.h"
#include "physics/physics_world.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace cressim::neo;
using namespace cressim::neo::examples::helpers;

namespace
{
void check(bool ok, const char *message)
{
    if (!ok) throw std::runtime_error(message);
}

template <typename Function> void rejects(Function function)
{
    try
    {
        function();
    }
    catch (const std::invalid_argument &)
    {
        return;
    }
    throw std::runtime_error("Invalid spline geometry was accepted");
}

void testBasis()
{
    for (unsigned count : {4u, 5u, 6u, 9u})
        for (unsigned step = 0; step <= 100; ++step)
        {
            const float t      = step / 100.0f;
            const auto weights = clothBSplineBasis(count, t);
            check(weights.size() == count, "Wrong basis size");
            float sum = 0;
            for (const float weight : weights)
            {
                check(std::isfinite(weight) && weight >= 0, "Invalid spline basis weight");
                sum += weight;
            }
            check(std::abs(sum - 1) < 1e-6f, "B-spline weights do not sum to one");
            if (step == 0) check(weights.front() == 1, "Start endpoint is not clamped");
            if (step == 100) check(weights.back() == 1, "End endpoint is not clamped");
            if (count == 4)
            {
                const float s          = 1 - t;
                const float expected[] = {s * s * s, 3 * t * s * s, 3 * t * t * s, t * t * t};
                for (unsigned i = 0; i < 4; ++i)
                    check(std::abs(weights[i] - expected[i]) < 1e-6f,
                          "Single-span B-spline disagrees with cubic Bernstein basis");
            }
        }
    rejects([] { clothBSplineBasis(3, .5f); });
    rejects([] { clothBSplineBasis(4, -.1f); });
    rejects([] { clothBSplineBasis(4, 1.1f); });
}

void testGeometry()
{
    auto surface   = makeBowlBSplineSurface(3.8f, 1.5f, .35f);
    auto patch     = makeBSplineClothPatch(surface, 7, 5);
    const auto old = makeClothPatch(3.8f, 1.5f, .35f, 7, 5);
    check(patch.source.objectSpaceRestPositions.size() == 35 && patch.source.triangles.size() == 48,
          "Spline changed simulation resolution");
    check(patch.attachmentIndices == old.attachmentIndices && patch.attachmentIndices.size() == 20,
          "Spline changed perimeter attachments");
    check(std::abs(patch.area - old.area) < 1e-4f, "Zero-offset bowl area changed");
    for (unsigned i = 0; i < 35; ++i)
    {
        check(Diligent::length(patch.source.objectSpaceRestPositions[i] -
                               old.source.objectSpaceRestPositions[i]) < 1e-5f,
              "Zero-offset B-spline does not reproduce the old bowl");
        check(patch.mesh.vertices[i].position == patch.source.objectSpaceRestPositions[i],
              "Render and collision vertices differ");
        check(std::abs(Diligent::length(patch.mesh.vertices[i].normal) - 1) < 1e-5f,
              "Invalid render normal");
    }
    surface.controlPoints[5].y += 1;   // Interior handle, not a simulated vertex.
    surface.controlPoints[0].x -= .2f; // Reshape the outline too.
    patch                 = makeBSplineClothPatch(surface, 7, 5);
    const unsigned middle = 2 * 7 + 3;
    check(std::abs(patch.source.objectSpaceRestPositions[middle].y -
                   old.source.objectSpaceRestPositions[middle].y - 9.0f / 64) < 1e-5f,
          "Interior handle has incorrect influence");
    check(patch.source.objectSpaceRestPositions.front() == surface.controlPoints.front(),
          "Corner control did not move the cloth outline");
    check(std::abs(patch.source.objectSpaceRestPositions[3].y -
                   old.source.objectSpaceRestPositions[3].y) < 1e-6f,
          "Interior handle unexpectedly changed the front boundary height");

    physics::PhysicsWorld world;
    physics::SoftBodyState body{};
    body.entityId         = 1;
    body.source.kind      = physics::SoftBodySourceKind::ClothMesh;
    body.source.clothMesh = patch.source;
    check(world.upsertSoftBody(body), "Sculpted B-spline cloth was rejected by physics");
    world.ensureDerivedStateUpToDate();
    check(world.softEdges().size() == 82 && world.softBends().size() == 62 &&
              world.softTets().empty(),
          "Unexpected B-spline cloth constraints");
    bool curved = false;
    for (const auto &bend : world.softBends())
    {
        check(std::isfinite(bend.restAngle), "Nonfinite spline rest bend");
        curved = curved || std::abs(bend.restAngle) > .001f;
    }
    check(curved, "Sculpted shape was not preserved as bending rest shape");
}

void testSeededShapes()
{
    const auto base = makeBowlBSplineSurface(3.8f, 1.5f, .35f);
    const ClothShapeSettings settings{1u, .30f, .15f};
    const auto first     = makeSeededBowlBSplineSurface(3.8f, 1.5f, .35f, settings);
    const auto different = makeSeededBowlBSplineSurface(3.8f, 1.5f, .35f, {2u, .30f, .15f});
    const auto repeated  = makeSeededBowlBSplineSurface(3.8f, 1.5f, .35f, settings);
    check(first.controlPoints == repeated.controlPoints, "Seed depends on previous generation");
    check(first.controlPoints != different.controlPoints, "Different seeds have identical shapes");
    // Seed 1's first three uint32 outputs, reduced to their upper 24 bits.
    // This fixture protects launch-to-launch stability from accidental RNG changes.
    const Diligent::float3 expected{base.controlPoints[0].x + (3967065.0f / 8388608 - 1) * .15f,
                                    base.controlPoints[0].y + (6195333.0f / 8388608 - 1) * .30f,
                                    base.controlPoints[0].z + (8459777.0f / 8388608 - 1) * .15f};
    check(first.controlPoints[0] == expected, "Seed 1's fixed pattern changed");
    const auto heightOnly  = makeSeededBowlBSplineSurface(3.8f, 1.5f, .35f, {1u, .30f, 0});
    const auto outlineOnly = makeSeededBowlBSplineSurface(3.8f, 1.5f, .35f, {1u, 0, .15f});
    for (unsigned i = 0; i < 16; ++i)
    {
        const auto offset = first.controlPoints[i] - base.controlPoints[i];
        check(std::abs(offset.y) <= .300001f && std::abs(offset.x) <= .150001f &&
                  std::abs(offset.z) <= .150001f,
              "Variation exceeded its bound");
        check(heightOnly.controlPoints[i].y == first.controlPoints[i].y &&
                  outlineOnly.controlPoints[i].x == first.controlPoints[i].x &&
                  outlineOnly.controlPoints[i].z == first.controlPoints[i].z,
              "Changing one variation reshuffled another");
        if (i / 4 > 0 && i / 4 < 3 && i % 4 > 0 && i % 4 < 3)
            check(offset.x == 0 && offset.z == 0, "Outline moved an interior handle");
    }
    for (const std::uint32_t seed : {0u, 1u, 2u, 0xffffffffu})
        check(makeSeededBowlBSplineSurface(3.8f, 1.5f, .35f, {seed, 0, 0}).controlPoints ==
                  base.controlPoints,
              "Zero variation did not restore the original bowl");
    const auto patch       = makeBSplineClothPatch(first);
    const auto repeatPatch = makeBSplineClothPatch(repeated);
    check(patch.source.objectSpaceRestPositions == repeatPatch.source.objectSpaceRestPositions,
          "Same seed generated different simulated cloth points");
    check(patch.source.objectSpaceRestPositions.size() == 35 &&
              patch.source.triangles.size() == 48 && patch.attachmentIndices.size() == 20,
          "Seeded shape changed simulation cost or attachments");
    // Large requested outlines are safely capped. Check projected triangle
    // orientation across many seeds, including a narrow sheet at the cap.
    for (std::uint32_t seed = 0; seed < 100; ++seed)
    {
        const auto capped = makeSeededBowlBSplineSurface(3.2f, .85f, .15f, {seed, .35f, 100});
        check(capped.controlPoints ==
                  makeSeededBowlBSplineSurface(3.2f, .85f, .15f, {seed, .35f, .15f * .85f})
                      .controlPoints,
              "Outline safety cap was not applied");
        const auto mesh = makeBSplineClothPatch(capped);
        const auto &p   = mesh.source.objectSpaceRestPositions;
        for (const auto &t : mesh.source.triangles)
            check(Diligent::cross(p[t.y] - p[t.x], p[t.z] - p[t.x]).y > 0,
                  "Seeded outline folded or reversed a triangle");
    }
    rejects([] { makeSeededBowlBSplineSurface(1, 1, 0, {1, -1, 0}); });
    rejects([] { makeSeededBowlBSplineSurface(1, 1, 0, {1, 0, -1}); });
    rejects([] {
        makeSeededBowlBSplineSurface(1, 1, 0, {1, std::numeric_limits<float>::infinity(), 0});
    });
    rejects([] {
        makeSeededBowlBSplineSurface(1, 1, 0, {1, 0, std::numeric_limits<float>::quiet_NaN()});
    });
}

void testMultipleSpansAndFailures()
{
    ClothBSplineSurface surface;
    surface.columns = 5;
    surface.rows    = 6;
    // Greville coordinates are the mean of each control's three interior knots.
    // Using these as X/Z coordinates must reproduce a linear plane exactly.
    auto coordinate = [](unsigned i, unsigned count) {
        float sum = 0;
        for (unsigned j = 1; j <= 3; ++j)
            sum += std::clamp((static_cast<float>(i + j) - 3) / (count - 3), 0.0f, 1.0f);
        return sum / 3;
    };
    for (unsigned row = 0; row < surface.rows; ++row)
        for (unsigned column = 0; column < surface.columns; ++column)
            surface.controlPoints.push_back(
                {coordinate(column, surface.columns), 2, coordinate(row, surface.rows)});
    const auto patch = makeBSplineClothPatch(surface, 13, 11);
    for (unsigned row = 0; row < 11; ++row)
        for (unsigned column = 0; column < 13; ++column)
        {
            const auto &p = patch.source.objectSpaceRestPositions[row * 13 + column];
            check(Diligent::length(p - Diligent::float3{column / 12.0f, 2, row / 10.0f}) < 1e-5f,
                  "Multi-span surface does not reproduce an affine plane");
        }
    auto bad = surface;
    bad.controlPoints.pop_back();
    rejects([&] { makeBSplineClothPatch(bad); });
    bad                    = surface;
    bad.controlPoints[5].y = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { makeBSplineClothPatch(bad); });
    rejects([&] { makeBSplineClothPatch(surface, 1, 5); });
    bad = surface;
    for (auto &p : bad.controlPoints)
        p = {0, 0, 0};
    rejects([&] { makeBSplineClothPatch(bad); });
    rejects([] { makeBowlBSplineSurface(0, 1, 0); });
}
} // namespace

int main()
{
    try
    {
        testBasis();
        testGeometry();
        testSeededShapes();
        testMultipleSpansAndFailures();
    }
    catch (const std::exception &error)
    {
        CRESSIM_LOG_ERROR(error.what());
        return 1;
    }
    CRESSIM_LOG_INFO("B-spline basis, cloth shape, constraints and validation checks passed.\n");
    return 0;
}
