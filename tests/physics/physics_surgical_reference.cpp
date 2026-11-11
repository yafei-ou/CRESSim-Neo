#include "../../examples/helpers/surgical_reference_geometry.h"
#include "common/logger.h"
#include "physics/physics_world.h"
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace cressim::neo;

int main()
{
    try
    {
        physics::PhysicsWorld world;
        unsigned expectedEdges = 0, expectedBends = 0;
        for (bool foreground : {false, true})
        {
            const auto patch       = examples::helpers::makeSurgicalReferenceCloth(foreground);
            const unsigned columns = foreground ? 13 : 9, rows = foreground ? 11 : 9;
            auto check = [](bool ok, const char *message) {
                if (!ok) throw std::runtime_error(message);
            };
            check(patch.source.objectSpaceRestPositions.size() == columns * rows,
                  "Unexpected reference cloth point count");
            check(patch.attachmentIndices.size() == 2 * columns + 2 * rows - 4,
                  "Unexpected perimeter attachments");
            check(std::isfinite(patch.area) && patch.area > 0, "Invalid tissue area");
            constexpr float scale = .55f;
            const auto small = examples::helpers::makeSurgicalReferenceCloth(foreground, scale);
            check(small.source.triangles == patch.source.triangles &&
                      small.attachmentIndices == patch.attachmentIndices,
                  "Scaling added geometry or changed attachments");
            check(std::abs(small.area / patch.area - scale * scale) < 1e-5f,
                  "Scaled area is incorrect for tissue mass calculation");
            for (unsigned i = 0; i < patch.mesh.vertices.size(); ++i)
            {
                const auto &v = patch.mesh.vertices[i];
                check(v.position == patch.source.objectSpaceRestPositions[i],
                      "Visible surface differs from collision surface");
                check(std::abs(Diligent::length(v.normal) - 1) < 1e-5f, "Invalid surface normal");
                check(Diligent::length(small.source.objectSpaceRestPositions[i] -
                                      patch.source.objectSpaceRestPositions[i] * scale) < 1e-6f &&
                          small.mesh.vertices[i].position == small.source.objectSpaceRestPositions[i],
                      "Visual and physical scaling disagree");
            }
            for (const auto &t : patch.source.triangles)
            {
                const auto &p = patch.source.objectSpaceRestPositions;
                check(Diligent::cross(p[t.y] - p[t.x], p[t.z] - p[t.x]).y > 0,
                      "Folded reference surface");
            }
            if (foreground)
            {
                // Both depressions must survive sampling, not merely exist
                // in a smooth formula between the actual collision points.
                const auto &p = patch.source.objectSpaceRestPositions;
                // The previous narrow V-shaped trough stacked blood beside
                // the retaining rim. Its replacement must cover actual mesh
                // columns, not only smooth out the formula between vertices.
                float floorMin = std::numeric_limits<float>::infinity();
                float floorMax = -std::numeric_limits<float>::infinity();
                for (const unsigned row : {6u, 7u})
                {
                    for (const unsigned column : {4u, 5u})
                    {
                        const float height = p[row * columns + column].y;
                        floorMin = std::min(floorMin, height);
                        floorMax = std::max(floorMax, height);
                    }
                    check(std::abs(p[row * columns + 2u].y - 3.0f) < 1e-6f,
                          "Broader collecting floor changed the retaining crest");
                }
                check(floorMin >= 2.30f && floorMax <= 2.42f && floorMax - floorMin < .05f,
                      "Collecting floor no longer spans a broad, gently curved area");
                for (const unsigned i : {6u * columns + 6u, 4u * columns + 7u})
                {
                    // Regression: do not deepen the pockets to gain retention.
                    const float x = p[i].x, z = p[i].z;
                    const float nx = (x - 3.3f) / 6.7f, nz = (z + 1.6f) / 5.0f;
                    const auto originalPocket = [&](float cx, float cz, float width, float depth) {
                        const float dx = (x - cx) / width, dz = (z - cz) / width;
                        return depth * std::exp(-2 * (dx * dx + dz * dz));
                    };
                    const float originalHeight = .3f + 2.45f * std::sqrt(std::max(.02f, 1 - nx * nx - nz * nz)) +
                        .10f * std::sin(1.5f * x + .5f) * std::cos(1.4f * z) -
                        originalPocket(.6f, -.5f, .95f, .35f) - originalPocket(1.5f, -2.0f, .85f, .50f);
                    check(std::abs(p[i].y - originalHeight) < 1e-6f,
                          "Edge-retention change modified the original pocket floor");
                    for (const unsigned j : {i - 1, i + 1, i - columns, i + columns})
                        check(p[j].y > p[i].y, "Foreground pocket is not a sampled local minimum");
                    // Find the lowest escape route over actual triangle edges,
                    // including diagonals. A mere local dip can still drain.
                    std::vector<std::vector<unsigned>> adjacent(p.size());
                    for (const auto &triangle : patch.source.triangles)
                        for (unsigned a : {triangle.x, triangle.y, triangle.z})
                            for (unsigned b : {triangle.x, triangle.y, triangle.z})
                                if (a != b) adjacent[a].push_back(b);
                    std::vector<float> crest(p.size(), std::numeric_limits<float>::infinity());
                    std::vector<bool> visited(p.size(), false);
                    crest[i] = p[i].y;
                    for (unsigned step = 0; step < p.size(); ++step)
                    {
                        unsigned nearest = unsigned(p.size());
                        for (unsigned j = 0; j < p.size(); ++j)
                            if (!visited[j] && (nearest == p.size() || crest[j] < crest[nearest]))
                                nearest = j;
                        visited[nearest] = true;
                        for (unsigned j : adjacent[nearest])
                            crest[j] = std::min(crest[j], std::max(crest[nearest], p[j].y));
                    }
                    float spillHeight = std::numeric_limits<float>::infinity();
                    for (unsigned j : patch.attachmentIndices)
                        spillHeight = std::min(spillHeight, crest[j]);
                    CRESSIM_LOG_INFO("Foreground basin vertex=", i,
                                     " retained depth=", spillHeight - p[i].y, "\n");
                    check(spillHeight - p[i].y >= .25f,
                          "Foreground pocket has an insufficient rim to retain blood");
                }
            }
            else
            {
                bool leftBasin = false;
                const auto &p = patch.source.objectSpaceRestPositions;
                for (unsigned row = 3; row <= 5; ++row)
                    for (unsigned column = 1; column <= 3; ++column)
                    {
                        const unsigned i = row * columns + column;
                        leftBasin = leftBasin ||
                            (p[i].y < p[i - 1].y && p[i].y < p[i + 1].y &&
                             p[i].y < p[i - columns].y && p[i].y < p[i + columns].y);
                    }
                check(leftBasin, "Left blood basin was lost during mesh sampling");
            }
            physics::SoftBodyState body{};
            body.entityId                     = foreground ? 2 : 1;
            body.source.kind                  = physics::SoftBodySourceKind::ClothMesh;
            body.source.clothMesh             = patch.source;
            body.fluidSurfaceContactOnly      = true;
            body.fluidSurfaceCollisionEnabled = true;
            check(world.upsertSoftBody(body), "Reference cloth failed authoring");
            // One continuous rectangular sheet, including across the painted line.
            const unsigned triangles = 2 * (columns - 1) * (rows - 1);
            const unsigned edges     = (columns - 1) * rows + (rows - 1) * columns + triangles / 2;
            expectedEdges += edges;
            expectedBends += edges - patch.attachmentIndices.size();
        }
        world.ensureDerivedStateUpToDate();
        if (!world.softTets().empty() || world.softEdges().size() != expectedEdges ||
            world.softBends().size() != expectedBends)
            throw std::runtime_error("Reference tissue topology or constraints changed");
        for (const float invalidScale : {0.0f, -1.0f, std::numeric_limits<float>::infinity()})
        {
            bool rejected = false;
            try { examples::helpers::makeSurgicalReferenceCloth(true, invalidScale); }
            catch (const std::invalid_argument &) { rejected = true; }
            if (!rejected) throw std::runtime_error("Invalid scene scale was accepted");
        }
    }
    catch (const std::exception &e)
    {
        CRESSIM_LOG_ERROR(e.what());
        return 1;
    }
    CRESSIM_LOG_INFO("Reference cloth geometry, connected topology and blood pockets passed.\n");
    return 0;
}
