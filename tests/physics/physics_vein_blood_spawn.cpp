#include "../../examples/helpers/vein_blood_spawn.h"
#include "common/logger.h"
#include <stdexcept>

using namespace cressim::neo::examples::helpers;
using namespace Diligent;

namespace
{
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }
std::vector<SpawnTriangle> surface(const std::vector<VeinRing> &rings)
{
    std::vector<SpawnTriangle> result;
    for (unsigned a = 0; a + 1 < rings.size(); ++a)
        for (unsigned r = 0; r < 12; ++r)
        {
            const auto p = rings[a][r], q = rings[a + 1][r];
            const auto s = rings[a + 1][(r + 1) % 12], t = rings[a][(r + 1) % 12];
            result.push_back({p, q, s}); result.push_back({p, s, t});
        }
    return result;
}
}

int main()
{
    try
    {
        std::vector<float3> spawn;
        for (unsigned z = 0; z < 2; ++z)
            for (unsigned y = 0; y < 2; ++y)
                for (unsigned x = 0; x < 40; ++x)
                    spawn.push_back({-2.8f + (x + .5f) * .09f,
                                     -.1f + (y + .5f) * .09f, -.09f + (z + .5f) * .09f});
        std::vector<VeinRing> rings(17);
        for (unsigned mode = 0; mode < 2; ++mode)
        {
            for (unsigned a = 0; a < rings.size(); ++a)
            {
                const float x = -3 + 6.f * a / 16;
                const float sag = mode ? .2f * (1 - x * x / 9) : 0;
                for (unsigned r = 0; r < 12; ++r)
                {
                    const float angle = 6.28318530718f * r / 12;
                    rings[a][r] = {x + (mode ? .7f : 0), 3.65f - sag + .204f * std::cos(angle),
                                   (mode ? .3f : 0) + (mode ? .17f : .204f) * std::sin(angle)};
                }
            }
            const auto walls = surface(rings);
            std::vector<float3> fitted;
            check(fitBloodInsideVein(rings, 6, spawn, .045f, walls, fitted), "Valid pool rejected");
            check(fitted.size() == 160, "Particle count changed");
            for (unsigned i = 0; i < fitted.size(); ++i)
            {
                check(std::abs(fitted[i].x - spawn[i].x - (mode ? .7f : 0)) < 1e-5f,
                      "Axial position not carried by deformed tube");
                for (const auto &wall : walls)
                    check(spawnTriangleDistanceSquared(fitted[i], wall) >= .0495f * .0495f - 1e-7f,
                          "Particle overlaps tube wall");
                for (unsigned j = 0; j < i; ++j)
                    check(length(fitted[i] - fitted[j]) >= .0899f, "Particles overlap");
            }
            if (mode)
                check(fitted[20].y < 3.5f && fitted[20].z > .2f,
                      "Spawn did not follow tube sag/translation");
        }
        // The original square slice cannot fit this thin ellipse. The same four
        // particles must instead be staggered along its taller dimension.
        for (unsigned a = 0; a < rings.size(); ++a)
            for (unsigned r = 0; r < 12; ++r)
            {
                const float angle = 6.28318530718f * r / 12;
                rings[a][r] = {-3 + 6.f * a / 16, 3.65f + .3f * std::cos(angle),
                               .3f + .075f * std::sin(angle)};
            }
        const auto narrowWalls = surface(rings);
        std::vector<float3> staggered;
        check(fitBloodInsideVein(rings, 6, spawn, .045f, narrowWalls, staggered),
              "Staggered pool did not fit a sufficiently tall narrow lumen");
        for (const auto &p : staggered)
            for (const auto &wall : narrowWalls)
                check(spawnTriangleDistanceSquared(p, wall) >= .0495f * .0495f - 1e-7f,
                      "Staggered particle overlaps wall");
        // A collapsed section must fail without returning a half-fitted pool.
        for (auto &ring : rings)
            for (auto &p : ring) p.z = .3f + (p.z - .3f) * .05f;
        std::vector<float3> unchanged{{10, 20, 30}};
        check(!fitBloodInsideVein(rings, 6, spawn, .045f, surface(rings), unchanged),
              "Collapsed tube accepted blood");
        check(unchanged.size() == 1 && unchanged[0] == float3{10, 20, 30},
              "Failed fitting changed output");
        check(!fitBloodInsideVein({}, 6, spawn, .045f, {}, unchanged), "Invalid rings accepted");
        const SpawnTriangle triangle{{{0, 0, 0}, {1, 0, 0}, {0, 1, 0}}};
        check(std::abs(spawnTriangleDistanceSquared({.2f, .2f, 1}, triangle) - 1) < 1e-6f,
              "Triangle interior distance incorrect");
        check(std::abs(spawnTriangleDistanceSquared({2, 0, 0}, triangle) - 1) < 1e-6f,
              "Triangle edge distance incorrect");
        CRESSIM_LOG_INFO("Vein blood spawn: translated/sagging tube, wall clearance, spacing and rejection passed.\n");
        return 0;
    }
    catch (const std::exception &e) { CRESSIM_LOG_ERROR(e.what()); return 1; }
}
