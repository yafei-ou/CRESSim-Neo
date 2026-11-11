#pragma once

#include <cstdint>

namespace cressim::neo::physics::experimental
{
// POD layout shared by nvcc and the engine; no graphics headers in CUDA code.
struct BoundaryTriangle
{
    std::uint32_t a, b, c, contactOnly;
    std::uint32_t environment, layer, mask, enabled;
};
struct BoundaryQuery
{
    std::uint32_t particle, environment, layer, mask;
    float smoothingRadius;
};
struct CudaBoundaryGraph;
CudaBoundaryGraph *createBoundaryGraph(const BoundaryTriangle *triangles, unsigned triangleCount,
                                       const BoundaryQuery *queries, unsigned queryCount,
                                       unsigned particleCount, const void *positions,
                                       void *sampleRefs, void *contactSupport, void *stream);
bool launchBoundaryGraph(CudaBoundaryGraph *graph, void *stream);
void destroyBoundaryGraph(CudaBoundaryGraph *graph);
const char *boundaryCudaError();
} // namespace cressim::neo::physics::experimental
