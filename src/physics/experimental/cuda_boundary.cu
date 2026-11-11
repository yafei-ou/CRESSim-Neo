#include "cuda_boundary_types.h"

#include <cfloat>
#include <cuda_runtime.h>
#include <new>

namespace cressim::neo::physics::experimental
{
namespace
{
constexpr unsigned K = 16, Threads = 64;
thread_local cudaError_t lastError = cudaSuccess;
bool ok(cudaError_t result)
{
    lastError = result;
    return result == cudaSuccess;
}
__device__ float3 xyz(float4 p) { return {p.x, p.y, p.z}; }
__device__ float3 operator+(float3 a, float3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ float3 operator-(float3 a, float3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ float3 operator*(float3 a, float s) { return {a.x * s, a.y * s, a.z * s}; }
__device__ float dot(float3 a, float3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }

// Same triangle closest-point calculation and degeneracy floors as the HLSL path.
__device__ float3 closest(float3 p, float3 a, float3 b, float3 c)
{
    const auto ab = b - a, ac = c - a, ap = p - a;
    const float d1 = dot(ab, ap), d2 = dot(ac, ap);
    if (d1 <= 0 && d2 <= 0)
        return a;
    const auto bp = p - b;
    const float d3 = dot(ab, bp), d4 = dot(ac, bp);
    if (d3 >= 0 && d4 <= d3)
        return b;
    const float vc = d1 * d4 - d3 * d2;
    if (vc <= 0 && d1 >= 0 && d3 <= 0)
        return a + ab * (d1 / fmaxf(d1 - d3, 1e-8f));
    const auto cp = p - c;
    const float d5 = dot(ab, cp), d6 = dot(ac, cp);
    if (d6 >= 0 && d5 <= d6)
        return c;
    const float vb = d5 * d2 - d1 * d6;
    if (vb <= 0 && d2 >= 0 && d6 <= 0)
        return a + ac * (d2 / fmaxf(d2 - d6, 1e-8f));
    const float va = d3 * d6 - d5 * d4;
    if (va <= 0 && d4 - d3 >= 0 && d5 - d6 >= 0)
        return b + (c - b) * ((d4 - d3) / fmaxf((d4 - d3) + (d5 - d6), 1e-8f));
    const float denom = fmaxf(va + vb + vc, 1e-8f);
    return a + ab * (vb / denom) + ac * (vc / denom);
}

__global__ void updateSamples(const float4 *positions, const BoundaryTriangle *triangles,
                              unsigned count, float4 *samples)
{
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= count)
        return;
    const auto tri = triangles[t];
    if (!tri.enabled || tri.contactOnly)
        return;
    const auto a = xyz(positions[tri.a]), b = xyz(positions[tri.b]), c = xyz(positions[tri.c]);
    const float3 weights[7] = {
        {1.f / 3, 1.f / 3, 1.f / 3}, {.6f, .2f, .2f},   {.2f, .6f, .2f},  {.2f, .2f, .6f},
        {.45f, .45f, .1f},           {.45f, .1f, .45f}, {.1f, .45f, .45f}};
    for (unsigned s = 0; s < 7; ++s)
    {
        const auto w = weights[s];
        const auto p = a * w.x + b * w.y + c * w.z;
        samples[t * 7 + s] = {p.x, p.y, p.z, 0};
    }
}

// A whole block cooperates on one blood particle. Each lane keeps its nearest
// 16 candidates; merging these lists gives the exact global nearest 16.
__global__ void findSamples(const float4 *positions, const BoundaryTriangle *triangles,
                            unsigned triangleCount, const BoundaryQuery *queries,
                            const float4 *samples, uint4 *refs)
{
    const unsigned lane = threadIdx.x;
    const auto q = queries[blockIdx.x];
    const auto p = xyz(positions[q.particle]);
    const float radiusSq = q.smoothingRadius * q.smoothingRadius;
    float ds[K];
    unsigned ids[K];
#pragma unroll
    for (unsigned i = 0; i < K; ++i)
    {
        ds[i] = FLT_MAX;
        ids[i] = ~0u;
    }
    for (unsigned t = lane; t < triangleCount; t += Threads)
    {
        const auto tri = triangles[t];
        if (!tri.enabled || q.environment != tri.environment || !(q.mask & tri.layer) ||
            !(tri.mask & q.layer))
            continue;
        const auto a = xyz(positions[tri.a]), b = xyz(positions[tri.b]), c = xyz(positions[tri.c]);
        const float3 sep = {
            fmaxf(fmaxf(fminf(a.x, fminf(b.x, c.x)) - p.x, p.x - fmaxf(a.x, fmaxf(b.x, c.x))), 0),
            fmaxf(fmaxf(fminf(a.y, fminf(b.y, c.y)) - p.y, p.y - fmaxf(a.y, fmaxf(b.y, c.y))), 0),
            fmaxf(fmaxf(fminf(a.z, fminf(b.z, c.z)) - p.z, p.z - fmaxf(a.z, fmaxf(b.z, c.z))), 0)};
        if (dot(sep, sep) >= fminf(radiusSq, ds[K - 1]))
            continue;
        const unsigned first = tri.contactOnly ? 7 : 0, end = tri.contactOnly ? 8 : 7;
        for (unsigned s = first; s < end; ++s)
        {
            const auto point = tri.contactOnly ? closest(p, a, b, c) : xyz(samples[t * 7 + s]);
            const auto v = p - point;
            const float d = dot(v, v);
            const unsigned id = (t << 3) | s;
            if (d >= radiusSq || d > ds[K - 1] || (d == ds[K - 1] && id >= ids[K - 1]))
                continue;
            unsigned slot = K - 1;
            while (slot > 0 && (d < ds[slot - 1] || (d == ds[slot - 1] && id < ids[slot - 1])))
            {
                ds[slot] = ds[slot - 1];
                ids[slot] = ids[slot - 1];
                --slot;
            }
            ds[slot] = d;
            ids[slot] = id;
        }
    }
    __shared__ float distances[Threads][K];
    __shared__ unsigned candidates[Threads][K];
#pragma unroll
    for (unsigned i = 0; i < K; ++i)
    {
        distances[lane][i] = ds[i];
        candidates[lane][i] = ids[i];
    }
    __syncthreads();
    if (lane == 0)
    {
        unsigned cursor[Threads] = {};
        for (unsigned slot = 0; slot < K; ++slot)
        {
            float best = FLT_MAX;
            unsigned id = ~0u, winner = 0;
            for (unsigned l = 0; l < Threads; ++l)
            {
                const auto i = cursor[l];
                if (i >= K)
                    continue;
                const float d = distances[l][i];
                const auto candidate = candidates[l][i];
                if (d < best || (d == best && candidate < id))
                {
                    best = d;
                    id = candidate;
                    winner = l;
                }
            }
            uint4 ref = {~0u, ~0u, ~0u, ~0u};
            if (id != ~0u)
            {
                const auto tri = triangles[id >> 3];
                ref = {tri.a, tri.b, tri.c, id};
                ++cursor[winner];
            }
            refs[q.particle * K + slot] = ref;
        }
    }
}
} // namespace

struct CudaBoundaryGraph
{
    BoundaryTriangle *triangles = nullptr;
    BoundaryQuery *queries = nullptr;
    float4 *samples = nullptr;
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
};
void destroyBoundaryGraph(CudaBoundaryGraph *g)
{
    if (!g)
        return;
    if (g->executable)
        cudaGraphExecDestroy(g->executable);
    if (g->graph)
        cudaGraphDestroy(g->graph);
    cudaFree(g->samples);
    cudaFree(g->queries);
    cudaFree(g->triangles);
    delete g;
}
CudaBoundaryGraph *createBoundaryGraph(const BoundaryTriangle *triangles, unsigned triangleCount,
                                       const BoundaryQuery *queries, unsigned queryCount,
                                       unsigned particleCount, const void *positions, void *refs,
                                       void *support, void *streamHandle)
{
    auto *g = new (std::nothrow) CudaBoundaryGraph;
    if (!g)
        return nullptr;
    const auto stream = static_cast<cudaStream_t>(streamHandle);
    if (!ok(cudaMalloc(&g->triangles, triangleCount * sizeof(BoundaryTriangle))) ||
        !ok(cudaMalloc(&g->queries, queryCount * sizeof(BoundaryQuery))) ||
        !ok(cudaMalloc(&g->samples, triangleCount * 7 * sizeof(float4))) ||
        !ok(cudaMemcpy(g->triangles, triangles, triangleCount * sizeof(BoundaryTriangle),
                       cudaMemcpyHostToDevice)) ||
        !ok(cudaMemcpy(g->queries, queries, queryCount * sizeof(BoundaryQuery),
                       cudaMemcpyHostToDevice)))
    {
        destroyBoundaryGraph(g);
        return nullptr;
    }
    if (!ok(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal)))
    {
        destroyBoundaryGraph(g);
        return nullptr;
    }
    cudaMemsetAsync(refs, 0xff, particleCount * K * sizeof(uint4), stream);
    cudaMemsetAsync(support, 0, particleCount * sizeof(float4), stream);
    updateSamples<<<(triangleCount + 127) / 128, 128, 0, stream>>>(
        static_cast<const float4 *>(positions), g->triangles, triangleCount, g->samples);
    findSamples<<<queryCount, Threads, 0, stream>>>(static_cast<const float4 *>(positions),
                                                    g->triangles, triangleCount, g->queries,
                                                    g->samples, static_cast<uint4 *>(refs));
    if (!ok(cudaStreamEndCapture(stream, &g->graph)) ||
        !ok(cudaGraphInstantiate(&g->executable, g->graph, nullptr, nullptr, 0)))
    {
        destroyBoundaryGraph(g);
        return nullptr;
    }
    return g;
}
bool launchBoundaryGraph(CudaBoundaryGraph *g, void *stream)
{
    return g && ok(cudaGraphLaunch(g->executable, static_cast<cudaStream_t>(stream)));
}
const char *boundaryCudaError() { return cudaGetErrorString(lastError); }
} // namespace cressim::neo::physics::experimental
