#pragma once
#include "common/math_types.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace cressim::neo::examples::psm
{
struct TubeStretchNeighbor
{
    std::uint32_t particle;
    float restLength;
    std::uint32_t pad0=0,pad1=0;
};

// Measure longitudinal strain over the original material spacing. After a
// cut, a microscopic edge should not become a new limit on whole-vein stretch.
// Walk only connected material edges; never bridge the two sides of a wound.
inline void buildTubeStretchStencil(std::vector<std::vector<TubeStretchNeighbor>> &graph,
    const std::vector<Diligent::float3> &rest,unsigned offset,unsigned axis,float span,
    Diligent::float3 scale)
{
    const auto original=graph;
    std::vector<unsigned> visited(rest.size(),0),queue;
    unsigned ticket=0;
    for(unsigned i=0;i<rest.size();++i)
    {
        auto &output=graph[offset+i];output.clear();
        for(const float direction:{-1.f,1.f})
        {
            ++ticket;queue.clear();queue.push_back(i);visited[i]=ticket;
            std::vector<unsigned> endpoints;
            for(unsigned slot=0;slot<queue.size();++slot)
            {
                const auto current=queue[slot];
                for(const auto &edge:original[offset+current])
                {
                    if(edge.particle<offset || edge.particle>=offset+rest.size())continue;
                    const auto next=edge.particle-offset;
                    if(visited[next]==ticket ||
                        direction*(rest[next][axis]-rest[current][axis])<=1e-8f)continue;
                    visited[next]=ticket;
                    if(direction*(rest[next][axis]-rest[i][axis])>=span*(1.f-1e-4f))
                        endpoints.push_back(next);
                    else queue.push_back(next);
                }
            }
            const auto distance=[&](unsigned next) {
                const auto d=(rest[next]-rest[i])*scale;return Diligent::dot(d,d);
            };
            std::sort(endpoints.begin(),endpoints.end(),[&](unsigned a,unsigned b) {
                const auto da=distance(a),db=distance(b);return da!=db ? da<db:a<b;
            });
            // A compact longitudinal stencil on each side, rather than all
            // the many tiny edges meeting at a newly inserted point.
            for(unsigned j=0;j<std::min(3u,unsigned(endpoints.size()));++j)
                output.push_back({offset+endpoints[j],std::sqrt(distance(endpoints[j]))});
        }
    }
}
}
