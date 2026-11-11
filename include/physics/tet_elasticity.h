#pragma once
#include "physics/physics_types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <stdexcept>

namespace cressim::neo::physics
{
// Distribute each element's represented material over its six edges. Elastic
// energy then measures strain per volume, rather than one arbitrary spring per
// edge. Bulk energy uses (V-V0)^2/V0. In particular, uniform dilation has the
// same total energy before and after any conforming tetrahedral subdivision.
struct TetElasticWeights
{
    std::vector<float> edges,volumes;
};

inline TetElasticReference makeTetElasticReference(const std::vector<Diligent::float3> &p,
                                                  const std::vector<std::uint32_t> &tets)
{
    std::map<std::pair<unsigned,unsigned>,bool> edges;
    double volume=0,squaredVolumes=0,squaredLengths=0;
    for(std::size_t i=0;i<tets.size();i+=4)
    {
        const auto a=p.at(tets.at(i)),b=p.at(tets.at(i+1)),c=p.at(tets.at(i+2)),d=p.at(tets.at(i+3));
        const double v=std::abs(double(Diligent::dot(Diligent::cross(b-a,c-a),d-a)))/6;
        volume+=v;squaredVolumes+=v*v;
        for(unsigned j=0;j<4;++j)for(unsigned k=j+1;k<4;++k)
        {
            const auto x=tets[i+j],y=tets[i+k];
            if(edges.emplace(std::minmax(x,y),true).second)
            {const auto delta=p[x]-p[y];squaredLengths+=Diligent::dot(delta,delta);}
        }
    }
    if(!(volume>0) || !std::isfinite(volume))throw std::invalid_argument("Invalid elastic reference volume");
    return {float(squaredLengths/volume),float(squaredVolumes/volume)};
}

inline TetElasticWeights makeTetElasticWeights(const std::vector<Diligent::float3> &p,
    const std::vector<std::array<std::uint32_t,2>> &edges,
    const std::vector<std::array<std::uint32_t,4>> &tets,TetElasticReference reference)
{
    TetElasticWeights out;
    if(reference.volume==0 && reference.edgeLengthSquaredPerVolume==0)return out;
    std::map<std::pair<unsigned,unsigned>,double> material;
    for(auto tet:tets)
    {
        const auto a=p.at(tet[0]),b=p.at(tet[1]),c=p.at(tet[2]),d=p.at(tet[3]);
        const double v=std::abs(double(Diligent::dot(Diligent::cross(b-a,c-a),d-a)))/6;
        out.volumes.push_back(float(v/reference.volume));
        for(unsigned j=0;j<4;++j)for(unsigned k=j+1;k<4;++k)
            material[std::minmax(tet[j],tet[k])]+=v/6;
    }
    for(auto edge:edges)
    {
        const auto d=p.at(edge[0])-p.at(edge[1]);
        out.edges.push_back(float(Diligent::dot(d,d)/
            (material.at(std::minmax(edge[0],edge[1]))*reference.edgeLengthSquaredPerVolume)));
    }
    return out;
}
}
