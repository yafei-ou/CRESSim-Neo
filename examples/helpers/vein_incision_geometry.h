#pragma once

#include "graphics/render_resource_manager.h"
#include "physics/tet_geometry.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <utility>
#include <unordered_map>
#include <vector>

namespace cressim::neo::examples::helpers
{
struct VeinCutInterpolation
{
    std::uint32_t a = 0, b = 0;
    float fraction = 0;
};

struct VeinIncisionGeometry
{
    std::vector<Diligent::float3> positions;
    std::vector<std::uint32_t> tets;
    graphics::MeshResourceDesc surface;
    std::vector<VeinCutInterpolation> interpolation;
    std::vector<float> particleMasses;
    std::uint32_t originalParticleCount = 0;
    std::uint32_t changedOriginalTets = 0;
    std::uint32_t exposedFaces = 0;
    std::uint32_t cutFaces = 0;
    float cutX = 0;
    std::vector<std::array<std::uint32_t,3>> cutTriangles;
    std::vector<std::array<std::uint32_t,2>> cutPointPairs; // Negative/positive copies of newly separated material.
};

// All coordinates use the CURRENT tube positions. The two in-plane directions
// are the blade's length and the direction in which its jaws close.
struct VeinCutPlane
{
    Diligent::float3 center{};
    Diligent::float3 bladeDirection{1,0,0};
    Diligent::float3 closingDirection{0,1,0};
    float halfLength = .18f;
    float halfWidth = .1f;
};

inline VeinCutPlane veinCutPlaneFromBlades(
    const std::array<Diligent::float3,4> &closed,
    const std::array<Diligent::float3,4> &opened,
    Diligent::float3 bladeDirection,Diligent::float3 closingDirection,float margin)
{
    const auto unit=[](Diligent::float3 v){
        const float length=std::sqrt(Diligent::dot(v,v));
        if(!std::isfinite(length) || length<1e-6f)throw std::invalid_argument("Invalid scissors orientation");
        return v/length;
    };
    VeinCutPlane plane;
    plane.bladeDirection=unit(bladeDirection);
    const auto normal=unit(Diligent::cross(plane.bladeDirection,closingDirection));
    plane.closingDirection=unit(Diligent::cross(normal,plane.bladeDirection));
    for(const auto &p:closed)plane.center+=p*.25f;
    plane.halfLength=0;plane.halfWidth=0;
    for(const auto *ends:{&closed,&opened})
        for(const auto &p:*ends)
        {
            const auto d=p-plane.center;
            plane.halfLength=std::max(plane.halfLength,std::abs(Diligent::dot(d,plane.bladeDirection)));
            plane.halfWidth=std::max(plane.halfWidth,std::abs(Diligent::dot(d,plane.closingDirection)));
        }
    plane.halfLength+=margin;plane.halfWidth+=margin;
    return plane;
}

// Apply the same local subdivision to positions, previous positions, and
// velocities. Added points inherit their parent edge's motion; the two copies
// on an opened face initially have identical state.
template <class T>
std::vector<T> interpolateVeinCutState(const VeinIncisionGeometry &cut,
                                     const std::vector<T> &original)
{
    if (original.size() != cut.originalParticleCount)
        throw std::invalid_argument("Vein cut state does not match the source mesh");
    std::vector<T> result = original;
    result.reserve(cut.interpolation.size());
    for (std::size_t i = original.size(); i < cut.interpolation.size(); ++i)
    {
        const auto &p = cut.interpolation[i];
        result.push_back(result.at(p.a) * (1.f-p.fraction) + result.at(p.b) * p.fraction);
    }
    return result;
}

// Split a finite region of an implicit plane. Distances are measured on the
// deformed tube; the same edge fractions split its rest mesh and transfer its
// live state. This avoids treating a bent tube as its original straight shape.
template <class Opening>
inline VeinIncisionGeometry makeLocalVeinCutGeometry(
    const std::vector<Diligent::float3> &restPositions,
    const std::vector<std::uint32_t> &originalTets,
    std::vector<Diligent::float3> cutCoordinates,
    std::vector<float> distances, Opening inOpening,
    const std::vector<float> &particleMasses = {}, bool disconnect = true, float snapFraction = .06f)
{
    if (restPositions.empty() || originalTets.empty() || originalTets.size()%4u ||
        cutCoordinates.size()!=restPositions.size() || distances.size()!=restPositions.size() ||
        (!particleMasses.empty() && particleMasses.size()!=restPositions.size()))
        throw std::invalid_argument("Invalid local vein cut inputs");

    VeinIncisionGeometry out;
    out.positions=restPositions;
    out.originalParticleCount=static_cast<std::uint32_t>(restPositions.size());
    out.particleMasses=particleMasses.empty() ? std::vector<float>(restPositions.size(),1.f) : particleMasses;
    float minX=restPositions.front().x,maxX=minX;
    for(std::size_t i=0;i<restPositions.size();++i)
    {
        const auto &p=restPositions[i];
        const auto &current=cutCoordinates[i];
        if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
           !std::isfinite(current.x) || !std::isfinite(current.y) || !std::isfinite(current.z) ||
           !std::isfinite(distances[i]) ||
           !std::isfinite(out.particleMasses[i]) || out.particleMasses[i]<=0)
            throw std::invalid_argument("Invalid vein cut point or mass");
        minX=std::min(minX,p.x);maxX=std::max(maxX,p.x);
        out.interpolation.push_back({static_cast<std::uint32_t>(i),static_cast<std::uint32_t>(i),0});
    }
    const float epsilon=std::max(1e-7f,(maxX-minX)*1e-6f);
    for(auto &distance:distances)if(std::abs(distance)<=epsilon)distance=0;
    const auto side=[&](std::uint32_t id) {return distances[id]<0 ? -1 : distances[id]>0 ? 1 : 0;};
    using Edge=std::array<std::uint32_t,2>;
    using Tet=std::array<std::uint32_t,4>;
    struct Piece {Tet ids;std::uint32_t original;};
    std::vector<Piece> pieces;
    std::map<Edge,float> splitEdges;
    constexpr std::array<Edge,6> edges{{{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}}};
    // Merge intersections close to existing points into those points. The
    // points do not move; this prevents near-zero-volume pieces at any angle.
    // Decide from the unmodified field so the result is independent of tet order.
    std::vector<bool> snap(restPositions.size(),false);
    for(std::size_t i=0;i<originalTets.size();i+=4)
    {
        for(unsigned j=0;j<4;++j)
            if(originalTets[i+j]>=restPositions.size())throw std::invalid_argument("Invalid vein tetrahedron index");
        for(const auto edge:edges)
        {
            const auto a=originalTets[i+edge[0]],b=originalTets[i+edge[1]];
            if(side(a)*side(b)!=-1)continue;
            const float t=distances[a]/(distances[a]-distances[b]);
            if(t<snapFraction)snap[a]=true;
            if(t>1.f-snapFraction)snap[b]=true;
        }
    }
    for(std::size_t i=0;i<snap.size();++i)if(snap[i])distances[i]=0;
    for(std::size_t i=0;i<originalTets.size();i+=4)
    {
        Tet tet{originalTets[i],originalTets[i+1],originalTets[i+2],originalTets[i+3]};
        for(auto id:tet)if(id>=restPositions.size())throw std::invalid_argument("Invalid vein tetrahedron index");
        pieces.push_back({tet,static_cast<std::uint32_t>(i/4)});
        bool touched=false;
        std::vector<std::pair<Edge,float>> crossings;
        for(auto id:tet)if(side(id)==0 && inOpening(cutCoordinates[id]))touched=true;
        for(auto edge:edges)
        {
            Edge ids{tet[edge[0]],tet[edge[1]]};
            if(ids[1]<ids[0])std::swap(ids[0],ids[1]);
            const auto a=cutCoordinates[ids[0]],b=cutCoordinates[ids[1]];
            if(side(ids[0])*side(ids[1])!=-1)continue;
            const float t=distances[ids[0]]/(distances[ids[0]]-distances[ids[1]]);
            crossings.push_back({ids,t});
            if(inOpening(a*(1-t)+b*t))touched=true;
        }
        if(touched)for(const auto &[edge,t]:crossings)splitEdges.emplace(edge,t);
    }

    // Split a shared edge once, in every tetrahedron using it. This refines
    // immediate neighbors without propagating along or around the tube.
    // Keep incident pieces per edge. Scanning the entire growing mesh for
    // every intersection made a single closing movement quadratic in its size.
    const auto edgeKey=[](std::uint32_t a,std::uint32_t b) {
        return (std::uint64_t(std::min(a,b))<<32)|std::max(a,b);
    };
    std::unordered_map<std::uint64_t,std::vector<std::uint32_t>> incident;
    const auto addPiece=[&](std::uint32_t i) {
        const auto &v=pieces[i].ids;
        for(auto e:edges)incident[edgeKey(v[e[0]],v[e[1]])].push_back(i);
    };
    const auto removePiece=[&](std::uint32_t i) {
        const auto &v=pieces[i].ids;
        for(auto e:edges) {
            auto found=incident.find(edgeKey(v[e[0]],v[e[1]]));
            if(found==incident.end())continue;
            auto &list=found->second;
            const auto slot=std::find(list.begin(),list.end(),i);
            if(slot!=list.end()){*slot=list.back();list.pop_back();}
        }
    };
    if(!splitEdges.empty())for(std::uint32_t i=0;i<pieces.size();++i)addPiece(i);
    std::set<std::uint32_t> changed;
    for(const auto &[edge,t]:splitEdges)
    {
        const auto id=static_cast<std::uint32_t>(out.positions.size());
        out.positions.push_back(restPositions[edge[0]]*(1-t)+restPositions[edge[1]]*t);
        cutCoordinates.push_back(cutCoordinates[edge[0]]*(1-t)+cutCoordinates[edge[1]]*t);
        distances.push_back(0);
        out.interpolation.push_back({edge[0],edge[1],t});
        const float mass=.5f*std::min(out.particleMasses[edge[0]]/(1-t),out.particleMasses[edge[1]]/t);
        out.particleMasses[edge[0]]-=mass*(1-t);
        out.particleMasses[edge[1]]-=mass*t;
        out.particleMasses.push_back(mass);
        auto touching=incident.at(edgeKey(edge[0],edge[1]));
        std::sort(touching.begin(),touching.end());
        for(const auto i:touching)
        {
            auto &piece=pieces[i];
            const auto a=std::find(piece.ids.begin(),piece.ids.end(),edge[0]);
            const auto b=std::find(piece.ids.begin(),piece.ids.end(),edge[1]);
            if(a==piece.ids.end() || b==piece.ids.end())continue;
            removePiece(i);
            auto other=piece;
            *a=id;
            other.ids[static_cast<std::size_t>(b-piece.ids.begin())]=id;
            changed.insert(piece.original);
            pieces.push_back(other);
            addPiece(i);addPiece(static_cast<std::uint32_t>(pieces.size()-1));
        }
    }

    const auto count=out.positions.size();
    std::vector<std::uint32_t> duplicate(count,UINT32_MAX);
    std::vector<bool> onOpening(count,false);
    std::vector<unsigned> materialSides(count,0);
    for(const auto &piece:pieces)
    {
        unsigned sides=0;
        for(const auto id:piece.ids)sides|=side(id)>0 ? 1u:side(id)<0 ? 2u:0u;
        for(const auto id:piece.ids)if(side(id)==0)materialSides[id]|=sides;
    }
    for(std::uint32_t i=0;i<count;++i)
        if(disconnect && side(i)==0 && materialSides[i]==3u && inOpening(cutCoordinates[i]))
        {
            duplicate[i]=static_cast<std::uint32_t>(out.positions.size());
            out.cutPointPairs.push_back({i,duplicate[i]});
            onOpening[i]=true;
            const auto p=out.positions[i];
            out.positions.push_back(p); // No artificial gap or change to the rest shape.
            const auto current=cutCoordinates[i];cutCoordinates.push_back(current);
            distances.push_back(0);
            out.interpolation.push_back({i,i,0});
            out.particleMasses[i]*=.5f;
            out.particleMasses.push_back(out.particleMasses[i]);
        }
    if(disconnect && std::none_of(onOpening.begin(),onOpening.end(),[](bool value){return value;}))
        throw std::invalid_argument("The cut did not touch tube material");
    onOpening.resize(out.positions.size(),true);
    for(auto &piece:pieces)
    {
        bool positive=false,negative=false,hasOpening=false;
        for(auto id:piece.ids)
        {
            positive=positive || side(id)>0;
            negative=negative || side(id)<0;
            hasOpening=hasOpening || duplicate[id]!=UINT32_MAX;
        }
        if(hasOpening && positive && negative)
            throw std::runtime_error("Local cut left a tetrahedron crossing the opening");
        if(positive)
            for(auto &id:piece.ids)if(duplicate[id]!=UINT32_MAX)
            {id=duplicate[id];changed.insert(piece.original);}
        const auto &p=out.positions;
        const auto &v=piece.ids;
        const float volume=Diligent::dot(Diligent::cross(p[v[1]]-p[v[0]],p[v[2]]-p[v[0]]),p[v[3]]-p[v[0]]);
        if(!std::isfinite(volume) || volume<=0 ||
           !physics::usableTetRestShape(p[v[0]],p[v[1]],p[v[2]],p[v[3]]))
            throw std::runtime_error("Local cut produced an invalid tetrahedron");
        out.tets.insert(out.tets.end(),v.begin(),v.end());
    }
    out.changedOriginalTets=static_cast<std::uint32_t>(changed.size());

    struct Face {std::array<std::uint32_t,3> oriented;unsigned count=0;};
    std::map<std::array<std::uint32_t,3>,Face> faces;
    for(const auto &piece:pieces)
    {
        const auto [a,b,c,d]=piece.ids;
        for(auto face:{std::array<std::uint32_t,3>{a,c,b},{a,b,d},{a,d,c},{b,c,d}})
        {
            auto key=face;std::sort(key.begin(),key.end());
            auto &entry=faces[key];
            if(entry.count++==0)entry.oriented=face;
            if(entry.count>2)throw std::runtime_error("Local cut produced a nonmanifold face");
        }
    }
    out.surface.debugName="Vein.LocalCutSurface";
    std::vector<std::uint32_t> renderVertex(out.positions.size(),UINT32_MAX);
    std::vector<Diligent::float3> normalSums,firstNormals;
    for(const auto &[key,entry]:faces)
    {
        (void)key;
        if(entry.count!=1)continue;
        const auto &v=entry.oriented;
        const auto normal=Diligent::cross(out.positions[v[1]]-out.positions[v[0]],out.positions[v[2]]-out.positions[v[0]]);
        const float magnitude=std::sqrt(Diligent::dot(normal,normal));
        if(magnitude<=1e-12f)throw std::runtime_error("Local cut produced an invalid surface face");
        std::array<std::uint32_t,3> triangle;
        for(unsigned corner=0;corner<3;++corner)
        {
            const auto id=v[corner];auto &index=renderVertex[id];
            if(index==UINT32_MAX)
            {
                index=static_cast<std::uint32_t>(out.surface.vertices.size());
                graphics::MeshResourceDesc::Vertex vertex;vertex.position=out.positions[id];
                out.surface.vertices.push_back(vertex);
                out.surface.softBodyParticleIndices.push_back(id);
                normalSums.push_back({0,0,0});firstNormals.push_back(normal/magnitude);
            }
            normalSums[index]+=normal;triangle[corner]=index;
        }
        out.surface.indices.insert(out.surface.indices.end(),{triangle[0],triangle[2],triangle[1]});
        ++out.exposedFaces;
        const bool cutFace=side(v[0])==0 && side(v[1])==0 && side(v[2])==0 &&
           (onOpening[v[0]] || onOpening[v[1]] || onOpening[v[2]]);
        out.surface.softBodyTriangleFlags.push_back(cutFace ? graphics::MeshResourceDesc::kSoftBodyCutFace:0u);
        if(cutFace)
        {++out.cutFaces;out.cutTriangles.push_back(v);}
    }
    for(std::size_t i=0;i<out.surface.vertices.size();++i)
    {
        const float length=std::sqrt(Diligent::dot(normalSums[i],normalSums[i]));
        out.surface.vertices[i].normal=length>1e-8f ? normalSums[i]/length:firstNormals[i];
    }
    return out;
}

inline VeinIncisionGeometry makeVeinIncisionGeometry(
    const std::vector<Diligent::float3> &restPositions,
    const std::vector<std::uint32_t> &originalTets,
    const VeinCutPlane &plane, const std::vector<float> &particleMasses = {},
    const std::vector<Diligent::float3> &currentPositions = {})
{
    const auto unit=[](Diligent::float3 v){
        const float length=std::sqrt(Diligent::dot(v,v));
        if(!std::isfinite(length) || length<1e-6f)throw std::invalid_argument("Invalid blade cut direction");
        return v/length;
    };
    const auto along=unit(plane.bladeDirection);
    const auto normal=unit(Diligent::cross(along,plane.closingDirection));
    const auto across=unit(Diligent::cross(normal,along));
    if(!std::isfinite(plane.halfLength) || !std::isfinite(plane.halfWidth) ||
       plane.halfLength<=0 || plane.halfWidth<=0)
        throw std::invalid_argument("Invalid blade cut extent");
    const auto &coordinates=currentPositions.empty() ? restPositions:currentPositions;
    std::vector<float> distances;
    for(const auto &p:coordinates)distances.push_back(Diligent::dot(p-plane.center,normal));
    const auto inOpening=[&](Diligent::float3 p){
        const auto d=p-plane.center;
        return std::abs(Diligent::dot(d,along))<plane.halfLength &&
               std::abs(Diligent::dot(d,across))<plane.halfWidth;
    };
    auto out=makeLocalVeinCutGeometry(restPositions,originalTets,coordinates,std::move(distances),inOpening,particleMasses);
    out.cutX=plane.center.x;
    return out;
}

// Compatibility for geometry-only regressions. Interactive scissors use the
// moving sharp-edge triangles in vein_scissors_geometry.h / vein_cut_runtime.h.
inline VeinIncisionGeometry makeVeinIncisionGeometry(
    const std::vector<Diligent::float3> &restPositions,
    const std::vector<std::uint32_t> &originalTets,
    float cutX, float cutAngle, float halfArc,
    const std::vector<float> &particleMasses = {})
{
    constexpr float pi=3.14159265358979323846f;
    if(!std::isfinite(cutX) || !std::isfinite(cutAngle) || !std::isfinite(halfArc) || halfArc<=0 || halfArc>=pi/2)
        throw std::invalid_argument("Invalid transverse cut");
    std::vector<float> distances;
    for(const auto &p:restPositions)distances.push_back(p.x-cutX);
    const auto inOpening=[&](Diligent::float3 p){
        return std::abs(std::remainder(std::atan2(p.z,p.y)-cutAngle,2*pi))<halfArc-1e-5f;
    };
    auto out=makeLocalVeinCutGeometry(restPositions,originalTets,restPositions,std::move(distances),inOpening,particleMasses);
    out.cutX=cutX;
    return out;
}
} // namespace cressim::neo::examples::helpers
