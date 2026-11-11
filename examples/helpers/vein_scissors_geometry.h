#pragma once
#include "vein_incision_geometry.h"
#include "surgical_cutting_settings.h"
#include <optional>
#include <queue>
#include <unordered_map>

namespace cressim::neo::examples::helpers
{
using BladeEdges = std::array<Diligent::float3,4>;
using BladeTriangle = std::array<Diligent::float3,3>;

inline float veinLength(Diligent::float3 v) { return std::sqrt(Diligent::dot(v,v)); }

// Each tetrahedron assigns one quarter of its represented tissue mass to each
// corner. Repeated edge bisection must NOT repeatedly halve a shared corner's
// mass: that makes its inverse mass grow exponentially with its valence.
inline void lumpVeinPointMasses(VeinIncisionGeometry &mesh,double totalMass)
{
    std::vector<double> volumes(mesh.positions.size(),0);double totalVolume=0;
    for(std::size_t i=0;i<mesh.tets.size();i+=4)
    {
        const auto a=mesh.positions[mesh.tets[i]],b=mesh.positions[mesh.tets[i+1]],
            c=mesh.positions[mesh.tets[i+2]],d=mesh.positions[mesh.tets[i+3]];
        const double volume=Diligent::dot(Diligent::cross(b-a,c-a),d-a)/6.;
        if(!std::isfinite(volume) || volume<=0)throw std::runtime_error("Invalid tissue volume while distributing mass");
        totalVolume+=volume;for(unsigned j=0;j<4;++j)volumes[mesh.tets[i+j]]+=volume*.25;
    }
    if(totalVolume<=0 || !std::isfinite(totalMass) || totalMass<=0)throw std::invalid_argument("Invalid tissue mass");
    mesh.particleMasses.resize(mesh.positions.size());
    for(unsigned i=0;i<volumes.size();++i)
    {
        if(volumes[i]<=0)throw std::runtime_error("Tissue edit left an unused material point");
        mesh.particleMasses[i]=static_cast<float>(volumes[i]*totalMass/totalVolume);
    }
}

// The filled surface covered by each complete sharp edge during one closing
// movement. No sparse point sampling, and no rectangle spanning an entire snip.
inline std::vector<BladeTriangle> bladeMovementTriangles(const std::vector<BladeEdges> &path)
{
    std::vector<BladeTriangle> triangles;
    // Each pair is one independent closing movement. Do not connect the end
    // of one motion to the start of another (the tool may have reopened/moved).
    for(std::size_t step=1;step<path.size();step+=2)
        for(unsigned blade=0;blade<2;++blade)
        {
            const auto a=blade*2,b=a+1;
            for(const auto triangle:{BladeTriangle{path[step-1][a],path[step-1][b],path[step][b]},
                                    BladeTriangle{path[step-1][a],path[step][b],path[step][a]}})
                if(veinLength(Diligent::cross(triangle[1]-triangle[0],triangle[2]-triangle[0]))>1e-10f)
                    triangles.push_back(triangle);
        }
    return triangles;
}

// Internal diagonals and boundaries between consecutive blade movements are
// not edges of the cutting footprint. Fitting all of them needlessly creates
// many thin elements. Keep the union's shared-edge boundary, merging straight
// adjoining segments. Partially overlapping nonmatching edges are retained.
inline std::vector<std::array<Diligent::float3,2>> bladeFootprintBoundary(const std::vector<BladeTriangle> &triangles)
{
    using Point=std::array<long long,3>;
    const auto point=[](auto p){return Point{std::llround(p.x*1e6),std::llround(p.y*1e6),std::llround(p.z*1e6)};};
    struct Edge {std::array<Diligent::float3,2> ends;bool positive=false,negative=false;};
    std::map<std::array<Point,2>,Edge> edges;
    if(triangles.empty())return {};
    auto normal=Diligent::cross(triangles[0][1]-triangles[0][0],triangles[0][2]-triangles[0][0]);
    normal/=veinLength(normal);
    for(const auto &triangle:triangles)for(unsigned i=0;i<3;++i)
    {
        auto a=triangle[i],b=triangle[(i+1)%3];auto ka=point(a),kb=point(b);
        if(ka==kb)continue;
        if(kb<ka){std::swap(ka,kb);std::swap(a,b);}
        auto &edge=edges[{ka,kb}];edge.ends={a,b};
        const auto side=Diligent::dot(Diligent::cross(b-a,triangle[(i+2)%3]-a),normal);
        edge.positive=edge.positive || side>0;edge.negative=edge.negative || side<0;
    }
    std::vector<std::array<Diligent::float3,2>> boundary;
    for(auto &[key,edge]:edges)if(!(edge.positive && edge.negative))boundary.push_back(edge.ends);
    bool joined=true;
    while(joined)
    {
        joined=false;
        for(unsigned i=0;i<boundary.size() && !joined;++i)for(unsigned j=i+1;j<boundary.size() && !joined;++j)
            for(unsigned a=0;a<2 && !joined;++a)for(unsigned b=0;b<2 && !joined;++b)
            {
                if(point(boundary[i][a])!=point(boundary[j][b]))continue;
                const auto x=boundary[i][1-a]-boundary[i][a],y=boundary[j][1-b]-boundary[j][b];
                const auto cross=Diligent::cross(x,y);
                if(Diligent::dot(x,y)>=0 || Diligent::dot(cross,cross)>1e-8f*Diligent::dot(x,x)*Diligent::dot(y,y))continue;
                boundary[i]={boundary[i][1-a],boundary[j][1-b]};boundary.erase(boundary.begin()+j);joined=true;
            }
    }
    return boundary;
}

inline void buildPreparedVeinSurface(VeinIncisionGeometry &out)
{
    struct Face {std::array<unsigned,3> ids;unsigned count=0;};
    std::map<std::array<unsigned,3>,Face> faces;
    for(std::size_t i=0;i<out.tets.size();i+=4)
    {
        const auto a=out.tets[i],b=out.tets[i+1],c=out.tets[i+2],d=out.tets[i+3];
        for(const auto f:{std::array<unsigned,3>{a,c,b},{a,b,d},{a,d,c},{b,c,d}})
        {
            auto key=f;std::sort(key.begin(),key.end());auto &entry=faces[key];
            entry.ids=f;
            if(++entry.count>2)throw std::runtime_error("Invalid prepared tissue surface");
        }
    }
    out.surface={};out.surface.debugName="Vein.PreparedSurface";
    std::vector<unsigned> vertex(out.positions.size(),UINT32_MAX);
    for(const auto &[key,entry]:faces)
    {
        (void)key;if(entry.count!=1)continue;
        const auto &f=entry.ids;
        auto normal=Diligent::cross(out.positions[f[1]]-out.positions[f[0]],out.positions[f[2]]-out.positions[f[0]]);
        const auto area=veinLength(normal);
        if(area<=1e-12f)throw std::runtime_error("Invalid prepared tissue face");
        std::array<unsigned,3> ids;
        for(unsigned j=0;j<3;++j)
        {
            auto &v=vertex[f[j]];
            if(v==UINT32_MAX)
            {
                v=static_cast<unsigned>(out.surface.vertices.size());
                graphics::MeshResourceDesc::Vertex p{};p.position=out.positions[f[j]];p.normal={0,0,0};
                out.surface.vertices.push_back(p);out.surface.softBodyParticleIndices.push_back(f[j]);
            }
            out.surface.vertices[v].normal+=normal;ids[j]=v;
        }
        out.surface.indices.insert(out.surface.indices.end(),{ids[0],ids[2],ids[1]});
    }
    for(auto &v:out.surface.vertices)
    {
        const auto n=veinLength(v.normal);v.normal=n>1e-10f ? v.normal/n:Diligent::float3{0,1,0};
    }
}

// Conforming midpoint bisection: every tetrahedron sharing the chosen edge is
// divided, including its immediate neighbors. Existing point IDs stay stable
// for the tube's cloth attachments and end seals. No sides are disconnected.
inline VeinIncisionGeometry prepareVeinNearBladeTips(
    const std::vector<Diligent::float3> &rest,const std::vector<unsigned> &tets,
    const std::vector<Diligent::float3> &current,const std::vector<float> &masses,
    const std::vector<Diligent::float3> &tips,float radius,float target=kScissorPreparedEdgeLength)
{
    if(rest.size()!=current.size() || rest.size()!=masses.size() || tets.size()%4 ||
       !std::isfinite(target) || target<=0 || !std::isfinite(radius) || radius<=0 ||
       std::any_of(tips.begin(),tips.end(),[](auto p){return !std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z);}))
        throw std::invalid_argument("Invalid scissors preparation inputs");
    VeinIncisionGeometry out;out.positions=rest;out.tets=tets;out.particleMasses=masses;
    out.originalParticleCount=static_cast<unsigned>(rest.size());
    for(unsigned i=0;i<rest.size();++i)out.interpolation.push_back({i,i,0});
    // The loop below cannot split anything once either budget is exhausted.
    // Avoid building edge adjacency for a preparation that must be a no-op.
    if(rest.size()>=kScissorMaxPreparedPoints || tets.size()/4>=kScissorMaxPreparedTets)return out;
    auto live=current;
    const auto min3=[](auto a,auto b){return Diligent::float3{std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};};
    const auto max3=[](auto a,auto b){return Diligent::float3{std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};};
    constexpr std::array<std::array<unsigned,2>,6> edges{{{0,1},{0,2},{0,3},{1,2},{1,3},{2,3}}};
    const auto key=[](unsigned a,unsigned b){return (std::uint64_t(std::min(a,b))<<32)|std::max(a,b);};
    std::unordered_map<std::uint64_t,std::vector<unsigned>> incident;
    // Edges use REST length: pushing/stretching an already prepared region
    // must not repeatedly divide the same material. Only nearby children are
    // revisited; adjacency replaces a full-tube search for each edge split.
    struct Candidate {float length;std::uint64_t edge;bool operator<(const Candidate &b)const
        {return length!=b.length ? length<b.length:edge>b.edge;}};
    std::priority_queue<Candidate> pending;
    const auto near=[&](unsigned tet)
    {
        const auto i=std::size_t(tet)*4;
        auto low=live.at(out.tets[i]),high=low;
        for(unsigned j=1;j<4;++j){low=min3(low,live.at(out.tets[i+j]));high=max3(high,live.at(out.tets[i+j]));}
        for(auto center:tips)
        {
            const Diligent::float3 delta{std::max({low.x-center.x,center.x-high.x,0.f}),
                std::max({low.y-center.y,center.y-high.y,0.f}),std::max({low.z-center.z,center.z-high.z,0.f})};
            if(Diligent::dot(delta,delta)<=radius*radius)return true;
        }
        return false;
    };
    bool needsDivision=false;
    for(unsigned tet=0;tet<out.tets.size()/4 && !needsDivision;++tet)
    {
        if(!near(tet))continue;
        for(auto e:edges)
        {
            const auto d=rest.at(out.tets[tet*4+e[0]])-rest.at(out.tets[tet*4+e[1]]);
            needsDivision=needsDivision || Diligent::dot(d,d)>target*target*1.0001f;
        }
    }
    // Revisiting fine material needs no adjacency build, surface rebuild or
    // GPU topology upload. The cheap check also handles motion through air.
    if(!needsDivision)return out;
    const auto add=[&](unsigned tet)
    {
        const bool nearby=near(tet);
        for(auto e:edges)
        {
            const auto a=out.tets[tet*4+e[0]],b=out.tets[tet*4+e[1]];
            const auto k=key(a,b);incident[k].push_back(tet);
            const auto d=out.positions[a]-out.positions[b];const auto length=Diligent::dot(d,d);
            if(nearby && length>target*target*1.0001f)pending.push({length,k});
        }
    };
    const auto remove=[&](unsigned tet)
    {
        for(auto e:edges)
        {
            auto &ids=incident.at(key(out.tets[tet*4+e[0]],out.tets[tet*4+e[1]]));
            ids.erase(std::find(ids.begin(),ids.end(),tet));
        }
    };
    for(unsigned i=0;i<out.tets.size()/4;++i)add(i);
    while(!pending.empty())
    {
        const auto candidate=pending.top();pending.pop();
        const auto found=incident.find(candidate.edge);
        if(found==incident.end() || found->second.empty())continue;
        auto touching=found->second;
        if(!std::any_of(touching.begin(),touching.end(),near))continue;
        if(out.positions.size()>=kScissorMaxPreparedPoints ||
           out.tets.size()/4+touching.size()>kScissorMaxPreparedTets)break;
        const auto a=unsigned(candidate.edge>>32),b=unsigned(candidate.edge),id=unsigned(out.positions.size());
        const auto midpoint=(out.positions[a]+out.positions[b])*.5f;
        bool quality=true;
        for(auto tet:touching)
        {
            std::array<Diligent::float3,4> child;
            for(unsigned j=0;j<4;++j)child[j]=out.positions[out.tets[tet*4+j]];
            auto other=child;
            for(unsigned j=0;j<4;++j)
            {if(out.tets[tet*4+j]==a)child[j]=midpoint;if(out.tets[tet*4+j]==b)other[j]=midpoint;}
            quality=quality && physics::usableTetRestShape(child[0],child[1],child[2],child[3]) &&
                physics::usableTetRestShape(other[0],other[1],other[2],other[3]);
        }
        if(!quality)continue;
        std::sort(touching.begin(),touching.end());
        out.positions.push_back((out.positions[a]+out.positions[b])*.5f);
        live.push_back((live[a]+live[b])*.5f);out.interpolation.push_back({a,b,.5f});
        out.particleMasses.push_back(1); // Recomputed from final incident volume below.
        for(auto tet:touching)
        {
            const auto i=std::size_t(tet)*4;
            int ia=-1,ib=-1;
            for(int j=0;j<4;++j){if(out.tets[i+j]==a)ia=j;if(out.tets[i+j]==b)ib=j;}
            remove(tet);
            std::array<unsigned,4> other{out.tets[i],out.tets[i+1],out.tets[i+2],out.tets[i+3]};
            out.tets[i+ia]=id;other[ib]=id;out.tets.insert(out.tets.end(),other.begin(),other.end());
            add(tet);add(unsigned(out.tets.size()/4-1));
        }
    }
    if(out.positions.size()!=rest.size())
    {
        double mass=0;for(auto m:masses)mass+=m;
        lumpVeinPointMasses(out,mass);buildPreparedVeinSurface(out);
    }
    return out;
}

inline VeinIncisionGeometry prepareVeinNearBlades(
    const std::vector<Diligent::float3> &rest,const std::vector<unsigned> &tets,
    const std::vector<Diligent::float3> &current,const std::vector<float> &masses,
    Diligent::float3 center,float radius,float target=kScissorPreparedEdgeLength)
{
    return prepareVeinNearBladeTips(rest,tets,current,masses,{center},radius,target);
}

// Full triangle footprint in the blade plane. The half-plane tests include
// edges; unlike sparse samples they cannot miss a contact between sample points.
inline bool inBladeTriangle(Diligent::float3 p,const BladeTriangle &t,float tolerance=1e-6f)
{
    const auto n=Diligent::cross(t[1]-t[0],t[2]-t[0]);const auto length=veinLength(n);
    if(length<=1e-10f)return false;
    for(unsigned i=0;i<3;++i)
    {
        const auto edge=t[(i+1)%3]-t[i];
        if(Diligent::dot(Diligent::cross(edge,p-t[i]),n)<-tolerance*length*veinLength(edge))return false;
    }
    return true;
}

// Finite sharp-edge contact width. Half-plane expansion of a very narrow
// per-frame triangle makes arbitrarily long corners; use Euclidean distance
// to the projected footprint instead.
inline bool inBladeContactFootprint(Diligent::float3 p,const BladeTriangle &t,
    float tolerance=kScissorEdgeContactTolerance)
{
    const auto normal=Diligent::cross(t[1]-t[0],t[2]-t[0]);
    const auto square=Diligent::dot(normal,normal);if(square<1e-20f)return false;
    p-=normal*(Diligent::dot(p-t[0],normal)/square);
    if(inBladeTriangle(p,t))return true;
    for(unsigned i=0;i<3;++i) {
        const auto a=t[i],edge=t[(i+1)%3]-a;
        const auto along=std::clamp(Diligent::dot(p-a,edge)/Diligent::dot(edge,edge),0.f,1.f);
        const auto delta=p-(a+edge*along);
        if(Diligent::dot(delta,delta)<=tolerance*tolerance)return true;
    }
    return false;
}

inline bool bladeSegmentCrossesTriangle(Diligent::float3 a,Diligent::float3 b,const BladeTriangle &t)
{
    const auto n=Diligent::cross(t[1]-t[0],t[2]-t[0]);const auto length=veinLength(n);
    if(length<1e-10f)return false;
    const float da=Diligent::dot(a-t[0],n)/length,db=Diligent::dot(b-t[0],n)/length;
    if(std::abs(da)<1e-7f && inBladeTriangle(a,t))return true;
    if(std::abs(db)<1e-7f && inBladeTriangle(b,t))return true;
    if(da*db>0 || std::abs(da-db)<1e-10f)return false;
    return inBladeTriangle(a+(b-a)*(da/(da-db)),t);
}

inline bool bladeTriangleTouchesVolume(const BladeTriangle &triangle,
    const std::vector<Diligent::float3> &points,const std::vector<unsigned> &tets)
{
    const auto inside=[](Diligent::float3 p,const std::array<Diligent::float3,4> &v)
    {
        const auto a=v[1]-v[0],b=v[2]-v[0],c=v[3]-v[0],q=p-v[0];
        const auto d=Diligent::dot(a,Diligent::cross(b,c));if(std::abs(d)<1e-12f)return false;
        const float x=Diligent::dot(q,Diligent::cross(b,c))/d,
            y=Diligent::dot(a,Diligent::cross(q,c))/d,z=Diligent::dot(a,Diligent::cross(b,q))/d;
        return std::min({x,y,z,1-x-y-z})>=-1e-5f;
    };
    for(std::size_t i=0;i<tets.size();i+=4)
    {
        const std::array<Diligent::float3,4> v{points[tets[i]],points[tets[i+1]],points[tets[i+2]],points[tets[i+3]]};
        bool outside=false;
        for(unsigned axis=0;axis<3;++axis)
        {
            const auto coord=[&](auto p){return axis==0 ? p.x:axis==1 ? p.y:p.z;};
            const auto low=std::min({coord(v[0]),coord(v[1]),coord(v[2]),coord(v[3])});
            const auto high=std::max({coord(v[0]),coord(v[1]),coord(v[2]),coord(v[3])});
            outside=outside || std::max({coord(triangle[0]),coord(triangle[1]),coord(triangle[2])})<low-1e-7f ||
                std::min({coord(triangle[0]),coord(triangle[1]),coord(triangle[2])})>high+1e-7f;
        }
        if(outside)continue;
        for(auto p:triangle)if(inside(p,v))return true;
        for(unsigned a=0;a<4;++a)for(unsigned b=a+1;b<4;++b)
            if(bladeSegmentCrossesTriangle(v[a],v[b],triangle))return true;
        for(const auto face:{BladeTriangle{v[0],v[1],v[2]},{v[0],v[1],v[3]},
                            {v[0],v[2],v[3]},{v[1],v[2],v[3]}})
            for(unsigned edge=0;edge<3;++edge)
                if(bladeSegmentCrossesTriangle(triangle[edge],triangle[(edge+1)%3],face))return true;
    }
    return false;
}

// Local cuts can pass arbitrarily close to an existing point. Try merging
// those near intersections into existing points before rejecting a thin piece.
// Every accepted result meets the same shape-quality check as engine authoring.
template<class Opening>
inline std::optional<VeinIncisionGeometry> safeVeinPartition(
    const std::vector<Diligent::float3> &rest,const std::vector<unsigned> &tets,
    const std::vector<Diligent::float3> &current,const std::vector<float> &masses,
    const std::vector<float> &distances,Opening opening,bool disconnect)
{
    // Prefer existing material points when the blade-plane error stays within
    // the established contact tolerance. Starting with almost no snapping made
    // every tiny closing step create extremely thin, light pieces; successive
    // cuts then repeatedly split those pieces again.
    for(const float snap:{.45f,.35f,.20f,.12f,.06f,.03f,.005f})
    {
        try
        {
            auto cut=makeLocalVeinCutGeometry(rest,tets,current,distances,opening,masses,disconnect,snap);
            if(disconnect)
            {
                const auto cutDistances=interpolateVeinCutState(cut,distances);
                bool withinBlade=true;
                for(auto face:cut.cutTriangles)for(auto id:face)
                    withinBlade=withinBlade && std::abs(cutDistances[id])<=kScissorEdgeContactTolerance;
                if(!withinBlade)continue;
            }
            double totalMass=0;for(auto mass:masses)totalMass+=mass;
            lumpVeinPointMasses(cut,totalMass);
            return cut;
        }
        catch(const std::invalid_argument &e)
        {if(std::string(e.what())!="The cut did not touch tube material")throw;return std::nullopt;}
        catch(const std::runtime_error &e)
        {
            if(std::string(e.what())!="Local cut produced an invalid tetrahedron" &&
               std::string(e.what())!="Local cut left a tetrahedron crossing the opening")throw;
        }
    }
    return std::nullopt;
}
}
