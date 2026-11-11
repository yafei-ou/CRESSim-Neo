#pragma once

#include "vein_incision_geometry.h"

namespace cressim::neo::examples::helpers
{
// Transfer the authored surface field through the same edge interpolation as
// the physical state. Render components retain separate vertices at sharp rims
// and new wound faces; subdivision never averages a cap into the curved wall.
inline void preserveVeinSurfaceAppearance(VeinIncisionGeometry &edit,
    const std::vector<Diligent::float3> &oldRest, const graphics::MeshResourceDesc &source)
{
    if (!source.softBodyDeformationNormals) return;
    if (edit.originalParticleCount != oldRest.size() ||
        edit.interpolation.size() != edit.positions.size())
        throw std::invalid_argument("Surface transfer requires matching subdivision ancestry");
    using Vertex=graphics::MeshResourceDesc::Vertex;
    std::vector<unsigned> roots(source.vertices.size());
    for(unsigned i=0;i<roots.size();++i)roots[i]=i;
    const auto root=[&](unsigned i) {
        while(roots.at(i)!=i){roots[i]=roots[roots[i]];i=roots[i];}return i;
    };
    for(std::size_t i=0;i<source.indices.size();i+=3)
    {
        const auto a=root(source.indices.at(i)),b=root(source.indices.at(i+1)),c=root(source.indices.at(i+2));
        roots[b]=a;roots[c]=a;
    }
    std::map<unsigned,unsigned> groupFlags;
    for(std::size_t i=0;i<source.indices.size();i+=3)
        groupFlags[root(source.indices[i])]|=source.softBodyTriangleFlags.empty() ? 0u:
            source.softBodyTriangleFlags.at(i/3)&graphics::MeshResourceDesc::kSoftBodyCutFace;
    std::map<std::array<float,3>,unsigned> points;
    if(source.softBodyParticleIndices.empty())
        for(unsigned i=0;i<oldRest.size();++i)points.emplace(
            std::array<float,3>{oldRest[i].x,oldRest[i].y,oldRest[i].z},i);
    std::vector<std::map<unsigned,Vertex>> fields(edit.positions.size());
    for(unsigned i=0;i<source.vertices.size();++i)
    {
        const auto &v=source.vertices[i];
        const auto id=source.softBodyParticleIndices.empty()
            ? points.at({v.position.x,v.position.y,v.position.z})
            : source.softBodyParticleIndices.at(i);
        if(id>=oldRest.size())throw std::invalid_argument("Invalid original surface point");
        fields[id].emplace(root(i),v);
    }
    for(unsigned i=static_cast<unsigned>(oldRest.size());i<fields.size();++i)
    {
        const auto &p=edit.interpolation[i];
        if(p.a>=i || p.b>=i)throw std::invalid_argument("Invalid surface interpolation ancestry");
        for(const auto &[group,a]:fields[p.a])
        {
            const auto b=fields[p.b].find(group);if(b==fields[p.b].end())continue;
            const auto t=p.fraction;Vertex v;
            v.normal=a.normal*(1-t)+b->second.normal*t;
            v.texCoordU=a.texCoordU*(1-t)+b->second.texCoordU*t;
            v.texCoordV=a.texCoordV*(1-t)+b->second.texCoordV*t;
            v.tangent=a.tangent*(1-t)+b->second.tangent*t;
            fields[i].emplace(group,v);
        }
    }
    graphics::MeshResourceDesc surface;
    surface.debugName=edit.surface.debugName;
    surface.softBodyDeformationNormals=true;
    std::map<std::pair<unsigned,unsigned>,unsigned> vertices;
    for(std::size_t i=0;i<edit.surface.indices.size();i+=3)
    {
        std::array<unsigned,3> ids;
        for(unsigned j=0;j<3;++j)ids[j]=edit.surface.softBodyParticleIndices.at(edit.surface.indices.at(i+j));
        unsigned group=UINT32_MAX;
        for(const auto &[candidate,value]:fields.at(ids[0]))
        {
            (void)value;
            if(fields[ids[1]].count(candidate) && fields[ids[2]].count(candidate))
            {group=candidate;break;}
        }
        // A shading group can span a curved wall. Sharing that group does not
        // make a newly exposed volume face part of the old exterior surface.
        if(!edit.surface.softBodyTriangleFlags.empty() &&
           (edit.surface.softBodyTriangleFlags.at(i/3)&graphics::MeshResourceDesc::kSoftBodyCutFace))
            group=UINT32_MAX;
        Diligent::float3 woundNormal{};
        unsigned flags=group==UINT32_MAX ? graphics::MeshResourceDesc::kSoftBodyCutFace:groupFlags[group];
        if(group==UINT32_MAX)
        {
            // A genuinely new cut surface has no old surface field. Give it
            // its own normal and keep its edge sharp against the uncut tissue.
            group=static_cast<unsigned>(source.vertices.size()+i/3);
            woundNormal=Diligent::cross(edit.positions[ids[2]]-edit.positions[ids[0]],
                                       edit.positions[ids[1]]-edit.positions[ids[0]]);
            const auto length=Diligent::length(woundNormal);
            if(length<=1e-12f)throw std::invalid_argument("Degenerate appearance-transfer face");
            woundNormal/=length;
        }
        for(const auto id:ids)
        {
            const auto key=std::pair{id,group};auto found=vertices.find(key);
            if(found==vertices.end())
            {
                Vertex vertex;
                if(group<source.vertices.size())vertex=fields[id].at(group);
                else vertex.normal=woundNormal;
                vertex.position=edit.positions[id];
                const auto index=static_cast<unsigned>(surface.vertices.size());
                surface.vertices.push_back(vertex);surface.softBodyParticleIndices.push_back(id);
                found=vertices.emplace(key,index).first;
            }
            surface.indices.push_back(found->second);
        }
        surface.softBodyTriangleFlags.push_back(flags);
    }
    // The original outer wall also forms the rim of the opening. Its faces
    // keep ordinary contact normals, but may already overlap a blade when the
    // cut is exposed. Mark only faces incident to real wound points, instead
    // of changing contact behavior for the whole tube.
    std::vector<bool> woundPoint(edit.positions.size(),false);
    for(std::size_t i=0;i<surface.indices.size();i+=3)
        if(surface.softBodyTriangleFlags[i/3]&graphics::MeshResourceDesc::kSoftBodyCutFace)
            for(unsigned j=0;j<3;++j)woundPoint[surface.softBodyParticleIndices[surface.indices[i+j]]]=true;
    for(std::size_t i=0;i<surface.indices.size();i+=3)
        for(unsigned j=0;j<3;++j)if(woundPoint[surface.softBodyParticleIndices[surface.indices[i+j]]])
            surface.softBodyTriangleFlags[i/3]|=graphics::MeshResourceDesc::kSoftBodyCutRim;
    edit.surface=std::move(surface);
}
}
