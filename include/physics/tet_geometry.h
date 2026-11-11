#pragma once
#include "DiligentEngine/DiligentCore/Common/interface/BasicMath.hpp"
#include <algorithm>
#include <array>
#include <cmath>

namespace cressim::neo::physics
{
// A volume measured in scene units cannot distinguish a valid small element
// from a flattened large one. Normalize by the longest edge cubed instead.
// Double intermediates keep the authoring decision stable on locally refined
// float meshes; the runtime still receives ordinary float positions/volumes.
inline bool usableTetRestShape(Diligent::float3 a,Diligent::float3 b,
                              Diligent::float3 c,Diligent::float3 d)
{
    const std::array<Diligent::float3,4> p{a,b,c,d};
    double longestSquared=0;
    for(unsigned i=0;i<4;++i)for(unsigned j=i+1;j<4;++j)
    {
        const double x=double(p[i].x)-p[j].x,y=double(p[i].y)-p[j].y,z=double(p[i].z)-p[j].z;
        longestSquared=std::max(longestSquared,x*x+y*y+z*z);
    }
    const double ax=double(b.x)-a.x,ay=double(b.y)-a.y,az=double(b.z)-a.z;
    const double bx=double(c.x)-a.x,by=double(c.y)-a.y,bz=double(c.z)-a.z;
    const double cx=double(d.x)-a.x,cy=double(d.y)-a.y,cz=double(d.z)-a.z;
    const double sixVolume=(ay*bz-az*by)*cx+(az*bx-ax*bz)*cy+(ax*by-ay*bx)*cz;
    const float storedVolume=static_cast<float>(sixVolume/6);
    return std::isfinite(storedVolume) && storedVolume!=0 && std::isfinite(sixVolume) && std::isfinite(longestSquared) && longestSquared>0 &&
        std::abs(sixVolume)>1e-6*longestSquared*std::sqrt(longestSquared);
}
}
