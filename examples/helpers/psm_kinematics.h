#pragma once
#include "psm_model_data.h"
#include <stdexcept>

namespace cressim::neo::examples::psm
{
using Commands = std::array<double,7>;
using Frames = std::array<Pose,std::size(nodes)>;
inline Frames forward(const Commands &q)
{
    Frames frames{};
    for(std::size_t i=1;i<frames.size();++i) {
        const auto &n=nodes[i];
        const double value=n.control<0 ? 0 : q[n.control]*n.coefficient+n.offset;
        const Pose motion=n.kind==1 ? rotate(n.axis,value) : n.kind==2 ? translate(n.axis*value) : Pose{};
        frames[i]=frames[n.parent]*n.origin*motion;
    }
    return frames;
}
inline Pose tip(const Commands &q) { return forward(q)[tipLink]*translate({0,-.0094,0}); }

// Rate-limited six-axis tip control. Runs only for input, not for idle frames.
// Coordinates here remain metres/radians, regardless of the example's world scale.
inline Commands moveTip(Pose target, Commands q, double dt)
{
    if(!std::isfinite(dt) || dt<=0) return q;
    for(double v:target.m) if(!std::isfinite(v)) throw std::invalid_argument("Nonfinite tip target");
    dt=std::min(dt,.05);
    const double speed[6]{.6,.6,.04,.8,.8,.8}, scale[6]{1,1,.1,1,1,1}, weight[6]{10,10,10,1,1,1};
    double lo[6],hi[6];
    for(int i=0;i<6;++i) { lo[i]=std::max(lower[i],q[i]-speed[i]*dt); hi[i]=std::min(upper[i],q[i]+speed[i]*dt); }
    auto cost=[&](const Commands &p) { auto e=error(target,tip(p)); double c=0; for(int i=0;i<6;++i)c+=e[i]*e[i]*weight[i]*weight[i]; return c; };
    for(int iteration=0;iteration<12;++iteration) {
        const auto frames=forward(q); const auto current=frames[tipLink]*translate({0,-.0094,0});
        auto e=error(target,current);
        double j[6][6]{};
        // Include all mechanical followers along the actual path to the tip.
        for(int link=tipLink;nodes[link].parent>=0;link=nodes[link].parent) {
            const auto &n=nodes[link]; if(n.control<0 || n.control>=6) continue;
            const auto frame=frames[n.parent]*n.origin;
            const auto axis=frame.vector(n.axis)*n.coefficient;
            const auto linear=n.kind==2 ? axis : cross(axis,current.position()-frame.position());
            const auto angular=n.kind==1 ? axis : Vec{};
            const double column[6]{linear.x,linear.y,linear.z,angular.x,angular.y,angular.z};
            for(int r=0;r<6;++r) j[r][n.control]+=column[r]*weight[r]*scale[n.control];
        }
        double a[6][7]{};
        for(int r=0;r<6;++r) {
            for(int c=0;c<6;++c) { for(int k=0;k<6;++k)a[r][c]+=j[r][k]*j[c][k]; if(r==c)a[r][c]+=1e-6; }
            a[r][6]=e[r]*weight[r];
        }
        std::array<double,6> solved{}; if(!solve6(a,solved)) break;
        double step[6]{}, divisor=1;
        for(int k=0;k<6;++k) {
            for(int r=0;r<6;++r)step[k]+=scale[k]*j[r][k]*solved[r];
            divisor=std::max(divisor,std::abs(step[k])/(k==2 ? .015 : .15));
        }
        const double old=cost(q); bool accepted=false;
        for(double factor: {1.,.5,.25,.125,.0625}) {
            auto next=q; for(int k=0;k<6;++k) next[k]=std::clamp(q[k]+factor*step[k]/divisor,lo[k],hi[k]);
            if(cost(next)<old-1e-15) { q=next; accepted=true; break; }
        }
        if(!accepted) break;
    }
    return q;
}
}
