#pragma once
#include "psm_kinematics.h"

namespace cressim::neo::examples::psm
{
class ScissorJawIntent
{
    double requested=1;
    int direction=0;
public:
    double update(double actual,double command,double elapsed)
    {
        const int next=command<0 ? -1:command>0 ? 1:0;
        if(next==0 || next!=direction)requested=actual;
        direction=next;
        requested=std::clamp(requested+command*elapsed,0.,1.);
        return requested;
    }
};
// Tracks the sharp edge's attempted closing movement, independently of how
// quickly contact allows the physical jaw to follow that movement.
class ScissorCutProgress
{
    Commands last{};
    bool valid=false;
    double poseTolerance;
public:
    explicit ScissorCutProgress(double tolerance=1e-9):poseTolerance(tolerance) {}
    void reset() {valid=false;}
    bool advance(Commands &from,Commands &to)
    {
        bool samePose=valid;
        if(valid) {
            const auto a=forward(last)[tipLink],b=forward(to)[tipLink];
            for(const Vec sample:{Vec{},Vec{.02,0,0},Vec{0,.02,0},Vec{0,0,.02}})
                samePose=samePose && length(a.point(sample)-b.point(sample))<=poseTolerance;
        }
        if(samePose) {
            if(to[6]>=last[6]-1e-9)return false;
            from[6]=std::min(from[6],last[6]);
            // Keep one cutting plane while motion stays inside the existing
            // blade-contact accuracy, rather than shaving many adjacent planes.
            for(unsigned i=0;i<6;++i)from[i]=to[i]=last[i];
        }
        last=to;valid=true;return true;
    }
};
}
