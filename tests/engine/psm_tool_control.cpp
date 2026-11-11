#include "../../examples/helpers/psm_kinematics.h"
#include "../../examples/helpers/scissor_cut_progress.h"
#include "viewer/tool_gamepad.h"
#include <iostream>
#include <limits>
using namespace cressim::neo::examples::psm;
using namespace cressim::neo::viewer;
int main()
{
    const auto reference=tip(referenceQ);
    for(int i=0;i<16;++i) if(std::abs(reference.m[i]-referenceTip.m[i])>1e-12) return 1;
    Commands q{0,0,.1,0,0,0,.35};
    const auto start=q;
    for(int frame=0;frame<300;++frame) {
        auto goal=tip(q); goal.position(goal.position()+Vec{.00001,.000005,0});
        const auto before=q; q=moveTip(goal,q,1./60);
        if(length(goal.position()-tip(q).position())>2e-5) return 2;
        const double speed[6]{.6,.6,.04,.8,.8,.8};
        for(int j=0;j<6;++j) if(q[j]<lower[j] || q[j]>upper[j] || std::abs(q[j]-before[j])>speed[j]/60+1e-12) return 3;
        if(q[6]!=start[6]) return 4;
    }
    if(length(tip(q).position()-tip(start).position())<.002) return 5;
    auto far=tip(q); far.position({100,100,100}); const auto moved=moveTip(far,q,1./60);
    for(double v:moved) if(!std::isfinite(v)) return 6;
    if(moveTip(far,q,0)!=q) return 7;
    ToolGamepadFilter filter; ToolGamepadState s;
    s.connected=true;s.device=0;s.leftX=1;
    if(filter.update(s).x!=0) return 8; // Deflected on connect: disarmed.
    s.leftX=.02f; if(filter.update(s).x!=0) return 9;
    s.leftX=1; if(filter.update(s).x<.99f) return 10;
    s.connected=false; if(filter.update(s).x!=0) return 11;
    s.connected=true; if(filter.update(s).x!=0) return 12;
    s.leftX=0; filter.update(s); s.rightTrigger=1;s.precision=true;
    auto input=filter.update(s); if(input.z!=1 || input.speedScale!=.2f) return 13;
    s.rightTrigger=std::numeric_limits<float>::quiet_NaN(); if(filter.update(s).z!=0) return 14;
    ScissorCutProgress progress;
    Commands from{0,0,.1,0,0,0,1},to=from;to[6]=.8;
    if(!progress.advance(from,to))return 15;
    from[6]=1;
    if(progress.advance(from,to))return 16; // Same blocked attempt, no new cut.
    to[6]=.9;if(progress.advance(from,to))return 17;
    to[6]=.7;if(!progress.advance(from,to) || from[6]!=.8)return 18;
    to[0]=.01;from[6]=1;if(!progress.advance(from,to) || from[6]!=1)return 19;
    progress.reset();if(!progress.advance(from,to))return 20;
    ScissorJawIntent jaw;
    for(unsigned i=0;i<120;++i)jaw.update(1,-1,1./60);
    if(jaw.update(1,-1,1./60)!=0)return 21; // Blocked physical jaw still requests a complete cut.
    if(jaw.update(.35,1,1./60)<=.35)return 22; // Reversal opens immediately, without a hidden target backlog.
    if(jaw.update(.35,0,1./60)!=.35)return 23;
    ScissorCutProgress stable(.000375);
    from={0,0,.1,0,0,0,1};to=from;to[6]=.8;
    if(!stable.advance(from,to))return 24;
    from[6]=1;to[2]+=.00001;to[6]=.7;
    if(!stable.advance(from,to) || to[2]!=.1 || from[2]!=.1)return 25;
    std::cout<<"PSM FK, Cartesian control, input handling, and progressive cuts without duplicate blocked attempts passed.\n";
}
