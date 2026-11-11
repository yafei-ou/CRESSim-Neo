#pragma once
#include <array>
#include <algorithm>
#include <cmath>

namespace cressim::neo::examples::psm
{
struct Vec
{
    double x=0,y=0,z=0;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y,z+b.z}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y,z-b.z}; }
    Vec operator*(double s) const { return {x*s,y*s,z*s}; }
};
inline double dot(Vec a, Vec b) { return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec cross(Vec a, Vec b) { return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x}; }
inline double length(Vec a) { return std::sqrt(dot(a,a)); }
struct Pose
{
    std::array<double,16> m{1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1};
    double &at(int r,int c) { return m[r*4+c]; }
    double at(int r,int c) const { return m[r*4+c]; }
    Vec position() const { return {m[3],m[7],m[11]}; }
    void position(Vec p) { m[3]=p.x; m[7]=p.y; m[11]=p.z; }
    Vec vector(Vec p) const { return {m[0]*p.x+m[1]*p.y+m[2]*p.z,m[4]*p.x+m[5]*p.y+m[6]*p.z,m[8]*p.x+m[9]*p.y+m[10]*p.z}; }
    Vec point(Vec p) const { return vector(p)+position(); }
    Pose operator*(const Pose &b) const
    {
        Pose result;
        for(int r=0;r<4;++r) for(int c=0;c<4;++c) {
            result.at(r,c)=0; for(int k=0;k<4;++k) result.at(r,c)+=at(r,k)*b.at(k,c);
        }
        return result;
    }
    Pose inverse() const
    {
        Pose result;
        for(int r=0;r<3;++r) for(int c=0;c<3;++c) result.at(r,c)=at(c,r);
        result.position(result.vector(position())*-1);
        return result;
    }
};
inline Pose translate(Vec p) { Pose r; r.position(p); return r; }
inline Pose rotate(Vec axis,double angle)
{
    const double norm=length(axis); if(norm<1e-15) return {};
    axis=axis*(1/norm);
    const double x=axis.x,y=axis.y,z=axis.z,c=std::cos(angle),s=std::sin(angle),d=1-c;
    return {{{c+x*x*d,x*y*d-z*s,x*z*d+y*s,0,
               y*x*d+z*s,c+y*y*d,y*z*d-x*s,0,
               z*x*d-y*s,z*y*d+x*s,c+z*z*d,0, 0,0,0,1}}};
}
// URDF -> the engine's Y-up coordinates (a reflection, not a rotation).
inline Pose engineAxes(Pose p)
{
    constexpr int axis[4]{0,2,1,3}; Pose result;
    for(int r=0;r<4;++r) for(int c=0;c<4;++c) result.at(r,c)=p.at(axis[r],axis[c]);
    return result;
}
inline Vec engineAxes(Vec p) { return {p.x,p.z,p.y}; }
// Local controller steps are small; the skew form is stable at zero rotation.
inline std::array<double,6> error(Pose target, Pose current)
{
    const auto d=target.position()-current.position();
    const auto r=target*current.inverse();
    return {d.x,d.y,d.z,(r.at(2,1)-r.at(1,2))*.5,
        (r.at(0,2)-r.at(2,0))*.5,(r.at(1,0)-r.at(0,1))*.5};
}
inline bool solve6(double a[6][7],std::array<double,6> &x)
{
    for(int i=0;i<6;++i) {
        int pivot=i; for(int j=i+1;j<6;++j) if(std::abs(a[j][i])>std::abs(a[pivot][i])) pivot=j;
        if(std::abs(a[pivot][i])<1e-14) return false;
        for(int k=i;k<7;++k) std::swap(a[i][k],a[pivot][k]);
        const double div=a[i][i]; for(int k=i;k<7;++k) a[i][k]/=div;
        for(int j=0;j<6;++j) if(j!=i) { const double f=a[j][i]; for(int k=i;k<7;++k) a[j][k]-=f*a[i][k]; }
    }
    for(int i=0;i<6;++i) x[i]=a[i][6];
    return true;
}
}
