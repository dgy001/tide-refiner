// Geometric endpoint diagnostics in local coordinates.
// Two tests. Direct edge-plane clipping and a separating-axis certificate.
// There is no dependence on the tolerance of tri_tri or its line projection.
#pragma once
#include <algorithm>
#include <cmath>
#include <limits>
namespace joint {
using std::min;using std::max;
inline Vec3 vertex(const Tri&x,int k){return k==0?x.a:(k==1?x.b:x.c);}
inline double gap_on(const Tri&A,const Tri&B,Vec3 d){
    double n=norm(d);
    if(n<1.e-15)return -1.e30;
    d=d*(1./n);
    double a1=dot(A.b-A.a,d),a2=dot(A.c-A.a,d);
    double b0=dot(B.a-A.a,d),b1=dot(B.b-A.a,d),b2=dot(B.c-A.a,d);
    return max(min({b0,b1,b2})-max({0.,a1,a2}),min({0.,a1,a2})-max({b0,b1,b2}));
}
inline double separation(const Tri&A,const Tri&B){
    Vec3 a[3]={A.b-A.a,A.c-A.b,A.a-A.c},b[3]={B.b-B.a,B.c-B.b,B.a-B.c};
    Vec3 n=cross(a[0],a[1]),m=cross(b[0],b[1]);
    double best=max(gap_on(A,B,n),gap_on(A,B,m));
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)best=max(best,gap_on(A,B,cross(a[i],b[j])));
    // In-plane directions can also witness positive separation on coplanar faces.
    if(best>=-1.e-10)for(int i=0;i<3;i++){
        best=max(best,gap_on(A,B,cross(a[i],n)));
        best=max(best,gap_on(A,B,cross(b[i],m)));
    }
    return best;
}
inline bool interval(const Tri&t,Vec3 point,Vec3 n,Vec3 line,Vec3 center,double&lower,double&upper){
    double d[3]={dot(n,t.a-point),dot(n,t.b-point),dot(n,t.c-point)};
    if(min({d[0],d[1],d[2]})>=-1.e-10||max({d[0],d[1],d[2]})<=1.e-10)return false;
    lower=1.e30;upper=-1.e30;
    // Clip all three edges against the plane. The open segment between extrema is interior.
    for(int i=0;i<3;i++){
        int j=(i+1)%3;
        if((d[i]>0.&&d[j]>0.)||(d[i]<0.&&d[j]<0.))continue;
        double weight=d[i]/(d[i]-d[j]);
        Vec3 q=vertex(t,i)-center+(vertex(t,j)-vertex(t,i))*weight;
        double s=dot(line,q);
        lower=min(lower,s);upper=max(upper,s);
    }
    return upper>lower;
}
inline double segment(const Tri&A,const Tri&B){
    Vec3 n=cross(A.b-A.a,A.c-A.a),m=cross(B.b-B.a,B.c-B.a);
    double p=norm(n),q=norm(m);
    if(p<1.e-12||q<1.e-12)return 0.;
    n=n*(1./p);m=m*(1./q);
    Vec3 v=cross(n,m);double length=norm(v);
    if(length<1.e-13)return 0.;
    Vec3 line=v*(1./length);
    double al,ah,bl,bh;
    if(!interval(A,B.a,m,line,A.a,al,ah)||!interval(B,A.a,n,line,A.a,bl,bh))return 0.;
    return max(0.,min(ah,bh)-max(al,bl));
}
struct Score{
    double gap,len;
    Score(const Tri&a,const Tri&b):gap(separation(a,b)),len(gap>1.e-8?0.:segment(a,b)){}
    bool crosses()const{return len>1.e-8;}
    bool inconsistent()const{return (gap<-1.e-8)!=crosses()&&std::abs(gap)>1.e-8;}
};
}
