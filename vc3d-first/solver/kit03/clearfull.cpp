// Compare two full material charts using swept AABBs and a separate contact test.
#include "sentry.cpp"
#include "contact.hpp"
#include <vector>
namespace cert {
using namespace watch;
struct Item {
    Tri old,now;
    int r,c,id,diag;
    bool active;
    Shape box;
};
using joint::Score;
void compare(const Item&a,const Item&b,double*out){
    Score A(a.old,b.old),B(a.now,b.now);
    bool old=A.crosses(),now=B.crosses();
    out[0]+=old;out[1]+=now;
    out[2]+=!old&&now;out[3]+=old&&!now;
    out[4]+=old&&now&&B.len>A.len+.25;
    out[5]+=A.len;out[6]+=B.len;
    out[7]+=old&&B.gap>=.10;
    out[8]+=!old&&B.gap<.10&&B.gap<A.gap-1.e-7;
    out[9]+=A.inconsistent()||B.inconsistent();
    if(old||now||B.gap<.1){
        auto u=tri_tri(a.old,b.old,.001),v=tri_tri(a.now,b.now,.001);
        out[10]+=u.verdict==TRANSVERSE;
        out[11]+=v.verdict==TRANSVERSE;
        out[12]+=u.verdict==TRANSVERSE&&v.verdict!=TRANSVERSE&&now;
        out[13]+=u.verdict==TRANSVERSE&&v.verdict!=TRANSVERSE&&B.gap>=.10;
        out[14]+=v.verdict!=TRANSVERSE&&now;
        out[15]+=u.verdict!=TRANSVERSE&&v.verdict==TRANSVERSE;
        out[16]+=B.gap<.10&&B.gap>=-1.e-8;
        out[17]+=!old&&now?B.len:0.;
        out[18]+=old&&now&&B.len>A.len?B.len-A.len:0.;
        out[19]+=old&&now&&B.len<A.len?A.len-B.len:0.;
    }
}
int check(int h,int w,const XYZ*x,const XYZ*y,double*out){
    if(h<2||w<2||1LL*h*w>1000000)return 1;
    std::fill(out,out+64,0.);
    std::vector<Item> faces;
    for(int r=0;r<h-1;r++)for(int c=0;c<w-1;c++){
        int i=r*w+c;
        Pair at(i,w,x,y);
        if(at.n<3)continue;
        for(int k=0;k<4;k++)if(at.exists(k)){
            Item q{};
            q.old=at.face(k,false);q.now=at.face(k,true);
            // Count all possible faces, including atypically long edges.
            q.r=r;q.c=c;q.id=i*4+k;q.diag=at.n==4?1<<(k/2):3;
            for(int l:fac[k]){
                q.box.add(at.p[l]);q.box.add(at.q[l]);
                if(!same(x[at.idx[l]],y[at.idx[l]]))q.active=true;
            }
            faces.push_back(q);
        }
    }
    std::sort(faces.begin(),faces.end(),[](const auto&a,const auto&b){
        return a.box.x0==b.box.x0?a.id<b.id:a.box.x0<b.box.x0;
    });
    for(size_t i=0;i<faces.size();i++){
        auto&A=faces[i];auto&s=A.box;
        for(size_t j=i+1;j<faces.size();j++){
            auto&B=faces[j];auto&t=B.box;
            if(t.x0>s.x1+.101)break;
            if(t.y0>s.y1+.101||s.y0>t.y1+.101||t.z0>s.z1+.101||s.z0>t.z1+.101)continue;
            if(std::abs(A.r-B.r)<=1&&std::abs(A.c-B.c)<=1)continue;
            auto&l=A.id<B.id?A:B;auto&r=A.id<B.id?B:A;
            compare(l,r,out+((l.diag&r.diag)?0:20));
            if(l.diag==2&&r.diag==2)compare(l,r,out+40);
        }
    }
    return 0;
}
}
extern "C" int measure_axis(int h,int w,const watch::XYZ*x,const watch::XYZ*y,double*out){
    try{return cert::check(h,w,x,y,out);}catch(...){return 3;}
}
extern "C" int twins(int n,const double*val,double*out){
    for(int k=0;k<n;k++){
        auto p=val+18*k;
        auto point=[p](int i){return Vec3(p[3*i],p[3*i+1],p[3*i+2]);};
        auto t=Tri{point(0),point(1),point(2)},u=Tri{point(3),point(4),point(5)};
        joint::Score a(t,u);auto b=tri_tri(t,u,.001);
        out[4*k]=a.gap;out[4*k+1]=a.len;out[4*k+2]=b.verdict;out[4*k+3]=b.penetration;
    }
    return 0;
}

