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
struct HitList {
    double* rows; long long capacity, count=0;
    void add(const Item&a,const Item&b){
        Score old(a.old,b.old),post(a.now,b.now);
        auto ua=tri_tri(a.old,b.old,.001),ub=tri_tri(a.now,b.now,.001);
        if(!old.crosses()&&!post.crosses()&&ua.verdict!=TRANSVERSE&&ub.verdict!=TRANSVERSE)return;
        if(count<capacity){
            double* p=rows+10*count;
            p[0]=a.id;p[1]=b.id;p[2]=old.len;p[3]=post.len;p[4]=old.gap;p[5]=post.gap;
            p[6]=ua.verdict==TRANSVERSE?ua.penetration:0.;
            p[7]=ub.verdict==TRANSVERSE?ub.penetration:0.;
            p[8]=!(a.diag&b.diag);
            p[9]=a.diag==2&&b.diag==2;
        }
        count++;
    }
};
int check(int h,int w,const XYZ*x,const XYZ*y,HitList&hits){
    if(h<2||w<2||1LL*h*w>1000000)return 1;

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
            hits.add(l,r);
        }
    }
    return 0;
}
}
extern "C" int64_t all_pairs(int h,int w,const watch::XYZ*x,const watch::XYZ*y,double*out,int64_t capacity){
    try{
        cert::HitList store{out,capacity};
        if(cert::check(h,w,x,y,store))return -2;
        return store.count;
    }catch(...){return -1;}
}
