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
        auto ua=Result2{},ub=Result2{};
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
    std::vector<int> address(4*h*w,-1);
    for(int i=0;i<int(faces.size());i++)address[faces[i].id]=i;
    for(size_t i=0;i<faces.size();i++){
        const Item&A=faces[i];
        for(int dy=0;dy<2;dy++)for(int dx=(dy==0?1:-1);dx<=1;dx++){
            int row=A.r+dy,col=A.c+dx;
            if(row>=h-1||col<0||col>=w-1)continue;
            for(int t=0;t<4;t++){
                int k=address[4*(row*w+col)+t];if(k<0)continue;
                const Item&B=faces[k];
                // Quads sharing an edge may have two triangles that share
                // the entire edge. They cannot cross in their open interiors.
                int common=0;
                for(int u:fac[A.id%4])for(int v:fac[t]){
                    int cx[4]={0,1,1,0},cy[4]={0,0,1,1};
                    if(cx[u]==dx+cx[v]&&cy[u]==dy+cy[v])common++;
                }
                if(common>=2)continue;
                if(!A.box.near(B.box))continue;
                hits.add(A,B);
            }
        }
    }
    return 0;
}
}
extern "C" int64_t edge_pairs(int h,int w,const watch::XYZ*x,const watch::XYZ*y,double*out,int64_t capacity){
    try{
        cert::HitList store{out,capacity};
        if(cert::check(h,w,x,y,store))return -2;
        return store.count;
    }catch(...){return -1;}
}
