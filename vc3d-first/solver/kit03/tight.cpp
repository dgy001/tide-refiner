// Local validation against the complete received draft. Endpoints only.
// Use the original MIT windcheck predicate on each diagonal and on missing-corner faces.
#define main upstream_windcheck_unmodified
#include "windcheck/selfcross.cpp"
#undef main
#include "contact.hpp"
#include "link.hpp"
#include <vector>
#include <array>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
namespace watch{
using std::min;using std::max;
struct XYZ{
    float x,y,z;
    bool valid()const{return x>=0&&y>=0&&z>=0;}
    operator Vec3()const{return {x,y,z};}
};
static_assert(sizeof(XYZ)==12);
bool same(const XYZ&a,const XYZ&b){return a.x==b.x&&a.y==b.y&&a.z==b.z;}
struct Shape{
    double x0=1.e18,y0=1.e18,z0=1.e18,x1=-1.e18,y1=-1.e18,z1=-1.e18;
    void add(const Vec3&a){
        x0=min(x0,a.x);x1=max(x1,a.x);y0=min(y0,a.y);y1=max(y1,a.y);z0=min(z0,a.z);z1=max(z1,a.z);
    }
    void add(const Shape&b){
        x0=min(x0,b.x0);x1=max(x1,b.x1);y0=min(y0,b.y0);y1=max(y1,b.y1);z0=min(z0,b.z0);z1=max(z1,b.z1);
    }
    bool near(const Shape&o)const{
        return x0<=o.x1+.101&&x1>=o.x0-.101&&y0<=o.y1+.101&&y1>=o.y0-.101&&z0<=o.z1+.101&&z1>=o.z0-.101;
    }
};
static constexpr int fac[4][3]={{0,1,2},{0,2,3},{0,1,3},{1,2,3}};
double extent(const Tri&t){return max({norm(t.b-t.a),norm(t.c-t.b),norm(t.a-t.c)});}
Vec3 area(const Tri&t){return cross(t.b-t.a,t.c-t.a);}
struct Pair{
    int idx[4],i,row,col,n=0,mask=0;
    Vec3 p[4],q[4];
    Shape live;
    Pair(int id,int w,const XYZ*a,const XYZ*b):idx{id,id+1,id+1+w,id+w},i(id),row(id/w),col(id%w){
        for(int k=0;k<4;k++){
            int j=idx[k];
            if(a[j].valid()){p[k]=a[j];q[k]=b[j];live.add(q[k]);n++;mask|=1<<k;}
        }
    }
    bool exists(int k)const{
        const int*o=fac[k];
        return (mask&(1<<o[0]))&&(mask&(1<<o[1]))&&(mask&(1<<o[2]));
    }
    Tri face(int k,bool after)const{
        const Vec3*a=after?q:p;
        auto b=fac[k];return {a[b[0]],a[b[1]],a[b[2]],row,col,k%2,0};
    }
    void flag(int k,unsigned char*f,int bit)const{for(int j:fac[k])f[idx[j]]|=bit;}
};
struct Node{Shape box;int a=-1,b=-1,y,x,h,w;};
struct Checker{
    int h,w;const XYZ *src,*dst;
    const double*cfg;
    unsigned char*flags;
    double *s;
    std::vector<Node>nodes;
    std::vector<unsigned char>active;
    std::vector<int>change;
    Checker(int h,int w,const XYZ*a,const XYZ*b,const double*cfg,unsigned char*f,double*s):
       h(h),w(w),src(a),dst(b),cfg(cfg),flags(f),s(s),active(h*w,0){
        std::fill(s,s+20,0.);
        std::fill(f,f+h*w,0);
        s[11]=1.;s[12]=1.;s[13]=1.;
        for(int j=0;j<h*w;j++){
            if(a[j].valid()!=b[j].valid())throw std::invalid_argument("different support");
            if(same(a[j],b[j]))continue;
            if(!a[j].valid())throw std::invalid_argument("sentinel changed");
            s[0]++;s[16]=max(s[16],norm(Vec3(a[j])-Vec3(b[j])));
            int r=j/w,c=j%w;
            for(int y=max(r-1,0);y<=min(h-2,r);y++)for(int x=max(c-1,0);x<=min(w-2,c);x++){
                int k=y*w+x;
                if(!active[k]){change.push_back(k);active[k]=1;}
            }
        }
        s[1]=change.size();
        if(change.empty())return;
        int root=tree(0,0,h-1,w-1);
        for(int id:change){
            Pair pair(id,w,a,b);if(pair.n<3)continue;
            metric(pair);
            visit(root,pair);
        }
        for(int j=0;j<h*w;j++)if(f[j]&&!same(a[j],b[j]))s[2]++;
    }
    int tree(int y,int x,int nh,int nw){
        Node b;
        if(nh*nw<=48){
            b.y=y;b.x=x;b.h=nh;b.w=nw;
            int n=0;
            for(int i=y;i<=y+nh;i++)for(int j=x;j<=x+nw;j++){
                XYZ t=dst[i*w+j];
                if(t.valid()){b.box.add(Vec3(t));n++;}
            }
            if(n<3)return -1;
        }else{
            if(nh<nw){b.a=tree(y,x,nh,nw/2);b.b=tree(y,x+nw/2,nh,nw-nw/2);}
            else{b.a=tree(y,x,nh/2,nw);b.b=tree(y+nh/2,x,nh-nh/2,nw);}
            if(b.a<0)return b.b;
            if(b.b<0)return b.a;
            b.box=nodes[b.a].box;b.box.add(nodes[b.b].box);
            b.x=b.y=b.h=b.w=0;
        }
        nodes.push_back(b);return int(nodes.size())-1;
    }
    void visit(int id,const Pair&t){
        if(id<0)return;
        const auto&b=nodes[id];
        if(!t.live.near(b.box))return;
        if(b.a>=0){visit(b.a,t);visit(b.b,t);return;}
        for(int y=b.y;y<b.y+b.h;y++)for(int x=b.x;x<b.x+b.w;x++){
            if(y==t.row&&x==t.col)continue;
            int j=y*w+x;
            if(active[j]&&j<=t.i)continue;
            Pair q(j,w,src,dst);
            if(q.n>=3&&t.live.near(q.live)){
                if(j>t.i)check(t,q);else check(q,t);
            }
        }
    }
    void metric(const Pair&v){
        for(int k=0;k<4;k++)if(v.exists(k)){
            Tri a=v.face(k,false),b=v.face(k,true);
            double ex=extent(a),ey=extent(b);
            if((ex>45.)!=(ey>45.)||(ex>60.)!=(ey>60.)){v.flag(k,flags,1);s[3]++;}
            // Include long incident faces.
            auto from=area(a),to=area(b);
            double left=norm(from),right=norm(to),d=dot(from,to);
            double retention=d/max(1e-15,left*left),cs=d/max(1e-15,right*left),stretch=right/max(1e-15,left);
            s[11]=min(s[11],retention);s[12]=min(s[12],cs);s[13]=max(s[13],stretch);
            if(d<=0.)s[17]++;
            if(left<1.e-7||retention<cfg[1]||cs<cfg[2]||stretch>cfg[3]){s[5]++;v.flag(k,flags,4);}
        }
        for(int i=0;i<4;i++){
            int j=(i+1)&3;
            if(!(v.mask&(1<<i))||!(v.mask&(1<<j)))continue;
            auto length=norm(v.p[i]-v.p[j]);
            // Constrain every incident side.
            double strain=std::abs(norm(v.q[i]-v.q[j])/max(1.e-8,length)-1.);
            s[10]=max(s[10],strain);
            if(strain>cfg[0]){s[4]++;flags[v.idx[i]]|=2;flags[v.idx[j]]|=2;}
        }
    }
    void check(const Pair&a,const Pair&b){
        for(int k=0;k<4;k++)if(a.exists(k)){
            Tri x=a.face(k,true);
            for(int l=0;l<4;l++)if(b.exists(l)){
                bool mixed=(a.n==4&&b.n==4&&((k/2)!=(l/2)));
                Tri y=b.face(l,true);
                s[6]++;
                Shape cx,cy;
                cx.add(x.a);cx.add(x.b);cx.add(x.c);
                cy.add(y.a);cy.add(y.b);cy.add(y.c);
                if(!cx.near(cy))continue;
                int u[3],v[3];
                bool unchanged=true;
                for(int i=0;i<3;i++){
                    u[i]=a.idx[fac[k][i]];v[i]=b.idx[fac[l][i]];
                    if(!same(src[u[i]],dst[u[i]])||!same(src[v[i]],dst[v[i]]))unchanged=false;
                }
                if(unchanged)continue;
                int pin=hinges::common(u,v);
                if(pin==-2)continue;
                if(pin>=0){
                    hinges::Hinge now(x,y,pin);
                    if(now.gap>=hinges::floor_sine)continue;
                    hinges::Hinge old(a.face(k,false),b.face(l,false),pin);
                    bool created=now.crosses()&&!old.crosses();
                    bool grew=now.crosses()&&old.crosses()&&now.len>old.len+cfg[4];
                    bool closer=!old.crosses()&&now.gap<old.gap-1.e-9;
                    if(created)s[mixed?8:7]++;
                    if(grew)s[15]++;
                    if(closer)s[18]++;
                    if(now.crosses()&&old.crosses()){
                        s[9]++;s[14]=max(s[14],now.len-old.len);
                    }
                    if(created||grew||closer){a.flag(k,flags,8);b.flag(l,flags,8);}
                    continue;
                }
                joint::Score now(x,y);
                if(now.gap>=.10)continue;
                Tri p=a.face(k,false),q=b.face(l,false);
                joint::Score old(p,q);
                auto hit=tri_tri(x,y,.001),prev=tri_tri(p,q,.001);
                bool created=now.crosses()&&!old.crosses();
                bool nominal=hit.verdict==TRANSVERSE&&prev.verdict!=TRANSVERSE;
                bool hidden=hit.verdict!=TRANSVERSE&&prev.verdict==TRANSVERSE&&now.crosses();
                bool grew=now.crosses()&&old.crosses()&&now.len>old.len+cfg[4];
                bool deep=hit.verdict==TRANSVERSE&&prev.verdict==TRANSVERSE&&hit.penetration>prev.penetration+cfg[4];
                bool closer=!old.crosses()&&now.gap<old.gap-1.e-7;
                if(created||nominal)s[mixed?8:7]++;
                if(grew||deep)s[15]++;
                if(closer)s[18]++;
                if(hidden)s[19]++;
                if(now.crosses()&&old.crosses()){s[9]++;s[14]=max(s[14],now.len-old.len);}
                if(created||nominal||grew||deep||hidden||closer){
                    a.flag(k,flags,8);b.flag(l,flags,8);
                }
            }
        }
    }
};
}
extern "C" int pin_audit(int h,int w,const watch::XYZ*a,const watch::XYZ*b,const double*config,unsigned char*f,double*stats){
    if(h<2||w<2||1LL*h*w>200000000)return 1;
    try{watch::Checker check(h,w,a,b,config,f,stats);return 0;}
    catch(...){return 2;}
}
