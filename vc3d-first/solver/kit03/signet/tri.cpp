// Exact point-to-triangle and angle-gated bilateral normal queries of one
// assigned surface. XYZ in voxel centers. BVH in double precision; retain
// deterministic input face indices and barycentric witnesses for both tests.
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>
#include <limits>
#include <stdexcept>
using namespace std;
namespace {
struct P {
    double a,b,c;
    P operator+(P y)const{return {a+y.a,b+y.b,c+y.c};}
    P operator-(P y)const{return {a-y.a,b-y.b,c-y.c};}
    P operator*(double w)const{return {a*w,b*w,c*w};}
    double operator[](int i)const{return i==0?a:i==1?b:c;}
    double dot(P y)const{return a*y.a+b*y.b+c*y.c;}
    P cross(P q)const{return {b*q.c-c*q.b,c*q.a-a*q.c,a*q.b-b*q.a};}
    double sq()const{return dot(*this);}
};
static_assert(sizeof(P)==3*sizeof(double));
struct Box {
    P lo{1e60,1e60,1e60},hi{-1e60,-1e60,-1e60};
    void add(P p){
        lo={min(lo.a,p.a),min(lo.b,p.b),min(lo.c,p.c)};
        hi={max(hi.a,p.a),max(hi.b,p.b),max(hi.c,p.c)};
    }
    double dist(P p) const {
        double d=0;
        for(int i=0;i<3;i++){double r=max({lo[i]-p[i],p[i]-hi[i],0.});d+=r*r;}
        return d;
    }
    bool intersects(P p,P n,double r) const {
        double a=-r,b=r;
        for(int i=0;i<3;i++){
            if(abs(n[i])<1.e-16){if(p[i]<lo[i]-1e-9||p[i]>hi[i]+1e-9)return false;continue;}
            double t=(lo[i]-p[i]-1.e-9)/n[i],u=(hi[i]-p[i]+1.e-9)/n[i];
            a=max(a,min(t,u));b=min(b,max(t,u));
            if(a>b)return false;
        }
        return true;
    }
};
struct Face {
    P a,b,c,unit,ctr;double inv;
    int index;
    // a,b,c are absolute coordinates. inv = 1 / |(b-a)x(c-a)|.
    void bary(P d,double& u,double& v)const{
        u=d.cross(c-a).dot(unit)*inv;
        v=(b-a).cross(d).dot(unit)*inv;
    }
};
struct Query {
    P p,n;double *out;
    double best,ray,gate;
    int best_id=-1,ray_id=-1;
    void test(const Face& f,bool near,bool cross){
        P d=p-f.a;
        double den=n.dot(f.unit),plane=d.dot(f.unit);
        if(cross&&abs(den)>=gate&&abs(den)>1e-12){
            double r=-plane/den;
            if(abs(r)<ray||(abs(r)==ray&&(ray_id<0||f.index<ray_id))){
                double u,v;f.bary(d+n*r,u,v);
                if(min({u,v,1.-u-v})>=-1e-10){
                    ray=abs(r);ray_id=f.index;
                    out[8]=r;out[9]=f.index;out[10]=u;out[11]=v;out[12]=den;
                }
            }
        }
        if(!near||plane*plane>best+1.e-9)return;
        auto take=[&](P diff,double u,double v){
            double s=diff.sq();
            if(s<best||(s==best&&(best_id<0||f.index<best_id))){
                best=s;best_id=f.index;
                out[0]=diff.a;out[1]=diff.b;out[2]=diff.c;out[3]=sqrt(s);
                out[4]=f.index;out[5]=u;out[6]=v;out[7]=den;
            }
        };
        double u,v;f.bary(d,u,v);
        if(min({u,v,1.-u-v})>=0)take(f.unit*(-plane),u,v);
        else{
            P ab=f.b-f.a,ac=f.c-f.a,bc=f.c-f.b;
            double t=clamp(d.dot(ab)/ab.sq(),0.,1.);take(ab*t-d,t,0);
            t=clamp(d.dot(ac)/ac.sq(),0.,1.);take(ac*t-d,0,t);
            t=clamp((p-f.b).dot(bc)/bc.sq(),0.,1.);take((f.b-p)+bc*t,1.-t,t);
        }
    }
};
struct Node {Box box;int begin=0,end=0,left=-1,right=-1;};
struct Tree {
    vector<Face> faces;vector<Node> cells;
    int build(int a,int b){
        Node x;x.begin=a;x.end=b;Box ctr;
        for(int k=a;k<b;k++){auto &f=faces[k];x.box.add(f.a);x.box.add(f.b);x.box.add(f.c);ctr.add(f.ctr);}
        int u=cells.size();cells.push_back(x);
        if(b-a>10){
            P d=ctr.hi-ctr.lo;
            int ax=d.a>d.b?0:1;if(d.c>d[ax])ax=2;
            int m=(a+b)>>1;
            nth_element(faces.begin()+a,faces.begin()+m,faces.begin()+b,[ax](const Face& f,const Face& g){
                return f.ctr[ax]<g.ctr[ax]||(f.ctr[ax]==g.ctr[ax]&&f.index<g.index);
            });
            int x0=build(a,m),x1=build(m,b);
            cells[u].left=x0;cells[u].right=x1;
        }
        return u;
    }
    void visit(int i,Query& q,bool near,bool ray)const{
        const auto& x=cells[i];
        near=near&&x.box.dist(q.p)<=q.best+1e-9;
        ray=ray&&x.box.intersects(q.p,q.n,q.ray);
        if(!near&&!ray)return;
        if(x.left<0){for(int j=x.begin;j<x.end;j++)q.test(faces[j],near,ray);return;}
        int u=x.left,v=x.right;
        if(cells[u].box.dist(q.p)>cells[v].box.dist(q.p))swap(u,v);
        visit(u,q,near,ray);visit(v,q,near,ray);
    }
};
}
extern "C" int signet_query(int count,const P* tri,int n,const P* points,const P* normals,double limit,double ray,double cosine,double* out){
    try{
        if(count<0||n<0||limit<=0||ray<=0||cosine<0||cosine>1)return -1;
        Tree tree;tree.faces.reserve(count);
        for(int i=0;i<count;i++){
            P a=tri[i*3],b=tri[3*i+1],c=tri[3*i+2];
            P u=(b-a).cross(c-a);double area=sqrt(u.sq());
            if(!isfinite(area))return -2;
            if(area<=1.e-10)continue;
            double inv=1./area;
            tree.faces.push_back({a,b,c,u*inv,(a+b+c)*(1./3),inv,i});
        }
        if(tree.faces.size())tree.build(0,tree.faces.size());
        for(int i=0;i<n;i++){
            double* d=out+i*13;
            fill(d,d+13,numeric_limits<double>::quiet_NaN());
            d[3]=numeric_limits<double>::infinity();d[4]=d[9]=-1.;
            Query q{points[i],normals[i],d,limit*limit,ray,cosine};
            if(tree.faces.size())tree.visit(0,q,true,normals[i].sq()>.9);
        }
        return int(tree.faces.size());
    }catch(...){return -4;}
}
