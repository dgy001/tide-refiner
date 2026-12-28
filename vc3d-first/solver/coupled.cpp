// Region solver. Optimize several incident faces together, then test the actual float32 result.
// The objective is a proposal engine. Only a later readback and separate intersection scan can admit it.
#include "sentry.cpp"
#include "contact.hpp"
#include "link.hpp"
#include <vector>
#include <numeric>
#include <stdexcept>
namespace suture {
using namespace watch;
using V=Vec3;
using std::min;using std::max;using std::abs;
using std::vector;
inline double sq(V a){return dot(a,a);}
inline V unit(V a){return a*(1./max(1.e-14,norm(a)));}
struct Face{
    int i,j,k,cell;
    bool main,variable;
    V normal;
    double maxedge,mag;
    Shape oldbox,box;
    V a,b,c;
    void update(const vector<V>&X){
        a=X[i];b=X[j];c=X[k];
        box=Shape{};box.add(a);box.add(b);box.add(c);
    }
    Tri at(const vector<V>&X)const{return {X[i],X[j],X[k],0,0,0,0};}
    void area_grad(V gn,vector<V>&g)const{
        auto gb=cross(c-a,gn),gc=cross(gn,b-a);
        g[j]=g[j]+gb;g[k]=g[k]+gc;g[i]=g[i]-gb-gc;
    }
};
struct Edge{int i,j;double prior;};
struct Link{int i,j;double target;bool crossed,base_crossed,native;int pin;};
#include "conic.hpp"
struct Axis{
    int a,b,c,d;
    V n;
    double gap=-1.e100;
    int lo=0,hi=0;
    double coeff=0.;
    // Separate A as the low triangle, B as the high one. Work relative to the first vertex.
    inline bool update(int i,int j,int k,int l,const int*ids,const V*P,double wanted){
        auto v=P[j]-P[i];auto w=P[l]-P[k];
        auto dir=cross(v,w);
        double m=norm(dir);
        if(m<1e-10)return false;
        double vals[6]={0.,dot(dir,P[1]-P[0]),dot(dir,P[2]-P[0]),
                        dot(dir,P[3]-P[0]),dot(dir,P[4]-P[0]),dot(dir,P[5]-P[0])};
        int am=0,ax=0,bm=3,bx=3;
        for(int q=1;q<=2;q++){
            if(vals[q]<vals[am])am=q;
            if(vals[q]>vals[ax])ax=q;
            if(vals[3+q]<vals[bm])bm=3+q;
            if(vals[3+q]>vals[bx])bx=3+q;
        }
        double f=vals[bm]-vals[ax],r=vals[am]-vals[bx];
        double h=max(f,r)/m;
        if(h>=wanted)return true;
        if(h>gap){
            n=dir*(1./m);gap=h;
            // gap = n dot (X[hi]-X[lo])
            lo=ids[(f>r)?ax:bx];hi=ids[(f>r)?bm:am];
            a=ids[i];b=ids[j];c=ids[k];d=ids[l];coeff=1./m;
        }
        return false;
    }
    inline bool open(const Face&t,const Face&u,double wanted){
        V p[6]={t.a,t.b,t.c,u.a,u.b,u.c};
        int ix[6]={t.i,t.j,t.k,u.i,u.j,u.k};
        if(update(0,1,0,2,ix,p,wanted)||update(3,4,3,5,ix,p,wanted))return true;
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            if(update(i,(i+1)%3,3+j,3+(j+1)%3,ix,p,wanted))return true;
        }
        return false;
    }
    void grad(const vector<V>&X,vector<V>&G,double deriv)const{
        if(gap<-1.e90)return;
        V z=(X[hi]-X[lo]-n*gap)*(deriv*coeff);
        V dv=cross(X[d]-X[c],z),dw=cross(z,X[b]-X[a]);
        G[hi]=G[hi]+n*deriv;G[lo]=G[lo]-n*deriv;
        G[b]=G[b]+dv;G[a]=G[a]-dv;G[d]=G[d]+dw;G[c]=G[c]-dw;
    }
};
inline bool nearby(const Shape&a,const Shape&b,double eps){
    return a.x0<=b.x1+eps&&a.x1>=b.x0-eps&&a.y0<=b.y1+eps&&a.y1>=b.y0-eps&&a.z0<=b.z1+eps&&a.z1>=b.z0-eps;
}
struct Model{
    int h,w;
    vector<int> map,indices;
    vector<double> radius;
    vector<V> orig,base,goal,point,grad;
    vector<Edge> edges;
    vector<Face> faces;
    vector<Link> links;
    vector<int> dynamic;
    int nvar=0;
    double gap;
    Model(int h,int w,const XYZ*x,const XYZ*b,const XYZ*y,const double*r,double min_gap,int64_t*stats):
        h(h),w(w),map(h*w,-1),gap(min_gap){
        auto add=[&](int j){
            if(map[j]>=0)return map[j];
            if(!x[j].valid())throw std::logic_error("invalid vertex");
            int k=indices.size();
            map[j]=k;indices.push_back(j);
            radius.push_back(r[j]);orig.push_back(x[j]);base.push_back(b[j]);goal.push_back(y[j]);
            return k;
        };
        Shape region;
        for(int j=0;j<h*w;j++)if(r[j]>0.){
            add(j);nvar++;
            auto d=V{r[j],r[j],r[j]};
            region.add(V(x[j])+d);region.add(V(x[j])-d);
        }
        if(nvar<1)throw std::logic_error("empty");
        for(int u=0;u<h-1;u++)for(int v=0;v<w-1;v++){
            int o=u*w+v;
            int m[4]={o,o+1,o+1+w,o+w};
            int ok=0;bool active=false;
            Shape box;
            for(int j:m)if(x[j].valid()){
                active|=r[j]>0.;
                ok++;box.add(V(b[j]));
            }
            if(ok<3||(!active&&!nearby(region,box,64.)))continue;
            for(int z=0;z<4;z++){
                int i=m[z],j=m[(z+1)%4];
                if(!x[i].valid()||!x[j].valid())continue;
                if(r[i]<=0&&r[j]<=0)continue;
                edges.push_back({add(i),add(j),norm(V(x[i])-V(x[j]))});
            }
            for(int z=0;z<4;z++){
                int i=m[fac[z][0]],j=m[fac[z][1]],k=m[fac[z][2]];
                if(!x[i].valid()||!x[j].valid()||!x[k].valid())continue;
                Face f{};
                f.i=add(i);f.j=add(j);f.k=add(k);f.cell=o;
                f.variable=r[i]>0||r[j]>0||r[k]>0;
                f.main=ok==4&&z>=2;
                auto t=f.at(orig);
                f.normal=area(t);f.mag=norm(f.normal);
                f.normal=unit(f.normal);f.maxedge=extent(t);
                for(int l:{f.i,f.j,f.k}){
                    auto d=V{radius[l],radius[l],radius[l]};
                    if(radius[l]>0.){
                       f.oldbox.add(orig[l]+d);f.oldbox.add(orig[l]-d);
                    }
                    f.oldbox.add(base[l]);
                }
                if(f.variable)dynamic.push_back(int(faces.size()));
                f.update(base);faces.push_back(f);
            }
        }
        vector<int> seq(faces.size());
        std::iota(seq.begin(),seq.end(),0);
        std::sort(seq.begin(),seq.end(),[this](int i,int j){
           auto x=faces[i].oldbox.x0;auto y=faces[j].oldbox.x0;return x==y?i<j:x<y;
        });
        int oldcount=0;
        for(size_t m=0;m<seq.size();m++){
            auto&A=faces[seq[m]];
            for(size_t n=m+1;n<seq.size();n++){
                auto&B=faces[seq[n]];
                if(B.oldbox.x0>A.oldbox.x1+gap+.01)break;
                if(!A.variable&&!B.variable)continue;
                if(A.cell==B.cell)continue;
                int is[3]={A.i,A.j,A.k},js[3]={B.i,B.j,B.k};
                int pin=hinges::common(is,js);
                if(pin==-2)continue;
                if(!nearby(A.oldbox,B.oldbox,gap+.01))continue;
                joint::Score old(A.at(orig),B.at(orig)),prior(A.at(base),B.at(base));
                if(old.crosses())oldcount++;
                double target=old.crosses()?gap:max(.12,min(gap,old.gap+.018));
                links.push_back({seq[m],seq[n],target,old.crosses(),prior.crosses(),A.main&&B.main,pin});
            }
        }
        std::sort(links.begin(),links.end(),[](const Link&a,const Link&b){
            return a.i==b.i?a.j<b.j:a.i<b.i;
        });
        point=base;grad.resize(base.size());
        stats[0]=nvar;stats[1]=map.size();stats[2]=base.size();stats[3]=faces.size();stats[4]=dynamic.size();
        stats[5]=links.size();stats[6]=oldcount;stats[7]=edges.size();
    }
    double evaluate(const V*delta,V*derivative,const double*cfg,double*stats){
        double total=0.;
        double regular=cfg[0],bias=cfg[1],hard=cfg[2],old=cfg[3],newhit=cfg[4],smooth=cfg[5];
        std::fill(stats,stats+18,0.);
        std::fill(grad.begin(),grad.end(),V{});
        for(int i=0;i<nvar;i++){
            point[i]=orig[i]+delta[i];
            auto z=point[i]-base[i],t=point[i]-goal[i];
            double r=norm(delta[i]),cost=regular*(sq(z)+bias*sq(t));
            grad[i]=(z+t*bias)*(2.*regular);
            stats[0]+=cost;total+=cost;
            double extra=r-radius[i]+.005;
            if(extra>0){
                double f=hard*8.;
                stats[1]+=extra*extra;total+=f*extra*extra;grad[i]=grad[i]+delta[i]*(2.*f*extra/max(1e-9,r));
            }
        }
        auto bar=[&](int i,int j,double target,bool upper,double wt){
            V d=point[i]-point[j];
            double r=norm(d),t=r-target;
            if((t>0)!=upper)return;
            double value=t*t;
            V v=d*(2.*wt*t/max(1.e-12,r));
            grad[i]=grad[i]+v;grad[j]=grad[j]-v;
            total+=wt*value;stats[2]+=value;
        };
        for(auto&e:edges){
            if(e.prior<1.e-7)continue;
            bar(e.i,e.j,e.prior*.781,false,2.*hard);
            bar(e.i,e.j,e.prior*1.219,true,2.*hard);
            auto u=point[e.i]-point[e.j]-(orig[e.i]-orig[e.j]);
            double v=sq(u)*smooth;
            total+=v;stats[3]+=v;
            grad[e.i]=grad[e.i]+u*(2.*smooth);grad[e.j]=grad[e.j]-u*(2.*smooth);
        }
        for(int id:dynamic){
            Face&f=faces[id];f.update(point);
            V u=cross(f.b-f.a,f.c-f.a);
            double norm_u=norm(u);double a=dot(u,f.normal);
            double c=max(f.maxedge,1.e-6);
            auto hinge=[&](double penalty,V gradient){
                if(penalty<=0.)return;
                double r=penalty/c;
                total+=hard*5.*r*r;stats[4]+=r*r;
                f.area_grad(gradient*(10.*hard*r/c),grad);
            };
            auto dn=u*(1./max(1.e-9,norm_u));
            hinge(.355*f.mag-a,f.normal*(-1.));
            hinge(.55*norm_u-a,dn*.55-f.normal);
            hinge(norm_u-1.83*f.mag,dn);
            int v[3]={f.i,f.j,f.k};
            for(double level:{45.,60.}){
                if(f.maxedge<=level){
                    for(int j=0;j<3;j++)bar(v[j],v[(j+1)%3],level-.023,true,hard*3.);
                }else{
                    int choice=0;double best=-1.;
                    for(int j=0;j<3;j++){
                        double m=sq(point[v[j]]-point[v[(j+1)%3]]);
                        if(m>best){choice=j;best=m;}
                    }
                    bar(v[choice],v[(choice+1)%3],level+.023,false,hard*3.);
                }
            }
        }
        for(auto&link:links){
            auto&A=faces[link.i];auto&B=faces[link.j];
            if(link.pin>=0){
                constexpr double unit_scale=24.;
                double extent=link.crossed?gap:std::min(gap,.195);
                double target=std::max(.007,extent/unit_scale);
                Aperture cone;
                if(cone.open(A,B,link.pin,point,target)||cone.gap<-1.e20)continue;
                double loss=(target-cone.gap)*unit_scale;
                double weight=(link.base_crossed?old:newhit)*(link.native?1.:cfg[6]);
                if(cone.gap<0.)stats[link.crossed?12:13]++;
                stats[link.crossed?14:15]+=loss*loss;
                stats[link.crossed?16:17]=max(stats[link.crossed?16:17],loss);
                total+=weight*loss*loss;
                cone.grad(grad,-2.*weight*loss*unit_scale);
                continue;
            }
            if(!nearby(A.box,B.box,link.target))continue;
            Axis axis;
            if(axis.open(A,B,link.target)||axis.gap<-1.e50)continue;
            double loss=link.target-axis.gap;
            double weight=(link.base_crossed?old:newhit)*(link.native?1.:cfg[6]);
            if(axis.gap<0.)stats[link.crossed?5:6]++;
            stats[link.crossed?7:8]+=loss*loss;
            stats[link.crossed?9:10]=max(stats[link.crossed?9:10],loss);
            total+=weight*loss*loss;
            axis.grad(point,grad,-2.*weight*loss);
        }
        std::copy(grad.begin(),grad.begin()+nvar,derivative);
        stats[11]=total;
        return total;
    }
};
}
extern "C" void* saddle_make(int h,int w,const watch::XYZ*x,const watch::XYZ*b,const watch::XYZ*y,const double*r,double gap,int64_t*info){
  if(h<=1||w<=1||1LL*h*w>1000000)return nullptr;
  try{return new suture::Model(h,w,x,b,y,r,gap,info);}catch(...){return nullptr;}
}
extern "C" void saddle_free(void*p){delete static_cast<suture::Model*>(p);}
extern "C" double saddle_cost(void*p,const Vec3*d,Vec3*g,const double*parameters,double*info){
    if(!p)return 1.e99;
    try{return static_cast<suture::Model*>(p)->evaluate(d,g,parameters,info);}catch(...){return 1.e99;}
}

