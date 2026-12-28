// Low-storage persistent exact triangle index for whole TIFXYZ comparisons.
// Reuse the tested Signet triangle predicates, but avoid constructing the
// full 136 bytes/face soup, keeping cells in native row/column order.
#include "../signet/tri.cpp"
#include <cstdint>
#include <cstdio>
namespace ward {
struct XYZ {
    float x,y,z;
    bool valid()const{return x>=0&&y>=0&&z>=0;}
    operator P()const{return {x,y,z};}
};
struct Bulk {
    Box bounds;
    int a=-1,b=-1;
    int y=0,x=0,h=0,w=0;
};
struct View {
    int h,w;
    const XYZ* grid;
    double cap;
    bool flip;
    vector<unsigned char> flags;
    vector<Bulk> cells;
    int top=-1;
    // Bits 0,1 are main, 2,3 are flipped. When a corner is missing,
    // retain the triangle on the remaining three with consistent sign.
    int off[4][3];
    int64_t faces=0;
    View(int H,int W,const XYZ* g,double edge,bool other,double* mass):
        h(H),w(W),grid(g),cap(edge*edge),flip(other),flags(size_t(H)*W),
        off{{0,1,W},{W+1,W,1},{0,1,W+1},{0,W+1,W}} {
        if(mass)fill(mass,mass+size_t(H)*W*4,0.);
        top=build(0,0,h-1,w-1,mass);
    }
    Face facet(int i,int t)const{
        auto& p=off[t];P a=grid[i+p[0]],b=grid[i+p[1]],c=grid[i+p[2]];
        P n=(b-a).cross(c-a);double s=sqrt(n.sq());
        double inv=s>1.e-10?1./s:0.;
        return {a,b,c,n*inv,{},inv,4*i+t};
    }
    int build(int y,int x,int ny,int nx,double* mass){
        Bulk b;
        if(ny*nx<=8){
            b.y=y;b.x=x;b.h=ny;b.w=nx;
            bool used=false;
            for(int v=y;v<y+ny;v++)for(int u=x;u<x+nx;u++){
                int i=v*w+u;
                int n=grid[i].valid()+grid[i+1].valid()+grid[i+w].valid()+grid[i+w+1].valid();
                if(n<3)continue;
                for(int t=0;t<4;t++){
                    if(n==4&&(bool(t>1)!=flip))continue;
                    const int* ids=off[t];
                    if(n==3&&!(grid[i+ids[0]].valid()&&grid[i+ids[1]].valid()&&grid[i+ids[2]].valid()))continue;
                    Face f=facet(i,t);
                    if(!f.inv)continue;
                    if(cap>0.&&max({(f.b-f.a).sq(),(f.c-f.b).sq(),(f.a-f.c).sq()})>cap)continue;
                    flags[i]|=uint8_t(1<<t);faces++;
                    if(mass){
                        double amount=1./(6.*f.inv);
                        for(int j=0;j<3;j++){
                            double* p=mass+4*(i+ids[j]);p[3]+=amount;
                            for(int d=0;d<3;d++)p[d]+=f.unit[d]*amount;
                        }
                    }
                    b.bounds.add(f.a);b.bounds.add(f.b);b.bounds.add(f.c);used=true;
                }
            }
            if(!used)return -1;
        }else{
            if(nx>ny){
                b.a=build(y,x,ny,nx/2,mass);b.b=build(y,x+nx/2,ny,nx-nx/2,mass);
            }else{
                b.a=build(y,x,ny/2,nx,mass);b.b=build(y+ny/2,x,ny-ny/2,nx,mass);
            }
            if(b.a<0)return b.b;
            if(b.b<0)return b.a;
            b.bounds=cells[b.a].bounds;
            b.bounds.add(cells[b.b].bounds.lo);b.bounds.add(cells[b.b].bounds.hi);
        }
        int j=cells.size();cells.push_back(b);return j;
    }
    void visit(int j,Query& q,bool near,bool ray)const{
        const Bulk& b=cells[j];
        near=near&&b.bounds.dist(q.p)<=q.best+1.e-9;
        ray=ray&&b.bounds.intersects(q.p,q.n,q.ray);
        if(!near&&!ray)return;
        if(b.a<0){
            for(int v=b.y;v<b.y+b.h;v++)for(int u=b.x;u<b.x+b.w;u++){
                int i=v*w+u;
                unsigned z=flags[i];
                while(z){
                    int t=__builtin_ctz(z);z&=z-1;
                    q.test(facet(i,t),near,ray);
                }
            }
            return;
        }
        int p=b.a,r=b.b;
        if(cells[p].bounds.dist(q.p)>cells[r].bounds.dist(q.p))swap(p,r);
        visit(p,q,near,ray);visit(r,q,near,ray);
    }
};
}
extern "C" void* surface_new(int h,int w,const ward::XYZ* v,double edge,int flip,double* mass,int64_t* count){
    try{
        if(h<2||w<2||int64_t(h)*w>400000000||edge<0.)return nullptr;
        auto p=new ward::View(h,w,v,edge,bool(flip),mass);
        *count=p->faces;return p;
    }catch(...){return nullptr;}
}
extern "C" void surface_del(void* self){delete static_cast<ward::View*>(self);}
extern "C" int surface_near(void* self,int n,const P* x,const P* v,double limit,double ray,double cosine,double* out){
    try{
        if(!self||n<0||limit<=0.||ray<0.||cosine<0.||cosine>1.)return -1;
        const auto& t=*static_cast<ward::View*>(self);
        for(int i=0;i<n;i++){
            double a[13];fill(a,a+13,numeric_limits<double>::quiet_NaN());
            a[3]=numeric_limits<double>::infinity();a[4]=a[9]=-1.;
            Query q{x[i],v?v[i]:P{0.,0.,0.},a,limit*limit,ray,cosine};
            if(t.top>=0)t.visit(t.top,q,true,ray>0.&&q.n.sq()>.9);
            double* b=out+10*i;
            b[0]=a[0];b[1]=a[1];b[2]=a[2];b[3]=a[3];b[4]=a[7];b[5]=a[8];b[6]=a[12];b[7]=a[4];b[8]=a[9];b[9]=numeric_limits<double>::quiet_NaN();
            if(q.best_id>=0){
                auto f=t.facet(q.best_id/4,q.best_id%4);
                b[9]=f.unit.dot(P{a[0],a[1],a[2]});
            }
        }
        return 0;
    }catch(...){return -2;}
}
