// Trilinear binary profiles. Explicit XYZ coordinates, ZYX chunks. One calling thread.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
namespace {
struct V {double x,y,z;};
struct Vol{
    int nx,ny,nz,bx,by,bz,u,v,w;
    explicit Vol(const int*d): nx(d[2]),ny(d[1]),nz(d[0]),bx(d[5]),by(d[4]),bz(d[3]),
       u((nx+bx-1)/bx),v((ny+by-1)/by),w((nz+bz-1)/bz){}
    int id(int x,int y,int z)const{return ((z/bz)*v+y/by)*u+x/bx;}
    int loc(int x,int y,int z)const{return ((z%bz)*by+y%by)*bx+x%bx;}
    bool valid(int x,int y,int z)const{return x>=0&&x<nx&&y>=0&&y<ny&&z>=0&&z<nz;}
    bool safe()const{return nx>0&&ny>0&&nz>0&&1LL*u*v*w<10000000&&1LL*bx*by*bz<(1LL<<30);}
};
}
extern "C" int pin_required(const int*sz,int N,const V*p,const V*dir,int h,double spacing,unsigned char*needed){
    Vol vol(sz);
    if(!vol.safe()||N<1||h<1||spacing<=0)return -1;
    auto axis=[&](double x,double t,int l,int block){
        double r=std::abs(t)*spacing*h+1.01;
        return std::pair<int,int>{std::max(0,int(std::floor(x-r)))/block,
            std::min(l-1,int(std::ceil(x+r)))/block};
    };
    for(int j=0;j<N;j++){
        const V&a=p[j],&d=dir[j];
        auto X=axis(a.x,d.x,vol.nx,vol.bx),Y=axis(a.y,d.y,vol.ny,vol.by),Z=axis(a.z,d.z,vol.nz,vol.bz);
        for(int z=Z.first;z<=Z.second;z++)for(int y=Y.first;y<=Y.second;y++)for(int x=X.first;x<=X.second;x++)
            needed[(z*vol.v+y)*vol.u+x]=1;
    }
    return 0;
}
extern "C" int pin_profiles(const int*sz,int N,const V*p,const V*dir,int h,double spacing,
                         const uint8_t*const*pages,float*dst){
    Vol vol(sz);
    if(!vol.safe()||N<1||h<1||spacing<=0)return -1;
    for(int j=0;j<N;j++){
        const V&a=p[j],&d=dir[j];
        for(int k=-h;k<=h;k++){
            double s=spacing*k;
            double x=a.x+d.x*s,y=a.y+d.y*s,z=a.z+d.z*s;
            int ix=std::floor(x),iy=std::floor(y),iz=std::floor(z);
            if(!vol.valid(ix,iy,iz)||!vol.valid(ix+1,iy+1,iz+1))continue;
            x-=ix;y-=iy;z-=iz;
            double val=0.;
            auto i=vol.id(ix,iy,iz);
            if(i==vol.id(ix+1,iy+1,iz+1)){
                if(!pages[i])continue;
                const auto q=pages[i]+vol.loc(ix,iy,iz);
                for(int f=0;f<=1;f++)for(int e=0;e<=1;e++){
                    const auto r=q+(f*vol.by+e)*vol.bx;
                    val+=((r[0]>0)*(1.-x)+(r[1]>0)*x)*(e?y:1.-y)*(f?z:1.-z);
                }
            }else{
                for(int f=0;f<=1;f++)for(int e=0;e<=1;e++)for(int b=0;b<=1;b++){
                    const auto q=pages[vol.id(ix+b,iy+e,iz+f)];
                    if(q&&q[vol.loc(ix+b,iy+e,iz+f)]>0)
                        val+=(b?x:1.-x)*(e?y:1.-y)*(f?z:1.-z);
                }
            }
            dst[j*(2*h+1)+k+h]+=float(val);
        }
    }
    return 0;
}
