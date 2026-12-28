// Fast reevaluation of known contacts, used for proposal ranking only.
// New contacts require full validation on the entire mesh.
#include "sentry.cpp"
#include "contact.hpp"
#include "link.hpp"
namespace batch {
using namespace watch;
extern "C" int known_contacts(int h,int w,const XYZ*q,int n,const int*ids,double*out){
    try{
        if(h<2||w<2||1LL*h*w>1000000||n<0)return 1;
        for(int r=0;r<n;r++){
            int a=ids[2*r],b=ids[2*r+1];
            if(a<0||b<0||a/4>=w*(h-1)||b/4>=w*(h-1)||a/4%w==w-1||b/4%w==w-1||a/4==b/4)return 2;
            Pair A(a/4,w,q,q),B(b/4,w,q,q);
            if(!A.exists(a%4)||!B.exists(b%4))return 3;
            Tri x=A.face(a%4,true),y=B.face(b%4,true);
            int u[3],v[3];
            for(int t=0;t<3;t++){
                u[t]=A.idx[fac[a%4][t]];v[t]=B.idx[fac[b%4][t]];
            }
            int pin=hinges::common(u,v);
            if(pin==-2)return 4;
            if(pin>=0){
                hinges::Hinge hit(x,y,pin);
                out[3*r]=hit.len;
                out[3*r+1]=std::min(.1,20.*hit.gap);
                out[3*r+2]=0.;
            }else{
                joint::Score hit(x,y);
                out[3*r]=hit.len;
                out[3*r+1]=hit.gap;
                bool local=std::abs(A.row-B.row)<=1&&std::abs(A.col-B.col)<=1;
                if(local)out[3*r+2]=0.;
                else {
                    auto effect=tri_tri(x,y,.001);
                    out[3*r+2]=(effect.verdict==TRANSVERSE)?effect.penetration:0.;
                }
            }
        }
        return 0;
    }catch(...){return 9;}
}
}
