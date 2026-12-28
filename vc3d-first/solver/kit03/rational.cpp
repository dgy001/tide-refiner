// Independent broad phase and necessary-plane tests for native meshes.
// Integer grid bound checked before every determinant. Even with xyz within
// +/- 100,000,000,000 the determinant is below 6*(2e11)^3 < 2^127.
// Multiplications of two plane distances are deferred to Python integers.
#include <array>
#include <vector>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <cstdlib>
namespace integral{
using std::min;using std::max;
using Point=std::array<int64_t,3>;
using Big=__int128_t;
using Normal=std::array<Big,3>;
struct Face {
    int id;
    int idx[3];
    Point lo,hi;
    Normal normal;
};
Point sub(Point a,Point b){return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};}
Normal cross(Point a,Point b){
    return {Big(a[1])*b[2]-Big(b[1])*a[2],Big(a[2])*b[0]-Big(b[2])*a[0],
            Big(a[0])*b[1]-Big(b[0])*a[1]};
}
Big dot(Normal n,Point a){return n[0]*a[0]+n[1]*a[1]+n[2]*a[2];}
bool maybe(const Face&A,const Face&B,const Point* xyz,int count){
    int zero=0,pos=0,neg=0;
    auto origin=xyz[B.idx[0]];
    for(int i:A.idx){
        auto s=dot(B.normal,sub(xyz[i],origin));
        zero+=s==0;pos+=s>0;neg+=s<0;
    }
    // A single pre-existing corner or one complete common edge
    // already accounts for all incidence when no other vertex
    // lies in the plane and the face is on just one side.
    return (pos&&neg)||zero>count;
}
extern "C" int64_t exact_filter(int n,const Point*xyz,int m,const int*f,int*requested,int64_t cap,int64_t*count){
    if(n<3||n>1000000||m<1||m>4000000)return -1;
    for(int i=0;i<n;i++)for(int k=0;k<3;k++)if(xyz[i][k]<-100000000000LL||xyz[i][k]>100000000000LL)return -2;
    std::vector<Face> t;t.reserve(m);
    for(int i=0;i<m;i++){
        Face b{};b.id=i;
        for(int j=0;j<3;j++){
            int k=f[3*i+j];
            if(k<0||k>=n)return -3;
            b.idx[j]=k;
            for(int u=0;u<3;u++){
                int64_t x=xyz[k][u];
                b.lo[u]=j?min(b.lo[u],x):x;
                b.hi[u]=j?max(b.hi[u],x):x;
            }
        }
        auto a=xyz[b.idx[0]];
        b.normal=cross(sub(xyz[b.idx[1]],a),sub(xyz[b.idx[2]],a));
        if(b.normal==Normal{})return -4;
        t.push_back(b);
    }
    std::sort(t.begin(),t.end(),[](const Face&a,const Face&b){return a.lo[0]<b.lo[0]||(a.lo[0]==b.lo[0]&&a.id<b.id);});
    int64_t wrote=0,inspected=0;
    for(int i=0;i<m;i++){
        auto&a=t[i];
        for(int j=i+1;j<m;j++){
            auto&b=t[j];
            if(b.lo[0]>a.hi[0])break;
            if(b.lo[1]>a.hi[1]||a.lo[1]>b.hi[1]||b.lo[2]>a.hi[2]||a.lo[2]>b.hi[2])continue;
            inspected++;
            int common=0;
            for(auto p:a.idx)for(auto q:b.idx)common+=p==q;
            if(common>2)return -5;
            if(!maybe(a,b,xyz,common)||!maybe(b,a,xyz,common))continue;
            if(wrote<cap){
                requested[2*wrote]=min(a.id,b.id);
                requested[2*wrote+1]=max(a.id,b.id);
            }
            wrote++;
        }
    }
    *count=inspected;return wrote;
}
}
