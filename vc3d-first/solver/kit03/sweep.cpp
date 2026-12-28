// Independent all-face enumeration using a sorted world-X sweep. The narrow
// predicate is intentionally identical to the one tested by the tiled search.
#define main windcheck_unmodified_main
#include "windcheck/selfcross.cpp"
#undef main
#include <map>
#include <algorithm>
#include <cstring>
#include <vector>
#include <cmath>
#include <cstdint>
namespace compare_faces {
struct Row{
    Tri tri;
    double lo[3],hi[3];
    int local,diag;
    int64_t key;
};
using Key=std::pair<int64_t,int64_t>;
struct Hit{double depth;int mixed;};
using Table=std::map<Key,Hit>;
template<class T> Table scan(int h,int w,const T*p,double cap,int64_t*totals){
    std::vector<Row> rows;
    auto position=[p](int i){return Vec3{p[i*3],p[i*3+1],p[i*3+2]};};
    auto present=[&](int i){return p[i*3]>=0.&&p[i*3+1]>=0.&&p[i*3+2]>=0.;};
    const int triplets[4][3]={{0,1,w+1},{0,w+1,w},{0,1,w},{1,w+1,w}};
    for(int y=0;y<h-1;y++)for(int x=0;x<w-1;x++){
        int i=y*w+x;
        int live=present(i)+present(i+1)+present(i+w)+present(i+w+1);
        if(live<3||(sizeof(T)==8&&live<4))continue;
        for(int t=(sizeof(T)==8?2:0);t<4;t++){
            int r=i+triplets[t][0],s=i+triplets[t][1],v=i+triplets[t][2];
            if(!present(r)||!present(s)||!present(v))continue;
            Vec3 a=position(r),b=position(s),c=position(v);
            if(norm(a-b)>cap||norm(a-c)>cap||norm(b-c)>cap)continue;
            Row f{};
            f.tri=Tri{a,b,c,y,x,t%2,0};f.key=4LL*i+t;f.local=t;f.diag=live==4?1<<(t/2):3;
            for(int d=0;d<3;d++){
                f.lo[d]=std::min({p[3*r+d],p[3*s+d],p[3*v+d]});
                f.hi[d]=std::max({p[3*r+d],p[3*s+d],p[3*v+d]});
            }
            rows.push_back(f);
        }
    }
    *totals=rows.size();
    std::sort(rows.begin(),rows.end(),[](const auto&a,const auto&b){
        return a.lo[0]==b.lo[0]?a.key<b.key:a.lo[0]<b.lo[0];
    });
    Table seen;
    for(size_t i=0;i<rows.size();i++){
        auto&a=rows[i];
        for(size_t j=i+1;j<rows.size()&&rows[j].lo[0]<=a.hi[0]+.001;j++){
            auto&b=rows[j];
            if(a.lo[1]>b.hi[1]+.001||a.hi[1]+.001<b.lo[1]||a.lo[2]>b.hi[2]+.001||a.hi[2]+.001<b.lo[2])continue;
            if(std::abs(a.tri.v-b.tri.v)<=1&&std::abs(a.tri.u-b.tri.u)<=1)continue;
            ++totals[1];
            bool forward=a.key<b.key;
            auto hit=forward?tri_tri(a.tri,b.tri,.001):tri_tri(b.tri,a.tri,.001);
            if(hit.verdict!=TRANSVERSE)continue;
            Key key=std::minmax(a.key,b.key);
            seen.emplace(key,Hit{hit.penetration,!(a.diag&b.diag)});
        }
    }
    return seen;
}
}
template<class T>int census(int h,int w,const T*old_grid,const T*new_grid,double cap,int64_t*counts){
    if(h<2||w<2||1LL*h*w>2000000||cap<=0)return 1;
    using namespace compare_faces;
    try{
        std::fill(counts,counts+16,0);
        Table old=scan(h,w,old_grid,cap,counts),now=scan(h,w,new_grid,cap,counts+2);
        for(auto &[key,v]:old){
            counts[4+v.mixed]++;
            if(now.find(key)==now.end())counts[10+v.mixed]++;
        }
        for(auto &[key,v]:now){
            counts[6+v.mixed]++;
            auto it=old.find(key);
            if(it==old.end())counts[8+v.mixed]++;
            else if(v.depth>it->second.depth+.25)counts[12+v.mixed]++;
        }
        return 0;
    }catch(...){return 2;}
}

// The double specialization is only for the native OBJ check. The reader
// verifies exact connectivity against the expected opposite diagonal first.
extern "C" int pin_sweep(int h,int w,const float*a,const float*b,double cap,int64_t*out){
    return census(h,w,a,b,cap,out);
}
extern "C" int obj_sweep(int h,int w,const double*a,const double*b,double cap,int64_t*out){
    return census(h,w,a,b,cap,out);
}
