// Cone clearance for triangles with one shared material vertex.
// A separating unit vector must be positive on the two outgoing directions
// of triangle A and negative on those of triangle B. A positive certificate
// bounds the open angles away from each other. Distances have no such meaning
// here since both sets contain the shared vertex.
#pragma once
namespace hinges {
constexpr double floor_sine=.005;
inline int common(const int a[3],const int b[3]){
    int found=-1;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)if(a[i]==b[j]){
        if(found>=0)return -2;
        found=3*i+j;
    }
    return found;
}
// Return a nonnegative witnessed lower bound on best minimum dot product,
// stopping at the safety threshold. Zero includes inconclusive cases.
// For positive optimum the nearest point of the convex hull of four unit
// rays lies on a point, edge or triangle of its boundary. Its direction
// therefore occurs among the candidates below.
inline double cone(const Tri&a,const Tri&b,int anchor){
    int r=anchor/3,s=anchor%3;
    using joint::vertex;
    Vec3 org=vertex(a,r);
    Vec3 d[4]={vertex(a,(r+1)%3)-org,vertex(a,(r+2)%3)-org,
               org-vertex(b,(s+1)%3),org-vertex(b,(s+2)%3)};
    for(auto&v:d){
        double n=norm(v);
        if(n<1.e-10)return 0.;
        v=v*(1./n);
    }
    double best=0.;
    auto test=[&](Vec3 v){
        double p=std::min(dot(v,d[0]),dot(v,d[1]));
        if(p<=0.)return false;
        p=std::min(p,std::min(dot(v,d[2]),dot(v,d[3])));
        if(p<=0.)return false;
        double n=norm(v);
        if(n>1.e-12)best=std::max(best,p/n);
        return best>=floor_sine;
    };
    if(test(d[0]+d[1]+d[2]+d[3]))return floor_sine;
    for(int i=0;i<4;i++){
        if(test(d[i]))return floor_sine;
        for(int j=i+1;j<4;j++)if(test(d[i]+d[j]))return floor_sine;
    }
    for(int i=0;i<4;i++){
        Vec3 a=d[i],b=d[(i+1)%4],c=d[(i+2)%4];
        Vec3 n=cross(a-b,a-c);
        if(test(n)||test(n*(-1.)))return floor_sine;
    }
    return best;
}
struct Hinge{
    double gap,len;
    Hinge(const Tri& a,const Tri& b,int k):gap(cone(a,b,k)),len(gap>1.e-9?0.:joint::segment(a,b)){}
    bool crosses()const{return len>1.e-8;}
};
}
