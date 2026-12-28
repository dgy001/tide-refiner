// Coordinate search on the current mesh. The global audit is always rerun independently.
// Each trial changes one vertex. All bars, triangles and possibly overlapping face pairs
// that can change are determined before the first trial from conservative motion boxes.
#include "tight.cpp"
#include <numeric>
#include <cassert>
namespace clasp {
using namespace watch;
using std::vector;using std::array;using std::abs;
constexpr double inf=1.e100;
static double sq(const Vec3&p){return dot(p,p);}
static XYZ rounded(const Vec3&v){return {float(v.x),float(v.y),float(v.z)};}
static Vec3 direction(const Vec3&v){return v*(1./max(1.e-12,norm(v)));}
struct Face{
    int id,i,j,k;
    bool full;
    Vec3 a;
    double magnitude,edge;
    Shape box;
    Tri make(const XYZ*x)const{return {x[i],x[j],x[k],0,0,id%2,0};}
};
struct Pair {
    int a,b;
    double old,bound,length;
    int pin;
};
struct Site{
    vector<int> face;
    vector<int> sides;
    vector<int> pairs;
};
struct Frame{
    int h,w;
    const XYZ *old,*goal;
    XYZ *actual;
    const unsigned char*edit;
    const double *p;
    double *out;
    vector<int> active,todo;
    vector<Site> sites;
    vector<Face> faces;
    vector<Pair> pairs;
    vector<Shape> bounds;
    Frame(int h,int w,const XYZ *x,const XYZ*y,XYZ*q,const unsigned char*m,const double*p,double*out):
        h(h),w(w),old(x),goal(y),actual(q),edit(m),p(p),out(out),active(h*w,-1),bounds(h*w){
        for(int i=0;i<h*w;i++){
            if(!x[i].valid())continue;
            Shape&b=bounds[i];
            b.add(Vec3(x[i]));b.add(Vec3(q[i]));b.add(Vec3(y[i]));
            if(!m[i])continue;
            active[i]=static_cast<int>(todo.size());
            todo.push_back(i);
            if(m[i]&2){
                Vec3 delta(p[0]+.002,p[0]+.002,p[0]+.002);
                b.add(Vec3(x[i])+delta);b.add(Vec3(x[i])-delta);
            }
        }
        sites.resize(todo.size());
        out[0]=todo.size();
        option_faces();
        out[1]=faces.size();
        option_pairs();
        out[2]=pairs.size();
    }
    void option_faces(){
        for(int y=0;y<h-1;y++)for(int x=0;x<w-1;x++){
            int r=y*w+x;
            int ix[4]={r,r+1,r+w+1,r+w};
            int valid=0;
            for(int i:ix)valid+=old[i].valid();
            if(valid<3)continue;
            for(int k=0;k<4;k++){
                int i=ix[k],j=ix[(k+1)%4];
                if(!old[i].valid()||!old[j].valid())continue;
                
                for(int side:{i,j})if(active[side]>=0){
                    auto& v=sites[active[side]].sides;
                    int n=side==i?j:i;
                    if(find(v.begin(),v.end(),n)==v.end())v.push_back(n);
                }
            }
            for(int z=0;z<4;z++){
                auto c=fac[z];int i=ix[c[0]],j=ix[c[1]],k=ix[c[2]];
                if(!old[i].valid()||!old[j].valid()||!old[k].valid())continue;
                Face f{};f.id=4*r+z;f.i=i;f.j=j;f.k=k;f.full=valid==4;
                Tri t=f.make(old);f.edge=extent(t);f.a=area(t);f.magnitude=norm(f.a);
                for(int l:{i,j,k}){
                    f.box.add(bounds[l]);
                    if(active[l]>=0)sites[active[l]].face.push_back(int(faces.size()));
                }
                faces.push_back(f);
            }
        }
    }
    bool editable(const Face&f)const{return active[f.i]>=0||active[f.j]>=0||active[f.k]>=0;}
    void option_pairs(){
        vector<int> perm;
        for(int i=0;i<int(faces.size());i++)perm.push_back(i);
        sort(perm.begin(),perm.end(),[this](int a,int b){
            double p=faces[a].box.x0,q=faces[b].box.x0;
            return p==q?a<b:p<q;
        });
        for(size_t a=0;a<perm.size();a++){
            const auto&f=faces[perm[a]];
            for(size_t b=a+1;b<perm.size();b++){
                const auto&g=faces[perm[b]];
                if(g.box.x0>f.box.x1+.101)break;
                if(!f.box.near(g.box)||(!editable(f)&&!editable(g)))continue;
                if(f.id/4==g.id/4)continue;
                int ia=min(perm[a],perm[b]),ib=max(perm[a],perm[b]);
                const auto&A=faces[ia];const auto&B=faces[ib];
                int u[]={A.i,A.j,A.k},v[]={B.i,B.j,B.k};
                int pin=hinges::common(u,v);
                if(pin==-2)continue;
                for(int i:u)if(active[i]>=0)sites[active[i]].pairs.push_back(int(pairs.size()));
                for(int i:v)if(active[i]>=0&&i!=A.i&&i!=A.j&&i!=A.k)sites[active[i]].pairs.push_back(int(pairs.size()));
                double prior=-1.,gap,len;
                if(pin>=0){
                    hinges::Hinge status(A.make(old),B.make(old),pin);
                    gap=status.gap;len=status.len;
                }else{
                    auto found=tri_tri(A.make(old),B.make(old),.001);
                    if(found.verdict==TRANSVERSE)prior=found.penetration;
                    joint::Score status(A.make(old),B.make(old));
                    gap=status.gap;len=status.len;
                }
                pairs.push_back({ia,ib,prior,gap,len,pin});
            }
        }
    }
    struct Edge{double len;Vec3 pos;};
    struct Test{
        Face f;Tri frozen;
        double prior,weight,bound,length;
        Shape b;
        bool reverse;
        int pin,other;
    };
    struct Search{
        Frame&ctx;
        Vec3 from,to;
        int i;
        XYZ start,best;
        double low=inf;
        vector<Edge> bars;
        vector<Face> faces;
        vector<Test> threats;
        Search(Frame&s,int index):ctx(s),from(s.old[index]),to(s.goal[index]),i(index),start(s.actual[index]),best(start){
            const auto&incident=ctx.sites[ctx.active[i]];
            for(int j:incident.sides)bars.push_back({norm(from-Vec3(s.old[j])),s.actual[j]});
            for(int k:incident.face)faces.push_back(s.faces[k]);
            for(int k:incident.pairs){
                auto pair=s.pairs[k];
                const auto&L=s.faces[pair.a];const auto&R=s.faces[pair.b];
                bool rev=(i!=L.i&&i!=L.j&&i!=L.k);
                const auto&A=rev?R:L;const auto&B=rev?L:R;
                auto v=B.make(s.actual);
                Shape b;b.add(v.a);b.add(v.b);b.add(v.c);
                Shape a;
                for(int u:{A.i,A.j,A.k}){
                    if(u==i)a.add(s.bounds[u]);else a.add(Vec3(s.actual[u]));
                }
                if(pair.pin<0&&!a.near(b))continue;
                bool native=L.full&&R.full&&L.id%4>=2&&R.id%4>=2;
                double weight=native?1.:s.p[3];
                threats.push_back({A,v,pair.old,weight,pair.bound,pair.length,b,rev,pair.pin,rev?pair.a:pair.b});
            }
            try_point(start);
            if(low>=inf)throw std::runtime_error("infeasible initialization");
        }
        void try_point(XYZ q){
            ctx.out[3]++;
            const double*c=ctx.p;
            Vec3 p=q;
            if(!q.valid())return;
            double energy=sq(p-to);
            if(energy>=low)return;
            for(auto& e:bars){
                double r=norm(p-e.pos);
                if(e.len<1.e-8||abs(r/e.len-1.)>.24)return;
            }
            XYZ* x=ctx.actual;
            x[i]=q;
            for(auto& face:faces){
                auto t=face.make(x);
                double d=extent(t);
                if((d>45.)!=(face.edge>45.)||(d>60.)!=(face.edge>60.))return;

                Vec3 a=area(t);
                double n=norm(a),m=face.magnitude,b=dot(face.a,a);
                if(m<1.e-7||b<.32*m*m||b<.52*m*n||n>1.9*m)return;
            }
            for(auto&t:threats){
                Tri v=t.f.make(x);
                if(t.pin>=0){
                    // Both faces can depend on the same moving vertex.
                    Tri u=ctx.faces[t.other].make(x);
                    hinges::Hinge st(t.reverse?u:v,t.reverse?v:u,t.pin);
                    if(st.gap>=hinges::floor_sine)continue;
                    if(t.length<=1.e-8&&(st.crosses()||st.gap<t.bound-1.e-9))return;
                    if(t.length>1.e-8&&st.len>t.length+.25)return;
                    if(t.length>1.e-8)energy+=t.weight*(c[1]+c[2]*st.len);
                    if(energy>=low)return;
                    continue;
                }
                Shape b;b.add(v.a);b.add(v.b);b.add(v.c);
                if(!b.near(t.b))continue;
                const auto&l=t.reverse?t.frozen:v;
                const auto&r=t.reverse?v:t.frozen;
                joint::Score st(l,r);
                if(st.gap>=.10)continue;
                if(t.length<=1.e-8&&(st.crosses()||st.gap<t.bound-1.e-7))return;
                if(t.length>1.e-8&&st.len>t.length+.25)return;
                auto hit=tri_tri(l,r,.001);
                if(hit.verdict==TRANSVERSE&&(t.prior<0.||hit.penetration>t.prior+.25))return;
                if(hit.verdict!=TRANSVERSE&&t.prior>=0.&&st.crosses())return;
                if(t.length>1.e-8)energy+=t.weight*(c[1]+c[2]*st.len);
                if(energy>=low)return;
            }
            if(energy<low){
                low=energy;best=q;
            }
        }
        void propose(Vec3 p){
            double radius=ctx.p[0];
            if(radius<=0.||norm(p-from)>radius+1.e-6)return;
            try_point(rounded(p));
        }
        double act(int it){
            Vec3 now=start;
            const double*c=ctx.p;
            Vec3 delta=to-from;
            if(sq(delta)>1.e-12){
                try_point(rounded(to));
                for(double t:{.875,.75,.625,.5,.375,.25,.125,.0625,.03125,.015625,.0078125})try_point(rounded(from+delta*t));
                if(it>0){
                    double r=std::ldexp(1.,-it);
                    double t=dot(now-from,delta)/sq(delta);
                    for(double f:{r,-r,r*.125,-r*.125})try_point(rounded(from+delta*std::clamp(t+f,0.,1.)));
                }
            }
            if((ctx.edit[i]&2)&&c[0]>0.){
                double step=c[0]*std::pow(.68,it%8);
                for(int dx=-1;dx<=1;dx++)for(int dy=-1;dy<=1;dy++)for(int dz=-1;dz<=1;dz++){
                    if(!dx&&!dy&&!dz)continue;
                    Vec3 dir=direction({double(dx),double(dy),double(dz)});
                    propose(now+dir*step);propose(now+dir*(step*.19));
                    if(it<2)propose(from+dir*step);
                }
            }
            ctx.actual[i]=best;
            double displacement=norm(Vec3(best)-now);
            if(displacement>0.)ctx.out[4]++;
            return displacement;
        }
    };
    void solve(){
        for(int loop=0;loop<int(p[4]);loop++){
            double moved=0.;
            for(int j=0;j<int(todo.size());j++){
                int index=todo[(loop%2)?todo.size()-1-j:j];
                Search trial(*this,index);
                moved+=trial.act(loop);
            }
            out[5+loop]=moved;
        }
    }
};
}
extern "C" int pin_adjust(int h,int w,const watch::XYZ*x,const watch::XYZ*y,watch::XYZ*q,const unsigned char*m,const double*p,double*out){
    if(h<2||w<2||1LL*h*w>1000000||p[4]<1||p[4]>20)return 1;
    try{
        std::fill(out,out+32,0.);
        clasp::Frame g(h,w,x,y,q,m,p,out);g.solve();return 0;
    }catch(const std::runtime_error&e){return 2;}
    catch(...){return 3;}
}

