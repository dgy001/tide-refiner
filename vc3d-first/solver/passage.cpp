// Oriented multibranch messages on a dense material lattice. One thread.
#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>
#include <cstdint>
#include <utility>
using std::min;using std::max;
namespace travel {
struct Direction {int i;double inverse,weight;};
struct Entry{double r2;int index;bool operator<(Entry other)const{return r2==other.r2?index<other.index:r2<other.r2;}};
inline float square(float x){return x*x;}
}
extern "C" int pin_travel(int n,int depth,int first,const uint8_t*mask,const float*score,double y0,double x0,
            double goal,double smooth,double pull,double temp,double leak,int max_step,float*response){
 using namespace travel;
 if(n<1||n>512||depth<5||depth>256||smooth<=0||temp<=0||max_step<1||max_step>64||size_t(n)*n*depth>65000000)return -1;
 try{
    std::vector<Entry> order;
    std::vector<double>radius(n*n);
    std::vector<float> value(size_t(n)*n*depth);
    for(int i=0;i<n*n;i++)if(mask[i]){
        double a=i/n-y0,b=i%n-x0;
        radius[i]=a*a+b*b;
        order.push_back({radius[i],i});
    }
    if(order.empty())return 0;
    std::sort(order.begin(),order.end());
    for(auto item:order){
        int i=item.index,y=i/n,x=i%n;
        double d1=std::sqrt(item.r2),total=0.;
        auto out=value.data()+i*depth;
        auto signal=score+i*depth;
        Direction incoming[8];
        int count=0;
        if(d1>.82){
           for(int dy=-1;dy<=1;dy++)for(int dx=-1;dx<=1;dx++){
             if(!(dy||dx)||x+dx<0||x+dx>=n||y+dy<0||y+dy>=n)continue;
             int j=i+n*dy+dx;
             if(!mask[j]||radius[j]+1.e-8>=item.r2)continue;
             double len=dy*dy+dx*dx;
             double cosine=-((y-y0)*dy+(x-x0)*dx)/std::sqrt(item.r2*len);
             if(cosine<.27)continue;
             double w=cosine*cosine*cosine/std::sqrt(len);
             total+=w;
             incoming[count++]={j,1./len,w};
           }
        }
        // Sum local dynamic programs with a common depth variable. A ridge may
        // disappear and reappear. Movement remains bounded through missing data.
        for(int k=0;k<count;k++){
            auto in=value.data()+incoming[k].i*depth;
            float penalty=float(smooth*incoming[k].inverse);
            int span=incoming[k].inverse>.75?max_step:int(std::ceil(1.414*max_step));
            float factor=float((1.-leak)*incoming[k].weight/total);
            for(int z=0;z<depth;z++){
                float best=in[z];
                for(int a=max(0,z-span);a<=min(depth-1,z+span);a++)best=max(best,in[a]-penalty*square(float(z-a)));
                out[z]+=factor*best;
            }
        }
        double center=(d1<2.)?goal:0.;
        float peak=-1.e20f;
        int mode=0;
        for(int z=0;z<depth;z++){
            float t=float(z+first);
            if(!count)out[z]-=float((d1<2.?.50:.022)*square(t-float(center)));
            out[z]+=signal[z]-float(pull)*std::abs(t);
            if(peak<out[z]){peak=out[z];mode=z;}
        }
        double sum=0.,m=0.,var=0.,local=0.,far=0.;
        for(int z=0;z<depth;z++){
            out[z]-=peak;
            double x=z+first,a=std::exp(double(out[z])/temp);
            sum+=a;m+=a*x;var+=a*x*x;
            if(std::abs(z-mode)<=3)local+=a;
            if(x>4.)far+=a;
        }
        double mean=m/sum;
        auto p=response+6*i;
        p[0]=mean;p[1]=mode+first;p[2]=std::sqrt(max(0.,var/sum-mean*mean));p[3]=local/sum;p[4]=far/sum;
        p[5]=peak;
    }
 }catch(...){return -4;}
 return 0;
}
