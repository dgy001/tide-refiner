// Signed distance from zero to the convex hull of the four normalized outgoing
// rays (reverse the two rays of the second sheet). Negative inside the hull.
// The edge and face cases furnish the supporting normal and active multipliers.
// Away from ties the envelope derivative is alpha_i times this normal.
struct Aperture {
    int id[4]{},pivot;
    double inv[4],gap=-1.e30,mu[4]{};
    V d[4],normal;
    bool already(V n,double target)const{
        double s=target*norm(n);
        return dot(n,d[0])>s&&dot(n,d[1])>s&&dot(n,d[2])>s&&dot(n,d[3])>s;
    }
    void keep(double s,V u,int i,double a,int j,double b,int k,double c){
        if(s<=gap)return;
        gap=s;normal=u;
        std::fill(mu,mu+4,0.);
        mu[i]+=a;mu[j]+=b;mu[k]+=c;
    }
    bool open(const Face&A,const Face&B,int pin,const vector<V>&xyz,double target){
        int a[3]={A.i,A.j,A.k},b[3]={B.i,B.j,B.k};
        int i=pin/3,j=pin%3;
        pivot=a[i];
        id[0]=a[(i+1)%3];id[1]=a[(i+2)%3];
        id[2]=b[(j+1)%3];id[3]=b[(j+2)%3];
        V sum{};
        for(int k=0;k<4;k++){
            auto r=xyz[id[k]]-xyz[pivot];
            inv[k]=(k<2?1.:-1.)/max(1.e-12,norm(r));
            d[k]=r*inv[k];sum=sum+d[k];
        }
        if(already(sum,target))return true;
        // If all rays are identical a single support is enough.
        for(int k=0;k<4;k++){
            if(already(d[k],target))return true;
            for(int j=0;j<k;j++){
                auto s=d[k]+d[j];
                double m=norm(s);
                if(m<1.e-10)continue;
                auto n=s*(1./m);
                double value=.5*m;
                bool ok=true;
                for(int u=0;u<4;u++)if(u!=k&&u!=j&&dot(n,d[u])<value-1.e-11){ok=false;break;}
                if(!ok)continue;
                if(value>=target)return true;
                keep(value,n,k,.5,j,.5,j,0.);
            }
        }
        for(int i=0;i<4;i++){
            int j=(i+1)%4,k=(i+2)%4,l=(i+3)%4;
            V s=d[j]-d[i],t=d[k]-d[i],n=cross(s,t);
            double area=norm(n);
            if(area<1.e-12)continue;
            n=n*(1./area);
            if(dot(n,d[l]-d[i])<0.)n=n*(-1.);
            double dist=dot(n,d[i]);
            if(dist>=target)return true;
            if(dist<=gap)continue;
            auto r=n*dist-d[i];
            double denom=dot(n,cross(s,t));
            double b=dot(n,cross(r,t))/denom,c=dot(n,cross(s,r))/denom;
            if(b<-1.e-8||c<-1.e-8||b+c>1.+1.e-8)continue;
            keep(dist,n,i,1.-b-c,j,b,k,c);
        }
        return false;
    }
    void grad(vector<V>&g,double derivative)const{
        for(int k=0;k<4;k++)if(mu[k]){
            V unit_grad=(normal-d[k]*dot(normal,d[k]))*(mu[k]*derivative*inv[k]);
            g[id[k]]=g[id[k]]+unit_grad;
            g[pivot]=g[pivot]-unit_grad;
        }
    }
};
