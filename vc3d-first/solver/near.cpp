// Return world displacement, distance, normal alignment and material coordinates.
#include "vellum/surface.cpp"
extern "C" int pin_hits(const void *obj,int n,const P *x,const P *normals,double lim,double *dst){
 try{
  if(!obj||n<0||lim<=0.)return 1;
  const auto&t=*static_cast<const ward::View*>(obj);
  for(int i=0;i<n;i++){
    double out[13];
    fill(out,out+13,numeric_limits<double>::quiet_NaN());
    out[3]=numeric_limits<double>::infinity();out[4]=out[9]=-1.;
    Query q{x[i],normals?normals[i]:P{0.,0.,0.},out,lim*lim,0.,.65};
    if(t.top>=0)t.visit(t.top,q,true,false);
    auto d=dst+8*i;
    d[0]=out[0];d[1]=out[1];d[2]=out[2];d[3]=out[3];d[4]=out[7];d[7]=out[4];
    d[5]=d[6]=numeric_limits<double>::quiet_NaN();
    if(q.best_id>=0){
      int base=q.best_id/4;
      auto ids=t.off[q.best_id%4];
      double m[]={1.-out[5]-out[6],out[5],out[6]};
      // Compute offsets around the cell origin to reduce cancellation.
      d[5]=base/t.w;d[6]=base%t.w;
      for(int j=0;j<3;j++){
        d[5]+=m[j]*(ids[j]/t.w);
        d[6]+=m[j]*(ids[j]%t.w);
      }
      d[5]=clamp(d[5],0.,double(t.h-1));
      d[6]=clamp(d[6],0.,double(t.w-1));
    }
  }
  return 0;
 }catch(...){return -1;}
}
