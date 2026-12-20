// Independent five-class logistic fits. Complete trials give equal class weights.
// Penalize all five slopes, fix final intercept to zero for identifiability.
#include <cmath>
#include <algorithm>
extern "C" int predict(const double*train,int n,const double*test,int m,int cells,unsigned char*out){
 int failures=0;
 for(int c=0;c<cells;c++,train+=n,test+=m,out+=m){
  double mu=0,sd=0,x[500],w[9]={};
  for(int i=0;i<n;i++)mu+=train[i]/n;
  for(int i=0;i<n;i++)sd+=(train[i]-mu)*(train[i]-mu)/n;
  sd=sqrt(sd);
  if(sd<1e-14){std::fill(out,out+m,0);continue;}
  for(int i=0;i<n;i++)x[i]=(train[i]-mu)/sd;
  int it=0;
  for(;it<50;it++){
   double H[10][10]={},g[10]={};
   for(int j=0;j<5;j++){H[j][j]=1;g[j]=w[j];}
   for(int i=0;i<n;i++){
    double p[5],sum=0,hi=-1e300,t=x[i];
    for(int j=0;j<5;j++){p[j]=t*w[j]+(j<4?w[5+j]:0);hi=std::max(hi,p[j]);}
    for(double&v:p){v=exp(v-hi);sum+=v;}
    for(double&v:p)v/=sum;
    for(int j=0;j<5;j++){
     double r=p[j]-(i%10/2==j);
     g[j]+=t*r;g[j+5]+=r;
     for(int k=0;k<5;k++){
      double a=p[j]*((j==k)-p[k]);
      H[j][k]+=t*t*a;H[j+5][k]+=t*a;H[j][k+5]+=t*a;H[j+5][k+5]+=a;
     }
    }
   }
   double err=0;
   for(int i=0;i<9;i++)err=std::max(err,std::abs(g[i]));
   if(err<1e-7)break;
   for(int i=0;i<9;i++)for(int j=i+1;j<9;j++){
    double a=H[j][i]/H[i][i];g[j]-=a*g[i];
    for(int k=i+1;k<9;k++)H[j][k]-=a*H[i][k];
   }
   double size=1;
   for(int j=8;j>=0;j--){for(int k=j+1;k<9;k++)g[j]-=H[j][k]*g[k];g[j]/=H[j][j];size=std::max(size,std::abs(g[j]));}
   for(int j=0;j<9;j++)w[j]-=g[j]/size;
  }
  if(it==50)failures++;
  for(int i=0;i<m;i++){
   double hi=-1e300;
   for(int j=0;j<5;j++){double a=w[j]*((test[i]-mu)/sd)+(j<4?w[j+5]:0);if(a>hi){hi=a;out[i]=j;}}
  }
 }
 return failures;
}
