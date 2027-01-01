// Offline algebraic estimate. No event clocks, random arrival tapes or learning.
#include <algorithm>
#include <cmath>
#include <vector>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif
using namespace std;
namespace {
struct Leg {int b,i,j,from; double hz,bytes;};
double factor(double u,double k){
    // Unit service plus a smooth overload price. Extend at 90% by its
    // tangent for finite scores; never change a physical rate or action.
    const double a=min(.9,u);
    const double v=(k==1.?a:(a==0.?0.:pow(a,k)))/(1.-a);
    return 1.+v*(1.+max(0.,u-.9)*(k/.9+10.));
}
}
API int score23(int n,int B,int M,int pieces,int shared,const int* off,
 const int* head,const int* edges,const int* origin,const int* x,const double* need,
 const double* solo,const double* work,const double* par,const double* volume,
 const double* prop,const double* cpu,const double* bw,double* visits,double* cores,
 double* traffic,double* stat){
    const int nr=off[B];
    vector<vector<int>> copies(nr);
    for(int i=0;i<nr;i++){
        for(int j=0;j<n;j++) if(x[i*n+j]) copies[i].push_back(j);
        if(copies[i].empty())return 1;
    }
    vector<double> load((shared?1:B)*n),link((shared?1:B)*M);
    vector<double> dp(nr*n);
    vector<int> next(nr*n);
    vector<Leg> legs;
    legs.reserve(nr*pieces);
    auto wire=[&](int a,int b,double size,int row,bool priced){
        if(a==b)return 0.;
        const int z=a*n+b;
        double slow=0.;
        for(int t=head[z];t<head[z+1];t++){
            const int e=edges[t];
            const double u=link[row*M+e]/bw[e];
            slow=max(slow,(priced?factor(u,1.):1.)/bw[e]);
        }
        return size*slow+prop[z];
    };
    auto elapsed=[&](int i,int j,int row){
        return solo[i*n+j]*factor(load[row*n+j]/cpu[j],max(1.,cpu[j]/par[i]));
    };
    for(int t=0;t<pieces;t++)for(int k=0;k<B;k++){
        const int b=(t+k)%B,l=off[b],h=off[b+1],row=shared?0:b;
        const double hz=need[b]/pieces;
        if(hz<=0.)continue;
        const int o=origin[t*B+b];
        for(int i=h-1;i>=l;i--)for(int j:copies[i]){
            double best=0.;
            if(i+1<h){
                best=1e100;
                for(int z:copies[i+1]){
                    const double v=dp[(i+1)*n+z]+wire(j,z,volume[i+1],row,true);
                    if(v<best){best=v;next[i*n+j]=z;}
                }
            }
            dp[i*n+j]=elapsed(i,j,row)+best;
        }
        double best=1e100;
        int node=-1;
        for(int j:copies[l]){
            const double val=dp[l*n+j]+wire(o,j,volume[l],row,true);
            if(val<best){best=val;node=j;}
        }
        int from=o;
        for(int i=l;i<h;i++){
            if(node<0)return 2;
            const int z=i*n+node,route=from*n+node;
            legs.push_back({b,i,node,from,hz,volume[i]});
            visits[z]+=hz;
            load[row*n+node]+=hz*work[z];
            cores[node]+=hz*work[z];
            for(int t0=head[route];t0<head[route+1];t0++){
                const int e=edges[t0];
                traffic[e]+=hz*volume[i];
                link[row*M+e]+=hz*volume[i];
            }
            from=node;
            if(i+1<h)node=next[z];
        }
    }
    for(auto g:legs){
        const int row=shared?0:g.b;
        double* s=stat+g.b*24;
        s[4]+=g.hz*elapsed(g.i,g.j,row);
        s[5]+=g.hz*wire(g.from,g.j,g.bytes,row,true);
        s[7]+=g.hz*solo[g.i*n+g.j];
        s[11]+=g.hz*wire(g.from,g.j,g.bytes,row,false);
    }
    for(int b=0;b<B;b++){
        double* s=stat+24*b;
        s[2]=s[4]+s[5];
        if(!isfinite(s[2]))return 3;
    }
    return 0;
}
